"""Hard QKV-ROSA with a projection backward defined on actual sign changes."""
import ctypes
import operator

import torch
from torch import nn
from torch.autograd.function import once_differentiable
from torch.nn.functional import linear

from .rosa_core import _library
from .rosa_layer import _HardQKVRosaFn


def _exposures(radius):
    """One independent distribution over reachable crossings per row."""
    if radius.ndim != 2 or max(radius.shape) >= 2**31:
        raise ValueError("expected a matrix with int32 dimensions")
    r = radius.detach().to(device="cpu", dtype=torch.float64).contiguous()
    out = torch.empty_like(r)
    fn = _library().rosa_exposures
    fn.argtypes = [ctypes.c_int]*2 + [ctypes.c_void_p]*2
    fn.restype = ctypes.c_int
    if fn(*r.shape, r.data_ptr(), out.data_ptr()):
        raise ValueError("crossing radii must be nonnegative")
    return out


def _unit(rows):
    norm = rows.norm(dim=1, keepdim=True)
    scale = torch.where(norm > 0, norm, 1.)
    return rows/scale, scale, norm == 0


def _votes(h, w, z, credit, bias, input_grad):
    """Whole-row and per-token normal displacements in Euclidean geometry."""
    dx = None
    if input_grad:
        # An activation can move the logits at this token together. Its
        # sensitivity excludes bias. A constant channel cannot move.
        unit, scale, zero = _unit(w)
        distance = (z.abs()/scale.T).masked_fill(zero.T, torch.inf)
        dx = (_exposures(distance)*credit) @ unit
    if bias is not None:
        h = torch.cat((h, h.new_ones((len(h), 1))), dim=1)
        w = torch.cat((w, bias[:, None]), dim=1)
    # A shared row can move any token with nonzero feature vector. A zero
    # weight row has boundary distance zero for each reachable token.
    unit, magnitude, zero = _unit(h)
    scale = _unit(w)[1]
    distance = (z.abs()/(magnitude*scale.T)).masked_fill(zero, torch.inf)
    exposure = _exposures(distance.reshape(1, -1)).reshape_as(z)
    dw = ((exposure*credit)*z.size(1)).T @ unit
    return dx, dw


class _Project(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, *params):
        z = tuple(linear(x, w, b) for w, b in zip(params[:3], params[3:]))
        ctx.save_for_backward(x, *params, *z)
        return z

    @staticmethod
    @once_differentiable
    def backward(ctx, *credits):
        x, *saved = ctx.saved_tensors
        weights, biases = saved[:3], saved[3:6]

        def matrix(values, dim):
            return torch.cat(values, dim=dim).to(device="cpu", dtype=torch.float64)

        z = matrix(saved[6:], -1).flatten(0, 1)
        votes = matrix(credits, -1).flatten(0, 1)
        h = x.flatten(0, 1).to(device="cpu", dtype=torch.float64)
        w = matrix(weights, 0)
        bias = matrix(biases, 0) if biases[0] is not None else None
        dx, scores = _votes(h, w, z, votes, bias, ctx.needs_input_grad[0])
        # Tied Q/K rows contribute both sets of bit votes to one leaf.
        dw = scores[:, :x.size(-1)].to(weights[0]).chunk(3)
        db = scores[:, -1].to(biases[0]).chunk(3) if bias is not None else (None,)*3
        return (None if dx is None else dx.reshape_as(x).to(x)), *dw, *db


class RankQKVRosa(nn.Module):
    """One fixed training rule. See docs/crossings.md for the finite objective.

    The forward and state dict match NBitQKVRosa. Backward estimates parameter
    and input contrasts, not derivatives of sign. Use a single backward call
    per loss. The native CPU sweep does not support higher autograd orders.
    """
    _rule = "rank"

    def __init__(self, channels, n_bits, init_emb1=1., bias=True):
        super().__init__()
        channels, n_bits = operator.index(channels), operator.index(n_bits)
        if not 1 <= n_bits <= 64 or channels <= 0 or channels % n_bits:
            raise ValueError("n_bits must lie in [1,64] and divide positive channels")
        self.channels, self.n_bits, self.groups = channels, n_bits, channels//n_bits
        self.q_proj = nn.Linear(channels, channels, bias=bias)
        self.k_proj = nn.Linear(channels, channels, bias=bias)
        self.v_proj = nn.Linear(channels, channels, bias=bias)
        self.o_proj = nn.Linear(channels, channels, bias=bias)
        self.emb0 = nn.Parameter(torch.zeros(1, 1, channels))
        self.emb1 = nn.Parameter(torch.full((1, 1, channels), float(init_emb1)))
        self.last_forward_work = None

    def forward(self, x):
        if x.ndim != 3 or x.size(-1) != self.channels:
            raise ValueError("x must have shape [B,T,C]")
        layers = (self.q_proj, self.k_proj, self.v_proj)
        q, k, v = _Project.apply(x, *(p.weight for p in layers), *(p.bias for p in layers))
        # Cache the exact hard forward. The rank backward consumes the cache
        # directly, including in eval mode when gradients are requested.
        config = dict(credit_order="first", randomized=False,
                      credit_to_logit="identity", joint_pairs=0, backward_mode="exact")
        config[self._rule] = True
        self.last_forward_work = {}
        y = _HardQKVRosaFn.apply(q, k, v, self.emb0, self.emb1, self.n_bits,
                                 config, self.last_forward_work)
        return self.o_proj(y)


class WitnessQKVRosa(RankQKVRosa):
    """Hard QKV-ROSA with joint perturbations of suffix witnesses.

    Uses one fixed expectation and the same crossing projection as
    RankQKVRosa. The hard route and state dict are unchanged. This
    backward does not evaluate the pair product or plane recurrence.
    """

    _rule = "witness"


class ShiftQKVRosa(RankQKVRosa):
    """Hard QKV-ROSA with one shared-shift winner distribution.

    Sign credits integrate over shifts with the current decoder fixed.
    Pass each loss's combined adjoint in a single backward call because
    the routing projection is nonlinear. See docs/shift.md.
    """

    _rule = "shift"
