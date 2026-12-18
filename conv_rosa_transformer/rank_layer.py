"""Hard QKV-ROSA with a projection backward defined on actual sign changes."""
import ctypes
import operator

import torch
from torch import nn
from torch.autograd.function import once_differentiable
from torch.nn.functional import linear

from .rosa_core import _library
from .rosa_layer import _HardQKVRosaFn


def _crossings(z, credit, sensitivity, *, column=False):
    """Mean signed credit per crossed bit at all reachable thresholds."""
    if (z.ndim != 2 or z.shape != credit.shape or sensitivity.ndim != 2
            or z.size(0) != sensitivity.size(0)):
        raise ValueError("expected logits and credits [N,M], sensitivities [N,D]")
    sizes = (*z.shape, sensitivity.size(1))
    if max(sizes) >= 2**31:
        raise ValueError("projection dimensions exceed the native int32 range")
    args = [v.detach().to(device="cpu", dtype=torch.float64).contiguous()
            for v in (z, credit, sensitivity)]
    out = torch.empty(sizes[1:], dtype=torch.float64, device="cpu")
    fn = _library().rosa_column_crossings if column else _library().rosa_crossings
    fn.argtypes = [ctypes.c_int]*3 + [ctypes.c_void_p]*4
    fn.restype = ctypes.c_int
    code = fn(*sizes, *(v.data_ptr() for v in args), out.data_ptr())
    if code:
        raise RuntimeError(f"crossing sweep failed with code {code}")
    return out.to(sensitivity)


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
        z, votes = (torch.cat(seq, dim=-1).flatten(0, 1) for seq in (saved[6:], credits))
        h, w = x.flatten(0, 1), torch.cat(weights)
        dx = None
        if ctx.needs_input_grad[0]:
            # A single activation moves every Q/K/V channel at this token.
            dx = _crossings(z.T, votes.T, w).reshape_as(x).to(x)
        affine = w
        if biases[0] is not None:
            h = torch.cat((h, h.new_ones((len(h), 1))), dim=1)
            affine = torch.cat((w, torch.cat(biases)[:, None]), dim=1)
        # Measure displacement in each output's own units. An identically
        # zero row crosses at radius zero for every nonzero sensitivity.
        norm = affine.double().norm(dim=1)
        relative = z.double()/torch.where(norm > 0, norm, torch.ones_like(norm))
        scores = _crossings(relative, votes, h, column=True)
        # Tied Q/K share the same displacement sign. Their coefficients add
        # by linearity, which autograd does on the shared leaf.
        dw = scores[:, :x.size(-1)].chunk(3)
        db = scores[:, -1].chunk(3) if biases[0] is not None else (None,)*3
        return dx, *dw, *db


class RankQKVRosa(nn.Module):
    """One fixed training rule. See docs/crossings.md for the finite objective.

    The forward and state dict match NBitQKVRosa. Backward estimates parameter
    and input contrasts, not derivatives of sign. Use a single backward call
    per loss. The native CPU sweep does not support higher autograd orders.
    """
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
        config = dict(rank=True, credit_order="first", randomized=False,
                      credit_to_logit="identity", joint_pairs=0, backward_mode="exact")
        self.last_forward_work = {}
        y = _HardQKVRosaFn.apply(q, k, v, self.emb0, self.emb1, self.n_bits,
                                 config, self.last_forward_work)
        return self.o_proj(y)
