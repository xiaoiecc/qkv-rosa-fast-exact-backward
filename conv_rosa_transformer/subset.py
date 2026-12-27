"""Joint word perturbations and spherical updates for hard QKV-ROSA.

The read is hard. The backward uses the conditional mean of a different,
fully specified experiment. Use SubsetStep for the Q/K/V rows only.
See docs/subset.md for the probability laws and their limits.
"""
from contextlib import nullcontext
import ctypes
import math
import operator

import numpy as np
import torch
from torch import nn
from torch.autograd.function import once_differentiable

from .native_training import _training_forward_owned
from .rosa_core import _library


def _unit(rows):
    norm = rows.norm(dim=1, keepdim=True)
    return rows/norm.masked_fill(norm == 0, 1.)


def _scores(cache, grad):
    """Use only the packed signs, embeddings and original hard routes."""
    shape = cache.q_logits.shape
    batch, groups, length, bits = shape
    if grad.shape != shape:
        raise ValueError("output adjoint must have shape [B,G,T,b]")
    grad = np.ascontiguousarray(grad, dtype=np.float64)
    out = np.empty((batch, groups, 3, length, bits), dtype=np.float64)
    ge0, ge1 = np.empty_like(cache.emb0), np.empty_like(cache.emb1)
    fn = _library().rosa_subset_credit
    fn.argtypes = [ctypes.c_int]*4+[ctypes.c_void_p]*10
    fn.restype = ctypes.c_int
    arrays = (cache.q, cache.k, cache.v_bits, grad, cache.emb0, cache.emb1,
              cache.routes, out, ge0, ge1)
    code = fn(batch*groups, groups, length, bits, *(x.ctypes.data for x in arrays))
    if code == 4:
        raise ValueError("non-finite output adjoint")
    if code:
        raise RuntimeError(f"subset contraction failed with status {code}")
    return out, ge0, ge1


def _reach(x, a):
    """Both isotropic probes reach the margin (unit rows, zero stays zero)."""
    return (x @ a.T).abs_().mul_(-math.sqrt(8*x.size(1))).exp_()


def _conflict(votes, rows, bits):
    """Squared residual of unit row directions after imposing Q/K equality."""
    q, k, _ = rows.chunk(3)
    residual = .5*(_unit(q)-_unit(k)).square().sum(1).reshape(-1, bits).sum(1)
    aq, ak, av = votes.abs().sum(0).chunk(3)
    mass = torch.cat((aq+ak, av))
    return (mass.square()*residual.repeat_interleave(bits).repeat(2))[:, None]


class _Read(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, e0, e1, bits, record, *params):
        batch, length, channels = x.shape
        groups = channels//bits
        ctx.bias = params[3] is not None
        ctx.record = record
        w, h = torch.cat(params[:3]), x.reshape(-1, channels)
        if ctx.bias:
            w = torch.cat((w, torch.cat(params[3:])[:, None]), 1)
            h = torch.cat((h, h.new_ones((len(h), 1))), 1)
        logits = nn.functional.linear(h, w)

        def pack(a):
            return a.detach().to(torch.float64).contiguous().numpy()

        q, k, v = pack(logits.view(batch, length, 3, groups, bits).permute(2, 0, 3, 1, 4))
        y, ctx.cache, _ = _training_forward_owned(
            q, k, v, pack(e0.view(groups, bits)), pack(e1.view(groups, bits)),
            credit_order="first", credit_to_logit="identity")
        ctx.save_for_backward(h, w)
        return torch.from_numpy(y).to(x).transpose(1, 2).reshape_as(x)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        batch, length, channels = grad.shape
        bits = ctx.cache.q_logits.shape[-1]
        groups = channels//bits
        h, w = ctx.saved_tensors
        adj = grad.reshape(batch, length, groups, bits).transpose(1, 2)
        out, ge0, ge1 = _scores(ctx.cache, adj.double().numpy())
        credit = torch.from_numpy(out).permute(0, 3, 2, 1, 4).reshape(-1, 3*channels)

        x, a = _unit(h.double()), _unit(w.double())
        # Integrate a joint mask. Every reachable site can contribute, so
        # the same signed mass flows to its input and its projection.
        votes = credit * _reach(x, a)
        dx = None
        if ctx.needs_input_grad[0]:
            dx = (votes @ a)[:, :channels].reshape_as(grad).to(grad)
        rows = votes.T @ x
        if ctx.record is not None:
            ctx.record["count"] = ctx.record.get("count", 0)+1
            ctx.record["risk"] = _conflict(votes, rows, bits)
        rows = rows.to(w)
        db = rows[:, -1].chunk(3) if ctx.bias else (None,)*3
        return (dx, torch.from_numpy(ge0).reshape(1, 1, -1).to(grad),
                torch.from_numpy(ge1).reshape(1, 1, -1).to(grad), None, None,
                *rows[:, :channels].chunk(3), *db)


class SubsetQKVRosa(nn.Module):
    """CPU float32/float64 research layer. Tie Q/K by sharing the same Linear."""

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
        self._record = {}

    def forward(self, x):
        if x.ndim != 3 or x.size(-1) != self.channels or not x.numel():
            raise ValueError("expected nonempty [batch, time, channels]")
        if x.device.type != "cpu" or x.dtype not in (torch.float64, torch.float32):
            raise ValueError("expected float32 or float64 CPU input")
        q, k, v = self.q_proj, self.k_proj, self.v_proj
        y = _Read.apply(x, self.emb0, self.emb1, self.n_bits, self._record if q is k else None,
                        q.weight, k.weight, v.weight, q.bias, k.bias, v.bias)
        return self.o_proj(y)


def _matrix(projections, grad=False):
    def read(p):
        return p.grad if grad else p

    rows = torch.cat([read(p.weight) for p in projections])
    if projections[0].bias is not None:
        bias = torch.cat([read(p.bias) for p in projections])
        rows = torch.cat((rows, bias[:, None]), 1)
    return rows.double()


def _write(projections, rows):
    for module, w in zip(projections, rows.chunk(len(projections))):
        module.weight.copy_(w[:, :module.in_features])
        if module.bias is not None:
            module.bias.copy_(w[:, -1])


def _move(a, g, risk, bits, state):
    """Mean resultant on the sphere. Scale is the random walk's RMS length."""
    count = state.get("count", 0)+1
    if count == 1:
        state.update(total=torch.zeros_like(g), mass=0.,
                     energy=torch.zeros_like(g[:, :1]), conflict=torch.zeros_like(g[:, :1]))
    state["count"] = count
    survival = 1.-1./math.sqrt(count)
    state["total"].mul_(survival).add_(g)
    state["mass"] = survival*state["mass"]+1.
    state["energy"].add_(g.square().sum(1, keepdim=True))
    if risk is not None:
        state["conflict"].add_(risk)
    rms = ((state["energy"]*(count+bits)+state["conflict"]*a.size(1))/count).sqrt()
    step = (state["total"]/state["mass"])/rms.masked_fill(rms == 0, 1.)
    return _unit(a-step)


class SubsetStep(torch.optim.Optimizer):
    """Own only the physical QKV projections. Construct after loading and tying.

    Use a single combined loss and one backward per step. Call zero_grad on
    both optimizers. The constructor canonicalizes each complete affine row.
    """

    def __init__(self, model):
        self._layers = []
        groups = []
        for layer in model.modules():
            if not isinstance(layer, SubsetQKVRosa):
                continue
            pp = tuple(dict.fromkeys((layer.q_proj, layer.k_proj, layer.v_proj)))
            if layer.v_proj in (layer.q_proj, layer.k_proj):
                raise ValueError("only Q and K can share a projection")
            params = [p for module in pp for p in module.parameters()]
            if any(p.device.type != "cpu" or p.dtype not in (torch.float32, torch.float64)
                   for p in params):
                raise ValueError("expected float32 or float64 CPU projections")
            if len(set(params)) != len(params) or any(not p.requires_grad for p in params):
                raise ValueError("train whole projections and tie whole modules only")
            self._layers.append((layer, pp))
            groups.append(dict(params=params))
        super().__init__(groups, {})
        with torch.no_grad():
            for _, pp in self._layers:
                _write(pp, _unit(_matrix(pp)))

    def other_parameters(self, model):
        """Yield the complementary parameters for the ordinary optimizer."""
        owned = {p for group in self.param_groups for p in group["params"]}
        return (p for p in model.parameters() if p not in owned)

    def load_state_dict(self, state_dict):
        with getattr(torch.optim, "preserve_state_dtype_on_load", nullcontext)():
            super().load_state_dict(state_dict)
        # Older versions of Torch cast floating optimizer state to the parameter
        # dtype. A rounded moment can change a later discrete sign.
        for old, new in zip(state_dict["param_groups"], self.param_groups):
            saved = state_dict["state"].get(old["params"][0], {})
            for key in ("total", "energy", "conflict"):
                if key in saved:
                    self.state[new["params"][0]][key] = saved[key].detach().clone()

    def zero_grad(self, set_to_none=True):
        super().zero_grad(set_to_none=set_to_none)
        for layer, _ in self._layers:
            layer._record.clear()

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        ready = []
        for (layer, pp), group in zip(self._layers, self.param_groups):
            if all(p.grad is None for p in group["params"]):
                continue
            if any(p.grad is None for p in group["params"]):
                raise RuntimeError("partial projection gradients")
            risk = None
            if layer.q_proj is layer.k_proj:
                if layer._record.get("count") != 1:
                    raise RuntimeError("use zero_grad and one combined backward per tied layer")
                risk = layer._record["risk"]
            ready.append((layer, pp, risk))
        for layer, pp, risk in ready:
            layer._record.clear()
            a, g = _unit(_matrix(pp)), _matrix(pp, True)
            rows = _move(a, g, risk, layer.n_bits, self.state[pp[0].weight])
            _write(pp, rows)
        return loss
