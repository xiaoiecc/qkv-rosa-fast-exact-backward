"""Ordinary PyTorch adapter to the one batched C++ QKV-ROSA implementation.

Dense projections stay on the tensor device. Packing, exact hard forward,
trust construction, block proposals/replays and all credit/logit/embedding
arithmetic use the standalone C++ API in csrc/training.h. CUDA tensors incur
CPU transfers; this is not a GPU matcher or a promise of GPU throughput.
"""
from __future__ import annotations

import math
import operator
import numpy as np
import torch
import torch.nn as nn
from torch.autograd.function import once_differentiable

if __package__:
    from .perturbation import complete_backward_numpy, _rank_credit, witness_credit_numpy, shift_credit_numpy
    from .native_training import make_options, make_approximation_options, _training_forward_owned, training_backward_numpy
else:
    from perturbation import complete_backward_numpy, _rank_credit, witness_credit_numpy, shift_credit_numpy
    from native_training import make_options, make_approximation_options, _training_forward_owned, training_backward_numpy


def _native_layout(value, b, t, groups, d, *, snapshot=False):
    return value.detach().reshape(b,t,groups,d).permute(0,2,1,3).to(
        device="cpu", dtype=torch.float64, memory_format=torch.contiguous_format, copy=snapshot).numpy()


def _tensor_layout(value, b, t, groups, d, *, dtype, device):
    native = torch.from_numpy(value).permute(0,2,1,3)
    return native.to(device=device, dtype=dtype, memory_format=torch.contiguous_format).reshape(b,t,groups*d)


class _HardQKVRosaFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx,q,k,v,emb0,emb1,n_bits,config,work):
        if q.ndim!=3 or k.shape!=q.shape or v.shape!=q.shape:
            raise ValueError("q, k, v must share [B,T,C]")
        if not all(z.is_floating_point() for z in (q,k,v)):
            raise TypeError("q, k, v must be floating tensors")
        if any(z.device!=q.device or z.dtype!=q.dtype for z in (k,v)):
            raise ValueError("q, k, v must share device and dtype")
        b,t,c=q.shape;d=int(n_bits)
        if not 1<=d<=64 or c==0 or c%d:
            raise ValueError("n_bits must divide positive channels and lie in [1,64]")
        if emb0.shape!=(1,1,c) or emb1.shape!=(1,1,c):
            raise ValueError("embeddings must have shape [1,1,C]")
        if emb0.device!=q.device or emb1.device!=q.device:
            raise ValueError("embeddings must share the logits device")
        groups=c//d
        # On/off exact acceleration never changes framework RNG consumption.
        # First-order/no-MC has no draws, including when acceleration is on.
        seeds=torch.randint(0,2**63-1,(2,),device="cpu").tolist() if (
            config["joint_pairs"]>0 or config["backward_mode"]=="approximate") else (0,0)
        native_config=dict(config)
        backward_mode=native_config.pop("backward_mode")
        approximation_rows=native_config.pop("approximation_rows",32)
        approximation_channels=native_config.pop("approximation_channels",0)
        ctx.margin=native_config["credit_to_logit"]=="margin"
        if ctx.margin:
            native_config["credit_to_logit"]="identity"
        ctx.rank=native_config.pop("rank",False)
        ctx.shift=native_config.pop("shift",False)
        ctx.witness=native_config.pop("witness",False)
        ctx.complete=native_config.pop("complete",False)
        ctx.moment=native_config.pop("moment_weight",0.)
        if ctx.complete:
            ctx.trust=native_config["trust_diagonal"]
            native_config["trust_diagonal"]=0.
        options=make_options(**native_config,proposal_seed=seeds[0],repair_seed=seeds[1])
        arrays=[_native_layout(z,b,t,groups,d,snapshot=True) for z in (q,k,v)]
        e0,e1=[z.detach().reshape(groups,d).to(device="cpu", dtype=torch.float64,
            memory_format=torch.contiguous_format, copy=True).numpy() for z in (emb0,emb1)]
        y,cache,stats=_training_forward_owned(*arrays,e0,e1,options=options,
            backward_mode=backward_mode,approximation_rows=approximation_rows,
            approximation_channels=approximation_channels)
        ctx.cache,ctx.work,ctx.shape=cache,work,(b,t,groups,d)
        ctx.save_for_backward(q,k,v,emb0,emb1)
        work.update(stats)
        return _tensor_layout(y,b,t,groups,d,dtype=emb1.dtype,device=q.device)

    @staticmethod
    @once_differentiable
    def backward(ctx,grad_y):
        q,k,v,emb0,emb1=ctx.saved_tensors
        b,t,groups,d=ctx.shape
        gy=_native_layout(grad_y,b,t,groups,d)
        if not np.isfinite(gy).all():
            # Let a normal GradScaler detect overflow and skip the update.
            return tuple(torch.full_like(z,float("nan")) for z in (q,k,v,emb0,emb1))+(None,)*3
        if ctx.shift:
            grads=shift_credit_numpy(ctx.cache,gy)
        elif ctx.witness:
            grads=witness_credit_numpy(ctx.cache,gy)
        elif ctx.rank:
            grads=_rank_credit(ctx.cache,gy)
        elif ctx.complete:
            grads=complete_backward_numpy(ctx.cache,gy,trust_diagonal=ctx.trust,moment_weight=ctx.moment)
        else:
            grads=training_backward_numpy(ctx.cache,gy)
        gq,gk,gv,ge0,ge1,stats=grads
        if ctx.margin:
            # Unit peak slope at tau=1, with more emphasis
            # on logits close to a change of sign. The two bit values have
            # already been oriented by the identity mapper.
            tau=ctx.cache.options.tau
            for dz,z in zip((gq,gk,gv),(ctx.cache.q_logits,ctx.cache.k_logits,ctx.cache.v_logits)):
                with np.errstate(over="ignore"):
                    dz *= (1./tau)/np.square(1.+4.*np.abs(z)/tau)
        ctx.work["backward"]=stats
        gradients=[_tensor_layout(a,b,t,groups,d,dtype=z.dtype,device=z.device)
                   for a,z in zip((gq,gk,gv),(q,k,v))]
        gradients += [torch.from_numpy(a).reshape(1,1,groups*d).to(dtype=z.dtype,device=z.device)
                      for a,z in zip((ge0,ge1),(emb0,emb1))]
        return tuple(gradients)+(None,)*3


class NBitQKVRosa(nn.Module):
    """Hard QKV-ROSA, with first/second credit and exact acceleration switches.

    ``credit_order="first"`` is the original single-bit linear finite credit.
    ``credit_order="second"`` (default) adds an output-diameter trust penalty
    and at most one independent joint-bit block per stream. The diagonal is a
    trust model, not an automatically recovered loss Hessian. The interface
    remains one model forward and one loss.backward(), with no special optimizer.

    ``credit_order="full_second"`` evaluates every mixed bit effect and
    averages the conditional changes using local partner weights. It uses
    no pair sampling. The optional ``credit_to_logit="margin"`` chain is
    available to every order. A positive moment_weight adds dense joint
    credit from the one-symbol model described in docs/complete-pairs.md.

    The original first and selected orders use the interval engine. Its fixed-width
    bound is soft-O(T**2) worst-case time with a fixed joint budget. Complete credit
    uses exact routes with FFT/reassociated numerical sums where profitable;
    it is not a bitwise reproduction of an older accumulation order.

    ``randomized=True`` (default) enables full-key verified lookup caching.
    It changes work, never credit or joint proposals. ``randomized=False``
    disables that cache without selecting a different algorithm.

    ``backward_mode="approximate"`` is a separate, explicit noisy option.
    Full deletion and a one-symbol repair control leave a stratified residual
    estimator, with ``approximation_rows`` as the per-stream budget. A positive
    ``approximation_channels`` instead uses fixed-size PPS on centered numeric
    features of the full route structure; the empty indicator stays complete
    and the row budget is unused. V, embeddings and selected joint corners
    remain fully evaluated. Estimators are unbiased in real arithmetic but
    have no universal relative-error or convergence guarantee.

    All arithmetic after dense projections uses the batched C++ engine.
    Parameters/state names are unchanged. Save configuration with weights.
    Gradients in second-order mode depend on incoming g and are generally not
    additive across separately backpropagated losses; positive scaling works.
    The hard-credit path explicitly does not support double autograd.
    """
    def __init__(self,channels:int,n_bits:int,init_emb1:float=1.0,bias:bool=True,
                 tau:float=1.0,credit_to_logit:str="bernoulli",*,
                 credit_order:str="second",randomized:bool=True,
                 backward_mode:str="exact",approximation_rows:int=32,approximation_channels:int=0,
                 joint_pairs:int|None=None,joint_rows:int=32,
                 trust_diagonal:float|None=None,joint_row_selection:str="active",
                 stochastic_values:bool=False,
                 training_rule:str="hard_credit",moment_weight:float=0.):
        super().__init__()
        channels,n_bits=operator.index(channels),operator.index(n_bits)
        if channels<=0 or not 1<=n_bits<=64 or channels%n_bits:
            raise ValueError("n_bits must lie in [1,64] and divide positive channels")
        if not isinstance(stochastic_values,bool):
            raise TypeError("stochastic_values must be bool")
        if stochastic_values or training_rule!="hard_credit":
            raise ValueError("experimental stochastic V/output mixtures are not production training rules")
        self.moment_weight=float(moment_weight)
        if not math.isfinite(self.moment_weight) or self.moment_weight<0.:
            raise ValueError("moment_weight must be finite and nonnegative")
        if self.moment_weight and credit_order!="full_second":
            raise ValueError("the route moment requires full_second")
        if credit_order=="full_second" and backward_mode!="exact":
            raise ValueError("full_second requires complete evaluation")
        if credit_order=="full_second":
            if joint_pairs not in (None,0):
                raise ValueError("full_second has no pair sampling budget")
            joint_pairs=0
            if trust_diagonal is None:
                trust_diagonal=0.
        options=make_options(credit_order="second" if credit_order=="full_second" else credit_order,
            randomized=randomized,tau=tau,
            credit_to_logit="identity" if credit_to_logit=="margin" else credit_to_logit,
            joint_pairs=joint_pairs,joint_rows=joint_rows,
            trust_diagonal=trust_diagonal,joint_row_selection=joint_row_selection)
        make_approximation_options(backward_mode=backward_mode,approximation_rows=approximation_rows,
            approximation_channels=approximation_channels)
        self.backward_mode=backward_mode;self.approximation_rows=operator.index(approximation_rows)
        self.approximation_channels=operator.index(approximation_channels)
        self.channels,self.n_bits=channels,n_bits;self.groups=channels//n_bits
        self.credit_order,self.randomized=credit_order,bool(randomized)
        self.tau,self.credit_to_logit=float(options.tau),credit_to_logit
        self.joint_pairs,self.joint_rows=int(options.joint_pairs),int(options.joint_rows)
        self.trust_diagonal=float(options.trust_diagonal)
        self.joint_row_selection=joint_row_selection
        self.stochastic_values=False;self.training_rule="hard_credit"
        self.last_forward_work=None
        self.q_proj=nn.Linear(channels,channels,bias=bias)
        self.k_proj=nn.Linear(channels,channels,bias=bias)
        self.v_proj=nn.Linear(channels,channels,bias=bias)
        self.o_proj=nn.Linear(channels,channels,bias=bias)
        self.emb0=nn.Parameter(torch.zeros(1,1,channels))
        self.emb1=nn.Parameter(torch.full((1,1,channels),float(init_emb1)))

    def _hard_rosa_from_qkv(self,q,k,v):
        complete=self.training and self.credit_order=="full_second"
        config=dict(complete=complete,moment_weight=self.moment_weight,
            credit_order=self.credit_order if self.training and not complete else "first",
            randomized=self.randomized,tau=self.tau,credit_to_logit=self.credit_to_logit,
            joint_pairs=self.joint_pairs if self.training else 0,joint_rows=self.joint_rows,
            trust_diagonal=self.trust_diagonal if self.training else 0.,
            joint_row_selection=self.joint_row_selection,
            backward_mode=self.backward_mode if self.training else "exact",
            approximation_rows=self.approximation_rows,approximation_channels=self.approximation_channels)
        self.last_forward_work={}
        return _HardQKVRosaFn.apply(q,k,v,self.emb0,self.emb1,self.n_bits,config,self.last_forward_work)

    def forward(self,x):
        if x.ndim!=3 or x.size(-1)!=self.channels:
            raise ValueError("x must have shape [B,T,C]")
        return self.o_proj(self._hard_rosa_from_qkv(self.q_proj(x),self.k_proj(x),self.v_proj(x)))


NBitQKVRosaCpp=NBitQKVRosa
NBitQKVRosaForward=NBitQKVRosa
NBitQKVRosaForwardCpp=NBitQKVRosa
__all__=["NBitQKVRosa","NBitQKVRosaCpp","NBitQKVRosaForward","NBitQKVRosaForwardCpp"]
