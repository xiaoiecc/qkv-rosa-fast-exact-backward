"""All single-bit coefficients and the mixed finite-difference product."""
import ctypes
import numpy as np
if __package__:
    from .native_training import TrainingCache, _library, _pointers
    from .rosa_core import _array
else:
    from native_training import TrainingCache, _library, _pointers
    from rosa_core import _array


def perturbation_numpy(cache, grad_y, direction=None):
    """Return (first, mixed @ direction, stats) in physical flip coordinates.

    The arrays use [batch, group, 3, time, bit] in Q/K/V order. The function
    being differenced is sum(grad_y * hard_output), holding grad_y fixed.
    Work counters count erasure maps (stars), unique inspected endpoints
    (single_visits), proposed two-repair records (double_visits), and
    nonzero unordered mixed contributions before reduction over time.
    A missing direction requests just the complete first differences.
    """
    return _contract(cache, grad_y, direction, None)


def complete_backward_numpy(cache, grad_y, *, trust_diagonal=0., moment_weight=0.):
    """All-pair local training credit, with normalized partner weights.

    Use a cache from training_forward_numpy with credit_order="first".
    This applies the cache's temperature and logit mapping. The trust term
    acts on route changes only. Embeddings retain the hard forward adjoint.
    """
    trust = float(trust_diagonal)
    if not np.isfinite(trust) or trust < 0.:
        raise ValueError("trust_diagonal must be finite and nonnegative")
    moment = float(moment_weight)
    if not np.isfinite(moment) or moment < 0.:
        raise ValueError("moment_weight must be finite and nonnegative")
    return _contract(cache, grad_y, None, trust, moment)


def _rank_credit(cache, grad_y):
    """Oriented bit credits before the crossing-order projection."""
    if not cache.options.logit_mode:
        raise ValueError("rank credit requires the identity bit mapping")
    return _contract(cache, grad_y, None, 0., 1., symmetric=True)


def _contract(cache, grad_y, direction, trust, moment=0., symmetric=False):
    if not isinstance(cache, TrainingCache):
        raise TypeError("cache must come from training_forward_numpy")
    grad = _array(grad_y, np.float64)
    if grad.shape != cache.q_logits.shape or not np.isfinite(grad).all():
        raise ValueError("grad_y must be finite and match cached logits")
    batch, groups, n, bits = grad.shape
    shape = (batch, groups, 3, n, bits)
    linear = np.zeros(shape, dtype=np.float64)
    product = None
    if direction is not None:
        direction = _array(direction, np.float64)
        if direction.shape != shape or not np.isfinite(direction).all():
            raise ValueError("direction must be finite with shape [B,G,3,T,D]")
        product = np.zeros_like(linear)
    extra = [None] * 6
    if trust is not None:
        if cache.approximation is not None or cache.options.credit_order != 1:
            raise ValueError("complete training uses an exact first-order forward cache")
        ge0, ge1 = np.zeros_like(cache.emb0), np.zeros_like(cache.emb1)
        extra = [ctypes.byref(cache.options), *_pointers((cache.q_logits, cache.k_logits,
                                                        cache.v_logits, ge0, ge1))]
    counts = np.zeros(4, dtype=np.uint64)
    fn = _library().rosa_perturbation
    fn.argtypes = ([ctypes.c_int] * 3 + [ctypes.c_void_p] * 12 +
                   [ctypes.c_int] + [ctypes.c_void_p] * 6 + [ctypes.c_double] * 2 + [ctypes.c_int])
    fn.restype = ctypes.c_int
    arrays = (cache.q, cache.k, cache.v_bits, grad, cache.emb0, cache.emb1,
              cache.lengths, cache.routes, direction, linear, product, counts)
    code = fn(batch * groups, n, bits, *_pointers(arrays), groups, *extra, trust or 0., moment, symmetric)
    if code:
        raise RuntimeError(f"finite differences failed with code {code}")
    keys = ("stars", "single_visits", "double_visits", "nonzero_pair_rows")
    stats = dict(zip(keys, map(int, counts)))
    if trust is not None:
        return linear[:, :, 0], linear[:, :, 1], linear[:, :, 2], ge0, ge1, stats
    return linear, product, stats


def witness_credit_numpy(cache, grad_y):
    """Sign scores for the expected suffix witness ratio, plus hard embedding adjoints.

    Uses a hard first-order training cache with identity bit coordinates.
    The returned Q/K/V arrays are in [batch, group, time, bit] order.
    This is a surrogate for the hard winner. See docs/witness.md.
    """
    if not isinstance(cache, TrainingCache):
        raise TypeError("cache must come from training_forward_numpy")
    if cache.approximation is not None or cache.options.credit_order != 1 or not cache.options.logit_mode:
        raise ValueError("witness credit requires an exact first-order cache with identity mapping")
    grad = _array(grad_y, np.float64)
    if grad.shape != cache.q_logits.shape or not np.isfinite(grad).all():
        raise ValueError("grad_y must be finite and match cached logits")
    batch, groups, n, bits = grad.shape
    out = np.zeros((batch, groups, 3, n, bits), dtype=np.float64)
    ge0, ge1 = np.zeros_like(cache.emb0), np.zeros_like(cache.emb1)
    counts = np.zeros(2, dtype=np.uint64)
    fn = _library().rosa_witness_credit
    fn.argtypes = [ctypes.c_int]*4 + [ctypes.c_void_p]*10
    fn.restype = ctypes.c_int
    arrays = (cache.q, cache.k, cache.v_bits, grad, cache.emb1, cache.routes, out, ge0, ge1, counts)
    code = fn(batch*groups, groups, n, bits, *_pointers(arrays))
    if code:
        raise RuntimeError(f"witness contraction failed with code {code}")
    stats = dict(zip(("equal_blocks", "neighbor_blocks"), map(int, counts)))
    return out[:, :, 0], out[:, :, 1], out[:, :, 2], ge0, ge1, stats


def shift_credit_numpy(cache, grad_y):
    """Sign scores for the shared-shift distribution, plus hard embedding adjoints.

    Uses a hard first-order training cache with identity bit coordinates.
    The returned Q/K/V arrays are in [batch, group, time, bit] order.
    Each relative shift uses its actual hard winner. The projected
    training rule is nonlinear in grad_y. See docs/shift.md.
    """
    if not isinstance(cache, TrainingCache):
        raise TypeError("cache must come from training_forward_numpy")
    if cache.approximation is not None or cache.options.credit_order != 1 or not cache.options.logit_mode:
        raise ValueError("shift credit requires an exact first-order cache with identity mapping")
    grad = _array(grad_y, np.float64)
    if grad.shape != cache.q_logits.shape or not np.isfinite(grad).all():
        raise ValueError("grad_y must be finite and match cached logits")
    batch, groups, n, bits = grad.shape
    out = np.zeros((batch, groups, 3, n, bits), dtype=np.float64)
    ge0, ge1 = np.zeros_like(cache.emb0), np.zeros_like(cache.emb1)
    counts = np.zeros(2, dtype=np.uint64)
    fn = _library().rosa_shift_credit
    fn.argtypes = [ctypes.c_int]*4 + [ctypes.c_void_p]*11
    fn.restype = ctypes.c_int
    arrays = (cache.q, cache.k, cache.v_bits, grad, cache.emb0, cache.emb1, cache.routes, out, ge0, ge1, counts)
    code = fn(batch*groups, groups, n, bits, *_pointers(arrays))
    if code:
        raise RuntimeError(f"shift contraction failed with code {code}")
    stats = dict(zip(("difference_hits", "winner_changes"), map(int, counts)))
    return out[:, :, 0], out[:, :, 1], out[:, :, 2], ge0, ge1, stats
