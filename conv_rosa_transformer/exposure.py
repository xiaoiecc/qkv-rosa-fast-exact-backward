"""Empirical crossing measure shared by hard projection layers."""
import ctypes

import torch

from .rosa_core import _library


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
