"""Hard QKV output changes along one affine segment, with no sign surrogate."""
import ctypes
from dataclasses import dataclass
import operator

import torch

from .rosa_core import _library


@dataclass(frozen=True)
class LossProfile:
    """Summed row loss relative to the start, before and after each event."""
    times: torch.Tensor
    delta: torch.Tensor

    def mean_change(self):
        """Uniform integral over the segment, including joint terms of all orders."""
        return torch.dot(1. - self.times, self.delta.diff())

    def minimum_index(self):
        """Last minimum, so a flat profile preserves the original proposal."""
        return len(self.times) - int(self.delta.flip(0).argmin())

    def step(self):
        """Endpoint or interior representative of a minimum-loss interval."""
        j = self.minimum_index()
        if j == len(self.times):
            return 1.
        left = float(self.times[j-1]) if j else 0.
        return (left + float(self.times[j])) / 2


@dataclass(frozen=True)
class ProjectionPath:
    """Sparse changes of whole rows. The first B*T records hold the initial state.

    row is a flattened (batch, token) index. prev points to the preceding
    record of this row, or -1 at the initial state. signs are ±1 for a
    payload and 0 for a miss. The first dimension indexes records.
    """
    time: torch.Tensor
    row: torch.Tensor
    prev: torch.Tensor
    signs: torch.Tensor
    flips: int
    crossings: int
    refreshed: int
    base: int

    def values(self, emb0, emb1):
        """Apply per-channel embeddings to every record before the output projection."""
        return torch.where(self.signs == 0, emb0.reshape(-1), self.signs*emb1.reshape(-1))

    def profile(self, loss):
        """One scalar per record, for a sum of row-separable losses.

        Divide by the fixed batch/token count upstream for a mean loss.
        A second sequence mixer downstream generally violates separability.
        """
        if loss.shape != self.row.shape or loss.device.type != "cpu" or not loss.is_floating_point():
            raise ValueError("provide a floating CPU loss vector with one entry per record")
        if not torch.isfinite(loss).all():
            raise ValueError("non-finite record loss")
        tail = slice(self.base, None)
        values = loss.double()
        jumps = values[tail] - values[self.prev[tail]]
        times, counts = torch.unique_consecutive(self.time[tail], return_counts=True)
        ends = counts.cumsum(0) - 1
        delta = torch.cat((values.new_zeros(1), jumps.cumsum(0)[ends]))
        return LossProfile(times, delta)


@torch.no_grad()
def projection_path(start, end, n_bits):
    """Trace affine CPU float32 Q/K/V endpoints of shape [3, batch, time, channels].

    All flips at the same binary64 crossing time are applied together.
    The trace covers the original endpoints (zero is negative) and the open
    intervals between crossings. Isolated states exactly on interior
    boundaries are excluded. The supplied endpoint logits define the segment.
    """
    bits = operator.index(n_bits)
    if start.ndim != 4 or start.size(0) != 3 or end.shape != start.shape:
        raise ValueError("expected matching [3,B,T,C] endpoints")
    _, batch, length, channels = start.shape
    if min(start.shape) <= 0 or not 1 <= bits <= 64 or channels % bits or start.numel() >= 2**31:
        raise ValueError("invalid shape or bit width")
    if any(x.device.type != "cpu" or x.dtype != torch.float32 or x.layout != torch.strided
           for x in (start, end)):
        raise ValueError("expected strided CPU float32 endpoints")
    start, end = (x.resolve_neg().contiguous() for x in (start, end))
    fn = _library().rosa_projection_path
    fn.argtypes = [ctypes.c_int]*4 + [ctypes.c_void_p]*2 + [ctypes.c_int] + [ctypes.c_void_p]*5
    fn.restype = ctypes.c_int
    base = batch*length
    capacity = 2*base
    stats = start.new_empty(3, dtype=torch.int64)
    while capacity < 2**31:
        times = start.new_empty(capacity, dtype=torch.float64)
        rows = start.new_empty(capacity, dtype=torch.int32)
        prev = torch.empty_like(rows)
        signs = start.new_empty((capacity, channels), dtype=torch.int8)
        count = fn(batch, length, channels, bits, start.data_ptr(), end.data_ptr(), capacity,
                   times.data_ptr(), rows.data_ptr(), prev.data_ptr(), signs.data_ptr(), stats.data_ptr())
        if count == 0:
            capacity *= 2
            continue
        if count == -2:
            raise ValueError("non-finite endpoint")
        if count < 0:
            raise RuntimeError(f"native projection path failed with code {count}")
        return ProjectionPath(times[:count], rows[:count], prev[:count], signs[:count],
                              *stats.tolist(), base)
    raise OverflowError("path exceeds int32 record limit")
