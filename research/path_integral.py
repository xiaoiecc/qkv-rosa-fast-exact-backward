"""Differentiate the uniform integral of actual hard row losses along a segment."""
import numpy as np
import torch

from conv_rosa_transformer.projection_path import projection_path


def mean_loss(start, end, n_bits, row_loss, *, direction=None):
    """Mean over path time of the sum of row_loss(sign_codes, row_indices).

    Returns an autograd scalar. Away from ties this gives both endpoint
    gradients. Ties are synchronous by default, so the pullback is valid
    only on variations that preserve their common time to first order.
    For splitting ties pass direction=(d_start, d_end) and contract the
    gradients with that direction for the right directional derivative.
    Such a contraction can be nonlinear in direction at a tie.

    Use finite, nonzero CPU endpoints [3,B,T,C]. For scalar loss values
    without endpoint derivatives projection_path also handles zeros.
    """
    if (start.shape != end.shape or start.ndim != 4 or start.size(0) != 3
            or min(start.shape) < 1 or start.numel() >= 2**31):
        raise ValueError('expected matching [3,B,T,C] endpoints')
    for x in (start, end):
        if x.device.type != 'cpu' or x.dtype not in (torch.float32, torch.float64):
            raise ValueError('expected float32 or float64 CPU tensors')
        if not torch.isfinite(x).all() or (x == 0).any():
            raise ValueError('endpoint derivatives require finite nonzero logits')
    flip = (start > 0) != (end > 0)
    a, b = start[flip].double(), end[flip].double()
    time = a/(a-b)
    t = time.detach()
    velocity = torch.zeros_like(t)
    if direction is not None:
        da, db = direction
        for d in (da, db):
            if d.shape != start.shape or d.device.type != 'cpu' or not torch.isfinite(d).all():
                raise ValueError('invalid endpoint tangent')
        velocity = ((1-t)*da[flip]+t*db[flip])/(a-b).detach()
        if not torch.isfinite(velocity).all():
            raise ValueError('non-finite crossing velocity')

    # As epsilon goes to zero from above, crossings sort first by time
    # then by velocity. All remaining ties can be processed simultaneously.
    order = torch.from_numpy(np.lexsort((velocity.detach().numpy(), t.numpy())))
    pairs = torch.stack((t[order], velocity.detach()[order]), dim=1)
    _, group, sizes = torch.unique_consecutive(pairs, dim=0, return_inverse=True, return_counts=True)
    count = len(sizes)
    if count >= 2**24:
        raise OverflowError('float32 rank encoding supports fewer than 2**24 event groups')
    # Average over a tied block. On the specified tangent all its times
    # have identical derivatives. No intermediate loss within the block
    # affects either the integral or its right derivative.
    times = time.new_zeros(count).index_add(0, group, time[order])/sizes
    rank = torch.empty_like(group)
    rank[order] = group+1
    # Encode each distinct group by a rational k/(count+1) with exact
    # integer endpoints. Only the native record order is used below.
    with torch.no_grad():
        x = start.sign().float().contiguous()
        y = end.sign().float().contiguous()
        x[flip] *= rank
        y[flip] *= count+1-rank
        path = projection_path(x, y, n_bits)
    values = row_loss(path.signs, path.row)
    profile = path.profile(values)
    index = (profile.times*(count+1)).round().long()-1
    return values[:path.base].double().sum() + torch.dot(1-times[index], profile.delta.diff())
