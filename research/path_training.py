"""One finite-step rule for the last hard ROSA layer, plus benchmark adapters."""
import torch
import torch.nn.functional as F

from conv_rosa_transformer.projection_path import projection_path


def projections(layer):
    return layer.q_proj, layer.k_proj, layer.v_proj


@torch.no_grad()
def snapshot(layer):
    """Call just before optimizer.step(). Tied projections share one snapshot."""
    return {p: p.clone() for mod in dict.fromkeys(projections(layer)) for p in mod.parameters()}


def endpoints(layer, features, old):
    start = torch.stack([F.linear(features, old[m.weight], old.get(m.bias)) for m in projections(layer)])
    end = torch.stack([m(features) for m in projections(layer)])
    return start, end


@torch.no_grad()
def row_steps(start, end, s):
    """Reproduce the selected sign pattern, allowing a distinct step per affine row.

    A channel with no further crossing can take its full update. Otherwise
    use the center of its interval. For an exact internal tie choose the
    state just to the left, consistently across all channels.
    """
    if s == 1.:
        return start.new_ones((3, start.size(-1)))
    x, y = start.flatten(1, 2), end.flatten(1, 2)
    changes = (x > 0) != (y > 0)
    x, y = x.abs().double(), y.abs().double()
    times = x/(x+y)
    low = torch.where(changes & (times < s), times, 0.).amax(1)
    high = torch.where(changes & (times >= s), times, torch.inf).amin(1)
    return ((low+high)*.5).clamp_max(1.).to(start)


@torch.no_grad()
def accept(layer, old, steps):
    seen = set()
    for mod, step in zip(projections(layer), steps):
        for p in mod.parameters():
            if p not in seen:
                p.copy_(torch.lerp(old[p], p, step.reshape(-1, *([1]*(p.ndim-1)))))
                seen.add(p)


@torch.no_grad()
def refine(layer, old, features, row_loss):
    """After AdamW, hold the new inputs and all non-QKV parameters fixed.

    row_loss(values, row_ids) returns a vector with one scalar per pre-O
    record. It must be deterministic and separable over flattened B*T rows.
    The optimizer state remains that of the proposal.
    """
    a, b = endpoints(layer, features, old)
    path = projection_path(a, b, layer.n_bits)
    if len(path.row) == path.base:
        return 1.
    loss = row_loss(path.values(layer.emb0, layer.emb1), path.row)
    s = path.profile(loss).step()
    if s < 1.:
        accept(layer, old, row_steps(a, b, s))
    return s


def layer_of(m):
    return m.blocks[-1].rosa if hasattr(m, 'blocks') else m.rosa


@torch.no_grad()
def objective(m, x, y, task):
    """Recompute the fixed input and return unreduced per-row losses for this study."""
    layer = layer_of(m)
    n = x.shape[1]
    if hasattr(m, 'blocks'):
        h = m.tok_emb(x) + m.pos_emb(torch.arange(n))
        for block in m.blocks[:-1]:
            h = block(h)
        block = m.blocks[-1]
        features = block.norm1(h)
        conv = block.conv(features)

        def loss(u, i):
            z = h.flatten(0, 1)[i] + layer.o_proj(u) + conv.flatten(0, 1)[i]
            z = z + block.ffn(block.norm2(z))
            return F.cross_entropy(m.lm_head(m.norm_f(z)), y.flatten()[i], reduction='none')

        return features, loss
    if hasattr(m, 'stem'):
        x = m.stem(x)
    begin = n-1 if task.startswith('retrieval') else getattr(m, 'bank', 0)

    def loss(u, i):
        pred = m.head(layer.o_proj(u))
        active = i % n >= begin
        site = (i//n)*(n-begin) + (i % n - begin).clamp_min(0)
        target = y.reshape(-1, y.size(-1))[site]
        if task == 'retrieval_classification':
            ids = ((target > 0).long()*(1 << torch.arange(target.shape[-1]))).sum(-1)
            return F.cross_entropy(pred, ids, reduction='none')*active
        return .5*(pred-target).square().sum(-1)*active

    return x, loss
