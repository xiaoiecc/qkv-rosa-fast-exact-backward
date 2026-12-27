"""Paired CPU benchmark. See docs/plane-results.md for the reference checkout."""
import csv
import sys
from time import perf_counter

import torch

import complete_training as training
from conv_rosa_transformer import rank_layer as current
from previous import rank_layer as previous


def timings():
    torch.set_num_threads(1)
    rows = csv.writer(sys.stdout, lineterminator="\n")
    rows.writerow(["batch", "tokens", "channels", "sample", "previous_ms", "rank_ms"])
    for batch, tokens, channels in [(6, 31, 16), (2, 128, 32), (2, 256, 64), (1, 512, 128)]:
        torch.manual_seed(382 + channels)
        shape = (batch, tokens, channels)
        x = torch.randn(shape, requires_grad=True)
        layer = current.RankQKVRosa(channels, 8)
        layers = [layer.q_proj, layer.k_proj, layer.v_proj]
        args = (x, *(m.weight for m in layers), *(m.bias for m in layers))
        g = tuple(torch.randn_like(x) for _ in layers)
        # Same inputs, weights and bit scores. Time the projection backward
        # including device/dtype handling, excluding graph construction.
        def run(module):
            z = module._Project.apply(*args)
            start = perf_counter()
            grad = torch.autograd.grad(z, args, g)
            ms = 1000*(perf_counter()-start)
            assert all(torch.isfinite(v).all() for v in grad)
            return ms
        run(previous)
        run(current)
        for i in range(5):
            order = [previous, current] if i % 2 == 0 else [current, previous]
            pair = {lib: run(lib) for lib in order}
            rows.writerow([*shape, i, pair[previous], pair[current]])
        sys.stdout.flush()


def work_counts():
    """Measure changes in discrete work over training, independently of clocks."""
    from conv_rosa_transformer import rosa_layer
    torch.set_num_threads(1)
    rows = csv.writer(sys.stdout, lineterminator="\n")
    fields = ("stars", "single_visits", "double_visits", "nonzero_pair_rows")
    rows.writerow(["task", "seed", "step", "mean_length", *fields])
    original = rosa_layer._rank_credit

    def counted(cache, grad):
        result = original(cache, grad)
        history.append((cache.lengths.mean(), *(result[-1][k] for k in fields)))
        return result

    rosa_layer._rank_credit = counted
    try:
        for task in ("copy_lm8", "copy_lm4"):
            seed = 1401
            data = [training.make_data(task, seed, 6, step) for step in range(240)]
            valid = training.make_data(task, seed, 128, 1000)
            history = []
            training.train(task, seed, "rank", data, valid)
            assert len(history) == len(data)
            for end in range(30, 241, 30):
                means = [sum(v)/30 for v in zip(*history[end-30:end])]
                rows.writerow([task, seed, end, *means])
            sys.stdout.flush()
    finally:
        rosa_layer._rank_credit = original


def trace():
    """Measure elapsed training time at common checkpoints, one run at a time."""
    torch.set_num_threads(1)
    training.CONFIGS["previous"] = (previous.RankQKVRosa, {})
    methods = ["soft", "previous", "soft_margin", "rank"]
    rows = csv.writer(sys.stdout, lineterminator="\n")
    rows.writerow(["task", "seed", "order", "step", "last15", "seconds"])
    for task in ("copy_lm8", "copy_lm4"):
        for seed in range(1401, 1406):
            data = [training.make_data(task, seed, 6, step) for step in range(240)]
            valid = training.make_data(task, seed, 128, 1000)
            if seed == 1401:
                for order in methods:
                    training.train(task, seed, order, data[:10], valid)
            shift = seed % len(methods)
            for order in methods[shift:] + methods[:shift]:
                history = []
                def record(step, loss, elapsed):
                    history.append((step, loss, elapsed))
                training.train(task, seed, order, data, valid, checkpoint=record)
                rows.writerows((task, seed, order, *item) for item in history)
                sys.stdout.flush()


if __name__ == "__main__":
    if sys.argv[1:] == ["--counts"]:
        work_counts()
    elif sys.argv[1:] == ["--trace"]:
        trace()
    elif len(sys.argv) > 1:
        if "--geometry-control" in sys.argv:
            # Isolate the effect of changing projection geometry. The old
            # layer still uses its own hard operator and one-symbol moment.
            sys.argv.remove("--geometry-control")
            previous._Project = current._Project
            training.CONFIGS["geometry"] = (previous.RankQKVRosa, {})
        else:
            training.CONFIGS["previous"] = (previous.RankQKVRosa, {})
        training.main()
    else:
        timings()
