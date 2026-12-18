"""Check and summarize the serial benchmark data."""
from pathlib import Path
import csv
from statistics import mean, median, geometric_mean as gm
from math import isfinite

ROOT = Path(__file__).parent / 'results'


def data(filename):
    with (ROOT / filename).open() as f:
        return list(csv.DictReader(f))


def kernels():
    rows = data('erasure-kernel.csv')
    cases = [('random', n, b) for n in (128, 1024, 4096)
             for b in (1, 2, 4, 8, 12, 16, 32, 64)]
    cases += [(kind, 128, b) for kind in ('aligned', 'imperfect', 'periodic', 'constant')
              for b in (4, 8)]
    expected = {(k, n, b, seed) for k, n, b in cases for seed in range(83000, 83005)}
    actual = {(r['mode'], int(r['tokens']), int(r['bits']), int(r['seed'])) for r in rows}
    assert len(rows) == len(expected) and expected == actual
    speed = []
    print('## One stream, backward bit scores\n')
    print('| Input | T | Bits | Previous ms | Current ms | Speedup | Maps before / after |')
    print('|---|---:|---:|---:|---:|---:|---:|')
    for k, n, b in cases:
        hits = [r for r in rows if r['mode'] == k and int(r['tokens']) == n and int(r['bits']) == b]
        x, y, m, z = [median(float(r[f]) for r in hits)
                      for f in ('previous_ms', 'rank_ms', 'old_maps', 'new_maps')]
        assert all(isfinite(v) and v > 0 for v in (x, y, m, z))
        speed.append(x/y)
        print(f'| {k} | {n} | {b} | {x:.3f} | {y:.3f} | {x/y:.2f}× | {m/z:.2f}× |')
    print()
    error = max(float(r['max_abs_error']) for r in rows)
    print(f'The random grid has a geometric mean speedup of {gm(speed[:24]):.2f}× '
          f'and {sum(v>1 for v in speed[:24])}/24 faster cells. '
          f'Across all {len(rows)} inputs the largest absolute credit discrepancy '
          f'is {error:.3g}.\n')


def short_calls():
    rows = data('erasure-short.csv')
    assert len(rows) == 40
    print('## Follow-up on short random streams, T = 128\n')
    print('| Bits | Previous ms | Current ms | Speedup |')
    print('|---|---:|---:|---:|')
    for b in (1, 2, 4, 8, 12, 16, 32, 64):
        select = [r for r in rows if (r['mode'], int(r['tokens']), int(r['bits'])) == ('random', 128, b)]
        assert len(select) == 5 and {int(r['seed']) for r in select} == set(range(83000, 83005))
        x, y = [median(float(r[k]) for r in select) for k in ('previous_ms', 'rank_ms')]
        print(f'| {b} | {x:.3f} | {y:.3f} | {x/y:.2f}× |')
    print()


def training():
    rows = data('erasure-training.csv')
    tasks = ('copy_lm8', 'copy_lm4', 'retrieval', 'retrieval_classification',
             'dense_retrieval', 'context_recall', 'periodic_copy')
    methods = ('previous', 'rank', 'soft_margin', 'soft')
    runs = {(r['task'], int(r['seed']), r['method']): r for r in rows}
    seeds = range(1501, 1504)
    assert len(rows) == len(runs) and set(runs) == {
        (task, s, m) for task in tasks for s in seeds for m in methods}
    print('## Full training time in seconds for 240 steps\n')
    print('| Task | Previous | Current | Narrow Soft | Default Soft | Previous / current |')
    print('|---|---:|---:|---:|---:|---:|')
    changed = []
    for t in tasks:
        for s in seeds:
            a, b = [runs[t, s, m] for m in methods[:2]]
            if any(a[k] != b[k] for k in a if k not in ('method', 'seconds')):
                changed.append((t, s))
        p, r, n, d = [median(float(runs[t, s, m]['seconds']) for s in seeds) for m in methods]
        print(f'| {t} | {p:.3f} | {r:.3f} | {n:.3f} | {d:.3f} | {p/r:.2f}× |')
    print(f'\n{len(runs)//4-len(changed)}/21 paired trajectories match in all recorded '
          'loss blocks, validation loss and accuracy.\n')
    for t, s in changed:
        x, y = [float(runs[t, s, m]['last15']) for m in methods[:2]]
        print(f'* {t} seed {s} had last-15 means {x:.9g} and {y:.9g}.')
    print('## Mean loss over the last 15 steps, timing seeds only\n')
    print('| Task | Previous | Current | Narrow Soft | Default Soft |')
    print('|---|---:|---:|---:|---:|')
    for t in tasks:
        losses = [mean(float(runs[t, s, m]['last15']) for s in seeds) for m in methods]
        print(f'| {t} | ' + ' | '.join(f'{x:.5f}' for x in losses) + ' |')
    print()


def thresholds():
    rows = data('erasure-thresholds.csv')
    print('## Time to a trailing 15-step loss of at most 1.00\n')
    print('| Task | Method | Reached | Median step | Median seconds |')
    print('|---|---|---:|---:|---:|')
    assert len(rows) == 2 * 2 * 5 * 23
    for t in ('copy_lm8', 'copy_lm4'):
        for method, label in [('rank', 'Current'), ('soft_margin', 'Narrow Soft')]:
            times, steps = [], []
            for s in range(1401, 1406):
                trace = [r for r in rows if (r['task'], r['method'], int(r['seed'])) == (t, method, s)]
                assert [int(r['step']) for r in trace] == list(range(20, 241, 10))
                assert all(float(a['seconds']) < float(b['seconds']) for a, b in zip(trace, trace[1:]))
                hit = next((r for r in trace if float(r['last15']) <= 1.), None)
                times.append(float(hit['seconds']) if hit else float('inf'))
                steps.append(int(hit['step']) if hit else float('inf'))
            print(f'| {t} | {label} | {sum(map(isfinite, times))}/5 | '
                  f'{median(steps)} | {median(times):.3f} |')
    print()


def raw_products():
    old_new = [data('erasure-' + k + '.csv') for k in ('first', 'product')]
    print('## First-only and complete product calls\n')
    print('| Input | T | Bits | First old ms | First new ms | Speedup | '
          'Product old ms | Product new ms | Speedup |')
    print('|---|---:|---:|---:|---:|---:|---:|---:|---:|')
    cases = [('random', 4096, b) for b in (1, 2, 4, 8, 12, 16, 32, 64)]
    cases += [(mode, 128, b) for mode in ('aligned', 'imperfect', 'periodic', 'constant')
              for b in (4, 8)]
    for mode, t, b in cases:
        cells = []
        for source in old_new:
            select = [r for r in source if (r['mode'], int(r['tokens']), int(r['bits'])) == (mode, t, b)]
            assert len(select) == 5 and {int(r['seed']) for r in select} == set(range(83000, 83005))
            x, y = [median(float(r[k]) for r in select) for k in ('previous_ms', 'rank_ms')]
            cells.extend([f'{x:.3f}', f'{y:.3f}', f'{x/y:.2f}×'])
        print(f'| {mode} | {t} | {b} | ' + ' | '.join(cells) + ' |')
    print()


def work():
    old = data('plane-work.csv')
    new = data('erasure-work.csv')
    print('## Mean maps per step during training, seed 1401\n')
    print('| Model | Last step of block | Previous | Current | Ratio |')
    print('|---|---:|---:|---:|---:|')
    assert len(old) == len(new) == 16
    for x, y in zip(old, new):
        assert all(x[k] == y[k] for k in ('task', 'seed', 'step', 'mean_length', 'nonzero_pair_rows'))
        a, b = float(x['stars']), float(y['stars'])
        if int(y['step']) in (30, 120, 240):
            print(f"| {x['task']} | {x['step']} | {a:.1f} | {b:.1f} | {a/b:.2f}× |")
    print()


if __name__ == '__main__':
    kernels()
    short_calls()
    training()
    thresholds()
    raw_products()
    work()
