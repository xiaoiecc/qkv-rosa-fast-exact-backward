"""Audit the paired data and print the tables used in docs/plane-results.md."""
from collections import defaultdict
import csv
from pathlib import Path
from statistics import median

import numpy as np

from report_crossings import TASKS, METRICS, table

ROOT = Path(__file__).parent / 'results'
METHODS = ('soft', 'soft_margin', 'previous', 'geometry', 'rank')


def load(label, methods, seeds, steps):
    rows = {}
    with (ROOT / ('plane-' + label + '.csv')).open() as f:
        for r in csv.DictReader(f):
            key = (r['task'], int(r['seed']), r['order'])
            blocks = [float(r['step%d' % i]) for i in range(10, steps+1, 10)]
            values = [float(r[k]) for k in (*METRICS, 'accuracy', 'seconds')]
            if key in rows or not np.isfinite(values).all() or not np.isclose(
                    values[0], np.mean(blocks), atol=1e-8, rtol=1e-7):
                raise ValueError(key)
            rows[key] = values
    expected = {(t, s, m) for t in TASKS for s in seeds for m in methods}
    if rows.keys() != expected:
        raise ValueError(rows.keys() ^ expected)
    return {t: {m: np.array([rows[t, s, m] for s in seeds]) for m in methods} for t in TASKS}


def report():
    data = load('training', METHODS, range(1201, 1213), 240)
    for label, metric in [('Steps 226–240', 'last15'), ('Steps 1–240', 'train'),
                          ('Final validation loss', 'validation')]:
        print('### ' + label + '\n')
        table(data, metric)
    print('### Paired tail-loss differences\n')
    print('| Task | Reference | Wins | Difference | 95% interval |')
    print('|---|---|---:|---:|---:|')
    rng = np.random.default_rng(14890)
    for t, a in data.items():
        idx = rng.integers(0, 12, size=(50000, 12))
        for ref in METHODS[:-1]:
            d = a['rank'][:, 1] - a[ref][:, 1]
            lo, hi = np.quantile(d[idx].mean(1), [.025, .975])
            print(f'| {t} | {ref} | {(d<0).sum()}/12 | {d.mean():+.5g} | [{lo:+.5g}, {hi:+.5g}] |')
    print()


def timing():
    data = load('timing', ('soft', 'soft_margin', 'previous', 'rank'), range(1301, 1304), 60)
    print('### Training seconds for 60 steps\n')
    print('| Task | Soft | Narrow Soft | Previous | Rank | Previous / rank | Soft / rank |')
    print('|---|---:|---:|---:|---:|---:|---:|')
    for t, a in data.items():
        s, m, p, r = [median(v[:, -1]) for v in a.values()]
        print(f'| {t} | {s:.4f} | {m:.4f} | {p:.4f} | {r:.4f} | {p/r:.2f}× | {s/r:.2f}× |')
    print('\n### Projection backward in milliseconds\n')
    print('| Batch | Tokens | Channels | Previous | Rank | Previous / rank |')
    print('|---:|---:|---:|---:|---:|---:|')
    inputs = defaultdict(list)
    with (ROOT / 'plane-projection.csv').open() as f:
        for r in csv.DictReader(f):
            shape = (r['batch'], r['tokens'], r['channels'])
            inputs[shape].append((float(r['previous_ms']), float(r['rank_ms'])))
    for (b, t, c), pairs in inputs.items():
        if len(pairs) != 5:
            raise ValueError((b, t, c))
        p, r = np.median(pairs, axis=0)
        print(f'| {b} | {t} | {c} | {p:.4f} | {r:.4f} | {p/r:.2f}× |')


def trace():
    runs = defaultdict(dict)
    methods = ('soft', 'soft_margin', 'previous', 'rank')
    tasks = ('copy_lm4', 'copy_lm8')
    seeds = range(1401, 1406)
    with (ROOT / 'plane-trace.csv').open() as f:
        for r in csv.DictReader(f):
            k = (r['task'], int(r['seed']), r['order'])
            step, loss, t = int(r['step']), float(r['last15']), float(r['seconds'])
            if step in runs[k] or not np.isfinite([loss, t]).all() or t <= 0:
                raise ValueError((k, step))
            runs[k][step] = (loss, t)
    expected = {(t, s, m) for t in tasks for s in seeds for m in methods}
    if runs.keys() != expected:
        raise ValueError(runs.keys() ^ expected)
    for k, checkpoints in runs.items():
        if (list(checkpoints) != list(range(20, 241, 10))
                or min(np.diff([t for loss, t in checkpoints.values()])) <= 0):
            raise ValueError(k)
    print("### Elapsed seconds to a training loss threshold\n")
    print("| Task | Method | ≤1.25 | ≤1.00 | All 240 steps |")
    print("|---|---|---:|---:|---:|")
    for task in tasks:
        for m in methods:
            group = [runs[task, s, m] for s in seeds]
            cells = []
            for target in (1.25, 1.):
                hits = [next((t for loss, t in run.values() if loss <= target), np.inf)
                        for run in group]
                n = np.isfinite(hits).sum()
                time = f"{median(hits):.3f}" if n >= 3 else "—"
                cells.append(f"{time} ({n}/5)")
            end = median(run[240][1] for run in group)
            print(f"| {task} | {m} | {cells[0]} | {cells[1]} | {end:.3f} |")


if __name__ == '__main__':
    report()
    timing()
    print()
    trace()
