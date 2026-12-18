"""Verify and tabulate the trials in docs/winner-horizon.md."""
import csv
from math import isfinite
from pathlib import Path
from statistics import geometric_mean, mean, median

ROOT = Path(__file__).parent / 'results'
METHODS = ('old', 'one', 'eight')
WIDTHS = (1, 2, 4, 8, 12, 16, 32, 64)


def load(name):
    with (ROOT / name).open() as f:
        return list(csv.DictReader(f))


def fixed_depth():
    trials = load('horizon-fixed.csv')
    data = {(r['task'], int(r['seed'])): r for r in trials}
    seeds = (1401, 1501, 1502, 1503)
    assert len(data) == len(trials) == 8
    for row in load('horizon-training.csv'):
        if (row['task'], int(row['seed'])) in data and row['method'] == 'one':
            assert row['last15'] == data[row['task'], int(row['seed'])]['last15']
    print('## Differences caused by an eight-symbol cap\n')
    print('| Task | Rows | Two candidates | Base | Single | Pair only | Pair only with score change |')
    print('|---|---:|---:|---:|---:|---:|---:|')
    for task in ('copy_lm8', 'copy_lm4'):
        fields = ('rows', 'two_candidates', 'base', 'single', 'pair_only', 'pair_only_score')
        counts = [sum(int(data[task, seed][key]) for seed in seeds) for key in fields]
        n, candidates, base, single, pair, score = counts
        assert n == 4*3*6*(16//int(task[-1]))*30
        assert 0 <= score <= pair and base + single + pair <= candidates <= n
        print(f'| {task} | ' + ' | '.join(map(str, counts)) + ' |')
    print()


def kernels():
    rows = load('horizon-kernel.csv')
    trials = {(r['operation'], r['input'], int(r['n']), int(r['bits']),
               int(r['seed']), r['version']): r for r in rows}
    assert len(trials) == len(rows)
    grid = [('rank', 'random', n, b) for n in (128, 1024, 4096) for b in WIDTHS]
    grid += [(op, 'random', 4096, b) for op in ('product', 'first') for b in WIDTHS]
    grid += [('rank', label, 128, b) for label in ('imperfect', 'periodic', 'constant')
             for b in (4, 8)]
    grid += [(op, 'aligned', n, b) for op in ('rank', 'first')
             for n in (128, 256, 512, 1024, 2048, 4096, 8192, 16384) for b in (4, 8)]
    stats = {}
    print('## Single stream, milliseconds\n')
    print('| Call | Input | T | b | Old | One | Up to eight | Old / one | Old / parallel |')
    print('|---|---|---:|---:|---:|---:|---:|---:|---:|')
    for op, label, n, b in grid:
        included = (label != 'aligned' or n <= 512 or (op == 'first' and n <= 4096))
        methods = METHODS if included else METHODS[1:]
        seeds = range(83101, 83104 if label == 'aligned' else 83106)
        data = {m: [trials.pop((op, label, n, b, seed, m)) for seed in seeds] for m in methods}
        for paired in zip(*data.values()):
            assert len({p['interactions'] for p in paired}) == 1
            assert paired[-2]['maps'] == paired[-1]['maps']
        times = [median(float(r['ms']) for r in data[m]) for m in methods]
        assert all(isfinite(t) and t > 0 for t in times)
        u, v = times[-2:]
        a, x, y = '—', '—', '—'
        if included:
            a = f'{times[0]:.3f}'
            x, y = (f'{times[0]/t:.2f}×' for t in (u, v))
            if label == 'random':
                stats.setdefault((op, n), []).append((times[0]/u, times[0]/v))
        print(f'| {op} | {label} | {n} | {b} | {a} | {u:.3f} | {v:.3f} | {x} | {y} |')
    assert not trials
    print('\n## Geometric means across random widths\n')
    print('| Call | T | Old / one | Old / parallel | Faster cells, one | Faster cells, parallel |')
    print('|---|---:|---:|---:|---:|---:|')
    stats['rank', 'all'] = sum([stats['rank', n] for n in (128, 1024, 4096)], [])
    for (op, n), ratios in stats.items():
        u, v = zip(*ratios)
        print(f'| {op} | {n} | {geometric_mean(u):.2f}× | {geometric_mean(v):.2f}× | '
              f'{sum(x>1 for x in u)}/{len(u)} | {sum(x>1 for x in v)}/{len(v)} |')
    print('\nMaximum absolute discrepancies on inputs with an old-version measurement\n')
    for op in ('first', 'product', 'rank'):
        ref = {(r['input'], r['n']) for r in rows if r['version'] == 'old' and r['operation'] == op}
        errors = [float(r['max_error']) for r in rows if r['operation'] == op and (r['input'], r['n']) in ref]
        print(f'* {op} {max(errors):.3g}')
    print()


def training():
    rows = load('horizon-training.csv')
    tasks = ['copy_lm8', 'copy_lm4', 'retrieval', 'retrieval_classification',
             'dense_retrieval', 'context_recall', 'periodic_copy']
    methods = (*METHODS, 'soft_margin', 'soft')
    runs = {(r['task'], int(r['seed']), r['method']): r for r in rows}
    seeds = range(1501, 1504)
    assert len(rows) == len(runs) and set(runs) == {
        (t, s, m) for t in tasks for s in seeds for m in methods}
    changed = []
    print('## End-to-end median seconds for 240 steps\n')
    print('| Task | Old | One | Up to eight | Narrow Soft | Soft | Old / one | Old / parallel |')
    print('|---|---:|---:|---:|---:|---:|---:|---:|')
    for t in tasks:
        vals = [median(float(runs[t, s, m]['seconds']) for s in seeds) for m in methods]
        for s in seeds:
            old = runs[t, s, 'old']
            for m in METHODS[1:]:
                if any(old[k] != runs[t, s, m][k] for k in old if k not in ('method', 'seconds')):
                    changed.append((t, s, m))
        print(f'| {t} | ' + ' | '.join(f'{v:.3f}' for v in vals) +
              f' | {vals[0]/vals[1]:.2f}× | {vals[0]/vals[2]:.2f}× |')
    print(f'\n{42-len(changed)}/42 comparisons agree on all recorded loss blocks, validation loss and accuracy.\n')
    for case in changed:
        print('* Difference in', *case)
    print('## Last-15 loss, mean over three timing seeds\n')
    print('| Task | Old | One | Up to eight | Narrow Soft | Soft |')
    print('|---|---:|---:|---:|---:|---:|')
    for t in tasks:
        losses = [mean(float(runs[t, s, m]['last15']) for s in seeds) for m in methods]
        print(f'| {t} | ' + ' | '.join(f'{v:.6g}' for v in losses) + ' |')
    print('\n## Validation loss, mean over three timing seeds\n')
    print('| Task | Old | One | Up to eight | Narrow Soft | Soft |')
    print('|---|---:|---:|---:|---:|---:|')
    for t in tasks:
        losses = [mean(float(runs[t, s, m]['validation']) for s in seeds) for m in methods]
        print(f'| {t} | ' + ' | '.join(f'{v:.6g}' for v in losses) + ' |')
    print()


def paired_wins():
    rows = load('horizon-training.csv')
    runs = {(r['task'], r['seed'], r['method']): r for r in rows}
    print('## Individual wins across 21 task and seed pairs\n')
    print('| Against | Last-15 training loss | Validation loss |')
    print('|---|---:|---:|')
    for method, name in [('soft', 'Soft'), ('soft_margin', 'Narrow Soft')]:
        counts = [sum(float(r[field]) < float(runs[t, seed, method][field])
                      for (t, seed, m), r in runs.items() if m == 'one')
                  for field in ('last15', 'validation')]
        print(f'| {name} | {counts[0]}/21 | {counts[1]}/21 |')
    print()


def thresholds(name, version, label):
    rows = load(name)
    assert len(rows) == 460
    print(f'## Time to loss 1.00, {label}\n')
    print('| Task | Method | Hit | Median step | Median seconds |')
    print('|---|---|---:|---:|---:|')
    for t in ('copy_lm8', 'copy_lm4'):
        for m, name in [(version, label), ('soft_margin', 'Narrow Soft')]:
            times, steps = [], []
            for seed in range(1401, 1406):
                trial = [r for r in rows if (r['task'], r['method'], int(r['seed'])) == (t, m, seed)]
                assert [int(r['step']) for r in trial] == list(range(20, 241, 10))
                assert all(float(a['seconds']) < float(b['seconds']) for a, b in zip(trial, trial[1:]))
                hit = next((r for r in trial if float(r['last15']) <= 1.), None)
                times.append(float(hit['seconds']) if hit else float('inf'))
                steps.append(int(hit['step']) if hit else float('inf'))
            print(f'| {t} | {name} | {sum(map(isfinite, times))}/5 | '
                  f'{median(steps)} | {median(times):.3f} |')
    print()


def work():
    old, new = [load(x+'-work.csv') for x in ('erasure', 'horizon')]
    assert len(old) == len(new) == 16
    print('## Mean erasure maps per step by 30-step block, seed 1401\n')
    print('| Task | Block ends | Old | New | Old / new |')
    print('|---|---:|---:|---:|---:|')
    for x, y in zip(old, new):
        assert all(x[k] == y[k] for k in ('task', 'step', 'seed', 'mean_length', 'nonzero_pair_rows'))
        a, b = float(x['stars']), float(y['stars'])
        if int(y['step']) in (30, 120, 240):
            print(f"| {x['task']} | {x['step']} | {a:.1f} | {b:.1f} | {a/b:.2f}× |")
    print()


if __name__ == '__main__':
    fixed_depth()
    kernels()
    training()
    paired_wins()
    thresholds('horizon-threshold.csv', 'eight', 'Up to eight')
    thresholds('horizon-serial.csv', 'one', 'One thread')
    work()
