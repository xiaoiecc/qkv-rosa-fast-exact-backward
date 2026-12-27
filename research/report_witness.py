"""Check the complete grids and print the tables for docs/witness.md."""
from collections import defaultdict
import csv
from math import comb, isfinite
from pathlib import Path
from statistics import geometric_mean, mean, median

ROOT = Path(__file__).parent / 'results'
METHODS = ('witness', 'rank', 'soft', 'soft_margin')
TASKS = ('copy_lm8', 'copy_lm4', 'retrieval', 'retrieval_classification',
         'dense_retrieval', 'context_recall', 'periodic_copy')
SEEDS = range(1811, 1823)
WIDTHS = (1, 2, 4, 8, 12, 16, 32, 64)


def read(name):
    with (ROOT / f'witness-{name}.csv').open() as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        for k, v in row.items():
            if k not in ('order', 'task', 'input'):
                assert isfinite(float(v))
    return rows


def load_training(which, methods, seeds):
    rows = read(which)
    index = {(r['task'], int(r['seed']), r['order']): r for r in rows}
    assert len(index) == len(rows)
    assert set(index) == {(t, s, m) for t in TASKS for m in methods for s in seeds}
    return index


def losses():
    data = load_training('loss', METHODS, SEEDS)
    for field, title in [('validation', 'Validation'), ('last15', 'Last 15 steps'),
                         ('train', 'All 240 training steps')]:
        print(f'## {title}, mean losses over 12 seeds\n')
        print('| Task | Witness | Rank | Soft | Narrow | Wins vs rank | vs Soft | vs narrow |')
        print('|---|---:|---:|---:|---:|---:|---:|---:|')
        totals = [0]*3
        for task in TASKS:
            ys = [[float(data[task, s, m][field]) for s in SEEDS] for m in METHODS]
            wins = [sum(a < b for a, b in zip(ys[0], y)) for y in ys[1:]]
            totals = [x+y for x, y in zip(totals, wins)]
            row = [task, *[f'{mean(v):.6g}' for v in ys], *map(str, wins)]
            print('| ' + ' | '.join(row) + ' |')
        print('| Strict wins | | | | | ' + ' | '.join(f'{v}/84' for v in totals) + ' |\n')
    # Under independent continuous paired differences these order statistics
    # cover the population median with the indicated probability.
    coverage = 1-2*sum(comb(12, k) for k in range(3))/2**12
    print(f'## Median paired validation differences, {100*coverage:.2f}% intervals\n')
    print('| Task | Witness minus Soft | Witness minus narrow |')
    print('|---|---:|---:|')
    for t in TASKS:
        cells = [t]
        for m in METHODS[2:]:
            d = sorted(float(data[t, s, 'witness']['validation']) -
                       float(data[t, s, m]['validation']) for s in SEEDS)
            cells.append(f'{median(d):.4g} [{d[2]:.4g}, {d[-3]:.4g}]')
        print('| ' + ' | '.join(cells) + ' |')
    print()
    return data


def kernel():
    rows = read('kernel')
    ind = {(x['input'], int(x['n']), int(x['bits']), int(x['threads']), int(x['seed'])): x
           for x in rows}
    assert len(ind) == len(rows)
    cases = [('random', n, b, 7) for n in (128, 1024, 4096) for b in WIDTHS]
    cases += [('random', 8192, b, 5) for b in (1, 4, 8, 12, 32, 64)]
    cases += [(mode, 128, b, 3) for b in (4, 8) for mode in ('constant', 'periodic', 'imperfect')]
    cases += [('aligned', 4096, 8, 3), ('promotions', 512, 4, 3)]
    times = defaultdict(list)
    print('## Median bit score milliseconds, one stream\n')
    print('| Input | T | b | Rank 1 | Witness 1 | Ratio | Rank 8 | Witness 8 | Ratio |')
    print('|---|---:|---:|---:|---:|---:|---:|---:|---:|')
    for label, n, b, count in cases:
        cells = [label, str(n), str(b)]
        ratios = []
        for threads in (1, 8):
            data = [ind.pop((label, n, b, threads, s)) for s in range(96101, 96101+count)]
            if threads == 1:
                serial = data
            else:
                for x, y in zip(serial, data):
                    for key in ('equal_blocks', 'neighbor_blocks', 'old_pairs'):
                        assert x[key] == y[key]
            assert all(int(v['repeat']) == (5 if n == 128 else 3 if n == 1024 else 1) for v in data)
            old, new = [median(float(v[k]) for v in data) for k in ('rank_ms', 'witness_ms')]
            assert old > 0 and new > 0
            ratios.append(old/new)
            cells.extend([f'{old:.3f}', f'{new:.3f}', f'{old/new:.2f}×'])
        if label == 'random':
            times[n].append(ratios)
        print('| ' + ' | '.join(cells) + ' |')
    assert not ind
    print('\n## Geometric mean ratios over independent random configurations\n')
    print('| T | Ratio 1 | Ratio 8 | Faster 1 | Faster 8 |')
    print('|---|---:|---:|---:|---:|')
    times['First 24'] = times[128]+times[1024]+times[4096]
    for n, points in times.items():
        x, y = zip(*points)
        print(f'| {n} | {geometric_mean(x):.3f}× | {geometric_mean(y):.3f}× | '
              f'{sum(p>1 for p in x)}/{len(x)} | {sum(p>1 for p in y)}/{len(y)} |')
    print()


def timed(loss):
    methods = ['old', 'witness', 'old8', 'witness8', 'soft', 'soft_margin']
    seeds = range(1811, 1814)
    data = load_training('timing', methods, seeds)
    print('## Median seconds for 240 complete training steps\n')
    print('| Task | Rank 1 | Witness 1 | Rank 8 | Witness 8 | Soft | Narrow | Ratio 1 | Ratio 8 |')
    print('|---|---:|---:|---:|---:|---:|---:|---:|---:|')
    changed = []
    for t in TASKS:
        for m in methods:
            ref = m.rstrip('8').replace('old', 'rank')
            for s in seeds:
                row = data[t, s, m]
                if any(format(float(row[k]), '.9g') != v for k, v in loss[t, s, ref].items()
                       if k not in ('seconds', 'order', 'task', 'seed')):
                    changed.append((t, s, m))
        times = [median(float(data[t, s, m]['seconds']) for s in seeds) for m in methods]
        print(f'| {t} | ' + ' | '.join(f'{v:.3f}' for v in times) +
              f' | {times[0]/times[1]:.2f}× | {times[2]/times[3]:.2f}× |')
    print(f'\n{len(data)-len(changed)}/{len(data)} timed runs reproduced the recorded loss and accuracy fields.')
    for case in changed:
        print('* Difference in', *case)


if __name__ == '__main__':
    data = losses()
    kernel()
    timed(data)
