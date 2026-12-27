"""Check all recorded grids and summarize the paired CPU comparisons."""
from collections import defaultdict
from csv import DictReader
from math import comb, isfinite
from pathlib import Path
from statistics import geometric_mean, mean, median

from benchmark_shift import ORDERS, REPLICATION, SEEDS, TASKS, grid

ROOT = Path(__file__).with_name('results')


def records(name, keys):
    with (ROOT / f'shift-{name}.csv').open() as f:
        rows = list(DictReader(f))
    data = {}
    for row in rows:
        for k, v in row.items():
            if k in ('input', 'order', 'task'):
                continue
            if k == 'rank_ms' and v == '':
                row[k] = None
                continue
            row[k] = float(v)
            assert isfinite(row[k])
        key = tuple(row[k] for k in keys)
        assert key not in data
        data[key] = row
    return data


def loss_grid(name, orders, seeds):
    data = records(name, ('task', 'seed', 'order'))
    assert set(data) == {(t, s, m) for s in seeds for t in TASKS for m in orders}
    return data


def scores(data, seeds, orders):
    for metric in ('validation', 'last15', 'train'):
        print(f'\n### {metric}, {len(seeds)} seeds\n')
        print('| Task | ' + ' | '.join(orders) + ' | ' +
              ' | '.join('wins vs '+m for m in orders[1:]) + ' |')
        print('|---|' + '---:|'*(2*len(orders)-1))
        total = [0]*(len(orders)-1)
        means = total.copy()
        for task in TASKS:
            ys = [[data[task, s, m][metric] for s in seeds] for m in orders]
            wins = [sum(x < v for x, v in zip(ys[0], y)) for y in ys[1:]]
            total = [x+y for x, y in zip(total, wins)]
            means = [x+(mean(ys[0]) < mean(y)) for x, y in zip(means, ys[1:])]
            print('| ' + ' | '.join([task, *[f'{mean(y):.6g}' for y in ys], *map(str, wins)]) + ' |')
        print('\nStrict paired wins', total, 'over', len(seeds)*len(TASKS))
        print('Task mean wins', means, 'over', len(TASKS))


def intervals(data, seeds):
    # Central, distribution-free binomial interval for the median of
    # within-seed differences. Descriptive only, no family-wise correction.
    n = len(seeds)
    def coverage(k):
        return 1-2*sum(comb(n, i) for i in range(k))/2**n
    k = max(i for i in range(n//2) if coverage(i) >= .95)
    print(f'\nValidation, paired median and {100*coverage(k):.2f}% interval')
    print('\n| Task | ' + ' | '.join('shift minus '+m for m in ORDERS[1:]) + ' |')
    print('|---|'+'---:|'*(len(ORDERS)-1))
    for task in TASKS:
        cells = [task]
        for m in ORDERS[1:]:
            diff = sorted(data[task, s, 'shift']['validation']-data[task, s, m]['validation']
                          for s in seeds)
            cells.append(f'{median(diff):.4g} [{diff[k]:.4g}, {diff[-1-k]:.4g}]')
        print('| ' + ' | '.join(cells) + ' |')


def timing(loss):
    rows = records('timing', ('task', 'seed', 'order'))
    assert set(rows) == {(t, s, m) for t in TASKS for s in SEEDS[:3] for m in ORDERS}
    for key, row in rows.items():
        for field in ('validation', 'accuracy'):
            assert row[field] == loss[key][field], (key, field)
    print('\nMedian seconds for 240 updates\n')
    print('| Task | '+' | '.join(ORDERS)+' |')
    print('|---|'+'---:|'*len(ORDERS))
    for t in TASKS:
        ys = [median(rows[t, s, m]['seconds'] for s in SEEDS[:3]) for m in ORDERS]
        print('| ' + ' | '.join([t, *[f'{x:.4f}' for x in ys]]) + ' |')


def kernel():
    cases = grid()
    data = records('kernel', ('input', 'n', 'b', 'seed'))
    ratios = defaultdict(list)
    print('\n| Input | T | b | Shift ms | Witness ms | Rank ms | vs Witness | vs Rank |')
    print('|---|---:|---:|---:|---:|---:|---:|---:|')
    for label, n, b, count in sorted(cases):
        rows = [data.pop((label, n, b, 96101+j)) for j in range(count)]
        for r in rows:
            assert r['repeats'] == (9 if n <= 128 else 3 if n <= 1024 else 1)
            assert (r['rank_ms'] is None) == (label != 'random' and n == 4096)
        values = [median(r[k] for r in rows) if rows[0][k] is not None else None
                  for k in ('shift_ms', 'witness_ms', 'rank_ms')]
        speed = [v/values[0] if v else None for v in values[1:]]
        cells = [label, str(n), str(b), *[f'{v:.4g}' if v else '—' for v in values],
                 *[f'{v:.3g}×' if v else '—' for v in speed]]
        print('| ' + ' | '.join(cells) + ' |')
        if label == 'random':
            ratios[n].append(speed)
            if n <= 4096:
                ratios['main'].append(speed)
    assert not data
    for n, pairs in ratios.items():
        for name, vals in zip(('Witness', 'Rank'), zip(*pairs)):
            print(n, name, f'{geometric_mean(vals):.4f}×', sum(x>1 for x in vals), '/', len(vals))


def source_lm():
    from shift_code_lm import SEEDS as code_seeds
    rows = records('code', ('seed', 'order'))
    assert set(rows) == {(s, m) for s in code_seeds for m in ORDERS}
    for r in rows.values():
        assert (r['parameters'], r['train_blocks'], r['test_blocks']) == (35616, 6501, 1649)
    print('\nSource files, nats per byte\n')
    print('| Method | All steps | Last 32 | Validation | Shift validation wins |')
    print('|---|---:|---:|---:|---:|')
    for m in ORDERS:
        values = [mean(rows[s, m][field] for s in code_seeds)
                  for field in ('train', 'last32', 'validation')]
        wins = sum(rows[s, 'shift']['validation'] < rows[s, m]['validation'] for s in code_seeds)
        print('| ' + ' | '.join([m, *[f'{x:.6f}' for x in values],
                                 '—' if m == 'shift' else f'{wins}/{len(code_seeds)}']) + ' |')


if __name__ == '__main__':
    main = loss_grid('loss', ORDERS, SEEDS)
    control = ORDERS+('unprojected',)
    extra = loss_grid('replication', control, REPLICATION)
    scores(main, SEEDS, ORDERS)
    scores(extra, REPLICATION, control)
    pooled = {**main, **extra}
    seeds = [*SEEDS, *REPLICATION]
    scores(pooled, seeds, ORDERS)
    intervals(pooled, seeds)
    kernel()
    timing(main)
    source_lm()
