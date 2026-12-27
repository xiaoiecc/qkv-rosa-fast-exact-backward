"""Validate all result grids and print paired losses, timing and transfer checks."""
import csv
import math
from pathlib import Path
from statistics import mean, median, geometric_mean


ROOT = Path(__file__).with_name('results')


def read(name):
    with (ROOT / (name + '.csv')).open() as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k, v in r.items():
            if k not in ('kind', 'task', 'order') and v != '':
                r[k] = float(v)
                assert math.isfinite(r[k]), (name, r)
    return rows


def grid(name, tasks, seeds, methods):
    data = {}
    for r in read(name):
        key = (r.get('task', 'code'), r['seed'], r['order'])
        assert key not in data
        if 'tail' not in r:
            r['tail'] = r['last32' if key[0] == 'code' else 'last15']
        data[key] = r
    assert set(data) == {(t, s, m) for t in tasks for s in seeds for m in methods}, name
    return data


def median_interval(values):
    """Tightest symmetric order-statistic interval with at least 95% coverage."""
    ordered = sorted(values)
    n = len(ordered)
    lo, hi = -math.inf, math.inf
    tail = 0
    for k in range(n//2):
        # Index k is rank k+1. Missing the median below this endpoint
        # means the count below the median is <= k, including k itself.
        tail += math.comb(n, k)
        if 40*tail > 2**n:
            break
        lo, hi = ordered[k], ordered[-1-k]
    return lo, hi


def compare(data, task, seeds, methods, metric):
    values = [[data[task, s, m][metric] for s in seeds] for m in methods]
    averages = [mean(y) for y in values]
    wins = [sum(a < b for a, b in zip(values[0], y)) for y in values[1:]]
    print(task, metric, *[f'{x:.7g}' for x in averages], 'wins', *wins)
    if task == 'code' and metric == 'validation':
        for method, y in zip(methods[1:], values[1:]):
            d = [a-b for a, b in zip(values[0], y)]
            print('  vs', method, 'mean, median, interval',
                  *[round(v, 6) for v in (mean(d), median(d), *median_interval(d))])
    return [int(averages[0] < b) for b in averages[1:]], wins


def toys():
    from benchmark_shift import TASKS, SEEDS, REPLICATION
    seeds = (*SEEDS, *REPLICATION)
    old = ['shift', 'witness', 'rank', 'soft', 'soft_margin']
    data = grid('shift-loss', TASKS, SEEDS, old)
    data.update(grid('shift-replication', TASKS, REPLICATION, old+['unprojected']))
    data.update(grid('path-toy', TASKS, seeds, ['path']))
    methods = ['path', 'witness', 'shift', 'soft', 'soft_margin']
    print('Synthetic', *methods)
    for metric in ('validation', 'tail', 'train'):
        pairs = [compare(data, t, seeds, methods, metric) for t in TASKS]
        for j in range(2):
            print('totals', *map(sum, zip(*(p[j] for p in pairs))))
    for task in TASKS:
        rows = [data[task, s, 'path'] for s in seeds]
        print('validation median, worst', task, median(r['validation'] for r in rows),
              max((r['validation'], int(r['seed'])) for r in rows))
    timing = grid('path-timing', TASKS, SEEDS[:3], methods)
    for k, r in timing.items():
        assert math.isclose(r['validation'], data[k]['validation'], rel_tol=1e-7), k
    ratios = []
    print('CPU seconds per 240 updates', *methods)
    for task in TASKS:
        times = [median(timing[task, s, m]['cpu_seconds'] for s in SEEDS[:3]) for m in methods]
        ratios.append([v/times[0] for v in times[1:]])
        print(task, *map(lambda x: round(x, 4), times))
    print('geometric mean baseline / path CPU time', *map(geometric_mean, zip(*ratios)))


def language():
    main = ['path', 'witness', 'soft', 'soft_margin']
    unit = [x+':unit' for x in main]
    controls = ['witness:off', 'witness:stop', 'witness:decay', 'shift:split', 'witness:split', 'soft:split', 'soft_margin:split']
    for name, seeds in [('code', range(19301, 19309)), ('repeat', range(19321, 19337))]:
        if name == 'code':
            data = grid('shift-code', ['code'], seeds, main[1:]+['shift', 'rank'])
            data.update(grid('path-code', ['code'], seeds, ['path']+unit+controls))
            for method in controls:
                print(method, mean(data['code', s, method]['validation'] for s in seeds))
        else:
            data = grid('path-repeat', ['code'], seeds, main+unit)
        if name == 'code':
            timing = grid('path-code-timing', ['code'], seeds[:3], main)
            for k, row in timing.items():
                assert math.isclose(row['validation'], data[k]['validation'], rel_tol=1e-7), k
            print('CPU seconds for 512 code steps', *main)
            print(*[median(timing['code', s, m]['cpu_seconds'] for s in seeds[:3]) for m in main])
        for methods in (main, unit):
            print(name, *methods)
            for metric in ('validation', 'tail', 'train'):
                compare(data, 'code', seeds, methods, metric)
        for m in main:
            d = [data['code', s, m+':unit']['validation']-data['code', s, m]['validation'] for s in seeds]
            print(m, 'unit minus original', round(mean(d), 6), 'wins', sum(x < 0 for x in d))


def probe():
    from benchmark_shift import TASKS
    checks = read('path-check')
    assert [r['seed'] for r in checks] == [*range(19301, 19309), *range(19321, 19337)]
    print('initial gauge changes, bits and maximum logit gap',
          sum(r['sign_changes'] for r in checks), sum(r['bits'] for r in checks),
          max(r['max_logit_diff'] for r in checks))
    error = max(max(r['err0'], r['err1']) for r in checks)
    print('endpoint identity error', error)
    assert error < 1e-10
    data = read('path-probe')
    assert len(data) == 64
    assert {(r['task'], r['seed']) for r in data} == {
        (t, s) for t in TASKS+('code',) for s in range(19401, 19409)}
    assert all(r['checkpoints'] == 66 for r in data)
    print('jumps, wrong, regret, gains (current, next scalar, next row), max discrepancy')
    for task in TASKS+('code',):
        rows = [r for r in data if r['task'] == task]

        def total(name):
            return sum(r[name] for r in rows)

        print(task, int(total('jumps')), int(total('wrong')), int(total('regret')),
              *[f'{total(k)/total("checkpoints"):.7g}' for k in ('row_gain', 'scalar_next', 'row_next')],
              max(r['max_error'] for r in rows))


def kernels():
    rows = read('path-kernel')
    cases = [('random', n, b) for n in [128, 512, 2048, 8192] for b in [1, 2, 4, 8, 12, 16, 32, 64]]
    cases += [(kind, n, 8) for kind in ('constant', 'periodic') for n in [128, 512]]
    assert len(rows) == 164
    ratios = []
    for case in cases:
        group = [r for r in rows if (r['kind'], r['n'], r['b']) == case]
        assert sorted(r['trial'] for r in group) == list(range(3 if case[1] == 8192 else 5))
        elapsed, full, flips, changes = [median(r[k] for r in group) for k in
                                         ('trace_ms', 'rebuild_ms', 'flips', 'changes')]
        print(*case, elapsed, full, f'{full/elapsed:.3f}x', int(flips), int(changes))
        if case[0] == 'random':
            ratios.append(full/elapsed)
    print('random wins', sum(x > 1 for x in ratios), 'geometric mean', geometric_mean(ratios))


if __name__ == '__main__':
    kernels()
    toys()
    language()
    probe()
