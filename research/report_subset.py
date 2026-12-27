"""Validate raw grids, paired comparisons, scale trajectories and timing reruns."""
import math
from statistics import geometric_mean, median

from benchmark_shift import SEEDS, REPLICATION, TASKS
from report_path import compare, grid, read

BASE = ('subset', 'soft', 'soft_margin', 'witness', 'path')
UNIT = ('subset', 'soft:unit', 'soft_margin:unit', 'witness:unit')
NEW = range(19601, 19609)
CODE = range(19321, 19337)


def comparisons(data, tasks, seeds, methods):
    print('paired means, wins', *methods)
    for metric in ('train', 'tail', 'validation'):
        counts = [0]*(len(methods)-1)
        for t in tasks:
            lower, _ = compare(data, t, seeds, methods, metric)
            counts = [a+b for a, b in zip(counts, lower)]
        print(metric, 'task means below each baseline', counts)


def timings(name, data, tasks, seeds):
    timed = grid(name, tasks, seeds, BASE)
    for key, row in timed.items():
        for col in ('train', 'tail', 'validation'):
            assert math.isclose(row[col], data[key][col], rel_tol=2e-7), (key, col)
    ratios = []
    print('median CPU s', *BASE)
    for t in tasks:
        values = [median(timed[t, seed, m]['cpu_seconds'] for seed in seeds) for m in BASE]
        print(t, *[round(x, 5) for x in values])
        ratios.append([x/values[0] for x in values[1:]])
    print('baseline / subset', *map(geometric_mean, zip(*ratios)))


def loss():
    old = ['shift', 'witness', 'rank', 'soft', 'soft_margin']
    seeds = (*SEEDS, *REPLICATION)
    data = grid('shift-loss', TASKS, SEEDS, old)
    data.update(grid('shift-replication', TASKS, REPLICATION, old+['unprojected']))
    data.update(grid('path-toy', TASKS, seeds, ['path']))
    data.update(grid('subset-toy', TASKS, seeds, ['subset']))
    comparisons(data, TASKS, seeds, BASE)
    timings('subset-timing', data, TASKS, SEEDS[:3])
    t = 'periodic_copy'
    for s in seeds:
        a, b = [data[t, s, m]['tail'] for m in ('subset', 'soft_margin')]
        if a >= b:
            print('periodic tail exception', s, a, b)
    methods = list(BASE[1:])
    data = grid('path-repeat', ['code'], CODE, methods+[s+':unit' for s in methods])
    data.update(grid('subset-code', ['code'], CODE, ['subset']))
    comparisons(data, ['code'], CODE, BASE)
    comparisons(data, ['code'], CODE, UNIT)
    timings('subset-code-timing', data, ['code'], CODE[:3])
    fresh = grid('subset-unit', TASKS, NEW, UNIT)
    fresh.update(grid('subset-code-unit', ['code'], NEW, UNIT))
    comparisons(fresh, (*TASKS, 'code'), NEW, UNIT)
    fresh.update(grid('subset-ablate', TASKS, NEW, ['subset:adam']))
    fresh.update(grid('subset-code-ablate', ['code'], NEW, ['subset:adam', 'subset:no_conflict']))
    comparisons(fresh, TASKS, NEW, ['subset', 'subset:adam'])
    comparisons(fresh, ['code'], NEW, ['subset', 'subset:adam', 'subset:no_conflict'])


def rounding():
    rows = read('subset-rounding')
    assert len(rows) == 72
    assert {(r['task'], r['seed']) for r in rows} == {
        (t, seed) for t in (*TASKS, 'code') for seed in (*NEW, 19631)}
    controls = grid('subset-unit', TASKS, NEW, UNIT)
    controls.update(grid('subset-code-unit', ['code'], NEW, UNIT))
    for r in rows:
        assert r['steps'] == (512 if r['task'] == 'code' else 240)
        assert bool(r['unequal']) == bool(r['first_changed'])
        if r['seed'] in NEW:
            ref = controls[r['task'], r['seed'], 'subset']
            for metric in ('train', 'validation'):
                assert r[metric] == ref[metric], (r, metric)
    print('exponent checks', int(sum(r['steps'] for r in rows)))
    for t in (*TASKS, 'code'):
        group = [r for r in rows if r['task'] == t and r['seed'] in NEW]
        print(t, 'changed trajectories', sum(bool(r['unequal']) for r in group))
        for m in ('train', 'validation'):
            diffs = [r['scaled_'+m]-r[m] for r in group]
            print(m, 'mean change, median, min, max', sum(diffs)/len(diffs),
                  median(diffs), min(diffs), max(diffs))


def scale_and_cost():
    rows = read('subset-scale')
    assert len(rows) == 8 and {r['task'] for r in rows} == {*TASKS, 'code'}
    for r in rows:
        assert r['seed'] == 19631 and r['steps'] == (512 if r['task'] == 'code' else 240)
        assert r['unequal_outputs'] == r['max_parameter_difference'] == 0
    print('identical trajectory steps', int(sum(r['steps'] for r in rows)))
    rows = read('subset-kernel')
    sizes = (64, 256, 1024, 2048)
    assert [(r['length'], r['bits']) for r in rows] == [
        (n, 1 << k) for n in sizes for k in range(7)]
    for n in sizes:
        for key in ('soft_ms', 'witness_ms'):
            ratios = [r[key]/r['subset_ms'] for r in rows if r['length'] == n]
            print(n, key, 'wins', sum(x > 1 for x in ratios), 'ratio', geometric_mean(ratios))


if __name__ == '__main__':
    loss()
    scale_and_cost()
    rounding()
