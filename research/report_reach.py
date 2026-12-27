"""Audit result grids and pair methods by task and seed before aggregation."""
import argparse
from pathlib import Path
from statistics import geometric_mean, mean, median

import report_path
from benchmark_reach import TASKS, SEEDS
from report_path import compare, grid, read
from time_reach import METHODS


def paired():
    rows = grid('reach-current', TASKS, SEEDS, ('subset',))
    rows.update(grid('reach-previous', TASKS, SEEDS, METHODS[1:]))
    print('methods', *METHODS)
    for metric in ('train', 'tail', 'validation'):
        results = [compare(rows, t, SEEDS, METHODS, metric) for t in TASKS]
        for label, values in zip(('task wins', 'seed wins'), zip(*results)):
            print(metric, label, *map(sum, zip(*values)))
    for task in TASKS:
        values = [(rows[task, s, 'subset']['validation'], s) for s in SEEDS]
        print(task, 'validation median', median(v for v, _ in values), 'worst', max(values))
    return rows


def stability(rows):
    original = read('subset-rounding')
    fresh = read('reach-rounding')
    seeds = range(19601, 19609)
    for name, dataset in [('previous', original), ('current', fresh)]:
        records = [r for r in dataset if r['seed'] in seeds]
        assert len(records) == len(TASKS)*len(seeds)
        assert {(r['task'], r['seed']) for r in records} == {(t, s) for t in TASKS for s in seeds}
        for t in TASKS:
            group = [r for r in records if r['task'] == t]
            assert all(r['steps'] == (512 if t == 'code' else 240) for r in group)
            changes = [abs(r['validation']-r['scaled_validation']) for r in group]
            print(name, t, 'changed', sum(bool(r['first_changed']) for r in group),
                  'validation abs change mean, max', mean(changes), max(changes))
        print(name, 'changed runs, steps', sum(bool(r['first_changed']) for r in records),
              sum(r['unequal'] for r in records))
    trace = read('reach-failure')
    assert [r['step'] for r in trace] == list(range(241))
    assert trace[-1]['real'] == rows['retrieval_classification', 19805, 'subset']['validation']
    print('routing diagnostic', trace[-1])


def efficiency():
    timing = read('reach-timing')
    seeds = range(19817, 19820)
    assert len(timing) == len(seeds)*len(TASKS)*len(METHODS)**2
    for clock in ('cpu_ms', 'wall_ms'):
        ratios = []
        for task in TASKS:
            times = []
            for method in METHODS:
                entries = [r for r in timing if r['task'] == task and r['order'] == method]
                assert sorted((r['seed'], r['block']) for r in entries) == [
                    (s, i) for s in seeds for i in range(len(METHODS))]
                times.append(median(r[clock] for r in entries))
            print(clock, task, *[round(v, 4) for v in times])
            ratios.append([v/times[0] for v in times[1:]])
        print(clock, 'geomean speedups', *map(geometric_mean, zip(*ratios)))
    kernel = read('reach-kernel')
    assert len(kernel) == 28
    assert {(r['length'], r['bits']) for r in kernel} == {
        (n, 2**k) for n in (64, 256, 1024, 2048) for k in range(7)}
    for m in ('previous_ms', 'soft_ms', 'witness_ms'):
        ratios = [r[m]/r['current_ms'] for r in kernel]
        print('kernel', m, 'wins', sum(x > 1 for x in ratios),
              'min, geometric mean, max', min(ratios), geometric_mean(ratios), max(ratios))
    print('max absolute error', max(r['max_abs_error'] for r in kernel))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', type=Path, default=report_path.ROOT)
    report_path.ROOT = parser.parse_args().directory
    stability(paired())
    efficiency()
