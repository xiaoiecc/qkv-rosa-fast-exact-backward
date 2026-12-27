"""Validate and tabulate paired trials for docs/competition.md."""
import csv
from math import isfinite
from pathlib import Path
from statistics import geometric_mean, mean, median


def load(which):
    path = Path(__file__).parent / 'results' / f'competition-{which}.csv'
    with path.open() as stream:
        return list(csv.DictReader(stream))


def kernel():
    widths = (1, 2, 4, 8, 12, 16, 32, 64)
    grid = [('rank', 'random', n, b, 7) for n in (128, 1024, 4096) for b in widths]
    grid += [(op, 'random', 4096, b, 3) for op in ('first', 'product') for b in widths]
    grid += [('rank', mode, 128, b, 5) for mode in ('imperfect', 'periodic', 'constant')
             for b in (4, 8)]
    grid += [('rank', 'aligned', n, 8, 5) for n in (512, 4096)]
    grid += [('rank', mode, n, 4, 3) for mode in ('promotions', 'plateau', 'two_values')
             for n in (128, 256, 512)]
    pilot = load('kernel')
    rows = pilot + load('repeat')
    grouped = {}
    for r in rows:
        key = (r['operation'], r['input'], int(r['n']), int(r['bits']),
               int(r['seed']), int(r['threads']))
        assert all(isfinite(float(r[k])) and float(r[k]) > 0 for k in ('old_ms', 'new_ms'))
        assert isfinite(float(r['max_error'])) and float(r['max_error']) >= 0
        grouped.setdefault(key, []).append(r)
    assert len(grouped) == len(pilot)
    trials = {}
    for key, group in grouped.items():
        assert len(group) == (5 if key[2] < 4096 or key[0] == 'first' else 3)
        for k in ('interactions', 'old_maps', 'new_maps', 'max_error'):
            assert len({r[k] for r in group}) == 1
        trials[key] = group[0].copy()
        for k in ('old_ms', 'new_ms'):
            trials[key][k] = median(float(r[k]) for r in group)
    stats = {}
    print('## Paired CPU milliseconds\n')
    print('| Call | Input | T | b | Old 1 | New 1 | Ratio | Old 8 | New 8 | Ratio |')
    print('|---|---|---:|---:|---:|---:|---:|---:|---:|---:|')
    for op, mode, n, b, count in grid:
        cells = [op, mode, str(n), str(b)]
        ratios = []
        for threads in (1, 8):
            if mode != 'random' and threads == 8:
                cells.extend(['—'] * 3)
                continue
            data = [trials.pop((op, mode, n, b, s, threads)) for s in range(91301, 91301+count)]
            if threads == 1:
                serial = data
            else:
                for x, y in zip(serial, data):
                    for k in ('interactions', 'old_maps', 'new_maps'):
                        assert x[k] == y[k]
            a, c = [median(float(r[k]) for r in data) for k in ('old_ms', 'new_ms')]
            cells.extend([f'{a:.3f}', f'{c:.3f}', f'{a/c:.2f}×'])
            ratios.append(a/c)
        print('| ' + ' | '.join(cells) + ' |')
        if mode == 'random':
            stats.setdefault((op, n), []).append(ratios)
    assert not trials
    print('\n## Geometric means over independent random configurations\n')
    print('| Call | T | Ratio 1 | Ratio 8 | Faster on 1 | Faster on 8 |')
    print('|---|---:|---:|---:|---:|---:|')
    stats['rank', 'all'] = sum([stats['rank', n] for n in (128, 1024, 4096)], [])
    for (op, n), pairs in stats.items():
        x, y = zip(*pairs)
        print(f'| {op} | {n} | {geometric_mean(x):.3f}× | {geometric_mean(y):.3f}× | '
              f'{sum(v>1 for v in x)}/{len(x)} | {sum(v>1 for v in y)}/{len(y)} |')
    print(f'\nMaximum absolute differences in {len(rows)} paired calls\n')
    for op in ('rank', 'first', 'product'):
        print('*', op, format(max(float(r['max_error']) for r in rows if r['operation'] == op), '.4g'))
    print()


def training():
    rows = load('training')
    tasks = ['copy_lm8', 'copy_lm4', 'retrieval', 'retrieval_classification',
             'dense_retrieval', 'context_recall', 'periodic_copy']
    methods = ['old', 'one', 'old_eight', 'eight', 'soft_margin', 'soft']
    seeds = range(1501, 1504)
    runs = {(r['task'], int(r['seed']), r['method']): r for r in rows}
    assert len(rows) == len(runs) and set(runs) == {
        (t, s, m) for t in tasks for s in seeds for m in methods}
    for r in rows:
        assert float(r['seconds']) > 0
        assert all(isfinite(float(r[k])) for k in r if k not in ('task', 'method'))
    changed = []
    print('## Median seconds for 240 training steps\n')
    print('| Task | Old 1 | New 1 | Old 8 | New 8 | Narrow Soft | Soft | Ratio 1 | Ratio 8 |')
    print('|---|---:|---:|---:|---:|---:|---:|---:|---:|')
    for t in tasks:
        times = [median(float(runs[t, s, m]['seconds']) for s in seeds) for m in methods]
        for s in seeds:
            old = runs[t, s, 'old']
            for m in methods[1:4]:
                if any(old[k] != runs[t, s, m][k] for k in old if k not in ('method', 'seconds')):
                    changed.append((t, s, m))
        print(f'| {t} | ' + ' | '.join(f'{v:.3f}' for v in times) +
              f' | {times[0]/times[1]:.2f}× | {times[2]/times[3]:.2f}× |')
    print(f'\n{63-len(changed)}/63 comparisons with old serial agree on every recorded metric except time.\n')
    for case in changed:
        print('* Difference in', *case)
    for field, title in [('last15', 'Last-15 training'), ('validation', 'Validation')]:
        print(f'\n## {title} loss, mean over three seeds\n')
        print('| Task | Old 1 | New 1 | Old 8 | New 8 | Narrow Soft | Soft |')
        print('|---|---:|---:|---:|---:|---:|---:|')
        for t in tasks:
            vals = [mean(float(runs[t, s, m][field]) for s in seeds) for m in methods]
            print(f'| {t} | ' + ' | '.join(f'{v:.6g}' for v in vals) + ' |')
    print('\n## Strict loss wins for new serial across task and seed pairs\n')
    print('| Against | Last-15 training | Validation |')
    print('|---|---:|---:|')
    for m, name in [('soft', 'Soft'), ('soft_margin', 'Narrow Soft')]:
        counts = [sum(float(runs[t, s, 'one'][k]) < float(runs[t, s, m][k])
                      for t in tasks for s in seeds) for k in ('last15', 'validation')]
        print(f'| {name} | {counts[0]}/21 | {counts[1]}/21 |')


if __name__ == '__main__':
    kernel()
    training()
