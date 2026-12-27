"""Verify paired training traces and print per-task comparisons as Markdown."""
import csv
from pathlib import Path

import numpy as np


ROOT = Path(__file__).parent / 'results'
TASKS = ('retrieval', 'retrieval_classification', 'dense_retrieval',
         'context_recall', 'periodic_copy', 'copy_lm4', 'copy_lm8')
METRICS = ('train', 'last15', 'validation')


def load(name, seeds, rules, steps):
    db = {}
    with (ROOT / ('crossings-' + name + '.csv')).open() as f:
        for row in csv.DictReader(f):
            key = row['task'], int(row['seed']), row['order']
            blocks = [float(row['step%d' % s]) for s in range(10, steps+1, 10)]
            values = [float(row[k]) for k in METRICS]
            if (key in db or not np.isfinite(values).all()
                    or not np.isclose(values[0], np.mean(blocks), atol=1e-8, rtol=1e-7)):
                raise ValueError(key)
            db[key] = values
    expected = {(task, seed, rule) for task in TASKS for seed in seeds for rule in rules}
    if db.keys() != expected:
        raise ValueError(db.keys() ^ expected)
    return {t: {r: np.array([db[t, s, r] for s in seeds]) for r in rules} for t in TASKS}


def table(data, metric):
    i = METRICS.index(metric)
    rules = list(data[TASKS[0]])
    print('| Task | ' + ' | '.join(rules) + ' |')
    print('|---|' + '---:|'*len(rules))
    for task, rows in data.items():
        print('| ' + task + ' | ' + ' | '.join('%.5g' % g[:, i].mean() for g in rows.values()) + ' |')
    print()


def differences(data):
    print('| Task | Reference | Rank wins | Mean difference | Paired 95% interval |')
    print('|---|---|---:|---:|---:|')
    rng = np.random.default_rng(47263)
    for task, rows in data.items():
        for ref in ('soft', 'soft_margin'):
            d = rows['rank'][:, 1] - rows[ref][:, 1]
            idx = rng.integers(0, len(d), size=(50000, len(d)))
            lo, hi = np.quantile(d[idx].mean(1), [.025, .975])
            print(f'| {task} | {ref} | {(d < 0).sum()}/{len(d)} | {d.mean():+.5g} | [{lo:+.5g}, {hi:+.5g}] |')
    print()


if __name__ == '__main__':
    methods = ('soft', 'soft_margin', 'rank')
    final = load('confirm', range(1001, 1013), methods, 240)
    for label, metric in [('Loss over steps 226–240', 'last15'),
                          ('Loss over steps 1–240', 'train'), ('Validation loss', 'validation')]:
        print('### ' + label + '\n')
        table(final, metric)
    print('### Paired differences over steps 226–240\n')
    differences(final)
    print('## Development comparisons\n')
    print('### Steps 46–60, seeds 801–820\n')
    table(load('training', range(801, 821), methods+('independent', 'joint'), 60), 'last15')
    print('### Steps 226–240, seeds 901–912\n')
    table(load('long', range(901, 913), methods+('independent',), 240), 'last15')
