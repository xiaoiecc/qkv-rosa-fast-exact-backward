# Task definitions and historical evidence

The production implementation lives under
`conv_rosa_transformer/csrc`. This directory contains no old optimized
backward engine and is not imported by production code.

`native_random_toy.py` and `training_round_tasks.py` define small datasets and
ordinary model scaffolding used by [the current toy runner](../benchmarks/subquadratic_toy.py).
They use the current public layer; they do not implement a credit engine.

[Current results](../docs/subquadratic-results.md) ·
[中文结果](../docs/subquadratic-results.zh-CN.md) ·
[Reproduction commands](../benchmarks/README.md)

The [projection path study](../docs/projection-path.md) traces hard
winners along realizable affine updates, differentiates integrated
row losses and tests transfer to the next batch. It includes a direct
native replay benchmark and matched initialization controls.

The [shared-shift study](../docs/shift.md) includes the probability law,
its tests and commands for reproducing the tables. The training controls
use [the same models and initialization](complete_training.py). The
[byte prediction study](shift_code_lm.py) reads the C++ corpus directly
from a pinned revision in Git history.

Files under `results/` are preserved historical evidence from earlier studies.
Their source identities, dates, failures, and scopes remain as recorded.
Statements such as “current” inside those frozen files refer to the measured
snapshot. See the corresponding study for its source revision and comparisons.
