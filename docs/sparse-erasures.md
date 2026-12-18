# Sparse symbol erasures in the training kernel

[How the index works](complete-pairs.md#sparse-symbol-erasures) · [Route identity](paired-erasures.md) · [Slope-free training objective](crossings.md)

These are historical results for [4901ef6](https://github.com/xiaoiecc/qkv-rosa-fast-exact-backward/tree/4901ef6e2461b3f51483abd86b00c032b1206f4a).
For the current kernel see [the endpoint bound and its measurements](winner-horizon.md).

The reference is [14473a4](https://github.com/xiaoiecc/qkv-rosa-fast-exact-backward/tree/14473a484f8928b1d442290c25f0b8bd0ebd497c).
The two versions have the same hard forward, rank projection, plane
statistic and physical flip objective. The change replaces the per-bit
conditional searches inside the existing API. There is no runtime
selection of an older training method. The default NBit layer is unchanged.

A candidate endpoint only needs its first three mismatching bits.
All the remaining bits in a symbol that only break matches can share
one erasure map. A simultaneous Q/K complement can restore a match
and needs a separate diagonal term. Disjoint later witnesses prune the
list of candidate endpoints without sampling. The new conservative
worst-case time bound for a stream is $O(T^3 b+T^2 b^2)$, down from
$O(T^4 b+T^3 b^2)$. Both bounds allow much cheaper independent random
streams. Neither is a tight lower bound. The plane pass also hoists
signed payloads and scaled adjoints out of its loop over bit planes.
This costs two additional arrays of $Tb$ doubles. It helps explain why
time can fall even at unchanged map counts.

## Protocol and scope

* Single CPU thread, Intel Xeon Platinum 8370C, PyTorch 2.16.0+cpu.
  Times include ordinary host variability. The Soft controls are
  [PyTorch formula reproductions](../research/complete_training.py)
  with the same hard forward. Narrow Soft uses width 4 and default
  Soft uses width 1. This experiment measures neither CUDA nor real text.
* One stream uses five paired inputs per cell, seeds 83000–83004.
  Random Q, K, V are independent normal logits. For aligned inputs
  set Q[1:] to K[:-1]. Imperfect inputs flip channel zero at every
  ninth Q position after aligning. Periodic inputs repeat eight random
  keys and align. Constant inputs have Q and K equal to one. V, the
  two embeddings and the upstream gradient remain random throughout.
* The first table times `_rank_credit` from a frozen forward cache,
  including array handling, the full local pair term and the plane
  term. It excludes forward and projection. Alternate the call order
  across seeds after loading both libraries. Report the ratio of the
  two medians, with one timed call per seed. The short follow-up
  repeats **all** eight widths at length 128 after observing noisy
  short timings. It takes the median of ten alternating calls per
  input before the median across inputs. It does not replace any
  cells in the first table.
* Raw calls use `perturbation_numpy` with no direction for the first
  differences alone and an independent normal direction for the full
  product. The latter returns both $d$ and $Hp$. Neither includes the
  plane term. The CSV field `rank_ms` identifies the current implementation
  for all three operations. Each comparison checks numerical agreement
  and the integer count of nonzero mixed terms.
* End-to-end runs use seeds 1501–1503, matched initializations, 240
  AdamW steps, batch 6 and the [seven synthetic tasks](plane-results.md#protocol).
  Rotate method order and warm each method for ten steps per task.
  The median time includes forward, backward and updates. It excludes
  initialization, data generation and final validation. These three
  seeds check trajectories and timing. The [12-seed loss study](plane-results.md#measurements)
  better describes variation relative to Soft.
* Threshold runs use seeds 1401–1405 and alternate method order. Observe
  the trailing 15-step mean every ten steps from 20 through 240. Count
  a miss as infinity when taking medians over all five runs. The median
  step and median time are computed separately. This is time to a sampled
  first crossing, with no requirement to stay below the threshold.
* The last table compares the mean number of maps over disjoint 30-step
  blocks in an independent replay against [the previous counts](../research/results/plane-work.csv).
  The winner lengths and nonzero interaction counts are checked for
  equality. Work counters measure algorithmic operations, not time.

## What the comparison shows

* All 16 random configurations of length 1,024 or 4,096 had lower
  median backward times. The short 4- and 12-bit cells were slower
  in the original run and faster on repetition. We keep both results.
  The 33× and 43× improvements on 8-bit periodic and constant examples
  describe long, shared matches. They do not describe random data.
* Raw signed products have a maximum absolute discrepancy of 3.05e−11.
  First-only results matched exactly on the measured inputs. At length
  4,096 the raw product took about 1% longer at 2 bits, and first-only
  calls regressed at 1, 2, 4 and 12 bits. This first-only measurement
  concerns the finite-difference API. The default layer does not call it.
* At 240 steps the two copy Transformers were 2.57× and 3.68× faster
  than the prior implementation, while two small retrieval tasks
  cost about 5% more. On 8-bit copy the time to loss 1.00 is close to
  narrow Soft with 4/5 crossings each. Five runs cannot establish a
  stable speed advantage. On 4-bit copy narrow Soft crosses sooner
  by the median clock, even though it takes more steps by the median
  step count. The new kernel preserves the earlier learning rule. It
  does not establish better loss than Soft on every task.

## One stream, backward bit scores

| Input | T | Bits | Previous ms | Current ms | Speedup | Maps before / after |
|---|---:|---:|---:|---:|---:|---:|
| random | 128 | 1 | 4.004 | 3.433 | 1.17× | 1.00× |
| random | 128 | 2 | 3.244 | 2.814 | 1.15× | 1.11× |
| random | 128 | 4 | 2.446 | 2.800 | 0.87× | 1.28× |
| random | 128 | 8 | 1.028 | 0.626 | 1.64× | 1.27× |
| random | 128 | 12 | 0.435 | 0.459 | 0.95× | 1.19× |
| random | 128 | 16 | 0.540 | 0.401 | 1.34× | 1.02× |
| random | 128 | 32 | 1.373 | 0.781 | 1.76× | 1.00× |
| random | 128 | 64 | 5.010 | 2.947 | 1.70× | 1.00× |
| random | 1024 | 1 | 64.166 | 50.476 | 1.27× | 1.00× |
| random | 1024 | 2 | 47.145 | 42.544 | 1.11× | 1.14× |
| random | 1024 | 4 | 34.436 | 30.012 | 1.15× | 1.28× |
| random | 1024 | 8 | 26.158 | 19.028 | 1.37× | 1.37× |
| random | 1024 | 12 | 7.335 | 5.472 | 1.34× | 1.29× |
| random | 1024 | 16 | 4.799 | 3.555 | 1.35× | 1.16× |
| random | 1024 | 32 | 12.924 | 7.659 | 1.69× | 1.00× |
| random | 1024 | 64 | 45.766 | 24.888 | 1.84× | 1.00× |
| random | 4096 | 1 | 356.980 | 284.584 | 1.25× | 1.00× |
| random | 4096 | 2 | 273.397 | 252.874 | 1.08× | 1.16× |
| random | 4096 | 4 | 207.947 | 171.339 | 1.21× | 1.29× |
| random | 4096 | 8 | 144.618 | 99.269 | 1.46× | 1.39× |
| random | 4096 | 12 | 88.261 | 72.529 | 1.22× | 1.33× |
| random | 4096 | 16 | 27.233 | 23.105 | 1.18× | 1.29× |
| random | 4096 | 32 | 48.619 | 32.245 | 1.51× | 1.00× |
| random | 4096 | 64 | 177.617 | 95.902 | 1.85× | 1.00× |
| aligned | 128 | 4 | 231.076 | 29.400 | 7.86× | 3.20× |
| aligned | 128 | 8 | 740.350 | 25.034 | 29.57× | 6.88× |
| imperfect | 128 | 4 | 3.536 | 2.347 | 1.51× | 1.83× |
| imperfect | 128 | 8 | 5.006 | 1.286 | 3.89× | 3.92× |
| periodic | 128 | 4 | 301.324 | 38.460 | 7.83× | 3.12× |
| periodic | 128 | 8 | 930.398 | 28.057 | 33.16× | 6.99× |
| constant | 128 | 4 | 370.208 | 30.439 | 12.16× | 3.98× |
| constant | 128 | 8 | 1220.566 | 28.508 | 42.81× | 7.95× |

The random grid has a geometric mean speedup of 1.33× and 22/24 faster cells. Across all 160 inputs the largest absolute credit discrepancy is 3.36e-13.

## Follow-up on short random streams, T = 128

| Bits | Previous ms | Current ms | Speedup |
|---|---:|---:|---:|
| 1 | 3.966 | 3.494 | 1.14× |
| 2 | 3.162 | 2.973 | 1.06× |
| 4 | 1.987 | 1.639 | 1.21× |
| 8 | 0.788 | 0.615 | 1.28× |
| 12 | 0.346 | 0.273 | 1.27× |
| 16 | 0.407 | 0.326 | 1.25× |
| 32 | 1.254 | 0.856 | 1.46× |
| 64 | 4.707 | 2.694 | 1.75× |

## Full training time in seconds for 240 steps

| Task | Previous | Current | Narrow Soft | Default Soft | Previous / current |
|---|---:|---:|---:|---:|---:|
| copy_lm8 | 8.017 | 2.179 | 1.812 | 1.881 | 3.68× |
| copy_lm4 | 10.701 | 4.160 | 2.120 | 2.201 | 2.57× |
| retrieval | 0.499 | 0.523 | 0.841 | 0.861 | 0.95× |
| retrieval_classification | 0.512 | 0.541 | 0.941 | 0.895 | 0.95× |
| dense_retrieval | 0.760 | 0.656 | 1.160 | 1.140 | 1.16× |
| context_recall | 1.267 | 1.250 | 1.073 | 1.117 | 1.01× |
| periodic_copy | 3.228 | 0.672 | 0.966 | 0.961 | 4.80× |

21/21 paired trajectories match in all recorded loss blocks, validation loss and accuracy.

## Mean loss over the last 15 steps, timing seeds only

| Task | Previous | Current | Narrow Soft | Default Soft |
|---|---:|---:|---:|---:|
| copy_lm8 | 0.86525 | 0.86525 | 0.92920 | 0.96532 |
| copy_lm4 | 0.83324 | 0.83324 | 0.89648 | 0.95233 |
| retrieval | 0.01403 | 0.01403 | 0.04724 | 0.16628 |
| retrieval_classification | 0.00339 | 0.00339 | 0.00380 | 0.00746 |
| dense_retrieval | 0.16460 | 0.16460 | 0.44693 | 0.21115 |
| context_recall | 0.00000 | 0.00000 | 0.00000 | 0.00000 |
| periodic_copy | 0.00052 | 0.00052 | 0.00027 | 0.00019 |

## Time to a trailing 15-step loss of at most 1.00

| Task | Method | Reached | Median step | Median seconds |
|---|---|---:|---:|---:|
| copy_lm8 | Current | 4/5 | 190 | 1.589 |
| copy_lm8 | Narrow Soft | 4/5 | 210 | 1.671 |
| copy_lm4 | Current | 5/5 | 170 | 2.698 |
| copy_lm4 | Narrow Soft | 4/5 | 180 | 1.602 |

## First-only and complete product calls

| Input | T | Bits | First old ms | First new ms | Speedup | Product old ms | Product new ms | Speedup |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| random | 4096 | 1 | 7.931 | 9.100 | 0.87× | 327.576 | 266.490 | 1.23× |
| random | 4096 | 2 | 6.186 | 6.750 | 0.92× | 246.187 | 248.660 | 0.99× |
| random | 4096 | 4 | 4.192 | 4.762 | 0.88× | 179.213 | 161.273 | 1.11× |
| random | 4096 | 8 | 5.326 | 4.571 | 1.17× | 119.476 | 82.679 | 1.45× |
| random | 4096 | 12 | 5.754 | 6.518 | 0.88× | 67.532 | 57.794 | 1.17× |
| random | 4096 | 16 | 2.954 | 2.226 | 1.33× | 13.207 | 10.413 | 1.27× |
| random | 4096 | 32 | 1.898 | 1.382 | 1.37× | 4.449 | 3.690 | 1.21× |
| random | 4096 | 64 | 3.629 | 2.525 | 1.44× | 7.337 | 3.909 | 1.88× |
| aligned | 128 | 4 | 0.731 | 0.748 | 0.98× | 223.757 | 29.711 | 7.53× |
| aligned | 128 | 8 | 0.730 | 0.530 | 1.38× | 736.032 | 25.704 | 28.64× |
| imperfect | 128 | 4 | 0.122 | 0.137 | 0.89× | 3.464 | 2.076 | 1.67× |
| imperfect | 128 | 8 | 0.110 | 0.086 | 1.28× | 4.742 | 1.144 | 4.14× |
| periodic | 128 | 4 | 0.563 | 0.675 | 0.83× | 284.009 | 37.623 | 7.55× |
| periodic | 128 | 8 | 0.906 | 0.335 | 2.70× | 936.428 | 31.687 | 29.55× |
| constant | 128 | 4 | 0.710 | 0.667 | 1.07× | 353.153 | 35.237 | 10.02× |
| constant | 128 | 8 | 1.125 | 0.745 | 1.51× | 1134.670 | 46.764 | 24.26× |

## Mean maps per step during training, seed 1401

| Model | Last step of block | Previous | Current | Ratio |
|---|---:|---:|---:|---:|
| copy_lm8 | 30 | 2270.2 | 1328.8 | 1.71× |
| copy_lm8 | 120 | 28762.1 | 5530.3 | 5.20× |
| copy_lm8 | 240 | 29275.3 | 5635.4 | 5.19× |
| copy_lm4 | 30 | 7948.2 | 5933.3 | 1.34× |
| copy_lm4 | 120 | 33747.4 | 14692.0 | 2.30× |
| copy_lm4 | 240 | 43445.3 | 17786.2 | 2.44× |

## Reproduction

Run at the repository root with the baseline commit available locally.
The archived reference is used by the research scripts only.

```bash
ref_dir=$(mktemp -d)
git archive 14473a484f8928b1d442290c25f0b8bd0ebd497c conv_rosa_transformer | tar -x -C "$ref_dir"
mv "$ref_dir/conv_rosa_transformer" "$ref_dir/previous"
export PYTHONPATH=.:research:"$ref_dir" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python research/benchmark_erasure.py --operation rank > research/results/erasure-kernel.csv
for op in short first product thresholds; do
    python research/benchmark_erasure.py --operation "$op" > "research/results/erasure-$op.csv"
done
python research/benchmark_erasure.py --operation train > research/results/erasure-training.csv
python research/geometry_bench.py --counts > research/results/erasure-work.csv
python research/report_erasure.py
python research/check_erasure.py
python tests/run.py --exhaustive
python tests/sanitize.py --tests sparse_erasures --no-leaks --output build/sparse-sanitizers.json
```

[Stress check](../research/check_erasure.py) compares first-only, arbitrary
signed products, rank scores and weighted scores against the previous
implementation on 1,800 generated streams through 64 bits. The final 14
rows carry the adjoints, or all rows on shorter inputs. The [native
checker](../tests/cpp/sparse_erasures.cpp) independently flips every
physical Q/K/V pair on the final output of each stream. It exhausts the
relevant Q/K strings for (bits, tokens) of (1, 8), (2, 5) and (3, 3),
then checks larger near-copies. It uses integer payloads, adjoints and
directions to permit exact equality checks.

The local environment could not initialize LeakSanitizer. The command
above enables AddressSanitizer and UndefinedBehaviorSanitizer with leak
detection off. Omit `--no-leaks` on hosts that support leak checks.
