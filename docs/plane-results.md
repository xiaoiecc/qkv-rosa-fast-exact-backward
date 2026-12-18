# A slope-free update for the whole projection row

These measurements precede the sparse erasure kernel. Use [14473a4](https://github.com/xiaoiecc/qkv-rosa-fast-exact-backward/tree/14473a484f8928b1d442290c25f0b8bd0ebd497c) to rerun them. See [current timings and checks](sparse-erasures.md).

[Derivation and limits](crossings.md) · [Earlier slope controls](crossings-results.md) · [Pair kernel](complete-pairs.md)

## What changed

The new rule ranks the minimum relative Euclidean distance to a sign
boundary for an entire affine row. Each example and bit now have one
weight-side distance shared by all coordinates. One pooled ordering for
weights, one ordering per token for activations and two matrix products
suffice. This changes the local regression objective. The timing comparison
includes that algorithm change.

The new conditional expectation also keeps all same-plane terms in the
competition between matching keys. The old moment kept its constant and
linear terms. Both keep the complete hard single and paired responses.
No method is selected at run time.

## What the measurements support

* The 8-bit copy Transformer's last-15 loss fell from 1.0374 to 0.9026
  across 12 paired seeds. Every seed improved. Changing just the projection
  gave 0.8901. The experiment supports the projection change on this task.
  It provides no evidence of additional benefit there from the plane term.
* The plane term helped dense retrieval under the new geometry, from
  0.19583 to 0.08647. This comparison isolates the plane term. The previous
  combined rule reached 0.09295. On ordinary retrieval and periodic copy,
  the previous rule has lower mean tail loss than the new one.
* Compared with default Soft, the new rule has lower mean tail, all-step
  and validation loss on all seven tasks. Five of seven paired tail
  intervals exclude zero. Against width-4 Soft, four of seven tail means
  are lower, two intervals are wholly negative and one wholly positive.
  On 8-bit copy the tail difference is −0.0115 with interval
  [−0.0404, +0.0215]. Validation means favor rank on six tasks, while
  all-step means favor it on three. These are small synthetic tests.
* The isolated projection speedup increases from 10.84× to 151.68× across
  the measured shapes. The complete model still pays for exact pairs.
  The first 60 steps on the copy Transformers are about twice as fast
  as the previous method. The full 240-step traces below show why this
  number cannot be extrapolated. Both Soft controls are faster per step
  on the Transformers.

### Development observations

On 8-bit copy at 180 steps (seeds 701–706), changing the bit credits from
the previous rule to Soft with the old projection took mean last-15 loss
from 1.193 to 1.187. Keeping the previous credits and using the width-4
projection instead gave 1.097. Changing both gave 0.999. These exploratory
runs motivated the whole-row geometry. A separate dense diagonal
recurrence over all candidate suffix lengths showed early gains that did
not persist on longer runs and incurred quadratic time. The development
prototypes are excluded from the production rule and confirmation tables.

## Protocol

The five methods are the PyTorch Soft formula reproduction (`soft`),
its width-4 control (`soft_margin`), the
[earlier layer](https://github.com/xiaoiecc/qkv-rosa-fast-exact-backward/tree/bf0afabf133c05131bd8118e6c5279aa7dec12e0)
(`previous`), the earlier bit scores with whole-row projection
(`geometry`), and the new layer (`rank`). All use the same hard forward.
The two Soft controls use the formula in
[complete_training.py](../research/complete_training.py). These timings
do not benchmark the upstream CUDA implementation.

* **Loss.** 420 runs on seeds 1201–1212, batch 6, 240 AdamW steps, one
  validation batch of 128 examples per seed. Each method gets the same
  initialization and batches within a seed. The copy models have one
  layer, 16 channels and vocabulary size 16. They predict the next symbol
  of a random 8-symbol sequence repeated four times. The learning rate is
  0.005 for the Transformers and 0.017 otherwise. The last-15 statistic
  uses losses before updates 226 through 240. Each step column in the
  raw training CSV averages the ten steps ending at that index.
* **Uncertainty.** Wins count strictly lower rank loss. Differences are
  rank minus the indicated reference. The descriptive 95% intervals are
  percentiles of 50,000 resampled paired means across seeds, without
  multiple-comparison adjustment. Scores near zero can differ statistically
  with very little practical effect. No average across unlike loss scales
  is used.
* **Time.** Single-thread CPU, Intel Xeon Platinum 8370C, PyTorch 2.16.0+cpu.
  Timing uses separate serial runs. The 60-step table reports medians on
  seeds 1301–1303, with rotating method order. It includes forward,
  backward and optimizer steps and excludes data generation and validation.
  The 420 loss runs shared the machine and their times are excluded.
  The projection microbenchmark uses five interleaved trials after warmup
  with identical Gaussian inputs, fixed random weights and upstream bit
  scores. Ratios divide the separate medians.
* **Time to loss.** A separate warmed-up serial sweep covers 40 runs
  (seeds 1401–1405). Check the trailing 15 losses every ten steps from
  20 to 240. Report time through the optimizer step at the first successful
  check. Parentheses show how many runs reached the threshold. A miss
  counts as infinity in the median and a dash means fewer than three
  successes within the budget. A first crossing need not be sustained.
  The two thresholds are descriptive, chosen after the loss study.

## Measurements

### Steps 226–240

| Task | soft | soft_margin | previous | geometry | rank |
|---|---:|---:|---:|---:|---:|
| retrieval | 0.15088 | 0.12488 | 0.052181 | 0.11089 | 0.094145 |
| retrieval_classification | 0.0043285 | 0.002897 | 0.0030756 | 0.0028996 | 0.0030915 |
| dense_retrieval | 0.28813 | 0.083988 | 0.092946 | 0.19583 | 0.086466 |
| context_recall | 5.7462e-07 | 1.3562e-06 | 5.6877e-08 | 6.5207e-08 | 5.6842e-08 |
| periodic_copy | 0.015081 | 0.00074362 | 0.00034874 | 0.00053268 | 0.0011092 |
| copy_lm4 | 1.0229 | 0.92319 | 0.84744 | 0.85682 | 0.85268 |
| copy_lm8 | 1.0585 | 0.91408 | 1.0374 | 0.89013 | 0.90258 |

### Steps 1–240

| Task | soft | soft_margin | previous | geometry | rank |
|---|---:|---:|---:|---:|---:|
| retrieval | 0.3042 | 0.28498 | 0.22302 | 0.245 | 0.24195 |
| retrieval_classification | 0.2586 | 0.23158 | 0.24986 | 0.24867 | 0.25103 |
| dense_retrieval | 0.38026 | 0.32906 | 0.25811 | 0.3695 | 0.26528 |
| context_recall | 0.047177 | 0.035614 | 0.03049 | 0.030967 | 0.030693 |
| periodic_copy | 0.20172 | 0.12906 | 0.17078 | 0.17094 | 0.17198 |
| copy_lm4 | 1.7417 | 1.598 | 1.6 | 1.5874 | 1.5988 |
| copy_lm8 | 1.778 | 1.621 | 1.8048 | 1.663 | 1.6666 |

### Final validation loss

| Task | soft | soft_margin | previous | geometry | rank |
|---|---:|---:|---:|---:|---:|
| retrieval | 0.16554 | 0.15373 | 0.053236 | 0.1025 | 0.12394 |
| retrieval_classification | 0.0034779 | 0.0030734 | 0.0029333 | 0.0028695 | 0.0028329 |
| dense_retrieval | 0.32261 | 0.045379 | 0.079284 | 0.13111 | 0.04675 |
| context_recall | 4.0259e-07 | 1.0873e-06 | 5.2539e-08 | 6.1254e-08 | 5.7715e-08 |
| periodic_copy | 0.011498 | 0.00078813 | 0.00088499 | 0.0035512 | 0.00059334 |
| copy_lm4 | 1.0221 | 0.9146 | 0.83879 | 0.86076 | 0.84604 |
| copy_lm8 | 1.0484 | 0.90671 | 1.0281 | 0.88165 | 0.89629 |

### Paired tail-loss differences

| Task | Reference | Wins | Difference | 95% interval |
|---|---|---:|---:|---:|
| retrieval | soft | 7/12 | -0.056738 | [-0.19422, +0.099043] |
| retrieval | soft_margin | 7/12 | -0.030739 | [-0.1659, +0.11847] |
| retrieval | previous | 7/12 | +0.041964 | [-0.02189, +0.13322] |
| retrieval | geometry | 7/12 | -0.01674 | [-0.16209, +0.10763] |
| retrieval_classification | soft | 5/12 | -0.001237 | [-0.003854, +0.00030841] |
| retrieval_classification | soft_margin | 3/12 | +0.00019453 | [+8.7828e-06, +0.00036249] |
| retrieval_classification | previous | 7/12 | +1.5949e-05 | [-0.00044436, +0.00060774] |
| retrieval_classification | geometry | 5/12 | +0.00019188 | [-0.00021371, +0.00063386] |
| dense_retrieval | soft | 9/12 | -0.20166 | [-0.36174, -0.014185] |
| dense_retrieval | soft_margin | 6/12 | +0.0024777 | [-0.11932, +0.14014] |
| dense_retrieval | previous | 6/12 | -0.0064805 | [-0.041647, +0.026604] |
| dense_retrieval | geometry | 9/12 | -0.10936 | [-0.22346, -0.011403] |
| context_recall | soft | 11/12 | -5.1778e-07 | [-1.0238e-06, -1.3941e-07] |
| context_recall | soft_margin | 10/12 | -1.2994e-06 | [-3.7526e-06, -4.3214e-08] |
| context_recall | previous | 6/12 | -3.4059e-11 | [-1.6371e-08, +1.7193e-08] |
| context_recall | geometry | 7/12 | -8.3643e-09 | [-2.9373e-08, +9.3061e-09] |
| periodic_copy | soft | 10/12 | -0.013972 | [-0.026877, -0.0039603] |
| periodic_copy | soft_margin | 5/12 | +0.00036554 | [-0.00055579, +0.0011831] |
| periodic_copy | previous | 2/12 | +0.00076042 | [+0.00020304, +0.0014157] |
| periodic_copy | geometry | 5/12 | +0.00057648 | [-3.4527e-05, +0.0012631] |
| copy_lm4 | soft | 12/12 | -0.17023 | [-0.23109, -0.11217] |
| copy_lm4 | soft_margin | 10/12 | -0.070512 | [-0.11546, -0.034595] |
| copy_lm4 | previous | 5/12 | +0.0052391 | [-0.022586, +0.029362] |
| copy_lm4 | geometry | 5/12 | -0.0041411 | [-0.025768, +0.01636] |
| copy_lm8 | soft | 10/12 | -0.15594 | [-0.25298, -0.072131] |
| copy_lm8 | soft_margin | 7/12 | -0.011503 | [-0.040435, +0.021492] |
| copy_lm8 | previous | 12/12 | -0.13486 | [-0.18118, -0.094544] |
| copy_lm8 | geometry | 5/12 | +0.01245 | [-0.028816, +0.051707] |

### Training seconds for 60 steps

| Task | Soft | Narrow Soft | Previous | Rank | Previous / rank | Soft / rank |
|---|---:|---:|---:|---:|---:|---:|
| retrieval | 0.1835 | 0.1800 | 0.1052 | 0.1176 | 0.89× | 1.56× |
| retrieval_classification | 0.1829 | 0.1822 | 0.1069 | 0.1109 | 0.96× | 1.65× |
| dense_retrieval | 0.2679 | 0.2623 | 0.1909 | 0.1713 | 1.11× | 1.56× |
| context_recall | 0.2418 | 0.2329 | 0.2716 | 0.2587 | 1.05× | 0.93× |
| periodic_copy | 0.2266 | 0.2292 | 0.7505 | 0.6076 | 1.24× | 0.37× |
| copy_lm4 | 0.4789 | 0.5141 | 1.9441 | 0.9805 | 1.98× | 0.49× |
| copy_lm8 | 0.4322 | 0.4322 | 1.4868 | 0.6821 | 2.18× | 0.63× |

### Projection backward in milliseconds

| Batch | Tokens | Channels | Previous | Rank | Previous / rank |
|---:|---:|---:|---:|---:|---:|
| 6 | 31 | 16 | 14.1208 | 1.3028 | 10.84× |
| 2 | 128 | 32 | 81.4318 | 2.7712 | 29.39× |
| 2 | 256 | 64 | 768.6960 | 11.3265 | 67.87× |
| 1 | 512 | 128 | 3344.0392 | 22.0465 | 151.68× |

### Elapsed seconds to a training loss threshold

| Task | Method | ≤1.25 | ≤1.00 | All 240 steps |
|---|---|---:|---:|---:|
| copy_lm4 | soft | 1.369 (4/5) | — (2/5) | 2.006 |
| copy_lm4 | soft_margin | 1.064 (5/5) | 1.368 (4/5) | 1.943 |
| copy_lm4 | previous | 7.071 (5/5) | 9.521 (5/5) | 12.621 |
| copy_lm4 | rank | 3.533 (5/5) | 5.117 (5/5) | 8.414 |
| copy_lm8 | soft | 1.606 (4/5) | — (1/5) | 1.933 |
| copy_lm8 | soft_margin | 1.204 (5/5) | 1.642 (4/5) | 1.847 |
| copy_lm8 | previous | 8.925 (5/5) | 13.914 (3/5) | 12.032 |
| copy_lm8 | rank | 3.121 (5/5) | 4.371 (4/5) | 7.038 |

The full 240-step speedups over the previous rule are 1.50× (4-bit)
and 1.71× (8-bit) on this second timing sweep. The median times to
loss ≤1.00 are 1.86× and 3.18× faster, respectively. The latter
comparison has only three previous runs and four rank runs reaching the
target. Both width-4 Soft medians to this threshold are faster.

### Why a trained sequence costs more

[Work counters](../research/results/plane-work.csv) use one separate replay
of seed 1401, averaged per optimizer step in consecutive 30-step blocks.
For the 8-bit model, from the first block to the last, mean winning length
rose from 0.237 to 4.799. The number of single-edit maps per step grew
from 2,270 to 29,275 and their candidate visits grew from 12,775 to
215,981. Nonzero row-pair contributions grew from 43,110 to 287,893.
Visits in the two-repair search changed much less, from 2,398 to 2,753.

This behavior follows from a simple lower bound on this implementation.
At an active row of winning length $L$, each of the $2bL$ physical bits
of the two aligned substrings destroys that particular match when edited.
Hence at least $1+2bL$ one-edit maps are built, even when several map to
the same payload. In contrast, the projection orders have fixed sizes on
these batches. A bound for independent uniform streams cannot be applied
to the trained copy model.

## Reproduction

Run at the repository root on a checkout containing the previous commit.
The reference module is loaded from that commit in a temporary directory.
The benchmark control changes only the reference projection in its own
process. There is no legacy projection in the installed rank layer.

```bash
ref_dir=$(mktemp -d)
git archive bf0afabf133c05131bd8118e6c5279aa7dec12e0 conv_rosa_transformer | tar -x -C "$ref_dir"
mv "$ref_dir/conv_rosa_transformer" "$ref_dir/previous"
export PYTHONPATH=.:research:"$ref_dir" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
tasks="retrieval retrieval_classification dense_retrieval context_recall periodic_copy copy_lm4 copy_lm8"
results=research/results
python research/geometry_bench.py --tasks $tasks --orders previous rank soft soft_margin --seeds $(seq 1201 1212) --steps 240 > "$ref_dir/main.csv"
python research/geometry_bench.py --geometry-control --tasks $tasks --orders geometry --seeds $(seq 1201 1212) --steps 240 > "$ref_dir/geometry.csv"
awk 'FNR==1 && NR!=1 {next} 1' "$ref_dir/main.csv" "$ref_dir/geometry.csv" > "$results/plane-training.csv"
python research/geometry_bench.py > "$results/plane-projection.csv"
python research/geometry_bench.py --tasks $tasks --seeds 1301 1302 1303 --orders previous rank soft soft_margin --steps 60 > "$results/plane-timing.csv"
python research/geometry_bench.py --trace > "$results/plane-trace.csv"
python research/geometry_bench.py --counts > "$results/plane-work.csv"
python research/report_plane.py
python tests/run.py --exhaustive
```
