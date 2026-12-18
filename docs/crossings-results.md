# Crossing-order experiments

These are historical measurements of [the coordinate-column rule at bf0afab](https://github.com/xiaoiecc/qkv-rosa-fast-exact-backward/tree/bf0afabf133c05131bd8118e6c5279aa7dec12e0). Run these commands at that revision. The current layer has [separate measurements](plane-results.md).

Seeds 1001–1012 were held back until the cross-channel rule was fixed.
Across these 252 CPU runs, mean training loss, mean last-15 loss and
validation loss were lower for rank than for the default Soft formula on
all seven tasks. Against narrow Soft, the counts were 3, 4 and 4 out of 7.
The most consistent gains are retrieval and the 4-bit copy Transformer.
The 8-bit copy Transformer loses clearly to narrow Soft. Its comparison
with default Soft is sensitive to a few seeds. The training and validation
sets are synthetic. These experiments cannot establish a general language
model improvement.

## Confirmation

All models use the same hard forward, batch size 6, AdamW and paired
initializations and examples. The learning rates were 0.005 on the two
one-block, untied copy Transformers and 0.017 otherwise. Validation uses
one separate batch of 128. The Soft formula is the PyTorch reproduction in
[complete_training.py](../research/complete_training.py) with width 1
(soft) or 4 (soft_margin), as in the [earlier study](complete-pairs-results.md).
The comparison uses identical steps. Wall time differs.

Each interval uses the 2.5th and 97.5th percentiles of 50,000 resampled
means of the within-seed differences, rank minus reference. These are
descriptive, unadjusted intervals with just 12 independent seed pairs per
task. A negative mean favors rank. All wins use strictly lower tail loss.

### Loss over steps 226–240

| Task | soft | soft_margin | rank |
|---|---:|---:|---:|
| retrieval | 0.14937 | 0.081619 | 0.0066538 |
| retrieval_classification | 0.012341 | 0.0028042 | 0.0029455 |
| dense_retrieval | 0.2651 | 0.27814 | 0.17407 |
| context_recall | 0.0018682 | 0.0011566 | 1.6082e-07 |
| periodic_copy | 0.010106 | 0.00083283 | 0.0038508 |
| copy_lm4 | 1.0693 | 0.95272 | 0.88925 |
| copy_lm8 | 1.1826 | 0.91275 | 1.0795 |

### Loss over steps 1–240

| Task | soft | soft_margin | rank |
|---|---:|---:|---:|
| retrieval | 0.26036 | 0.20875 | 0.14615 |
| retrieval_classification | 0.2059 | 0.189 | 0.20139 |
| dense_retrieval | 0.43725 | 0.35937 | 0.33783 |
| context_recall | 0.046121 | 0.043375 | 0.030299 |
| periodic_copy | 0.19213 | 0.12814 | 0.17658 |
| copy_lm4 | 1.8026 | 1.6177 | 1.6451 |
| copy_lm8 | 1.8859 | 1.6122 | 1.786 |

### Validation loss

| Task | soft | soft_margin | rank |
|---|---:|---:|---:|
| retrieval | 0.21221 | 0.079083 | 0.030496 |
| retrieval_classification | 0.042719 | 0.0027433 | 0.0028655 |
| dense_retrieval | 0.21252 | 0.20365 | 0.11559 |
| context_recall | 0.00031852 | 0.00054521 | 9.643e-08 |
| periodic_copy | 0.014356 | 0.00054948 | 0.0031093 |
| copy_lm4 | 1.0663 | 0.94855 | 0.8817 |
| copy_lm8 | 1.1838 | 0.91089 | 1.0595 |

### Paired differences over steps 226–240

| Task | Reference | Rank wins | Mean difference | Paired 95% interval |
|---|---|---:|---:|---:|
| retrieval | soft | 11/12 | -0.14272 | [-0.22375, -0.070289] |
| retrieval | soft_margin | 7/12 | -0.074965 | [-0.14036, -0.019287] |
| retrieval_classification | soft | 6/12 | -0.0093954 | [-0.02585, +0.00051564] |
| retrieval_classification | soft_margin | 4/12 | +0.0001413 | [-0.00080571, +0.0009262] |
| dense_retrieval | soft | 7/12 | -0.091029 | [-0.22864, +0.04565] |
| dense_retrieval | soft_margin | 9/12 | -0.10407 | [-0.24975, +0.042959] |
| context_recall | soft | 11/12 | -0.0018681 | [-0.0046108, +6.3465e-08] |
| context_recall | soft_margin | 8/12 | -0.0011564 | [-0.0033633, -2.7034e-07] |
| periodic_copy | soft | 9/12 | -0.0062551 | [-0.025406, +0.0075449] |
| periodic_copy | soft_margin | 7/12 | +0.003018 | [-0.00057438, +0.0095947] |
| copy_lm4 | soft | 12/12 | -0.18008 | [-0.22585, -0.13206] |
| copy_lm4 | soft_margin | 10/12 | -0.06347 | [-0.10315, -0.023669] |
| copy_lm8 | soft | 6/12 | -0.10307 | [-0.29948, +0.070624] |
| copy_lm8 | soft_margin | 2/12 | +0.16675 | [+0.077795, +0.26435] |

## Development comparisons

### Steps 46–60, seeds 801–820

| Task | soft | soft_margin | rank | independent | joint |
|---|---:|---:|---:|---:|---:|
| retrieval | 0.21999 | 0.20422 | 0.24275 | 0.21768 | 0.15504 |
| retrieval_classification | 0.21401 | 0.16069 | 0.11593 | 0.12252 | 0.14321 |
| dense_retrieval | 0.4392 | 0.31481 | 0.24215 | 0.29112 | 0.29594 |
| context_recall | 0.053246 | 0.04544 | 0.022131 | 0.02939 | 0.0061138 |
| periodic_copy | 0.11927 | 0.046026 | 0.074237 | 0.086307 | 0.052556 |
| copy_lm4 | 2.4321 | 2.3586 | 2.3532 | 2.3444 | 2.3151 |
| copy_lm8 | 2.4564 | 2.3612 | 2.4594 | 2.4709 | 2.4247 |

### Steps 226–240, seeds 901–912

| Task | soft | soft_margin | rank | independent |
|---|---:|---:|---:|---:|
| retrieval | 0.13925 | 0.15574 | 0.039129 | 0.19367 |
| retrieval_classification | 0.0041428 | 0.0035849 | 0.0030084 | 0.0043049 |
| dense_retrieval | 0.15601 | 0.1735 | 0.086456 | 0.34758 |
| context_recall | 0.015965 | 1.8399e-07 | 1.7321e-07 | 4.5324e-07 |
| periodic_copy | 0.0069987 | 0.0068535 | 0.00017676 | 0.00089424 |
| copy_lm4 | 1.0064 | 0.91343 | 0.89275 | 0.86019 |
| copy_lm8 | 0.9728 | 0.92495 | 0.98029 | 1.0684 |

The development seeds influenced the design. In the independent control,
each individual weight has a separate list of radii. To reproduce this
ablation only, replace the assignment to `scores` in `_Project.backward`
by `scores = _crossings(z, votes, h)`. This line also removes the relative
scaling, which is constant within each independent list. The joint column
is the earlier full-pair rule with a fixed width of 4. These comparisons
expose reversals across horizons. For example, short retrieval had worse
tail loss with rank than with default Soft after 60 steps. The 240-step
development and confirmation runs favor rank. The groups use separate
seeds, so the tables do not isolate the effect of changing the horizon.
The 60-step prototype was replayed with the shipped implementation for seed
801 on all seven tasks. All non-timing CSV fields matched.

## Timing on this CPU

Single process, one Torch thread, median seconds for 60 training steps
across seeds 1101–1103. The ratio is the median default Soft time divided
by the median rank time. The build cache was warm. Durations include the
model and optimizer, excluding batch preparation and validation. The other
files record elapsed time during concurrent experiments and should be
used for loss comparisons only. The PyTorch reference does not benchmark
the official CUDA implementation.

| Task | Soft seconds | Narrow Soft seconds | Rank seconds | Soft / rank |
|---|---:|---:|---:|---:|
| retrieval | 0.191 | 0.202 | 0.112 | 1.70× |
| retrieval_classification | 0.206 | 0.197 | 0.125 | 1.64× |
| dense_retrieval | 0.242 | 0.242 | 0.184 | 1.32× |
| context_recall | 0.221 | 0.258 | 0.256 | 0.86× |
| periodic_copy | 0.225 | 0.233 | 0.728 | 0.31× |
| copy_lm4 | 0.499 | 0.470 | 1.925 | 0.26× |
| copy_lm8 | 0.630 | 0.427 | 1.851 | 0.34× |

## Slope interventions

The [controls](../research/results/slope-controls.csv) comprise 1,600
60-step runs with seeds 701–720. The first 1,120 compare widths 1 and 4
on Q/K and V independently for both credit sources on seven tasks.
The other 480 compare quarter scaling, matching projection gradient
norms, swapping directions and shuffling attenuation on three tasks.
The matched norm is the Frobenius norm of the weight and bias gradients
within each projection. The hook rescales the whole adjoint entering
that projection, so upstream activations also see the intervention.
No credit or forward settings differ within a credit source.

| Task and credit | Width 1 | Q/K only at 4 | V only at 4 | Both at 4 | Norm only | Direction only | Shuffle |
|---|---:|---:|---:|---:|---:|---:|---:|
| Periodic copy, joint | 0.2298 | 0.1470 | 0.1199 | 0.0654 | 0.2282 | 0.0794 | 0.2070 |
| Periodic copy, Soft | 0.1741 | 0.1459 | 0.0822 | 0.0642 | 0.1507 | 0.0709 | 0.1557 |
| Copy LM 8, joint | 2.5079 | 2.4513 | 2.5089 | 2.4398 | 2.5049 | 2.4038 | 2.5108 |
| Copy LM 8, Soft | 2.4815 | 2.4125 | 2.4538 | 2.3877 | 2.5251 | 2.3629 | 2.5184 |
| Context recall, joint | 0.0072 | 0.0065 | 0.0058 | 0.0056 | 0.0078 | 0.0098 | 0.0048 |

The [280 first-step comparisons](../research/results/slope-first-step.csv)
count strict gradient sign reversals over coordinates active under either
width. The cosine uses concatenated Q/K/V weight and bias gradients.
Endpoint and bit fractions include all positions and null endpoints.

## Reproduce

Run from the repository root. The first four commands after setting
the environment write the data for confirmation, timing and development.
The two slope studies write separate tables with identical columns.
The summary script reads the checked-in CSVs and verifies the task,
method and seed grids as well as each training mean against its blocks.

```bash
export PYTHONPATH=. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
tasks="retrieval retrieval_classification dense_retrieval context_recall periodic_copy copy_lm4 copy_lm8"
python research/complete_training.py --tasks $tasks --orders soft soft_margin rank --steps 240 --seeds $(seq 1001 1012)
python research/complete_training.py --tasks $tasks --orders soft soft_margin rank --steps 60 --seeds 1101 1102 1103
python research/complete_training.py --tasks $tasks --orders soft soft_margin rank joint --steps 60 --seeds $(seq 801 820)
python research/complete_training.py --tasks $tasks --orders soft soft_margin rank --steps 240 --seeds $(seq 901 912)
python research/slope_study.py
python research/slope_study.py --tasks periodic_copy copy_lm8 context_recall --modes quarter size direction shuffle
python research/slope_study.py --probe
python research/report_crossings.py
python tests/run.py --exhaustive
```

Raw data for [60 steps](../research/results/crossings-training.csv),
[240 steps](../research/results/crossings-long.csv),
[confirmation](../research/results/crossings-confirm.csv) and
[single-process timing](../research/results/crossings-timing.csv).
