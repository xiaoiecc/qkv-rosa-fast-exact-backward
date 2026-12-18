# Complete pairs and the route moment on CPU

These measurements precede the sparse erasure kernel. Use [14473a4](https://github.com/xiaoiecc/qkv-rosa-fast-exact-backward/tree/14473a484f8928b1d442290c25f0b8bd0ebd497c) to rerun them. See [current timings and checks](sparse-erasures.md).

Use the [algorithm and API](complete-pairs.md) to distinguish three objects.
The raw product is a complete mixed difference at a fixed output adjoint.
The local training rule normalizes conditional responses. The joint rule adds
a dense route moment to that local credit. The last two are training estimators.

## Fixed-step learning experiment

We varied only the backward rule within each seed and task. The 7 tasks,
7 rules, and 20 seeds (601 through 620) give 980 runs. Each run uses 60
AdamW updates, batch 6, fixed minibatches across methods, and a separate
validation batch of 128 after training. Each task uses the same initialization
for all rules within a seed. Earlier trials with different seeds informed the
choice of settings, including the width of the margin derivative and the
removal of the trust penalty. The tasks themselves were visible during
development. There is no external corpus or large-model result here.

The first five tasks are the existing [toy models](../research/training_round_tasks.py)
with learning rate 0.017 and `queries=16`. Several use deliberately initialized
codes. Classification uses cross entropy. The other four use half the sum of
squared errors per row. Copy LM uses a randomly initialized one-block
RosaTransformer, width 16, independent Q/K projections and learning rate
0.005. Each example repeats eight independent uniform tokens from a vocabulary
of 16 four times. The loss includes all 31 next-token predictions, including
the initial unpredictable positions.

Soft is a PyTorch implementation of the [dense Soft VJP equations](https://github.com/wjie98/rosa_soft/blob/ef7473f5ec10ce1c850393d833a96a2e2ba3055d/docs/DESIGN.md)
with scale 1, mismatch scale 3, dropout 0 and sign slope
$1/(1+|z|)^2$. All methods use this repository's hard forward and hard
embedding adjoints. The Soft sign carrier uses the detached value amplitude.
This is a CPU formula comparison. The original CUDA kernels were not timed.

### Loss by task

Each cell averages across seeds. Train includes all 60 pre-update losses.
Tail includes steps 46–60. Validation is measured on the final hard model.

| Task | Soft train | Joint train | Soft tail | Joint tail | Soft validation | Joint validation |
|---|---:|---:|---:|---:|---:|---:|
| Retrieval | 0.7454 | 0.6927 | 0.3262 | 0.1887 | 0.3220 | 0.1922 |
| Classification | 1.0123 | 0.9931 | 0.2331 | 0.1935 | 0.1602 | 0.1142 |
| Dense retrieval | 0.8267 | 0.7208 | 0.4609 | 0.2037 | 0.4186 | 0.1862 |
| Context recall | 0.1635 | 0.0996 | 0.0791 | 0.0056 | 0.0517 | 0.0022 |
| Periodic copy | 0.6316 | 0.5473 | 0.1704 | 0.0916 | 0.1379 | 0.0547 |
| Copy LM, 4 bits | 2.6558 | 2.6184 | 2.4401 | 2.3221 | 2.3272 | 2.1579 |
| Copy LM, 8 bits | 2.6726 | 2.6674 | 2.4783 | 2.4448 | 2.3554 | 2.2961 |

Joint has lower means in all seven rows on all three measures. An average
advantage does not imply a win on every seed. In particular the 8-bit LM
gap is small, and classification has a wide interval.

### Paired differences

Negative favors joint. Each interval is the 2.5 and 97.5 percentiles of
50,000 resampled means of the 20 paired differences. Intervals are descriptive
per task and are not adjusted for multiple comparisons. The last column
counts seeds with strictly lower joint tail loss.

| Task | Train difference | 95% interval | Tail difference | 95% interval | Tail wins |
|---|---:|---:|---:|---:|---:|
| Retrieval | -0.0527 | [-0.1089, +0.0048] | -0.1376 | [-0.2211, -0.0524] | 14/20 |
| Classification | -0.0192 | [-0.1019, +0.0616] | -0.0396 | [-0.0965, +0.0128] | 11/20 |
| Dense retrieval | -0.1059 | [-0.1766, -0.0329] | -0.2572 | [-0.3166, -0.1939] | 18/20 |
| Context recall | -0.0639 | [-0.0763, -0.0526] | -0.0734 | [-0.0962, -0.0520] | 20/20 |
| Periodic copy | -0.0844 | [-0.1280, -0.0406] | -0.0789 | [-0.1214, -0.0408] | 18/20 |
| Copy LM, 4 bits | -0.0374 | [-0.0498, -0.0247] | -0.1179 | [-0.1499, -0.0853] | 19/20 |
| Copy LM, 8 bits | -0.0052 | [-0.0225, +0.0118] | -0.0335 | [-0.0845, +0.0179] | 13/20 |

### What contributed to the result

All entries below are mean tail losses. First and selected are the original
rules at default settings. Narrow Soft replaces its slope by $1/(1+4|z|)^2$.
Selected M applies the margin chain to the selected-pair method with zero
trust penalty. Local uses the same chain with complete normalized
interactions. Joint adds the route moment at weight one.

| Task | First | Selected | Soft | Narrow Soft | Selected M | Local | Joint |
|---|---:|---:|---:|---:|---:|---:|---:|
| Retrieval | 0.7213 | 0.3686 | 0.3262 | 0.2770 | 0.5331 | 0.2756 | 0.1887 |
| Classification | 0.8367 | 0.5567 | 0.2331 | 0.2136 | 0.4000 | 0.2157 | 0.1935 |
| Dense retrieval | 1.2707 | 0.3154 | 0.4609 | 0.3410 | 0.3314 | 0.3140 | 0.2037 |
| Context recall | 0.0196 | 0.0220 | 0.0791 | 0.0409 | 0.0054 | 0.0059 | 0.0056 |
| Periodic copy | 2.4908 | 0.4860 | 0.1704 | 0.0668 | 2.1180 | 0.0922 | 0.0916 |
| Copy LM, 4 bits | 2.6283 | 2.7790 | 2.4401 | 2.3674 | 2.5883 | 2.3333 | 2.3221 |
| Copy LM, 8 bits | 2.7520 | 2.7761 | 2.4783 | 2.4002 | 2.7096 | 2.5265 | 2.4448 |

Changing only the Soft slope is a strong control. Narrow Soft wins on
periodic copy and the 8-bit LM against joint. On the 8-bit LM, local alone
loses to default Soft. The dense term reverses that comparison. In context
recall even the selected rule with the adjusted mapping is competitive.

### Update cost

Median milliseconds per optimizer step, measured over each complete training
loop and then across seeds. The Python Soft reference materializes a dense
matrix and retains the ordinary hard embedding backward. These times describe
the supplied harness only. They do not predict accelerator performance.
Methods rotate order across seeds. Separate task processes shared this host.

| Task | First | Selected | Local | Joint | CPU Soft reference |
|---|---:|---:|---:|---:|---:|
| Retrieval | 1.78 | 1.96 | 1.82 | 1.81 | 3.50 |
| Classification | 2.28 | 2.45 | 2.26 | 2.34 | 4.65 |
| Dense retrieval | 2.41 | 2.80 | 3.53 | 4.00 | 6.44 |
| Context recall | 2.66 | 3.75 | 5.91 | 6.06 | 5.84 |
| Periodic copy | 1.64 | 2.14 | 11.61 | 11.86 | 3.88 |
| Copy LM, 4 bits | 4.81 | 7.04 | 22.89 | 23.21 | 9.61 |
| Copy LM, 8 bits | 4.03 | 4.40 | 10.20 | 14.35 | 7.44 |

Full interactions cost substantially more on periodic and repeated inputs.
Fixed-step wins do not establish fixed-wall-time wins. A user who only needs
selected interactions or only cares about latency may prefer the default.

## Random Gaussian Q/K/V

One stream, same cached hard forward per measurement, widths 1 to 64,
lengths 128, 1024 and 4096, seeds 97, 223 and 337. Each timed function is
warmed up. The harness rotates measurement order randomly over five repeats.
Times below are medians of per-seed medians, in milliseconds. The CPU was a
Xeon Platinum 8370C with GCC 14.2, NumPy 2.3.5 and PyTorch 2.16 CPU. The host
was shared with other work. Timings fluctuate, particularly below 1 ms.

### Same complete mixed product at length 128

The reference flips each of the $2Tb$ Q and K coordinates, runs an ordinary
native forward and first backward in batches of up to 64, subtracts the
unmodified first vector and zeros the diagonal. Symmetry supplies V rows
since the V/V block is zero. One replay measurement per seed includes
forming edited inputs and the batch calls. The new sweep reuses the original
route cache. Ratios are medians of per-seed ratios. The last column is the
largest absolute error over all seeds and coordinates for the signed test
directions. At larger widths many interactions vanish, making replay an
especially wasteful baseline.

| Bits | All anchors | Raw d and Hp | Ratio | Max error |
|---:|---:|---:|---:|---:|
| 1 | 23.227 | 3.644 | 6.3× | 5.7e-14 |
| 2 | 50.219 | 2.676 | 18.8× | 2.3e-13 |
| 4 | 78.454 | 1.927 | 43.5× | 1.7e-13 |
| 6 | 179.458 | 1.401 | 127.0× | 1.1e-13 |
| 8 | 331.024 | 0.528 | 394.2× | 5e-14 |
| 10 | 349.059 | 0.294 | 1115.1× | 3.6e-14 |
| 12 | 548.814 | 0.177 | 2255.9× | 3.8e-14 |
| 16 | 801.720 | 0.155 | 6093.6× | 1.2e-14 |

### Different workloads at length 4096

Old first and selected include native embedding and logit work. Raw d and
raw d + Hp return physical coefficients only. Local and joint include
embedding and Bernoulli chain work via the NumPy training API. The layer
experiment above uses the margin mapper instead. The last column is the
median count of nonzero mixed contributions before summing output rows.

| Bits | Old first | Raw d | Selected | Raw d + Hp | Local | Joint | Contributions |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 5.84 | 7.19 | 6.67 | 329.50 | 330.55 | 344.51 | 2304382 |
| 2 | 4.73 | 5.36 | 5.87 | 244.34 | 278.68 | 262.15 | 3527703 |
| 4 | 4.13 | 4.24 | 5.23 | 167.45 | 188.07 | 190.53 | 4332206 |
| 6 | 3.59 | 3.62 | 5.61 | 120.20 | 148.26 | 153.20 | 4193802 |
| 8 | 2.80 | 3.61 | 4.92 | 108.49 | 134.39 | 135.65 | 4097379 |
| 10 | 3.65 | 4.74 | 6.29 | 124.53 | 159.99 | 155.71 | 4476470 |
| 12 | 3.85 | 2.23 | 5.87 | 62.68 | 87.09 | 85.92 | 2661141 |
| 16 | 2.38 | 0.99 | 3.95 | 10.34 | 18.29 | 21.79 | 368439 |
| 24 | 1.23 | 0.66 | 1.82 | 4.59 | 7.19 | 14.97 | 4424 |
| 32 | 1.12 | 0.72 | 1.66 | 2.45 | 5.71 | 18.62 | 4 |
| 64 | 2.12 | 1.52 | 3.35 | 3.71 | 15.33 | 59.60 | 0 |

Raw d took less time than the old first backward in 64 of 99 cases.
At length 4096 it lost on several narrow widths. Complete pair computation
is slower than selecting one pair on typical long inputs. No result here
justifies replacing every existing default.

## Reproduction

[Training samples](../research/results/complete-pairs-training.csv) include
six consecutive ten-step means, validation, accuracy and elapsed time.
[Random timing samples](../benchmarks/results/complete-pairs.csv) also
include length 1024. Use the same software versions for close reproduction.
Small floating differences can change later hard decisions.

```bash
python tests/run.py --exhaustive
for task in retrieval retrieval_classification dense_retrieval context_recall periodic_copy copy_lm4 copy_lm8
do
    PYTHONPATH=. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python research/complete_training.py \
        --tasks "$task" --orders first second soft soft_margin second_margin full_second joint > "$task.csv"
done
for seed in 97 223 337
do
    OPENBLAS_NUM_THREADS=1 python -m benchmarks.complete_pairs --seed "$seed" --repeats 5 > "pairs-$seed.csv"
done
```

For the intervals, sort the 20 joint-minus-Soft differences by seed, then
run the following independently for each task and metric.

```python
draws = np.random.default_rng(251).choice(differences, size=(50000, 20))
bounds = np.percentile(draws.mean(axis=1), [2.5, 97.5])
```
