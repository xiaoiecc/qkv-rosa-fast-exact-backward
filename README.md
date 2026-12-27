# QKV-ROSA exact counterfactual backpropagation

QKV-ROSA retrieves the payload after the latest causal longest-suffix match. The default C++17 backward evaluates the finite change from every Q/K/V bit flip. One interval algorithm computes Q/K credit for all packed widths from 1 to 64 bits. It contracts inactive time gaps, accumulates one-symbol contributions by class and queries longer suffixes through an exact index. For independent uniform keys and an independent query stream, the expected time is $\widetilde O(T)$ at fixed width and joint budget. The general worst-case time bound is $\widetilde O(T^2)$ at fixed width and joint budget.

[Algorithm and complexity](docs/causal-interval-credit.md) · [Random QKV, full training steps and regressions](docs/causal-interval-results.md)

The layer fits an ordinary PyTorch model and optimizer:

```python
import torch
from conv_rosa_transformer.rosa_layer import NBitQKVRosa

layer = NBitQKVRosa(channels=128, n_bits=8)
optimizer = torch.optim.AdamW(layer.parameters(), lr=1e-3)
x = torch.randn(2, 32, 128)
target = torch.randn_like(x)

optimizer.zero_grad(set_to_none=True)
loss = (layer(x) - target).square().mean()
loss.backward()
optimizer.step()
```

[从四次方朴素做法开始的中文教程](ALGORITHM.zh-CN.md) · [English derivation](ALGORITHM.md) · [Formal proof](docs/subquadratic-proof.md)

## Direct QKV updates from joint perturbations

[Derivation and all measurements (中文)](docs/subset.md) · [Layer and step](conv_rosa_transformer/subset.py) · [Native contraction](conv_rosa_transformer/csrc/subset.h) · [Independent tests](tests/test_subset.py)

~~~python
import torch
from conv_rosa_transformer.subset import SubsetQKVRosa, SubsetStep

model = SubsetQKVRosa(32, 8)
qkv = SubsetStep(model)
other = torch.optim.AdamW(qkv.other_parameters(model), lr=0.003)
x, target = torch.randn(2, 3, 64, 32)

qkv.zero_grad()
other.zero_grad(set_to_none=True)
loss = (model(x) - target).square().mean()
loss.backward()
other.step()
qkv.step()
~~~

The forward pass uses the hard winner. The backward pass integrates
nonempty subsets over every aligned word and suffix length. Independent
isotropic probes on the two sides of each affine margin give the same
weight to its input and parameter votes. This removes both sorts. The
QKV update has no proposal, tunable sign slope or projection learning rate.
The conditional readout is a surrogate for the hard winner. The default
exact finite differences remain available separately.

Construct the two optimizers after tying modules, use one combined
backward per step and save both optimizer states. The research layer
supports CPU float32 and float64. Across 16 new seeds per task, mean
full-run training loss was lower on 8/8 tasks against both Soft references
with both native and unit-row initialization. Against unit-row Soft and
narrow Soft respectively, tail averages were lower on 7/8 and 6/8 tasks
and validation averages on 8/8 and 7/8. The small code model's paired
validation intervals include zero. A retrieval classification failure
and the remaining float32 sensitivity are documented in the study.

In single-thread CPU timing, geometric mean wall-clock speedups per
training step were 2.07× and 2.06× over the unit-row PyTorch Soft
references and 1.12× over the previous Subset layer. The native credit
kernel still takes quadratic time in sequence length and linear scratch
space. See the [paired records](docs/subset.md) for scope and limitations.

## Real loss along a shared QKV update

[Derivation and measured limits](docs/projection-path.md) · [Sparse CPU trace](conv_rosa_transformer/projection_path.py) · [Differentiable integral](research/path_integral.py) · [Training study](research/benchmark_path.py)

For fixed projection inputs, every logit crosses zero at most once on
a straight parameter update. The incremental matcher traces all stable
hard outputs on that segment, respecting shared weights and simultaneous
flips. A batch of changed rows suffices for an arbitrary row-separable
nonlinear loss. The uniform integral includes every interaction order
on this trajectory. Its endpoint derivatives are exact away from ties.
At a splitting tie the right derivative depends on the chosen direction.

The training study evaluates the real loss after a Witness/AdamW
proposal and selects a feasible final-layer step. It uses no sign
slope. On 16 new seeds of next-byte prediction, validation loss was
2.3420 vs 2.3530 for standard Soft, 2.3554 for narrow Soft and 2.3412
for Witness. With unit initial affine rows these became 2.3232, 2.3300,
2.3262 and 2.3202. The step correction improves some retrieval tasks
but costs more than Witness and can worsen periodic copy. The default
backward and optimizer are unchanged.

## Joint perturbations of hard winners

```python
from conv_rosa_transformer.rank_layer import ShiftQKVRosa

layer = ShiftQKVRosa(128, 8)
```

This research layer resolves the actual hard winner for each shared XOR
perturbation. Adjacent word differences let all relative masks use one
index. Its backward differentiates the probabilities with the current
discrete decoder fixed. It projects the routing signal on consecutive
reads and retains the original hard embedding adjoints. Pass the combined
loss through one backward call. The projection is nonlinear in the
upstream signal. There is no slope, training-time sampling or fallback
to the other training rules.

For independent uniform Q and K at fixed bit width, the cached score
calculation has expected time $O(T\log(2T))$ and linear auxiliary
space. Highly repetitive inputs can still take quadratic time.
Across 24 random shapes on one CPU thread, geometric mean speedup was
1.29× over Witness and 8.88× over Rank. These methods train with
different objectives.

Across 32 seeds on each of seven synthetic tasks, mean validation
loss was lower on seven tasks against the standard Soft VJP formula,
five against narrow Soft and two against Witness. Dense retrieval lost
to standard Soft on the replication cohort. On held-out C++ source,
Shift had higher mean validation loss than Soft (2.3830 vs 2.3783
nats per byte). Existing public defaults and exact physical flip APIs
remain unchanged.

[Joint law, proof and experiments](docs/shift.md) · [Reproducible study](research/benchmark_shift.py)

<details>
<summary>Earlier training objectives and measurements</summary>

## Joint perturbations across all suffix lengths

```python
from conv_rosa_transformer.rank_layer import WitnessQKVRosa

layer = WitnessQKVRosa(128, 8)
```

This experimental layer keeps the hard winner and the usual state
dict. Its backward analytically integrates joint perturbations of
physical Q/K/V bits at every order for each suffix match. It uses
the ratio of expected payload and expected matching mass, with one
null event. This surrogate differs from the expected hard winner.
It has no slope, pair budget or fallback to the pair algorithm.

On random QKV the expected bit-score cost at fixed width is
$O(T\log^2(2T))$ in a growing-word model. Compared to the previous
rank training rule, one CPU thread was faster on 24/24 configurations
(6.58× geometric mean). At an eight-thread limit the result was
22/24 (3.40×). On seven small synthetic tasks with twelve seeds
each, validation loss beat the CPU Soft VJP formula in 62/84 runs
and narrow Soft in 58/84. Periodic copy remains a weakness.
The exact single-flip and mixed-product APIs are unchanged.

[Joint law, proof, raw measurements and reproduction](docs/witness.md)

## Previous slope-free pair rule

RankQKVRosa uses complete two-bit interactions and solves
a finite least-squares problem over shortest directions to sign changes.
It averages conditional retrieval predictions over entire bit planes and
requires no slope, temperature or pair budget. Its optimum concerns the
prediction of feasible directions. End-to-end loss and cost depend on the task.

```python
from conv_rosa_transformer.rank_layer import RankQKVRosa

layer = RankQKVRosa(128, 8)
```

The native paired backward treats the physical V addresses first.
It then bounds the depth at which two different payloads can compete.
Sufficiently distant critical K edits cannot affect the same prefix.
The stronger single wins, so two length histograms contract whole
blocks of mixed responses. All pairs are included.

With fixed bit and lookup widths, bounded competition depth gives
quadratic time, even with linearly many promotions per row. The
unrestricted worst case remains cubic. At fixed width with iid uniform
K, expected bit-score time is near-linear in the growing-word model
even for Q chosen after seeing K.

Against d898a6e at equal thread limits, random rank bit scores across
24 configurations sped up by a geometric mean of 1.138× on one thread
and 1.097× with up to eight. A 512-step stream with a promotion at
every key sped up 5.88×. Periodic and constant Q/K with random V
slowed down. All measured training metrics except time agreed with
the previous rule. Mean validation loss beat Soft on six of seven
synthetic tasks and narrow Soft on five, with periodic copy losing
to both.

Set `ROSA_NUM_THREADS=1` to restrict native work to one thread.
By default the limit follows `OMP_NUM_THREADS` if set, otherwise eight.

[Current proof, timings and limitations](docs/competition.md) · [Previous endpoint bound](docs/winner-horizon.md) · [Earlier kernel](docs/sparse-erasures.md) · [Objective and proof](docs/crossings.md) · [12-seed loss study](docs/plane-results.md) · [Earlier slope controls](docs/crossings-results.md)

## Complete paired training baseline

To include every physical single and double flip, with a dense training
signal even across three-bit mismatches, use

```python
layer = NBitQKVRosa(128, 8, credit_order="full_second",
                   credit_to_logit="margin", trust_diagonal=0.,
                   moment_weight=1.)
```

The hard forward is unchanged. This configuration contracts every mixed
Q/K/V response and adds a differentiable one-symbol route statistic. The
latter is a surrogate. Set `moment_weight=0.` to study the local rule alone.
The independent `perturbation_numpy(cache, grad_y, direction)` API returns
the raw single differences and the exact mixed product for a frozen output
adjoint. Neither operation samples pairs. Complete pair evaluation can be
much slower than the default on repetitive inputs.

[Derivation and API](docs/complete-pairs.md) · [Current product timings](docs/winner-horizon.md#single-stream-milliseconds) · [Earlier training study](docs/complete-pairs-results.md)

## Existing first and selected-pair rules

```python
layer = NBitQKVRosa(
    channels=128, n_bits=8,
    credit_order="second",      # diagonal trust + selected joint-bit blocks
    randomized=True,            # compatible deterministic exact result
    backward_mode="exact",      # complete credit evaluation, no sampling
)

first_order = NBitQKVRosa(128, 8, credit_order="first")

approximate = NBitQKVRosa(
    128, 8, credit_order="second", backward_mode="approximate",
    approximation_rows=32, approximation_channels=0,
)
```

| Choice | Default | Meaning |
|---|---|---|
| `credit_order` | `"second"` | Original first-order finite credit, or a diagonal local model with selected joint-bit cooperation |
| `randomized` | `True` | Compatibility option for the complete engine and verified lookup caches in the sampled estimator |
| `backward_mode` | `"exact"` | All credit contributions, or an explicit residual-row/channel estimator |

The first and selected-pair rules use the same exact interval sweep. Explicit approximation samples residual rows or numerical channels. Joint-corner evaluation replays the causal forward on the two edited words.

**Migration:** remove the old Python `credit_engine` and `repair_samples` keyword arguments. Select the credit rule with `credit_order`; request statistical sampling through `backward_mode="approximate"` and `approximation_rows` / `approximation_channels`. In the C options struct, `repair_budget` is reserved and must be zero.

**Complete evaluation includes every term, but does not prescribe the old floating-point reduction order.** String comparisons, causality, and longest/latest ties are exact. Binary64 grouping and FFT introduce rounding. Switching the verified cache on and off within this engine leaves numerical outputs bitwise identical; explicitly approximate mode adds sampling error. The [numerical contract](docs/algorithm-reference.md) distinguishes these cases.

</details>

## Backward speed and memory

Across 96 independent Gaussian backward cases, the geometric mean speedup was **2.91× over merged main** and **0.82× against the former PR #12**. Across 24 full PyTorch mixer updates it was **2.01× over main** and **0.85× against #12**. The [paired report](docs/causal-interval-results.md) covers both references. It includes independent QKV, skewed bits, repeated inputs and complete CPU PyTorch optimizer steps. The raw samples include memory estimates and numerical differences for every native comparison.

## Documentation

| Document | Contents |
|---|---|
| [Algorithm](ALGORITHM.md) / [中文](ALGORITHM.zh-CN.md) | Finite-credit derivation and the earlier subquadratic construction |
| [Reference map](docs/algorithm-reference.md) / [中文](docs/algorithm-reference.zh-CN.md) | Invariants, boundaries, source files, tests, and proof references |
| [Native training](docs/native-training.md) / [中文](docs/native-training.zh-CN.md) | First order, diagonal trust, joint bits, and ordinary autograd integration |
| [Exact randomization](docs/exact-randomized.md) / [中文](docs/exact-randomized.zh-CN.md) | Full-key cache, collision handling, adaptive probing, and reproducibility |
| [Approximate backward](docs/randomized-backward.md) / [中文](docs/randomized-backward.zh-CN.md) | Complete residual rows, zero certificates, fixed-size channel sampling, and error |
| [Earlier structural-engine results](docs/subquadratic-results.md) / [中文](docs/subquadratic-results.zh-CN.md) | Timings, memory, approximation error, and measured historical comparisons |
| [Forward](docs/forward.md) / [中文](docs/forward.zh-CN.md) | Suffix-automaton reference and causal routing background |
| [C API](docs/native-api.md) · [Tests](tests/README.md) · [Benchmarks](benchmarks/README.md) | Interfaces and reproduction |

## Training and numerical scope

The default second-order option is a chosen local diagonal model, not the true Hessian of an arbitrary downstream network. Selected joint-bit corners are evaluated inside the component; the outer model and loss still run once. V and embedding gradients retain their complete baseline-route evaluation. Details and the joint budget are in the [training guide](docs/native-training.md).

The trust coefficients and joint proposer depend on the incoming gradient. Combine loss terms before a single backward when you want their combined rule; separate backwards need not produce the same update. Hard-credit double autograd is unsupported. These are properties of the training surrogate, separate from the speed of its credit engine.

This is a CPU implementation. CUDA tensors require transfers, and the reported environment is Linux/GCC. No fast-math, unsafe aliasing, or probabilistic route equality is needed.

## Install and verify

```bash
python -m pip install -r requirements.txt
python tests/run.py --exhaustive
```

The C++17 core compiles on first use from a source-hashed cache with `-ffp-contract=off`. A framework-free example uses the same native implementation:

```bash
c++ -O3 -std=c++17 -ffp-contract=off examples/native_training.cpp \
    conv_rosa_transformer/csrc/unified_core.cpp -o /tmp/rosa-native
/tmp/rosa-native
```

Packed symbols support `1 ≤ D ≤ 64`; empty streams are supported. The detailed shape and allocation limits are specified by [training.h](conv_rosa_transformer/csrc/training.h) and the [C API guide](docs/native-api.md).

## Attribution and license

The QKV-ROSA forward architecture comes from **Bo Peng (BlinkDL)** and the [RWKV-LM RWKV-v8 examples](https://github.com/BlinkDL/RWKV-LM/tree/main/RWKV-v8), including `samx_qkv_slow` / `ROSA_QKV_B_1bit` in [251024_rosaQKV_run.py](https://github.com/BlinkDL/RWKV-LM/blob/main/RWKV-v8/251024_rosaQKV_run.py). This independent implementation supports n-bit hard symbols, a learned empty payload, and complete single-bit counterfactual credits.

Copyright 2026 xiaoiecc. Licensed under the [MIT License](LICENSE).
