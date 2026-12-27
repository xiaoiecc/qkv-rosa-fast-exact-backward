# Exact hard winners under shared XOR perturbations

[Layer](../conv_rosa_transformer/rank_layer.py) · [CPU kernel](../conv_rosa_transformer/csrc/shift.h) · [Physical mask oracle](../tests/test_shift.py) · [Dense oracle](../tests/cpp/shift.cpp) · [Earlier suffix expectation](witness.md)

## 核心结论

研究目标是从联合扰动的整体分布出发，直接解析收缩任意阶贡献。这里给出一种可以精确处理**硬胜者竞争**的相关扰动分布。固定一行，让整条 Q 共享一个异或掩码，整条 K 共享另一个。两掩码之差为 $\delta$ 时，沿候选对角线的 $q\oplus k$ 必须连续等于 $\delta$。因此只需要在相邻词的异或差分上做**一次索引**。同一掩码下只保留最长、同长最新的那个地址。

计算的是逐行硬读出期望。训练时固定当前离散解码表，对掩码概率和 V 求导，并对连续读出时的路由信号做投影。一般逐位置独立翻转、改变字典后的全部有限差分、所有行共用同一次随机干预，以及任意网络上必然更低的 loss，均超出本结果。

~~~python
from conv_rosa_transformer.rank_layer import ShiftQKVRosa

layer = ShiftQKVRosa(channels=128, n_bits=8)
~~~

Forward, state dict and embedding adjoints follow hard QKV-ROSA. The
projection from bit scores to parameters is the [crossing rule](crossings.md).
The layer always evaluates one shift law. It has no slope, temperature,
sample count, mask cutoff or call into the pair or Witness algorithms.
Use one backward call on the combined loss. The routing projection makes
the training rule nonlinear in the upstream adjoint. Higher autograd
orders are unsupported.

## 1. A perturbation that preserves the whole competition

Fix a query row $t$. End $0\le r<t$ reads
$v_r=\mathrm{emb}_1\odot V_{r+1}$. A miss reads $v_\emptyset=\mathrm{emb}_0$.
Use binary words for XOR and signs in $\{-1,1\}$ for ordinary arithmetic.

On every Q position apply a common $b$-bit mask $A$. On every K position
apply $A\oplus\delta$, with $A$ uniform. A match of length $h$ at $r$
occurs exactly when

$$
q_{t-i}\oplus k_{r-i}=\delta,\qquad 0\le i<h.
$$

Every end belongs to exactly one possible nonempty shift
$\delta=q_t\oplus k_r$. Let $D_t$ collect these distinct shifts.
For each $\delta\in D_t$, maximize the pair (length, end)
lexicographically and write $(h_\delta,r_\delta)$ for the result.
All ends, including overlaps, see the same physical perturbation.
The newest endpoint of the class can lose to an older one. In particular
the zero shift, when present, has exactly the original hard winner.

For example let K be $(-,+,+)$, with signs repeated across a word, and
let Q end in $(+,-)$. Complementing Q makes the last two words $(-,+)$.
End 1 wins with length two. End 2 has length one. Under that shift the
entire read goes to $V_2$ and none to $V_3$.

## 2. From the distribution to a closed form

Freeze the discrete decoder just constructed. Use $x,y$ for sign means
of the Q and K **evidence** at this input. One proposal tests an empty
choice or a uniformly chosen bit of the newest word. Each prefix from
one through the winning length supplies one more proposal, testing all
its bits on the original signs. There are two units of null mass.
Equivalently, pick uniformly from the proposals and condition on success.
The mass of each shift, with $r=r_\delta$, is

$$
w_\delta(x,y)=
\frac{1+\sum_{j=1}^b(1+x_{t,j}y_{r,j})/2}{b+1}
+\sum_{\ell=1}^{h_\delta}\prod_{i=0}^{\ell-1}\prod_{j=1}^b
\frac{1+x_{t-i,j}y_{r-i,j}}2 .
$$

These products are exact agreement probabilities if evidence signs
are independent with the specified means. Each coordinate occurs at
most once inside one product. At the actual sign vertex every comparison
of one winner has the same relative mask. Thus the mass reduces to

$$
\boxed{w_\delta=1-\frac{\operatorname{popcount}(\delta)}{b+1}
       +[\,\delta=0\,]h_\delta .}
$$

Use probabilities $w_\delta/Z$ and $2/Z$ with $Z=2+\sum w_\delta$.
The null event can be realized by a uniformly random absent shift. If
the history contains all words, use a separate physical miss, setting
all past K to one uniform word and the newest Q to its complement.
The resulting mean of **actual hard reads** is

$$
Y_t=\frac{2v_\emptyset+\sum_{\delta\in D_t}w_\delta v_{r_\delta}}{Z}.
$$

Here the probability of a shift already includes the normalization.
The denominator is deterministic given the input. Each term in the
expectation first settles the hard competition. For $t=0$ the output
is always the null. The shift distribution is specific to the output
row. No common law over an entire random output trajectory is asserted.

The fixed choices of proposals, null mass, common masks and projection
are modeling assumptions. The absence of a fitted slope does not confer
optimality on these choices.

### Arbitrary orders

Write $F_t$ for the discrete hard read, $S$ for a realized mask on
physical coordinates, and $\Delta_i F(z)=F(z\oplus e_i)-F(z)$. At a
fixed input freeze the law. Commuting the flip operators gives the finite
identity

$$
\mathbb E F_t(z\oplus S)=
\sum_J \Pr(J\subseteq S)\,\Delta_J F_t(z).
$$

The coefficients are inclusion probabilities, not probabilities of
selecting exactly $J$. The common all-ones mask at relative shift zero
has positive probability, including when zero is a miss. Every subset
of Q/K coordinates therefore has a positive inclusion probability.
Individual differences may vanish or cancel. Only a highly correlated
subset of masks can occur as exact assignments. The formula imposes no
cutoff by degree.

The read is affine in the V signs at a fixed address. Integrating V with
its given means is exact. Alternatively flip every V bit independently
with probability $1/4$ and multiply the nonempty signed payload by two
for an unbiased estimate. The same expansion then applies to this
corrected read on all three streams. Mixed terms containing two
different V bits vanish. No V noise is sampled in code.

### A limitation that survives all orders

Take $t=2$ with $k_0=k_1$. Under every shared shift, either both newest
comparisons fail or both succeed. End 0 has length at most one. End 1
then wins by length or recency. The probability of reading $V_1$ is
exactly zero. Under independent fair bits the event that only end 0
matches has probability $2^{-b}(1-2^{-b})>0$.

This separates degree coverage from support over changes of the
dictionary. The common masks can preserve collisions that positionwise
changes would resolve. This is one possible failure mechanism in dense
retrieval. The loss comparison alone does not identify the cause.

### What the backward computes

For each fixed decoder, differentiate the proposal probabilities in
the sign means. With routing adjoint $u$, the coefficient of a mass is
$\alpha_r=u^\top(v_r-Y_t)/Z$. Its bit derivative has three contributions.

* The first term gives $y_{r,j}/(2(b+1))$ on the newest query, and the
  analogous key derivative.
* At shift zero each age $i<h_0$ appears in $h_0-i$ complete tests.
  Its additional derivative is $(h_0-i)y_{r-i,j}/2$. These coefficients
  form a linear ramp for each of Q and K.
* At a mask with exactly one bit set, only the length-one complete test
  has a derivative, at the differing bit. Every longer test has at least
  two zero factors. Masks with two or more set bits still have the
  first term and a V contribution.

This is the derivative of the local normalized evidence law. Rebuilding
the discrete winner table after an input edit can change the winners,
available masks and lengths. Those changes are outside this derivative.
In particular the result has different semantics from the exact
[physical single and pair API](complete-pairs.md).

### Separating value error from route error

For the original hard path, call two adjacent rows supporting if both
have nonzero adjoints, both have a nonempty address, and those addresses
advance by one. This is a property of the cached path and the combined
backward signal. It can use support from the next row in backward.
Forward remains causal.

For a row with at least one supporting neighbor let $p$ be its hard
payload. Use the closest routing adjoint to $g$ satisfying
$u^\top p\le0$. Orthogonal projection on the closed half-space gives

$$
u=g-\frac{\max(0,g^\top p)}{\|p\|^2}p.
$$

Use $g$ for a zero payload or an unsupported row. The constraint stops
a positive radial residual from penalizing the current address solely
because shrinking its value would help. It can also protect a wrong
address. The projection minimizes the change to the adjoint under this
constraint, with no guarantee of optimal downstream loss.
V always receives the unprojected $g$ weighted by winner probabilities
and amplitude. Embeddings receive the original hard adjoints.

The projection is positively homogeneous but generally nonadditive.
Sending odd and even rows through separate calls eliminates all support,
giving an unprojected control with exactly the same shift calculation
up to floating-point accumulation order. A separately accumulated loss
can therefore train differently. The control is only used for evaluation.

## 3. Eliminating the shifts and the quadratic table

Define $Q'_i=q_i\oplus q_{i-1}$ and $K'_i=k_i\oplus k_{i-1}$.
For the unique shift at end $r$, the length is one plus the common
suffix length of $Q'$ and $K'$ ending at $t,r$. Indeed equality of
the two adjacent differences says that the two consecutive relative
masks are identical. Induction in either direction proves the claim.

Group by newest K word. Its latest end supplies the provisional winner.
Choose the smallest $D\ge2$ with $2^{bD}>T$.

1. For lengths $2,\ldots,D-1$ keep the latest end per packed K suffix.
   For a class, translate the query by its repeated mask and look up
   short lengths from longest to shortest.
2. For length $D$ index the $D-1$ adjacent differences, with postings
   ordered newest first. Visit the matching list and keep the strict
   length maximum per class. Every run longer than $D$ was visited on
   the same lag in the preceding row. One length and timestamp per lag
   suffice. The block size places no limit on a winning length.
3. The linear root weight times $2(b+1)$ is $b+2+q_t^\top k_r$.
   Maintain a matrix of $(k_r,1)$ outer $(V_{r+1},1)$ over the latest
   ends. Each step replaces just one representative. A longer winner
   with the same last word changes the numerator and the location of
   the K/V votes. Its root mass stays fixed. Apply only these corrections.
4. In reverse, each latest end owns a time interval ending when the
   next copy of its word enters. Two suffix-matrix evaluations give
   its total K/V votes by subtraction. A separate adjoint matrix adds
   back the removed radial component for V. The zero-shift linear ramps
   use difference arrays for slope and intercept. One-bit shifts require
   only one dictionary lookup per query bit.

The CPU kernel contracts the payload axis against the adjoint in the
same pass that updates the matrix. It never materializes a table of
row-by-candidate scores. SIMD targets, when available, perform the same
arithmetic. The computation uses binary64 accumulation.

### Cost of one cached stream

Let $H$ be the number of length-$D$ postings visited and $U$ the
number of distinct K words, bounded by $\min(T,2^b)$. Put
$A=TU$ if $D>2$ and zero otherwise. Short tables use geometrically
decreasing space, at most $O(T)$ entries in total. The implementation
bounds hash probes and keeps overflow in an ordered map. In a growing
word model a conservative time bound beyond the hard cache and the
crossing projection is

$$
O\!\left(Tb^2+Tb\log(2T)+TD + AD + b\min(TU,H+A) + H\right).
$$

The $AD$ term covers short lookups. At most one correction per changed
class and row takes $O(b)$ time. A posting itself takes constant time.
The auxiliary space is $O(Tb+b^2)$ including sign payloads and adjoints.

Under independent uniform Q and K the $D$ relative masks on a given
diagonal are independent and uniform. Hence
$\mathbb E H\le {T\choose 2}2^{-b(D-1)}$. This is $O(2^b T)$.
For fixed $b$ the expected time bound is **$O(T\log(2T))$** with linear
space. Even allowing $b$ to vary, if $D>2$ then $2^b\le\sqrt{T}$.
If $D=2$ the expected postings are at most $T^{3/2}/2$. These bounds
refer to the stated distribution. Repetitive data can require
$\Theta(T^2)$ postings. At fixed width the worst-case time bound is
$O(T^2)$. This improves the upper bounds of the earlier witness rule
for a different objective. It does not prove a matching lower bound or
a faster algorithm for the original exact Hessian-like product.

## 4. Evidence and scope

[First cohort](../research/results/shift-loss.csv) ·
[Replication and control](../research/results/shift-replication.csv) ·
[Random QKV](../research/results/shift-kernel.csv) ·
[Training time](../research/results/shift-timing.csv) ·
[Source-code prediction](../research/results/shift-code.csv)

### Fixed-step training

All methods use the same hard forward, starting parameters, data, optimizer
and step count. Each run has 240 AdamW updates, batch size six, and one
fixed validation batch of 128 examples at the end. The rate is 0.005 on
copy LMs and 0.017 on the other tasks, following the prior study. Soft
and Narrow are the [CPU autograd controls](../research/complete_training.py)
with softsign widths 1 and 4, following the wjie98/rosa_soft formula.
Rank is the earlier two-flip training rule plus its plane expectation.
Witness uses the earlier count of suffix matches. Loss is lower when
better. The units vary across tasks, so averaging loss across tasks would
give misleading weights.

We used the same synthetic task families for development, exploring
shift masses, treatment of V and routing projections on seeds drawn from
1811, 1851–1855 and 1861–1866. The formula was fixed before the first
evaluation cohort (19101–19116). A second cohort (19201–19216) tested
replication and the projection ablation. It was added after seeing the
first cohort. All 32 seeds are included. This gives 1,120 main runs
and 112 ablations. Multi-process training times are discarded.

* In cohort one mean validation loss beat standard Soft on all seven
  tasks. In cohort two it beat Soft on six. Dense retrieval went from
  0.1672 vs 0.2354 in cohort one to 0.2230 vs 0.1713 in cohort two.
* Pooled over both cohorts, validation and last-15 loss each beat
  standard Soft in **152/224** paired runs and all seven task means.
  The analogous counts against Narrow were 125 and 118, with five
  and six lower task means. The all-step mean lost to standard Soft
  on retrieval classification. The all-step count against it was 158.
* Validation wins were only 88/224 against Witness and 100/224 against
  Rank. Both beat Shift on average in five tasks. The Witness advantage
  on dense retrieval was particularly large. Lower mean loss against
  Soft on that task came with just 12/32 paired wins. The evidence
  does not justify replacing every baseline.
* The paired median intervals against standard Soft exclude zero in
  favor of Shift on copy 4, retrieval, context recall and periodic copy.
  These are descriptive sign intervals using order statistics 10 and 23
  of 32 (97.99% coverage under independent continuous sampling), without
  multiple-comparison correction. Seeds are reused across tasks.

### Projection ablation

On the 16 replication seeds, removing the projection increased mean
periodic-copy validation loss from 0.00007546 to 0.7950, with 16/16
wins for the projected rule. This comparison isolates the projection
within Shift. It does not measure the effect of replacing Witness.
On dense retrieval removing it improved the mean from 0.2230 to 0.1747.
The two single-output tasks agree to the reported precision, as predicted
by the support condition. The projection is a source of both gains and
regressions.

On the previously diagnosed development seed 1811, the old Witness loss
0.164307 fell to 0.00000342112 with Shift. This is a regression check,
excluded from all main tables. The largest Shift periodic-copy loss in
the two evaluation cohorts was 0.0148447 on seed 19107.

### Validation loss over 32 seeds

| Task | shift | witness | rank | soft | soft_margin | wins vs witness | wins vs rank | wins vs soft | wins vs soft_margin |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| copy_lm8 | 0.910452 | 0.907533 | 0.886922 | 0.965491 | 0.901676 | 15 | 12 | 20 | 13 |
| copy_lm4 | 0.893757 | 0.869672 | 0.848497 | 1.00882 | 0.905762 | 6 | 4 | 26 | 20 |
| retrieval | 0.028597 | 0.00236864 | 0.0521054 | 0.193011 | 0.18977 | 11 | 18 | 24 | 22 |
| retrieval_classification | 0.00284681 | 0.00328207 | 0.00301896 | 0.00370089 | 0.00289664 | 11 | 14 | 18 | 14 |
| dense_retrieval | 0.195099 | 0.0394286 | 0.185699 | 0.203335 | 0.197722 | 8 | 16 | 12 | 15 |
| context_recall | 2.61728e-07 | 6.86486e-08 | 9.96769e-08 | 0.000455831 | 1.36637e-06 | 17 | 19 | 27 | 23 |
| periodic_copy | 0.000566119 | 0.00059161 | 0.000368315 | 0.00673772 | 0.000396173 | 20 | 17 | 25 | 18 |

### Cached bit-score time

One stream, one CPU thread, binary64, Intel Xeon Platinum 8370C,
GCC 14.2, PyTorch 2.16.0+cpu. A single hard cache is reused by all
methods. Call order rotates. The table reports medians across seeds,
with nine inner repeats at 128, three at 1024, and one at longer
lengths. The 24 main shapes use seven seeds each. Geometric means
use ratios of per-shape medians, without weighting long streams more.

| Random T | Shapes | vs Witness | Faster | vs Rank | Faster |
|---:|---:|---:|---:|---:|---:|
| 128 | 8 | 1.055× | 4/8 | 4.598× | 8/8 |
| 1024 | 8 | 1.353× | 7/8 | 10.45× | 8/8 |
| 4096 | 8 | 1.488× | 7/8 | 14.57× | 8/8 |
| Main grid | 24 | 1.285× | 18/24 | 8.879× | 24/24 |
| 8192, three seeds | 8 | 1.491× | 7/8 | 17.11× | 8/8 |

At 4096 the 1-bit case took 2.11 ms vs 10.14 ms for Witness and
259.4 ms for Rank. The 4-bit case regressed slightly against Witness
(5.62 vs 5.48 ms). At 8192 the 8-bit case regressed (16.53 vs 13.94 ms).
On the 4096 constant and periodic stress cases speedups against Witness
were 50.1× and 28.0×. At 128 on periodic 8-bit input it slowed to 0.57×.
The large stress cases have no Rank timing. The raw data retain all
measurements. These are costs of different training rules.

### Time inside the training loop

One CPU thread, three seeds 19101–19103, per-method warm-up, seconds
for 240 training steps. Data creation, compilation, optimizer creation
and final validation are outside the timer. The report checks all 105
reruns against the main cohort for matching validation loss and accuracy
to nine significant digits.

| Task | shift | witness | rank | soft | soft_margin |
|---|---:|---:|---:|---:|---:|
| copy_lm8 | 1.7967 | 1.3230 | 2.4936 | 1.9963 | 2.6172 |
| copy_lm4 | 1.7359 | 1.7278 | 3.6937 | 2.7476 | 2.4799 |
| retrieval | 0.6722 | 0.5744 | 0.6523 | 1.1136 | 1.0165 |
| retrieval_classification | 0.5768 | 0.6919 | 0.6110 | 1.0322 | 1.0053 |
| dense_retrieval | 0.5261 | 0.5065 | 0.6038 | 1.0552 | 1.0325 |
| context_recall | 0.6985 | 0.5961 | 1.0386 | 0.9768 | 1.0223 |
| periodic_copy | 0.4665 | 0.4649 | 0.6205 | 1.1894 | 1.2689 |

Shift was faster than both CPU Soft formulas on every task, and faster
than Witness only on retrieval classification. On short sequences the
cost of model operations and data conversion matters. Kernel ratios
should not be used to predict end-to-end acceleration. The timings are
specific to this host and implementation. No CUDA speed claim is made.

### Next-byte prediction on source files

This extra transfer test was added after the synthetic comparison.
The [script](../research/shift_code_lm.py) extracts only files already
present at [639c3cf](https://github.com/xiaoiecc/qkv-rosa-fast-exact-backward/commit/639c3cfc2475124b89bbde25107fbba40ca3b012).
It uses 33 implementation headers for training and 14 C++ test files
for validation. This is a split by file within one project. Both sides
share vocabulary and programming conventions.

The model has 35,616 parameters, two layers, 32 channels, 8-bit words
and tied Q/K. There are 6,501 training blocks and 1,649 validation
blocks with 64 targets each. Blocks do not cross files. For each of
eight seeds, 19301–19308, five models see identical batches sampled
with replacement. There are 512 AdamW steps at learning rate 0.003,
four blocks per update, 131,072 training targets per run and 105,536
validation targets. The metric is cross-entropy in nats per byte.

| Method | All steps | Last 32 | Validation | Shift validation wins |
|---|---:|---:|---:|---:|
| shift | 2.719009 | 2.138586 | 2.383012 | — |
| witness | 2.720867 | 2.118658 | 2.352513 | 1/8 |
| rank | 2.713380 | 2.125466 | 2.358649 | 1/8 |
| soft | 2.740938 | 2.145648 | 2.378277 | 1/8 |
| soft_margin | 2.720554 | 2.117636 | 2.354665 | 1/8 |

Shift improved mean training loss over standard Soft here, including the
last 32 steps. Its mean validation loss was higher by 0.00474 nats per
byte. It won only 1/8 validation pairs against each control. The result
does not establish transfer beyond the synthetic tasks. The corpus is
small and technical, and the evidence does not support a general
language-model training advantage.

## 5. Reproduction

Run from the repository root with Python, PyTorch, NumPy, Git history
containing the pinned corpus revision and a C++17 compiler.

~~~bash
export PYTHONPATH=.
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 ROSA_NUM_THREADS=1
python tests/run.py --exhaustive
python research/benchmark_shift.py loss --workers 7 > research/results/shift-loss.csv
python research/benchmark_shift.py replication --workers 7 > research/results/shift-replication.csv
python research/benchmark_shift.py kernel > research/results/shift-kernel.csv
python research/benchmark_shift.py timing > research/results/shift-timing.csv
python research/shift_code_lm.py --workers 7 > research/results/shift-code.csv
python research/report_shift.py
python research/complete_training.py --steps 240 --tasks periodic_copy --orders shift witness --seeds 1811
~~~

The [Python oracle](../tests/test_shift.py) explicitly applies all
ordered mask pairs on small streams, finds each winner from scratch
and differentiates the evidence expression with PyTorch. It also checks
a four-bit repair, a displaced latest end, threading and hard embedding
adjoints. The [dense C++ control](../tests/cpp/shift.cpp) enumerates
individual ends, decodes shifted words without the index, and computes
all per-age derivatives explicitly. It checks 1,636 streams across
widths 1–64. For a sanitizer run on Linux use

~~~bash
c++ -std=c++17 -O1 -g -fno-omit-frame-pointer -no-pie \
    -fsanitize=address,undefined -ffp-contract=off tests/cpp/shift.cpp -o /tmp/check-shift
ASAN_OPTIONS=detect_leaks=0 /tmp/check-shift
~~~
