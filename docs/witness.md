# Contracting joint perturbations of QKV suffix matches

[Follow-up: true hard winners under correlated XOR masks](shift.md)

[Native implementation](../conv_rosa_transformer/csrc/witness.h) · [Layer](../conv_rosa_transformer/rank_layer.py) · [Physical enumeration](../tests/test_witness.py) · [Dense oracle](../tests/cpp/witness.cpp) · [Previous pair objective](competition.md)

The research goal is to start with a **joint distribution of physical
perturbations**, sum the contributions of every order analytically,
avoid a fitted sign slope, and improve both random QKV cost and training
loss against Soft VJP. The unresolved part is doing this for the
**winner itself** under general simultaneous changes of Q and K.

WitnessQKVRosa keeps the real hard longest-suffix forward. Its backward
uses an exactly marginalized count of matching suffixes, with value
and mass averaged before division. It is a new training objective.
It does not return the expectation of the hard winner, its full mixed
difference tensor, or the old Hessian-like product. The
[physical finite-difference API](complete-pairs.md) remains available.
The new layer always runs the same contraction, with no pair budget,
slope, temperature, input classifier or fallback to the pair kernel.

## Why two flips can buy nothing

At row $t$ let $R_t$ be the minimum Hamming distance of the newest Q
word to the $t$ past K words. A positive-length match is reachable
with $j$ flips exactly when $R_t\le j$. The newest aligned words must
agree, and repairing just that word is sufficient. Under iid uniform
keys independent of that query word,

$$
\Pr(R_t\le j)=1-\left(1-2^{-b}\sum_{i=0}^j {b\choose i}\right)^t.
$$

At $t=4095$ the median required budget is six for 32 bits and eighteen
for 64 bits. Even a perfect contraction of the first two orders can give
zero bit credit on almost every row. This argument does not assume that
learned signs stay random.

## Which competition can be integrated exactly?

There is a useful exact identity for arbitrary query noise with K
fixed. Read suffixes newest first. For an end $r<t$, let $a_r$ be the
largest common prefix length with any newer K end, zero if none. Let
$p_r$ be the newest such end for positive $a_r$, otherwise use the
null address. Write $v_r$ for the payload following end $r$ here.
Then for any random query $Q'$,

$$
\mathbb E F_t(Q',K,V)=v_\emptyset+
\sum_{r:\ a_r<r+1}
\Pr(Q'\text{ agrees with end }r\text{ for }a_r+1\text{ words})
(v_r-v_{p_r}).
$$

At a given length the current winner is the newest member of the
matching set. End $r$ first takes over at $a_r+1$, when its last newer
competitor disappears. Before this transition the newest match was
$p_r$. The changes on the realized path telescope. Taking an
expectation uses no independence assumption between candidates.
This derivation also holds conditionally on a random K. Computing
the outer K average is difficult because even one change can reorder
the parents. Freezing those parents while differentiating K misses this
effect. The production rule below does not freeze a winner tree.

## Physical experiment

Use signs in $\{-1,+1\}$. At a fixed row $t$, for every candidate end
$r<t$ and $1\le h\le r+1$, define a witness function on a full physical
bit assignment $x$,

$$
B_{trh}(x)=\prod_{a=0}^{h-1}\prod_{j=1}^b
\frac{1+q_{t-a,j} k_{r-a,j}}2,\qquad
F_{trh}(x)= B_{trh}(x) v_r,\qquad
v_r=\mathrm{emb}_1\odot V_{r+1}.
$$

$B$ tests an actual suffix of the hard problem. Each endpoint can
supply multiple witnesses. In particular, the sum of its unperturbed
tests equals its exact matched length. The training experiment counts
matching evidence at all lengths, including evidence from losing ends.

One way to sample the law is to choose a candidate $(r,h)$ uniformly
over all such tests and one zero-valued unit-mass null event. A common
factor of the number of events cancels in the ratio below. For a test,
call the oldest of its $h$ comparisons the boundary.

1. With probability one half retain all $b$ comparisons at the boundary.
   Otherwise draw one of the $b$ bit positions and an empty choice
   uniformly from the $b+1$ possibilities. Retain just the chosen
   position, or none. Let $A$ be the retained set. Retain all comparisons
   of the newer $h-1$ symbols.
2. Flip a fair coin independently for each retained comparison. Either
   flip both physical bits or neither. Thus their relative sign stays
   fixed. At all other Q and K coordinates flip independently with
   probability one half. The comparisons of a single test are disjoint
   physical pairs, so this defines one joint mask. The same bit can
   play different roles in other tests. No assumption of independent
   simultaneous winners is needed.
3. For each V sign independently choose with equal probability to keep
   it or refresh it with a fair sign. Use twice its perturbed value, so
   the conditional mean is its original value. Equivalently, integrate
   V analytically using linearity.
4. Score the perturbed mass $B$ and payload $2F$ with multiplier
   $2^{b-|A|}$. This cancels the chance of accidental agreement at
   every unrevealed boundary comparison. No large multiplier needs
   to be evaluated numerically.

These choices define the objective. The relative weighting of a complete
word and a single-bit observation, the empty choice, the correction for
accidental agreement and the unit null mass are modeling assumptions.
They are fixed across shapes, tasks and seeds. They do not follow from
a theorem of globally optimal network loss.

### Where all orders enter

For a test and its random physical mask $S$, define the linear
expectation operator $P f(x)=\mathbb E[2^{b-|A|} f(x\oplus S)]$.
Writing $\Delta_i f(x)=f(x\oplus\{i\})-f(x)$ and taking products
of commuting differences gives the **finite exact** identity

$$
P f(x)=\sum_{J\subseteq\mathcal B}
\mathbb E\left[2^{b-|A|}\mathbf1[J\subseteq S]\right]\Delta_J f(x).
$$

The full flip mask has positive probability even under the retained
constraints. Thus no order of the test is truncated. For $h=1$ and
the empty choice, every physical mask has positive probability. The
law at longer lengths correlates the retained pairs. One should not
read this as iid noise at all depths. A test involves at most $2bh$
route coordinates and one V coordinate per scalar component, and
mixed differences involving irrelevant coordinates vanish. The
highest-degree monomial of a length-$h$ full test contains all $2bh$
route signs. It has nonzero coefficient even after averaging, since
the full-revelation branch has positive weight.

This calculation is for **each witness**, not the mixed differences
of the hard argmax. The ratio uses separately contracted moments.
Taking a ratio inside the expectation would give a different update.

## Eliminating the distribution

Let $m_{tr}$ count differing bits, $I_{tr}=[m_{tr}=0]$, and

$$
C_{tr}=\frac{1+b-m_{tr}}{2(b+1)}
       =c+u\,q_t^\top k_r,\qquad
u=\frac1{4(b+1)},\quad c=\frac12-bu,\quad d=\frac12.
$$

All retained comparisons must agree. The expected corrected mass at
the boundary is $C_{tr}+d I_{tr}$. In the partial branch one empty
choice and $b-m_{tr}$ retained bits succeed. Every newer symbol must
agree in full. Summing over $h$ now gives the entire distribution in
one scalar recurrence,

$$
W_{tr}=C_{tr}+I_{tr}(d+W_{t-1,r-1}),\qquad W_{t,-1}=0.
$$

Equivalently $W$ is the number of fully matched words plus $C$ of
the first mismatching word, if present. Define

$$
Z_t=1+\sum_{r<t}W_{tr},\quad
N_t=\sum_{r<t}W_{tr}v_r,\quad
Y_t=N_t/Z_t.
$$

The null carrier has zero value. The actual forward still uses the
learned null embedding. The soft quantity $Y_t$ is used only to derive
bit credit. For example with two different payloads and two matches,
both can affect $Y_t$ even though the hard operator reads only one.
This is the remaining modeling gap.

### Reverse rule

Extend the two moments separately by their multilinear polynomials on
signs. Equivalently, interpolate each source sign by an independent
Bernoulli variable with that mean. Each aligned prefix uses any given
coordinate at most once. Consequently the partial derivative of either
moment at a sign vertex is its positive-minus-negative contrast divided
by two. Apply the quotient rule **after** this operation. The derivative
of the ratio need not equal its centered finite difference.

With frozen row adjoint $g_t$, set $h_t=g_t/Z_t$ and
$\beta_t=-h_t^\top Y_t$. The adjoint to each $W_{tr}$ from this row is

$$
A^0_{tr}=h_t^\top v_r+\beta_t.
$$

Include later rows with $A_{tr}=A^0_{tr}+I_{t+1,r+1}A_{t+1,r+1}$,
using zero beyond the sequence. The local Q increment for bit $j$ is

$$
A_{tr} k_{r,j}\left(u+
\frac{d+W_{t-1,r-1}}2
\prod_{i\ne j}\frac{1+q_{t,i}k_{r,i}}2\right).
$$

K has the symmetric expression. V receives
$W_{tr}\,\mathrm{emb}_1\odot h_t$. Embeddings retain the adjoints
of the true hard read, and the [crossing projection](crossings.md)
maps the sign credits to inputs and parameters. There is no tunable
sign derivative.

**Four-bit check.** With one candidate, four disagreements, unit
amplitude, first V bit positive and unit adjoint on that output, all
physical first and second responses vanish. The new mass is $1/10$,
$Z=11/10$ and the V score is $1/11$. For positive Q and negative K
the Q and K scores per bit are $-5/121$ and $5/121$. The
[physical test](../tests/test_witness.py) checks these numbers.

## Eliminating the quadratic table

Every $C$ is linear in one word given the other. For example, to
accumulate $\sum_{r<t} C_{tr}(v_r,1)$ it suffices to maintain the
prefix matrix $\sum_{r<t}(k_r,1)(v_r,1)^\top$ and multiply it by
$(u q_t,c)$. An exact newest-word match opens the older history. A
single mismatching bit can do the same when taking a contrast. With
one-bit words even the exact group can contain half the history.

Pack $D$ consecutive symbols, newest in low bits, choosing the smallest
positive $D$ for which $(b+1)2^{bD}>T$. This is a storage choice. No
context is discarded at $D$. Write $I_a$ for agreement of the newest
$a$ whole symbols, with $I_0=1$, and $C_a=C_{t-a,r-a}$. For $r+1\ge D$
unroll the recurrence just once per block,

$$
B=C_0+\sum_{a=1}^{D-1}I_a(d+C_a),\qquad
W_{tr}=B+I_D(d+W_{t-D,r-D}).
$$

For $r+1<D$ stop the sum at $r$ and add $d I_{r+1}$ in place of the
deferred term. This left boundary matters even on long sequences.

* At each depth $a<D$ keep the prefix matrix per exact $a$-word
  context. The next older word supplies its sign coordinates.
  Read the matching bucket with constant coordinate $c$ for the root
  or $c+d$ for positive depths. This computes all of $B$ including
  its mass without visiting the underlying ends.
* The derivative of the terminal linear term comes from the same
  matrix. For each earlier bit compare the ordinary prefix bucket
  with the one obtained by flipping that bit. The half-difference
  oriented by the current sign is its derivative. For K and V the
  reverse sweep uses the transposed construction. The table now
  stores Q and $(h_t,\beta_t)$ and scans the future queries eligible
  for the current key.
* Only the deferred term needs individual full-block candidates.
  Use one posting stack per packed word. During the forward sweep
  visit equal blocks, adding their deferred values. In reverse visit
  equal blocks and all blocks with one mismatching bit. If there
  are two or more mismatches, both $I_D$ and its first contrasts
  vanish. This is a derivative of a whole-block indicator inside the
  contraction. The order of the original perturbations is unrestricted.
* Store a scalar state per lag $t-r$ and residue $t\bmod D$. Successive
  blocks use the same entry. An exact block propagates its total
  adjoint into the previous block, including that block's local $B$
  even if it is far from matching. A one-bit neighbor only contributes
  to the differing coordinate. To reconstruct the older weight in
  reverse, subtract $D$ from the saved run weight across an exact
  block. Otherwise scan back to the first mismatch. Within each
  lag and residue these scanned runs are disjoint apart from their
  boundary. A mismatch ends a run. The next visited exact block
  reuses its length. No triangular tape of alignments is allocated.

### Bound

Let $H_0,H_1$ count exact and one-bit full-block pairs over all rows.
The short tables occupy $O(Tb+b^2)$ words by geometric summation,
including the root. The extra lag storage is $O(TD)$. For a single
stream the bound beyond the hard cache and the crossing projection is

$$
O\!\left(T b^3D^2 + TbD\log(2T)
         + H_0 bD^2 + H_1 b \right).
$$

There are $O(1+ab)$ matrix reads of size $O(b^2)$ for a query at
depth $a$. Short left boundaries fit in the same budget. The
dictionary uses full-word equality with bounded probing and an ordered
overflow map. Each exact visit can evaluate $O(bD)$ older-block
contrasts costing $O(D)$ each. Neighbor visits require a value dot
product and one differing bit. Scanning back costs at most $O(D)$ per
exact block plus $O(1)$ per visited boundary by the run argument.

For independent uniform Q and K,

$$
\mathbb E H_0\le {T\choose 2}2^{-bD},\qquad
\mathbb E H_1\le {T\choose 2} bD\,2^{-bD}.
$$

Linearity of expectation suffices despite overlapping windows. Thus
for fixed $b$ the expected cost is $O(T\log^2(2T))$ with
$O(T\log(2T))$ space in a growing-word model. The unconditional
upper bound is $O(T^2\log^2(2T))$ at fixed $b$. Highly repetitive
inputs can actually visit quadratically many equal blocks. Within the
library's shape limits the selected block fits in 64 bits. This
analysis concerns the witness bit scores. The previous rank objective
already had an expected near-linear bound on random inputs. They have
different constants and compute different quantities.

## Evaluation and limitations

* Against [72e5349](https://github.com/xiaoiecc/qkv-rosa-fast-exact-backward/commit/72e5349d10184653d28421c8e3b806cf5f0287f4),
  the bit-score geometric mean speedup on the 24 random shapes was
  6.577× serial and 3.399× at an eight-thread limit. All 24 improved
  in serial. The new implementation only splits independent streams.
  The older kernel can split a single stream. Two 64-bit shapes
  regressed at the eight-thread limit.
* In the [12-seed study](../research/results/witness-loss.csv)
  validation loss beat Soft on 62/84 paired runs and narrow Soft on
  58/84. The last-15 counts were 60 and 58. Mean validation losses
  favored Witness in six and five tasks respectively. Classification
  against standard Soft was essentially tied. Against the previous
  rank layer validation wins were 44/84.
* Periodic copy is a clear limitation. Seed 1811 had validation loss
  0.164307. The other eleven were below 0.00053. All are included.
  The all-step mean also lost on periodic copy. The interpolated
  readout gives losing positions credit even when the current winner
  already routes correctly. The performance gap cannot by itself
  establish why training failed.
* Intervals are descriptive paired order-statistic intervals for the
  population median difference, using the third and tenth of twelve
  differences. They have 96.14% coverage under independent continuous
  sampling within each task, without a multiple-testing correction.
  Negative favors Witness. Several intervals include zero. Seeds
  repeat across tasks, so pooled win counts are not independent trials.

### Protocol

Early experiments explored fixed-key query marginalization, products
of independent per-word probabilities, alternative boundary kernels,
normalization and V readouts on these same task families. The tested
rule uses a single fixed boundary law and the ratio's own value
gradient. Development seeds included 1701–1702, 1711–1713, 1721–1722
and 1731–1734. The main comparison uses different seeds. Subsequent
exploratory changes to the weight of an already observed long match
on seeds 1811–1813 did not reliably repair periodic copy and were
discarded. The reported rule and all runs in the main comparison were
left intact. These are synthetic CPU controls. No real-text, GPU or
universal training claim follows.

The [learning harness](../research/complete_training.py) resets each
initialization and shares all batches within a task and seed. There
are 240 AdamW steps, batch six, validation batch 128, seeds 1811–1822.
The same hard forward is used for both native methods and two
PyTorch autograd reproductions of the Soft formula, with softsign
widths 1 and 4 (narrow). The loss runs used four concurrent processes
with one thread each. Ignore their seconds column for speed comparisons.

[Kernel trials](../research/results/witness-kernel.csv) and
[timed training](../research/results/witness-timing.csv) ran separately
on a Xeon Platinum 8370C with nine visible logical CPUs, GCC 14.2,
CPU PyTorch 2.16.0, NumPy 2.3.5 and Python 3.12. BLAS and PyTorch
were single-threaded. The native caps were 1 and 8 on both sides.
Kernel timings cover a cached single stream before projection. They
exclude compilation. Inputs are Gaussian logits, embeddings and adjoints
with the [previous stress generators](competition.md#measurements-and-controls).
Seeds start at 96101, seven for each main random shape, five for the
additional length 8192 and three for each stress shape. Version order
alternates. Take the median within each seed (five repetitions at length
128, three at 1024, one otherwise), then across seeds, then the ratio
of medians. The objectives differ, so checks compare forward routes
and hard embedding gradients. Each bit-score kernel has its own oracle.

The full training timers include forward, backward, projection and
optimizer. They exclude data generation, validation and warmup.
The first three evaluation seeds were rerun in rotating method order,
with ten warmup steps per method and task. Ratios compare the previous
rank layer to Witness at equal thread limits. All 126 repeats agree
with the stored accuracy and loss fields to their nine significant
digits. Small timing differences are subject to host noise.

## Validation, mean losses over 12 seeds

| Task | Witness | Rank | Soft | Narrow | Wins vs rank | vs Soft | vs narrow |
|---|---:|---:|---:|---:|---:|---:|---:|
| copy_lm8 | 0.926985 | 0.926142 | 1.0789 | 0.981784 | 5 | 9 | 8 |
| copy_lm4 | 0.871649 | 0.873909 | 1.05204 | 0.912399 | 6 | 12 | 11 |
| retrieval | 0.0113792 | 0.0338249 | 0.170826 | 0.175262 | 10 | 11 | 12 |
| retrieval_classification | 0.00298414 | 0.00294982 | 0.00299263 | 0.00274705 | 6 | 6 | 5 |
| dense_retrieval | 0.041287 | 0.119868 | 0.242398 | 0.116796 | 8 | 8 | 7 |
| context_recall | 1.20497e-07 | 7.49633e-06 | 0.00746755 | 0.000654595 | 6 | 10 | 12 |
| periodic_copy | 0.0138136 | 2.36859e-05 | 0.00172952 | 0.00252756 | 3 | 6 | 3 |
| Strict wins | | | | | 44/84 | 62/84 | 58/84 |

## Last 15 steps, mean losses over 12 seeds

| Task | Witness | Rank | Soft | Narrow | Wins vs rank | vs Soft | vs narrow |
|---|---:|---:|---:|---:|---:|---:|---:|
| copy_lm8 | 0.935366 | 0.94075 | 1.08042 | 0.985836 | 6 | 9 | 8 |
| copy_lm4 | 0.880924 | 0.886899 | 1.0722 | 0.924277 | 5 | 12 | 11 |
| retrieval | 0.00752691 | 0.0226607 | 0.191146 | 0.203848 | 10 | 11 | 12 |
| retrieval_classification | 0.00311906 | 0.00300965 | 0.00318154 | 0.00286955 | 6 | 6 | 5 |
| dense_retrieval | 0.0605673 | 0.182645 | 0.202039 | 0.172538 | 9 | 8 | 7 |
| context_recall | 1.31204e-07 | 3.14282e-05 | 0.00208831 | 0.00222441 | 5 | 10 | 12 |
| periodic_copy | 0.0151519 | 2.91231e-05 | 0.00242464 | 0.00320119 | 3 | 4 | 3 |
| Strict wins | | | | | 44/84 | 60/84 | 58/84 |

## All 240 training steps, mean losses over 12 seeds

| Task | Witness | Rank | Soft | Narrow | Wins vs rank | vs Soft | vs narrow |
|---|---:|---:|---:|---:|---:|---:|---:|
| copy_lm8 | 1.72005 | 1.71095 | 1.80149 | 1.66989 | 4 | 9 | 1 |
| copy_lm4 | 1.61914 | 1.62269 | 1.7859 | 1.63192 | 6 | 12 | 7 |
| retrieval | 0.14977 | 0.175979 | 0.308328 | 0.318688 | 9 | 11 | 12 |
| retrieval_classification | 0.204623 | 0.217276 | 0.231889 | 0.215245 | 8 | 8 | 7 |
| dense_retrieval | 0.238145 | 0.348292 | 0.387128 | 0.318685 | 8 | 10 | 8 |
| context_recall | 0.0302014 | 0.032882 | 0.0489012 | 0.0456746 | 7 | 11 | 11 |
| periodic_copy | 0.259919 | 0.141581 | 0.157746 | 0.107203 | 0 | 1 | 0 |
| Strict wins | | | | | 42/84 | 62/84 | 46/84 |

## Median paired validation differences, 96.14% intervals

| Task | Witness minus Soft | Witness minus narrow |
|---|---:|---:|
| copy_lm8 | -0.1807 [-0.2647, 0.0843] | -0.02234 [-0.09522, 0.03124] |
| copy_lm4 | -0.1559 [-0.3279, -0.1147] | -0.03987 [-0.07115, -0.02036] |
| retrieval | -0.06902 [-0.3907, -0.00226] | -0.1551 [-0.2926, -0.009924] |
| retrieval_classification | 7.315e-05 [-0.001943, 0.0008289] | 0.0002465 [-0.0004853, 0.0005798] |
| dense_retrieval | -0.07387 [-0.4633, 0.005393] | -3.701e-05 [-0.1704, 0.005393] |
| context_recall | -1.115e-07 [-3.432e-07, -7.265e-09] | -1.103e-07 [-2.32e-06, -3.598e-08] |
| periodic_copy | 3.3e-05 [-0.0001535, 0.000147] | 8.342e-05 [-2.409e-05, 0.0002454] |

## Median bit score milliseconds, one stream

| Input | T | b | Rank 1 | Witness 1 | Ratio | Rank 8 | Witness 8 | Ratio |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| random | 128 | 1 | 3.125 | 0.225 | 13.91× | 1.696 | 0.226 | 7.50× |
| random | 128 | 2 | 2.607 | 0.195 | 13.38× | 1.161 | 0.187 | 6.20× |
| random | 128 | 4 | 1.458 | 0.171 | 8.54× | 0.939 | 0.175 | 5.38× |
| random | 128 | 8 | 0.634 | 0.136 | 4.66× | 0.593 | 0.123 | 4.84× |
| random | 128 | 12 | 0.283 | 0.138 | 2.05× | 0.282 | 0.137 | 2.07× |
| random | 128 | 16 | 0.283 | 0.147 | 1.93× | 0.287 | 0.189 | 1.52× |
| random | 128 | 32 | 0.599 | 0.351 | 1.71× | 0.560 | 0.362 | 1.55× |
| random | 128 | 64 | 1.664 | 1.000 | 1.66× | 1.135 | 1.059 | 1.07× |
| random | 1024 | 1 | 47.748 | 1.972 | 24.21× | 10.930 | 1.890 | 5.78× |
| random | 1024 | 2 | 37.764 | 1.441 | 26.21× | 7.973 | 1.470 | 5.42× |
| random | 1024 | 4 | 25.188 | 1.325 | 19.01× | 6.669 | 1.248 | 5.34× |
| random | 1024 | 8 | 15.967 | 1.070 | 14.93× | 7.411 | 0.989 | 7.50× |
| random | 1024 | 12 | 5.334 | 0.837 | 6.37× | 5.332 | 0.936 | 5.70× |
| random | 1024 | 16 | 2.432 | 1.146 | 2.12× | 2.486 | 0.929 | 2.68× |
| random | 1024 | 32 | 3.936 | 2.287 | 1.72× | 2.864 | 2.302 | 1.24× |
| random | 1024 | 64 | 12.960 | 7.541 | 1.72× | 5.589 | 7.712 | 0.72× |
| random | 4096 | 1 | 271.125 | 10.325 | 26.26× | 54.253 | 10.379 | 5.23× |
| random | 4096 | 2 | 219.790 | 7.124 | 30.85× | 44.579 | 6.984 | 6.38× |
| random | 4096 | 4 | 152.228 | 6.040 | 25.20× | 35.722 | 5.517 | 6.47× |
| random | 4096 | 8 | 87.796 | 6.528 | 13.45× | 24.403 | 6.277 | 3.89× |
| random | 4096 | 12 | 66.080 | 4.460 | 14.82× | 20.998 | 4.207 | 4.99× |
| random | 4096 | 16 | 22.355 | 4.471 | 5.00× | 19.013 | 4.711 | 4.04× |
| random | 4096 | 32 | 20.582 | 11.552 | 1.78× | 35.247 | 10.936 | 3.22× |
| random | 4096 | 64 | 65.932 | 33.371 | 1.98× | 29.766 | 31.385 | 0.95× |
| random | 8192 | 1 | 662.705 | 23.255 | 28.50× | 137.732 | 23.246 | 5.92× |
| random | 8192 | 4 | 386.155 | 13.315 | 29.00× | 82.184 | 13.308 | 6.18× |
| random | 8192 | 8 | 206.950 | 12.914 | 16.03× | 53.350 | 13.041 | 4.09× |
| random | 8192 | 12 | 238.477 | 11.211 | 21.27× | 73.459 | 11.519 | 6.38× |
| random | 8192 | 32 | 40.237 | 20.654 | 1.95× | 47.203 | 20.009 | 2.36× |
| random | 8192 | 64 | 118.953 | 64.813 | 1.84× | 89.166 | 63.055 | 1.41× |
| constant | 128 | 4 | 33.428 | 0.909 | 36.79× | 18.159 | 0.913 | 19.89× |
| periodic | 128 | 4 | 38.108 | 0.355 | 107.38× | 19.642 | 0.335 | 58.60× |
| imperfect | 128 | 4 | 1.529 | 0.184 | 8.31× | 1.055 | 0.194 | 5.44× |
| constant | 128 | 8 | 36.650 | 0.601 | 60.97× | 34.470 | 0.538 | 64.04× |
| periodic | 128 | 8 | 27.949 | 0.223 | 125.33× | 28.908 | 0.323 | 89.45× |
| imperfect | 128 | 8 | 0.796 | 0.149 | 5.35× | 0.865 | 0.165 | 5.25× |
| aligned | 4096 | 8 | 72.602 | 7.203 | 10.08× | 20.580 | 6.861 | 3.00× |
| promotions | 512 | 4 | 52.296 | 0.481 | 108.80× | 15.562 | 0.349 | 44.55× |

## Geometric mean ratios over independent random configurations

| T | Ratio 1 | Ratio 8 | Faster 1 | Faster 8 |
|---|---:|---:|---:|---:|
| 128 | 4.121× | 2.987× | 8/8 | 8/8 |
| 1024 | 7.198× | 3.385× | 8/8 | 7/8 |
| 4096 | 9.591× | 3.883× | 8/8 | 7/8 |
| 8192 | 10.012× | 3.836× | 6/6 | 6/6 |
| First 24 | 6.577× | 3.399× | 24/24 | 22/24 |

## Median seconds for 240 complete training steps

| Task | Rank 1 | Witness 1 | Rank 8 | Witness 8 | Soft | Narrow | Ratio 1 | Ratio 8 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| copy_lm8 | 1.907 | 1.335 | 1.707 | 1.482 | 2.165 | 1.873 | 1.43× | 1.15× |
| copy_lm4 | 2.976 | 1.270 | 1.652 | 1.326 | 2.088 | 2.074 | 2.34× | 1.25× |
| retrieval | 0.482 | 0.467 | 0.537 | 0.593 | 0.795 | 0.776 | 1.03× | 0.91× |
| retrieval_classification | 0.494 | 0.450 | 0.525 | 0.492 | 0.814 | 0.843 | 1.10× | 1.07× |
| dense_retrieval | 0.629 | 0.528 | 0.652 | 0.686 | 1.162 | 1.110 | 1.19× | 0.95× |
| context_recall | 1.048 | 0.518 | 0.718 | 0.628 | 1.020 | 0.971 | 2.02× | 1.14× |
| periodic_copy | 0.649 | 0.522 | 0.605 | 0.556 | 0.950 | 0.980 | 1.24× | 1.09× |

126/126 timed runs reproduced the recorded loss and accuracy fields.

## Reproduction

Install the repository's test and training dependencies. Run from
the project root with the older commit present in local history.
The previous package is imported only by the timing harness.

```bash
set -e
ref_dir=$(mktemp -d)
git archive 72e5349d10184653d28421c8e3b806cf5f0287f4 conv_rosa_transformer | tar -x -C "$ref_dir"
mv "$ref_dir/conv_rosa_transformer" "$ref_dir/previous"
export PYTHONPATH=.:research:"$ref_dir" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 ROSA_NUM_THREADS=1
for a in 1811 1814 1817 1820
do
    python research/complete_training.py --orders witness rank soft soft_margin \
        --steps 240 --seeds "$a" "$((a+1))" "$((a+2))" \
        --tasks copy_lm8 copy_lm4 retrieval retrieval_classification \
        dense_retrieval context_recall periodic_copy >"$ref_dir/$a.csv" &
done
wait
(
    head -1 "$ref_dir/1811.csv"
    for a in 1811 1814 1817 1820
    do
        tail -n+2 "$ref_dir/$a.csv"
    done
) >research/results/witness-loss.csv
for mode in kernel timing
do
    python research/benchmark_witness.py "$mode" >"research/results/witness-$mode.csv"
done
python research/report_witness.py
python research/check_winner_identity.py
ROSA_NUM_THREADS=8 python tests/run.py --exhaustive
python tests/sanitize.py --tests witness --no-leaks --output build/witness.json
```

The fixed-key identity oracle checks 157,284 short Q/K combinations
using distinct basis payloads. The Python physical oracle enumerates
all 4,096 relevant Q/K/V worlds for each of three shapes, repeatedly
conditioning and contrasting the moments. The unblocked C++ reference
tests 1,824 streams across all 64 widths. ASan and UBSan passed with
leak detection disabled. Local exhaustive results were 104 passes
and one CUDA skip.
