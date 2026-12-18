# How far can a competitor reach?

[Exact pairs](complete-pairs.md) · [Training rule](crossings.md) · [Comparison at 4901ef6](sparse-erasures.md)

For a frozen output adjoint we need the payload read after each edit. Two
matches that end at the same key read the same payload, even when their
lengths differ. This observation lets us bound the computation by the
strongest **other** endpoint, including endpoints that only become
competitive after changes. It applies to both the first-order call and
the complete mixed finite-difference product. No pair sampling or slope
is involved. Forward lengths and the public cache are unchanged.

On a shifted copy of random keys at 8 bits and length 512, this took the
single-thread rank backward from 1371 ms to 7.82 ms. On independent
random QKV it had little effect on single-thread speed. Parallelism was
responsible for most of the 2.01× geometric mean speedup on that grid.
Constant inputs still have persistent ties. The complete data below
include slowdowns.

## Endpoint certificate

Let $t$ be a query row. Rank the candidate ends $0\le r<t$ by matched
length first, then by larger $r$, using $(0,-1)$ when no match is
positive. For edit budget $u\in\{1,2\}$ let $H_u(r)$ be the age of the
$(u+1)$-st mismatching **bit** between the query ending at $t$ and key
ending at $r$, or $r+1$ if absent. Age zero is the newest comparison.
Two mismatches in the same symbol have the same age. Every physical
bit occurs at most once in this alignment. Each flip can remove at most
one mismatch, so the edited length is at most $H_u(r)$.

**Claim.** We can truncate the comparison at a single end $c$ to depth
$d$ whenever

$$
d\ge1,\qquad d\ge\max_{r\ne c}\bigl(H_u(r)+\mathbf 1[r>c]\bigr).
$$

If the edited alignment fails before $d$, its length is unchanged.
Otherwise $(d,c)$ still outranks every rival. The extra unit for a
newer rival is essential. This proves equality of the selected end
for every edit set of size at most $u$, including a Q and K flip that
restore one comparison. A simultaneous V edit reads the same edited
payload. Thus all the single responses, pair responses, contractions
and counts of nonzero interacting rows agree. The certificate does
**not** preserve arbitrary functions of edited match length.

This argument also applies after the [posting-list exclusions](complete-pairs.md#which-endpoints-have-to-be-inspected).
The only required property of a retained set is that it contains the
actual winning end for every perturbation. We first restrict to that set
and then apply the certificate within it.

## Finding the bound without scanning the longest suffix

[Implementation](../conv_rosa_transformer/csrc/perturbation.h) · [Index](../conv_rosa_transformer/csrc/paired_index.h)

Let $(L,e)$ be the known unedited route. Start at depth
$m=\max(\lfloor 64/b\rfloor,L+1)$ and defer $e$. Check the other distinct
candidates in packed words. A candidate reaching $m$ is kept pending.
Otherwise record its mismatches and its bound.

* If none reaches $m$, compute the least certified depth $d$ for $e$.
  For $d<L$ the first $d$ symbols are known to match. Insert that
  shorter exact match directly, including its joint restorations, and
  refresh the default routes for any repair owners registered already.
  For $d\ge L$ examine $e$ to at least $d$ (one packed word minimum)
  to include relevant extensions. A null original route needs no scan.
* If any rival reaches $m$, include $e$ when present. While at least
  two candidates reach the current depth, double it, retaining finished
  records. When one remains, cap it at that depth. All other candidates
  have strictly smaller bounds. The cutoff exceeds the original length
  and covers every short posting level. This also handles a long suffix
  that only appears after repairing one or two bits. Geometric expansion
  bounds the cost of rechecking each surviving prefix.

In the first-only call, write $k$ for the deepest lookup level. A K
edit at position $s$ giving a shorter rival of length $h<k$ can only
matter inside the original interval if $s\ge e-h$. Otherwise the
original keeps at least $h+1$ symbols. The short repair scan can begin
at $\max(e-L+1,e-k+1)$. The separate checks for later ties, Q edits
and exact survivors still apply.

## A bound uniform over queries

Let $D_u$ be one plus the maximum length of two suffixes at distinct
ends of K at Hamming distance at most $2u$ **bits** (maximum zero
when empty). If two ends both reach depth $D_u$ within $u$ mismatches
of the query, their mutual distance is at most $2u$ by the triangle
inequality, a contradiction. This holds simultaneously for all Q,
even ones selected after observing K. No algorithm needs to compute
$D_u$.

With iid uniform K, for any positive $h$,

$$
\Pr[D_u>h]\ \le\ \binom T2\,2^{-hb}
\sum_{j=0}^{2u}\binom{hb}j.
$$

For a fixed pair of ends, compare the two length-$h$ suffixes. At any
one bit position the XOR edges between indices have a fixed nonzero
shift. Their graph is a disjoint union of paths, even if the windows
overlap. One root bit per path and the edge XORs determine the original
bits bijectively. The XORs are therefore independent fair bits, also
across planes. A binomial tail and union bound prove the inequality.

For example, $T=4096$, $b=8$, $u=2$ and $h=8$ give an upper bound
of $3.088\times 10^{-7}$ on the probability of **any** such close pair.
On the complementary event, truncating every comparison to eight symbols
would suffice for every row and every query. The implementation uses
the deterministic certificate on the actual inputs, so it also works
when this event fails.

At fixed $b$, $D_u=O(\log T)$ with failure probability $O(T^{-a})$
for any fixed $a$ by choosing the constant accordingly. If $L\ge D_u$,
every rival stops before $D_u$. The implementation can skip the long
original comparison or stop it within one packed word of this bound.
If $L<D_u$, the initial depth and all doublings are
$O(D_u+\text{symbols per word})$. In both cases long singleton
alignments cease to control the number of deletion maps.

### Index and total time

Use the word RAM scaling of the [cost analysis](complete-pairs.md#cost),
with word and lookup widths growing to accommodate $\lceil\log_2(2T)\rceil$
bits plus one symbol. In this model and at fixed $b$, the complete bit
score computation takes $T\,\mathrm{polylog}(T)$ time in expectation
and with high probability over K, **uniformly over Q and V**. Here are
the additional details needed to control candidate enumeration.

1. At the deepest level the projected words have probability $O(1/T)$
   each. Partition ends by residue modulo the level depth so that
   windows within one class are disjoint. A binomial tail bound and a
   union bound over all words and classes give polylogarithmic
   occupancy. The finite wide-symbol bands are only used for bounded
   $T$ at fixed $b$.
2. At each shorter depth $h$, consider every interval of
   $\lceil C h 2^{hb}\log T\rceil$ ends with complete windows.
   Disjoint blocks give at least three disjoint copies of **every**
   $hb$-bit word in every such interval with high probability. For a
   fixed word the independent count has mean at least order $C\log T$,
   so $C$ can absorb the union over polynomially many words, intervals
   and depths. The short-list cutoffs then restrict scans to that many
   recent ends plus $O(h)$, or to a shorter history. Within such
   intervals, partition again by residue modulo $h$. Each word has
   polylogarithmic occupancy per class by the same tail argument.
   This argument does not condition on an adaptive query.
3. In first-only mode, if the top level is shortened to $L+1$,
   there is no exact occurrence there. The interval guarantee bounds
   the entire available history at that depth. Likewise at length $L$
   the tail later than $e$ contains no exact hit. If the lookup is
   capped by the available history, there is at most one full window
   at the top level.

There are polylogarithmically many levels and masks. All inspected
prefixes, retained repairs, active groups, map scans and their products
are thus polylogarithmic per row on this event. The polynomial worst
case absorbs the exceptional probability in expectation. The same
argument covers the first-only calculation. The plane computation adds
$O(Tb^2)$. This bound concerns backward bit scores given the hard cache.
It excludes the network, projection to weight updates and optimizer.

In particular, let $Q_{1:}=K_{:-1}$ and take dense nonzero adjoints.
The old paired sweep had a critical group for each of the $2t$ matched
symbols and visited all unordered critical group pairs on row $t$,
so it took at least cubic time in aggregate. The new bound allows this
dependence of Q on K. Independent random Q and K already enjoyed a
near-linear bound. For repetitive K the conservative worst case remains
$O(T^3 b+T^2 b^2)$, with $O(Tb+TJ)$ auxiliary words per route lane for
$J$ posting depths. The actual implementation uses 64-bit words and
caps the lookup width at 30. The asymptotic statement assumes growing
packing and table widths, and makes no claim beyond those limits for
the compiled binary.

## A scalar identity for the plane reverse pass

Use the notation of the [plane recurrence](crossings.md#reverse-calculation)
and suppress the plane index. Put $a_t=g_t/(bA_t)$, $p=2^{1-b}$,
$d_t^h=1-p[k_{t-1}=h]$. With a zero initial state and zero future adjoint,

$$
P_t^h=d_t^hP_{t-1}^h+[k_{t-1}=h]v_t,\qquad
B_t^h=d_{t+1}^h B_{t+1}^h+[q_t=h]a_t.
$$

Save one scalar $R_t=a_t^\top P_t^{q_t}$ on the forward scan of this
plane. In reverse form $W_t^h=(B_t^h)^\top v_t$ and maintain
$C_t^h=(P_{t-1}^h)^\top d_t^h B_t^h$. Substitute the two recurrences
into $(P_t^h)^\top B_t^h$ in turn and equate the results. This yields

$$
C_t^h=C_{t+1}^h+[q_t=h]R_t-[k_{t-1}=h]W_t^h.
$$

The desired innovation contraction is $W_t^h-pC_t^h/d_t^h$. At $b=1$
the selected bin has $d_t^h=0$ and we save its previous scalar directly.
This reduces the temporary time history per plane worker from two
length-$b$ vectors per position to $O(T+b)$ storage including states.
The signed payloads and scaled adjoints still occupy $O(Tb)$ shared
space. Time remains $O(Tb^2)$ across planes. See
[plane_moment.h](../conv_rosa_transformer/csrc/plane_moment.h).
The identity is algebraic. Different floating-point accumulation orders
can produce rounding differences.

## CPU execution

The [scheduler](../conv_rosa_transformer/csrc/parallel_credit.h) runs
independent streams first. For few long streams it stripes query rows
across workers. Every lane indexes its entire causal history, including
keys at rows assigned to other lanes. Planes can be split independently
by bit range. Workers use private partials, folded in a fixed order
before the logit chain. Shared embedding gradients accumulate in original
stream order. The number of threads changes scheduling and roundoff
without selecting a different learning rule.

Set `ROSA_NUM_THREADS=1` for one worker. Otherwise the limit comes from
`ROSA_NUM_THREADS`, then `OMP_NUM_THREADS`, defaulting to eight if both
are absent. Hardware concurrency, a limit of 64 and work size further
bound the team. Splitting a stream adds private indices and reductions.
The implementation uses an estimate of 256 MiB for additional lane
storage. This is a scheduling heuristic, not a process memory limit.
The grain limits allow roughly 40 rows per worker overall, at least
$4b^2$ rows per extra route slice ($32b^2$ for first only), and separate
plane slices based on blocks of $2^{18}$ scalar operations. Small tasks
can lose time to threads and workspace allocation.

## Measurements and controls

Reference `old` is [4901ef6](https://github.com/xiaoiecc/qkv-rosa-fast-exact-backward/tree/4901ef6e2461b3f51483abd86b00c032b1206f4a),
the previous sparse erasure implementation in the same PR. Tests used
an Intel Xeon Platinum 8370C CPU environment with nine logical CPUs
visible, GCC 14.2, CPU PyTorch 2.16.0 and NumPy 2.3.5. PyTorch and BLAS
were limited to one thread. Only the new native code in the parallel
column could use up to eight. Compare **old vs one** for the serial
algorithm. Wall times vary with system load. No CUDA comparison was run.

* [Kernel trials](../research/results/horizon-kernel.csv) measure calls
  on cached forwards after loading both libraries. Rank includes bit
  scores and the plane term, first returns the physical single changes,
  and product returns singles plus the full mixed product for a Gaussian
  direction. These last two calls use the perturbation API, distinct
  from the default NBit interval sweep. Timings are medians over seeds
  83101 through 83105 (through 83103 for aligned), one timed call per
  version and seed with rotating order. Ratios use those medians.
  Random inputs use independent Gaussian logits. Aligned uses a shifted
  copy of K, imperfect flips one query bit every ninth position, periodic
  uses shifted length-eight periodic K and constant fixes Q and K.
  For aligned inputs above 512 (4096 for first), only the two new
  configurations are measured and cross-checked. Dashes are unmeasured.
* [Training trials](../research/results/horizon-training.csv) include
  forward, backward and AdamW updates over 240 pre-generated batches
  of six, after a separate warmup. Initialization and data are paired
  by seed 1501 through 1503. Each evaluation uses 128 held-out examples
  outside the timer. [Soft](../research/complete_training.py) uses the
  PyTorch Soft ROSA VJP formula with the same hard forward and widths
  1 and 4 (narrow). These are small synthetic CPU experiments. Last-15
  losses are training means, not validation scores or guarantees.
* [Parallel threshold](../research/results/horizon-threshold.csv) and
  [serial threshold](../research/results/horizon-serial.csv) use a
  separate set of five seeds 1401 through 1405. Each comparison reruns
  narrow Soft. Check the mean of the last 15 training losses at steps
  20, 30, ..., 240. A miss counts as infinity for both medians. These
  medians can include different successful seeds. The threshold measures
  time to an observed training level, independent of final loss.
* [Work](../research/results/horizon-work.csv) compares erasure maps
  against the [prior counts](../research/results/erasure-work.csv).
  Match lengths and nonzero interaction counts agree in all 16 blocks.
  Map counts are a measure of work, not a wall-time prediction.

At equal thread limits, the new layer reached the copy loss threshold
in fewer median steps but took longer than narrow Soft on both tasks.
With parallel native execution both elapsed-time comparisons reversed.
On the three timing seeds, mean final validation loss beat narrow Soft
on five of seven tasks, with losses on context recall and periodic copy
higher. The 42 comparisons with the old rank layer show preservation
of the observed learning trajectory, without a new loss improvement
over that layer.

## Single stream, milliseconds

| Call | Input | T | b | Old | One | Up to eight | Old / one | Old / parallel |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| rank | random | 128 | 1 | 4.749 | 4.847 | 2.134 | 0.98× | 2.23× |
| rank | random | 128 | 2 | 4.312 | 4.382 | 1.981 | 0.98× | 2.18× |
| rank | random | 128 | 4 | 3.629 | 3.118 | 2.337 | 1.16× | 1.55× |
| rank | random | 128 | 8 | 0.715 | 0.750 | 0.818 | 0.95× | 0.87× |
| rank | random | 128 | 12 | 0.342 | 0.434 | 0.378 | 0.79× | 0.91× |
| rank | random | 128 | 16 | 0.367 | 0.350 | 0.383 | 1.05× | 0.96× |
| rank | random | 128 | 32 | 0.796 | 0.681 | 0.674 | 1.17× | 1.18× |
| rank | random | 128 | 64 | 2.554 | 2.388 | 1.470 | 1.07× | 1.74× |
| rank | random | 1024 | 1 | 50.747 | 51.260 | 10.929 | 0.99× | 4.64× |
| rank | random | 1024 | 2 | 47.018 | 44.885 | 9.354 | 1.05× | 5.03× |
| rank | random | 1024 | 4 | 28.185 | 28.514 | 8.122 | 0.99× | 3.47× |
| rank | random | 1024 | 8 | 16.400 | 17.647 | 8.525 | 0.93× | 1.92× |
| rank | random | 1024 | 12 | 6.355 | 6.306 | 8.301 | 1.01× | 0.77× |
| rank | random | 1024 | 16 | 3.276 | 2.685 | 3.022 | 1.22× | 1.08× |
| rank | random | 1024 | 32 | 6.594 | 5.866 | 3.846 | 1.12× | 1.71× |
| rank | random | 1024 | 64 | 21.152 | 20.862 | 10.154 | 1.01× | 2.08× |
| rank | random | 4096 | 1 | 271.716 | 279.895 | 58.416 | 0.97× | 4.65× |
| rank | random | 4096 | 2 | 235.310 | 240.281 | 51.265 | 0.98× | 4.59× |
| rank | random | 4096 | 4 | 161.197 | 163.058 | 36.456 | 0.99× | 4.42× |
| rank | random | 4096 | 8 | 99.132 | 93.776 | 29.164 | 1.06× | 3.40× |
| rank | random | 4096 | 12 | 69.048 | 69.955 | 28.751 | 0.99× | 2.40× |
| rank | random | 4096 | 16 | 22.700 | 21.072 | 20.069 | 1.08× | 1.13× |
| rank | random | 4096 | 32 | 27.537 | 26.081 | 16.167 | 1.06× | 1.70× |
| rank | random | 4096 | 64 | 94.722 | 82.444 | 42.700 | 1.15× | 2.22× |
| product | random | 4096 | 1 | 276.869 | 278.267 | 56.558 | 0.99× | 4.90× |
| product | random | 4096 | 2 | 258.895 | 239.940 | 50.263 | 1.08× | 5.15× |
| product | random | 4096 | 4 | 154.142 | 158.219 | 35.220 | 0.97× | 4.38× |
| product | random | 4096 | 8 | 84.102 | 84.401 | 27.131 | 1.00× | 3.10× |
| product | random | 4096 | 12 | 60.248 | 55.527 | 18.636 | 1.09× | 3.23× |
| product | random | 4096 | 16 | 8.285 | 9.195 | 6.966 | 0.90× | 1.19× |
| product | random | 4096 | 32 | 2.241 | 3.139 | 4.034 | 0.71× | 0.56× |
| product | random | 4096 | 64 | 3.277 | 4.164 | 3.377 | 0.79× | 0.97× |
| first | random | 4096 | 1 | 8.722 | 9.633 | 2.724 | 0.91× | 3.20× |
| first | random | 4096 | 2 | 7.501 | 7.171 | 2.594 | 1.05× | 2.89× |
| first | random | 4096 | 4 | 4.503 | 5.180 | 2.518 | 0.87× | 1.79× |
| first | random | 4096 | 8 | 3.502 | 4.507 | 2.503 | 0.78× | 1.40× |
| first | random | 4096 | 12 | 2.547 | 2.291 | 2.866 | 1.11× | 0.89× |
| first | random | 4096 | 16 | 0.928 | 1.073 | 1.012 | 0.87× | 0.92× |
| first | random | 4096 | 32 | 0.731 | 0.681 | 0.759 | 1.07× | 0.96× |
| first | random | 4096 | 64 | 2.261 | 1.749 | 2.368 | 1.29× | 0.95× |
| rank | imperfect | 128 | 4 | 2.549 | 2.245 | 1.520 | 1.14× | 1.68× |
| rank | imperfect | 128 | 8 | 1.674 | 1.054 | 0.920 | 1.59× | 1.82× |
| rank | periodic | 128 | 4 | 47.908 | 43.376 | 22.973 | 1.10× | 2.09× |
| rank | periodic | 128 | 8 | 32.030 | 31.918 | 29.812 | 1.00× | 1.07× |
| rank | constant | 128 | 4 | 30.352 | 30.397 | 15.650 | 1.00× | 1.94× |
| rank | constant | 128 | 8 | 29.226 | 33.883 | 37.194 | 0.86× | 0.79× |
| rank | aligned | 128 | 4 | 31.352 | 2.022 | 1.257 | 15.50× | 24.94× |
| rank | aligned | 128 | 8 | 25.158 | 1.019 | 0.919 | 24.70× | 27.38× |
| rank | aligned | 256 | 4 | 205.776 | 4.080 | 1.971 | 50.43× | 104.39× |
| rank | aligned | 256 | 8 | 195.636 | 2.372 | 2.679 | 82.47× | 73.02× |
| rank | aligned | 512 | 4 | 1444.313 | 11.057 | 3.682 | 130.63× | 392.23× |
| rank | aligned | 512 | 8 | 1370.949 | 7.815 | 4.030 | 175.43× | 340.18× |
| rank | aligned | 1024 | 4 | — | 23.913 | 7.115 | — | — |
| rank | aligned | 1024 | 8 | — | 15.341 | 6.960 | — | — |
| rank | aligned | 2048 | 4 | — | 52.675 | 13.368 | — | — |
| rank | aligned | 2048 | 8 | — | 32.254 | 10.637 | — | — |
| rank | aligned | 4096 | 4 | — | 132.110 | 31.017 | — | — |
| rank | aligned | 4096 | 8 | — | 75.658 | 23.355 | — | — |
| rank | aligned | 8192 | 4 | — | 390.419 | 80.524 | — | — |
| rank | aligned | 8192 | 8 | — | 198.873 | 56.137 | — | — |
| rank | aligned | 16384 | 4 | — | 821.693 | 185.575 | — | — |
| rank | aligned | 16384 | 8 | — | 486.225 | 319.586 | — | — |
| first | aligned | 128 | 4 | 0.514 | 0.151 | 0.101 | 3.40× | 5.06× |
| first | aligned | 128 | 8 | 0.324 | 0.094 | 0.099 | 3.43× | 3.26× |
| first | aligned | 256 | 4 | 1.735 | 0.245 | 0.202 | 7.08× | 8.58× |
| first | aligned | 256 | 8 | 1.458 | 0.196 | 0.175 | 7.44× | 8.32× |
| first | aligned | 512 | 4 | 6.139 | 0.493 | 0.425 | 12.44× | 14.43× |
| first | aligned | 512 | 8 | 5.658 | 0.415 | 0.327 | 13.64× | 17.28× |
| first | aligned | 1024 | 4 | 20.672 | 0.974 | 0.740 | 21.22× | 27.93× |
| first | aligned | 1024 | 8 | 21.442 | 0.906 | 1.056 | 23.67× | 20.30× |
| first | aligned | 2048 | 4 | 83.142 | 1.942 | 1.174 | 42.80× | 70.84× |
| first | aligned | 2048 | 8 | 83.665 | 1.619 | 1.676 | 51.67× | 49.91× |
| first | aligned | 4096 | 4 | 337.279 | 4.321 | 2.487 | 78.05× | 135.62× |
| first | aligned | 4096 | 8 | 341.124 | 3.882 | 2.108 | 87.88× | 161.81× |
| first | aligned | 8192 | 4 | — | 9.894 | 4.480 | — | — |
| first | aligned | 8192 | 8 | — | 6.713 | 5.160 | — | — |
| first | aligned | 16384 | 4 | — | 19.833 | 9.996 | — | — |
| first | aligned | 16384 | 8 | — | 17.658 | 13.685 | — | — |

## Geometric means across random widths

| Call | T | Old / one | Old / parallel | Faster cells, one | Faster cells, parallel |
|---|---:|---:|---:|---:|---:|
| rank | 128 | 1.01× | 1.36× | 4/8 | 5/8 |
| rank | 1024 | 1.04× | 2.15× | 5/8 | 7/8 |
| rank | 4096 | 1.03× | 2.75× | 4/8 | 8/8 |
| product | 4096 | 0.93× | 2.27× | 2/8 | 6/8 |
| first | 4096 | 0.98× | 1.43× | 4/8 | 4/8 |
| rank | all | 1.03× | 2.01× | 13/24 | 20/24 |

Maximum absolute discrepancies on inputs with an old-version measurement

* first 4.26e-14
* product 1.02e-12
* rank 1.71e-13

## End-to-end median seconds for 240 steps

| Task | Old | One | Up to eight | Narrow Soft | Soft | Old / one | Old / parallel |
|---|---:|---:|---:|---:|---:|---:|---:|
| copy_lm8 | 2.095 | 1.943 | 1.570 | 1.900 | 2.028 | 1.08× | 1.33× |
| copy_lm4 | 4.100 | 3.737 | 1.902 | 2.140 | 2.183 | 1.10× | 2.16× |
| retrieval | 0.504 | 0.527 | 0.537 | 0.880 | 0.830 | 0.96× | 0.94× |
| retrieval_classification | 0.516 | 0.491 | 0.537 | 0.822 | 0.826 | 1.05× | 0.96× |
| dense_retrieval | 0.632 | 0.639 | 0.727 | 1.088 | 1.135 | 0.99× | 0.87× |
| context_recall | 1.132 | 1.092 | 0.786 | 0.988 | 1.048 | 1.04× | 1.44× |
| periodic_copy | 0.712 | 0.726 | 0.684 | 1.067 | 1.017 | 0.98× | 1.04× |

42/42 comparisons agree on all recorded loss blocks, validation loss and accuracy.

## Last-15 loss, mean over three timing seeds

| Task | Old | One | Up to eight | Narrow Soft | Soft |
|---|---:|---:|---:|---:|---:|
| copy_lm8 | 0.865246 | 0.865246 | 0.865246 | 0.9292 | 0.965324 |
| copy_lm4 | 0.833241 | 0.833241 | 0.833241 | 0.896479 | 0.952326 |
| retrieval | 0.0140282 | 0.0140282 | 0.0140282 | 0.0472369 | 0.166279 |
| retrieval_classification | 0.00339388 | 0.00339388 | 0.00339388 | 0.0038041 | 0.00745577 |
| dense_retrieval | 0.1646 | 0.1646 | 0.1646 | 0.446929 | 0.211153 |
| context_recall | 1.60174e-07 | 1.60174e-07 | 1.60174e-07 | 1.30925e-07 | 1.44457e-06 |
| periodic_copy | 0.000521146 | 0.000521146 | 0.000521146 | 0.000271756 | 0.000191268 |

## Validation loss, mean over three timing seeds

| Task | Old | One | Up to eight | Narrow Soft | Soft |
|---|---:|---:|---:|---:|---:|
| copy_lm8 | 0.876107 | 0.876107 | 0.876107 | 0.923846 | 0.965167 |
| copy_lm4 | 0.821789 | 0.821789 | 0.821789 | 0.887296 | 0.944237 |
| retrieval | 0.00126756 | 0.00126756 | 0.00126756 | 0.123921 | 0.142264 |
| retrieval_classification | 0.00322888 | 0.00322888 | 0.00322888 | 0.00356389 | 0.00501947 |
| dense_retrieval | 0.15214 | 0.15214 | 0.15214 | 0.44298 | 0.209952 |
| context_recall | 1.68144e-07 | 1.68144e-07 | 1.68144e-07 | 1.49952e-07 | 1.12401e-06 |
| periodic_copy | 0.0011916 | 0.0011916 | 0.0011916 | 0.000335325 | 0.000781346 |

## Time to loss 1.00, Up to eight

| Task | Method | Hit | Median step | Median seconds |
|---|---|---:|---:|---:|
| copy_lm8 | Up to eight | 4/5 | 190 | 1.278 |
| copy_lm8 | Narrow Soft | 4/5 | 210 | 1.712 |
| copy_lm4 | Up to eight | 5/5 | 170 | 1.358 |
| copy_lm4 | Narrow Soft | 4/5 | 180 | 1.635 |

## Time to loss 1.00, One thread

| Task | Method | Hit | Median step | Median seconds |
|---|---|---:|---:|---:|
| copy_lm8 | One thread | 4/5 | 190 | 1.650 |
| copy_lm8 | Narrow Soft | 4/5 | 210 | 1.526 |
| copy_lm4 | One thread | 5/5 | 170 | 2.472 |
| copy_lm4 | Narrow Soft | 4/5 | 180 | 1.652 |

## Mean erasure maps per step by 30-step block, seed 1401

| Task | Block ends | Old | New | Old / new |
|---|---:|---:|---:|---:|
| copy_lm8 | 30 | 1328.8 | 1323.0 | 1.00× |
| copy_lm8 | 120 | 5530.3 | 4063.3 | 1.36× |
| copy_lm8 | 240 | 5635.4 | 4215.4 | 1.34× |
| copy_lm4 | 30 | 5933.3 | 5869.5 | 1.01× |
| copy_lm4 | 120 | 14692.0 | 11128.1 | 1.32× |
| copy_lm4 | 240 | 17786.2 | 12235.0 | 1.45× |

## Reproduction

Run from the project root on Linux with the test and training dependencies
installed. The reference is imported only by the comparison scripts.

```bash
ref_dir=$(mktemp -d)
git archive 4901ef6e2461b3f51483abd86b00c032b1206f4a conv_rosa_transformer | tar -x -C "$ref_dir"
mv "$ref_dir/conv_rosa_transformer" "$ref_dir/previous"
export PYTHONPATH=.:research:"$ref_dir" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 ROSA_NUM_THREADS=8
for run in kernel training threshold serial
do
    python research/benchmark_horizon.py "$run" >"research/results/horizon-$run.csv"
done
python research/geometry_bench.py --counts >research/results/horizon-work.csv
python research/report_horizon.py
for threads in 1 8
do
    ROSA_NUM_THREADS=$threads python research/check_erasure.py
done
python tests/run.py --exhaustive
python tests/sanitize.py --tests sparse_erasures --no-leaks --output build/verified-horizon.json
```

The [regressions](../tests/test_winner_horizon.py) cover later ties,
stale repair owners, two competing repaired long matches, a separate
two-vector plane recurrence and reproducible threaded reductions.
The sanitizer command checks address and undefined behavior with leak
detection disabled.
