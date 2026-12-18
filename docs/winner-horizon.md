# How far can a competitor reach?

This describes the kernel and measurements at d898a6e. See the
[current algorithm and paired measurements](competition.md) for
the streaming mismatch cache, payload bound and distant-key sums.
Check out d898a6e to reproduce the historical tables here.

[Exact pairs](complete-pairs.md) · [Training rule](crossings.md) · [Comparison at 4901ef6](sparse-erasures.md)

For a frozen output adjoint we need the payload read after each edit. Two
matches that end at the same key read the same payload, even when their
lengths differ. This observation lets us bound the computation by the
strongest **other** endpoint, including endpoints that only become
competitive after changes. It applies to both the first-order call and
the complete mixed finite-difference product. No pair sampling or slope
is involved. The paired sweep also separates address-sensitive V edits from pairs
that only need the selected value. Forward lengths and the public
cache are unchanged.

On a shifted copy of random keys at 8 bits and length 512, this took the
single-thread rank backward from 1335 ms to 6.20 ms. On independent
random QKV it had little effect on single-thread speed. Parallelism was
responsible for most of the 1.83× geometric mean speedup on that grid.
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

## Which terms need the physical address?

Write $e(S)$ for the winning key end after edits $S$ of Q or K,
$\phi(r)=g_t^\top v_{r+1}$ for its row score (with the null value
handled separately), and $A_j(r)$ for the score change from flipping
V bit $j$ while reading end $r$. The latter vanishes unless $j$ belongs
to payload $r+1$. Then for route bits $i,l$ and a V bit $j$,

$$
H_{ij}=A_j(e(\{i\}))-A_j(e(\varnothing)),
$$

$$
H_{il}=\phi(e(\{i,l\}))-\phi(e(\{i\}))-\phi(e(\{l\}))+\phi(e(\varnothing)).
$$

Two V flips have zero mixed difference because payload scores are
affine in V. Consequently all address-sensitive terms can be contracted
using the **single-edit** routes. Even two identical payloads at different
locations have different physical V bits. The first equation must use
their original addresses. The second equation only needs their values.
The same separation works with the optional route penalty since equal
payload vectors also incur equal penalties.

This gives a second exact reduction *after* the endpoint certificate.
Let $d$ be one plus the largest length among surviving exact, restoration,
one-repair or two-repair records whose payload bits differ from the
unedited winner's bits (maximum zero if the set is empty). These records
cover every possible positive winner and edits can only shorten their
represented prefixes. For any route edit set:

* If no prefix reaches $d$, clipping every record at $d$ or deeper
  changes nothing.
* Otherwise at least one prefix still reaches $d$ and every prefix
  that can do so reads the same payload. The score is unchanged even
  if recency selects a different end.

The C++ sweep uses this reduction when $d+1$ is shorter than its current
baseline. It first contracts the V interactions above, then retains
$d+1$ symbols for the original winner and $d$ for other ends. The extra
symbol keeps the unedited winner stable. Clipping commutes with a
symbol erasure because both take a minimum of lengths. Clipping can
change recency order at equal lengths, so the maximum in each repair
list and the baseline deletion map are recomputed before contraction.
The shorter intervals may now discard entire groups of physical bits
whose remaining route effects vanish. The second reduction preserves
scores and counts, and makes no promise about unobserved route IDs.
Where no shortening is possible the V terms are contracted when their
group is visited. Both cases use the same erasure and product formulas.

The additional work is linear in the record list, the matched symbols
and their bit weights, with an $O(b)$ comparison per tested payload.
It uses the existing buffers and leaves the time and space bounds above
unchanged. With constant Q, K and V, at most six erasure maps are built
per active row independent of its original length. This bound is on
maps only. Enumerating and comparing the underlying endpoints can
still be expensive.

### Why a fixed depth fails on learned keys

A separate [diagnostic](../research/check_fixed_depth.py) replays copy
training and tests a counterfactual cutoff of eight symbols on the last
three steps, with seeds 1401, 1501, 1502 and 1503. The [direct scan](../research/check_fixed_depth.cpp)
checks the unedited winner, every single Q/K edit until a disagreement,
then distinct Q/K pairs if all singles agree. To find disagreements it
suffices to compare ends with at most two mismatching bits in the
latest eight symbols. When fewer than two qualify the cutoff cannot
change the winner. Training itself uses the exact kernel throughout.

In the table each row of an input stream is counted once by its first
type of disagreement. The final column is a subset of the pair-only
column where some pair also changes the frozen row score by more than
$10^{-12}$. In those cases the single and unedited addresses agree, so
the score change is exactly the error in that mixed coefficient. This
is a post hoc diagnostic of how much endpoint identity matters. The
implementation uses exact payload-bit equality with no numerical cutoff.

## Differences caused by an eight-symbol cap

| Task | Rows | Two candidates | Base | Single | Pair only | Pair only with score change |
|---|---:|---:|---:|---:|---:|---:|
| copy_lm8 | 4320 | 1046 | 5 | 79 | 442 | 16 |
| copy_lm4 | 8640 | 2219 | 25 | 140 | 1303 | 54 |

[Per-seed counts](../research/results/horizon-fixed.csv) distinguish
address disagreements from changes in the mixed score. Many addresses
are equivalent after the last route edit, yet a blind depth cutoff
would still change some coefficients.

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

On the three timing seeds, mean final validation loss beat narrow Soft
on five of seven tasks, with losses on context recall and periodic copy
higher. The 42 comparisons with the old rank layer check preservation
of the observed learning trajectory. The parallel timing column also
includes the advantage of extra cores. For equal CPU thread limits see
the one-thread columns and the separate threshold experiment.

## Single stream, milliseconds

| Call | Input | T | b | Old | One | Up to eight | Old / one | Old / parallel |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| rank | random | 128 | 1 | 3.288 | 3.214 | 1.806 | 1.02× | 1.82× |
| rank | random | 128 | 2 | 2.689 | 3.102 | 1.622 | 0.87× | 1.66× |
| rank | random | 128 | 4 | 1.514 | 1.687 | 1.269 | 0.90× | 1.19× |
| rank | random | 128 | 8 | 0.647 | 0.760 | 0.676 | 0.85× | 0.96× |
| rank | random | 128 | 12 | 0.356 | 0.371 | 0.329 | 0.96× | 1.08× |
| rank | random | 128 | 16 | 0.317 | 0.352 | 0.342 | 0.90× | 0.93× |
| rank | random | 128 | 32 | 0.819 | 0.775 | 0.756 | 1.06× | 1.08× |
| rank | random | 128 | 64 | 2.595 | 2.327 | 1.622 | 1.12× | 1.60× |
| rank | random | 1024 | 1 | 49.237 | 46.408 | 11.373 | 1.06× | 4.33× |
| rank | random | 1024 | 2 | 42.531 | 43.385 | 17.454 | 0.98× | 2.44× |
| rank | random | 1024 | 4 | 27.731 | 27.653 | 7.193 | 1.00× | 3.86× |
| rank | random | 1024 | 8 | 16.801 | 16.604 | 8.415 | 1.01× | 2.00× |
| rank | random | 1024 | 12 | 5.575 | 5.427 | 5.592 | 1.03× | 1.00× |
| rank | random | 1024 | 16 | 3.222 | 3.253 | 3.025 | 0.99× | 1.07× |
| rank | random | 1024 | 32 | 6.699 | 6.392 | 4.987 | 1.05× | 1.34× |
| rank | random | 1024 | 64 | 21.399 | 18.810 | 9.836 | 1.14× | 2.18× |
| rank | random | 4096 | 1 | 268.446 | 265.457 | 61.659 | 1.01× | 4.35× |
| rank | random | 4096 | 2 | 231.170 | 236.346 | 50.459 | 0.98× | 4.58× |
| rank | random | 4096 | 4 | 160.647 | 158.840 | 43.436 | 1.01× | 3.70× |
| rank | random | 4096 | 8 | 91.253 | 90.493 | 29.553 | 1.01× | 3.09× |
| rank | random | 4096 | 12 | 67.909 | 68.741 | 26.255 | 0.99× | 2.59× |
| rank | random | 4096 | 16 | 19.069 | 18.676 | 17.854 | 1.02× | 1.07× |
| rank | random | 4096 | 32 | 29.893 | 25.444 | 31.009 | 1.17× | 0.96× |
| rank | random | 4096 | 64 | 90.911 | 78.601 | 39.419 | 1.16× | 2.31× |
| product | random | 4096 | 1 | 265.465 | 261.483 | 58.634 | 1.02× | 4.53× |
| product | random | 4096 | 2 | 221.502 | 228.419 | 50.645 | 0.97× | 4.37× |
| product | random | 4096 | 4 | 146.983 | 146.955 | 34.174 | 1.00× | 4.30× |
| product | random | 4096 | 8 | 81.038 | 86.013 | 23.521 | 0.94× | 3.45× |
| product | random | 4096 | 12 | 59.641 | 62.676 | 19.549 | 0.95× | 3.05× |
| product | random | 4096 | 16 | 9.969 | 10.276 | 7.458 | 0.97× | 1.34× |
| product | random | 4096 | 32 | 2.576 | 2.839 | 3.644 | 0.91× | 0.71× |
| product | random | 4096 | 64 | 3.422 | 3.814 | 3.658 | 0.90× | 0.94× |
| first | random | 4096 | 1 | 9.838 | 9.458 | 2.626 | 1.04× | 3.75× |
| first | random | 4096 | 2 | 7.121 | 7.616 | 2.103 | 0.93× | 3.39× |
| first | random | 4096 | 4 | 5.372 | 4.904 | 1.960 | 1.10× | 2.74× |
| first | random | 4096 | 8 | 3.755 | 4.094 | 3.285 | 0.92× | 1.14× |
| first | random | 4096 | 12 | 2.516 | 2.960 | 2.547 | 0.85× | 0.99× |
| first | random | 4096 | 16 | 0.974 | 1.017 | 0.923 | 0.96× | 1.05× |
| first | random | 4096 | 32 | 0.811 | 0.763 | 0.761 | 1.06× | 1.07× |
| first | random | 4096 | 64 | 1.298 | 1.877 | 1.748 | 0.69× | 0.74× |
| rank | imperfect | 128 | 4 | 2.319 | 1.965 | 1.225 | 1.18× | 1.89× |
| rank | imperfect | 128 | 8 | 1.363 | 0.989 | 1.019 | 1.38× | 1.34× |
| rank | periodic | 128 | 4 | 46.965 | 39.545 | 21.766 | 1.19× | 2.16× |
| rank | periodic | 128 | 8 | 29.243 | 28.605 | 29.111 | 1.02× | 1.00× |
| rank | constant | 128 | 4 | 29.595 | 31.365 | 16.000 | 0.94× | 1.85× |
| rank | constant | 128 | 8 | 28.922 | 31.809 | 31.580 | 0.91× | 0.92× |
| rank | aligned | 128 | 4 | 31.303 | 1.610 | 1.829 | 19.45× | 17.12× |
| rank | aligned | 128 | 8 | 25.635 | 0.940 | 0.821 | 27.28× | 31.21× |
| rank | aligned | 256 | 4 | 196.705 | 4.129 | 2.146 | 47.64× | 91.66× |
| rank | aligned | 256 | 8 | 182.243 | 2.409 | 2.368 | 75.65× | 76.97× |
| rank | aligned | 512 | 4 | 1393.570 | 10.528 | 2.988 | 132.37× | 466.41× |
| rank | aligned | 512 | 8 | 1335.241 | 6.201 | 3.718 | 215.33× | 359.15× |
| rank | aligned | 1024 | 4 | — | 24.740 | 6.721 | — | — |
| rank | aligned | 1024 | 8 | — | 14.835 | 4.676 | — | — |
| rank | aligned | 2048 | 4 | — | 56.405 | 12.526 | — | — |
| rank | aligned | 2048 | 8 | — | 34.649 | 9.372 | — | — |
| rank | aligned | 4096 | 4 | — | 136.736 | 30.618 | — | — |
| rank | aligned | 4096 | 8 | — | 78.958 | 21.744 | — | — |
| rank | aligned | 8192 | 4 | — | 335.203 | 80.416 | — | — |
| rank | aligned | 8192 | 8 | — | 201.875 | 64.371 | — | — |
| rank | aligned | 16384 | 4 | — | 797.435 | 201.795 | — | — |
| rank | aligned | 16384 | 8 | — | 438.944 | 147.052 | — | — |
| first | aligned | 128 | 4 | 0.518 | 0.296 | 0.133 | 1.75× | 3.89× |
| first | aligned | 128 | 8 | 0.322 | 0.097 | 0.093 | 3.33× | 3.47× |
| first | aligned | 256 | 4 | 1.471 | 0.243 | 0.218 | 6.07× | 6.76× |
| first | aligned | 256 | 8 | 1.524 | 0.205 | 0.176 | 7.43× | 8.64× |
| first | aligned | 512 | 4 | 5.185 | 0.420 | 0.382 | 12.34× | 13.56× |
| first | aligned | 512 | 8 | 5.225 | 0.432 | 0.352 | 12.10× | 14.83× |
| first | aligned | 1024 | 4 | 20.003 | 0.829 | 0.667 | 24.12× | 29.99× |
| first | aligned | 1024 | 8 | 19.501 | 0.711 | 0.674 | 27.42× | 28.91× |
| first | aligned | 2048 | 4 | 82.809 | 1.712 | 1.168 | 48.36× | 70.92× |
| first | aligned | 2048 | 8 | 88.187 | 1.491 | 1.458 | 59.14× | 60.47× |
| first | aligned | 4096 | 4 | 324.446 | 4.369 | 2.512 | 74.26× | 129.18× |
| first | aligned | 4096 | 8 | 324.509 | 4.215 | 2.369 | 76.99× | 136.97× |
| first | aligned | 8192 | 4 | — | 8.252 | 5.532 | — | — |
| first | aligned | 8192 | 8 | — | 5.841 | 5.843 | — | — |
| first | aligned | 16384 | 4 | — | 18.656 | 11.846 | — | — |
| first | aligned | 16384 | 8 | — | 18.475 | 11.043 | — | — |

## Geometric means across random widths

| Call | T | Old / one | Old / parallel | Faster cells, one | Faster cells, parallel |
|---|---:|---:|---:|---:|---:|
| rank | 128 | 0.95× | 1.25× | 3/8 | 6/8 |
| rank | 1024 | 1.03× | 2.00× | 6/8 | 7/8 |
| rank | 4096 | 1.04× | 2.47× | 6/8 | 7/8 |
| product | 4096 | 0.96× | 2.30× | 2/8 | 6/8 |
| first | 4096 | 0.94× | 1.55× | 3/8 | 6/8 |
| rank | all | 1.01× | 1.83× | 15/24 | 20/24 |

Maximum absolute discrepancies on inputs with an old-version measurement

* first 4.26e-14
* product 1.02e-12
* rank 1.71e-13

## End-to-end median seconds for 240 steps

| Task | Old | One | Up to eight | Narrow Soft | Soft | Old / one | Old / parallel |
|---|---:|---:|---:|---:|---:|---:|---:|
| copy_lm8 | 2.121 | 1.809 | 1.649 | 1.898 | 1.893 | 1.17× | 1.29× |
| copy_lm4 | 3.728 | 3.177 | 1.740 | 1.968 | 2.074 | 1.17× | 2.14× |
| retrieval | 0.537 | 0.507 | 0.589 | 0.855 | 0.871 | 1.06× | 0.91× |
| retrieval_classification | 0.553 | 0.531 | 0.558 | 0.898 | 0.925 | 1.04× | 0.99× |
| dense_retrieval | 0.670 | 0.737 | 0.692 | 1.172 | 1.169 | 0.91× | 0.97× |
| context_recall | 1.318 | 1.211 | 0.983 | 1.153 | 1.104 | 1.09× | 1.34× |
| periodic_copy | 0.747 | 0.755 | 0.792 | 1.265 | 1.013 | 0.99× | 0.94× |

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

## Individual wins across 21 task and seed pairs

| Against | Last-15 training loss | Validation loss |
|---|---:|---:|
| Soft | 15/21 | 16/21 |
| Narrow Soft | 11/21 | 13/21 |

## Time to loss 1.00, Up to eight

| Task | Method | Hit | Median step | Median seconds |
|---|---|---:|---:|---:|
| copy_lm8 | Up to eight | 4/5 | 190 | 1.272 |
| copy_lm8 | Narrow Soft | 4/5 | 210 | 1.795 |
| copy_lm4 | Up to eight | 5/5 | 170 | 1.310 |
| copy_lm4 | Narrow Soft | 4/5 | 180 | 1.676 |

## Time to loss 1.00, One thread

| Task | Method | Hit | Median step | Median seconds |
|---|---|---:|---:|---:|
| copy_lm8 | One thread | 4/5 | 190 | 1.661 |
| copy_lm8 | Narrow Soft | 4/5 | 210 | 1.682 |
| copy_lm4 | One thread | 5/5 | 170 | 2.226 |
| copy_lm4 | Narrow Soft | 4/5 | 180 | 1.870 |

## Mean erasure maps per step by 30-step block, seed 1401

| Task | Block ends | Old | New | Old / new |
|---|---:|---:|---:|---:|
| copy_lm8 | 30 | 1328.8 | 1322.9 | 1.00× |
| copy_lm8 | 120 | 5530.3 | 3005.2 | 1.84× |
| copy_lm8 | 240 | 5635.4 | 3178.6 | 1.77× |
| copy_lm4 | 30 | 5933.3 | 5853.3 | 1.01× |
| copy_lm4 | 120 | 14692.0 | 8783.4 | 1.67× |
| copy_lm4 | 240 | 17786.2 | 9290.4 | 1.91× |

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
python research/check_fixed_depth.py >research/results/horizon-fixed.csv
python research/report_horizon.py
for threads in 1 8
do
    ROSA_NUM_THREADS=$threads python research/check_erasure.py
    ROSA_NUM_THREADS=$threads python research/check_erasure.py --repeated
done
python tests/run.py --exhaustive
python tests/sanitize.py --tests sparse_erasures --no-leaks --output build/verified-horizon.json
```

The [regressions](../tests/test_winner_horizon.py) cover later ties,
stale repair owners, two competing repaired long matches, a separate
two-vector plane recurrence and reproducible threaded reductions.
The sanitizer command checks address and undefined behavior with leak
detection disabled.
