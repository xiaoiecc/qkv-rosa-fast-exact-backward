# Contracting complete QKV flips by the depth of competition

[Implementation](../conv_rosa_transformer/csrc/perturbation.h) · [Physical pairs](complete-pairs.md) · [Training objective](crossings.md) · [Previous bound](winner-horizon.md)

For a row $t$, let $F_A$ be its output dotted with a frozen upstream
vector after physically flipping the bits in $A$. We want

$$
d_i=F_{\{i\}}-F_\emptyset,\qquad
H_{ij}=F_{\{i,j\}}-F_{\{i\}}-F_{\{j\}}+F_\emptyset
\quad (i\ne j),\qquad H_{ii}=0.
$$

We contract $Hp$ for arbitrary signed $p$, or the training rule's
weighted sums and nonzero partner masses. No dense matrix is produced.
In particular, two individually successful changes can have a large
interaction even when their key positions are very far apart.

The useful length scale for pairs of route edits is how far **two
different payloads** can still compete. At fixed bit width and bounded
competition depth, complete bit scores given the hard cache now take
$O(T^2)$ time with the fixed posting widths. This includes streams with
linearly many single-flip promotions per row. The worst-case bound with
unrestricted competition is still cubic. The training objective and
hard forward are unchanged.

In 24 independent random configurations, rank bit scores were faster
in 23 on one thread (1.138× geometric mean) and 21 with up to eight
(1.097×). The largest gains were on repeated short promotions. With
four bits and length 512, time fell from 318.1 to 54.1 ms. Doubling
length from 256 increased time by 7.50× in the previous implementation
and 4.06× here. Periodic and constant Q/K with random V slowed down.
The single-only geometric mean was essentially unchanged. End-to-end
training saw smaller, mixed changes. Validation loss was unchanged
from the previous kernel and lower on average than Soft on six of
seven synthetic tasks, or five against narrow Soft. Periodic copy
lost to both.

## Separate addresses from values

The unedited winner is the maximum of (length, end), with newest end
winning a tie and $(0,-1)$ for a miss. An end $r$ reads $V_{r+1}$.
A V flip paired with a route edit uses the **addresses** before and
after that single edit. Equal values at different addresses cannot be
merged here. The V contribution is a transfer from the original row
to the edited row, skipping absent rows. Sum the weights and counts
of all removals from the original address and emit them once. Distinct
V edits have zero mixed term.

For QQ, QK and KK the winner's **value** suffices. The same holds for
a score with an additional fixed penalty on squared output change. Put
$U_t(r)$ equal to the age of the third mismatching bit in the reversed
alignment of Q ending at $t$ and K ending at $r<t$, or $r+1$ if absent.
Age zero is newest. Even two changes at the same symbol repair at most
two mismatching bits. Thus no edited length at $r$ exceeds $U_t(r)$.

For each distinct V word $c$, maximize $U_t(r)$ over ends reading $c$.
Let $S_t$ be the second largest of these maxima, zero if there is only
one word. A tie between words counts twice. In the implementation we
can use the smaller second maximum over the actual retained records
after [endpoint exclusions](complete-pairs.md#which-endpoints-have-to-be-inspected)
and [address-preserving clipping](winner-horizon.md#endpoint-certificate).
Include exact, restoration, one-repair and two-repair records. In
particular, the longest candidate may require both changes, and the
initial route can be empty.

**Value bound.** Denote this retained second maximum by $s$, and put
$d=s+1$. Cap all record lengths at $d$, retaining up to $d+1$ on the
original end if its original length exceeded $d$. The latter convention
keeps the baseline the winner when clipping creates ties. If no edited
record reaches $d$, all shorter lengths are unaltered. If any reaches
$d$, every record reaching it reads the same word, and at least one
of them still wins. Erasing at a changed symbol commutes with taking
a minimum with the cap. Thus the selected value is preserved for every
route edit set of size at most two. This argument uses the maximum over
the [survivor and repair records](paired-erasures.md), including matched
Q/K restorations. It does not preserve arbitrary functions of length.

The code finds the top two distinct words' reaches in one pass. It can
stop as soon as the current second value certifies the existing bound.
When it clips, it has already transferred the QV and KV terms with the
original addresses. It refreshes tied repair maxima and single erasures.
The resulting maximum length $D_t$ satisfies $D_t\le S_t+2$.

**Uniform sufficient condition.** Suppose any two length-$h$ K suffixes
with different following V words differ in more than four bits. If two
different words could both reach $h$, their suffixes would each be
within two bits of the same query. This contradicts the triangle
inequality. Therefore $D_t\le h+1$ for **every** Q, including one chosen
after observing K and V. This condition allows identical keys to repeat
arbitrarily often with the same payload. The implementation needs no
choice of $h$, distribution test or fixed length cutoff.

## When a dense block is a prefix sum

Fix a row, write $D=D_t$, and use the clipped comparison throughout.
A critical group belongs to the baseline interval or owns a single
repair that outranks the baseline. The unsplit bits of a symbol have
one single winner. Call a strictly better single route a promotion.

**Distant-key identity.** Let two critical K groups have positions
$x<y$ with $y-x\ge D$. At most one is inside the baseline. At least
one is a promotion. Every prefix of length at most $D$ meets at most
one changed key. A candidate attaining a promotion must contain its
owner, so the stronger single promotion survives the other change.
Conversely, a prefix reached after both flips can also be reached with
at most one of the two. Its rank cannot exceed the stronger single.
When clipping has removed an owner from a longer repair's prefix,
that prefix already exists without that repair and cannot be a strict
promotion due to the removed owner. Thus, in the value comparison,

$$
W_{ij}=\max(W_i,W_j),\qquad H_{ij}=-d_{\mathrm{weaker}}.
$$

Strength is determined by the route, regardless of the sign of the
score. For equal promotion lengths the right-hand key wins. Indeed the
left promotion ends at most at $x+D-1<y$, and the right one ends at
or after $y$. A nonpromotion can be put in bin zero, even if it destroys
the original match.

Sort groups by physical bit ID. There are at most $b$ groups per
symbol, so a gap of at least $bD$ group indices between K groups
certifies distance $D$. This conservative test can leave some distant
pairs to the ordinary local calculation. In left-to-right and
right-to-left scans insert the newly eligible groups into bins by
promotion length. For group $i$, each scan adds

$$
-\sum_{j\text{ weaker}}p_jd_j
-d_i\sum_{j\text{ stronger}}p_j.
$$

Equal lengths on the left enter the first sum, those on the right the
second. Each bin stores total weight, negative weighted score, weight
with nonzero score, and number of bits with nonzero score. The partner
mass is the weaker nonzero weight plus the stronger weight if $d_i\ne0$.
Count an unordered pair only when visiting its stronger side, multiplying
by the current group size. This covers all distant critical K pairs with
no subtraction of nearly equal weight totals. The local band, Q groups,
joint exceptions, physical self-diagonal and matched-bit restorations
use the same exact erasure formula. There is one training algorithm.

## Sharing mismatch history along a diagonal

The first packed word often contains all required mismatch bits.
Otherwise use a cache for lag $\ell=t-r$ ending just before the first
word. Its entries are the absolute Q positions and bit numbers of the
latest three mismatches (two in first-only mode). For each later request
on that lag, scan the new gap backwards until enough differences have
been found or the previous boundary is reached. In the latter case
append the saved differences. An older difference omitted from this
summary can never become one of the newest required ones.

Each lane visits increasing rows. Scanned gaps for a given lag are
disjoint, up to a masked partial word per request. There are $T-1$
possible lags, giving $O(T^2)$ total mismatch work and $O(T)$ state
per lane even on identical streams. When long competitors are found,
keep only the largest reach pending and the runner-up length. Commit
other records as they are displaced. The final one can stop one symbol
past the runner-up, subject to the minimum depth needed by the index.
If all rivals stop early, the old endpoint certificate can still avoid
reading the long original alignment.

## Accounting for the rest of the work

Consider fixed $b$, fixed packing and index widths and a fixed number
of workers. At row $t$ the posting enumeration, record creation, first
erasure map, address transfers, value bound and group ordering take
$O(t)$ work apart from the diagonal scans just bounded. For sparse
groups a comparison sort is used only while its work fits the linear
budget or the size is bounded. Otherwise the physical ID table is linear.
The first-only call ends after the single responses.

* At a fixed retained exact length $h$, discard ends older than the
  third latest greedily disjoint witness. Two K edits can damage at
  most two of the three witnesses, and Q erasures shorten all equally.
  A Q/K restoration has its own separate list, which stays intact.
  Each greedy selection removes at most $h$ possible ends. At most
  $2h+1$ ends remain, even if fewer than three witnesses exist.
  Thus the exact list for subsequent anchor scans has
  $O(\min(t,D^2))$ entries.
* At most $O(bD)$ Q groups can be critical. A repair farther back
  would already have an unedited prefix of length at least $D$,
  and shortening the old winner below that prefix cannot give such
  a repair a strict promotion. Each K group has $O(bD)$ neighbors in
  the explicit band, plus $O(D+1)$ histogram work.
* Single-repair lists have total size $O(t)$, each owned by a
  singleton. Each list can be revisited as a critical partner by only
  $O(bD)$ preceding Q or nearby K anchors. An outside weak repair
  can require a list scan only when the anchor demotes the baseline,
  or when the partner touches a winning promotion. Demotion is confined
  to the baseline. For a fixed partner, K promotions touching it have
  their owner within $D$ positions, and there are only $O(bD)$ Q
  anchors. Outside the baseline a weak Q partner touching many K
  promotions would have to be older than the baseline. Its first
  mismatch cannot be that old unless it occurs exactly at the baseline
  length, in which case an extending repair would itself promote.
  Full weak-repair and restoration scans occur only on demotions.
  Individual joint records are linked once and deduplicated per anchor.

Consequently the row work beyond mismatch discovery is bounded by
$O(t(1+\min(t,D^2)))$ at fixed width. This gives the quadratic bound
for bounded depth, with $O(Tb+TJ)$ auxiliary words per lane for $J$
posting depths. In a growing-word model the index can add logarithmic
factors. As an example, let every K equal one symbol and every Q differ
from it in one bit. The unedited match is null and every single K repair
promotes to length one. The previous implementation visited all pairs
of these $t$ promotions. The new one has a bounded depth even with
arbitrary V. Periodic streams with competing different payloads can
still have $D$ proportional to $t$.

For iid fair keys the [previous posting and suffix bounds](winner-horizon.md#a-bound-uniform-over-queries)
still give expected $T\,\mathrm{polylog}(T)$ bit-score work, uniformly
over Q and V, in the growing-word model. One extra detail matters.
A lag can be queried after a long gap. Let $D_0$ be the previous
K-only separation depth for radius two, $O(\log T)$ with high
probability. Charge the oldest $D_0$ positions and a partial word of
each scanned gap to that request. At every remaining position the next
$D_0$ comparisons backwards within that scan contain at most two
mismatches. For a given Q position at most one lag has this property
by separation. Disjoint gap scans charge that position at most once per
lane. Thus $M$ requests cost $O(T+M(D_0+\text{symbols per word}))$.
As before, the polynomial worst case absorbs the rare failure event.
The implementation uses 64-bit packing and a 30-bit lookup cap.

The [plane recurrence](../conv_rosa_transformer/csrc/plane_moment.h)
shares input rows across tiles of up to eight planes. Four partial
dot products are combined in a fixed order. Time remains $O(Tb^2)$.
The equalities above refer to real arithmetic. Summation order can
change rounding, particularly for near-zero mixed scores whose nonzero
status affects training weights.

## Measurements and controls

The reference is [d898a6e](https://github.com/xiaoiecc/qkv-rosa-fast-exact-backward/commit/d898a6ef889ed627191fde25607c8a4e600951be).
Both kernels had identical CPU thread limits in each ratio. Columns 1
and 8 mean one and **up to** eight native workers. Short streams can
use fewer. The machine exposed nine logical CPUs on an Intel Xeon
Platinum 8370C, with GCC 14.2, Python 3.12, PyTorch 2.16.0 CPU and
NumPy 2.3.5. BLAS and PyTorch used one thread. Times include machine
noise. Small ratios close to one should be read as ties.

* [Initial calls](../research/results/competition-kernel.csv) and
  [additional calls](../research/results/competition-repeat.csv) time
  the two libraries after warmup, on identical cached hard routes.
  Rank includes the plane term before the crossing-order projection.
  First returns the physical singles from the perturbation API.
  Product includes singles plus the full mixed product in a Gaussian
  direction. Every comparison checks counts and numerical agreement.
  Calls alternate version order by seed and repetition. We added
  repetitions after observing noisy individual measurements and kept
  all original trials. Take a median within each seed (five calls
  for first or $T<4096$, three otherwise), then a median across seeds.
  Ratios are old divided by new, before rounding.
* Random uses independent Gaussian QKV logits, upstream and embeddings.
  Seeds start at 91301, seven for random rank and three for random first
  and product. Five seeds each cover aligned (Q shifted from K),
  imperfect (also flip one Q bit every ninth position), periodic
  (aligned with period-eight K) and constant Q/K. All keep random V.
  Three seeds each cover promotions (constant K, every Q one bit off,
  random V), plateau (all V and K identical, one Q bit off every fifth
  position), and two_values (alternating K with two following V words,
  shifted Q and one bit off every ninth position). Stress tests use
  one thread.
* [Training runs](../research/results/competition-training.csv) compare
  four native settings plus the PyTorch Soft VJP formula on CPU with
  softsign widths 1 and 4 (narrow). Every method uses a hard forward.
  The [harness](../research/complete_training.py) resets initialization
  and reuses the same batches for each seed 1501–1503. Each timed
  loop includes 240 AdamW steps at batch size six. Validation uses
  a separate batch of 128 outside the timer. Methods rotate by seed
  after ten warmup steps per method and task. There are 24 recorded
  ten-step loss blocks per run, the training mean, last 15 mean,
  validation loss and accuracy. These are small synthetic controls,
  with no GPU, real-text or universal optimality claim.

## Paired CPU milliseconds

| Call | Input | T | b | Old 1 | New 1 | Ratio | Old 8 | New 8 | Ratio |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| rank | random | 128 | 1 | 3.507 | 3.378 | 1.04× | 1.648 | 1.759 | 0.94× |
| rank | random | 128 | 2 | 2.843 | 2.706 | 1.05× | 1.541 | 1.473 | 1.05× |
| rank | random | 128 | 4 | 1.705 | 1.491 | 1.14× | 1.016 | 1.026 | 0.99× |
| rank | random | 128 | 8 | 0.677 | 0.633 | 1.07× | 0.676 | 0.633 | 1.07× |
| rank | random | 128 | 12 | 0.357 | 0.322 | 1.11× | 0.344 | 0.298 | 1.15× |
| rank | random | 128 | 16 | 0.396 | 0.324 | 1.22× | 0.371 | 0.315 | 1.18× |
| rank | random | 128 | 32 | 0.738 | 0.606 | 1.22× | 0.797 | 0.657 | 1.21× |
| rank | random | 128 | 64 | 2.368 | 1.770 | 1.34× | 1.575 | 1.331 | 1.18× |
| rank | random | 1024 | 1 | 48.812 | 47.666 | 1.02× | 10.869 | 9.841 | 1.10× |
| rank | random | 1024 | 2 | 48.650 | 42.453 | 1.15× | 10.275 | 9.854 | 1.04× |
| rank | random | 1024 | 4 | 30.789 | 25.566 | 1.20× | 7.236 | 6.418 | 1.13× |
| rank | random | 1024 | 8 | 16.546 | 15.943 | 1.04× | 8.265 | 7.157 | 1.15× |
| rank | random | 1024 | 12 | 5.361 | 4.839 | 1.11× | 5.120 | 4.925 | 1.04× |
| rank | random | 1024 | 16 | 2.611 | 2.320 | 1.13× | 2.717 | 2.312 | 1.18× |
| rank | random | 1024 | 32 | 5.574 | 4.026 | 1.38× | 2.942 | 2.462 | 1.19× |
| rank | random | 1024 | 64 | 19.252 | 14.039 | 1.37× | 6.676 | 5.902 | 1.13× |
| rank | random | 4096 | 1 | 291.276 | 277.412 | 1.05× | 59.902 | 58.007 | 1.03× |
| rank | random | 4096 | 2 | 234.650 | 214.492 | 1.09× | 53.799 | 49.733 | 1.08× |
| rank | random | 4096 | 4 | 165.705 | 159.589 | 1.04× | 37.805 | 34.267 | 1.10× |
| rank | random | 4096 | 8 | 87.816 | 85.793 | 1.02× | 28.325 | 27.503 | 1.03× |
| rank | random | 4096 | 12 | 71.373 | 74.941 | 0.95× | 22.700 | 22.809 | 1.00× |
| rank | random | 4096 | 16 | 17.110 | 16.057 | 1.07× | 10.426 | 10.225 | 1.02× |
| rank | random | 4096 | 32 | 27.392 | 20.073 | 1.36× | 14.629 | 13.608 | 1.08× |
| rank | random | 4096 | 64 | 89.706 | 68.980 | 1.30× | 41.932 | 31.481 | 1.33× |
| first | random | 4096 | 1 | 9.406 | 8.883 | 1.06× | 2.954 | 2.715 | 1.09× |
| first | random | 4096 | 2 | 6.798 | 6.866 | 0.99× | 2.611 | 2.534 | 1.03× |
| first | random | 4096 | 4 | 4.888 | 4.999 | 0.98× | 2.398 | 2.552 | 0.94× |
| first | random | 4096 | 8 | 3.653 | 3.768 | 0.97× | 2.737 | 2.576 | 1.06× |
| first | random | 4096 | 12 | 2.846 | 2.535 | 1.12× | 2.382 | 2.354 | 1.01× |
| first | random | 4096 | 16 | 0.865 | 0.884 | 0.98× | 0.911 | 0.915 | 1.00× |
| first | random | 4096 | 32 | 0.602 | 0.592 | 1.02× | 0.654 | 0.607 | 1.08× |
| first | random | 4096 | 64 | 1.605 | 1.766 | 0.91× | 1.325 | 1.330 | 1.00× |
| product | random | 4096 | 1 | 258.957 | 262.715 | 0.99× | 94.643 | 80.274 | 1.18× |
| product | random | 4096 | 2 | 216.359 | 203.011 | 1.07× | 48.129 | 44.504 | 1.08× |
| product | random | 4096 | 4 | 153.844 | 133.440 | 1.15× | 31.997 | 33.325 | 0.96× |
| product | random | 4096 | 8 | 81.668 | 84.140 | 0.97× | 25.339 | 22.917 | 1.11× |
| product | random | 4096 | 12 | 60.641 | 59.862 | 1.01× | 19.501 | 21.328 | 0.91× |
| product | random | 4096 | 16 | 11.416 | 11.751 | 0.97× | 7.428 | 7.577 | 0.98× |
| product | random | 4096 | 32 | 2.825 | 2.980 | 0.95× | 1.988 | 1.899 | 1.05× |
| product | random | 4096 | 64 | 4.369 | 3.237 | 1.35× | 3.754 | 3.725 | 1.01× |
| rank | imperfect | 128 | 4 | 1.754 | 1.645 | 1.07× | — | — | — |
| rank | imperfect | 128 | 8 | 0.996 | 0.862 | 1.16× | — | — | — |
| rank | periodic | 128 | 4 | 39.998 | 41.619 | 0.96× | — | — | — |
| rank | periodic | 128 | 8 | 26.132 | 28.019 | 0.93× | — | — | — |
| rank | constant | 128 | 4 | 30.368 | 31.944 | 0.95× | — | — | — |
| rank | constant | 128 | 8 | 33.924 | 35.122 | 0.97× | — | — | — |
| rank | aligned | 512 | 8 | 6.080 | 5.637 | 1.08× | — | — | — |
| rank | aligned | 4096 | 8 | 78.642 | 74.216 | 1.06× | — | — | — |
| rank | promotions | 128 | 4 | 6.761 | 3.598 | 1.88× | — | — | — |
| rank | promotions | 256 | 4 | 42.395 | 13.324 | 3.18× | — | — | — |
| rank | promotions | 512 | 4 | 318.069 | 54.132 | 5.88× | — | — | — |
| rank | plateau | 128 | 4 | 6.915 | 3.311 | 2.09× | — | — | — |
| rank | plateau | 256 | 4 | 34.212 | 12.667 | 2.70× | — | — | — |
| rank | plateau | 512 | 4 | 202.802 | 50.755 | 4.00× | — | — | — |
| rank | two_values | 128 | 4 | 3.078 | 2.033 | 1.51× | — | — | — |
| rank | two_values | 256 | 4 | 10.955 | 7.065 | 1.55× | — | — | — |
| rank | two_values | 512 | 4 | 53.538 | 26.727 | 2.00× | — | — | — |

## Geometric means over independent random configurations

| Call | T | Ratio 1 | Ratio 8 | Faster on 1 | Faster on 8 |
|---|---:|---:|---:|---:|---:|
| rank | 128 | 1.144× | 1.092× | 8/8 | 6/8 |
| rank | 1024 | 1.168× | 1.120× | 8/8 | 8/8 |
| rank | 4096 | 1.103× | 1.080× | 7/8 | 7/8 |
| first | 4096 | 1.001× | 1.024× | 3/8 | 5/8 |
| product | 4096 | 1.050× | 1.031× | 4/8 | 5/8 |
| rank | all | 1.138× | 1.097× | 23/24 | 21/24 |

Maximum absolute differences in 2165 paired calls

* rank 3.126e-13
* first 0
* product 3.979e-13

## Median seconds for 240 training steps

| Task | Old 1 | New 1 | Old 8 | New 8 | Narrow Soft | Soft | Ratio 1 | Ratio 8 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| copy_lm8 | 2.561 | 2.255 | 2.355 | 2.390 | 2.275 | 2.395 | 1.14× | 0.99× |
| copy_lm4 | 3.064 | 2.980 | 2.073 | 1.883 | 2.127 | 2.121 | 1.03× | 1.10× |
| retrieval | 0.481 | 0.483 | 0.552 | 0.523 | 0.796 | 0.765 | 1.00× | 1.06× |
| retrieval_classification | 0.478 | 0.475 | 0.515 | 0.492 | 0.753 | 0.750 | 1.01× | 1.04× |
| dense_retrieval | 0.670 | 0.665 | 0.714 | 0.712 | 1.153 | 1.133 | 1.01× | 1.00× |
| context_recall | 1.122 | 1.089 | 0.811 | 0.737 | 1.044 | 1.046 | 1.03× | 1.10× |
| periodic_copy | 0.645 | 0.685 | 0.626 | 0.627 | 0.961 | 0.914 | 0.94× | 1.00× |

63/63 comparisons with old serial agree on every recorded metric except time.

## Last-15 training loss, mean over three seeds

| Task | Old 1 | New 1 | Old 8 | New 8 | Narrow Soft | Soft |
|---|---:|---:|---:|---:|---:|---:|
| copy_lm8 | 0.865246 | 0.865246 | 0.865246 | 0.865246 | 0.9292 | 0.965324 |
| copy_lm4 | 0.833241 | 0.833241 | 0.833241 | 0.833241 | 0.896479 | 0.952326 |
| retrieval | 0.0140282 | 0.0140282 | 0.0140282 | 0.0140282 | 0.0472369 | 0.166279 |
| retrieval_classification | 0.00339388 | 0.00339388 | 0.00339388 | 0.00339388 | 0.0038041 | 0.00745577 |
| dense_retrieval | 0.1646 | 0.1646 | 0.1646 | 0.1646 | 0.446929 | 0.211153 |
| context_recall | 1.60174e-07 | 1.60174e-07 | 1.60174e-07 | 1.60174e-07 | 1.30925e-07 | 1.44457e-06 |
| periodic_copy | 0.000521146 | 0.000521146 | 0.000521146 | 0.000521146 | 0.000271756 | 0.000191268 |

## Validation loss, mean over three seeds

| Task | Old 1 | New 1 | Old 8 | New 8 | Narrow Soft | Soft |
|---|---:|---:|---:|---:|---:|---:|
| copy_lm8 | 0.876107 | 0.876107 | 0.876107 | 0.876107 | 0.923846 | 0.965167 |
| copy_lm4 | 0.821789 | 0.821789 | 0.821789 | 0.821789 | 0.887296 | 0.944237 |
| retrieval | 0.00126756 | 0.00126756 | 0.00126756 | 0.00126756 | 0.123921 | 0.142264 |
| retrieval_classification | 0.00322888 | 0.00322888 | 0.00322888 | 0.00322888 | 0.00356389 | 0.00501947 |
| dense_retrieval | 0.15214 | 0.15214 | 0.15214 | 0.15214 | 0.44298 | 0.209952 |
| context_recall | 1.68144e-07 | 1.68144e-07 | 1.68144e-07 | 1.68144e-07 | 1.49952e-07 | 1.12401e-06 |
| periodic_copy | 0.0011916 | 0.0011916 | 0.0011916 | 0.0011916 | 0.000335325 | 0.000781346 |

## Strict loss wins for new serial across task and seed pairs

| Against | Last-15 training | Validation |
|---|---:|---:|
| Soft | 15/21 | 16/21 |
| Narrow Soft | 11/21 | 13/21 |

## Reproduction

Run in a checkout of this revision with the project test and training
dependencies installed. The archived package is a benchmark control
and is never imported by the production kernel.

```bash
ref_dir=$(mktemp -d)
git archive d898a6ef889ed627191fde25607c8a4e600951be conv_rosa_transformer | tar -x -C "$ref_dir"
mv "$ref_dir/conv_rosa_transformer" "$ref_dir/previous"
export PYTHONPATH=.:research:"$ref_dir" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 ROSA_NUM_THREADS=8
for run in kernel training repeat
do
    python research/benchmark_competition.py "$run" >"research/results/competition-$run.csv"
done
python research/report_competition.py
for threads in 1 8
do
    ROSA_NUM_THREADS=$threads python research/check_erasure.py
    ROSA_NUM_THREADS=$threads python research/check_erasure.py --repeated
done
python tests/run.py --exhaustive
python tests/sanitize.py --tests sparse_erasures --no-leaks --output build/ranges.json
```

The [literal tests](../tests/test_sparse_erasures.py) include equal-length
promotions, simultaneous baseline damage, signed partners and a long
match created only after repair. The exhaustive run passed 100 tests
with one CUDA skip. The ASan/UBSan oracle covered 86,026 streams and
36,235,095 physical pairs with leak detection off. Differential checks
used 1,800 mixed and 1,800 repetitive streams at each thread limit for
first, product, symmetric training and weighted training.
