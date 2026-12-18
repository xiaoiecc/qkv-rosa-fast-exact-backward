# Complete single and paired bit responses

The hard forward and the historical defaults are unchanged. Use the following
settings to train with every paired interaction, without pair proposals,
trajectory replays or residual subsampling.

```python
from conv_rosa_transformer.rosa_layer import NBitQKVRosa

layer = NBitQKVRosa(128, 8, credit_order="full_second",
                   credit_to_logit="margin", trust_diagonal=0., moment_weight=1.)
```

The [measurements](complete-pairs-results.md) separate the cost of computing
the coefficients from the question of how well a network learns with them.

## What can be exact

Freeze the upstream adjoints and both embeddings. Let $F(S)$ be the sum of
$g_t^T Y_t$ after physically flipping the bits in $S$. Each physical Q, K or V
bit has its own coordinate. Define

$$
d_i=F(\{i\})-F(\varnothing),\qquad
H_{ij}=F(\{i,j\})-F(\{i\})-F(\{j\})+F(\varnothing)
\quad(i\ne j),\qquad H_{ii}=0.
$$

With independent flip probabilities $p_i$, the expected hard objective is
multilinear. Its constant, degree-one and degree-two terms are exactly
$F(\varnothing)+d^Tp+\tfrac12 p^THp$. In particular, $d+Hp$ is the gradient
of that truncation in probability coordinates. Keeping $g$ fixed excludes
curvature and higher derivatives of the downstream network. Repeatedly
flipping the same bit is excluded. The responses use exact hard comparisons
and ordinary binary64 accumulation.

```python
import numpy as np
from conv_rosa_transformer.native_training import training_forward_numpy
from conv_rosa_transformer.perturbation import perturbation_numpy

rng = np.random.default_rng(0)
q, k, v, g = rng.normal(size=(4, 1, 2, 128, 8))
y, cache, _ = training_forward_numpy(q, k, v, np.zeros((2, 8)),
                                     np.ones((2, 8)), credit_order="first")
direction = rng.normal(size=(1, 2, 3, 128, 8))
d, Hp, counts = perturbation_numpy(cache, g, direction)
d_only, _, _ = perturbation_numpy(cache, g)
```

The middle axis is Q, K, V. Directions may have either sign. A basis vector
recovers a column. Distinct streams have zero mixed response for this
objective. No pair matrix is allocated.

## Sparse symbol erasures

The [factorization proof](paired-erasures.md) expresses the two-edit
winner as the maximum over surviving exact prefixes, one-repair prefixes
clipped at the other symbol and joint exceptions. The C++ kernel builds
these lists from one posting lookup pass per active row. The same index
handles the first-only call at search radius one. The [endpoint bound](winner-horizon.md#endpoint-certificate)
preserves addresses. The [current analysis](competition.md) explains
the subsequent value bound and contraction of distant key pairs. See the [earlier timings](sparse-erasures.md)
for comparisons with the [earlier per-bit implementation](https://github.com/xiaoiecc/qkv-rosa-fast-exact-backward/tree/14473a484f8928b1d442290c25f0b8bd0ebd497c).

### Which endpoints have to be inspected?

Consider output $t$ and a possible positive winning length $h$. Label
the newest comparison age zero. Index the most recent $h$ symbols of each
eligible K endpoint. The original and modified comparison words differ in
at most two bits, regardless of who owns the flips. Thus only the Hamming
ball of radius two can matter.

[The index](../conv_rosa_transformer/csrc/paired_index.h) stores complete
words up to the last depth, where the lookup key may be a projection.
At the deepest level inspect every hit, including when the true length
extends beyond a packed word. For wide symbols the index can instead
partition the newest symbol into three disjoint bit fields. At least one
field survives two changes and every hit is verified. These layouts feed
the same factorization. Each end enters the comparison at most once per row.
Inspect the newest packed word and recover any remaining mismatches
from a [cache along the same lag](competition.md#sharing-mismatch-history-along-a-diagonal).
Keep the farthest-reaching end pending until its strongest rival is known.

At shorter depths the index can reject entire lists or their old tails.
The precise conditions follow from two observations.

1. With at most $u$ Q edits and $2-u$ K edits, a collection of
   $3-u$ disjoint matching K intervals guarantees one survivor. For each
   $u=0,1,2$ certify a lower bound $f_u$ on winning length by requiring
   that many disjoint occurrences for **every** length-$h$ query variant
   at radius exactly $u$. Require the guarantees for all smaller radii as
   well, so $f_0\ge f_1\ge f_2$. Greedily taking latest disjoint ends
   suffices. The code visits short depths in decreasing order, reusing
   certificates from longer words by clipping. Only apply a bound when
   the edit budget permits it. For example, one K repair and one other
   edit permit at most one query edit.
2. At depth $h$ an edit of a key symbol at position $s$ can only affect
   ends $s,\ldots,s+h-1$. Any later exact witness at end at least $s+h$
   beats the candidate regardless of the edit at $s$. In particular,
   $2h+1$ later matches of an unchanged query suffice to rule out a
   candidate relying on at most two key changes. The implementation uses
   disjoint witnesses and the actual positions to strengthen this bound.

Here are the short-list cutoffs. For a candidate end $r$, let $L(M)$ be
the latest end in the list whose prefix differs from the query in the
set $M$ of bits. Missing ends use $-1$. The second and third witnesses
are found by successively stepping back at least $h$ positions.

* **Zero mismatches.** Ordinary erasures need at most the list down to
  the third disjoint witness. Also retain an end if flipping both owners
  of a matched bit $i$ of age $a$ could restore that end. This requires
  $r>L(\{i\})+a-h$, since otherwise a later copy of the changed query
  avoids key position $r-a$. This restoration can involve an old K
  outside the current winner. Keep these records separately from
  deletion witnesses.
* **One mismatch at bit $i$ of age $a$.** A Q repair needs at most the
  list down to its second disjoint witness. A K repair requires
  $r>L_2(\varnothing)+a-h$, where $L_2$ is the second disjoint end.
  Otherwise two later disjoint copies avoid the repaired key and one
  survives the remaining edit. A remaining Q edit cannot change the
  prefix without destroying this case.
* **Two mismatches at $i,j$ of ages $a,c$.** Two Q repairs need only the
  latest end in this list. Repairing $i$ on Q and $j$ on K requires
  $r>L(\{i\})+c-h$, and symmetrically for the other choice. Two K
  repairs require $r>L(\varnothing)+\min(a,c)-h$. Scan the union of
  the possible tails. Match length always has priority over recency.

These tests apply at the actual winning length. A short prefix that was
clipped by an edit outside it still qualifies there. An endpoint can
also be inspected at any other depth, with duplicates suppressed.
A repair list can drop a prefix dominated by sufficient later disjoint
copies at its full length, since clipping their Q suffixes preserves
their recency advantage and disjoint K intervals.

For a first-only call let $(L,e)$ be the original winner. The same
index needs radius one. Cap the deepest lookup at $L+1$ and at the
available history. At shorter lengths a K edit inside the original
winner only needs repairs whose ends overlap that interval. For
a shorter repair of length $h$, editing a key older than $e-h$ leaves
a longer survivor. This limits the scan even for a very long match.
For exact
survivors also keep the latest end and, if needed, the latest end to
its left outside the interval. A K edit outside the winner must beat
it, so include **all** length-$L$ repairs ending later than $e$.
For a Q edit keep the latest hit at the longest repair length, even
when it ties $L$ and ends **earlier** than $e$. The original winner
can disappear. This specialization stores one best repair per affected
bit and builds no pair groups.

### Computing the product

Build one erasure map for the baseline. Call a bit critical if its single
edit changes the winning **route**, including a length change at the same
endpoint. Group critical bits at each symbol, splitting out the physical
owners of relevant repairs. All unsplit members have the same single
winner. For each critical group, erase its symbol from the original
prefix list and add its single-repair list. One pass computes the best
survivor for every possible second symbol erasure, using the linear
latest-end scan from the [proof](paired-erasures.md).

For critical groups the other group's surviving repairs and
the two-repair records complete the maximum. For distant K groups
[the better single wins](competition.md#when-a-dense-block-is-a-prefix-sum).
Two histogram scans accumulate their contributions and count each
unordered pair once. Process the remaining unordered pairs explicitly.
A matched-bit restoration between a Q and K symbol is a diagonal
inside its group rectangle. Their positions determine a unique alignment.
The physical self-diagonal is always excluded. The kernel sums partner
weights inside rectangles and applies unequal diagonal values separately,
including for counts of nonzero interactions.

If only one bit is critical, process just the other bits in the changed
winner, repairs beating that winner, restorations, and explicit joint
records. Other partners leave both the baseline and conditional choices
unchanged and give zero mixed difference. With no critical bit, the old
match survives and only joint repairs that beat it can matter. A pair
can repair multiple ends, so the highest priority is retained before
scoring. Q/K–V interactions need only the old and new payloads. V–V
responses vanish.

When several long records read the same payload, the kernel first
contracts interactions between V bits and the **actual** single-edit
routes. It can then [shorten competition between identical values](competition.md#separate-addresses-from-values)
without losing any physical V partner. This can require a second
baseline deletion map while eliminating many anchor maps.

The public counter keys remain stable. `stars` now counts erasure maps,
`single_visits` counts distinct candidate ends inspected, and
`double_visits` counts proposed two-repair records before reduction.
Only `nonzero_pair_rows` retains its exact previous interpretation.
Floating-point grouping can change the rounding of sums.

### Cost

For a row with $t$ candidate ends, there are at most $t$ exact prefixes,
$2t$ first-repair incidences and $4t$ two-repair records. At most $2t$
symbols occur in the winner. Only owners of the first two mismatches can
force individual splits, at most four per end. Thus the number of
critical groups is $O(t)$ independently of $b$. The C++ implementation
does not materialize the matrix of group pairs or the diagonal records
of all aligned bit restorations.

A group scans $O(t)$ prefixes and partner groups, with at most $O(b)$
work per group pair or exceptional symbol. Its repair list scans have
total size $O(t)$ per anchor. In particular, an unsplit multi-bit group
has no single repairs. The weighted diagonal code can rescan partner
weights to avoid a dominant-term subtraction for at most one member per
side. Diagonal caching limits mismatch work to
quadratic time over the entire stream. Including payload scores gives the conservative
whole-stream time bound

$$
O(T^3 b+T^2 b^2).
$$

For fixed bit width and bounded competition between different payloads,
the [sharper bound](competition.md#accounting-for-the-rest-of-the-work)
is quadratic with fixed posting widths. This includes some highly
repetitive inputs.

Peak auxiliary storage is $O(Tb+TD)$ words, with $D$ indexed depths.
Each list has at most $T$ links and the head arrays grow geometrically
up to $O(T)$ entries. Buffers are reused between rows. This replaces
the previous conservative bound $O(T^4b+T^3b^2)$ without requiring a
choice between two training kernels.

For iid uniform K and arbitrary Q and V at fixed width, the expected
bit-score time is $T\,\mathrm{polylog}(T)$ in a word RAM model with
packing and lookup widths growing with $\log T$. The [proof](competition.md#accounting-for-the-rest-of-the-work)
uses a distance bound between distinct K suffixes and simultaneous
posting-list bounds for every query word. Each parallel route lane uses
its own index and scratch space. Highly repetitive K can defeat the bound.

## From responses to a training rule

Raw Taylor weights can subtract the same competing gain many times.
Instead, for each row and coordinate let $J_i=\{j:H_{ij}\ne0\}$ using that
row's binary64 coefficients. With $x_j=|z_j|/\tau$ use

$$
w_j=\sigma(-x_j)e^{-b x_j},\qquad
c_i=d_i+\frac{\sum_{j\in J_i}w_j H_{ij}}{1+\sum_{j\in J_i}w_j}.
$$

This is a convex average of the original marginal $d_i$ and conditional
marginals $d_i+H_{ij}$. It cannot exceed their range. The weighting and
logit mapping are empirical design choices. The normalization depends on
the coordinate, so this rule need not be the gradient of one scalar loss.
A nonzero optional trust diagonal adds the existing squared displacement
penalty on routing with the original V frozen. Its default for this order
is zero. Embeddings use the actual hard forward.

After summing over rows, orient by $1-2\,\mathbf1[z_i>0]$. The optional
`margin` multiplier is $1/[\tau(1+4|z_i|/\tau)^2]$ for every credit order.
The original Bernoulli and identity mappings remain available.

An important limitation of the local component follows directly. With a single possible key at
Hamming distance three, all single and double responses are zero, even if
three flips produce a perfect retrieval. A smooth attention surrogate can
still have nonzero derivatives there. Complete double-flip credit makes
no claim of representing the entire multilinear extension.

## A global signal for higher-order barriers

Consider a simpler last-symbol retrieval problem with a zero null value.
Hold the signed payloads $v_s$ fixed and take independent uniform Q and K
signs. For query $t$, use the successor index $s=1,\ldots,t$ for the key at
$s-1$. Let $p=2^{-b}$ and $a=1-p$. The probability of seeing a match at $s$
and no newer match is $p a^{t-s}$. Define

$$
P_0=0,\qquad P_s=aP_{s-1}+v_s,\qquad u_s=v_s-pP_{s-1}.
$$

The mean retrieved value is $pP_t$. More interestingly, the coefficient of
$q_{t,j} k_{s-1,j}$ in the Walsh expansion of this simpler hard operator is
exactly $p a^{t-s} u_s$. To see this, condition on the query. A later match
makes the output independent of this key bit, and integrates to zero against
its sign. Without a later match, matching at $s$ replaces the previous
expected payload $pP_{s-1}$ by $v_s$. On the matching event the sign product
is one. Earlier and later keys are conditionally independent.

The training rule takes the constant and these cross coefficients, divides
by the nonempty probability, and scales the cross term by $1/b$. The
normalization and rescaling are design choices. The carrier is

$$
A_t=1+aA_{t-1},\qquad
B_t=aB_{t-1}+k_{t-1} u_t^T,\qquad
M_t=\frac{P_t+B_t^T q_t/b}{A_t},
\qquad A_0=0,\quad B_0=0.
$$

No division occurs at $t=0$. A reverse scan differentiates this recurrence
with respect to the signs, including the dependence of later innovations on
earlier V. With $h_t=g_t/A_t$, the Q adjoint is $B_t h_t/b$. The reverse
matrix accumulates $q_t h_t^T/b$ with decay $a$. Multiplication by $u_t$ and
$k_{t-1}$ supplies the K and innovation adjoints. The V adjoint includes the
direct $P$ term, the innovation term and the signed payload amplitude.

The layer adds this sign-coordinate VJP, multiplied by `moment_weight`, to
the oriented local response **before** logit scaling. The value sign carrier
uses the hard amplitude, with no additional embedding gradient. The raw
finite-difference API is unchanged. The recurrence costs $O(Tb^2)$ time
and $O(Tb+b^2)$ auxiliary space. It visits every causal pair algebraically
and stores no $T$ by $T$ array. It approximates a learning signal. It does
not recover higher-degree coefficients of the original longest-suffix
operator. The code uses the same formula across inputs, with no data-based
switch or fallback.
