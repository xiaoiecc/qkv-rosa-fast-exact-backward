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

## Enumerating only changes of priority

Fix one output time $t$ and rank each match by (length, key end), largest
first. The empty match is $(0,-1)$. A nonempty winner at $r$ reads
$V_{r+1}$. Keep the **length** even if two winners read the same value.

1. Compute the one-edit winner map at the original state. Its support $C$
   contains every bit of the winning Q and K substrings and every edit that
   improves priority. Changing a bit in the winning substrings destroys that
   specific match. Any other edit leaves it available.
2. For each $i$ in $C$ apply the edit virtually and compute the one-edit map
   relative to its new winner. Subtract the original single response for $j$
   from the new one for $j$. The result is $H_{ij}$ for this row. Include
   pairs for which the new response vanishes and the original one did not.
   Give pairs inside $C$ to the smaller index.
3. When both edits are outside $C$, the baseline still survives. Any better
   alignment must have had exactly two mismatch bits in its newly matched
   prefix. Zero would already win. One would win with only one edit, since
   the other edit cannot touch a different matched comparison on its own.
   Flipping both sides of the same comparison preserves that comparison.
   Test the four physical Q/K assignments of the two repairs and retain the
   best alignment for each unordered pair. The third mismatch or the start
   of the key stream ends the repaired prefix. If the second and third
   mismatches share a word there is no such repair.
4. V never changes a route. For a Q/K edit the mixed response with V is the
   V derivative at the new endpoint minus that at the old one. Only those
   two payloads can contribute. The V/V block vanishes.

Each entry is accumulated directly in both coordinates of the product.
This gives complete coverage with arbitrary causal overlaps, tied lengths,
shared endpoints and multiple bits in the same symbol.

## The one-edit map

The time sweep inserts $K_{t-1}$ into causal posting lists before handling
$t$. Recent symbols occupy the low bits of packed blocks. Lists index suffix
depths up to $D=\max(1,\lceil\log_{2^b}T\rceil)$ within the machine word.
Only the last depth may use a shorter bit projection. Every hit is verified
against the original packed symbols, including older blocks. On wide words,
$R+1$ disjoint projections of the newest word suffice for radius $R$ since
at least one projection must agree. These are index layouts for the same
comparison. No probabilistic filter discards a candidate.

To beat $(L,e)$, an alignment needs $L+1$ symbols or $L$ symbols with
$r>e$. Probe the two corresponding prefix neighborhoods of radius one,
or of radius two for step 3. Cap the lookup depth by $D$ and $t$. A virtual
Q edit changes the lookup key. A virtual K edit at $s$ can create missing
postings only at ends $s$ through $s+h-1$ for a prefix of length $h$.
Inspect these ends directly and omit affected entries from unedited
predecessor queries.

Shorter repairs matter only for damage to the current winner. For Q,
an edit at age $a<L$ preserves a suffix of length $a$ and cuts all longer
old matches. Use the latest end for length $a$ and the longest/latest
edited prefix, looking up shorter exact prefixes as necessary. For K,
each affected owner $s$ lies in $[e-L+1,e]$. A short repair at mismatch age
$a$ has end $s+a$, so all short repairs are in one local window. An old
suffix of length $h$ at end $r$ survives exactly when $r<s$ or $r-h\ge s$.
Scan the owners in order, maintaining the best match on the left and a
monotone pointer to the longest length with a surviving latest end on the
right. This includes partially clipped matches. The same procedure handles
the original map and every virtually edited map.

## Cost and limits

A separate [symbol-erasure factorization](paired-erasures.md) gives a
different worst-case bound for the paired product and an independent
research oracle. The bounds below describe the installed indexed kernel.

There are exactly $1+|C_t|$ one-edit maps on each nonzero-adjoint row $t>0$
for a complete product. The first-only call uses one. Auxiliary storage per
stream is $O(Tb+TD)$ words, including $O(T)$ distinct two-repair entries
because each end emits at most four. A conservative worst-case time bound
is $O(T^4 b+T^3 b^2)$ on the supported machine, allowing every alignment
to scan its full length and pessimistic collision chains. Long repetitive
streams can be expensive. No runtime switch to the interval engine is used.

For independent uniform Q and K and fixed bit width the expected time for
**both** calls is $T\,\mathrm{polylog}(T)$ in the word RAM model with
$\Omega(\log T)$-bit words. Here is a loose bound sufficient for this claim.

* Take a union bound over all times, candidate ends and all possible single
  anchors, including no edit. Each fixed edit preserves the iid law. The
  maximum exact or two-repair prefix is $O(\log T)$ with high probability,
  since a fixed length-$h$ candidate has probability at most
  $(1+hb+(hb)^2)2^{-hb}$ of lying within two bit changes.
* For any interval containing no exact length-$h$ match, select disjoint
  $h$-word blocks. Conditional on Q they are independent. The probability
  of missing on $k$ such trials is at most $\exp(-k2^{-hb})$. Thus all such
  intervals have length $O(h2^{hb}\log T)$ with high probability. The
  latest-end tie rule gives exactly such an interval after $e$ for depth
  $L$, and the entire causal region for $L+1$. If capped at $D$, the
  entire region already has size at most $2^{Db}$. At the top projection
  its indexed bit count is at least $\log_2 T$ when truncated.
* Partition ends by residue modulo $h$ and apply a binomial tail bound
  to each fixed interval and lookup key. The preceding size bounds imply
  polylogarithmic occupancy per lookup, uniformly over the polynomially
  many intervals, anchors, depths and radius-two keys. Virtual K corrections
  add only $O(h)$ local ends. The wide disjoint-band layout is used only
  when expected occupancy is bounded by a constant.
* Consequently $|C_t|$, local scans, predecessor skips, conditional
  neighborhoods and the number of two-repair entries on one row are all
  polylogarithmic with high probability. Even a quadratic collision cost
  in the row dictionary is then polylogarithmic. The failure exponent in
  the union bounds can be made arbitrarily large to absorb the polynomial
  worst case in expectation.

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
