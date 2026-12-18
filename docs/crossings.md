# Training hard projections from their reachable sign changes

`RankQKVRosa` has one fixed backward rule. The forward and state dict match
`NBitQKVRosa`. No width, temperature, noise distribution, pair budget or
slope search is used in this backward. The optimizer still controls how far
the parameters move.

```python
from conv_rosa_transformer.rank_layer import RankQKVRosa
from conv_rosa_transformer.rosa_transformer import RosaTransformer

layer = RankQKVRosa(channels=128, n_bits=8)
model = RosaTransformer(16, channels=16, n_layers=1, n_bits=8, max_seq_len=32,
                        tie_qk=False, rosa_factory=RankQKVRosa)
```

## Why width changed loss

With a scalar surrogate, the weight score for a channel is
$G_j(w)=\sum_s c_s x_{sj}/(1+w|z_s|)^2$. The sum can mix opposite signs.
For $x_{sj}=1$, $z=(0,1)$ and $c=(1,-5)$, $G_j(1)=-0.25$ while $G_j(4)=0.8$.
A second feature can supply the logit difference. Even step one of AdamW
can reverse because its bias-corrected gradient term is
$G/(|G|+\epsilon)$. A positive learning-rate change cannot reverse one
coordinate while keeping the rest fixed.

In the 20-seed joint periodic-copy experiment the mean last-15 loss was
0.2298 at width 1 and 0.0654 at width 4. Keeping the old direction but
matching the new Q/K/V projection norms gave 0.2282. Keeping the new
direction at the old norms gave 0.0794. Shuffling the attenuation across
examples within each channel then matching the new norms gave 0.2070.
These are interventions along each run's own path. The first-step probe
uses identical states and batches. On the 4-bit copy Transformer the
gradient cosine was 0.988, yet 4.63% of active projection parameters
reversed sign. After the AdamW step, 2.45% of the bits and 16.56% of the
selected endpoints differed on the original batch. This amplification is
task dependent. On short retrieval no first-step endpoints differed.

## Bit credit without a logit scale

Fix the downstream output adjoint. For one output row let $d_i$ and
$H_{ij}$ be its [physical flip differences](complete-pairs.md). For bit
$i$ take the other members $J_i$ of all its nonzero mixed entries **on
this row**. Include both orders of every such pair. The unique least
squares prediction of the marginal of $i$ on this set is

$$
m_i=d_i+\frac{1}{2|J_i|}\sum_{j\in J_i}H_{ij}.
$$

The two observations per partner are $d_i$ and $d_i+H_{ij}$. For an
isolated bit the sole observation is $d_i$. This averages two-player
marginals, with no claim of computing the Shapley value of a larger game.
Use the nonzero entries of the binary64 calculation. Sum across rows and
orient by $1-2\mathbf1[z_i>0]$ to give the score for increasing the bit.

Add the [causal one-symbol moment](complete-pairs.md#a-global-signal-for-higher-order-barriers)
in its original signed-coordinate convention. This fixed surrogate supplies
information even at Hamming distance three. The choice to sum the two
signals with unit coefficients is a modeling choice. It is outside the
optimality theorem below. All subsequent calculations hold for **any**
fixed vector of resulting bit scores $c$. Only hard forward values supply
embedding and readout gradients.

## A finite joint prediction problem

Stack Q, K and V into $M=3C$ output channels. There are $S=BT$ rows.
Append a constant feature for bias. For output $i$ write its affine weight
row as $w_i$ and put $b_i=\|w_i\|_2$ (use 1 for the identically zero row).
Consider a whole input-feature column $j$ at once. Give each distinct
parameter in that column a sign $\epsilon_{p(i)}$ and compare two actions

$$
 w_{ij}^{\pm}=w_{ij}\pm r b_i\epsilon_{p(i)}.
$$

A shared Q/K projection uses the same sign and row norm. This is an
experiment in relative coordinates. The actual gradient slot stores a
score for the action, with no division by a small parameter norm.

Every pair $(s,i)$ with $x_{sj}\ne0$ supplies one event at
$r_{si}=|z_{si}/b_i|/|x_{sj}|$. Let $N$ be the number of events. Take
one observation per event, evaluating just beyond its radius, before
the next distinct radius. The inclusive prefix $P_r$ contains $k_r$
events. All ties move together, including events at zero. The exact
difference of the two projected **binary** outputs at $(s,i)$ is

$$
\mathbf1[(s,i)\in P_r]\,\operatorname{sgn}(x_{sj})\,\epsilon_{p(i)} .
$$

This follows by comparing $z_{si}\pm r b_i\epsilon_{p(i)}x_{sj}$ with zero.
We score the contrast against $c$, divided by the number of changed bits
per output channel. Thus the target for the joint signed action is

$$
Y(r,\epsilon)=\frac{M}{k_r}
\sum_{(s,i)\in P_r}\epsilon_{p(i)}\operatorname{sgn}(x_{sj})c_{si}.
$$

Equal weight per reachable bit and normalization by $k_r/M$ specify the
risk. They allow comparison between small and large moves. No assumption
is made about how frequently AdamW visits each radius.

**Theorem.** Over all radii with event multiplicity and all joint sign
assignments, the unique minimizer of
$R(u)=\mathbb E[(Y-\epsilon^\top u)^2]$ is

$$
u_p^*=\frac{M}{N}\sum_{\text{events }e}
\frac{\sum_{(s,i)\in P_{r_e},\ p(i)=p}\operatorname{sgn}(x_{sj})c_{si}}{k_{r_e}} .
$$

**Proof.** Opposite signs cancel in pairs, so
$\mathbb E[\epsilon\epsilon^\top]=I$. Expanding the square gives
$u^*=\mathbb E[\epsilon Y]$ and
$R(u)-R(u^*)=\|u-u^*\|_2^2$. This holds for each column, hence for their
summed risk, and for every $c$ simultaneously. For $N=0$ define the target
as zero for every sign. The optimal scores vanish. Under a fixed Euclidean
budget on the linear predictor, the minimizing direction is $-u^*/\|u^*\|$
when nonzero. The reported experiments feed scores to AdamW.

**Computation.** Sort the column's events once. Visit equal-radius groups
in reverse. For a group occupying ranks $l+1,\ldots,k$ add $(k-l)/k$
to a running sum. Multiply each member's signed score by this sum and
accumulate by output, then multiply by $M/N$. This exchanges the two
sums in the theorem. Autograd sums contributions to a tied parameter.
There is no enumeration of signs or repeated ROSA forward.

For an input activation $x_{sj}$ there is only one physical parameter,
affecting every output at that token together. Its event radii are
$|z_{si}/w_{ij}|$ with zero sensitivities omitted. Use the same contrast
per changed bit, with a single action sign and one prefix sum of
$\operatorname{sgn}(w_{ij})c_{si}$. Its normalization is $1/k_r$.

For the projection alone the sorting cost is
$O((C+1)SM\log(2+SM)+SCM\log(2+M))$ with $O(SM+CM)$ workspace.
The [pair sweep](complete-pairs.md) has its own cost. The projection work
can dominate dense layers. The CPU code sorts binary64 radii and rejects
nonfinite or underflowed nonzero ratios. It uses the same algorithm for
random inputs and repeated patterns.

## Scope

* Positive rescaling of any affine output row leaves the hard signs, both
  sets of radii and the backward scores invariant in exact arithmetic.
  Powers-of-two tests check exact equality in binary64. This does not
  imply invariant trajectories under additive AdamW steps.
* A scalar derivative cannot represent this map. Take two inputs $(1,2)$
  and $(2,1)$ and identical output rows $(1/3,1/3)$, with no bias. Each
  channel has logits $(1,1)$. The two column scores use sample weights
  $(1/4,3/4)$ and $(3/4,1/4)$. For sample one this would require a common
  multiplier of both $1/4$ and $3/8$.
* The projection contrast is exact for the frozen additive bit scores.
  It does not re-evaluate the nonlinear network on every joint action.
  A universal optimum for training loss cannot follow from a local VJP.
  At binary output $y=0$, $(1-y)^2$ and $(1-y)^2+2y^2$ have identical values
  and derivatives. Flipping to 1 helps the first and hurts the second.
* This rule depends on the batch and on active interactions. Splitting
  batches or losses can change scores. It supports first-order autograd
  only. Use a single backward call for a combined loss.

See [paired results and commands](crossings-results.md).
