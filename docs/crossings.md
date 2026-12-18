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

## Bit credit from the hard operator

The exact [pair kernel](complete-pairs.md) computes single changes $d_i$
and mixed differences $H_{ij}$ for each output row, with the output
adjoint frozen. For bit $i$ average its marginal in both orders of every
pair with nonzero mixed response on this row. This is the least-squares
fit to those observations. With $J_i=\{j:H_{ij}\ne0\}$ it gives

$$
m_i=d_i+\frac{1}{2|J_i|}\sum_{j\in J_i}H_{ij}.
$$

Use just $d_i$ for an isolated bit. Sum over rows and orient the result by
$1-2\mathbf{1}[z_i>0]$. This uses the real longest-suffix operator.
A limitation is immediate. With one possible key three bits away,
neither a single nor a double flip can retrieve its payload.

## Higher-order competition via conditional expectation

Consider last-symbol retrieval with zero null and fixed signed payloads
$v_s$. Key $s-1$ supplies payload $s$ to query $t$ for $1\le s\le t$.
Under independent fair Q and K bits reveal **one entire bit plane** $i$
of both streams. Conditional on the full query, the agreeing keys match
independently with probability $p=2^{1-b}$. The distribution is independent
of the unrevealed query bits, so the same calculation holds given just the
plane. A disagreeing key cannot match.

For sign $h$, define

$$
P^h_{t,i}=\sum_{s\le t} [k_{s-1,i}=h] v_s
  \prod_{s<r\le t}(1-p[k_{r-1,i}=h]).
$$

Then $pP^{q_{t,i}}_{t,i}$ is the exact conditional mean of the retrieved
payload and minimizes expected squared prediction error given the plane.
The product retains interactions among arbitrarily many competing
candidates, including the suppression of an earlier key by later keys.
Only the bin $h=k_{t-1,i}$ changes on insertion, via

$$
P^h_{t,i}=P^h_{t-1,i}+(v_t-pP^h_{t-1,i}).
$$

Average the conditional means over the $b$ possible planes and divide by
the **unconditional** nonempty probability $\pi_t=1-(1-2^{-b})^t$.
Writing $A_0=0$ and $A_t=1+(1-2^{-b})A_{t-1}$ gives $\pi_t=pA_t/2$ and

$$
M_t=\frac{2}{bA_t}\sum_i P^{q_{t,i}}_{t,i}.
$$

There is no division at $t=0$. The recurrence remains usable for 64-bit
words where evaluating $\pi_t$ by subtraction would round it to zero.

**Relation to the previous moment.** Expand in the sign products
$u_s=q_{t,i}k_{s-1,i}$. Since $[q_{t,i}=k_{s-1,i}]=(1+u_s)/2$, writing
$\rho=2^{-b}$ gives the exact expansion for one plane before normalization

$$
\sum_{s=1}^t \rho (1+u_s)v_s
      \prod_{r=s+1}^t (1-\rho-\rho u_r).
$$

Keeping just the constant and terms linear in $u$ gives precisely the
[earlier one-symbol moment](complete-pairs.md#a-global-signal-for-higher-order-barriers)
after averaging and normalization. The new calculation retains the entire
product at the same asymptotic cost. Cross-plane interactions and longer
suffixes are outside this conditional model. The real pair calculation
still uses every bit and all suffix lengths.

### Reverse calculation

For each plane define the two pre-update innovations
$\eta^h_t=v_t-pP^h_{t-1,i}$. Put $a_t=g_t/(bA_t)$ where $g_t$ is the
output adjoint. The Q score is $(P^+_{t,i}-P^-_{t,i})^\top a_t$.
In reverse time add $a_t$ into the accumulator $B^{q_{t,i}}$.
The K score for position $t-1$ is

$$
(B^+)^\top\eta^+_t-(B^-)^\top\eta^-_t.
$$

The V score is incremented by $2\,\mathrm{emb}_1\odot B^{k_{t-1,i}}$.
Finally multiply the selected accumulator by $1-p$. Each variable occurs
at most once per product term. Consequently these are the exact centered
differences (positive minus negative, divided by two) of the signed
carrier against the frozen adjoint. Tests enumerate completions of the
hidden bits and re-run latest-match retrieval independently.

The [scalar recurrence](winner-horizon.md#a-scalar-identity-for-the-plane-reverse-pass)
reconstructs both innovation contractions with one saved scalar per
time and plane, plus a second scalar for the singular one-bit case.
The additional signal costs $O(Tb^2)$ time and $O(Tb+b)$ space per stream.
Add it to the oriented pair score to form $c$. The equal combination of
the two scores, zero-null surrogate and fair-bit prior are modeling
choices. The optimality of the individual conditional means gives no
optimality guarantee for this combination. The embeddings and readout
receive only their actual hard-forward adjoints.

## One distance per projected bit

Stack Q/K/V into $M=3C$ outputs over $S=BT$ tokens. Append a constant
feature to $x_s$ and bias to $w_i$ when present. For a bit with logit
$z_{si}$, the smallest displacement of the whole affine row reaching
the boundary solves

$$
\min_\delta \|\delta\|_2^2 \quad
\text{subject to}\quad x_s^\top \delta=-z_{si}.
$$

By orthogonal projection its solution is $-z_{si}x_s/\|x_s\|^2$.
The unit normal pointing toward the positive side is
$n_s=x_s/\|x_s\|$. Thus the first relative radius at which the bit is
reachable is $r_{si}=|z_{si}|/(\|w_i\|\|x_s\|)$. A zero row has radius
zero on nonzero inputs. Zero feature vectors give no reachable event.

Each reachable bit contributes its own distance as a threshold. At that
threshold take the mean of all reachable credit-weighted unit normals,
placing each in its output block, with normalization per output channel.
If $e$ denotes an event, $P_e=\{(s,i):r_{si}\le r_e\}$ and $k_e=|P_e|$,
then the block target is

$$
Y_i(e)=\frac{M}{k_e}\sum_{s:(s,i)\in P_e}c_{si} n_s .
$$

This target records individually reachable directions. Different tokens
can require incompatible moves of the same row. The predictor makes no
claim that one displacement realizes the whole set.

**Theorem.** For $N$ reachable events the unique constant prediction
minimizing $R(U)=N^{-1}\sum_e\|U-Y(e)\|_F^2$ is

$$
U^*= M (C_{\rm bit}\odot E)^\top \widehat X,\qquad
E_{si}=\frac{1}{N}\sum_{e:r_e\ge r_{si}}\frac{1}{k_e},
$$

where $\widehat X$ has rows $n_s$ and $C_{\rm bit}$ holds the scores $c$.
For tied projections add the targets in each shared block first.
Indeed, interchanging the two sums gives $U^*=\mathbb E[Y]$, so expanding
the square gives $R(U)-R(U^*)=\|U-U^*\|_F^2$. For an empty set define
the sole observation to be zero.

For the input update consider one token at a time. Remove the bias
component from $w_i$, giving $\bar w_i$. The minimum activation
displacement is $|z_{si}|/\|\bar w_i\|$, with normal
$\bar w_i/\|\bar w_i\|$. Skip constant channels. There is one input
vector per token, so apply the same expectation with a single target
block and no $M$ multiplier. This gives a second matrix multiplication.
The two regressions use different populations, directions and distances.
There is no common elementwise sign derivative or fitted temperature.

## Cost and invariances

One global ordering and one ordering per token replace an ordering per
feature. Scan tied groups from largest to smallest radius. A group
occupying ranks $l+1$ through $k$ contributes $(k-l)/k$ to the running
sum for every member of that group and every smaller event. Divide by
$N$ once. A monotone coarse partition spreads nonnegative binary64 keys.
The exact radius determines ties and order inside each bin. Radix
refinement fixes at least one additional byte per level, with bounded
insertion work on small leaves. All events can occupy the same bin without
changing the linear fixed-word bound. The bucket map has no effect on
the mathematical weighting.

Ordering takes $O(SM)$ work, followed by $O(SMC)$ dense arithmetic and
$O(SM+CM)$ storage. The [complete pair engine](complete-pairs.md) has a
separate cost. Neither the order bound nor the two matrix products imply
a linear bound for arbitrary hard streams.

An orthogonal change of feature basis preserves the distances and rotates
the corresponding votes. Independent positive rescaling of projected
rows leaves the scores unchanged in exact arithmetic. AdamW need not
preserve either property over a training trajectory. Batch partitioning,
finite precision near equal thresholds and splitting loss terms can affect
results. Use a combined loss and one backward call.

The new risk differs from the previous [coordinate-column experiment](https://github.com/xiaoiecc/qkv-rosa-fast-exact-backward/blob/bf0afabf133c05131bd8118e6c5279aa7dec12e0/docs/crossings.md).
Both are local regression problems. A global guarantee on training loss
cannot follow from a local VJP. At binary output $y=0$, $(1-y)^2$ and
$(1-y)^2+2y^2$ have identical values and derivatives, yet a flip to 1
helps one loss and hurts the other.

See [paired results, timings and limitations](plane-results.md).
