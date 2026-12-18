# Factoring a paired route through symbol erasures

[Independent executable check](../research/erasure_oracle.py) · [Production pair kernel](complete-pairs.md)

The production kernel builds at least $1+2bL$ single-edit maps for an
active output with winning length $L$. This [grows during copy training](plane-results.md#why-a-trained-sequence-costs-more).
Here is an exact way to share work across the bits of a symbol. This is
a research result with a separate oracle. The installed layer uses one
kernel throughout. All training measurements use that installed layer.

## The identity

Fix a query with $t$ candidate ends. Write a route as (length, end),
ordered lexicographically, and the empty route as $(0,-1)$. Let $X(i)$
be the physical symbol of a Q or K bit $i$. For end $r$, read the aligned
comparisons from newest to oldest. Let $h_0,h_1,h_2$ be the ages of the
first, second and third mismatching **bits**, counted from zero. Use
$r+1$ for missing mismatches. Several mismatches can have the same age.

For any prefix $P$, let $D_X P$ clip it just before symbol $X$, leaving
it unchanged when it never reads $X$. Empty prefixes are canonicalized.
Use $P_a(r)$ for the prefix of length $h_a$.

* $E_{XY}=\max_r D_XD_Y P_0(r)$ is the best original prefix avoiding
  both symbols. Use $E_X$ for one erasure.
* Put $P_1(r)$ into each first mismatch owner's list $A_i$ if
  $h_1>h_0$. This costs at most two entries per candidate end. Write
  $R_{iY}=\max_{P\in A_i}D_Y P$.
* $J_{ij}$ takes the best of two kinds of records. For $h_2>h_1$,
  offer $P_2(r)$ to the four ways of choosing one physical owner of
  each of the first two mismatches. Also offer $P_0(r)$ to the Q and K
  owners of every already matched bit in that prefix. This second type
  restores an exact comparison by complementing both sides.

A maximum of an empty collection gives the empty route. For distinct bits
$i,j$ in symbols $X,Y$, including two bits of one symbol, the winner is

$$
W_{ij}=\max\{E_{XY},R_{iY},R_{jX},J_{ij}\}.
$$

**Proof.** A valid prefix reading neither symbol is covered by $E$.
One reading only $X$ must compare the changed bit against a previously
different bit. It repairs the only mismatch in the prefix and belongs to
the $R_{iY}$ case. The other orientation is symmetric. A prefix reading
both symbols either changes the same comparison twice, preserving it, or
repairs two distinct mismatches. Both possibilities appear in $J$.
Conversely every offered prefix is valid after the two flips. This also
holds if clipping an offered repair removes the repair itself. The shorter
prefix then avoids both edits. Taking the latest end on equal lengths
proves the formula. The corresponding single winner is
$W_i=\max\{E_X,\max A_i\}$.

## Factored product and worst-case cost

Each physical bit with a nonempty repair list gets a singleton class.
Group all other bits within each symbol. There are at most $2t$ singletons
from repairs and at most $2t$ additional classes. On every class rectangle
the generic route $G_{ij}=\max\{E_{XY},R_{iY},R_{jX}\}$ and both single
routes are constant. For a route score $f$, the generic mixed coefficient
is $f(G_{ij})-f(W_i)-f(W_j)+f(W_0)$ where $W_0$ is the unedited winner.

Sum the direction inside each class, apply this small matrix, broadcast
back to the classes, and subtract the artificial diagonal. For every
distinct joint record beating the generic route, add
$f(J_{ij})-f(G_{ij})$ times the opposite direction to both coordinates.
For uniform nonzero-partner counts use the difference of the two nonzero
indicators, since a record may also cancel a previous response.

All erasures of one length array take linear time. For each positive
length $d$, store the latest end $a_d$ reaching it via suffix maxima.
Erasing a query of age $u$ clips the maximum length to $u$ and uses the
latest end for that clipped length. For key position $s$, the best
survivor either ends before $s$ or reaches some $d$ with $a_d\ge s+d$.
Maintain the left maximum and decrease the pointer to the largest
feasible $d$ as $s$ grows. This handles ties and partially clipped matches.
Apply this scan once per first erasure for $E$. Clipping all first-repair
lists against every symbol costs $O(t^2)$ in total.

The two-repair records number at most $4t$. Restoring aligned bits costs
at most $b\sum_r h_0(r)$. Group duplicate records by physical pair and
retain the largest route. Two stable counting passes on the IDs suffice
for a deterministic implementation. The Python checker uses dictionaries.
For one-word symbols and direct prefix comparisons the resulting
construction and Q/K product need $O(t^2 b)$ time and space, including
the records. For V, each Q/K single change affects at most two payloads,
each with $b$ bits. V/V responses vanish. A direct pass adds $O(tb^2)$
work per row for Q/K–V and computing all possible endpoint scores.
Summing over rows gives a constructive worst-case upper bound
$O(T^3 b+T^2 b^2)$ for the full product with row reuse. The oracle below
checks the Q/K part only.

This bound improves the conservative worst-case bound of the indexed
implementation but pays for dense symbol pairs even on sparse inputs.
The indexed implementation has a much better expectation on independent
uniform streams. Fusing the erasure identity with sparse enumeration is
still open. No training speedup is claimed for this factorization.

## Checks

Run `python research/erasure_oracle.py`. It enumerates all Q/K streams
for $(b,t)$ equal to $(1,5),(2,3),(3,2)$, then checks random, identical,
constant and nearly identical streams through 64 bits. It compares both
route fields and a signed integer mixed product against physical flips.
The two sets contain 586,752 and 2,870,236 unordered bit pairs.

For a size example, generate eight 8-bit words with Python
`random.Random(7341).getrandbits(8)` from a single generator, repeat
the block sixteen times and use it for both Q and K. The last row has
2,096,128 possible unordered Q/K pairs, 256 classes, 32,896 upper-triangle
class entries including the diagonal, and 8,704 distinct exceptional
records. This counts representation entries. It does not measure time,
bytes, or the number of visits made by the sparse production kernel.
