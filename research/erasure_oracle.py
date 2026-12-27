"""Exhaustive check of the erasure identity for paired Q/K routes.

This research oracle has no effect on the training engine. For one query,
use equal-length suffixes Q[1..t] and K[0..t-1] with zero-based indices.
Symbols are numbered in Q then K order, physical bits within each symbol.
"""
from collections import defaultdict
from itertools import combinations, product
import random

EMPTY = (0, -1)


def route(length, end):
    return (length, end) if length > 0 else EMPTY


def avoid(r, n, x):
    """Best prefix of r that does not read symbol x."""
    length, end = r
    age = n-1-x if x < n else end-(x-n)
    return route(age, end) if 0 <= age < length else r


def erase_row(routes):
    """All 2n symbol deletions from the given list of prefix lengths in O(n)."""
    n = len(routes)
    last = [-1]*(n+1)
    for h, r in routes:
        last[h] = max(last[h], r)
    for h in range(n-1, 0, -1):
        last[h] = max(last[h], last[h+1])
    length = max(routes)[0]
    out = [route(min(length, a), last[min(length, a)]) for a in reversed(range(n))]
    left = EMPTY
    for s in range(n):
        while length and last[length] < s+length:
            length -= 1
        out.append(max(left, route(length, last[length])))
        left = max(left, routes[s])
    return out


def factor(q, k, b):
    n = len(q)
    exact = []
    one = defaultdict(list)
    joint = defaultdict(lambda: EMPTY)
    for end in range(n):
        errors = []
        for age in range(end+1):
            u, v = n-1-age, end-age
            word = q[u] ^ k[v]
            while word and len(errors) < 3:
                bit = (word & -word).bit_length()-1
                errors.append((age, (u*b+bit, (n+v)*b+bit)))
                word &= word-1
            if len(errors) == 3:
                break
        # Extend every cancellation through the entire original match.
        h = errors[0][0] if errors else end+1
        r = route(h, end)
        exact.append(r)
        for age in range(h):
            for bit in range(b):
                pair = ((n-1-age)*b+bit, (n+end-age)*b+bit)
                joint[pair] = max(joint[pair], r)
        if errors:
            h1 = errors[1][0] if len(errors) > 1 else end+1
            if h1 > h:
                for i in errors[0][1]:
                    one[i].append((h1, end))
        if len(errors) >= 2:
            h2 = errors[2][0] if len(errors) > 2 else end+1
            if h2 > errors[1][0]:
                for i, j in product(errors[0][1], errors[1][1]):
                    pair = min(i, j), max(i, j)
                    joint[pair] = max(joint[pair], (h2, end))

    erased = [erase_row([avoid(r, n, x) for r in exact]) for x in range(2*n)]
    repaired = {i: [max(avoid(r, n, y) for r in targets) for y in range(2*n)]
                for i, targets in one.items()}
    base = max(exact)
    singles = erase_row(exact)
    groups = []
    single = []
    for x in range(2*n):
        inactive = []
        for i in range(x*b, (x+1)*b):
            if i in one:
                groups.append([i])
            else:
                inactive.append(i)
            single.append(max(singles[x], max(one[i])) if i in one else singles[x])
        if inactive:
            groups.append(inactive)

    def generic(i, j):
        x, y = i//b, j//b
        r = erased[x][y]
        if i in repaired:
            r = max(r, repaired[i][y])
        if j in repaired:
            r = max(r, repaired[j][x])
        return r

    return base, single, groups, generic, joint


def contract(factors, score, direction):
    """Q/K mixed product at a frozen row, excluding the physical diagonal."""
    base, single, groups, generic, joint = factors

    def mixed(i, j, r):
        return score(r)-score(single[i])-score(single[j])+score(base)

    sums = [sum(direction[i] for i in group) for group in groups]
    out = [0]*len(direction)
    for group in groups:
        i = group[0]
        row = sum(total*mixed(i, other[0], generic(i, other[0]))
                  for total, other in zip(sums, groups))
        diag = mixed(i, i, generic(i, i))
        for u in group:
            out[u] = row-diag*direction[u]
    for (i, j), r in joint.items():
        old = generic(i, j)
        if r > old:
            diff = score(r)-score(old)
            out[i] += diff*direction[j]
            out[j] += diff*direction[i]
    return out


def check(q, k, b):
    n = len(q)
    stream = list(q)+list(k)
    factors = factor(q, k, b)
    base, single, groups, generic, joint = factors
    direction = [(i*11+4) % 19-9 for i in range(2*n*b)]
    def score(r):
        return (r[1]+2)**2

    def direct(indices):
        changed = stream.copy()
        for bit in indices:
            changed[bit//b] ^= 1 << (bit % b)
        actual = EMPTY
        for end in range(n):
            length = 0
            while length <= end and changed[n-1-length] == changed[n+end-length]:
                length += 1
            if length:
                actual = max(actual, (length, end))
        return actual

    size = 2*n*b
    assert len(groups) <= 4*n
    assert base == direct([]) and single == [direct([i]) for i in range(size)]
    out = [0]*size
    for i, j in combinations(range(size), 2):
        predicted = max(generic(i, j), joint.get((i, j), EMPTY))
        actual = direct((i, j))
        if actual != predicted:
            raise AssertionError((q, k, b, i, j, predicted, actual))
        h = score(actual)-score(single[i])-score(single[j])+score(base)
        out[i] += h*direction[j]
        out[j] += h*direction[i]
    assert contract(factors, score, direction) == out
    return size*(size-1)//2


if __name__ == "__main__":
    total = 0
    for b, n in ((1, 5), (2, 3), (3, 2)):
        for stream in product(range(1 << b), repeat=2*n):
            total += check(stream[:n], stream[n:], b)
    print("Exhaustive Q/K pairs:", total, flush=True)
    gen = random.Random(7341)
    total = 0
    for b in (1, 2, 4, 8, 16, 64):
        for n in (1, 4, 8):
            for mode in range(4):
                q = [gen.getrandbits(b) for _ in range(n)]
                k = [gen.getrandbits(b) for _ in range(n)]
                if mode == 1:
                    k = list(q)
                elif mode == 2:
                    k = [0]*n
                    q = [0]*n
                elif mode == 3:
                    k = list(q)
                    k[-1] ^= 1
                    k[0] ^= 1 << (b-1)
                total += check(q, k, b)
    print("Additional Q/K pairs:", total)
