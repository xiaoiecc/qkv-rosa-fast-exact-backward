"""Exhaust the fixed-key hard-winner identity in docs/witness.md.

This oracle studies the gap to winner marginalization. No production
training code imports it.
"""
from itertools import product


def common(q, k):
    for i, (a, b) in enumerate(zip(q, k)):
        if a != b:
            return i
    return min(len(q), len(k))


def check(words, t):
    alphabet = range(words)
    rows = list(product(alphabet, repeat=t))
    for k in rows:
        suffixes = [k[:r+1][::-1] for r in range(t)]
        changes = []
        for r, w in enumerate(suffixes):
            length, parent = max(((common(w, suffixes[j]), j)
                                  for j in range(r+1, t)), default=(0, -1))
            if length < len(w):
                changes.append((r, length+1, parent if length else -1))
        for q in rows:
            length, winner = max((common(q, w), r) for r, w in enumerate(suffixes))
            # Use linearly independent payloads, including the null value.
            coeff = [0]*(t+1)
            coeff[-1] = 1
            for r, h, parent in changes:
                if q[:h] == suffixes[r][:h]:
                    coeff[r] += 1
                    coeff[parent] -= 1
            coeff[winner if length else -1] -= 1
            assert not any(coeff), (q, k)
    return len(rows)**2


if __name__ == '__main__':
    print(sum(check(2, t) for t in range(1, 9)) + sum(check(4, t) for t in range(1, 5)))
