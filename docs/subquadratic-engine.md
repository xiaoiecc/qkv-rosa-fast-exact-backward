# The native subquadratic engine

> Historical snapshot. See [joint training](subset.md) and [causal intervals](causal-interval-credit.md) for the current implementation.

[中文](subquadratic-engine.zh-CN.md) · [Main tutorial](../ALGORITHM.md) · [Full proof](subquadratic-proof.md)

This page maps the [earlier subquadratic construction](../ALGORITHM.md) to its code and tests.

The [reference map](algorithm-reference.md) connects its invariants to the C++ files and independent tests. The [training guide](native-training.md) covers first-order credit, diagonal trust and joint bits, exact randomized caching, and explicit approximation. Current complete-backward timings and error measurements are in [the results](subquadratic-results.md).

For fixed packed width, numerical dimension, and joint-pair budget, the complete construction takes $\widetilde O(T^{5/3})$ time and $\widetilde O(T^{4/3})$ space. Route decisions are exact; binary64 aggregation and FFT have their stated floating-point contract. The bound does not imply a universal finite-size speedup.
