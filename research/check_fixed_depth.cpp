// Independent fixed-depth counterfactual for 31-token copy training.
// Every experiment is on a private copy of Q and K. V is never edited.
#include <algorithm>
#include <cstdint>

extern "C" int check_rows(const uint64_t* q, const uint64_t* k, const uint8_t* v,
                          const double* amplitude, const double* adj, int streams,
                          int groups, int n, int b, int* totals) {
    constexpr int depth = 8;
    if (n > 32 || b < 1 || b > 64 || groups <= 0) return 1;
    for (int s = 0; s < streams; ++s, q += n, k += n) {
        for (int t = 1; t < n; ++t) {
            ++totals[0];
            // Clipping can only matter if two distinct ends can reach
            // depth. Every survivor must be within two mismatching bits.
            int ends[32], count = 0;
            for (int r = depth - 1; r < t; ++r) {
                int dif = 0;
                for (int a = 0; a < depth && dif <= 2; ++a)
                    dif += __builtin_popcountll(q[t-a] ^ k[r-a]);
                if (dif <= 2) ends[count++] = r;
            }
            if (count <= 1) continue;
            ++totals[1];
            uint64_t x[32], y[32];
            std::copy_n(q, n, x);
            std::copy_n(k, n, y);
            auto flip = [&](int bit) {
                const int u = bit / b;
                auto& word = u < t ? x[t-u] : y[u-t];
                word ^= uint64_t(1) << (bit % b);
            };
            bool different = false;
            auto differs = [&](bool score) {
                int best = depth - 1, full = -1, capped = -1;
                for (int i = 0; i < count; ++i) {
                    int r = ends[i], h = 0;
                    while (h <= r && x[t-h] == y[r-h]) ++h;
                    if (h < depth) continue;
                    capped = r;
                    if (h >= best) {
                        best = h;
                        full = r;
                    }
                }
                if (capped == full) return false;
                different = true;
                if (!score) return true;
                double delta = 0;
                for (int j = 0; j < b; ++j) {
                    int dv = int(v[(s*n+full+1)*b+j]) - int(v[(s*n+capped+1)*b+j]);
                    delta += 2. * dv * amplitude[(s%groups)*b+j] * adj[(s*n+t)*b+j];
                }
                return delta > 1e-12 || delta < -1e-12;
            };
            if (differs(false)) {
                ++totals[2];
                continue;
            }
            bool hit = false;
            for (int i = 0; i < 2*t*b && !hit; ++i) {
                flip(i);
                hit = differs(false);
                flip(i);
            }
            if (hit) {
                ++totals[3];
                continue;
            }
            // Baseline and every single endpoint agree here. Any score
            // change under a pair is also a mixed-difference change.
            for (int i = 1; i < 2*t*b && !hit; ++i) {
                flip(i);
                for (int j = 0; j < i && !hit; ++j) {
                    flip(j);
                    hit = differs(true);
                    flip(j);
                }
                flip(i);
            }
            if (different) ++totals[4];
            if (hit) ++totals[5];
        }
    }
    return 0;
}
