#pragma once
#include <algorithm>
#include <cstdint>
#include <vector>

// A uniform nonempty subset size, independently for EVERY aligned word.
// See docs/subset.md. No radius cutoff, list of proposals or suffix cap.
namespace rosa_subset {
using Word = uint64_t;
inline int distance(Word bits) {
    bits -= (bits >> 1) & UINT64_C(0x5555555555555555);
    bits = (bits & UINT64_C(0x3333333333333333)) + ((bits >> 2) & UINT64_C(0x3333333333333333));
    bits = (bits + (bits >> 4)) & UINT64_C(0x0f0f0f0f0f0f0f0f);
    return int((bits * UINT64_C(0x0101010101010101)) >> 56);
}

// A fixed reduction tree keeps the order of additions independent of the
// SIMD width chosen by the compiler. Both reductions and replay use 32 lanes.
constexpr int width = 32;
#if defined(__GNUC__)
__attribute__((always_inline))
#endif
inline double sum(double (&x)[width]) {
#if defined(__GNUC__) && !defined(__clang__) && __GNUC__ >= 8
#pragma GCC unroll 5
#endif
    for (int half = width/2; half; half /= 2)
        for (int i = 0; i < half; ++i) x[i] += x[i+half];
    return x[0];
}

// Allow GCC to vectorize the same loops for the host without requiring an
// architecture-specific build. The scalar order of each sum is unchanged.
#if defined(__x86_64__) && defined(__GLIBC__) && defined(__GNUC__) && \
    !defined(__clang__) && __GNUC__ >= 10
__attribute__((target_clones("avx512f", "avx2", "default")))
#endif
inline void scores(int n, int b, const Word* q, const Word* k, const uint8_t* v,
                   const double* g, const double* empty, const double* amplitude, double* out) {
    const int size = n*b;
    double *dq = out, *dk = out + size, *dv = dk + size;
    std::fill(out, dv + size, 0.);
    if (n < 2) return;

    // Gate b+1 represents padding, with zero derivatives even when b=1.
    struct Gate { double weight, cross, self; } gate[66] = {};
    for (int m = 0; m <= b; ++m) {
        double c = (b+1.) / (b*(m+1.));
        double same = c/(m+2), diff = m ? c/m : same;
        gate[m] = {double(b-m)/(b*(m+1.)), .25*(same+diff), .25*(same-diff)};
    }

    // Each feature of K, V and their adjoints is contiguous in history
    // order. Pad the left boundary and offset adjacent features in cache.
    const size_t stride = (size_t(n)+width+31)/32*32+8;
    const size_t plane = stride*b;
    std::vector<double> query(size), key(plane), value(plane), h(size), bias(n), prefix(n);
    std::vector<double> key_grad(plane), value_grad(plane), key_self(stride), query_self(n);
    for (int t = 0; t < n; ++t) for (int j = 0; j < b; ++j) {
        const size_t pos = j*stride+width+t;
        query[t*b+j] = 2*int((q[t]>>j)&1)-1;
        key[pos] = 2*int((k[t]>>j)&1)-1;
        value[pos] = amplitude[j]*(2*int(v[t*b+j])-1);
    }

    // Moving right to left preserves the previous row's prefix[r] until use.
    for (int t = 1; t < n; ++t) {
        double z = 1., dot = 0.;
        for (int r = t-1; r >= 0; --r) {
            double w = gate[distance(q[t]^k[r])].weight * (1.+prefix[r]);
            prefix[r+1] = w;
            z += w;
        }
        double inv = 1./z;
        for (int j = 0; j < b; ++j) {
            const double* payload = value.data()+j*stride+width+1;
            double partial[width] = {};
            int r = 0;
            for (; r+width <= t; r += width)
                for (int i = 0; i < width; ++i)
                    partial[i] += prefix[r+i+1]*payload[r+i];
            double y = empty[j]+sum(partial);
            for (; r < t; ++r) y += prefix[r+1]*payload[r];
            h[t*b+j] = g[t*b+j]*inv;
            dot += h[t*b+j]*y;
        }
        bias[t] = -dot*inv;
    }

    // Replay a band of independent lags. Lane i corresponds to history
    // r = t-first+1-width+i. Entry zero stays zero for every band.
    struct Row { double w[width]; uint8_t m[width]; };
    std::vector<Row> cells(n);
    for (int first = 1; first < n; first += width) {
        for (int t = first; t < n; ++t) {
            const int off = t-first+1;
            Row& row = cells[off];
            for (int i = 0; i < width; ++i) {
                int r = off-width+i;
                int m = r < 0 ? b+1 : distance(q[t]^k[r]);
                row.m[i] = uint8_t(m);
                row.w[i] = gate[m].weight*(1.+cells[off-1].w[i]);
            }
        }
        double carry[width] = {};
        for (int t = n-1; t >= first; --t) {
            const int off = t-first+1;
            const Row& row = cells[off];
            const double *a = h.data()+t*b, *x = query.data()+t*b;
            double *dx = dq+t*b;
            double adj[width], cross[width], self[width];
            for (int i = 0; i < width; ++i) adj[i] = bias[t]+carry[i];
            for (int j = 0; j < b; ++j) {
                const double* y = value.data()+j*stride+off+1;
                double* dy = value_grad.data()+j*stride+off+1;
                for (int i = 0; i < width; ++i) {
                    adj[i] += a[j]*y[i];
                    dy[i] += row.w[i]*a[j];
                }
            }
            // The self coefficient multiplies the same vector in all its
            // pairings. Reduce both marginals now, apply once per word below.
            for (int i = 0; i < width; ++i) {
                auto f = gate[row.m[i]];
                carry[i] = adj[i]*f.weight;
                double d = adj[i]*(1.+cells[off-1].w[i]);
                cross[i] = d*f.cross;
                self[i] = d*f.self;
                key_self[off+i] += self[i];
            }
            query_self[t] += sum(self);
            for (int j = 0; j < b; ++j) {
                const double* y = key.data()+j*stride+off;
                double* dy = key_grad.data()+j*stride+off;
                double terms[width];
                for (int i = 0; i < width; ++i) {
                    terms[i] = cross[i]*y[i];
                    dy[i] += cross[i]*x[j];
                }
                dx[j] += sum(terms);
            }
        }
    }
    for (int t = 0; t < n; ++t) for (int j = 0; j < b; ++j) {
        const size_t pos = j*stride+width+t;
        dq[t*b+j] += query_self[t]*query[t*b+j];
        dk[t*b+j] = key_grad[pos]+key_self[width+t]*key[pos];
        dv[t*b+j] = value_grad[pos]*amplitude[j];
    }
}
} // namespace rosa_subset
