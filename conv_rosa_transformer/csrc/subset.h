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

inline void scores(int n, int b, const Word* q, const Word* k, const uint8_t* v,
                   const double* g, const double* empty, const double* amplitude, double* out) {
    const int size = n*b;
    double *dq = out, *dk = out + size, *dv = dk + size;
    std::fill(out, dv + size, 0.);
    if (n < 2) return;

    struct Gate { double weight, cross, self; } gate[65];
    for (int m = 0; m <= b; ++m) {
        double c = (b+1.) / (b*(m+1.));
        double same = c/(m+2), diff = m ? c/m : same;
        gate[m] = {double(b-m)/(b*(m+1.)), .25*(same+diff), .25*(same-diff)};
    }

    std::vector<double> query(size), key(size), value(size), h(size), bias(n), lag(n);
    for (int t = 0; t < n; ++t) for (int j = 0; j < b; ++j) {
        query[t*b+j] = 2*int((q[t]>>j)&1)-1;
        key[t*b+j] = 2*int((k[t]>>j)&1)-1;
        value[t*b+j] = amplitude[j]*(2*int(v[t*b+j])-1);
    }
    // Forward. A lag is updated once per query and has zero left boundary.
    for (int t = 1; t < n; ++t) {
        double y[64], z = 1.;
        std::copy_n(empty, b, y);
        for (int r = 0; r < t; ++r) {
            double w = gate[distance(q[t]^k[r])].weight * (1.+lag[t-r]);
            lag[t-r] = w;
            z += w;
            for (int j = 0; j < b; ++j) y[j] += w*value[(r+1)*b+j];
        }
        double inv = 1./z, dot = 0.;
        for (int j = 0; j < b; ++j) {
            h[t*b+j] = g[t*b+j]*inv;
            dot += h[t*b+j]*y[j];
        }
        bias[t] = -dot*inv;
    }

    // Replay small consecutive bands of lags. This keeps the adjoint and
    // its prefix in linear space without division by vanishing gates.
    constexpr int width = 8;
    struct Cell { double weight; int mismatches; };
    std::vector<Cell> cells(size_t(width)*n);
    for (int first = 1; first < n; first += width) {
        double carry[width] = {};
        for (int t = first; t < n; ++t) {
            Cell* row = cells.data() + size_t(t)*width;
            for (int i = 0; i < std::min(width,t-first+1); ++i) {
                int m = distance(q[t]^k[t-first-i]);
                row[i] = {gate[m].weight*(1.+(t==first+i ? 0. : row[i-width].weight)), m};
            }
        }
        for (int t = n-1; t >= first; --t) {
            const Cell* row = cells.data() + size_t(t)*width;
            const double *a = h.data()+t*b, *x = query.data()+t*b;
            double* dx = dq+t*b;
            for (int i = 0; i < std::min(width,t-first+1); ++i) {
                int r = t-first-i;
                const double *v1 = value.data()+(r+1)*b, *y = key.data()+r*b;
                double *dy = dk+r*b, *dv1 = dv+(r+1)*b;
                double adj = bias[t]+carry[i], w = row[i].weight;
                for (int j = 0; j < b; ++j) {
                    adj += a[j]*v1[j];
                    dv1[j] += w*a[j];
                }
                auto f = gate[row[i].mismatches];
                carry[i] = adj*f.weight;
                double d = adj*(1.+(t==first+i ? 0. : row[i-width].weight));
                double u = d*f.cross, l = d*f.self;
                for (int j = 0; j < b; ++j) {
                    dx[j] += u*y[j]+l*x[j];
                    dy[j] += u*x[j]+l*y[j];
                }
            }
        }
    }
    for (int t = 1; t < n; ++t)
        for (int j = 0; j < b; ++j) dv[t*b+j] *= amplitude[j];
}
} // namespace rosa_subset
