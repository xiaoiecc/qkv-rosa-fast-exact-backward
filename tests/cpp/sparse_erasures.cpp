// Direct signed mixed products on the last output. No route index, erasure
// formulas, or bindings are used in computing the reference answer.
#include "../../conv_rosa_transformer/csrc/perturbation.h"
#include "../../conv_rosa_transformer/csrc/subquadratic/types.h"
#include <iostream>
#include <random>
#include <stdexcept>

using rosa_differences::Word;
using rosa_subq::Route;
using std::vector;

static uint64_t pairs = 0;

static void check(vector<Word> q, vector<Word> k, int b, std::mt19937_64& rng) {
    int n = int(q.size()), t = n-1, m = n*b;
    vector<double> g(m), empty(b), amplitude(b), p(3*m), d(3*m), hp(3*m), first(3*m);
    vector<uint8_t> v(m);
    vector<int32_t> lengths(n), ends(n, -1);
    for (int j=0; j<b; ++j) {
        g[t*b+j] = int(rng()%7)-3;
        empty[j] = int(rng()%5)-2;
        amplitude[j] = 1+int(rng()%3);
    }
    for (auto& x:v) x = rng()&1;
    for (auto& x:p) x = int(rng()%13)-6;
    auto flip = [&](int i) {
        if (i >= 2*m) v[i-2*m] ^= 1;
        else (i<m?q:k)[(i%m)/b] ^= Word(1)<<(i%b);
    };
    auto route = [&]() {
        Route best;
        for (int r=0; r<t; ++r) {
            int h=0;
            while (h<=r && q[t-h]==k[r-h]) ++h;
            if (h) best=std::max(best, Route{h,r});
        }
        return best;
    };
    auto value = [&](int end) {
        double sum=0.;
        for (int j=0; j<b; ++j)
            sum+=g[t*b+j]*(end<0?empty[j]:(2*v[(end+1)*b+j]-1)*amplitude[j]);
        return sum;
    };
    const Route base=route();
    const double f=value(base.end);
    lengths[t]=base.length;
    ends[t]=base.end;
    uint64_t work[4]{}, single_work[4]{};
    auto run = [&](double* linear, double* product, uint64_t* counts) {
        rosa_differences::Stream(n,b,q.data(),k.data(),v.data(),g.data(),
            empty.data(),amplitude.data(),product?p.data():nullptr,linear,product,counts)
            .run(lengths.data(),ends.data());
    };
    run(d.data(),hp.data(),work);
    run(first.data(),nullptr,single_work);
    vector<double> literal(3*m);
    uint64_t nnz=0;
    for (int i=0; i<3*m; ++i) {
        flip(i);
        const double z=value(route().end)-f;
        if (d[i]!=z || first[i]!=z) throw std::runtime_error("incorrect single edit");
        for (int j=0; j<i; ++j) {
            flip(j);
            const double h=value(route().end)-f-z-d[j];
            flip(j);
            literal[i]+=p[j]*h;
            literal[j]+=p[i]*h;
            nnz+=h!=0.;
            ++pairs;
        }
        flip(i);
    }
    if (nnz!=work[3] || hp!=literal) throw std::runtime_error("incorrect paired edits");
}

int main() {
    std::mt19937_64 rng(824309);
    int streams=0;
    for (auto [b,n]:{std::pair<int,int>{1,8},{2,5},{3,3}}) {
        const int w=b*(n-1);
        for (int code=0; code<(1<<(2*w)); ++code) {
            vector<Word> q(n), k(n);
            for (int r=0; r<n-1; ++r) {
                q[r+1]=(code>>(r*b))&((1<<b)-1);
                k[r]=(code>>(w+r*b))&((1<<b)-1);
            }
            check(q,k,b,rng);
            ++streams;
        }
    }
    for (int b:{1,2,4,7,8,18,31,32,63,64}) {
        const int n=4+100/b;
        vector<Word> q(n), k(n);
        for (int r=0; r<n-1; ++r) {
            k[r]=rng()&rosa_differences::mask(b);
            q[r+1]=k[r];
        }
        q[n-1]^=Word(1)<<(b-1);
        check(q,k,b,rng);
        ++streams;
    }
    std::cout<<"{\"streams\":"<<streams<<",\"physical_pairs\":"<<pairs<<"}\n";
}
