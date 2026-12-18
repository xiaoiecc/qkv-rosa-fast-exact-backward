#pragma once
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

namespace rosa_differences {

// Order nonnegative, finite binary64 radii. A monotone coarse partition
// spreads ordinary ratio data. Within a bin the original radii determine
// every comparison and tie. No rounding of the objective's thresholds.
template<class Event>
class CrossingOrder {
    std::vector<Event> scratch;
    std::vector<unsigned> bucket;
    std::vector<size_t> cuts;

    static uint64_t key(double x) {
        static_assert(sizeof(double)==sizeof(uint64_t) && std::numeric_limits<double>::is_iec559,
                      "crossings require IEEE binary64");
        uint64_t word;
        std::memcpy(&word,&x,sizeof(word));
        return word;
    }

    // Each level fixes at least one more byte of the radius, even when
    // every event fell in a single coarse bin. Only small leaves use
    // insertion, with a fixed upper bound on work per element.
    static void refine(Event* a,Event* work,size_t n) {
        if(n<=40) {
            for(size_t i=1;i<n;++i) {
                Event x=a[i];
                size_t j=i;
                while(j && a[j-1].radius>x.radius){a[j]=a[j-1];--j;}
                a[j]=x;
            }
            return;
        }
        const uint64_t first=key(a[0].radius);
        uint64_t delta=0;
        for(size_t i=1;i<n;++i)delta|=first^key(a[i].radius);
        if(!delta)return;
        int shift=0;
        while(delta>>8){delta>>=8;shift+=8;}
        auto digit=[&](const Event& x){return (key(x.radius)>>shift)&255;};
        size_t counts[256]={};
        for(size_t i=0;i<n;++i)++counts[digit(a[i])];
        size_t pos=0;
        for(size_t& count:counts){size_t length=count;count=pos;pos+=length;}
        for(size_t i=0;i<n;++i)work[counts[digit(a[i])]++]=a[i];
        std::copy_n(work,n,a);
        pos=0;
        for(size_t end:counts) {
            if(end-pos>1)refine(a+pos,work+pos,end-pos);
            pos=end;
        }
    }

public:
    void order(std::vector<Event>& events) {
        const size_t n=events.size();
        if(n<=20){refine(events.data(),nullptr,n);return;}
        scratch.resize(n);
        bucket.resize(n);
        const unsigned bins=unsigned(std::min<size_t>(4096,n/3+1));
        cuts.assign(bins+1,0);
        for(size_t i=0;i<n;++i) {
            // The result can round to either endpoint. Each operation
            // preserves monotonicity on [0,+inf).
            unsigned k=unsigned(bins*(1.-1./(1.+events[i].radius)));
            bucket[i]=k;
            ++cuts[k];
        }
        size_t pos=0;
        for(size_t& count:cuts){size_t length=count;count=pos;pos+=length;}
        for(size_t i=0;i<n;++i)scratch[cuts[bucket[i]]++]=events[i];
        events.swap(scratch);
        pos=0;
        for(size_t end:cuts) {
            if(end-pos>1)refine(events.data()+pos,scratch.data()+pos,end-pos);
            pos=end;
        }
    }
};
} // namespace rosa_differences
