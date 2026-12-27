#pragma once
#include <algorithm>
#include <cstdint>
#include <vector>

namespace rosa_differences {
using Word=uint64_t;

inline int log_capacity(int n) {
    int w=6;
    while((Word(1)<<w)<uint64_t(n)*2)++w;
    return w;
}
inline Word mask(int width){return width==64?UINT64_MAX:(Word(1)<<width)-1;}

// Keys in each list share their indexed bits. A separate next link per depth
// permits predecessor queries without materializing suffix strings.
class Postings {
    Word mask_;
    std::vector<int> head_,previous_;
public:
    const int width;
    Postings(int n,int bits):mask_(mask(bits)),head_(size_t(mask_)+1,-1),
        previous_(n),width(bits) {}
    void insert(Word w,int r) {
        w&=mask_;
        previous_[r]=head_[w];head_[w]=r;
    }
    int last(Word w)const {return head_[w&mask_];}
    int previous(int r)const{return previous_[r];}
};

// At each short depth h the index stores all hb bits. A prefix with u
// edited query bits can lose at most (2-u)*h later occurrences to K edits.
// Query and key edits at the same comparison may cancel. This explains
// why the exact bucket also uses the minimum one-substitution cutoff.
class PrefixIndex {
    const int b;
    std::vector<Postings> levels,bands;
    int age[64];
    int stride=0;
    std::vector<int> seen;
public:
    PrefixIndex(int n,int bits,int lanes,bool pairs):b(bits),seen(n,-1) {
        for(int i=0;i<64;++i)age[i]=i/b;
        const int parts=pairs?3:2;
        if(b>=18 && uint64_t(n)<(Word(1)<<std::min(15,b/parts))*16) {
            stride=b/parts;
            for(int i=0;i<parts;++i)
                bands.emplace_back(n,std::min({stride,15,log_capacity(n)}));
            return;
        }
        const int width=std::min(log_capacity(n),30);
        for(int h=1;h<=lanes;++h) {
            levels.emplace_back(n,std::min(width,h*b));
            if(h*b>=width)break;
        }
    }
    void insert(int r,Word word) {
        for(int i=0;i<int(bands.size());++i)bands[i].insert(word>>(i*stride),r);
        for(int i=0;i<int(levels.size()) && i<=r;++i)levels[i].insert(word,r);
    }
    // floor[u] certifies a surviving length for at most u Q edits.
    int floor[3]{};
    // A represented prefix can also be used after clipping. Later
    // disjoint occurrences still dominate all its clipped prefixes.
    // Keep one extra witness per possible deletion.
    int disjoint(Word w,int h,int count)const {
        if(stride || h>=int(levels.size()))return -1;
        const auto& d=levels[h-1];
        int r=d.last(w);
        while(r>=0 && --count) {
            int stop=r-h;
            do {r=d.previous(r);}while(r>stop);
        }
        return r;
    }
    int last(Word w,int h)const {
        if(stride || h>=int(levels.size()))return -1;
        return levels[h-1].last(w);
    }
    template<bool Pairs,class F>
    void visit(int t,Word word,int length,int end,F accept) {
        floor[0]=floor[1]=floor[2]=0;
        auto take=[&](int r) {
            if(seen[r]!=t){seen[r]=t;accept(r);}
        };
        if(stride) {
            for(int i=0;i<int(bands.size());++i)
                for(int r=bands[i].last(word>>(i*stride));r>=0;r=bands[i].previous(r))take(r);
            return;
        }
        // With one edit, the only keys needing a shorter repair lie
        // inside the winning substring. Q repairs of a given prefix use
        // only its latest occurrence. At greater priority collect all hits.
        if constexpr(!Pairs) {
            const int depth=std::min({length+1,t,int(levels.size())});
            // A repair with length h < depth must beat the old match
            // clipped at the edited key. A key older than end-h cannot
            // matter, even when the original match spans the whole past.
            const int begin=std::max(end-length+1,end-depth+1);
            const auto& top=levels[depth-1];
            auto all=[&](Word w) {
                for(int r=top.last(w);r>=0;r=top.previous(r))take(r);
            };
            all(word);
            for(int i=0;i<top.width;++i)all(word^(Word(1)<<i));
            if(depth>1) {
                for(int r=begin;r<std::min(t,end+depth-1);++r)take(r);
                for(int h=depth-1;h>0;--h) {
                    const auto& d=levels[h-1];
                    int r=d.last(word);
                    if(r>=0)take(r);
                    if(r-h<end) {
                        while(r>=begin)r=d.previous(r);
                        if(r>=0)take(r);
                    }
                }
                // Only the longest repair for each Q bit matters.
                for(int i=0;i<(depth-1)*b;++i) {
                    const Word target=word^(Word(1)<<i);
                    for(int h=depth-1;h>age[i];--h) {
                        const auto& d=levels[h-1];
                        int r=d.last(target);
                        if(r<0)continue;
                        take(r);
                        if(h==length && r>end) {
                            for(r=d.previous(r);r>end;r=d.previous(r))take(r);
                        }
                        break;
                    }
                }
            }
            return;
        }
        // At depth h, disjoint witnesses certify that a query with at
        // most u flips still has a length-h match after 2-u key flips.
        // All masks at a short level are complete words.
        const int short_limit=std::min(t,int(levels.size())-1);
        constexpr int edits=2;
        for(int h=short_limit;h>0;--h) {
            const auto& d=levels[h-1];
            auto safe=[&](Word w,int count){return disjoint(w,h,count)>=0;};
            if(!floor[0] && !safe(word,edits+1))continue;
            if(!floor[0])floor[0]=h;
            bool ok=true;
            if(!floor[1]) {
                for(int i=0;i<d.width && ok;++i)ok=safe(word^(Word(1)<<i),edits);
                if(!ok)continue;
                floor[1]=h;
            }
            for(int i=1;i<d.width && ok;++i)for(int j=0;j<i;++j)
                if(d.last(word^(Word(1)<<i)^(Word(1)<<j))<0){ok=false;break;}
            if(!ok)continue;
            floor[2]=h;
            break;
        }
        // The deepest posting key can be partial. Every hit is checked
        // against the actual packed streams, including their older words.
        if(t>=int(levels.size())) {
            const Postings& d=levels.back();
            auto all=[&](Word w) {
                for(int r=d.last(w);r>=0;r=d.previous(r))take(r);
            };
            all(word);
            for(int i=0;i<d.width;++i) {
                Word u=word^(Word(1)<<i);
                all(u);
                for(int j=0;j<i;++j)all(u^(Word(1)<<j));
            }
        }
        for(int h=short_limit;h>=std::max(1,floor[edits]);--h) {
            const auto& d=levels[h-1];
            auto chain=[&](int r,int stop) {
                while(r>stop){take(r);r=d.previous(r);}
            };
            auto older=[&](int r) {
                if(r<0)return -1;
                const int before=r-h;
                do{r=d.previous(r);}while(r>before);
                return r;
            };
            const int orig=d.last(word),second=older(orig);
            int cutoff=older(second),one[64];
            for(int i=0;i<d.width;++i) {
                const Word u=word^(Word(1)<<i);
                const int a=age[i];
                int r=one[i]=d.last(u);
                // A single mismatch can be repaired on Q or K. In
                // either case a later disjoint witness is immune to the
                // remaining key edit. Extra Q edits only clip lengths.
                int stop=older(r);
                if(h>=floor[edits-1])stop=std::min(stop,second-h+a+1);
                chain(r,std::max(-1,stop-1));
                if(h>=floor[1])cutoff=std::min(cutoff,r-h+a+1);
                for(int j=0;j<i;++j) {
                    const int y=d.last(u^(Word(1)<<j));
                    if(y<0)continue;
                    take(y);
                    if(h<floor[1])continue;
                    // QQ uses only the last occurrence. For QK or
                    // KK the remaining altered key must hit every
                    // more recent witness.
                    int bound=std::min(r+age[j],one[j]+a);
                    if(h>=floor[0])bound=std::min(bound,orig+age[j]);
                    chain(d.previous(y),std::max(-1,bound-h));
                }
            }
            chain(orig,std::max(-1,cutoff-1));
        }
    }
};

} // namespace rosa_differences
