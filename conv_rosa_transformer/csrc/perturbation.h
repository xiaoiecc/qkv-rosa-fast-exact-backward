#pragma once
// Complete first and second finite differences, contracted before leaving
// each output row. Edit IDs in each stream are Q, K, V in that order.
#include "subquadratic/types.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>
#include <cstdint>

namespace rosa_differences {
using rosa_subq::Route;
using Word=uint64_t;

inline int low_bit(Word w) {
#if defined(__GNUC__) || defined(__clang__)
    return __builtin_ctzll(w);
#else
    int i=0;
    while(!(w&1)){w>>=1;++i;}
    return i;
#endif
}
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

// Sparse row map. Only a touched cell needs a reset, even on wide streams.
struct Changes {
    std::vector<Route> routes;
    std::vector<int> keys;
    explicit Changes(int size):routes(size,Route{-1,-1}){}
    void clear() {
        for(int i:keys)routes[i]={-1,-1};
        keys.clear();
    }
    void put(int i,Route candidate) {
        auto& x=routes[i];
        if(x.length<0)keys.push_back(i);
        if(x<candidate)x=candidate;
    }
    bool has(int i)const{return routes[i].length>=0;}
};

struct Difference {
    int age,bit;
};

// The raw product takes arbitrary signed weights. The training functional
// uses positive partner weights, cached on first use only. Its diagonal
// penalty acts on the route change with the original V held fixed.
struct LocalModel {
    const double *q,*k,*v;
    double tau,trust;
    bool symmetric;
};

class Stream {
    const int n,b,m,lanes;
    const Word *q,*k;
    const uint8_t* v;
    const double *g,*empty,*amplitude,*direction;
    double *first,*second;
    std::vector<Word> query,key;
    std::vector<Postings> levels,bands;
    int band_width=0,band_count=0;
    Changes single,conditional;
    std::vector<int> latest,local;
    std::vector<uint64_t> seen;
    uint64_t epoch=0;
    int t=0;
    Route base;
    std::vector<double> cost;
    std::vector<int> cost_stamp;
    const LocalModel* model;
    double penalty=0.;
    std::vector<double> weights;
    std::vector<double> mass,update;
    std::vector<int> touched;
    std::array<int,64> age{};
    // A pair of physical owners may repair several alignments. Keep the
    // longest/latest among them. Only filled slots need clearing at row end.
    struct Rescue {uint64_t code=0;Route route;};
    std::vector<Rescue> rescues;
    std::vector<size_t> occupied;
    void record(uint64_t code,Route route) {
        if(occupied.size()*2>=rescues.size()) {
            std::vector<Rescue> old(std::max<size_t>(64,rescues.size()*2));
            old.swap(rescues);
            occupied.clear();
            for(auto x:old)if(x.code)record(x.code,x.route);
        }
        uint64_t hash=code*UINT64_C(0x9e3779b97f4a7c15);
        size_t s=(hash^(hash>>32))&(rescues.size()-1);
        while(rescues[s].code && rescues[s].code!=code)s=(s+1)&(rescues.size()-1);
        if(!rescues[s].code) {
            occupied.push_back(s);
            rescues[s]={code,route};
        } else if(route>rescues[s].route)rescues[s].route=route;
    }
    uint64_t* stats;

    // Low bits hold the newest symbol. Query and key edits are applied
    // virtually, including an edit beyond the first 64-bit block.
    struct Edit {int qpos=-1,kpos=-1;Word bit=0;};
    Word block(int end,int pos,Word flip,const std::vector<Word>& words)const {
        Word w=words[end];
        if(pos>=0 && pos<=end && end-pos<lanes)w^=flip<<((end-pos)*b);
        return w;
    }
    // Most candidates have another mismatch in the newest packed block.
    // Carry only the unresolved prefix into the older blocks.
    template<int R>
    int differences(int r,Edit edit,Word w,Difference* diff)const {
        Word bits=w^key[r];
        if(edit.kpos>=0 && unsigned(r-edit.kpos)<unsigned(lanes))
            bits^=edit.bit<<((r-edit.kpos)*b);
        if(r+1<lanes)bits&=mask((r+1)*b);
        int found=0,off=0;
        for(;;) {
            while(bits) {
                const int at=low_bit(bits);
                if(found==R)return off+age[at];
                diff[found++]={off+age[at],at-age[at]*b};
                bits&=bits-1;
            }
            off+=lanes;
            if(off>r)break;
            bits=block(t-off,edit.qpos,edit.bit,query)^block(r-off,edit.kpos,edit.bit,key);
            if(r+1-off<lanes)bits&=mask((r+1-off)*b);
        }
        return r+1;
    }
    double delta(int end) {
        if(end==base.end)return 0.;
        if(cost_stamp[end+1]!=t) {
            double result=0.;
            for(int j=0;j<b;++j) {
                double a=end<0?empty[j]:(2*int(v[(end+1)*b+j])-1)*amplitude[j];
                double z=base.end<0?empty[j]:(2*int(v[(base.end+1)*b+j])-1)*amplitude[j];
                result+=g[t*b+j]*(a-z);
                if(model)result+=.5*penalty*(a-z)*(a-z);
            }
            cost_stamp[end+1]=t;cost[end+1]=result;
        }
        return cost[end+1];
    }
    double logit(int i) const {
        return i<m?model->q[i]:(i<2*m?model->k[i-m]:model->v[i-2*m]);
    }
    double weight(int i) {
        double& u=weights[i];
        if(u<0.) {
            const double x=std::abs(logit(i))/model->tau;
            const double e=std::exp(-x);
            u=(e/(1.+e))*std::exp(-b*x);
        }
        return u;
    }
    void add_pair(int i,int j,double value) {
        if(value==0.)return;
        if(model) {
            const double wi=model->symmetric?1.:weight(i);
            const double wj=model->symmetric?1.:weight(j);
            if(!mass[i] && wj)touched.push_back(i);
            if(!mass[j] && wi)touched.push_back(j);
            mass[i]+=wj;
            mass[j]+=wi;
            update[i]+=value*wj;
            update[j]+=value*wi;
            ++stats[3];
            return;
        }
        second[i]+=value*direction[j];
        second[j]+=value*direction[i];
        ++stats[3];
    }
    void value_interactions(int i,int end,int sign) {
        if(end<0)return;
        const int row=(end+1)*b;
        for(int j=0;j<b;++j) {
            double change=-2*sign*(2*int(v[row+j])-1)*amplitude[j]*g[t*b+j];
            add_pair(i,2*m+row+j,change);
        }
    }
    // A repair invisible at both single corners must fix two distinct
    // mismatch bits of an alignment that strictly beats the baseline.
    void rescue(int r,const Difference& x,const Difference& y,int length) {
        Route candidate{length,r};
        if(!(candidate>base))return;
        int left[]={(t-x.age)*b+x.bit,m+(r-x.age)*b+x.bit};
        int right[]={(t-y.age)*b+y.bit,m+(r-y.age)*b+y.bit};
        for(int i:left)if(!single.has(i))for(int j:right)if(!single.has(j)) {
            uint64_t code=(uint64_t(std::min(i,j))<<32)|uint32_t(std::max(i,j));
            record(code,candidate);
        }
    }

    // To beat (L,e), we need L+1 symbols, or L with a more recent end.
    // Only visit lists in this lexicographic upper set. Prefixes are
    // truncated at a machine word, with full comparisons on every hit.
    template<int R, class Visit>
    void neighbors(Route winner,Word word,Visit visit) {
        if(band_width) {
            // R+1 disjoint bands leave at least one untouched.
            for(int i=0;i<band_count;++i)
                for(int r=bands[i].last(word>>(i*band_width));r>=0;r=bands[i].previous(r))
                    if(seen[r]!=epoch)visit(r);
            return;
        }
        const int limit=std::min(t,int(levels.size()));
        auto probe=[&](int h,int stop) {
            const auto& level=levels[h-1];
            auto list=[&](Word w) {
                for(int r=level.last(w);r>stop;r=level.previous(r))visit(r);
            };
            list(word);
            for(int i=0;i<level.width;++i) {
                Word w=word^(Word(1)<<i);
                list(w);
                if constexpr(R==2)for(int j=0;j<i;++j)list(w^(Word(1)<<j));
            }
        };
        if(winner.length>0 && winner.length<limit && winner.end<t-1)
            probe(winner.length,winner.end);
        probe(std::min(limit,winner.length+1),-1);
    }

    // Exact one-edit differential at either the original or a singly edited
    // state. The anchor's current winner is known. A second call only emits
    // differences from that winner, even when it has the same payload as B.
    template<bool Anchored>
    void star(Route winner,Edit edit,Changes& out) {
        if constexpr(!Anchored)edit={};
        ++epoch;++stats[0];
        out.clear();
        const int L=winner.length,e=winner.end,begin=e-L+1;
        const int depth=std::min({int(levels.size()),t,L+1});
        latest.assign(L+1,-1);local.assign(L,-1);
        Route left;
        auto exact=[&](int r,int h) {
            if(h<=0)return;
            if(h>L)throw std::runtime_error("inconsistent causal winner");
            latest[h]=std::max(latest[h],r);
            if(r<begin)left=std::max(left,Route{h,r});
            else if(r<=e)local[r-begin]=std::max(local[r-begin],h);
        };
        const Word w=block(t,edit.qpos,edit.bit,query);
        auto inspect=[&](int r) {
            if(seen[r]==epoch)return;
            seen[r]=epoch;++stats[1];
            Difference diff{r+1,0};
            const int len=differences<1>(r,edit,w,&diff);
            const int a=diff.age;
            exact(r,a);
            if(a>r || len<=a)return;
            Route route{len,r};
            if(a<L || route>winner)out.put((t-a)*b+diff.bit,route);
            const int s=r-a;
            if((s>=begin && s<=e) || route>winner)out.put(m+s*b+diff.bit,route);
        };
        neighbors<1>(winner,w,inspect);
        // A virtual K change can create postings missing from the real index.
        if(edit.kpos>=0)for(int r=edit.kpos;r<std::min(t,edit.kpos+depth);++r)inspect(r);
        // An unreported shorter repair can only defeat a damaged winner.
        // Every such K owner lies in [begin,e]. A Q repair needs just the
        // latest endpoint at the longest feasible edited prefix.
        if(depth>1) {
            for(int r=begin;r<std::min(t,e+depth-1);++r)inspect(r);
            auto unaffected=[&](const Postings& level,int r,int h) {
                while(edit.kpos>=0 && r>=edit.kpos && r-edit.kpos<h)r=level.previous(r);
                return r;
            };
            for(int h=1;h<depth;++h) {
                const auto& level=levels[h-1];
                int r=unaffected(level,level.last(w),h);
                if(r>=0)latest[h]=std::max(latest[h],r);
                // For left survivors the only additional witness we need
                // lies before the start of the winning interval.
                if(r-h>=e)continue;
                while(r>=begin)r=unaffected(level,level.previous(r),h);
                if(r>=0)left=std::max(left,Route{h,r});
            }
            for(int p=0;p<(depth-1)*b;++p) {
                const int a=p/b,id=(t-a)*b+p%b;
                if(out.routes[id].length>=depth ||
                   (out.routes[id].length==L && out.routes[id].end>e))continue;
                const Word target=w^(Word(1)<<p);
                for(int h=depth-1;h>a;--h) {
                    const auto& level=levels[h-1];
                    int r=unaffected(level,level.last(target),h);
                    if(r>=0){out.put(id,{h,r});break;}
                }
            }
        }
        for(int h=L-1;h>=1;--h)latest[h]=std::max(latest[h],latest[h+1]);
        int right=L;
        for(int s=begin;s<=e;++s) {
            const int a=e-s;
            while(right>0 && latest[right]-right<s)--right;
            Route keep=right?std::max(left,Route{right,latest[right]}):left;
            Route clipped=a?Route{a,latest[a]}:Route{};
            for(int j=0;j<b;++j) {
                out.put(m+s*b+j,keep);
                out.put((t-a)*b+j,clipped);
            }
            if(local[s-begin]>0)left=std::max(left,Route{local[s-begin],s});
        }
    }
    void double_rescues() {
        ++epoch;
        neighbors<2>(base,query[t],[&](int r) {
            if(seen[r]==epoch)return;
            seen[r]=epoch;++stats[2];
            Difference d[2]={{r+1,0},{r+1,0}};
            int length=differences<2>(r,{},query[t],d);
            if(d[1].age<length)rescue(r,d[0],d[1],length);
        });
        for(size_t slot:occupied) {
            auto& pair=rescues[slot];
            add_pair(int(pair.code>>32),int(uint32_t(pair.code)),delta(pair.route.end));
            pair.code=0;
        }
        occupied.clear();
    }

    void row() {
        if(model) {
            double norm=0.;
            for(int j=0;j<b;++j)norm+=g[t*b+j]*g[t*b+j];
            penalty=model->trust*std::sqrt(norm);
        }
        const int offset=base.end<0?-1:(base.end+1)*b;
        if(offset>=0)for(int j=0;j<b;++j)
            first[2*m+offset+j]+=-2*(2*int(v[offset+j])-1)*amplitude[j]*g[t*b+j];
        star<false>(base,{},single);
        for(int i:single.keys)first[i]+=delta(single.routes[i].end);
        if(!second)return;
        for(int i:single.keys) {
            const Route target=single.routes[i];
            if(target.end!=base.end) {
                value_interactions(i,target.end,1);
                value_interactions(i,base.end,-1);
            }
            Edit edit;
            if(i<m)edit.qpos=i/b;
            else edit.kpos=(i-m)/b;
            edit.bit=Word(1)<<(i%b);
            star<true>(target,edit,conditional);
            const double a=delta(target.end);
            for(int j:conditional.keys) {
                if(i==j || (j<i && single.has(j)))continue;
                const double c=single.has(j)?delta(single.routes[j].end):0.;
                add_pair(i,j,(delta(conditional.routes[j].end)-a)-c);
            }
            for(int j:single.keys)if(i<j && !conditional.has(j))
                add_pair(i,j,-delta(single.routes[j].end));
        }
        double_rescues();
        for(int i:touched) {
            // Average marginal over the two orders of each active pair.
            second[i]+=model->symmetric ? 0.5*update[i]/mass[i] : update[i]/(1.+mass[i]);
            update[i]=mass[i]=0.;
        }
        touched.clear();
    }
public:
    Stream(int n_,int bits,const Word* q_,const Word* k_,const uint8_t* v_,
           const double* g_,const double* e0,const double* e1,const double* weights,
           double* linear,double* product,uint64_t* counters,const LocalModel* training=nullptr)
        :n(n_),b(bits),m(n*b),lanes(64/b),q(q_),k(k_),v(v_),g(g_),empty(e0),amplitude(e1),
         direction(weights),first(linear),second(product),query(n),key(n),
         single(2*m),conditional(product?2*m:0),seen(n),cost(n+1),cost_stamp(n+1),
         model(training),weights(model && !model->symmetric?3*m:0,-1.),mass(model?3*m:0),update(model?3*m:0),stats(counters) {
        for(int i=0;i<64;++i)age[i]=i/b;
        int depth=1;
        while(depth<lanes && depth*b<31 && (Word(1)<<(depth*b))<uint64_t(n))++depth;
        if(b>=18 && uint64_t(n)<(Word(1)<<std::min(15,b/(second?3:2)))*16) {
            band_count=second?3:2;
            band_width=b/band_count;
            for(int i=0;i<band_count;++i)bands.emplace_back(n,std::min({band_width,15,log_capacity(n)}));
            depth=1;
        }
        int width=log_capacity(n);
        for(int i=1;i<=depth;++i)levels.emplace_back(n,band_width?1:std::min(width,i*b));
        for(int i=0;i<n;++i) {
            query[i]=((i && b<64?query[i-1]<<b:0)|q[i])&mask(lanes*b);
            key[i]=((i && b<64?key[i-1]<<b:0)|k[i])&mask(lanes*b);
        }
    }
    void run(const int32_t* lengths,const int32_t* ends) {
        for(t=1;t<n;++t) {
            for(int i=0;i<int(bands.size());++i)bands[i].insert(key[t-1]>>(i*band_width),t-1);
            if(!band_width)for(int h=1;h<=int(levels.size()) && h<=t;++h)levels[h-1].insert(key[t-1],t-1);
            base={lengths[t],ends[t]};
            if(std::any_of(g+t*b,g+(t+1)*b,[](double x){return x!=0.;}))row();
        }
    }
};
} // namespace rosa_differences
