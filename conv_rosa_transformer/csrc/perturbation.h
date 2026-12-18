#pragma once
// Complete first and second finite differences, contracted before leaving
// each output row. Edit IDs in each stream are Q, K, V in that order.
#include "paired_index.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <vector>
#include <cstdint>
#include <cstring>

namespace rosa_differences {
// A missing partner is (0,-1), a queued partner is (-1,-1).
// The signed priority also orders the latter below all valid offers.
struct Route {
    int end=-1,length=0;
    Route()=default;
    Route(int l,int e):end(e),length(l){}
    int64_t rank()const{return int64_t(length)*(int64_t(1)<<32)+uint32_t(end+1);}
    bool operator<(Route q)const{return rank()<q.rank();}
    bool operator>(Route q)const{return rank()>q.rank();}
    bool operator==(Route q)const{return length==q.length && end==q.end;}
    bool operator!=(Route q)const{return !(*this==q);}
};

inline int low_bit(Word w) {
#if defined(__GNUC__) || defined(__clang__)
    return __builtin_ctzll(w);
#else
    int i=0;
    while(!(w&1)){w>>=1;++i;}
    return i;
#endif
}
struct Difference {int age,bit;};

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
    const uint8_t* v;
    const double *g,*empty,*amplitude,*direction;
    double *first,*second;
    std::vector<Word> query,key;
    PrefixIndex index;
    int t=0;
    Route base;
    int horizon,upper;
    // Absolute query positions of the newest mismatch bits on a diagonal.
    // Position zero cannot be aligned to any causal key.
    struct Tail {
        int last=0;
        struct {int pos,bit;} diff[3]{};
    };
    std::vector<Tail> tail;
    struct Evidence {
        int end,limit;
        Difference diff[2];
    };
    Evidence farthest;
    int runner;
    const LocalModel* model;
    double penalty=0.;
    std::vector<double> cost,weights,mass,update;
    std::vector<int> cost_stamp,touched;
    std::array<int,64> age{};
    uint64_t* stats;

    // Convert physical bit IDs back to symbols without division. With
    // b <= 64 and IDs below 2^31 the reciprocal error is < 1/b.
    uint64_t reciprocal;
    int shift;
    int symbol_of(int i)const {return int((uint64_t(i)*reciprocal)>>shift);}

    // The physical symbol at Q[s] is s, and K[s] is n+s. A repair list
    // holds endpoints at which the bit repairs the first mismatch.
    struct Repair {Route r;int next;};
    struct Joint {int i,j;Route r;};
    struct Group {
        int x,id,repair;
        Word bits;
        Route win;
        int count;
        double weight=0.,sum=0.,mass=0.,score=0.;
        Route top{};
    };
    // exact and aligned separate deletion witnesses from cancellations.
    // deleted is the unedited erasure map, keep the current anchor's map.
    std::vector<Route> exact,aligned,deleted,keep,joint_route;
    std::vector<Repair> repairs;
    std::vector<int> head,symbols,stamp,lengths,length_stamp,latest,local;
    std::vector<Word> split;
    std::vector<Group> groups;
    std::vector<int> critical,weak_repairs;
    std::vector<Word> used;
    std::vector<Joint> joint;
    std::vector<int> next,links;

    void include(int x) {
        if(stamp[x]==t)return;
        stamp[x]=t;
        split[x]=0;
        deleted[x]=base;
        symbols.push_back(x);
    }
    void separate(int i) {
        const int x=symbol_of(i);
        include(x);
        split[x]|=Word(1)<<(i%b);
    }
    // When the requested output is only d, no subsequent deletion
    // can affect a repair. Store just its best endpoint and owner.
    void maximum(int i,Route r) {
        if(head[i]<0) {
            head[i]=int(repairs.size());
            repairs.push_back({r,i});
        } else {
            auto& best=repairs[head[i]].r;
            best=std::max(best,r);
        }
    }
    void repair(int i,Route r) {
        if(head[i]<0)separate(i);
        // Keep the maximum at the head. Untouched physical bits
        // require no per-bit Route allocation.
        if(head[i]>=0 && repairs[head[i]].r>r)std::swap(r,repairs[head[i]].r);
        repairs.push_back({r,head[i]});
        head[i]=int(repairs.size())-1;
    }

    // Advance this diagonal only on a request beyond the first word.
    template<int Budget>
    void extend(int shift,Difference* out,int count) {
        if(tail.empty())tail.resize(n);
        Tail& saved=tail[shift];
        int stop=std::max(shift-1,saved.last);
        Tail fresh;
        int u=fresh.last=t-lanes;
        int got=0;
        while(u>stop && got<=Budget) {
            Word w=query[u]^key[u-shift];
            if(u-stop<lanes)w&=mask((u-stop)*b);
            while(w && got<=Budget) {
                const int j=low_bit(w);
                fresh.diff[got++]={u-age[j],j-age[j]*b};
                w&=w-1;
            }
            u-=lanes;
        }
        for(int j=0;got<=Budget && saved.diff[j].pos;++j)
            fresh.diff[got++]=saved.diff[j];
        saved=fresh;
        for(int j=0;count<=Budget && j<got;++j)
            out[count++]={t-fresh.diff[j].pos,fresh.diff[j].bit};
    }

    template<bool Pairs>
    Evidence observe(int r) {
        constexpr int budget=Pairs?2:1;
        Word w=query[t]^key[r];
        const Word one=w&(w-1),two=one&(one-1);
        if(Pairs?two:one) {
            const int l=std::min(r+1,age[low_bit(Pairs?two:one)]);
            int p=low_bit(w),q=low_bit(one);
            return {r,l,{{age[p],p-age[p]*b},{age[q],q-age[q]*b}}};
        }
        return older<budget>(r,w);
    }
    template<int budget>
    Evidence older(int r,Word w) {
        Difference d[3]={{r+1,0},{r+1,0},{r+1,0}};
        int count=0;
        while(w) {
            int p=low_bit(w);
            d[count++]={age[p],p-age[p]*b};
            w&=w-1;
        }
        if(r+1>lanes)extend<budget>(t-r,d,count);
        return {r,d[budget].age,{d[0],d[1]}};
    }

    template<bool Pairs>
    void record(const Evidence& f,int cap) {
        const int r=f.end,limit=std::min(cap,f.limit);
        const auto* d=f.diff;

        upper=std::max(upper,limit);
        // The (budget+1)-st mismatch bounds how far this rival can
        // ever reach. A later rival also wins ties.
        if(r!=base.end)horizon=std::max(horizon,limit+(r>base.end));
        const int h=std::min(d[0].age,limit);
        if(h && (!Pairs || h>=index.floor[2])) {
            if(!Pairs || r>=index.disjoint(query[t],h,3))exact.push_back({h,r});
            // A simultaneous Q/K complement can restore a match
            // which is too old for ordinary erasures. Preserve it
            // separately, even when its key is outside the winner.
            if constexpr(Pairs)if(h>=index.floor[1]) {
                lengths[r]=h;length_stamp[r]=t;
                aligned.push_back({h,r});
            }
        }
        if(h>=limit)return;
        const int qi=(t-h)*b+d[0].bit,ki=(n+r-h)*b+d[0].bit;
        const int h1=std::min(d[1].age,limit);
        if constexpr(!Pairs) {
            if(h1>h) {
                const Route r1{h1,r};
                if(h<base.length || r1>base)maximum(qi,r1);
                if(inside(base,n+r-h) || r1>base)maximum(ki,r1);
            }
            return;
        }
        if(h1>h) {
            if(h1>=index.floor[2] &&
               (h>=lanes || r>=index.disjoint(query[t]^(Word(1)<<(h*b+d[0].bit)),h1,2)))
                repair(qi,{h1,r});
            if(h1>=index.floor[1] &&
               r-h+h1>index.disjoint(query[t],h1,2))repair(ki,{h1,r});
        }
        if(limit<=h1 || limit<index.floor[2])return;
        // The four ways of assigning two mismatch bits. For a mixed
        // repair, the changed key must touch every later witness. The
        // latest untouched query word needs a single lookup per mask.
        const Route candidate{limit,r};
        const int qj=(t-h1)*b+d[1].bit,kj=(n+r-h1)*b+d[1].bit;
        auto put=[&](int i,int j) {
            joint.push_back({std::min(i,j),std::max(i,j),candidate});
        };
        if(index.last(key[r],limit)<=r)put(qi,qj);
        if(limit<index.floor[1])return;
        if(limit>lanes || index.last(query[t]^(Word(1)<<(h*b+d[0].bit)),limit)<r-h1+limit)
            put(qi,kj);
        if(limit>lanes || index.last(query[t]^(Word(1)<<(h1*b+d[1].bit)),limit)<r-h+limit)
            put(ki,qj);
        if(limit>=index.floor[0] && (candidate>base || inside(base,n+r-h) || inside(base,n+r-h1))
                && index.last(query[t],limit)<r-h+limit)put(ki,kj);
    }

    int offset(Route r,int x)const {return x<n?t-x:r.end-(x-n);}
    bool inside(Route r,int x)const {return unsigned(offset(r,x))<unsigned(r.length);}
    Route clip(Route r,int x)const {
        const int a=offset(r,x);
        return unsigned(a)<unsigned(r.length)?(a?Route{a,r.end}:Route{}):r;
    }

    // Compute every symbol erasure of one prefix family. For unedited
    // matching use all exact prefixes. For bit i, clip at its symbol and
    // add back only prefixes repaired by i. Outside the winner an erasure
    // leaves the winner available and no entry needs to be written.
    template<bool Edited>
    void erase(Route win,int x,int list,std::vector<Route>& out) {
        ++stats[0];
        const int L=win.length,e=win.end,begin=e-L+1;
        if(!L)return;
        latest.assign(L+1,-1);
        local.assign(L,-1);
        Route left;
        auto put=[&](Route r) {
            if(!r.length)return;
            latest[r.length]=std::max(latest[r.length],r.end);
            if(r.end<begin)left=std::max(left,r);
            else if(r.end<=e)local[r.end-begin]=std::max(local[r.end-begin],r.length);
        };
        for(Route r:exact)put(Edited?clip(r,x):r);
        for(int p=list;p>=0;p=repairs[p].next)put(repairs[p].r);
        for(int h=L-1;h>=1;--h)latest[h]=std::max(latest[h],latest[h+1]);
        int right=L;
        for(int s=begin;s<=e;++s) {
            int a=e-s;
            while(right && latest[right]-right<s)--right;
            out[n+s]=right?std::max(left,Route{right,latest[right]}):left;
            out[t-a]=a?Route{a,latest[a]}:Route{};
            if(local[s-begin]>0)left=std::max(left,Route{local[s-begin],s});
        }
    }
    Route single(int i)const {
        const Route r=deleted[symbol_of(i)];
        return head[i]<0?r:std::max(r,repairs[head[i]].r);
    }
    double delta(int end) {
        if(end==base.end)return 0.;
        return cost_stamp[end+1]==t?cost[end+1]:fill(end);
    }
    double fill(int end) {
        double result=0.;
        for(int j=0;j<b;++j) {
            double a=end<0?empty[j]:(2*int(v[(end+1)*b+j])-1)*amplitude[j];
            double z=base.end<0?empty[j]:(2*int(v[(base.end+1)*b+j])-1)*amplitude[j];
            result+=g[t*b+j]*(a-z);
            if(model)result+=.5*penalty*(a-z)*(a-z);
        }
        cost_stamp[end+1]=t;
        return cost[end+1]=result;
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
    bool uniform()const {return model && model->symmetric;}
    double partner(int i) {
        if(!model)return direction[i];
        return uniform()?1.:weight(i);
    }
    template<class F>
    void members(const Group& a,F f)const {
        for(Word bits=a.bits;bits;bits&=bits-1)f(a.x*b+low_bit(bits));
    }
    Group group(int x,Word bits,Route win) {
        int id=x*b+low_bit(bits);
        Group a{x,id,head[id],bits,win,0};
        if(!(bits&(bits-1))) {a.count=1;a.weight=partner(id);}
        else members(a,[&](int i){++a.count;a.weight+=partner(i);});
        return a;
    }
    void make_group(int x,Word bits) {
        Group a=group(x,bits,single(x*b+low_bit(bits)));
        a.score=delta(a.win.end);
        if(a.repair>=0)a.top=repairs[a.repair].r;
        int j=int(groups.size());
        critical.push_back(j);
        groups.push_back(a);
    }

    // Accumulate the total and the mass of *nonzero* interactions. No
    // subtraction of large generic masses when an exception vanishes.
    void add(int i,double amount,double w) {
        if(!model){second[i]+=amount;return;}
        if(!mass[i] && w)touched.push_back(i);
        mass[i]+=w;
        update[i]+=amount;
    }
    void payload(Group& a,int end,int sign) {
        if(end<0)return;
        const int row=(end+1)*b;
        for(int j=0;j<b;++j) {
            double h=-2*sign*(2*int(v[row+j])-1)*amplitude[j]*g[t*b+j];
            if(!h)continue;
            const int i=2*m+row+j;
            double w=partner(i);
            add(i,h*a.weight,a.weight);
            a.sum+=h*w;a.mass+=w;stats[3]+=a.count;
        }
    }

    // Every change away from the unedited address removes the same
    // V row. Pool the source weights and emit that row once.
    Group source{};
    void transfer(Group& a, int end) {
        payload(a,end,1);
        if(base.end<0)return;
        if(!source.count) {
            const int row=(base.end+1)*b;
            for(int j=0;j<b;++j) {
                double h=2.*(2*int(v[row+j])-1)*amplitude[j]*g[t*b+j];
                if(!h)continue;
                double w=partner(2*m+row+j);
                source.sum+=h*w;source.mass+=w;
            }
        }
        source.count+=a.count;
        source.weight+=a.weight;
        a.sum+=source.sum;
        a.mass+=source.mass;
    }
    // One rectangle with a possible different value on equal bit numbers.
    // The latter covers the physical diagonal and simultaneous flips of
    // both sides of the same exact comparison.
    void rectangle(Group& a,Group& c,double h,double diag) {
        if(!h && !diag)return;
        if(a.count==1 && c.count==1) {
            if(a.bits==c.bits)h=diag;
            if(h) {
                a.sum+=h*c.weight;a.mass+=c.weight;
                c.sum+=h*a.weight;c.mass+=a.weight;
                ++stats[3];
            }
            return;
        }
        many(a,c,h,diag);
    }
    void many(Group& a,Group& c,double h,double diag) {
        const bool self=&a==&c;
        Word common=h==diag?0:a.bits&c.bits;
        int matches=0;
        if(common && uniform() && a.bits==c.bits) {
            matches=a.count;
            double sum=h*(matches-1)+diag;
            int count=(h!=0.)*(matches-1)+(diag!=0.);
            a.sum+=sum;a.mass+=count;
            if(!self){c.sum+=sum;c.mass+=count;}
        } else if(common) {
            for(Word u=common;u;u&=u-1)++matches;
            auto side=[&](Group& x,Group& y) {
                members(x,[&](int i) {
                    const int p=i-x.x*b;
                    bool same=common&(Word(1)<<p);
                    double w=same?partner(y.x*b+p):0.;
                    double rest=y.weight-w;
                    // At most one weight can exceed the sum of all
                    // its peers. Sum those peers directly in that case.
                    if(same && model && y.count>1 && w>rest) {
                        rest=0.;
                        members(y,[&](int j){if(j!=y.x*b+p)rest+=partner(j);});
                    }
                    add(i,h*rest+diag*w,(h?rest:0.)+(diag?w:0.));
                });
            };
            side(a,c);
            if(!self)side(c,a);
        } else {
            if(!h)return;
            a.sum+=h*c.weight;a.mass+=c.weight;
            c.sum+=h*a.weight;c.mass+=a.weight;
        }
        const int count=(h!=0.)*(a.count*c.count-matches)+(diag!=0.)*matches;
        stats[3]+=self?count/2:count;
    }

    // Two repaired mismatches can have multiple explanations. Give the
    // pair to its critical bit, breaking ties by ID. Only the maximum
    // route matters. Pairs with neither single changed go directly to
    // the sparse product rather than enlarging the group matrix.
    std::vector<int> external,partners;
    void link_pairs() {
        next.resize(joint.size());
        for(int p=0;p<int(joint.size());++p) {
            auto& v=joint[p];
            auto active=[&](int i) {
                return inside(base,symbol_of(i)) || (head[i]>=0 && repairs[head[i]].r>base);
            };
            bool a=active(v.i),c=active(v.j);
            if(!a && !c) {
                if(!(v.r>base))continue;
                if(links[v.i]<0)external.push_back(v.i);
            } else {
                if(!a)std::swap(v.i,v.j);
                separate(v.i);
                if(a && c)separate(v.j);
            }
            next[p]=links[v.i];
            links[v.i]=p;
        }
    }
    void load(int i) {
        if(links.empty())return;
        for(int p=links[i];p>=0;p=next[p]) {
            const auto& v=joint[p];
            Route& r=joint_route[v.j];
            if(!r.length)partners.push_back(v.j);
            r=std::max(r,v.r);
        }
        links[i]=-1;
    }
    void clear_pairs() {
        for(int j:partners)joint_route[j]={};
        partners.clear();
    }
    void emit_external() {
        for(int i:external) {
            load(i);
            for(int j:partners) {
                double h=delta(joint_route[j].end);
                if(!h)continue;
                double a=partner(i),c=partner(j);
                add(i,h*c,c);add(j,h*a,a);
                ++stats[3];
            }
            clear_pairs();
        }
        external.clear();
    }

    Route cancellation(int x,int y)const {
        if(x>=n)std::swap(x,y);
        if(x>=n || y<n)return {};
        const int a=t-x;
        const int r=y-n+a;
        if(r<t && length_stamp[r]==t && lengths[r]>a)return {lengths[r],r};
        return {};
    }

    // Mark a physical exception without assigning a positive match
    // length. Zero is reserved for not yet queued.
    void queue(int j) {
        if(!joint_route[j].length) {
            partners.push_back(j);
            joint_route[j]={-1,-1};
        }
    }

    // A QK/V interaction needs the actual single-flip address, even
    // when two addresses currently carry identical values. Contract it
    // before identifying those values for the remaining route pairs.
    bool separate_payload=false;
    void route_payload(int x,Word bits) {
        if(!bits)return;
        Route w=single(x*b+low_bit(bits));
        if(w.end==base.end)return;
        Group a=group(x,bits,w);
        transfer(a,w.end);
        if(a.mass || a.sum)members(a,[&](int j){add(j,a.sum,a.mass);});
    }
    int depth_bound=0;
    void reduce_payload() {
        separate_payload=false;
        depth_bound=upper;
        if(upper<=1 || (upper==2 && base.length==2))return;
        // The leading payload can be introduced by a repair. Track
        // the best reach of any OTHER payload in one pass.
        int high=base.length,leader=base.end,other=0;
        auto check=[&](Route r) {
            if(r.length<=other)return;
            if(r.end==leader){high=std::max(high,r.length);return;}
            if(leader<0) {leader=r.end;high=r.length;return;}
            if(std::memcmp(v+(leader+1)*b,v+(r.end+1)*b,b)==0){
                high=std::max(high,r.length);
            } else if(r.length>high) {
                other=high;
                leader=r.end;
                high=r.length;
            } else other=r.length;
        };
        int target=upper-1-(base.length==upper);
        for(auto r:aligned){check(r);if(other>=target)return;}
        for(auto r:exact){check(r);if(other>=target)return;}
        for(const auto& e:repairs){check(e.r);if(other>=target)return;}
        for(const auto& e:joint){check(e.r);if(other>=target)return;}
        const int d=other+1;
        int bound=d+(base.length>d);
        depth_bound=std::min(high,bound);
        if(high<=bound)return;
        for(int x:symbols) {
            Word bits=split[x];
            for(Word u=bits;u;u&=u-1)route_payload(x,u&-u);
            if(inside(base,x))route_payload(x,mask(b)^bits);
        }
        separate_payload=true;
        base.length=std::min(base.length,bound);
        auto limit=[&](Route& r) {r.length=std::min(r.length,d+(base.length>d && r.end==base.end));};
        // Shortening can create a recency tie in a repair list.
        // Restore the maximum at its head and rebuild single deletions.
        for(auto& r:exact)limit(r);
        for(auto& r:aligned) {limit(r);lengths[r.end]=r.length;}
        for(auto& e:joint)limit(e.r);
        for(auto& e:repairs)limit(e.r);
        for(int x:symbols) {
            deleted[x]=base;
            for(Word u=split[x];u;u&=u-1) {
                int j=head[x*b+low_bit(u)];
                if(j<0)continue;
                for(int i=repairs[j].next;i>=0;i=repairs[i].next)
                    if(repairs[i].r>repairs[j].r)std::swap(repairs[i].r,repairs[j].r);
            }
        }
        erase<false>(base,-1,-1,deleted);
    }
    // At any one length, three later disjoint intervals cannot all
    // be erased by two key edits. Query edits shorten them uniformly.
    // This removes long lists that became redundant after value clipping.
    void shorten_exact() {
        if(int(exact.size())<=2*depth_bound+1)return;
        latest.assign(depth_bound+1,-1);
        for(auto r:exact)latest[r.length]=std::max(latest[r.length],r.end);
        for(int i=1;i<=2;++i) {
            local.assign(depth_bound+1,-1);
            for(auto r:exact)if(r.end<=latest[r.length]-r.length)
                local[r.length]=std::max(local[r.length],r.end);
            latest.swap(local);
        }
        exact.erase(std::remove_if(exact.begin(),exact.end(),
            [&](Route r){return r.end<latest[r.length];}),exact.end());
    }
    // Physical order puts all Q groups first. Keep this ordering linear
    // even when there are many critical keys. The direct table costs at
    // most the comparison budget on dense rows.
    std::vector<int> by_bit;
    void order() {
        const int size=int(critical.size());
        if(size<2)return;
        if(size<=64 || int64_t(size)*log_capacity(size)<int64_t(2*t+1)*b) {
            std::sort(critical.begin(),critical.end(),[&](int i,int j){return groups[i].id<groups[j].id;});
            return;
        }
        by_bit.assign((2*t+1)*b,-1);
        for(int j:critical) {
            const int id=groups[j].id;
            by_bit[id<m?id:id-m+(t+1)*b]=j;
        }
        int pos=0;
        for(int j:by_bit)if(j>=0)critical[pos++]=j;
    }

    struct Bin {
        double weight=0.,sum=0.,mass=0.;
        int count=0;
        void append(const Group& a) {
            weight+=a.weight;
            if(a.score) {
                sum-=a.score*a.weight;
                mass+=a.weight;
                count+=a.count;
            }
        }
    };
    std::vector<Bin> bins;
    int key_start,window;
    void distant() {
        // Distant key groups cannot occur in the same length-bounded
        // prefix. At least one lives outside the unedited winner and is
        // a promotion. The pair therefore reads the stronger single.
        // H is minus the weaker score. For equal promotion lengths the
        // key farther right has the later winning end.
        const int size=int(critical.size());
        key_start=size;
        // Every retained route uses at most depth_bound adjacent
        // symbols. At most b critical groups share a symbol.
        window=std::max(1,depth_bound*b);
        if(size<=window || groups[critical[size-window-1]].x<n)return;
        key_start=0;
        while(groups[critical[key_start]].x<n)++key_start;
        auto len=[&](const Group& a){return a.win>base?a.win.length:0;};
        for(int step:{1,-1}) {
            bins.assign(depth_bound+1,{});
            int lo=step==1?key_start:size-1;
            int hi=step==1?size:key_start-1;
            for(int j=lo+step*window;j!=hi;j+=step) {
                Group& a=groups[critical[j]];
                const Group& c=groups[critical[j-step*window]];
                bins[len(c)].append(c);
                const int cut=len(a)+(step==1);
                for(int h=0;h<cut;++h) {
                    a.sum+=bins[h].sum;
                    a.mass+=bins[h].mass;
                    stats[3]+=uint64_t(a.count)*bins[h].count;
                }
                if(a.score)for(int h=cut;h<=depth_bound;++h) {
                    a.sum-=a.score*bins[h].weight;
                    a.mass+=bins[h].weight;
                }
            }
        }
    }
    void contract(Group& a,int offset) {
        Route win=a.win;
        if(!separate_payload && win.end!=base.end) {
            transfer(a,win.end);
        }
        const double u=a.score;
        erase<true>(win,a.x,a.repair,keep);
        load(a.id);
        // Critical pairs are contracted once. Outside that square only
        // a destroyed winner, repair or cancellation can change the row.

        auto apply=[&](Group& c) {
            Route r=inside(win,c.x)?keep[c.x]:win;
            if(c.top>r) {
                if(!inside(c.top,a.x))r=c.top;
                else for(int p=c.repair;p>=0;p=repairs[p].next)
                    r=std::max(r,clip(repairs[p].r,a.x));
            }
            r=std::max(r,joint_route[c.id]);
            if(a.count==1 && c.count==1) {
                if(a.bits==c.bits)r=std::max(r,cancellation(a.x,c.x));
                double h=(delta(r.end)-u)-c.score;
                if(h) {
                    a.sum+=h*c.weight;a.mass+=c.weight;
                    c.sum+=h*a.weight;c.mass+=a.weight;
                    ++stats[3];
                }
                return;
            }
            const double z=c.score;
            const double h=(delta(r.end)-u)-z;
            double diag=h;
            if(&a==&c)diag=0.;
            else if(a.bits&c.bits) {
                Route m=cancellation(a.x,c.x);
                if(m>r)diag=(delta(m.end)-u)-z;
            }
            rectangle(a,c,h,diag);
        };
        const int stop=offset<key_start?int(critical.size()):
            offset+std::min(window,int(critical.size())-offset);
        for(int j=offset+(a.count==1);j<stop;++j)
            apply(groups[critical[j]]);
        // Entries outside the critical square have zero single response.
        // Accumulate only the bits that can modify this anchor's winner.
        auto offer=[&](int j,Route r) {
            auto& z=joint_route[j];
            if(!z.length)partners.push_back(j);
            z=std::max(z,r);
        };
        if(win<base) {
            for(int j:weak_repairs)if(repairs[head[j]].r>win) {
                for(int p=head[j];p>=0;p=repairs[p].next) {
                    Route r=clip(repairs[p].r,a.x);
                    if(r>win)offer(j,r);
                }
            }
            // For a K anchor, a cancelling Q partner is already critical.
            if(a.x<n) {
                const int d=t-a.x;
                for(Route r:aligned)if(r>win && r.length>d) {
                    const int y=n+r.end-d;
                    if(!inside(base,y) && !inside(win,y))
                        for(Word bits=a.bits;bits;bits&=bits-1) {
                            int j=y*b+low_bit(bits);
                            if(head[j]<0 || !(repairs[head[j]].r>base))queue(j);
                        }
                }
            }
        }
        auto outside=[&](int y) {
            Word bits=mask(b);
            if(stamp[y]==t) {
                Word active=split[y];
                bits^=active;
                for(;active;active&=active-1) {
                    int j=y*b+low_bit(active);
                    if(head[j]<0 || !(repairs[head[j]].r>base))queue(j);
                }
            }
            bits&=~used[y];
            if(!bits)return;
            Route z=keep[y];
            double h=delta(z.end)-u,diag=h;
            if(a.bits&bits) {
                Route r=cancellation(a.x,y);
                if(r>z)diag=delta(r.end)-u;
            }
            if(!h && !diag)return;
            Group c{y,y*b+low_bit(bits),-1,bits,base,0};
            members(c,[&](int j){++c.count;c.weight+=partner(j);});
            rectangle(a,c,h,diag);
            if(c.mass || c.sum)members(c,[&](int j){add(j,c.sum,c.mass);});
        };
        // Partition the other winner into explicit exceptions and
        // untouched bits. No scan of the full history or dense matrix.
        for(int j:partners) {
            const int y=symbol_of(j);
            used[y]|=Word(1)<<(j-y*b);
        }
        for(int h=base.length;h<win.length;++h)outside(t-h);
        for(int r=win.end-win.length+1;r<=win.end;++r)
            if(unsigned(base.end-r)>=unsigned(base.length))outside(n+r);
        for(int j:partners) {
            int y=symbol_of(j);
            used[y]=0;
            if(inside(base,y) || (head[j]>=0 && repairs[head[j]].r>base))continue;
            Group c{y,j,head[j],Word(1)<<(j-y*b),base,1,partner(j)};
            if(c.repair>=0)c.top=repairs[c.repair].r;
            apply(c);
            if(c.mass || c.sum)add(j,c.sum,c.mass);
        }
        clear_pairs();
    }

    void emit_symbol(int x) {
        const auto r=deleted[x];
        const double z=delta(r.end);
        for(int j=x*b;j<(x+1)*b;++j) {
            if(head[j]<0)first[j]+=z;
            else {
                first[j]+=delta(std::max(r,repairs[head[j]].r).end);
                head[j]=-1;
            }
        }
    }

    template<bool Pairs>
    void row() {
        if(model && model->trust) {
            double norm=0.;
            for(int j=0;j<b;++j)norm+=g[t*b+j]*g[t*b+j];
            penalty=model->trust*std::sqrt(norm);
        }
        const int pos=base.end<0?-1:(base.end+1)*b;
        if(pos>=0)for(int j=0;j<b;++j)
            first[2*m+pos+j]+=-2*(2*int(v[pos+j])-1)*amplitude[j]*g[t*b+j];
        // Defer the known winner. If its prefix of length horizon
        // survives, even the best repaired rival loses. Otherwise the
        // first new mismatch is inside that prefix. Both cases preserve
        // the read endpoint, including after simultaneous Q/K flips.
        horizon=1;upper=0;
        // Start beyond the matched prefix, and no shallower than
        // any full prefix index used for disjoint-witness pruning.
        int depth=std::max(lanes,base.length+1);
        // One streaming maximum suffices. All but the farthest end
        // are final at observation time or when displaced. Only that
        // last end can be cut just beyond its strongest rival.
        runner=depth;
        farthest.end=-1;
        auto offer=[&](int r) {
            auto e=observe<Pairs>(r);
            if(e.limit>=depth) {
                if(farthest.end<0){farthest=e;return;}
                if(e.limit>farthest.limit)std::swap(e,farthest);
                runner=std::max(runner,e.limit+1);
            }
            record<Pairs>(e,n);
        };
        index.visit<Pairs>(t,query[t],base.length,base.end,[&](int r) {
            ++stats[1];
            if(r!=base.end)offer(r);
        });
        if(farthest.end>=0) {
            if(base.length)offer(base.end);
            record<Pairs>(farthest,runner);
        } else if(horizon<base.length) {
            base.length=horizon;upper=std::max(upper,base.length);
            exact.push_back(base);
            if constexpr(Pairs) {
                // Single repairs may already have registered owners
                // outside the shorter interval with the old default.
                for(int x:symbols)deleted[x]=base;
                lengths[base.end]=horizon;
                length_stamp[base.end]=t;
                aligned.push_back(base);
            }
        } else if(base.length)record<Pairs>(observe<Pairs>(base.end),std::max(lanes,horizon));
        if constexpr(Pairs)for(int a=0;a<base.length;++a){include(t-a);include(n+base.end-a);}
        stats[2]+=joint.size();
        erase<false>(base,-1,-1,deleted);
        if constexpr(!Pairs) {
            for(int a=0;a<base.length;++a) {
                emit_symbol(t-a);
                emit_symbol(n+base.end-a);
            }
            for(auto record:repairs)if(head[record.next]>=0) {
                if(record.r>base)first[record.next]+=delta(record.r.end);
                head[record.next]=-1;
            }
            exact.clear();
            repairs.clear();
            return;
        }
        if constexpr(Pairs) {
            reduce_payload();
            shorten_exact();
            if(!joint.empty() && links.empty())links.assign(2*m,-1);
            link_pairs();
            if(joint_route.empty() && (!symbols.empty() || !external.empty()))joint_route.resize(2*m);
        }
        for(size_t p=0;p<symbols.size();++p) {
            const int x=symbols[p];
            Word bits=split[x];
            if(inside(base,x)) {
                for(Word u=bits;u;u&=u-1)make_group(x,u&-u);
                if(mask(b)!=bits)make_group(x,mask(b)^bits);
            } else for(Word u=bits;u;u&=u-1) {
                int j=x*b+low_bit(u);
                if(repairs[head[j]].r>base)make_group(x,u&-u);
                else weak_repairs.push_back(j);
            }
        }
        if constexpr(Pairs) {
            for(auto& a:groups) {
                if(a.score)members(a,[&](int i){first[i]+=a.score;});
            }
            order();
            distant();
            for(int j=0;j<int(critical.size());++j)contract(groups[critical[j]],j);
            critical.clear();weak_repairs.clear();
            emit_external();
            for(const auto& a:groups)if(a.mass || a.sum)
                members(a,[&](int i){add(i,a.sum,a.mass);});
            if(source.count) {
                payload(source,base.end,-1);
                source={};
            }
            for(int i:touched) {
                second[i]+=model->symmetric ? 0.5*update[i]/mass[i] : update[i]/(1.+mass[i]);
                update[i]=mass[i]=0.;
            }
            touched.clear();
            groups.clear();
            joint.clear();
        }
        for(int x:symbols)
            for(Word u=split[x];u;u&=u-1)head[x*b+low_bit(u)]=-1;
        symbols.clear();exact.clear();aligned.clear();repairs.clear();
    }
public:
    Stream(int n_,int bits,const Word* q_,const Word* k_,const uint8_t* v_,
           const double* g_,const double* e0,const double* e1,const double* weights,
           double* linear,double* product,uint64_t* counters,const LocalModel* training=nullptr)
        :n(n_),b(bits),m(n*b),lanes(64/b),v(v_),g(g_),empty(e0),amplitude(e1),
         direction(weights),first(linear),second(product),query(n),key(n),
         index(n,b,lanes,product!=nullptr),model(training),cost(n+1),
         weights(model && !model->symmetric?3*m:0,-1.),mass(model?3*m:0),update(model?3*m:0),
         cost_stamp(n+1),stats(counters),deleted(2*n),keep(product?2*n:0),
         head(2*m,-1),stamp(2*n),lengths(product?n:0),length_stamp(product?n:0),split(2*n),used(product?2*n:0) {
        shift=32;
        while((uint64_t(2)<<(shift-32))<=uint64_t(b))++shift;
        reciprocal=((uint64_t(1)<<shift)+b-1)/b;
        for(int i=0;i<64;++i)age[i]=i/b;
        for(int i=0;i<n;++i) {
            query[i]=((i && b<64?query[i-1]<<b:0)|q_[i])&mask(lanes*b);
            key[i]=((i && b<64?key[i-1]<<b:0)|k_[i])&mask(lanes*b);
        }
    }
    void run(const int32_t* lengths,const int32_t* ends,int lane=0,int lanes_per_stream=1) {
        int next_key=0;
        for(t=1+lane;t<n;t+=lanes_per_stream) {
            // A lane owns queries, not a subset of the history.
            for(;next_key<t;++next_key)index.insert(next_key,key[next_key]);
            base={lengths[t],ends[t]};
            if(std::any_of(g+t*b,g+(t+1)*b,[](double x){return x!=0.;})) {
                if(second)row<true>();
                else row<false>();
            }
        }
    }
};
} // namespace rosa_differences
