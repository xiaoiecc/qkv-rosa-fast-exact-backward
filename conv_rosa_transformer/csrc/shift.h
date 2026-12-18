#pragma once
#include "full_word_map.h"
#include <cstdint>
#include <vector>
#include <algorithm>

// A single hard-winner expectation under shared XOR shifts. See
// docs/shift.md for the probability law and the frozen decoder scores.
namespace rosa_shift {
using Word = uint64_t;

inline int sign(Word x, int j) { return 2*int((x>>j)&1)-1; }
inline int popcount(Word x) {
#if defined(__GNUC__) || defined(__clang__)
    return __builtin_popcountll(x);
#else
    int c=0;
    for(;x;x&=x-1)++c;
    return c;
#endif
}

// One class per last K word, with a permanent latest end and a temporary
// best longer end. All ends of a class require the same relative XOR mask.
struct Winner {
    int latest=-1, end=-1, length=1;
    int selected() const {return end<0?latest:end;}
};

struct Index {
    int b, depth=2;
    Word query=0, key=0, qdiff=0, kdiff=0, mask;
    rosa_exact::FullWordMap classes, blocks;
    std::vector<Winner> winners;
    std::vector<int> group, head, prev, changed, direct;
    std::vector<std::vector<int>> last;
    struct Run {int row=-1, length=0;};
    std::vector<Run> lag;

    Index(int n,int width):b(width),classes(n,0),blocks(n,0),
        group(n),prev(n),lag(n) {
        // A depth-h short table has at most n entries. The large index
        // uses h-1 adjacent XORs and never shifts a word by 64.
        while(depth*b<32 && (Word(1)<<(depth*b))<=Word(n))++depth;
        mask=~Word(0)>>(64-(depth-1)*b);
        last.resize(depth);
        for(int i=2;i<depth;i++)last[i].assign(size_t(1)<<(i*b),-1);
        if(b<24 && (Word(1)<<b)<=16*Word(n))direct.assign(size_t(1)<<b,-1);
        winners.reserve(n);
    }
    void offer(int id,int r,int len) {
        auto& w=winners[id];
        if(len<=w.length)return;
        if(w.end<0)changed.push_back(id);
        w.end=r;
        w.length=len;
    }
    int push(int t,const Word* q,const Word* k,uint64_t* counts) {
        for(int id:changed) {
            winners[id].end=-1;
            winners[id].length=1;
        }
        changed.clear();
        const int r=t-1;
        auto code=classes.insert(k[r],int(winners.size()));
        if(!direct.empty())direct[k[r]]=code.first;
        if(code.second)winners.emplace_back();
        group[r]=code.first;
        auto& w=winners[code.first];
        int old=w.latest;
        w.latest=r;
        if(depth>2){
            query=(query<<b)|q[t];
            key=(key<<b)|k[r];
            for(int i=2;i<depth && i<=t;i++)last[i][key&(last[i].size()-1)]=r;
        }
        if(t>=2){
            qdiff=((b==64?0:qdiff<<b)|(q[t]^q[t-1]))&mask;
            kdiff=((b==64?0:kdiff<<b)|(k[r]^k[r-1]))&mask;
        }
        if(t>=depth){
            auto slot=blocks.insert(kdiff,int(head.size()));
            if(slot.second)head.push_back(-1);
            prev[r]=head[slot.first];
            head[slot.first]=r;
            int j=blocks.find(qdiff);
            for(int e=j<0?-1:head[j];e>=0;e=prev[e]){
                // If this run extends past the block, its predecessor
                // appeared on this same lag in the previous row.
                auto& state=lag[t-e];
                state.length=state.row==t-1?state.length+1:depth;
                state.row=t;
                offer(group[e],e,state.length);
                ++counts[0];
            }
        }
        // Below the full block a translated query fixes the whole key.
        // Look up the longest available short prefix of each class.
        if(depth>2 && t>=2){
            const Word copies=mask/((Word(1)<<b)-1);
            for(int id=0;id<int(winners.size());id++){
                auto& a=winners[id];
                if(a.end>=0)continue;
                Word translated=query^((q[t]^k[a.latest])*copies);
                for(int i=std::min(t,depth-1);i>=2;i--){
                    int e=last[i][translated&(last[i].size()-1)];
                    if(e>=0){offer(id,e,i);break;}
                }
            }
        }
        return old;
    }
};

// The latest end of each class contributes (b+2 + q.k) times its
// augmented payload. Keep a running feature matrix and its transpose
// adjoint. Only one latest end changes per step.
#if defined(__GNUC__) && !defined(__clang__) && __GNUC__ >= 12 && defined(__x86_64__) && defined(__linux__)
#define ROSA_SHIFT_SIMD __attribute__((target_clones("arch=x86-64-v4","arch=x86-64-v3","default")))
#else
#define ROSA_SHIFT_SIMD
#endif
#if defined(__GNUC__) || defined(__clang__)
#define ROSA_SHIFT_INLINE inline __attribute__((always_inline))
#else
#define ROSA_SHIFT_INLINE inline
#endif
struct Matrix {
    int b,cols;
    std::vector<double> data;
    explicit Matrix(int b):b(b),cols((b+7)/8*8),data((b+1)*(cols+1)){}
    static double dot(int n,const double* a,const double* x){
        double sums[8]={};
        int j=0;
        for(;j<=n-8;j+=8)for(int i=0;i<8;i++)sums[i]+=a[j+i]*x[j+i];
        for(;j<n;j++)sums[0]+=a[j]*x[j];
        return (sums[0]+sums[1])+(sums[2]+sums[3])+(sums[4]+sums[5])+(sums[6]+sums[7]);
    }
    // cols rounds up to a full tile. Inputs and outputs are zero-padded
    // scratch arrays of length 65. Index 64 is the extra coordinate.
    // Accumulate an outer product and immediately contract the payload
    // axis. No vector output has to be constructed just to dot it with g.
    template<bool Output>
    ROSA_SHIFT_INLINE void update(Word key,const double* __restrict v,const double* __restrict h,
                double* __restrict response,Word query=0,double* __restrict dest=nullptr){
        auto row=data.data();
        auto extra=row+(b+1)*cols;
        int rows=b+1;
        for(int i=0;i<rows;i++){
            double x=i==b?1:sign(key,i),y=i==b?b+2:sign(query,i);
            extra[i]+=x*v[64];
            double sum[8]={};
            for(int j=0;j<cols;j+=8)for(int l=0;l<8;l++){
                int r=j+l;
                double z=row[r]+x*v[r];
                row[r]=z;
                sum[l]+=h[r]*z;
                if(Output)dest[r]+=y*z;
            }
            double z=((sum[0]+sum[1])+(sum[2]+sum[3]))+((sum[4]+sum[5])+(sum[6]+sum[7]));
            response[i]=z+extra[i]*h[64];
            row+=cols;
        }
    }
    ROSA_SHIFT_SIMD void contract(Word key,const double* v,const double* h,double* res,
                                  Word query,double* dest){
        if(dest)update<true>(key,v,h,res,query,dest);
        else update<false>(key,v,h,res);
    }
    ROSA_SHIFT_SIMD void scatter(const double* v,double last,double* out,double factor=1.) const {
        auto row=data.data();
        auto extra=row+(b+1)*cols;
        double tmp[64]={};
        std::copy_n(v,b,tmp);
        for(int i=0;i<b;i++){
            double sum[8]={};
            for(int j=0;j<cols;j+=8)for(int l=0;l<8;l++)sum[l]+=row[j+l]*tmp[j+l];
            double z=((sum[0]+sum[1])+(sum[2]+sum[3]))+((sum[4]+sum[5])+(sum[6]+sum[7]));
            out[i]+=factor*(z+last*extra[i]);
            row+=cols;
        }
    }
    ROSA_SHIFT_SIMD void add(Word key,const double* __restrict v,Word query,double* __restrict dest){
        double* __restrict row=data.data();
        auto extra=row+(b+1)*cols;
        for(int i=0;i<=b;i++){
            double x=i==b?1:sign(key,i),y=i==b?b+2:sign(query,i);
            extra[i]+=x*v[64];
            dest[64]+=y*extra[i];
            for(int j=0;j<cols;j++){
                row[j]+=x*v[j];
                dest[j]+=y*row[j];
            }
            row+=cols;
        }
    }
    ROSA_SHIFT_SIMD void read(Word key,double* __restrict dest) const {
        auto row=data.data();
        for(int i=0;i<=b;i++){
            double y=i==b?b+2:sign(key,i);
            for(int j=0;j<cols;j++)dest[j]+=y*row[j];
            row+=cols;
        }
    }
};
#undef ROSA_SHIFT_SIMD
#undef ROSA_SHIFT_INLINE

// At zero shift every older test has the same sign orientation. Range
// updates make the length of a periodic run immaterial to the reverse.
struct Range {
    std::vector<double> a,d;
    explicit Range(int n):a(n+1),d(n+1){}
    void add(int t,int length,double weight){
        a[t-length+1]+=weight;
        a[t+1]-=weight*(length+1);
        d[t-length+1]+=weight;
        d[t+1]-=weight;
    }
    void finish(int n,int b,const Word* x,double* out){
        double slope=0.,y=0.;
        for(int t=0;t<n;t++){
            y+=slope+a[t];
            slope+=d[t];
            for(int j=0;j<b;j++)out[t*b+j]+=y*sign(x[t],j);
        }
    }
};

inline void run(int n,int b,const Word* q,const Word* k,const uint8_t* v,
        const double* g,const double* empty,const double* amp,const int32_t* ends,
        double* out,uint64_t* counts){
    if(n<2)return;
    const int m=n*b;
    double *dq=out,*dk=out+m,*dv=out+2*size_t(m);
    Index index(n,b);
    Matrix forward(b),reverse(b),correction(b);
    Range qr(n),kr(n);
    std::vector<double> value(m),adj(m),bias(n),inv(n);
    std::vector<int> previous(n),span(n);
    for(int t=1;t<n;t++){
        for(int j=0;j<b;j++){
            int i=t*b+j;
            value[i]=2*v[i]-1;
            if(g[i]!=0.)span[t]=1;
        }
    }
    // Consecutive reads with nonzero adjoints give supporting evidence
    // for the address. Only the route votes use the half-space projection.
    for(int t=1;t<n;){
        if(ends[t]<0 || !span[t]){++t;continue;}
        int s=t+1;
        while(s<n && span[s] && ends[s]==ends[s-1]+1)++s;
        std::fill(span.begin()+t,span.begin()+s,s-t);
        t=s;
    }
    const double unit=2.*(b+1);
    auto payload=[&](int r){return value.data()+(r+1)*b;};
    auto weight=[&](Word delta){return unit-2.*popcount(delta);};
    for(int t=1;t<n;t++){
        int pos=t*b;
        auto x=payload(t-1);
        int old=previous[t]=index.push(t,q,k,counts);
        double change[65]={},z[65]={};
        for(int j=0;j<b;j++)change[j]=x[j]-(old<0?0.:payload(old)[j]);
        change[64]=old<0;
        int r=ends[t];
        int length=r<0?0:index.winners[index.group[r]].length;
        double shift=0.;
        if(span[t]>1){
            auto p=payload(r);
            double dot=0.,vv=0.;
            for(int j=0;j<b;j++){
                dot+=g[pos+j]*p[j]*amp[j];
                vv+=amp[j]*amp[j];
            }
            if(vv>0.)shift=std::max(0.,dot/vv);
        }
        double gp[65]={},beta=0.;
        for(int j=0;j<b;j++){
            double y=g[pos+j]-(shift?shift*payload(r)[j]*amp[j]:0.);
            gp[j]=y*amp[j];
            beta+=y*empty[j];
        }
        forward.contract(k[t-1],change,gp,z,0,nullptr);
        auto extra=forward.data.data()+(b+1)*forward.cols;
        double total=2.*unit+unit*length+(b+2)*extra[b];
        double hg=2.*unit*beta+(b+2)*z[b];
        for(int j=0;j<b;j++){
            total+=sign(q[t],j)*extra[j];
            hg+=sign(q[t],j)*z[j];
        }
        if(r>=0)hg+=unit*length*Matrix::dot(b,gp,payload(r));
        // A longer winner replaces its class representative at the
        // same mass, so it changes only the numerator.
        for(int id:index.changed){
            const auto& w=index.winners[id];
            if(w.latest==w.end)continue;
            double diff=Matrix::dot(b,gp,payload(w.end))-Matrix::dot(b,gp,payload(w.latest));
            hg+=weight(q[t]^k[w.end])*diff;
            ++counts[1];
        }
        const double iz=inv[t]=1./total;
        const double offset=bias[t]=-iz*iz*hg;
        auto h=adj.data()+pos;
        for(int j=0;j<b;j++){
            h[j]=gp[j]*iz;
            dq[pos+j]+=z[j]*iz+offset*extra[j];
        }
        auto alpha=[&](int e){return Matrix::dot(b,h,payload(e))+offset;};
        for(int id:index.changed){
            const auto& w=index.winners[id];
            if(w.latest==w.end)continue;
            int e=w.end,p=w.latest;
            const double a=alpha(e),u=alpha(p),c=weight(q[t]^k[e]);
            for(int j=0;j<b;j++){
                dq[pos+j]+=(a-u)*sign(k[e],j);
                dk[e*b+j]+=a*sign(q[t],j);
                dk[p*b+j]-=u*sign(q[t],j);
                double grad=c*g[pos+j]*iz*amp[j];
                dv[(e+1)*b+j]+=grad;
                dv[(p+1)*b+j]-=grad;
            }
        }
        if(r>=0){
            double a=alpha(r)*(b+1);
            qr.add(t,length,a);
            kr.add(r,length,a);
            for(int j=0;j<b;j++)dv[(r+1)*b+j]+=length*unit*g[pos+j]*iz*amp[j];
        }
        // A nonzero shift breaks every whole-symbol comparison. Only
        // one-bit masks contribute a derivative, at the newest word.
        for(int j=0;j<b;j++){
            Word key=q[t]^(Word(1)<<j);
            int id=index.direct.empty()?index.classes.find(key):index.direct[key];
            if(id<0)continue;
            const auto& w=index.winners[id];
            int e=w.selected();
            double a=alpha(e)*(b+1)*sign(k[e],j);
            dq[pos+j]+=a;
            dk[e*b+j]-=a;
        }
    }
    qr.finish(n,b,q,dq);
    kr.finish(n,b,k,dk);

    // Endpoint r is the latest representative on [r+1,next(r)].
    // Its credit is a difference of two suffix moments. V uses the
    // unprojected adjoint, so store the removed component separately.
    bool projected=false;
    for(int t=n-1;t>0;t--){
        int pos=t*b;
        double h[65]={},rem[65]={},a[65]={};
        bool nonzero=false;
        for(int j=0;j<b;j++){
            h[j]=adj[pos+j];
            rem[j]=g[pos+j]*amp[j]*inv[t]-h[j];
            nonzero|=rem[j]!=0.;
        }
        h[64]=bias[t];
        double tmp[65]={},res[65];
        std::copy_n(payload(t-1),b,tmp);
        tmp[64]=1.;
        reverse.contract(q[t],h,tmp,res,k[t-1],a);
        for(int j=0;j<b;j++)dk[(t-1)*b+j]+=res[j];
        if(nonzero){
            projected=true;
            correction.add(q[t],rem,k[t-1],a);
        }else if(projected)correction.read(k[t-1],a);
        int old=previous[t];

        if(old>=0)reverse.scatter(payload(old),1.,dk+old*b,-1.);
        for(int j=0;j<b;j++){
            dv[pos+j]+=a[j];
            if(old>=0)dv[(old+1)*b+j]-=a[j];
        }
    }
}
} // namespace rosa_shift
