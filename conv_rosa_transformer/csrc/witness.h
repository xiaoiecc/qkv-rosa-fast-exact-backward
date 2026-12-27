#pragma once
#include "full_word_map.h"
#include <cstdint>
#include <cstddef>
#include <algorithm>
#include <vector>

// See docs/witness.md. Suffix evidence is summed over all lengths, including
// those beyond the lookup block. The hard forward is never changed.
namespace rosa_witness {
using Word=uint64_t;
inline int sign(Word w,int j){return 2*int((w>>j)&1)-1;}
inline int distance(Word x){
#if defined(__GNUC__) || defined(__clang__)
    return __builtin_popcountll(x);
#else
    int count=0;
    for(;x;x&=x-1)++count;
    return count;
#endif
}

// At depth a the table groups histories by the a newest complete symbols.
// Each bucket holds [next signs, 1] outer [signed value, 1]. In the
// transposed pass the last vector becomes [normalized adjoint, bias].
struct Moments {
    int b,stride;
    double u,c;
    std::vector<double> data;
    std::vector<size_t> offset;
    Moments(int b_,int depth,double u_,double c_):b(b_),stride((b+1)*(b+1)),u(u_),c(c_) {
        size_t total=0;
        for(int a=0;a<depth;a++) {
            offset.push_back(total);
            total+=(size_t(1)<<(a*b))*stride;
        }
        data.assign(total,0.);
    }
    double* find(int a,Word w){
        return data.data()+offset[a]+(w&((Word(1)<<(a*b))-1))*stride;
    }
    // The empty prefix has one shared matrix. Exposing that identity to
    // the compiler permits vectorizing its in-place update and read.
    template<bool Root>
    void update(int a,Word key,const double* v,double last,Word query,double* out){
        auto row=find(a,key),other=find(a,query);
        key>>=a*b;query>>=a*b;
        for(int i=0;i<=b;i++){
            const double x=i==b?1.:sign(key,i);
            const double y=i==b?c+(Root?0.:.5):u*sign(query,i);
            row[b]+=x*last;
            out[b]+=y*(Root?row[b]:other[b]);
            for(int j=0;j<b;j++){
                row[j]+=x*v[j];
                out[j]+=y*(Root?row[j]:other[j]);
            }
            row+=b+1;
            other+=b+1;
        }
    }
    void append_read(int a,Word key,const double* v,double last,Word query,double* out){
        if(a)update<false>(a,key,v,last,query,out);
        else update<true>(0,key,v,last,query,out);
    }
    double dot(const double* row,const double* v,double last) const {
        double x[4]={};
        int j=0;
        for(;j<=b-4;j+=4)for(int k=0;k<4;k++)x[k]+=row[j+k]*v[j+k];
        for(;j<b;j++)x[0]+=row[j]*v[j];
        return last*row[b]+((x[0]+x[1])+(x[2]+x[3]));
    }
    double evaluate(int a,Word key,const double* v,double last,double* out) {
        auto row=find(a,key);
        key>>=a*b;
        double result=0.;
        for(int i=0;i<=b;i++){
            const double z=dot(row,v,last);
            if(i==b)result+=(c+.5)*z;
            else {
                if(out)out[i]+=u*z;
                result+=u*sign(key,i)*z;
            }
            row+=b+1;
        }
        return result;
    }
    void scatter(int a,Word key,const double* v,double last,double* out){
        if(!a){
            auto row=data.data();
            for(int i=0;i<b;i++){
                out[i]+=u*dot(row,v,last);
                row+=b+1;
            }
            return;
        }
        // Differentiate the equality of the a-symbol prefix by evaluating
        // the two buckets for each sign. The terminal word is linear.
        double same=evaluate(a,key,v,last,out-a*b);
        for(int age=0;age<a;age++){
            for(int j=0;j<b;j++){
                int bit=age*b+j;
                double alt=evaluate(a,key^(Word(1)<<bit),v,last,nullptr);
                out[j-age*b]+=.5*sign(key,bit)*(same-alt);
            }
        }
    }
};

// Stack of eligible ends for each entire lookup block. Pop in the
// reverse pass so a lookup never visits an acausal pair.
struct History {
    rosa_exact::FullWordMap index;
    std::vector<int> head,prev,slot;
    explicit History(int n):index(n,0),prev(n),slot(n){}
    void push(Word k,int r){
        auto x=index.insert(k,int(head.size()));
        if(x.second)head.push_back(-1);
        slot[r]=x.first;
        prev[r]=head[x.first];
        head[x.first]=r;
    }
    void pop(int r){head[slot[r]]=prev[r];}
    int first(Word w)const{int i=index.find(w);return i<0?-1:head[i];}
};
struct Diagonal {
    int last=-1;
    double weight=0.,adj=0.;
};
inline void run(int n,int b,const Word* q,const Word* k,const uint8_t* v,
        const double* g,const double* amplitude,double* out,uint64_t* counts) {
    if(n<2)return;
    const int M=n*b;
    double *dq=out,*dk=out+M,*dv=out+2*size_t(M);
    const double u=.25/(b+1),d=.5,c=1.-d-b*u;
    // Largest short table fits O(n b) doubles. Larger alphabets use
    // only the empty prefix. The entire block always fits a 64-bit word.
    int depth=1;
    while(depth*b<32 && (uint64_t(b+1)<<(depth*b))<=uint64_t(n))++depth;
    const int bits=depth*b;
    const Word symbol=b==64?~Word(0):(Word(1)<<b)-1;
    const Word mask=bits==64?~Word(0):(Word(1)<<bits)-1;
    auto linear=[&](Word xor_word){return 1.-d-2*u*distance(xor_word);};
    // Local part B of W = B + [whole block agrees] (d + W_older).
    // If the history ends inside a block there is no deferred d.
    auto block=[&](Word x,int r){
        int len=std::min(r+1,depth);
        int a=0;
        while(a<len && !(x&symbol)){++a;if(b!=64)x>>=b;}
        return a<len?a+linear(x&symbol):len-(len==depth?d:0.);
    };
    std::vector<Word> query(n),key(n);
    Word qq=0,kk=0;
    for(int t=1;t<n;t++) {
        query[t]=qq=((b<64?qq<<b:0)|q[t])&mask;
        key[t-1]=kk=((b<64?kk<<b:0)|k[t-1])&mask;
    }
    std::vector<double> value(M),adj(M),bias(n);
    History history(n);
    Moments sums(b,depth,u,c);
    std::vector<Diagonal> lag(size_t(n)*depth);
    for(int t=1;t<n;t++){
        auto x=value.data()+t*b;
        for(int j=0;j<b;j++)x[j]=(2*v[t*b+j]-1)*amplitude[j];
        if(t>=depth)history.push(key[t-1],t-1);
        double z[65]={};
        z[b]=1.;
        for(int a=0;a<std::min(t,depth);++a)sums.append_read(a,key[t-1],x,1.,query[t],z);
        // At the left boundary the final full-word bonus has no
        // following table row in which to include it.
        for(int r=0;r<std::min(t,depth-1);r++){
            Word m=(Word(1)<<((r+1)*b))-1;
            if(!((query[t]^key[r])&m)){
                for(int j=0;j<b;j++)z[j]+=d*value[(r+1)*b+j];
                z[b]+=d;
            }
        }
        auto diag=lag.data()+size_t(t%depth)*n;
        for(int r=history.first(query[t]);r>=0;r=history.prev[r]){
            auto& a=diag[t-r];
            double w=d;
            if(r>=depth)w+=a.last==t-depth?a.weight:block(query[t-depth]^key[r-depth],r-depth);
            a.last=t;
            a.weight=depth-d+w;
            auto y=value.data()+(r+1)*b;
            for(int j=0;j<b;j++)z[j]+=w*y[j];
            z[b]+=w;
            ++counts[0];
        }
        auto h=adj.data()+t*b;
        const double inv=1./z[b];
        double dot=0.;
        for(int j=0;j<b;j++){
            h[j]=g[t*b+j]*inv;
            dot+=z[j]*h[j];
        }
        bias[t]=-inv*dot;
        for(int a=0;a<std::min(t,depth);a++)sums.scatter(a,query[t],h,bias[t],dq+t*b);
    }
    // Swap queries and keys and scan backwards. This gives the key
    // and value derivatives of B with the same causal table primitive.
    std::fill(sums.data.begin(),sums.data.end(),0.);
    std::fill(lag.begin(),lag.end(),Diagonal{});
    for(int t=n-1;t>0;t--){
        auto h=adj.data()+t*b;
        auto x=value.data()+t*b;
        double a[65]={};
        int cap=std::min(t,depth);
        for(int j=0;j<cap;j++){
            sums.append_read(j,query[t],h,bias[t],key[t-1],a);
            sums.scatter(j,key[t-1],x,1.,dk+(t-1)*b);
        }
        for(int j=0;j<b;j++)dv[t*b+j]+=a[j];
        for(int r=0;r<std::min(t,depth-1);r++){
            Word m=(Word(1)<<((r+1)*b))-1,delta=(query[t]^key[r])&m;
            if(delta&(delta-1))continue;
            double dot=bias[t];
            for(int j=0;j<b;j++){
                dot+=h[j]*value[(r+1)*b+j];
                if(!delta)dv[(r+1)*b+j]+=d*h[j];
            }
            for(int i=0;i<=r;i++)for(int j=0;j<b;j++){
                if(delta && !(delta&(Word(1)<<(i*b+j))))continue;
                dq[(t-i)*b+j]+=.5*d*dot*sign(k[r-i],j);
                dk[(r-i)*b+j]+=.5*d*dot*sign(q[t-i],j);
            }
        }
        if(t<depth)continue;
        auto diag=lag.data()+size_t(t%depth)*n;
        // Only an exact block or a one-bit neighbor can contribute
        // to the derivative of the whole-block equality indicator.
        auto visit=[&](int r,int bit){
            auto& state=diag[t-r];
            double alpha=bias[t];
            const auto y=value.data()+(r+1)*b;
            for(int j=0;j<b;j++)alpha+=h[j]*y[j];
            if(state.last==t+depth)alpha+=state.adj;
            double w=0.;
            if(r>=depth){
                // The next record has already measured this run if
                // the current block is exact. A mismatch breaks it.
                if(bit<0 && state.last==t+depth) w=state.weight-depth;
                else {
                    int i=r-depth;
                    while(i>=0 && q[t-r+i]==k[i])--i;
                    w=double(r-depth-i)+(i<0?0.:linear(q[t-r+i]^k[i]));
                }
            }
            state.last=t;
            state.weight=w;
            state.adj=bit<0?alpha:0.;
            double lambda=.5*alpha*(d+w);
            if(bit>=0){
                int age=bit/b,j=bit-age*b;
                double z=sign(key[r],bit)*lambda;
                dq[(t-age)*b+j]+=z;
                dk[(r-age)*b+j]-=z;
                ++counts[1];
                return;
            }
            for(int i=0;i<depth;i++)for(int j=0;j<b;j++){
                double z=sign(k[r-i],j)*lambda;
                dq[(t-i)*b+j]+=z;
                dk[(r-i)*b+j]+=z;
            }
            auto grad=dv+(r+1)*b;
            for(int j=0;j<b;j++)grad[j]+=(d+w)*h[j];
            // alpha also applies to the previous block's B, even if
            // its distance exceeds one. Propagation to earlier blocks
            // continues through state.adj only across exact blocks.
            if(r>=depth){
                const int y=r-depth,l=t-depth;
                if(depth==1) {
                    for(int j=0;j<b;j++){
                        dq[l*b+j]+=u*alpha*sign(k[y],j);
                        dk[y*b+j]+=u*alpha*sign(q[l],j);
                    }
                }else {
                    Word delta=query[l]^key[y];
                    double base=block(delta,y);
                    for(int i=0;i<std::min(y+1,depth);i++)for(int j=0;j<b;j++){
                        const double z=.5*alpha*(base-block(delta^(Word(1)<<(i*b+j)),y));
                        dq[(l-i)*b+j]+=sign(q[l-i],j)*z;
                        dk[(y-i)*b+j]+=sign(k[y-i],j)*z;
                    }
                }
            }
        };
        for(int r=history.first(query[t]);r>=0;r=history.prev[r])visit(r,-1);
        for(int j=0;j<bits;j++){
            Word w=query[t]^(Word(1)<<j);
            for(int r=history.first(w);r>=0;r=history.prev[r])visit(r,j);
        }
        history.pop(t-1);
    }
    for(int t=1;t<n;t++)for(int j=0;j<b;j++)dv[t*b+j]*=amplitude[j];
}
} // namespace rosa_witness
