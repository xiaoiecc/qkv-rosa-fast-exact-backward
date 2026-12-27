// Dense oracle. Explicitly shift the words of every candidate and extend
// one alignment at a time. No prefix tables, differences or range updates.
#include "../../conv_rosa_transformer/csrc/shift.h"
#include <cmath>
#include <iostream>
#include <map>
#include <random>
#include <stdexcept>
using std::vector;
using Word=uint64_t;

static double bit(Word x,int j){return (x>>j)&1 ? 1. : -1.;}

static void check(int n,int b,int mode,std::mt19937_64& rng){
    const int m=n*b;
    std::normal_distribution<double> normal;
    const Word mask=~Word(0)>>(64-b);
    vector<Word> q(n),k(n);
    vector<uint8_t> v(m);
    vector<double> amp(b),empty(b),g(m),x(m),actual(3*m),ref(3*m);
    for(int j=0;j<b;j++){
        amp[j]=mode==4?0.:normal(rng);
        empty[j]=normal(rng);
    }
    for(int t=0;t<n;t++){
        k[t]=rng()&mask;
        if(mode==1)k[t]=mask;
        if(mode==2 || mode==3)k[t]=k[t%5];
        q[t]=mode && t?k[t-1]:rng()&mask;
        if(mode==3)q[t]^=t%7 ? 1 : mask;
        for(int j=0;j<b;j++){
            int i=t*b+j;
            v[i]=rng()%2;
            x[i]=amp[j]*(2*v[i]-1);
            g[i]=mode==3 && t%3==1?0.:normal(rng);
        }
    }
    vector<int32_t> ends(n,-1);
    vector<bool> active(n,false);
    using Offer=std::pair<int,int>;
    vector<std::map<Word,Offer>> winners(n);
    for(int t=1;t<n;t++){
        for(int j=0;j<b;j++)if(g[t*b+j]!=0.)active[t]=true;
        for(int r=0;r<t;r++){
            Word d=q[t]^k[r];
            int h=0;
            while(h<=r && (q[t-h]^d)==k[r-h])++h;
            auto& w=winners[t][d];
            w=std::max(w,Offer(h,r));
        }
        if(winners[t].count(0))ends[t]=winners[t][0].second;
    }
    for(int t=1;t<n;t++){
        auto coupled=[&](int i){return i>0 && i<n && active[i] && ends[i]>=0 &&
                                      ends[i]-i==ends[t]-t;};
        vector<double> adj(g.begin()+t*b,g.begin()+(t+1)*b),num(b);
        if(ends[t]>=0 && active[t] && (coupled(t-1)||coupled(t+1))){
            double dot=0.,norm=0.;
            auto a=x.data()+(ends[t]+1)*b;
            for(int j=0;j<b;j++){dot+=adj[j]*a[j];norm+=a[j]*a[j];}
            if(dot>0 && norm>0)for(int j=0;j<b;j++)adj[j]-=dot*a[j]/norm;
        }
        double z=2.;
        for(int j=0;j<b;j++)num[j]=2.*empty[j];
        vector<double> weights;
        for(auto [d,w]:winners[t]){
            auto [h,r]=w;
            int agree=0;
            for(int j=0;j<b;j++)agree+=bit(q[t],j)==bit(k[r],j);
            double mass=(1.+agree)/(1.+b)+(d?0.:h);
            weights.push_back(mass);
            z+=mass;
            for(int j=0;j<b;j++)num[j]+=mass*x[(r+1)*b+j];
        }
        size_t idx=0;
        for(auto [d,w]:winners[t]){
            auto [h,r]=w;
            double alpha=0.;
            for(int j=0;j<b;j++){
                alpha+=adj[j]*(x[(r+1)*b+j]-num[j]/z)/z;
                ref[2*m+(r+1)*b+j]+=amp[j]*g[t*b+j]*weights[idx]/z;
            }
            ++idx;
            for(int i=0;i<h;i++)for(int j=0;j<b;j++){
                double weight=i?0.:1./(1.+b);
                if(!d)weight+=h-i;
                else if(!i && d==(Word(1)<<j))weight+=1.;
                ref[(t-i)*b+j]+=.5*alpha*weight*bit(k[r-i],j);
                ref[m+(r-i)*b+j]+=.5*alpha*weight*bit(q[t-i],j);
            }
        }
    }
    uint64_t counts[2]={};
    rosa_shift::run(n,b,q.data(),k.data(),v.data(),g.data(),empty.data(),amp.data(),
                    ends.data(),actual.data(),counts);
    for(int i=0;i<3*m;i++)if(!(std::abs(actual[i]-ref[i])<1e-9*(1+std::abs(ref[i])))){
        std::cerr<<n<<" "<<b<<" "<<mode<<" "<<i<<" "<<actual[i]<<" "<<ref[i]<<"\n";
        throw std::runtime_error("shift score mismatch");
    }
}

int main(){
    std::mt19937_64 rng(34109);
    int count=0;
    for(int b=1;b<=64;b++)for(int n:{1,2,9,35,73})for(int mode=0;mode<5;mode++){
        check(n,b,mode,rng);++count;
    }
    for(int b:{1,2,3,4,7,8,16,32,64})for(int n:{255,256,257,521}){
        check(n,b,0,rng);++count;
    }
    std::cout<<"{\"streams\":"<<count<<"}\n";
}
