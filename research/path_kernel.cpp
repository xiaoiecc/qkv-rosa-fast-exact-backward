// Time the incremental segment against rebuilding the existing native
// matcher at every distinct crossing. Both start from float32 logits.
#include "causal_windows.h"
#include "projection_path.h"
#include <ctime>
#include <iostream>
#include <random>
#include <stdexcept>

using namespace rosa_path;

struct Record {
    double time;
    int row;
    Word value;
    bool miss;
    bool operator<(const Record& x) const {
        return time!=x.time ? time<x.time : row<x.row;
    }
    bool operator==(const Record& x) const {
        return time==x.time && row==x.row && value==x.value && miss==x.miss;
    }
};

std::vector<Record> rebuild(int n,int b,const float* a,const float* e) {
    std::vector<Word> z(3*n);
    std::vector<Event> edits;
    for(int i=0;i<3*n*b;++i) {
        Word bit=Word(1)<<(i%b);
        if(a[i]>0) z[i/b]|=bit;
        if((a[i]>0)!=(e[i]>0)) {
            double x=std::abs(double(a[i])),y=std::abs(double(e[i]));
            edits.push_back({x/(x+y),i/b,0,bit});
        }
    }
    std::sort(edits.begin(),edits.end());
    std::vector<Record> records;
    std::vector<int32_t> len(n),routes(n);
    std::vector<Word> old(n);
    std::vector<char> misses(n);
    auto emit=[&](double t,bool initial) {
        rosa_exact::training_routes(z.data(),z.data()+n,n,b,len.data(),routes.data());
        for(int i=0;i<n;++i) {
            bool miss=routes[i]<0;
            Word y=miss ? 0 : z[2*n+routes[i]+1];
            if(initial || miss!=misses[i] || old[i]!=y) records.push_back({t,i,y,miss});
            old[i]=y;
            misses[i]=miss;
        }
    };
    emit(0.,true);
    for(size_t i=0;i<edits.size();) {
        double t=edits[i].time;
        do {
            z[edits[i].column]^=edits[i].mask;
            ++i;
        } while(i<edits.size() && edits[i].time==t);
        emit(t,false);
    }
    return records;
}

template<class Fn> double timed(Fn f) {
    const auto start=std::clock();
    f();
    return 1000.*double(std::clock()-start)/CLOCKS_PER_SEC;
}

int main() {
    std::mt19937 rng(19506);
    std::normal_distribution<float> normal;
    std::cout<<"kind,n,b,trial,flips,crossings,refreshed,changes,trace_ms,rebuild_ms\n";
    for(int kind=0;kind<3;++kind) for(int n:{128,512,2048,8192}) for(int b:{1,2,4,8,12,16,32,64}) {
        if(kind && (b!=8 || n>512)) continue;
        for(int trial=0;trial<(n==8192?3:5);++trial) {
            std::vector<float> a(3*n*b),e(3*n*b);
            for(int i=0;i<3*n*b;++i) {
                a[i]=normal(rng);
                e[i]=a[i]+.05f*normal(rng);
                if(kind && i<2*n*b) {
                    // Repeated streams stress posting lengths. Keep the
                    // random magnitudes and sign-change times.
                    float sign=kind==1 || (i/b)%5 ? 1.f : -1.f;
                    if((a[i]>0)!=(sign>0)) {a[i]*=-1.f;e[i]*=-1.f;}
                }
            }
            int size=0;
            int64_t stats[3]={};
            std::vector<int32_t> row,prev;
            std::vector<double> time;
            std::vector<int8_t> signs;
            auto sweep=[&] {
                for(int cap=2*n;cap<1<<26;cap*=2) {
                    row.resize(cap);prev.resize(cap);time.resize(cap);signs.resize(cap*b);
                    size=trace(1,n,b,b,a.data(),e.data(),cap,time.data(),row.data(),
                               prev.data(),signs.data(),stats);
                    if(size>0) return;
                }
                throw std::runtime_error("unexpected path size");
            };
            std::vector<Record> ref;
            auto replay=[&] {ref=rebuild(n,b,a.data(),e.data());};
            double ts=0.,tr=0.;
            if(trial%2) tr=timed(replay);
            ts=timed(sweep);
            if(!(trial%2)) tr=timed(replay);
            {
                std::vector<Record> actual;
                for(int i=0;i<size;++i) {
                    Word v=0;
                    for(int j=0;j<b;++j) if(signs[i*b+j]>0) v|=Word(1)<<j;
                    actual.push_back({time[i],row[i],v,signs[i*b]==0});
                }
                std::sort(actual.begin(),actual.end());
                if(actual!=ref) throw std::runtime_error("hard path mismatch");
            }
            std::cout<<(kind==0?"random,":kind==1?"constant,":"periodic,")<<n<<','<<b<<','<<trial<<','<<stats[0]<<','<<stats[1]<<','
                     <<stats[2]<<','<<size-n<<','<<ts<<',';
            std::cout<<tr<<std::endl;
        }
    }
}
