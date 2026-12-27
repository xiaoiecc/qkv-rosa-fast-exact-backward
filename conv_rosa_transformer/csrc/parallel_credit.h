#pragma once
#include <thread>
#include <cstdint>
#include <atomic>
#include <exception>
#include <cstdlib>
#include <algorithm>
#include <vector>
namespace rosa_differences {
// Thread limits affect scheduling only. The budget below limits additional
// copies of the per-stream workspaces on very long sequences.
inline int thread_count(int n,int streams) {
    auto p=std::getenv("ROSA_NUM_THREADS");
    if(!p)p=std::getenv("OMP_NUM_THREADS");
    long limit=p?std::strtol(p,nullptr,10):8;
    if(limit<1)limit=1;
    long hw=std::max(1u,std::thread::hardware_concurrency());
    long work=long(std::min<int64_t>(int64_t(n)*streams/40,64));
    return int(std::max(1L,std::min({limit,hw,work})));
}

inline int stream_lanes(int workers,int streams,int n,int bits) {
    if(workers<=streams)return 1;
    const uint64_t extra=uint64_t(n)*streams*(176*bits+224);
    return std::min(workers/streams,1+int((256u<<20)/extra));
}

template<class F>
void distribute(int workers,int jobs,F task) {
    workers=std::min(workers,jobs);
    if(workers==1) {
        for(int i=0;i<jobs;++i)task(i);
        return;
    }
    std::atomic<int> cursor{0};
    std::vector<std::exception_ptr> errors(workers);
    auto run=[&](int i) {
        try {
            for(int j;(j=cursor.fetch_add(1,std::memory_order_relaxed))<jobs;)task(j);
        } catch(...) {errors[i]=std::current_exception();}
    };
    std::vector<std::thread> team;
    team.reserve(workers-1);
    try {
        for(int i=1;i<workers;++i)team.emplace_back(run,i);
    } catch(...) {
        for(auto& w:team)w.join();
        throw;
    }
    run(0);
    for(auto& w:team)w.join();
    for(auto& e:errors)if(e)std::rethrow_exception(e);
}
} // namespace rosa_differences
