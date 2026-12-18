// C++17 entry points for causal routing and exact single-bit credit.
#if defined(_WIN32)
#define ROSA_EXPORT extern "C" __declspec(dllexport)
#else
#define ROSA_EXPORT extern "C" __attribute__((visibility("default")))
#endif
#include "training_impl.h"

static int stream_credits(int n,int d,const uint64_t*q,const uint64_t*k,
    const uint8_t*v,const double*g,const double*h,const double*e0,const double*e1,
    double*cq,double*ck,double*cv,int32_t*lengths,int32_t*routes,uint64_t*counts) {
  try {
    if(!rosa_exact::training_shape(1,1,n,d)||!counts)return 1;
    const size_t nd=size_t(n)*d;
    if((n&&(!q||!k||!lengths||!routes))||(nd&&(!v||!cq||!ck||!cv)))return 1;
    if(!rosa_exact::finite_values(g,nd)||!rosa_exact::finite_values(e0,d)
        ||!rosa_exact::finite_values(e1,d)||(h&&!rosa_exact::finite_values(h,nd)))return 4;
    if(h)for(size_t i=0;i<nd;++i)if(h[i]<0)return 1;
    for(int t=0;t<n;++t)if(d<64&&((q[t]>>d)||(k[t]>>d)))return 1;
    for(size_t i=0;i<nd;++i)if(v[i]>1)return 1;
    std::fill(counts,counts+ROSA_SUBQUADRATIC_COUNTERS,uint64_t(0));
    if(!n)return 0;
    rosa_subq::Stats work;std::vector<double> qcredit(nd,0.),kcredit(nd,0.);
    const int code=rosa_subq::run(n,d,q,k,v,g,h,e0,e1,true,0,nullptr,
        qcredit,kcredit,lengths,routes,work,nullptr);
    if(code)return code;
    std::copy(qcredit.begin(),qcredit.end(),cq);std::copy(kcredit.begin(),kcredit.end(),ck);
    std::fill(cv,cv+nd,0.);
    for(int t=0;t<n;++t)if(routes[t]>=0)for(int j=0;j<d;++j) {
        const size_t source=size_t(routes[t]+1)*d+j;
        cv[source]+=-2*g[size_t(t)*d+j]*((2*int(v[source])-1)*e1[j]);
    }
    rosa_exact::store_subquadratic_counters(work,counts);
    return 0;
  }catch(const std::bad_alloc&){return 2;}
   catch(const std::exception&){return 3;}
   catch(...){return 3;}
}

// Low-level adapters of the same engine. The diagonal protects Q/K routes;
// V is always the original linear finite credit, as in ordinary training.
ROSA_EXPORT int rosa_uniform(int n,int d,const uint64_t*q,const uint64_t*k,
    const uint8_t*v,const double*g,const double*e0,const double*e1,
    double*cq,double*ck,double*cv,int32_t*lengths,int32_t*routes,uint64_t*counts) {
    return stream_credits(n,d,q,k,v,g,nullptr,e0,e1,cq,ck,cv,lengths,routes,counts);
}
ROSA_EXPORT int rosa_quadratic(int n,int d,const uint64_t*q,const uint64_t*k,
    const uint8_t*v,const double*g,const double*h,const double*e0,const double*e1,
    double*cq,double*ck,double*cv,int32_t*lengths,int32_t*routes,uint64_t*counts) {
    if(!h&&n)return 1;
    return stream_credits(n,d,q,k,v,g,h,e0,e1,cq,ck,cv,lengths,routes,counts);
}
ROSA_EXPORT int rosa_matching_stats(int n,const uint64_t*q,const uint64_t*k,
    int32_t*lengths,int32_t*routes) {
  try {
    if(n<0||n>=(1<<28)||(n&&(!q||!k||!lengths||!routes)))return 1;
    if(n)rosa_exact::training_routes(q,k,n,1,lengths,routes);
    return 0;
  }catch(const std::bad_alloc&){return 2;}
   catch(const std::exception&){return 3;}
   catch(...){return 3;}
}

#include "parallel_credit.h"
#include "perturbation.h"
#include "route_moment.h"
#include "plane_moment.h"
#include "crossing_order.h"

// The route cache comes from rosa_training_forward. Q, K and V share the
// same shape. Both outputs have layout [streams,3,n,bits].
ROSA_EXPORT int rosa_perturbation(int streams,int n,int bits,const uint64_t* q,
    const uint64_t* k,const uint8_t* v,const double* g,const double* e0,const double* e1,
    const int32_t* lengths,const int32_t* ends,const double* direction,double* linear,
    double* product,uint64_t* stats,int groups,const RosaTrainingOptions* options,
    const double* qz,const double* kz,const double* vz,double* ge0,double* ge1,double trust,double moment,int symmetric) {
    try {
        if(streams<0 || groups<=0 || streams%groups || !rosa_exact::training_shape(1,1,n,bits)
           || int64_t(n)*bits>std::numeric_limits<int>::max()/3 || !stats || bool(direction)!=bool(product))return 1;
        if(options && (!rosa_exact::training_options(options) || direction || !std::isfinite(trust) || trust<0.
                       || !std::isfinite(moment) || moment<0.))return 1;
        const size_t cells=size_t(n)*bits;
        if(!n || !streams)return 0;
        if(!q || !k || !v || !lengths || !ends || !g || !e0 || !e1 || !linear)return 1;
        if(options && (!qz || !kz || !vz || !ge0 || !ge1))return 1;
        for(size_t pos=0;pos<size_t(streams)*n;pos+=n)for(int t=0;t<n;++t) {
            int len=lengths[pos+t],end=ends[pos+t];
            if(len<0 || len>t || end < -1 || end>=t || len>end+1 || (len==0)!=(end<0))return 1;
        }
        using namespace rosa_differences;
        const int workers=thread_count(n,streams);
        // Split independent streams first. Within one stream, stripe
        // output rows across a bounded number of private indices and
        // divide the plane recurrence into disjoint ranges of bits.
        const int lanes=stream_lanes(workers,streams,n,bits);
        // Per-lane route storage grows with width while the density
        // of short random matches falls. Keep a minimum number of
        // rows in each slice, especially for first-only products.
        const int grain=(options || product?4:32)*bits*bits;
        const int routes=std::min(lanes,std::max(1,n/grain));
        // Plane work scales with n*bits^2. Its partitions do not need
        // a local route index, and can run alongside the route slices.
        const bool planes=options && moment && symmetric;
        const int plane_jobs=planes?int(uint64_t(n)*bits*bits/(256*1024)):0;
        const int parts=std::min(lanes,std::max(routes,plane_jobs));
        const int plane_parts=std::min(parts,bits);
        const int jobs=streams*parts;
        struct alignas(64) Partial {
            std::vector<double> d,hp;
            uint64_t count[4]{};
        };
        std::vector<Partial> partial(jobs);
        std::vector<PlaneInputs> shared(parts>1 && planes?streams:0);
        for(int s=0;s<int(shared.size());++s) {
            size_t a=size_t(s)*cells,emb=size_t(s%groups)*bits;
            shared[s].init(n,bits,v+a,e1+emb,g+a);
        }
        distribute(workers,jobs,[&](int job) {
            const int s=job/parts,lane=job%parts;
            const size_t pos=size_t(s)*n,a=s*cells,emb=size_t(s%groups)*bits;
            Partial& part=partial[job];
            if(lane && lane<routes) {
                part.d.resize(3*cells);
                if(product)part.hp.resize(3*cells);
            }
            double* out=lane?part.d.data():linear+3*a;
            double* hp=product?(lane?part.hp.data():product+3*a):nullptr;
            LocalModel model{};
            if(options)model={qz+a,kz+a,vz+a,options->tau,
                trust/rosa_exact::train_radius(e0+emb,e1+emb,bits),bool(symmetric)};
            if(lane<routes) {
                Stream sweep(n,bits,q+pos,k+pos,v+a,g+a,e0+emb,e1+emb,
                    direction?direction+3*a:nullptr,out,options?out:hp,part.count,options?&model:nullptr);
                sweep.run(lengths+pos,ends+pos,lane,routes);
            }
            if(options && lane<routes) {
                const double* logits[]={model.q,model.k,model.v};
                for(int i=0;i<3;++i)for(size_t j=0;j<cells;++j)
                    if(logits[i][j]>0.)out[i*cells+j]=-out[i*cells+j];
                if(!symmetric && moment && !lane)add_route_moment(n,bits,q+pos,k+pos,v+a,e1+emb,g+a,moment,out);
            }
            if(planes && lane<bits) {
                const int start=bits*lane/plane_parts,stop=bits*(lane+1)/plane_parts;
                PlaneInputs local;
                if(parts==1)local.init(n,bits,v+a,e1+emb,g+a);
                const auto& inputs=parts==1?local:shared[s];
                const size_t width=stop-start;
                if(lane>=routes) {
                    part.d.resize(2*n*width+cells);
                    out=part.d.data();
                }
                add_plane_moment(n,bits,q+pos,k+pos,e1+emb,inputs,out,start,stop,lane>=routes);
            }
        });
        // Fold partials in a fixed order. Embedding gradients are shared
        // across examples and are accumulated in original stream order.
        for(int s=0;s<streams;++s) {
            size_t pos=size_t(s)*n,a=s*cells,emb=size_t(s%groups)*bits;
            double* out=linear+3*a;
            for(int l=0;l<parts;++l) {
                const auto& part=partial[s*parts+l];
                for(int k=0;k<4;++k)stats[k]+=part.count[k];
                if(l>=routes) {
                    if(part.d.empty())continue;
                    int start=bits*l/plane_parts,stop=bits*(l+1)/plane_parts;
                    size_t width=stop-start;
                    for(int kind=0;kind<2;++kind)for(int t=0;t<n;++t)
                        for(size_t j=0;j<width;++j)out[kind*cells+t*bits+start+j]+=part.d[(kind*n+t)*width+j];
                    for(size_t j=0;j<cells;++j)out[2*cells+j]+=part.d[2*n*width+j];
                } else if(l) {
                    for(size_t j=0;j<3*cells;++j)out[j]+=part.d[j];
                    if(product)for(size_t j=0;j<3*cells;++j)product[3*a+j]+=part.hp[j];
                }
            }
            if(options) {
                for(int t=0;t<n;++t) {
                    const int end=ends[pos+t];
                    for(int j=0;j<bits;++j) {
                        const double adj=g[a+size_t(t)*bits+j];
                        if(end<0)ge0[emb+j]+=adj;
                        else ge1[emb+j]+=(2*int(v[a+size_t(end+1)*bits+j])-1)*adj;
                    }
                }
                const double* logits[]={qz+a,kz+a,vz+a};
                if(!options->logit_mode)for(int i=0;i<3;++i)for(size_t j=0;j<cells;++j) {
                    double& d=out[i*cells+j];
                    if(d!=0.)d=rosa_exact::train_chain(logits[i][j],0,d,*options);
                }
            }
        }
        return 0;
    } catch(const std::bad_alloc&) {return 2;}catch(...) {return 3;}
}

// Average unit votes over all accessible distance thresholds. Equal radii
// share the inclusive prefix. Infinity marks an immovable bit.
ROSA_EXPORT int rosa_exposures(int groups,int width,const double* radius,double* result) {
    if(groups<0 || width<0)return 1;
    if(!groups || !width)return 0;
    if(!radius || !result)return 1;
    struct Event {double radius;int index;};
    try {
        std::vector<Event> events;
        rosa_differences::CrossingOrder<Event> ordering;
        events.reserve(width);
        for(int s=0;s<groups;++s) {
            events.clear();
            const size_t offset=size_t(s)*width;
            for(int i=0;i<width;++i) {
                const double r=radius[offset+i];
                if(!(r>=0.))return 1;
                if(std::isfinite(r))events.push_back({std::abs(r),i});
                else result[offset+i]=0.;
            }
            ordering.order(events);
            double suffix=0.;
            for(size_t end=events.size();end;) {
                size_t start=end-1;
                while(start && events[start-1].radius==events[end-1].radius)--start;
                suffix+=double(end-start)/end;
                const double exposure=suffix/events.size();
                for(size_t i=start;i<end;++i)result[offset+events[i].index]=exposure;
                end=start;
            }
        }
        return 0;
    } catch(const std::bad_alloc&) {return 2;}catch(...) {return 3;}
}

#include "witness.h"

// Per-stream bit scores for the expected suffix witnesses. Output and
// embedding buffers are zero initialized by the caller.
ROSA_EXPORT int rosa_witness_credit(int streams,int groups,int n,int b,
    const uint64_t* q,const uint64_t* k,const uint8_t* v,const double* g,
    const double* amplitude,const int32_t* ends,double* out,double* ge0,
    double* ge1,uint64_t* counts) {
    try {
        if(!rosa_exact::training_shape(1,groups,n,b) || streams<0 ||
           streams%groups || !counts)return 1;
        if(!n || !streams)return 0;
        if(!q || !k || !v || !g || !amplitude || !ends || !out || !ge0 || !ge1)return 1;
        const size_t m=size_t(n)*b;
        struct Stats { uint64_t value[2]{}; };
        std::vector<Stats> work(streams);
        rosa_differences::distribute(rosa_differences::thread_count(n,streams),streams,[&](int s){
            const size_t pos=size_t(s)*n,base=pos*b,emb=size_t(s%groups)*b;
            rosa_witness::run(n,b,q+pos,k+pos,v+base,g+base,amplitude+emb,
                              out+3*base,work[s].value);
        });
        // Embeddings receive only the unmodified hard read's gradient.
        for(int s=0;s<streams;s++){
            const size_t base=size_t(s)*m,emb=size_t(s%groups)*b;
            for(int j=0;j<2;j++)counts[j]+=work[s].value[j];
            for(int t=0;t<n;t++){
                int r=ends[size_t(s)*n+t];
                if(r < -1 || r>=t)return 1;
                for(int j=0;j<b;j++){
                    double a=g[base+t*b+j];
                    if(r<0)ge0[emb+j]+=a;
                    else ge1[emb+j]+=a*(2*v[base+(r+1)*b+j]-1);
                }
            }
        }
        return 0;
    } catch(const std::bad_alloc&) {return 2;}catch(...) {return 3;}
}

#include "shift.h"

// Per-stream bit scores for the shared-shift law. Output and
// embedding buffers are zero initialized by the caller.
ROSA_EXPORT int rosa_shift_credit(int streams,int groups,int n,int b,
    const uint64_t* q,const uint64_t* k,const uint8_t* v,const double* g,
    const double* empty,const double* amplitude,const int32_t* ends,double* out,double* ge0,
    double* ge1,uint64_t* counts) {
    try {
        if(!rosa_exact::training_shape(1,groups,n,b) || streams<0 ||
           streams%groups || !counts)return 1;
        if(!n || !streams)return 0;
        if(!q || !k || !v || !g || !empty || !amplitude || !ends || !out || !ge0 || !ge1)return 1;
        // Shift scores access the cached ends in the worker loop.
        for(int s=0;s<streams;s++)for(int t=0;t<n;t++){
            const size_t i=size_t(s)*n+t;
            if(ends[i] < -1 || ends[i]>=t || (b<64 && ((q[i]|k[i])>>b)))return 1;
        }
        const size_t m=size_t(n)*b;
        struct Stats { uint64_t value[2]{}; };
        std::vector<Stats> work(streams);
        rosa_differences::distribute(rosa_differences::thread_count(n,streams),streams,[&](int s){
            const size_t pos=size_t(s)*n,base=pos*b,emb=size_t(s%groups)*b;
            rosa_shift::run(n,b,q+pos,k+pos,v+base,g+base,empty+emb,amplitude+emb,ends+pos,
                              out+3*base,work[s].value);
        });
        // Embeddings receive only the unmodified hard read's gradient.
        for(int s=0;s<streams;s++){
            const size_t base=size_t(s)*m,emb=size_t(s%groups)*b;
            for(int j=0;j<2;j++)counts[j]+=work[s].value[j];
            for(int t=0;t<n;t++){
                int r=ends[size_t(s)*n+t];
                for(int j=0;j<b;j++){
                    double a=g[base+t*b+j];
                    if(r<0)ge0[emb+j]+=a;
                    else ge1[emb+j]+=a*(2*v[base+(r+1)*b+j]-1);
                }
            }
        }
        return 0;
    } catch(const std::bad_alloc&) {return 2;}catch(...) {return 3;}
}

#include "projection_path.h"

// Positive result: record count. Zero: grow the caller-owned buffers.
// Negative: invalid arguments, non-finite endpoint or allocation failure.
ROSA_EXPORT int rosa_projection_path(int batch,int n,int c,int bits,
    const float* start,const float* end,int capacity,double* times,
    int32_t* rows,int32_t* prev,int8_t* signs,int64_t* counts) {
    try {
        if(batch<=0 || n<=0 || c<=0 || bits<1 || bits>64 || c%bits ||
           int64_t(batch)*n>std::numeric_limits<int>::max()/3/c ||
           capacity<batch*n || !start || !end || !times || !rows || !prev ||
           !signs || !counts) return -1;
        return rosa_path::trace(batch,n,c,bits,start,end,capacity,times,rows,prev,signs,counts);
    } catch(const std::bad_alloc&) {return -3;} catch(...) {return -4;}
}

#include "subset.h"

ROSA_EXPORT int rosa_subset_credit(int streams, int groups, int n, int b,
    const uint64_t* q, const uint64_t* k, const uint8_t* v, const double* g,
    const double* empty, const double* amplitude, const int32_t* ends,
    double* out, double* ge0, double* ge1) {
    try {
        if (!rosa_exact::training_shape(1,groups,n,b) || streams<0 || streams%groups ||
            !ge0 || !ge1) return 1;
        std::fill_n(ge0,size_t(groups)*b,0.);
        std::fill_n(ge1,size_t(groups)*b,0.);
        if (!streams || !n) return 0;
        if (!q || !k || !v || !g || !empty || !amplitude || !ends || !out) return 1;
        const size_t size = size_t(n)*b;
        if (!rosa_exact::finite_values(g,streams*size)) return 4;
        rosa_differences::distribute(rosa_differences::thread_count(n,streams),streams,[&](int s){
            size_t pos = size_t(s)*n, base = pos*b, emb = size_t(s%groups)*b;
            rosa_subset::scores(n,b,q+pos,k+pos,v+base,g+base,empty+emb,amplitude+emb,out+3*base);
        });
        for (int s = 0; s < streams; ++s) for (int t = 0; t < n; ++t) {
            int r = ends[size_t(s)*n+t];
            if (r < -1 || r >= t) return 1;
            size_t base = s*size, emb = size_t(s%groups)*b;
            for (int j = 0; j < b; ++j) {
                double a = g[base+t*b+j];
                if (r < 0) ge0[emb+j] += a;
                else ge1[emb+j] += a*(2*v[base+(r+1)*b+j]-1);
            }
        }
        return 0;
    } catch (const std::bad_alloc&) {return 2;} catch (...) {return 3;}
}
