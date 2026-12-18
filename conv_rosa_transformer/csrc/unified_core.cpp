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

#include "perturbation.h"
#include "route_moment.h"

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
        for(int s=0;s<streams;++s) {
            size_t pos=size_t(s)*n,a=s*cells,emb=size_t(s%groups)*bits;
            for(int t=0;t<n;++t) {
                int len=lengths[pos+t],end=ends[pos+t];
                if(len<0 || len>t || end < -1 || end>=t || len>end+1 || (len==0)!=(end<0))return 1;
            }
            rosa_differences::LocalModel model{};
            double* out=linear+3*a;
            if(options) {
                model={qz+a,kz+a,vz+a,options->tau,trust/rosa_exact::train_radius(e0+emb,e1+emb,bits),bool(symmetric)};
            }
            rosa_differences::Stream sweep(n,bits,q+pos,k+pos,v+a,g+a,e0+emb,e1+emb,
                direction?direction+3*a:nullptr,out,options?out:(product?product+3*a:nullptr),stats,options?&model:nullptr);
            sweep.run(lengths+pos,ends+pos);
            if(options) {
                for(int t=0;t<n;++t) {
                    const int end=ends[pos+t];
                    for(int j=0;j<bits;++j) {
                        const double adj=g[a+size_t(t)*bits+j];
                        if(end<0)ge0[emb+j]+=adj;
                        else ge1[emb+j]+=(2*int(v[a+size_t(end+1)*bits+j])-1)*adj;
                    }
                }
                const double* logits[]={model.q,model.k,model.v};
                for(int i=0;i<3;++i)for(size_t j=0;j<cells;++j) {
                    double& d=out[i*cells+j];
                    if(logits[i][j]>0.)d=-d;
                }
                if(moment)rosa_differences::add_route_moment(n,bits,q+pos,k+pos,v+a,e1+emb,g+a,moment,out);
                if(!options->logit_mode)for(int i=0;i<3;++i)for(size_t j=0;j<cells;++j) {
                    double& d=out[i*cells+j];
                    if(d!=0.)d=rosa_exact::train_chain(logits[i][j],0,d,*options);
                }
            }
        }
        return 0;
    } catch(const std::bad_alloc&) {return 2;}catch(...) {return 3;}
}

// z, credit: [rows,outputs], sensitivity: [rows,features].
// Each reachable bit casts one vote at its own crossing. All members of a
// tied group see the same inclusive prefix. No dense Jacobian is stored.
ROSA_EXPORT int rosa_crossings(int rows,int outputs,int features,const double* z,
    const double* credit,const double* sensitivity,double* result) {
    if(rows<0 || outputs<0 || features<0)return 1;
    if(!outputs || !features)return 0;
    if(!result || (rows && (!z || !credit || !sensitivity)))return 1;
    struct Event {double radius,vote;};
    try {
        std::vector<Event> events;
        events.reserve(rows);
        for(int j=0;j<outputs;++j)for(int i=0;i<features;++i) {
            events.clear();
            for(int t=0;t<rows;++t) {
                const double a=sensitivity[size_t(t)*features+i];
                if(!a)continue;
                const size_t p=size_t(t)*outputs+j;
                const double radius=std::abs(z[p]/a);
                if(!std::isfinite(radius) || (!radius && z[p]!=0.))return 1;
                events.push_back({radius,a>0.?credit[p]:-credit[p]});
            }
            std::sort(events.begin(),events.end(),[](Event a,Event b){return a.radius<b.radius;});
            double prefix=0.,sum=0.;
            size_t previous=0;
            for(size_t k=1;k<=events.size();++k) {
                prefix+=events[k-1].vote;
                if(k<events.size() && events[k-1].radius==events[k].radius)continue;
                sum+=(k-previous)*(prefix/k);
                previous=k;
            }
            result[size_t(j)*features+i]=events.empty()?0.:sum/events.size();
        }
        return 0;
    } catch(const std::bad_alloc&) {return 2;}catch(...) {return 3;}
}

// A feature column perturbs every output at the same relative radius.
// The coefficient for an event is the sum of reciprocal prefix sizes
// from its group to the end. Accumulate that sum backwards in one pass.
ROSA_EXPORT int rosa_column_crossings(int rows,int outputs,int features,const double* z,
    const double* credit,const double* sensitivity,double* result) {
    if(rows<0 || outputs<0 || features<0)return 1;
    if(!outputs || !features)return 0;
    if(!result || (rows && (!z || !credit || !sensitivity)))return 1;
    struct Event {double radius,vote;int output;};
    try {
        std::vector<Event> events;
        events.reserve(size_t(rows)*outputs);
        std::fill(result,result+size_t(outputs)*features,0.);
        for(int i=0;i<features;++i) {
            events.clear();
            for(int t=0;t<rows;++t) {
                const double a=sensitivity[size_t(t)*features+i];
                if(!a)continue;
                for(int j=0;j<outputs;++j) {
                    const size_t p=size_t(t)*outputs+j;
                    const double radius=std::abs(z[p]/a);
                    if(!std::isfinite(radius) || (!radius && z[p]!=0.))return 1;
                    events.push_back({radius,a>0.?credit[p]:-credit[p],j});
                }
            }
            if(events.empty())continue;
            std::sort(events.begin(),events.end(),[](Event a,Event b){return a.radius<b.radius;});
            double suffix=0.;
            for(size_t k=events.size();k;) {
                size_t begin=k-1;
                while(begin && events[begin-1].radius==events[k-1].radius)--begin;
                suffix+=double(k-begin)/k;
                for(size_t r=begin;r<k;++r) {
                    const Event& event=events[r];
                    result[size_t(event.output)*features+i]+=event.vote*suffix;
                }
                k=begin;
            }
            for(int j=0;j<outputs;++j)result[size_t(j)*features+i]*=double(outputs)/events.size();
        }
        return 0;
    } catch(const std::bad_alloc&) {return 2;}catch(...) {return 3;}
}
