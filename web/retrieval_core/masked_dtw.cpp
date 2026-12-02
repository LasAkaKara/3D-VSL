#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

static constexpr int D=76;
static constexpr int ENDS[]={32,72,76};
static constexpr double FACTORS[]={1.,16.,9.};

static inline void frame_cost(const float* q,const uint8_t* qm,const float* g,const uint8_t* gm,
    const double* qp,const double* gp,const double* metric,const double* importance,
    const double* neutral,double prior,double minimum,int modes,double* costs) {
    double delta[D],weight=0.;int observed=0;
    for(int c=0;c<D;++c) {
        const bool ok=qm[c]&&gm[c];
        delta[c]=ok?static_cast<double>(q[c])-g[c]:0.;
        if(ok){weight+=importance[c];++observed;}
    }
    weight=std::max(0.,std::min(1.,weight));
    if(modes&1) {
        double total=0.;int start=0;
        for(int b=0;b<3;++b) {
            double sum=0.;int count=0;const int size=ENDS[b]-start;
            for(int c=start;c<ENDS[b];++c)if(qm[c]&&gm[c]){sum+=delta[c]*delta[c];++count;}
            total+=(count?FACTORS[b]*sum*size/count:0.)+neutral[b]*(1.-static_cast<double>(count)/size);
            start=ENDS[b];
        }
        costs[0]=total;
    }
    if(modes&2) {
        double energy=0.;
        if(observed==D) {
            #pragma omp simd reduction(+:energy)
            for(int c=0;c<D;++c){const double d=qp[c]-gp[c];energy+=d*d;}
        } else {
            for(int i=0;i<D;++i)if(delta[i]!=0.) {
                const double* row=metric+i*D;double partial=0.;
                #pragma omp simd reduction(+:partial)
                for(int j=0;j<i;++j)partial+=row[j]*delta[j];
                energy+=delta[i]*(2*partial+row[i]*delta[i]);
            }
        }
        // Low overlap is uncertain, but its observed motion is still evidence.
        // A constant-only branch here made distinct visible poses indistinguishable.
        if(weight<minimum)costs[1]=std::max(0.,energy)/minimum+prior*(2.-weight/minimum);
        else costs[1]=std::max(0.,energy)/weight+prior*(1.-weight);
    }
}

extern "C" void masked_many(const float* q,const uint8_t* qm,const double* qp,int n,
    const float* g,const uint8_t* gm,const double* gp,const int64_t* offsets,int count,
    const double* metric,const double* importance,const double* neutral,double prior,
    double minimum,double fraction,int threads,int modes,double* output) {
    const double inf=std::numeric_limits<double>::infinity();
    #pragma omp parallel for num_threads(threads) schedule(dynamic,16)
    for(int candidate=0;candidate<count;++candidate) {
        const int m=offsets[candidate+1]-offsets[candidate];const int64_t base=offsets[candidate]*D;
        const int band=std::max({2,static_cast<int>(fraction*std::max(n,m)),static_cast<int>(std::ceil(static_cast<double>(m)/n))});
        std::vector<double> previous(2*(m+1),inf),current(2*(m+1),inf);
        previous[0]=0.;previous[m+1]=0.;
        for(int i=1;i<=n;++i) {
            std::fill(current.begin(),current.end(),inf);const double center=static_cast<double>(i)*m/n;
            const int lo=std::max(0,static_cast<int>(center-band)-1),hi=std::min(m,static_cast<int>(center+band)+1);
            for(int j=lo;j<hi;++j) {
                double c[2]={0.,0.};
                frame_cost(q+(i-1)*D,qm+(i-1)*D,g+base+j*D,gm+base+j*D,qp+(i-1)*D,gp+base+j*D,
                    metric,importance,neutral,prior,minimum,modes,c);
                for(int k=0;k<2;++k)if(modes&(1<<k)) {
                    const int s=k*(m+1)+j;
                    current[s+1]=c[k]+std::min({previous[s],previous[s+1],current[s]});
                }
            }
            previous.swap(current);
        }
        for(int k=0;k<2;++k)output[k*count+candidate]=(modes&(1<<k))?previous[k*(m+1)+m]/(n+m):inf;
    }
}
