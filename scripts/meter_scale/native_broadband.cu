// Homogeneous convex S kernel. Both port masks are applied at the actual
// aperture nodes. Histogram channels hold the constant and ik coefficients.
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstdio>

constexpr int shared_bins = 512;
constexpr int tile = 32768;
#ifdef METER_FP64
using Real=double;
#else
using Real=float;
#endif
extern "C" __declspec(dllexport) int scalar_bytes() {return sizeof(Real);}
struct Leg { Real lag, inverse_r, cosine; };

__global__ void prepare_legs(const double* surface, const double* ports, int np, int na,
                             int count, double fs, double t0, Leg* legs) {
    int q = blockIdx.x * blockDim.x + threadIdx.x;
    int ap = blockIdx.y;
    if (q >= count) return;
    const double* p = surface + 7*q;
    const double* a = ports + 3*ap;
    double x=p[0]-a[0], y=p[1]-a[1], z=p[2], r=sqrt(x*x+y*y+z*z);
    legs[ap*count+q] = {Real((r-750.*t0)*fs/1500.), Real(1./r),
                         Real((x*p[3]+y*p[4]+z*p[5])/r)};
}

__global__ void accumulate(const double* surface, const Leg* legs, const double* aw,
                           const int* starts, const int* bases, int groups, int first,
                           int np, int na, int count, int nh, Real* hist, int* invalid,
                           int source_only) {
    int tx=blockIdx.x, rx=blockIdx.y, group=blockIdx.z;
    if (rx<tx || group>=groups) return;
    __shared__ Real h0[shared_bins], h1[shared_bins];
    for(int j=threadIdx.x; j<shared_bins; j+=blockDim.x) h0[j]=h1[j]=0;
    __syncthreads();
    const int base=bases[group];
    for(int q=starts[group]-first+threadIdx.x; q<starts[group+1]-first; q+=blockDim.x) {
        double area = surface[7*q+6] * (1000./(16.*3.14159265358979323846*3.14159265358979323846));
        for (int a=0; a<(source_only ? 1 : na); ++a) {
            Leg s=legs[(tx*na+a)*count+q];
            for (int b=0; b<na; ++b) {
                Leg r=legs[(rx*na+b)*count+q];
                Real rt=(source_only || s.cosine<0 ? r.cosine : 0);
                Real tr=(!source_only && r.cosine<0 ? s.cosine : 0);
                if (rt==0 && tr==0) continue;
                Real amp=Real(area*(source_only ? 1. : aw[a])*aw[b])*s.inverse_r*r.inverse_r;
                Real constant=-amp*(rt*r.inverse_r+tr*s.inverse_r), slope=amp*(rt+tr);
                Real sample=(s.lag-Real(base)*.5f)+(r.lag-Real(base)*.5f);
                int index=int(floor(sample));
                if (index<2 || index+3>=shared_bins) { atomicExch(invalid,1); continue; }
                Real f=sample-index;
                const Real c[6]={-(f+1)*f*(f-1)*(f-2)*(f-3)/120.f,
                    (f+2)*f*(f-1)*(f-2)*(f-3)/24.f,
                    -(f+2)*(f+1)*(f-1)*(f-2)*(f-3)/12.f,
                    (f+2)*(f+1)*f*(f-2)*(f-3)/12.f,
                    -(f+2)*(f+1)*f*(f-1)*(f-3)/24.f,
                    (f+2)*(f+1)*f*(f-1)*(f-2)/120.f};
                #pragma unroll
                for(int j=0;j<6;++j) {
                    atomicAdd(h0+index+j-2,c[j]*constant);
                    atomicAdd(h1+index+j-2,c[j]*slope);
                }
            }
        }
    }
    __syncthreads();
    size_t offset=size_t(tx*np+rx)*2*nh;
    for(int j=threadIdx.x;j<shared_bins;j+=blockDim.x) {
        if(h0[j]==0 && h1[j]==0) continue;
        if(base+j<0 || base+j>=nh) {atomicExch(invalid,2); continue;}
        atomicAdd(hist+offset+base+j,h0[j]);
        atomicAdd(hist+offset+nh+base+j,h1[j]);
    }
}

// Each call owns all its allocations. CUDA errors are returned to the driver.
extern "C" __declspec(dllexport) int integrate(const double* surface,const double* ports,
        const double* weights,const int* starts,const int* bases,int ng,int np,int na,
        int nh,double fs,double t0,Real* output,size_t* peak_bytes,int source_only) {
    double *p=nullptr,*w=nullptr,*s=nullptr;
    Leg* l=nullptr;
    int *st=nullptr,*bs=nullptr,*flag=nullptr;
    Real* h=nullptr;
    cudaError_t error=cudaSuccess;
    int bad=0;
    size_t out_bytes=size_t(source_only ? 1 : np)*np*2*nh*sizeof(Real);
    size_t free_bytes=0,total_bytes=0;
    #define CHECK(call) if((error=(call))!=cudaSuccess) goto cleanup
    CHECK(cudaMemGetInfo(&free_bytes,&total_bytes));
    *peak_bytes=out_bytes+tile*(7*sizeof(double)+size_t(np)*na*sizeof(Leg))+
                np*na*3*sizeof(double)+na*sizeof(double)+(2*ng+2)*sizeof(int);
    if(*peak_bytes>size_t(2)*1024*1024*1024 || *peak_bytes+128*1024*1024>free_bytes)
        return int(cudaErrorMemoryAllocation);
    CHECK(cudaMalloc(&p,np*na*3*sizeof(double))); CHECK(cudaMalloc(&w,na*sizeof(double)));
    CHECK(cudaMalloc(&s,tile*7*sizeof(double))); CHECK(cudaMalloc(&l,size_t(tile)*np*na*sizeof(Leg)));
    CHECK(cudaMalloc(&st,(ng+1)*sizeof(int))); CHECK(cudaMalloc(&bs,ng*sizeof(int)));
    CHECK(cudaMalloc(&flag,sizeof(int))); CHECK(cudaMemset(flag,0,sizeof(int)));
    CHECK(cudaMalloc(&h,out_bytes)); CHECK(cudaMemset(h,0,out_bytes));
    CHECK(cudaMemcpy(p,ports,np*na*3*sizeof(double),cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(w,weights,na*sizeof(double),cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(st,starts,(ng+1)*sizeof(int),cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(bs,bases,ng*sizeof(int),cudaMemcpyHostToDevice));
    for(int g=0;g<ng;) {
        int end=g+1;
        while(end<ng && starts[end+1]-starts[g]<=tile) ++end;
        int count=starts[end]-starts[g];
        if(count>tile){bad=3;goto cleanup;}
        CHECK(cudaMemcpy(s,surface+7*starts[g],count*7*sizeof(double),cudaMemcpyHostToDevice));
        prepare_legs<<<dim3((count+255)/256,np*na),256>>>(s,p,np,na,count,fs,t0,l);
        CHECK(cudaGetLastError());
        accumulate<<<dim3(source_only ? 1 : np,np,end-g),128>>>(
            s,l,w,st+g,bs+g,end-g,starts[g],np,na,count,nh,h,flag,source_only);
        CHECK(cudaGetLastError());
        g=end;
    }
    CHECK(cudaMemcpy(&bad,flag,sizeof(int),cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(output,h,out_bytes,cudaMemcpyDeviceToHost));
cleanup:
    cudaFree(p);cudaFree(w);cudaFree(s);cudaFree(l);cudaFree(st);cudaFree(bs);cudaFree(h);cudaFree(flag);
    if(error!=cudaSuccess) fprintf(stderr,"CUDA broadband error: %s\n",cudaGetErrorString(error));
    return bad ? -bad : int(error);
}
