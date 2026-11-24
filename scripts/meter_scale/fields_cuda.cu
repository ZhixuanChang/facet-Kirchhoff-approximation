// Time-domain separation of finite-transmitter and exterior-point Green legs.
// Build on the laboratory host with nvcc -O3 -arch=sm_120 -shared -Xcompiler -fPIC.
#include <cuda_runtime.h>
#include <cstdio>
#include <cmath>
#include <cstdint>

static double *surface = nullptr, *source = nullptr;
static float *coeff = nullptr;
static int2 *span = nullptr;
static int nodes, width;
static double fs;
static constexpr double c = 1500.;
static constexpr double scale = 1000. / (16.*3.14159265358979323846*3.14159265358979323846);
static char message[300];
#define CHECK(expr) do {cudaError_t er=(expr); if (er != cudaSuccess){snprintf(message,sizeof(message),"%s, line %d",cudaGetErrorString(er),__LINE__);return 1;}} while(0)
extern "C" const char* field_error(){return message;}

// Six-node cardinal Lagrange, support floor(t)-2 through floor(t)+3.
__device__ inline void lagrange(double fraction, double *weights){
    const double normalizer[6]={-1./120.,1./24.,-1./12.,1./12.,-1./24.,1./120.};
    #pragma unroll
    for(int j=0;j<6;j++){
        double product=normalizer[j];
        #pragma unroll
        for(int k=0;k<6;k++) if(k!=j) product*=fraction+2-k;
        weights[j]=product;
    }
}
__global__ void prepare(const double *geom, const double *tx, int nt, int ns,
                        double samp, int W, float *hist,int2 *bounds,int *fault){
    int s=blockIdx.x*blockDim.x+threadIdx.x;
    if(s>=ns) return;
    const double *p=geom+s*7;
    // All sources are near the aperture; the exact minimum is cheap to find.
    double lowest=1.e20;
    for(int t=0;t<nt;t++){
        const double *a=tx+t*6;
        double dx=p[0]-a[0],dy=p[1]-a[1],dz=p[2]-a[2];
        double r=sqrt(dx*dx+dy*dy+dz*dz);
        lowest=fmin(lowest, r/c + a[4]);
        if(a[5] == 1.) lowest=fmin(lowest,r/c);
    }
    int base=(int)floor(lowest*samp)-2;
    int last=0;
    for(int t=0;t<nt;t++){
        const double *a=tx+t*6;
        double dx=p[0]-a[0],dy=p[1]-a[1],dz=p[2]-a[2];
        double r=sqrt(dx*dx+dy*dy+dz*dz), cs=(dx*p[3]+dy*p[4]+dz*p[5])/r;
        for(int ev=0;ev<2;ev++){
            if(ev==0 && a[5]!=1.) continue;
            double time=(r/c+(ev==0?0.:a[4]))*samp;
            int start=(int)floor(time)-2-base;
            if(start<0 || start+6>W){atomicExch(fault,1);continue;}
            last=max(last,start+6);
            double w[6];lagrange(time-floor(time),w);
            double mag=a[3]/r*(ev==0?1.:1./128.);
            for(int i=0;i<6;i++){
                float *v=hist+((size_t(s)*W+start+i)*6+ev*3);
                v[0]+=(float)(mag*w[i]*(cs<0));
                v[1]+=(float)(mag*w[i]*cs);
                v[2]+=(float)(-mag*w[i]*cs/r);
            }
        }
    }
    bounds[s]=make_int2(base,last);
}

extern "C" int initialize(const double *geo,int ns,const double *tx,int nt,double sample,int W){
    nodes=ns;width=W;fs=sample;
    int *fault,hostfault=0;
    CHECK(cudaMalloc(&surface,size_t(ns)*7*sizeof(double)));
    CHECK(cudaMalloc(&source,size_t(nt)*6*sizeof(double)));
    CHECK(cudaMalloc(&coeff,size_t(ns)*W*6*sizeof(float)));
    CHECK(cudaMalloc(&span,size_t(ns)*sizeof(int2)));
    CHECK(cudaMalloc(&fault,sizeof(int)));
    CHECK(cudaMemcpy(surface,geo,size_t(ns)*7*sizeof(double),cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(source,tx,size_t(nt)*6*sizeof(double),cudaMemcpyHostToDevice));
    CHECK(cudaMemset(fault,0,sizeof(int)));
    CHECK(cudaMemset(coeff,0,size_t(ns)*W*6*sizeof(float)));
    prepare<<<(ns+127)/128,128>>>(surface,source,nt,ns,fs,width,coeff,span,fault);
    CHECK(cudaGetLastError());
    CHECK(cudaMemcpy(&hostfault,fault,sizeof(int),cudaMemcpyDeviceToHost));
    CHECK(cudaFree(fault));
    if(hostfault){snprintf(message,sizeof(message),"Source delay interval exceeds allocation");return 2;}
    return 0;
}

// A warp evaluates consecutive bins of one node. Each receive fractional shift
// uses the same interpolation weights for its node's six source coefficients.
__global__ void scatter(const double *geo,const float *src,const int2 *bounds,
                        int ns,int W,double samp,const double *obs,int count,int length,
                        double *hist,int *fault){
    int s=blockIdx.x*(blockDim.x/32)+threadIdx.x/32, lane=threadIdx.x%32;
    int o=blockIdx.y;
    if(s>=ns || o>=count) return;
    const double *p=geo+s*7,*q=obs+o*4;
    double dx=p[0]-q[0],dy=p[1]-q[1],dz=p[2]-q[2];
    double r=sqrt(dx*dx+dy*dy+dz*dz), cs=(dx*p[3]+dy*p[4]+dz*p[5])/r;
    double amp=scale*p[6]/r;
    double t=r/c*samp;
    int2 b=bounds[s];
    int start=(int)floor(t)-2+b.x-(int)q[3];
    if(start<0 || start+b.y+5>length){if(lane==0)atomicExch(fault,1);return;}
    double w[6];lagrange(t-floor(t),w);
    double *out=hist+size_t(o)*4*length;
    for(int i=lane; i<b.y+5; i+=32){
        for(int ev=0; ev<2; ev++){
            double h0=0,h1=0;
            #pragma unroll
            for(int k=0;k<6;k++){
                int j=i-k;
                if(j<0 || j>=b.y) continue;
                const float *a=src+((size_t(s)*W+j)*6+ev*3);
                h0+=w[k]*(cs*(-1./r)*a[0]+(cs<0)*a[2]);
                h1+=w[k]*(cs*a[0]+(cs<0)*a[1]);
            }
            if(h0) atomicAdd(out+(ev*2)*length+start+i,amp*h0);
            if(h1) atomicAdd(out+(ev*2+1)*length+start+i,amp*h1);
        }
    }
}

extern "C" int observe(const double *observers,int count,int n,double *out){
    double *q,*h;
    int *fault,hostfault=0;
    size_t bytes=size_t(count)*4*n*sizeof(double);
    CHECK(cudaMalloc(&q,count*4*sizeof(double)));
    CHECK(cudaMalloc(&h,bytes));
    CHECK(cudaMalloc(&fault,sizeof(int)));
    CHECK(cudaMemset(h,0,bytes)); CHECK(cudaMemset(fault,0,sizeof(int)));
    CHECK(cudaMemcpy(q,observers,count*4*sizeof(double),cudaMemcpyHostToDevice));
    dim3 grid((nodes+7)/8,count);
    scatter<<<grid,256>>>(surface,coeff,span,nodes,width,fs,q,count,n,h,fault);
    CHECK(cudaGetLastError());
    CHECK(cudaMemcpy(out,h,bytes,cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(&hostfault,fault,sizeof(int),cudaMemcpyDeviceToHost));
    CHECK(cudaFree(q));CHECK(cudaFree(h));CHECK(cudaFree(fault));
    if(hostfault){snprintf(message,sizeof(message),"Receive window truncates delayed paths");return 2;}
    return 0;
}
extern "C" int release(){
    CHECK(cudaFree(surface));CHECK(cudaFree(source));CHECK(cudaFree(coeff));CHECK(cudaFree(span));
    return 0;
}
