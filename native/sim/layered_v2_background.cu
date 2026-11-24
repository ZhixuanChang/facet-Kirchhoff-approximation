#include "layered_v2_spectral.cuh"
#include "layered_v2_spreading.cuh"
#include <algorithm>

namespace muss {
namespace {
__global__ void gather_sources(const double* apertures,const std::int64_t* tx,double* sources,std::size_t batch,std::size_t na) {
    const auto count=batch*na*3;
    for(std::size_t j=blockIdx.x*std::size_t(blockDim.x)+threadIdx.x;j<count;j+=std::size_t(gridDim.x)*blockDim.x)
        sources[j]=apertures[(tx[j/(na*3)]*na+(j/3)%na)*3+j%3];
}
template<class T> __global__ void background_response(const V2Ray<T>* rays,const double* weights,const double* frequencies,
    V2Complex<T>* response,std::size_t path,std::size_t batch,std::size_t receivers,std::size_t na,std::size_t nf,int* error) {
    const auto count=batch*receivers*nf;
    for(std::size_t j=blockIdx.x*std::size_t(blockDim.x)+threadIdx.x;j<count;j+=std::size_t(gridDim.x)*blockDim.x) {
        const auto k=j%nf,receiver=(j/nf)%receivers,b=j/(nf*receivers);
        V2Complex<T> sum{};
        for(std::size_t a=0;a<na;++a) for(std::size_t d=0;d<na;++d) {
            const auto& ray=rays[((b*na+a)*receivers+receiver)*na+d];
            if(ray.status) { atomicMax(error,4);continue; }
            const auto value=(ray.amplitude*v2_phase(ray.tau,ray.attenuation,T(frequencies[k])))*T(weights[a])*T(weights[d]);
            sum=sum+value;
        }
        if(!isfinite(sum.real) || !isfinite(sum.imag)) atomicMax(error,5);
        response[path*count+j]=sum;
    }
}
}
template<class T> void accumulate_background(NativeV2Plan& plan) {
    const auto& paths=plan.scene->index.at("paths");
    bool requested=false;for(std::size_t j=0;j<plan.scene->paths;++j) requested=requested || paths[3*j+1]<0;
    if(!requested) return;
    plan.note_stage<T>(V2Stage::Background);plan.note_stage<T>(V2Stage::Accumulation);
    const auto batch=plan.execution_tx.size(),receivers=plan.scene->elements,na=plan.scene->aperture_nodes,nf=plan.execution_frequencies.size();
    const auto ns=v2_mul(batch,na),nq=v2_mul(receivers,na);
    auto* sources=static_cast<double*>(plan.buffer("background.sources",v2_mul(v2_mul(ns,3),sizeof(double))));
    const auto* apertures=static_cast<double*>(plan.existing_buffer("aperture_points"));
    gather_sources<<<static_cast<unsigned>(std::min<std::size_t>((ns*3+127)/128,65535)),128,0,plan.stream->get()>>>(
        apertures,static_cast<std::int64_t*>(plan.existing_buffer("execution.tx")),sources,batch,na);
    cuda_check(cudaGetLastError(),"gather V2 background sources");++plan.counters.gpu_executions;
    const auto count=v2_mul(v2_mul(batch,receivers),nf);
    for(std::size_t path=0;path<plan.scene->paths;++path) {
        if(paths[3*path+1]>=0) continue;
        const auto route=static_cast<std::size_t>(paths[3*path]);
        const auto rays=trace_v2_pairs(plan,"background.rays."+std::to_string(route),route,sources,apertures,ns,nq);
        if(plan.spreading_active) { deposit_v2_background(plan,rays,path);continue; }
        background_response<T><<<static_cast<unsigned>(std::min<std::size_t>((count+127)/128,65535)),128,0,plan.stream->get()>>>(rays.typed<T>(),
            static_cast<double*>(plan.existing_buffer("aperture_weights")),static_cast<double*>(plan.existing_buffer("execution.frequencies")),
            static_cast<V2Complex<T>*>(plan.existing_buffer("execution.spectrum")),path,batch,receivers,na,nf,
            static_cast<int*>(plan.existing_buffer("execution.error")));
        cuda_check(cudaGetLastError(),"integrate V2 background aperture pairs");++plan.counters.gpu_executions;
    }
}
void accumulate_v2_background(NativeV2Plan& plan) {
    if(plan.precision==V2Precision::Mixed) accumulate_background<double>(plan);else accumulate_background<float>(plan);
}
}
