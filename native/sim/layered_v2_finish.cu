#include "layered_v2_finish.cuh"
#include "layered_v2_spectral.cuh"
#include "layered_v2_spreading.cuh"
#include <algorithm>
#include <cfloat>
#include <cmath>
#include <set>

namespace muss {
namespace {
unsigned grid(std::size_t count) { return static_cast<unsigned>(std::min<std::size_t>((count+127)/128,65535)); }
template<class T> __global__ void checked_cast(const T* source,float* destination,std::size_t count,int* error) {
    for(std::size_t j=blockIdx.x*std::size_t(blockDim.x)+threadIdx.x;j<count;j+=std::size_t(gridDim.x)*blockDim.x) {
        const auto value=source[j];
        if(!isfinite(value) || v2_abs(value)>T(FLT_MAX)) { atomicMax(error,5);destination[j]=0; }
        else destination[j]=v2_float(value);
    }
}
template<class T> __global__ void store_block(const V2Complex<T>* response,V2Complex<T>* full,
    const V2Complex<double>* pulse,const std::int64_t* active,std::size_t rows,std::size_t bins,std::size_t count,std::size_t first,int* error) {
    for(std::size_t j=blockIdx.x*std::size_t(blockDim.x)+threadIdx.x;j<rows*count;j+=std::size_t(gridDim.x)*blockDim.x) {
        auto value=response[j];value.imag=-value.imag;value=value*v2_complex<T>(pulse[first+j%count]);
        if(!isfinite(value.real) || !isfinite(value.imag)) atomicMax(error,5);
        full[(j/count)*bins+active[first+j%count]]=value;
    }
}
// All layouts here keep receiver and sample/frequency as their last two axes.
template<class T> __global__ void pack_inverse(const V2Complex<T>* full,V2Complex<T>* packed,V2Complex<T>* saved,
    std::size_t paths,std::size_t batch,std::size_t receivers,std::size_t bins,int mode,int* error) {
    const auto groups=mode==0?std::size_t(1):(mode==1?paths:3*paths),count=batch*groups*receivers*bins;
    for(std::size_t j=blockIdx.x*std::size_t(blockDim.x)+threadIdx.x;j<count;j+=std::size_t(gridDim.x)*blockDim.x) {
        const auto bin=j%bins,receiver=(j/bins)%receivers,group=(j/(bins*receivers))%groups,b=j/(bins*receivers*groups);
        V2Complex<T> value{};
        const auto terms=mode==0?3*paths:(mode==1?std::size_t(3):std::size_t(1));
        for(std::size_t term=0;term<terms;++term) {
            const auto slot=mode==0?term:(mode==1?term*paths+group:group);
            const auto input=full[((slot*batch+b)*receivers+receiver)*bins+bin];
            if(!isfinite(input.real) || !isfinite(input.imag)) atomicMax(error,5);
            value=value+input;
        }
        if(!isfinite(value.real) || !isfinite(value.imag)) atomicMax(error,5);
        if(saved) saved[j]=value;
        if(bin==0 || bin==bins-1) value.imag=0;
        packed[j]=value;
    }
}
template<class T> __global__ void crop_inverse(const T* full,T* cropped,std::size_t channels,std::size_t transform,std::size_t samples,int* error) {
    for(std::size_t j=blockIdx.x*std::size_t(blockDim.x)+threadIdx.x;j<channels*transform;j+=std::size_t(gridDim.x)*blockDim.x) {
        const auto value=full[j]/T(transform);
        if(!isfinite(value)) atomicMax(error,5);
        if(j%transform<samples) cropped[(j/transform)*samples+j%transform]=value;
    }
}
template<class T> __global__ void sum_mechanisms(const T* mechanisms,T* components,std::size_t paths,std::size_t batch,std::size_t length) {
    for(std::size_t j=blockIdx.x*std::size_t(blockDim.x)+threadIdx.x;j<batch*paths*length;j+=std::size_t(gridDim.x)*blockDim.x) {
        const auto b=j/(paths*length),offset=j%(paths*length);
        components[j]=(mechanisms[b*3*paths*length+offset]+mechanisms[(b*3+1)*paths*length+offset])+mechanisms[(b*3+2)*paths*length+offset];
    }
}
template<class T> __global__ void component_error(const T* total,const T* components,double* errors,std::size_t paths,std::size_t batch,std::size_t length) {
    const auto b=blockIdx.x*std::size_t(blockDim.x)+threadIdx.x;
    if(b>=batch) return;
    T numerator=0,denominator=0;
    for(std::size_t j=0;j<length;++j) {
        T sum=0;for(std::size_t p=0;p<paths;++p) sum+=components[(b*paths+p)*length+j];
        auto value=total[b*length+j];numerator=v2_hypot(numerator,value-sum);denominator=v2_hypot(denominator,value);
    }
    errors[b]=numerator/v2_max(denominator,v2_tiny<T>());
}
template<class T> __global__ void mechanism_norm(const T* mechanisms,double* norms,std::size_t groups,std::size_t length) {
    const auto group=blockIdx.x*std::size_t(blockDim.x)+threadIdx.x;
    if(group>=groups) return;
    T norm=0;for(std::size_t j=0;j<length;++j) norm=v2_hypot(norm,mechanisms[group*length+j]);
    norms[group]=norm;
}
template<class T> void inverse(NativeV2Plan& plan,V2SpectrumView view,int mode,const std::string& destination,V2Complex<T>* saved=nullptr) {
    const auto groups=mode==0?std::size_t(1):(mode==1?view.paths:3*view.paths);
    const auto channels=v2_mul(v2_mul(view.batch,view.receivers),groups),n=plan.controls->transform_nfft,samples=plan.controls->samples;
    auto* packed=static_cast<V2Complex<T>*>(plan.buffer("fft.packed",v2_mul(v2_mul(channels,view.bins),sizeof(V2Complex<T>))));
    auto* raw=static_cast<T*>(plan.buffer("fft.raw",v2_mul(v2_mul(channels,n),sizeof(T))));
    auto* cropped=static_cast<T*>(plan.buffer(destination,v2_mul(v2_mul(channels,samples),sizeof(T))));
    auto* error=static_cast<int*>(plan.existing_buffer("execution.error"));
    pack_inverse<T><<<grid(channels*view.bins),128,0,plan.stream->get()>>>(static_cast<V2Complex<T>*>(view.data),packed,saved,
        view.paths,view.batch,view.receivers,view.bins,mode,error);
    cuda_check(cudaGetLastError(),"pack V2 inverse spectrum");
    check_v2_execution(plan);
    const auto fft=plan.fft(channels);
    v2_test_failure("fft");
    if constexpr(std::is_same_v<T,float>) fft_check(cufftExecC2R(fft,reinterpret_cast<cufftComplex*>(packed),raw),"execute V2 float inverse FFT");
    else fft_check(cufftExecZ2D(fft,reinterpret_cast<cufftDoubleComplex*>(packed),raw),"execute V2 double inverse FFT");
    plan.note_stage<T>(V2Stage::FFT);
    ++plan.counters.fft_executions;
    crop_inverse<T><<<grid(channels*n),128,0,plan.stream->get()>>>(raw,cropped,channels,n,samples,error);
    cuda_check(cudaGetLastError(),"normalize and crop V2 RF");plan.counters.gpu_executions+=2;
}
template<class T> void convert(NativeV2Plan& plan,const char* source,const char* destination,std::size_t count) {
    auto* output=static_cast<float*>(plan.buffer(destination,v2_mul(count,sizeof(float))));
    checked_cast<T><<<grid(count),128,0,plan.stream->get()>>>(static_cast<T*>(plan.existing_buffer(source)),output,count,static_cast<int*>(plan.existing_buffer("execution.error")));
    cuda_check(cudaGetLastError(),"checked V2 output conversion");++plan.counters.gpu_executions;
}
}
void cast_v2_float(NativeV2Plan& plan,const double* source,float* destination,std::size_t count) {
    if(!count) return;
    checked_cast<<<grid(count),128,0,plan.stream->get()>>>(source,destination,count,static_cast<int*>(plan.existing_buffer("execution.error")));
    cuda_check(cudaGetLastError(),"checked V2 float32 conversion");++plan.counters.gpu_executions;
}
void begin_v2_fmc(NativeV2Plan& plan,std::vector<std::int64_t> tx,int outputs) {
    plan.require_open();
    if(!plan.prepared || plan.execution_active || plan.fmc_active) throw std::runtime_error("Facet V2 plan is unprepared or already executing");
    if(outputs<0 || outputs>7 || tx.empty() || tx.size()>plan.controls->tx_block) throw std::invalid_argument("Invalid FMC output mask or TX block");
    std::set<std::int64_t> unique;for(auto value:tx)
        if(value<0 || value>=plan.scene->elements || !unique.insert(value).second) throw std::invalid_argument("Invalid FMC TX index");
    ContextScope scope(*plan.context);
    const auto bytes=v2_mul(tx.capacity(),sizeof(std::int64_t));
    if(!plan.scratch_host_reservation) { plan.make_room(bytes);plan.workspace.add_host(bytes);plan.fmc_host_bytes=bytes; }
    plan.fmc_tx=std::move(tx);plan.fmc_next=0;plan.fmc_outputs=outputs;
    try {
        const auto count=v2_mul(v2_mul(v2_mul(3,plan.scene->paths),plan.fmc_tx.size()),v2_mul(plan.scene->elements,plan.controls->transform_nfft/2+1));
        auto* full=plan.buffer("fmc.full",v2_mul(count,2*plan.scalar_bytes()));
        cuda_check(cudaMemsetAsync(full,0,count*2*plan.scalar_bytes(),plan.stream->get()),"clear full V2 FMC spectrum");
        auto* error=plan.buffer("execution.error",sizeof(int));cuda_check(cudaMemsetAsync(error,0,sizeof(int),plan.stream->get()),"clear V2 FMC status");
        for(std::size_t target=0;!plan.controls->integration_chunk_size && target<plan.scene->targets.size();++target) for(auto route:v2_target_routes(plan,target)) for(auto kind:{"surface","edge"}) {
            const auto key="counts."+std::to_string(target)+"."+std::to_string(route)+"."+kind;
            auto bytes=v2_mul(v2_mul(plan.scene->elements,5),sizeof(std::uint64_t));
            cuda_check(cudaMemsetAsync(plan.buffer(key,bytes),0,bytes,plan.stream->get()),"clear V2 path diagnostics");
        }
        plan.fmc_active=true;
        if(v2_uses_spreading(*plan.scene,*plan.controls)) begin_v2_spreading(plan);
    } catch(...) { abort_v2_fmc(plan);throw; }
}
void store_v2_fmc_block(NativeV2Plan& plan,std::size_t first) {
    if(!plan.fmc_active || !plan.execution_active || first!=plan.fmc_next || plan.execution_tx!=plan.fmc_tx)
        throw std::runtime_error("Invalid V2 FMC block sequence");
    const auto count=plan.execution_frequencies.size();
    if(first>plan.controls->active.size() || count>plan.controls->active.size()-first) throw std::invalid_argument("V2 frequency block is out of range");
    for(std::size_t j=0;j<count;++j) if(plan.execution_frequencies[j]!=plan.controls->frequencies[first+j]) throw std::invalid_argument("V2 FMC frequency grid differs from preparation");
    ContextScope scope(*plan.context);
    const auto rows=v2_mul(v2_mul(v2_mul(3,plan.scene->paths),plan.fmc_tx.size()),plan.scene->elements);
    auto launch=[&](auto scalar) {
        using T=decltype(scalar);
        store_block<T><<<grid(rows*count),128,0,plan.stream->get()>>>(static_cast<V2Complex<T>*>(plan.existing_buffer("execution.spectrum")),
            static_cast<V2Complex<T>*>(plan.existing_buffer("fmc.full")),static_cast<V2Complex<double>*>(plan.existing_buffer("pulse")),
            static_cast<std::int64_t*>(plan.existing_buffer("active_indices")),rows,plan.controls->transform_nfft/2+1,count,first,
            static_cast<int*>(plan.existing_buffer("execution.error")));
    };
    if(plan.precision==V2Precision::Mixed) launch(double{});else launch(float{});
    cuda_check(cudaGetLastError(),"shape V2 FMC block");++plan.counters.gpu_executions;check_v2_execution(plan);
    plan.fmc_next+=count;abort_v2_execution(plan);
}
void abort_v2_fmc(NativeV2Plan& plan) {
    abort_v2_execution(plan);plan.fmc_active=false;plan.spreading_active=false;plan.fmc_next=0;
    std::vector<std::int64_t>().swap(plan.fmc_tx);plan.workspace.remove_host(plan.fmc_host_bytes);plan.fmc_host_bytes=0;
}
template<class T> void finish_fmc(NativeV2Plan& plan,V2SpectrumView view,int outputs) {
    ContextScope scope(*plan.context);
    const auto samples=plan.controls->samples,length=v2_mul(view.receivers,samples),total=v2_mul(view.batch,length);
    auto* saved=outputs&1?static_cast<V2Complex<T>*>(plan.buffer("finish.total",v2_mul(v2_mul(view.batch,view.receivers),v2_mul(view.bins,sizeof(V2Complex<T>))))):nullptr;
    inverse<T>(plan,view,0,"finish.rf_work",saved);
    if(outputs&4) {
        inverse<T>(plan,view,2,"finish.mechanism_work");
        auto* components=static_cast<T*>(plan.buffer("finish.component_work",v2_mul(v2_mul(total,view.paths),sizeof(T))));
        sum_mechanisms<T><<<grid(total*view.paths),128,0,plan.stream->get()>>>(static_cast<T*>(plan.existing_buffer("finish.mechanism_work")),components,view.paths,view.batch,length);
        cuda_check(cudaGetLastError(),"sum V2 mechanism waveforms");++plan.counters.gpu_executions;
        if(!plan.controls->integration_chunk_size) {
            auto* norms=static_cast<double*>(plan.buffer("finish.norms",v2_mul(v2_mul(view.batch,3*view.paths),sizeof(double))));
            mechanism_norm<T><<<grid(view.batch*3*view.paths),128,0,plan.stream->get()>>>(static_cast<T*>(plan.existing_buffer("finish.mechanism_work")),norms,view.batch*3*view.paths,length);
            cuda_check(cudaGetLastError(),"compute V2 mechanism norms");++plan.counters.gpu_executions;
        }
    } else if(outputs&2) inverse<T>(plan,view,1,"finish.component_work");
    if(outputs&6) {
        auto* errors=static_cast<double*>(plan.buffer("finish.errors",v2_mul(view.batch,sizeof(double))));
        component_error<T><<<grid(view.batch),128,0,plan.stream->get()>>>(static_cast<T*>(plan.existing_buffer("finish.rf_work")),
            static_cast<T*>(plan.existing_buffer("finish.component_work")),errors,view.paths,view.batch,length);
        cuda_check(cudaGetLastError(),"compute V2 component residual");++plan.counters.gpu_executions;
    }
    convert<T>(plan,"finish.rf_work","finish.rf32",total);
    if(outputs&1) convert<T>(plan,"finish.total","finish.spectrum32",v2_mul(v2_mul(view.batch,view.receivers),v2_mul(view.bins,2)));
    if(outputs&2) convert<T>(plan,"finish.component_work","finish.component32",v2_mul(total,view.paths));
    if(outputs&4) convert<T>(plan,"finish.mechanism_work","finish.mechanism32",v2_mul(total,3*view.paths));
    check_v2_execution(plan);
}
void finish_v2_fmc(NativeV2Plan& plan,V2SpectrumView view,int outputs) {
    if(plan.precision==V2Precision::Mixed) finish_fmc<double>(plan,view,outputs);else finish_fmc<float>(plan,view,outputs);
}
void download_v2_fmc(NativeV2Plan& plan,V2SpectrumView view,int outputs,V2OutputViews out) {
    ContextScope scope(*plan.context);plan.counters.returned_bytes=0;
    v2_test_failure("return");
    auto download=[&](const char* name,void* destination,std::size_t bytes) {
        cuda_check(cudaMemcpyAsync(destination,plan.existing_buffer(name),bytes,cudaMemcpyDeviceToHost,plan.stream->get()),"read owned V2 output");
        plan.counters.device_to_host_bytes+=bytes;plan.counters.returned_bytes+=bytes;
    };
    const auto real_bytes=v2_mul(v2_mul(v2_mul(view.batch,view.receivers),plan.controls->samples),sizeof(float));
    download("finish.rf32",out.rf,real_bytes);
    if(outputs&1) download("finish.spectrum32",out.spectrum,v2_mul(v2_mul(view.batch,view.receivers),v2_mul(view.bins,sizeof(std::complex<float>))));
    if(outputs&2) download("finish.component32",out.components,v2_mul(real_bytes,view.paths));
    if(outputs&4) {
        download("finish.mechanism32",out.mechanisms,v2_mul(real_bytes,3*view.paths));
        if(!plan.controls->integration_chunk_size) download("finish.norms",out.mechanism_norms,v2_mul(v2_mul(view.batch,3*view.paths),sizeof(double)));
    }
    if(outputs&6) download("finish.errors",out.relative_error,v2_mul(view.batch,sizeof(double)));
    cuda_check(cudaStreamSynchronize(plan.stream->get()),"finish owned V2 FMC outputs");
}
}
