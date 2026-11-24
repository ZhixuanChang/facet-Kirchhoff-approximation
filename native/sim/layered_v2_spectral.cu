#include "layered_v2_spectral.cuh"
#include "layered_v2_edges.cuh"
#include <algorithm>
#include <cfloat>
#include <cmath>
#include <set>

namespace muss {
namespace {
template<class T> __global__ void cast_spectrum(const V2Complex<T>* input,V2Complex<float>* output,std::size_t count,int* error) {
    for(std::size_t j=blockIdx.x*std::size_t(blockDim.x)+threadIdx.x;j<count;j+=std::size_t(gridDim.x)*blockDim.x) {
        auto value=input[j];
        if(!isfinite(value.real) || !isfinite(value.imag) || v2_abs(value.real)>T(FLT_MAX) || v2_abs(value.imag)>T(FLT_MAX)) {
            atomicMax(error,5);output[j]={0,0};
        } else output[j]={v2_float(value.real),v2_float(value.imag)};
    }
}
}
void begin_v2_spectral(NativeV2Plan& plan,std::vector<double> frequencies,std::vector<std::int64_t> tx) {
    plan.require_open();
    if(!plan.prepared || plan.execution_active) throw std::runtime_error("Facet V2 plan is unprepared or already executing");
    if(frequencies.empty() || frequencies.size()>plan.controls->frequency_block || tx.empty() || tx.size()>plan.controls->tx_block)
        throw std::invalid_argument("V2 query exceeds prepared block bounds");
    for(auto f:frequencies) if(!std::isfinite(f) || f<0 || f>plan.controls->frequencies.back()) throw std::invalid_argument("V2 query exceeds refined frequency band");
    std::set<std::int64_t> unique;
    for(auto value:tx) if(value<0 || value>=plan.scene->elements || !unique.insert(value).second) throw std::invalid_argument("Invalid or repeated V2 TX index");
    ContextScope scope(*plan.context);
    const auto count=v2_mul(v2_mul(v2_mul(3,plan.scene->paths),tx.size()),v2_mul(plan.scene->elements,frequencies.size()));
    const auto host_bytes=v2_add(v2_mul(frequencies.capacity(),sizeof(double)),v2_mul(tx.capacity(),sizeof(std::int64_t)));
    if(!plan.scratch_host_reservation) { plan.make_room(host_bytes);plan.workspace.add_host(host_bytes);plan.execution_host_bytes=host_bytes; }
    plan.execution_frequencies=std::move(frequencies);plan.execution_tx=std::move(tx);
    try {
        plan.upload("execution.frequencies",plan.execution_frequencies.data(),plan.execution_frequencies.size()*sizeof(double));
        plan.upload("execution.tx",plan.execution_tx.data(),plan.execution_tx.size()*sizeof(std::int64_t));
        auto* spectrum=plan.buffer("execution.spectrum",v2_mul(count,2*plan.scalar_bytes()));
        auto* error=plan.buffer("execution.error",sizeof(int));
        cuda_check(cudaMemsetAsync(spectrum,0,count*2*plan.scalar_bytes(),plan.stream->get()),"clear V2 spectral accumulator");
        cuda_check(cudaMemsetAsync(error,0,sizeof(int),plan.stream->get()),"clear V2 execution status");
        plan.execution_active=true;
        v2_test_failure("execute");
        if(!plan.controls->surface_only) accumulate_v2_background(plan);
    } catch(...) { abort_v2_execution(plan);throw; }
}
void check_v2_execution(NativeV2Plan& plan) {
    int status{};
    cuda_check(cudaMemcpyAsync(&status,plan.existing_buffer("execution.error"),sizeof(status),cudaMemcpyDeviceToHost,plan.stream->get()),"read V2 execution status");
    cuda_check(cudaStreamSynchronize(plan.stream->get()),"complete V2 execution stage");
    plan.counters.device_to_host_bytes+=sizeof(status);
    if(status==4) throw std::invalid_argument("Unsupported V2 propagation during execution");
    if(status==5) throw V2FloatingPointError("Facet V2 response output is nonfinite or exceeds float32 range");
    check_v2_edge_error(status);
}
void end_v2_spectral(NativeV2Plan& plan,std::complex<float>* output) {
    plan.require_open();
    if(!plan.execution_active) throw std::runtime_error("No active V2 spectral execution");
    ContextScope scope(*plan.context);
    const auto count=v2_mul(v2_mul(v2_mul(3,plan.scene->paths),plan.execution_tx.size()),v2_mul(plan.scene->elements,plan.execution_frequencies.size()));
    auto* result=static_cast<V2Complex<float>*>(plan.buffer("execution.cast",v2_mul(count,sizeof(V2Complex<float>))));
    auto launch=[&](auto scalar) {
        using T=decltype(scalar);
        cast_spectrum<T><<<static_cast<unsigned>(std::min<std::size_t>((count+127)/128,65535)),128,0,plan.stream->get()>>>(
            static_cast<V2Complex<T>*>(plan.existing_buffer("execution.spectrum")),result,count,static_cast<int*>(plan.existing_buffer("execution.error")));
    };
    if(plan.precision==V2Precision::Mixed) launch(double{});else launch(float{});
    cuda_check(cudaGetLastError(),"convert V2 public response");++plan.counters.gpu_executions;
    check_v2_execution(plan);
    const auto bytes=v2_mul(count,sizeof(V2Complex<float>));
    v2_test_failure("return");
    cuda_check(cudaMemcpyAsync(output,result,bytes,cudaMemcpyDeviceToHost,plan.stream->get()),"read owned V2 complex64 response");
    cuda_check(cudaStreamSynchronize(plan.stream->get()),"finish owned V2 response");
    plan.counters.device_to_host_bytes+=bytes;plan.counters.returned_bytes=bytes;
    abort_v2_execution(plan);
}
void abort_v2_execution(NativeV2Plan& plan) {
    if(plan.context) { ContextScope scope(*plan.context);if(plan.stream) cudaStreamSynchronize(plan.stream->get()); }
    plan.execution_active=false;
    std::vector<double>().swap(plan.execution_frequencies);std::vector<std::int64_t>().swap(plan.execution_tx);
    plan.workspace.remove_host(plan.execution_host_bytes);plan.execution_host_bytes=0;
}
std::vector<std::size_t> v2_target_routes(const NativeV2Plan& plan,std::size_t target) {
    std::set<std::size_t> routes;const auto& paths=plan.scene->index.at("paths");
    for(std::size_t j=0;j<plan.scene->paths;++j) if(paths[3*j+1]==target) { routes.insert(paths[3*j]);routes.insert(paths[3*j+2]); }
    return {routes.begin(),routes.end()};
}
}
