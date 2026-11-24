#include "layered_v2_surface.cuh"
#include "layered_v2_spectral.cuh"
#include <algorithm>
#include <map>

namespace muss {
namespace {
template<class T> __global__ void fields_kernel(V2RayView rays,const double* normals,const double* frequencies,const double* weights,
    std::size_t ne,std::size_t na,std::size_t nf,V2SurfaceField<T>* fields,int* error) {
    const auto count=ne*rays.nodes*nf;
    for(std::size_t index=blockIdx.x*std::size_t(blockDim.x)+threadIdx.x;index<count;index+=std::size_t(gridDim.x)*blockDim.x) {
        auto k=index%nf,node=(index/nf)%rays.nodes,element=index/(nf*rays.nodes);
        const T f=T(frequencies[k]);auto normal=v2_read<T>(normals+3*node);
        V2SurfaceField<T> value;
        for(std::size_t aperture=0;aperture<na;++aperture) {
            const auto position=(element*na+aperture)*rays.nodes+node;
            const auto& ray=rays.typed<T>()[position];
            if(ray.status) { atomicMax(error,4);continue; }
            const auto phase=v2_phase(ray.tau,ray.attenuation,f);
            const auto g=ray.amplitude*phase;
            const auto da=ray.amplitude_gradient[0]*normal.x+ray.amplitude_gradient[1]*normal.y+ray.amplitude_gradient[2]*normal.z;
            const T dt=v2_dot(ray.time_gradient,normal),dl=v2_dot(ray.loss_gradient,normal);
            const auto dg=phase*(da+ray.amplitude*(V2Complex<T>{-dl*f,T(2)*v2_pi<T>()*dt*f}));
            const T w=T(weights[aperture]);
            value.g=value.g+g*w;value.dg=value.dg+dg*w;
            if(rays.masks[position].lit0) { value.lg=value.lg+g*w;value.ldg=value.ldg+dg*w; }
        }
        fields[index]=value;
    }
}
template<class T> __global__ void surface_kernel(const V2SurfaceField<T>* a,const V2SurfaceField<T>* b,const std::int64_t* tx,
    const double* weights,std::size_t nq,std::size_t nb,std::size_t ne,std::size_t nf,std::size_t slot,
    T rho,int material,V2Complex<T>* spectrum) {
    const auto count=nb*ne*nf;
    for(std::size_t index=blockIdx.x*std::size_t(blockDim.x)+threadIdx.x;index<count;index+=std::size_t(gridDim.x)*blockDim.x) {
        const auto k=index%nf,receiver=(index/nf)%ne;
        const auto transmitter=tx[index/(ne*nf)];
        V2Complex<T> total;
        for(std::size_t node=0;node<nq;++node) {
            auto left=a[(transmitter*nq+node)*nf+k],right=b[(receiver*nq+node)*nf+k];
            total=total+v2_ka(left,right,rho,material)*T(weights[node]);
        }
        spectrum[slot*count+index]=spectrum[slot*count+index]+total;
    }
}
__global__ void aperture_test_kernel(const V2Complex<double>* g,const V2Complex<double>* dg,const double* lit,
    const double* weights,std::size_t count,double rho,int material,V2Complex<double>* output) {
    V2SurfaceField<double> value;
    for(std::size_t j=0;j<count;++j) {
        value.g=value.g+g[j]*weights[j];value.dg=value.dg+dg[j]*weights[j];
        value.lg=value.lg+g[j]*(weights[j]*lit[j]);value.ldg=value.ldg+dg[j]*(weights[j]*lit[j]);
    }
    *output=v2_ka(value,value,rho,material);
}
#if MUSS_CPP_TEST_HOOKS
__global__ void pair_test_kernel(V2SurfaceField<double> a,V2SurfaceField<double> b,double rho,V2Complex<double>* out) {
    *out=v2_ka(a,b,rho,1);
}
#endif
}
template<class T> void accumulate_surface(NativeV2Plan& plan,const V2NodeChunkView& input) {
    plan.note_stage<T>(V2Stage::Surface);plan.note_stage<T>(V2Stage::Accumulation);
    const auto ne=plan.scene->elements,na=plan.scene->aperture_nodes,nf=plan.execution_frequencies.size(),nb=plan.execution_tx.size();
    auto* error=static_cast<int*>(plan.existing_buffer("execution.error"));
    auto* frequencies=static_cast<double*>(plan.existing_buffer("execution.frequencies"));
    auto* weights=static_cast<double*>(plan.existing_buffer("aperture_weights"));
    auto* tx=static_cast<std::int64_t*>(plan.existing_buffer("execution.tx"));
    auto* spectrum=static_cast<V2Complex<T>*>(plan.existing_buffer("execution.spectrum"));
    std::map<std::size_t,V2SurfaceField<T>*> fields;
    const auto count=v2_mul(v2_mul(ne,input.nodes),nf);
    for(auto route:v2_target_routes(plan,input.target)) {
        auto chunk=input;chunk.route=route;
        auto rays=trace_v2_chunk(plan,chunk);apply_v2_visibility(plan,chunk,rays);
        auto* field=static_cast<V2SurfaceField<T>*>(plan.buffer("surface.fields."+std::to_string(route),v2_mul(count,sizeof(V2SurfaceField<T>))));
        fields_kernel<T><<<static_cast<unsigned>(std::min<std::size_t>((count+127)/128,65535)),128,0,plan.stream->get()>>>(rays,chunk.normals,frequencies,weights,ne,na,nf,field,error);
        cuda_check(cudaGetLastError(),"launch V2 coherent surface fields");++plan.counters.gpu_executions;fields[route]=field;
    }
    const auto outputs=v2_mul(v2_mul(nb,ne),nf);const auto& target=plan.scene->targets[input.target];
    const auto rho=plan.scene->real.at("layers")[3*target.layer+1];
    const auto& paths=plan.scene->index.at("paths");
    for(std::size_t path=0;path<plan.scene->paths;++path) if(paths[3*path+1]==input.target) {
        surface_kernel<T><<<static_cast<unsigned>(std::min<std::size_t>((outputs+127)/128,65535)),128,0,plan.stream->get()>>>(
            fields.at(paths[3*path]),fields.at(paths[3*path+2]),tx,input.weights,input.nodes,nb,ne,nf,plan.scene->paths+path,T(rho),target.material,spectrum);
        cuda_check(cudaGetLastError(),"launch V2 KA contraction");++plan.counters.gpu_executions;
    }
}
void accumulate_v2_surface(NativeV2Plan& plan,const V2NodeChunkView& chunk) {
    if(plan.precision==V2Precision::Mixed) accumulate_surface<double>(plan,chunk);else accumulate_surface<float>(plan,chunk);
}
std::complex<double> test_v2_surface_aperture(const std::vector<std::complex<double>>& g,
    const std::vector<std::complex<double>>& dg,const std::vector<double>& lit,const std::vector<double>& weights,double rho,int material) {
    auto context=std::make_shared<DeviceContext>();OwnedStream stream(context);
    const auto count=g.size();DeviceBuffer a(context,count*16),b(context,count*16),l(context,count*8),w(context,count*8),out(context,16);
    cuda_check(cudaMemcpyAsync(a.data(),g.data(),count*16,cudaMemcpyHostToDevice,stream.get()),"upload surface test fields");
    cuda_check(cudaMemcpyAsync(b.data(),dg.data(),count*16,cudaMemcpyHostToDevice,stream.get()),"upload surface test derivatives");
    cuda_check(cudaMemcpyAsync(l.data(),lit.data(),count*8,cudaMemcpyHostToDevice,stream.get()),"upload surface test masks");
    cuda_check(cudaMemcpyAsync(w.data(),weights.data(),count*8,cudaMemcpyHostToDevice,stream.get()),"upload surface test weights");
    aperture_test_kernel<<<1,1,0,stream.get()>>>(a.as<V2Complex<double>>(),b.as<V2Complex<double>>(),l.as<double>(),w.as<double>(),count,rho,material,out.as<V2Complex<double>>());
    cuda_check(cudaGetLastError(),"launch surface aperture test");std::complex<double> result;
    cuda_check(cudaMemcpyAsync(&result,out.data(),16,cudaMemcpyDeviceToHost,stream.get()),"read surface aperture test");
    cuda_check(cudaStreamSynchronize(stream.get()),"finish surface aperture test");return result;
}
#if MUSS_CPP_TEST_HOOKS
std::complex<double> test_v2_surface_pair(std::complex<double> u,std::complex<double> du,std::complex<double> v,
    std::complex<double> dv,bool tx_lit,bool rx_lit,double rho) {
    auto context=std::make_shared<DeviceContext>();OwnedStream stream(context);DeviceBuffer output(context,16);
    V2SurfaceField<double> a,b;
    a.g={u.real(),u.imag()};a.dg={du.real(),du.imag()};a.lg=tx_lit?a.g:V2Complex<double>{};
    b.g={v.real(),v.imag()};b.dg={dv.real(),dv.imag()};b.lg=rx_lit?b.g:V2Complex<double>{};
    pair_test_kernel<<<1,1,0,stream.get()>>>(a,b,rho,output.as<V2Complex<double>>());
    cuda_check(cudaGetLastError(),"launch V2 rigid pair control");std::complex<double> result;
    cuda_check(cudaMemcpyAsync(&result,output.data(),16,cudaMemcpyDeviceToHost,stream.get()),"read V2 rigid pair control");
    cuda_check(cudaStreamSynchronize(stream.get()),"finish V2 rigid pair control");return result;
}
#endif
}
