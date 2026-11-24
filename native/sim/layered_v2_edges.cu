#include "layered_v2_edges.cuh"
#include "layered_v2_spectral.cuh"
#include <algorithm>
#include <map>

namespace muss {
namespace {
template<class T> __global__ void edge_fields_kernel(V2RayView rays,const double* frequencies,std::size_t nf,V2Complex<T>* fields,int* error) {
    const auto count=rays.sources*rays.nodes*nf;
    for(std::size_t index=blockIdx.x*std::size_t(blockDim.x)+threadIdx.x;index<count;index+=std::size_t(gridDim.x)*blockDim.x) {
        const auto& ray=rays.typed<T>()[index/nf];
        if(ray.status) atomicMax(error,4);
        fields[index]=ray.amplitude*v2_phase(ray.tau,ray.attenuation,T(frequencies[index%nf]));
    }
}
struct EdgeGeometry { const double *tangent{},*basis{},*sector{}; };
template<class T> __device__ T pair_coefficient(V2RayView a,V2RayView b,EdgeGeometry edge,std::size_t edge_id,
    std::size_t ai,std::size_t bi,T rho,int material,int* error) {
    const auto ra=a.typed<T>()[ai],rb=b.typed<T>()[bi];const auto ma=a.masks[ai],mb=b.masks[bi];int status=0;
    const auto tangent=v2_read<T>(edge.tangent+3*edge_id),e0=v2_read<T>(edge.basis+6*edge_id),e1=v2_read<T>(edge.basis+6*edge_id+3);
    const auto value=v2_fringe(ra.directions_end*T(-1),rb.directions_end*T(-1),tangent,e0,e1,T(edge.sector[edge_id]),
        T(ma.lit0),T(ma.lit1),T(mb.lit0),T(mb.lit1),rho,material,bool(ma.canonical && mb.canonical),status);
    if(status) atomicMax(error,status);return value;
}
template<class T> __global__ void pair_kernel(V2RayView a,V2RayView b,EdgeGeometry edge,const std::int64_t* edge_ids,const std::int64_t* tx,
    std::size_t nb,std::size_t ne,std::size_t na,T rho,int material,T* output,int* error) {
    const auto nq=a.nodes,count=nb*ne*na*nq*na;
    for(std::size_t index=blockIdx.x*std::size_t(blockDim.x)+threadIdx.x;index<count;index+=std::size_t(gridDim.x)*blockDim.x) {
        const auto ia=index%na,node=(index/na)%nq,ib=(index/(na*nq))%na,receiver=(index/(na*nq*na))%ne,batch=index/(na*nq*na*ne);
        output[index]=pair_coefficient<T>(a,b,edge,edge_ids[node],(tx[batch]*na+ia)*nq+node,(receiver*na+ib)*nq+node,rho,material,error);
    }
}
template<class T> __global__ void edge_contract_kernel(V2RayView a,V2RayView b,const V2Complex<T>* ga,const V2Complex<T>* gb,
    EdgeGeometry edge,const std::int64_t* edge_ids,const double* weights,const double* aperture_weights,const std::int64_t* tx,
    std::size_t nb,std::size_t ne,std::size_t na,std::size_t nf,std::size_t slot,T rho,int material,V2Complex<T>* output,int* error,const T* pairs) {
    const auto count=nb*ne*nf,nq=a.nodes;
    for(std::size_t index=blockIdx.x*std::size_t(blockDim.x)+threadIdx.x;index<count;index+=std::size_t(gridDim.x)*blockDim.x) {
        const auto frequency=index%nf,receiver=(index/nf)%ne;
        const auto transmitter=tx[index/(ne*nf)];
        V2Complex<T> total;
        for(std::size_t ib=0;ib<na;++ib) {
            V2Complex<T> receiver_sum;
            for(std::size_t node=0;node<nq;++node) {
                const auto edge_id=edge_ids[node];
                const auto bi=(receiver*na+ib)*nq+node;
                V2Complex<T> source_sum;
                for(std::size_t ia=0;ia<na;++ia) {
                    const auto ai=(transmitter*na+ia)*nq+node;
                    const auto coefficient=pairs?pairs[(((index/nf)*na+ib)*nq+node)*na+ia]:pair_coefficient<T>(a,b,edge,edge_id,ai,bi,rho,material,error);
                    source_sum=source_sum+ga[ai*nf+frequency]*(coefficient*T(aperture_weights[ia]));
                }
                receiver_sum=receiver_sum+(source_sum*gb[bi*nf+frequency])*T(weights[node]);
            }
            total=total+receiver_sum*T(aperture_weights[ib]);
        }
        output[slot*count+index]=output[slot*count+index]+total;
    }
}
__global__ void edge_test_kernel(V2EdgeTestInput input,double* output,int* error) {
    int status=0;
    *output=v2_fringe(input.s,input.r,input.tangent,input.e0,input.e1,input.sector,input.cu[0],input.cu[1],input.cv[0],input.cv[1],input.rho,input.material,input.canonical,status);
    *error=status;
}
}
void check_v2_edge_error(int status) {
    if(status==1) throw std::invalid_argument("Unsupported along-edge grazing");
    if(status==2) throw std::invalid_argument("Direction outside the local canonical fluid sector");
    if(status==3) throw std::invalid_argument("Unmatched canonical pole; use a jointly matched fringe limit");
    if(status) throw std::runtime_error("Unknown V2 edge execution status");
}
template<class T> const T* edge_pair_cache(NativeV2Plan& plan,const V2NodeChunkView& input,std::size_t path,V2RayView a,V2RayView b) {
    if(!plan.controls->cache_edge_pairs || plan.current_chunk_key.empty()) return nullptr;
    const auto ne=plan.scene->elements,na=plan.scene->aperture_nodes,nb=plan.execution_tx.size();
    const auto& target=plan.scene->targets[input.target];const auto rho=plan.scene->real.at("layers")[3*target.layer+1];
    const auto prefix="target."+std::to_string(input.target)+".";
    EdgeGeometry geometry{static_cast<double*>(plan.existing_buffer(prefix+"edge_tangent")),static_cast<double*>(plan.existing_buffer(prefix+"edge_basis")),static_cast<double*>(plan.existing_buffer(prefix+"edge_sector"))};
    auto key="pair."+std::to_string(path)+"."+plan.current_chunk_key;
    for(auto value:plan.execution_tx) key+="."+std::to_string(value);
    const auto count=v2_mul(v2_mul(v2_mul(nb,ne),v2_mul(na,na)),input.nodes);bool hit=false;
    auto* pairs=static_cast<T*>(plan.cache_buffer(key,v2_mul(count,sizeof(T)),hit));
    if(hit) ++plan.counters.edge_pair_cache_hits;
    else {
        pair_kernel<T><<<static_cast<unsigned>(std::min<std::size_t>((count+127)/128,65535)),128,0,plan.stream->get()>>>(
            a,b,geometry,input.edge_ids,static_cast<std::int64_t*>(plan.existing_buffer("execution.tx")),nb,ne,na,T(rho),target.material,pairs,
            static_cast<int*>(plan.existing_buffer("execution.error")));
        cuda_check(cudaGetLastError(),"cache V2 aperture edge coefficients");++plan.counters.gpu_executions;
    }
    return pairs;
}
template<class T> void accumulate_edges(NativeV2Plan& plan,const V2NodeChunkView& input) {
    plan.note_stage<T>(V2Stage::Edges);plan.note_stage<T>(V2Stage::Accumulation);
    const auto ne=plan.scene->elements,na=plan.scene->aperture_nodes,nf=plan.execution_frequencies.size(),nb=plan.execution_tx.size();
    auto* frequencies=static_cast<double*>(plan.existing_buffer("execution.frequencies"));
    auto* aperture=static_cast<double*>(plan.existing_buffer("aperture_weights"));
    auto* tx=static_cast<std::int64_t*>(plan.existing_buffer("execution.tx"));
    auto* spectrum=static_cast<V2Complex<T>*>(plan.existing_buffer("execution.spectrum"));
    auto* error=static_cast<int*>(plan.existing_buffer("execution.error"));
    std::map<std::size_t,V2RayView> rays;std::map<std::size_t,V2Complex<T>*> fields;
    const auto count=v2_mul(v2_mul(v2_mul(ne,na),input.nodes),nf);
    for(auto route:v2_target_routes(plan,input.target)) {
        auto chunk=input;chunk.route=route;auto ray=trace_v2_chunk(plan,chunk);apply_v2_visibility(plan,chunk,ray);
        auto* field=static_cast<V2Complex<T>*>(plan.buffer("edge.fields."+std::to_string(route),v2_mul(count,sizeof(V2Complex<T>))));
        edge_fields_kernel<T><<<static_cast<unsigned>(std::min<std::size_t>((count+127)/128,65535)),128,0,plan.stream->get()>>>(ray,frequencies,nf,field,error);
        cuda_check(cudaGetLastError(),"launch V2 aperture edge fields");++plan.counters.gpu_executions;rays[route]=ray;fields[route]=field;
    }
    const auto outputs=v2_mul(v2_mul(nb,ne),nf);const auto& target=plan.scene->targets[input.target];
    const auto rho=plan.scene->real.at("layers")[3*target.layer+1];
    const auto prefix="target."+std::to_string(input.target)+".";
    EdgeGeometry geometry{static_cast<double*>(plan.existing_buffer(prefix+"edge_tangent")),static_cast<double*>(plan.existing_buffer(prefix+"edge_basis")),static_cast<double*>(plan.existing_buffer(prefix+"edge_sector"))};
    const auto& paths=plan.scene->index.at("paths");
    for(std::size_t path=0;path<plan.scene->paths;++path) if(paths[3*path+1]==input.target) {
        const auto a=paths[3*path],b=paths[3*path+2];
        const auto* pairs=edge_pair_cache<T>(plan,input,path,rays.at(a),rays.at(b));
        edge_contract_kernel<T><<<static_cast<unsigned>(std::min<std::size_t>((outputs+63)/64,65535)),64,0,plan.stream->get()>>>(
            rays.at(a),rays.at(b),fields.at(a),fields.at(b),geometry,input.edge_ids,input.weights,aperture,tx,nb,ne,na,nf,
            2*plan.scene->paths+path,T(rho),target.material,spectrum,error,pairs);
        cuda_check(cudaGetLastError(),"launch matched V2 edge contraction");++plan.counters.gpu_executions;
    }
}
const void* v2_edge_pair_cache(NativeV2Plan& plan,const V2NodeChunkView& chunk,std::size_t path,V2RayView a,V2RayView b) {
    return plan.precision==V2Precision::Mixed?static_cast<const void*>(edge_pair_cache<double>(plan,chunk,path,a,b)):edge_pair_cache<float>(plan,chunk,path,a,b);
}
void accumulate_v2_edges(NativeV2Plan& plan,const V2NodeChunkView& chunk) {
    if(plan.precision==V2Precision::Mixed) accumulate_edges<double>(plan,chunk);else accumulate_edges<float>(plan,chunk);
}

double test_v2_edge_kernel(const V2EdgeTestInput& input) {
    auto context=std::make_shared<DeviceContext>();OwnedStream stream(context);DeviceBuffer output(context,sizeof(double)),error(context,sizeof(int));
    edge_test_kernel<<<1,1,0,stream.get()>>>(input,output.as<double>(),error.as<int>());
    cuda_check(cudaGetLastError(),"launch V2 matched edge test");double result{};int status{};
    cuda_check(cudaMemcpyAsync(&result,output.data(),sizeof(double),cudaMemcpyDeviceToHost,stream.get()),"read V2 edge test value");
    cuda_check(cudaMemcpyAsync(&status,error.data(),sizeof(int),cudaMemcpyDeviceToHost,stream.get()),"read V2 edge test status");
    cuda_check(cudaStreamSynchronize(stream.get()),"finish V2 edge test");check_v2_edge_error(status);return result;
}
}
