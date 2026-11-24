#include "layered_v2_spreading.cuh"
#include "layered_v2_spectral.cuh"
#include "layered_v2_edges.cuh"
#include <algorithm>
#include <map>

namespace muss {
namespace {
unsigned grid(std::size_t count) { return static_cast<unsigned>(std::min<std::size_t>((count+127)/128,65535)); }
template<class T> __device__ T rounded_down(T x) { if constexpr(std::is_same_v<T,float>) return floorf(x);else return floor(x); }
template<class T> __global__ void table_kernel(T* table,int order) {
    const int count=4100*order;
    for(int index=blockIdx.x*blockDim.x+threadIdx.x;index<count;index+=gridDim.x*blockDim.x) {
        const int row=index/order,j=index%order,offset=-order/2+1+j;
        const T fraction=T(row-1)/T(4096);T value=T(1);
        for(int m=0;m<order;++m) if(m!=j) value*=(fraction-T(-order/2+1+m))/T(offset-(-order/2+1+m));
        table[index]=value;
    }
}
template<class T> __device__ void deposit(T coordinate,V2Complex<T> constant,V2Complex<T> slope,
    const T* table,int order,std::size_t length,V2Complex<T>* train,V2Complex<T>* derivative,int* error) {
    if(!isfinite(coordinate) || !isfinite(constant.real) || !isfinite(constant.imag) || !isfinite(slope.real) || !isfinite(slope.imag)
        || coordinate<T(-9223372036854775808.0) || coordinate>=T(9223372036854775808.0)) { atomicMax(error,5);return; }
    if(constant.real==T(0) && constant.imag==T(0) && slope.real==T(0) && slope.imag==T(0)) return;
    const T cell=rounded_down(coordinate),fine=(coordinate-cell)*T(4096);const int base=int(fine);const T t=fine-T(base);
    const T wm=-t*(t-T(1))*(t-T(2))/T(6),w0=(t+T(1))*(t-T(1))*(t-T(2))/T(2);
    const T w1=-(t+T(1))*t*(t-T(2))/T(2),w2=(t+T(1))*t*(t-T(1))/T(6);
    const auto period=static_cast<long long>(cell)%static_cast<long long>(length);
    for(int j=0;j<order;++j) {
        const T weight=((wm*table[base*order+j]+w0*table[(base+1)*order+j])+w1*table[(base+2)*order+j])+w2*table[(base+3)*order+j];
        auto location=(period-order/2+1+j)%static_cast<long long>(length);if(location<0) location+=length;
        train[location]=train[location]+constant*weight;
        derivative[location]=derivative[location]+slope*weight;
    }
}
struct EdgeGeometry { const double *tangent{},*basis{},*sector{}; };
template<class T,bool Edge> __global__ void target_deposit(V2NodeChunkView chunk,V2RayView a,V2RayView b,EdgeGeometry edge,
    const T* pairs,const double* aperture,const std::int64_t* tx,std::size_t batch,std::size_t receivers,std::size_t na,
    std::size_t slot,T rho,int material,T fs,std::size_t auxiliary,std::size_t length,const T* table,int order,
    V2Complex<T>* train,V2Complex<T>* derivative,int* error) {
    const auto count=batch*receivers;
    for(std::size_t row=blockIdx.x*std::size_t(blockDim.x)+threadIdx.x;row<count;row+=std::size_t(gridDim.x)*blockDim.x) {
        const auto transmitter=tx[row/receivers];const auto receiver=row%receivers;
        auto* c=train+(slot*count+row)*length;auto* d=derivative+(slot*count+row)*length;
        for(std::size_t ia=0;ia<na;++ia) for(std::size_t ib=0;ib<na;++ib) for(std::size_t q=0;q<chunk.nodes;++q) {
            const auto ai=(transmitter*na+ia)*chunk.nodes+q,bi=(receiver*na+ib)*chunk.nodes+q;
            const auto ra=a.typed<T>()[ai],rb=b.typed<T>()[bi];const auto ma=a.masks[ai],mb=b.masks[bi];
            if(ra.status || rb.status) { atomicMax(error,4);continue; }
            const auto u=ra.amplitude,v=rb.amplitude;V2Complex<T> constant,slope;
            if constexpr(Edge) {
                T coefficient;
                if(pairs) coefficient=pairs[((row*na+ib)*chunk.nodes+q)*na+ia];
                else {
                    const auto id=chunk.edge_ids[q];int status=0;
                    coefficient=v2_fringe(ra.directions_end*T(-1),rb.directions_end*T(-1),v2_read<T>(edge.tangent+3*id),
                        v2_read<T>(edge.basis+6*id),v2_read<T>(edge.basis+6*id+3),T(edge.sector[id]),
                        T(ma.lit0),T(ma.lit1),T(mb.lit0),T(mb.lit1),rho,material,bool(ma.canonical && mb.canonical),status);
                    if(status) atomicMax(error,status);
                }
                constant=(u*coefficient)*v;
            } else {
                (void)edge;(void)pairs;
                const auto normal=v2_read<T>(chunk.normals+3*q);
                const auto au=ra.amplitude_gradient[0]*normal.x+ra.amplitude_gradient[1]*normal.y+ra.amplitude_gradient[2]*normal.z;
                const auto av=rb.amplitude_gradient[0]*normal.x+rb.amplitude_gradient[1]*normal.y+rb.amplitude_gradient[2]*normal.z;
                const T tu=v2_dot(ra.time_gradient,normal),tv=v2_dot(rb.time_gradient,normal),cu=ma.lit0,cv=mb.lit0;
                constant=material?((u*cu)*av+(v*cv)*au)/rho:((v*cu)*au+(u*cv)*av)*T(-1)/rho;
                slope=((V2Complex<T>{T(0),(material?T(2):T(-2))*v2_pi<T>()}*u)*v)
                    *(material?(cu*tv+cv*tu):(cu*tu+cv*tv))/rho;
            }
            const T weight=(T(aperture[ia])*T(aperture[ib]))*T(chunk.weights[q]);
            deposit((ra.tau+rb.tau)*(T(auxiliary)*fs),constant*weight,slope*weight,table,order,length,c,d,error);
        }
    }
}
template<class T> __global__ void background_deposit(V2RayView rays,const double* aperture,std::size_t batch,std::size_t receivers,std::size_t na,
    std::size_t path,T fs,std::size_t auxiliary,std::size_t length,const T* table,int order,
    V2Complex<T>* train,V2Complex<T>* derivative,int* error) {
    const auto count=batch*receivers;
    for(std::size_t row=blockIdx.x*std::size_t(blockDim.x)+threadIdx.x;row<count;row+=std::size_t(gridDim.x)*blockDim.x) {
        const auto tx=row/receivers,rx=row%receivers;
        for(std::size_t a=0;a<na;++a) for(std::size_t b=0;b<na;++b) {
            const auto ray=rays.typed<T>()[((tx*na+a)*receivers+rx)*na+b];
            if(ray.status) { atomicMax(error,4);continue; }
            deposit(ray.tau*(T(auxiliary)*fs),ray.amplitude*(T(aperture[a])*T(aperture[b])),V2Complex<T>{},table,order,length,
                train+(path*count+row)*length,derivative+(path*count+row)*length,error);
        }
    }
}
template<class T> __global__ void finite_trains(const V2Complex<T>* train,const V2Complex<T>* derivative,std::size_t count,int* error) {
    for(std::size_t j=blockIdx.x*std::size_t(blockDim.x)+threadIdx.x;j<count;j+=std::size_t(gridDim.x)*blockDim.x)
        if(!isfinite(train[j].real) || !isfinite(train[j].imag) || !isfinite(derivative[j].real) || !isfinite(derivative[j].imag)) atomicMax(error,5);
}
template<class T> __device__ V2Complex<T> mix_trains(const V2Complex<T>* train,const V2Complex<T>* derivative,std::size_t index,T frequency) {
    return train[index]+derivative[index]*frequency;
}
template<class T> __global__ void gather_spectrum(const V2Complex<T>* train,const V2Complex<T>* derivative,const std::int64_t* active,
    const double* frequencies,const V2Complex<double>* pulse,std::size_t rows,std::size_t length,std::size_t nf,std::size_t bins,
    V2Complex<T>* full,int* error) {
    for(std::size_t j=blockIdx.x*std::size_t(blockDim.x)+threadIdx.x;j<rows*nf;j+=std::size_t(gridDim.x)*blockDim.x) {
        const auto k=j%nf;const auto bin=active[k];auto value=mix_trains(train,derivative,(j/nf)*length+bin,T(frequencies[k]));
        value.imag=-value.imag;value=value*v2_complex<T>(pulse[k]);
        if(!isfinite(value.real) || !isfinite(value.imag)) atomicMax(error,5);
        full[(j/nf)*bins+bin]=value;
    }
}
template<class T> void inverse_trains(NativeV2Plan& plan,std::size_t rows,std::size_t length) {
    auto* c=static_cast<V2Complex<T>*>(plan.existing_buffer("spreading.constant"));
    auto* d=static_cast<V2Complex<T>*>(plan.existing_buffer("spreading.slope"));
    auto* error=static_cast<int*>(plan.existing_buffer("execution.error"));const auto count=v2_mul(rows,length);
    finite_trains<T><<<grid(count),128,0,plan.stream->get()>>>(c,d,count,error);cuda_check(cudaGetLastError(),"check V2 deposited trains");
    check_v2_execution(plan);
    const auto fft=plan.complex_fft(rows,length);
    for(auto* train:{c,d}) {
        v2_test_failure("fft");
        if constexpr(std::is_same_v<T,float>) fft_check(cufftExecC2C(fft,reinterpret_cast<cufftComplex*>(train),reinterpret_cast<cufftComplex*>(train),CUFFT_INVERSE),"transform V2 float train");
        else fft_check(cufftExecZ2Z(fft,reinterpret_cast<cufftDoubleComplex*>(train),reinterpret_cast<cufftDoubleComplex*>(train),CUFFT_INVERSE),"transform V2 double train");
        plan.note_stage<T>(V2Stage::FFT);
    }
    plan.counters.fft_executions+=2;
    // cuFFT's unnormalized inverse equals numpy.ifft(train) multiplied by length.
    finite_trains<T><<<grid(count),128,0,plan.stream->get()>>>(c,d,count,error);cuda_check(cudaGetLastError(),"check V2 auxiliary FFT values");
    plan.counters.gpu_executions+=2;check_v2_execution(plan);
}
template<class T> void initialize_trains(NativeV2Plan& plan,std::size_t rows,std::size_t length,int order) {
    const auto bytes=v2_mul(v2_mul(rows,length),sizeof(V2Complex<T>));
    for(auto name:{"spreading.constant","spreading.slope"}) cuda_check(cudaMemsetAsync(plan.buffer(name,bytes),0,bytes,plan.stream->get()),"clear V2 temporal train");
    auto* table=static_cast<T*>(plan.buffer("spreading.table",v2_mul(4100*order,sizeof(T))));
    table_kernel<<<grid(4100*order),128,0,plan.stream->get()>>>(table,order);
    cuda_check(cudaGetLastError(),"build V2 interpolation table");++plan.counters.gpu_executions;plan.note_stage<T>(V2Stage::InterpolationTable);
}
}
void begin_v2_spreading(NativeV2Plan& plan) {
    const auto rows=v2_mul(v2_mul(3*plan.scene->paths,plan.fmc_tx.size()),plan.scene->elements),length=v2_mul(plan.auxiliary_factor,plan.controls->transform_nfft);
    plan.execution_tx=plan.fmc_tx;plan.upload("execution.tx",plan.execution_tx.data(),plan.execution_tx.size()*sizeof(std::int64_t));
    if(plan.precision==V2Precision::Mixed) initialize_trains<double>(plan,rows,length,plan.controls->temporal_order);
    else initialize_trains<float>(plan,rows,length,plan.controls->temporal_order);
    plan.execution_active=true;plan.spreading_active=true;v2_test_failure("execute");
    if(!plan.controls->surface_only) accumulate_v2_background(plan);
    check_v2_execution(plan);
}
template<class T> void deposit_background(NativeV2Plan& plan,V2RayView rays,std::size_t path) {
    const auto count=v2_mul(plan.fmc_tx.size(),plan.scene->elements);
    background_deposit<T><<<grid(count),128,0,plan.stream->get()>>>(rays,static_cast<double*>(plan.existing_buffer("aperture_weights")),
        plan.fmc_tx.size(),plan.scene->elements,plan.scene->aperture_nodes,path,T(plan.controls->fs),plan.auxiliary_factor,
        v2_mul(plan.auxiliary_factor,plan.controls->transform_nfft),static_cast<T*>(plan.existing_buffer("spreading.table")),plan.controls->temporal_order,
        static_cast<V2Complex<T>*>(plan.existing_buffer("spreading.constant")),static_cast<V2Complex<T>*>(plan.existing_buffer("spreading.slope")),
        static_cast<int*>(plan.existing_buffer("execution.error")));
    cuda_check(cudaGetLastError(),"deposit V2 background delays");++plan.counters.gpu_executions;plan.note_stage<T>(V2Stage::Deposition);
}
template<class T> void deposit_chunk(NativeV2Plan& plan,const V2NodeChunkView& input) {
    std::map<std::size_t,V2RayView> rays;
    for(auto route:v2_target_routes(plan,input.target)) {
        auto chunk=input;chunk.route=route;auto view=trace_v2_chunk(plan,chunk);apply_v2_visibility(plan,chunk,view);rays[route]=view;
    }
    const auto& target=plan.scene->targets[input.target];const auto rho=plan.scene->real.at("layers")[3*target.layer+1];
    const auto prefix="target."+std::to_string(input.target)+".";const auto& paths=plan.scene->index.at("paths");
    EdgeGeometry edges{static_cast<double*>(plan.existing_buffer(prefix+"edge_tangent")),static_cast<double*>(plan.existing_buffer(prefix+"edge_basis")),static_cast<double*>(plan.existing_buffer(prefix+"edge_sector"))};
    const auto batch=plan.fmc_tx.size(),receivers=plan.scene->elements,na=plan.scene->aperture_nodes,length=v2_mul(plan.auxiliary_factor,plan.controls->transform_nfft);
    for(std::size_t path=0;path<plan.scene->paths;++path) if(paths[3*path+1]==input.target) {
        const auto a=rays.at(paths[3*path]),b=rays.at(paths[3*path+2]);
        const auto* pairs=input.edge?static_cast<const T*>(v2_edge_pair_cache(plan,input,path,a,b)):nullptr;
        auto launch=[&](auto edge) {
            target_deposit<T,decltype(edge)::value><<<grid(batch*receivers),128,0,plan.stream->get()>>>(input,a,b,edges,pairs,
                static_cast<double*>(plan.existing_buffer("aperture_weights")),static_cast<std::int64_t*>(plan.existing_buffer("execution.tx")),batch,receivers,na,
                (input.edge?2:1)*plan.scene->paths+path,T(rho),target.material,T(plan.controls->fs),plan.auxiliary_factor,length,
                static_cast<T*>(plan.existing_buffer("spreading.table")),plan.controls->temporal_order,
                static_cast<V2Complex<T>*>(plan.existing_buffer("spreading.constant")),static_cast<V2Complex<T>*>(plan.existing_buffer("spreading.slope")),
                static_cast<int*>(plan.existing_buffer("execution.error")));
        };
        if(input.edge) launch(std::true_type{});else launch(std::false_type{});
        cuda_check(cudaGetLastError(),"deposit V2 target delays");++plan.counters.gpu_executions;plan.note_stage<T>(V2Stage::Deposition);plan.note_stage<T>(input.edge?V2Stage::Edges:V2Stage::Surface);plan.note_stage<T>(V2Stage::Accumulation);
    }
}
template<class T> V2SpectrumView finish_spreading(NativeV2Plan& plan) {
    if(!plan.fmc_active || !plan.spreading_active || !plan.execution_active) throw std::runtime_error("No active V2 temporal execution");
    ContextScope scope(*plan.context);
    const auto rows=v2_mul(v2_mul(3*plan.scene->paths,plan.fmc_tx.size()),plan.scene->elements),length=v2_mul(plan.auxiliary_factor,plan.controls->transform_nfft);
    const auto nf=plan.controls->active.size(),bins=plan.controls->transform_nfft/2+1;
    inverse_trains<T>(plan,rows,length);
    auto* full=static_cast<V2Complex<T>*>(plan.existing_buffer("fmc.full"));
    gather_spectrum<T><<<grid(rows*nf),128,0,plan.stream->get()>>>(static_cast<V2Complex<T>*>(plan.existing_buffer("spreading.constant")),
        static_cast<V2Complex<T>*>(plan.existing_buffer("spreading.slope")),static_cast<std::int64_t*>(plan.existing_buffer("active_indices")),
        static_cast<double*>(plan.existing_buffer("frequencies")),static_cast<V2Complex<double>*>(plan.existing_buffer("pulse")),rows,length,nf,bins,full,
        static_cast<int*>(plan.existing_buffer("execution.error")));
    cuda_check(cudaGetLastError(),"gather V2 temporal spectrum");++plan.counters.gpu_executions;check_v2_execution(plan);
    plan.fmc_next=nf;plan.spreading_active=false;abort_v2_execution(plan);
    return {full,plan.scene->paths,plan.fmc_tx.size(),plan.scene->elements,bins};
}
void deposit_v2_background(NativeV2Plan& plan,V2RayView rays,std::size_t path) {
    if(plan.precision==V2Precision::Mixed) deposit_background<double>(plan,rays,path);else deposit_background<float>(plan,rays,path);
}
void deposit_v2_chunk(NativeV2Plan& plan,const V2NodeChunkView& chunk) {
    if(plan.precision==V2Precision::Mixed) deposit_chunk<double>(plan,chunk);else deposit_chunk<float>(plan,chunk);
}
V2SpectrumView finish_v2_spreading(NativeV2Plan& plan) {
    return plan.precision==V2Precision::Mixed?finish_spreading<double>(plan):finish_spreading<float>(plan);
}

namespace {
__global__ void test_deposit_kernel(const double* positions,const V2Complex<double>* constant,const V2Complex<double>* slope,
    std::size_t count,std::size_t length,int order,const double* table,V2Complex<double>* train,V2Complex<double>* derivative,int* error) {
    for(std::size_t j=0;j<count;++j) deposit(positions[j],constant[j],slope[j],table,order,length,train,derivative,error);
}
__global__ void test_gather_kernel(const V2Complex<double>* train,const V2Complex<double>* derivative,const std::int64_t* active,
    const double* frequencies,std::size_t count,V2Complex<double>* response) {
    for(std::size_t j=blockIdx.x*std::size_t(blockDim.x)+threadIdx.x;j<count;j+=std::size_t(gridDim.x)*blockDim.x)
        response[j]=mix_trains(train,derivative,active[j],frequencies[j]);
}
}
V2SpreadingTestResult test_v2_spreading(const std::vector<double>& positions,const std::vector<std::complex<double>>& constant,
    const std::vector<std::complex<double>>& slope,std::size_t length,int order,const std::vector<std::int64_t>& active,const std::vector<double>& frequencies) {
    V2SceneData scene;V2Controls controls;controls.workspace_bytes=std::size_t(1024)*1024*1024;
    NativeV2Plan plan(std::move(scene),std::move(controls));ContextScope scope(*plan.context);
    plan.upload("test.positions",positions.data(),positions.size()*sizeof(double));plan.upload("test.constant",constant.data(),constant.size()*sizeof(std::complex<double>));
    plan.upload("test.slope",slope.data(),slope.size()*sizeof(std::complex<double>));plan.upload("test.active",active.data(),active.size()*sizeof(std::int64_t));
    plan.upload("test.frequencies",frequencies.data(),frequencies.size()*sizeof(double));
    auto* error=static_cast<int*>(plan.buffer("execution.error",sizeof(int)));cuda_check(cudaMemsetAsync(error,0,sizeof(int),plan.stream->get()),"clear spreading test status");
    initialize_trains<double>(plan,1,length,order);
    auto* train=static_cast<V2Complex<double>*>(plan.existing_buffer("spreading.constant"));
    auto* derivative=static_cast<V2Complex<double>*>(plan.existing_buffer("spreading.slope"));
    test_deposit_kernel<<<1,1,0,plan.stream->get()>>>(static_cast<double*>(plan.existing_buffer("test.positions")),
        static_cast<V2Complex<double>*>(plan.existing_buffer("test.constant")),static_cast<V2Complex<double>*>(plan.existing_buffer("test.slope")),
        positions.size(),length,order,static_cast<double*>(plan.existing_buffer("spreading.table")),train,derivative,error);
    cuda_check(cudaGetLastError(),"deposit V2 test samples");check_v2_execution(plan);
    V2SpreadingTestResult result;result.table.resize(4100*order);result.train.resize(length);result.derivative.resize(length);result.response.resize(active.size());
    cuda_check(cudaMemcpyAsync(result.table.data(),plan.existing_buffer("spreading.table"),result.table.size()*sizeof(double),cudaMemcpyDeviceToHost,plan.stream->get()),"read spreading test table");
    cuda_check(cudaMemcpyAsync(result.train.data(),train,length*sizeof(std::complex<double>),cudaMemcpyDeviceToHost,plan.stream->get()),"read spreading test train");
    cuda_check(cudaMemcpyAsync(result.derivative.data(),derivative,length*sizeof(std::complex<double>),cudaMemcpyDeviceToHost,plan.stream->get()),"read spreading test derivative");
    inverse_trains<double>(plan,1,length);
    auto* output=static_cast<V2Complex<double>*>(plan.buffer("test.response",active.size()*sizeof(V2Complex<double>)));
    test_gather_kernel<<<grid(active.size()),128,0,plan.stream->get()>>>(train,derivative,static_cast<std::int64_t*>(plan.existing_buffer("test.active")),
        static_cast<double*>(plan.existing_buffer("test.frequencies")),active.size(),output);
    cuda_check(cudaGetLastError(),"gather spreading test response");
    cuda_check(cudaMemcpyAsync(result.response.data(),output,active.size()*sizeof(std::complex<double>),cudaMemcpyDeviceToHost,plan.stream->get()),"read spreading test response");
    cuda_check(cudaStreamSynchronize(plan.stream->get()),"finish spreading test");return result;
}
}
