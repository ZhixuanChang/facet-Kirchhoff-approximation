#include "layered_v2_visibility.cuh"
#include "layered_v2_intersection.cuh"
#include <algorithm>
#include <limits>
#include <cmath>
#include <chrono>

namespace muss {
namespace {
struct TargetView {
    const double *triangles{},*normals{},*offsets{},*tangent{},*basis{},*sector{};
    const std::int32_t* adjacent{};
    std::size_t facets{};
    bool convex{},visibility{};
    bool convex_fast{};
    V2IntersectionView intersection;
};
template<class T> __device__ bool front(V2Vector<T> source,V2Vector<T> outward,V2Vector<T> normal,T offset,bool streamed) {
    if(!streamed) return v2_dot(outward,normal)>T(0);
    auto tolerance=T(32)*v2_epsilon<T>()*(v2_abs(source.x)*v2_abs(normal.x)+v2_abs(source.y)*v2_abs(normal.y)+v2_abs(source.z)*v2_abs(normal.z)+v2_abs(offset));
    return v2_dot(source,normal)-offset>tolerance;
}
template<class T,bool Bvh> __global__ void visibility_kernel(TargetView target,V2NodeChunkView chunk,V2RayView view,const double* sources,V2QueryCounts* totals) {
    const auto count=view.sources*view.nodes;
    V2QueryCounts counts;
    for(std::size_t index=blockIdx.x*std::size_t(blockDim.x)+threadIdx.x;index<count;index+=std::size_t(gridDim.x)*blockDim.x) {
        const auto node=index%view.nodes;
        const auto& ray=view.typed<T>()[index];
        const auto source=v2_read<T>(sources+3*(index/view.nodes));
        const auto outward=ray.directions_end*T(-1);
        V2Mask mask;
        std::int64_t edge=-1;
        if(chunk.edge) {
            edge=chunk.edge_ids[node];
            auto p0=target.adjacent[2*edge],p1=target.adjacent[2*edge+1];
            mask.front0=front(source,outward,v2_read<T>(target.normals+3*p0),T(target.offsets[p0]),chunk.streamed);
            mask.front1=front(source,outward,v2_read<T>(target.normals+3*p1),T(target.offsets[p1]),chunk.streamed);
        } else {
            auto patch=chunk.patch_ids?chunk.patch_ids[node]:-1;
            if(chunk.streamed && patch>=0) mask.front0=front(source,outward,v2_read<T>(target.normals+3*patch),T(target.offsets[patch]),true);
            else mask.front0=v2_dot(outward,v2_read<T>(chunk.normals+3*node))>T(0);
        }
        bool visible=ray.status==int(V2Status::Ok);
        mask.valid=visible;
        if(visible && target.visibility) {
            if(target.convex_fast && chunk.streamed && target.convex) { visible=mask.front0 || mask.front1;++counts.convex; }
            else { visible=!v2_blocked<T,Bvh>(ray.last_vertex,v2_read<T>(chunk.points+3*node),target.intersection,counts);counts.blocked+=!visible; }
        }
        mask.visible=visible;mask.lit0=visible && mask.front0;mask.lit1=visible && mask.front1;
        if(chunk.edge) {
            auto theta=v2_atan2(v2_dot(outward,v2_read<T>(target.basis+6*edge+3)),v2_dot(outward,v2_read<T>(target.basis+6*edge)));
            if(theta<T(0)) theta+=T(2)*v2_pi<T>();
            mask.canonical=visible && theta>T(1e-13) && theta<T(target.sector[edge])-T(1e-13);
        }
        view.masks[index]=mask;
    }
    v2_add_query_counts(totals,counts);
}
struct SupportView {
    const double *corners{},*vertices{},*apertures{},*normals{},*offsets{};
    std::size_t elements{},sources{},vertex_count{},patches{};
    double low[3]{},high[3]{},speed{};
    bool convex{};
};
struct SupportRow { double minimum{},maximum{};std::size_t ambiguous{};int inside{}; };
struct TraversalReservation {
    NativeV2Plan& plan;std::size_t extra{};
    TraversalReservation(NativeV2Plan& owner,std::size_t count):plan(owner) {
        const auto threads=v2_mul(std::min<std::size_t>((count+127)/128,65535),128);
        const auto bytes=v2_mul(threads,plan.visibility_local_per_thread);
        extra=bytes>plan.workspace.local_reservation?bytes-plan.workspace.local_reservation:0;
        if(extra) { plan.make_room(extra);plan.workspace.add_local(extra); }
    }
    ~TraversalReservation() { if(extra) plan.workspace.remove_local(extra); }
};
__global__ void support_kernel(SupportView view,SupportRow* results) {
    for(std::size_t index=blockIdx.x*std::size_t(blockDim.x)+threadIdx.x;index<view.sources;index+=std::size_t(gridDim.x)*blockDim.x) {
        SupportRow row;
        if(index<view.elements) {
            double low[3]={view.corners[index*12],view.corners[index*12+1],view.corners[index*12+2]};
            double high[3]={low[0],low[1],low[2]};
            for(int corner=0;corner<4;++corner) {
                auto point=v2_read<double>(view.corners+index*12+corner*3);
                for(int axis=0;axis<3;++axis) {
                    auto value=view.corners[index*12+corner*3+axis];
                    low[axis]=value<low[axis]?value:low[axis];high[axis]=value>high[axis]?value:high[axis];
                }
                for(std::size_t j=0;j<view.vertex_count;++j) {
                    auto delta=point-v2_read<double>(view.vertices+3*j);
                    auto distance=v2_sqrt(v2_dot(delta,delta));
                    row.maximum=distance>row.maximum?distance:row.maximum;
                }
            }
            row.maximum=2*row.maximum/view.speed;
            double distance2=0;
            for(int axis=0;axis<3;++axis) {
                auto a=view.low[axis]-high[axis],b=low[axis]-view.high[axis];
                auto delta=a>b?a:b;delta=delta>0?delta:0.;distance2+=delta*delta;
            }
            row.minimum=2*v2_sqrt(distance2)/view.speed;
        }
        const auto source=v2_read<double>(view.apertures+3*index);
        bool any=false;
        for(std::size_t j=0;j<view.patches;++j) {
            auto n=v2_read<double>(view.normals+3*j);
            auto value=v2_dot(source,n)-view.offsets[j];
            auto tolerance=32*v2_epsilon<double>()*(v2_abs(source.x)*v2_abs(n.x)+v2_abs(source.y)*v2_abs(n.y)+v2_abs(source.z)*v2_abs(n.z)+v2_abs(view.offsets[j]));
            any=any || value>tolerance;
            row.ambiguous+=v2_abs(value)<=tolerance;
        }
        row.inside=view.convex && !any;results[index]=row;
    }
}
}
template<class T> __global__ void count_masks(V2RayView rays,std::uint64_t* counts,std::size_t elements,std::size_t apertures,bool edge) {
    const auto element=blockIdx.x*std::size_t(blockDim.x)+threadIdx.x;
    if(element>=elements) return;
    std::uint64_t row[5]{};
    for(std::size_t a=0;a<apertures;++a) for(std::size_t q=0;q<rays.nodes;++q) {
        const auto index=(element*apertures+a)*rays.nodes+q;
        const auto mask=rays.masks[index];const auto valid=rays.typed<T>()[index].status==0;
        row[0]+=valid;row[1]+=!valid;row[2]+=valid && !mask.visible;
        row[3]+=(valid && !mask.front0)+(edge && valid && !mask.front1);
        row[4]+=mask.lit0+(edge && mask.lit1);
    }
    for(int j=0;j<5;++j) counts[element*5+j]+=row[j];
}
template<class T> void apply_visibility(NativeV2Plan& plan,const V2NodeChunkView& chunk,V2RayView& rays) {
    auto prefix="target."+std::to_string(chunk.target)+".";
    const auto& target=plan.scene->targets.at(chunk.target);
    auto get=[&](const char* name) { return static_cast<double*>(plan.existing_buffer(prefix+name)); };
    TargetView view{get("triangles"),get("patch_normals"),get("patch_offsets"),get("edge_tangent"),get("edge_basis"),get("edge_sector"),
        static_cast<std::int32_t*>(plan.existing_buffer(prefix+"edge_adjacent")),target.facets,target.topology==1,plan.controls->visibility,
        plan.controls->visibility_algorithm=="auto" && !plan.controls->scene_occlusion,v2_intersection_view(plan,chunk.target)};
    auto count=v2_mul(rays.sources,rays.nodes);
    auto blocks=static_cast<unsigned>(std::min<std::size_t>((count+127)/128,65535));
    if(!rays.cached) {
        TraversalReservation reservation(plan,count);
        cuda_check(cudaStreamSynchronize(plan.stream->get()),"begin synchronized V2 visibility timing");
        const auto started=std::chrono::steady_clock::now();
        auto* totals=static_cast<V2QueryCounts*>(plan.existing_buffer("visibility.counters"));
        cuda_check(cudaMemsetAsync(totals,0,sizeof(V2QueryCounts),plan.stream->get()),"clear V2 visibility counters");
        auto* sources=static_cast<double*>(plan.existing_buffer("aperture_points"));
        if(view.intersection.bvh) visibility_kernel<T,true><<<blocks,128,0,plan.stream->get()>>>(view,chunk,rays,sources,totals);
        else visibility_kernel<T,false><<<blocks,128,0,plan.stream->get()>>>(view,chunk,rays,sources,totals);
        cuda_check(cudaGetLastError(),"launch V2 terminal visibility");++plan.counters.gpu_executions;plan.note_stage<T>(V2Stage::Visibility);
        V2QueryCounts counts;
        cuda_check(cudaMemcpyAsync(&counts,totals,sizeof(counts),cudaMemcpyDeviceToHost,plan.stream->get()),"read V2 visibility counters");
        cuda_check(cudaStreamSynchronize(plan.stream->get()),"finish synchronized V2 visibility timing");
        auto* a=reinterpret_cast<unsigned long long*>(&plan.visibility_counts);const auto* b=reinterpret_cast<const unsigned long long*>(&counts);
        for(int j=0;j<9;++j) a[j]+=b[j];
        plan.counters.device_to_host_bytes+=sizeof(counts);
        const auto elapsed=std::chrono::duration<double>(std::chrono::steady_clock::now()-started).count();
        if(plan.prepared) plan.response_visibility_seconds+=elapsed;else plan.prepare_visibility_seconds+=elapsed;
    }
    else plan.visibility_counts.cached+=count;
    if(plan.fmc_active && plan.fmc_next==0 && !plan.controls->integration_chunk_size) {
        const auto key="counts."+std::to_string(chunk.target)+"."+std::to_string(chunk.route)+"."+(chunk.edge?"edge":"surface");
        count_masks<T><<<static_cast<unsigned>((plan.scene->elements+127)/128),128,0,plan.stream->get()>>>(rays,
            static_cast<std::uint64_t*>(plan.existing_buffer(key)),plan.scene->elements,plan.scene->aperture_nodes,chunk.edge);
        cuda_check(cudaGetLastError(),"count V2 path masks");++plan.counters.gpu_executions;
    }
}
void apply_v2_visibility(NativeV2Plan& plan,const V2NodeChunkView& chunk,V2RayView& rays) {
    if(plan.precision==V2Precision::Mixed) apply_visibility<double>(plan,chunk,rays);else apply_visibility<float>(plan,chunk,rays);
}

#if MUSS_CPP_TEST_HOOKS
namespace {
template<class T,bool Bvh> __global__ void segment_kernel(V2IntersectionView view,const double* starts,const double* ends,
    unsigned char* blocked,std::size_t count,int capacity,V2QueryCounts* totals) {
    V2QueryCounts counts;
    for(std::size_t j=blockIdx.x*std::size_t(blockDim.x)+threadIdx.x;j<count;j+=std::size_t(gridDim.x)*blockDim.x) {
        blocked[j]=v2_blocked<T,Bvh>(v2_read<T>(starts+3*j),v2_read<T>(ends+3*j),view,counts,capacity);
        counts.blocked+=blocked[j];
    }
    v2_add_query_counts(totals,counts);
}
}
std::vector<unsigned char> test_v2_segments(NativeV2Plan& plan,std::size_t target,const std::vector<double>& starts,
    const std::vector<double>& ends,int capacity) {
    plan.require_open();ContextScope scope(*plan.context);
    const auto count=starts.size()/3;
    TraversalReservation reservation(plan,count);
    auto view=v2_intersection_view(plan,target);
    plan.upload("probe.segment.starts",starts.data(),starts.size()*8);plan.upload("probe.segment.ends",ends.data(),ends.size()*8);
    auto* output=static_cast<unsigned char*>(plan.buffer("probe.segment.output",count));
    auto* totals=static_cast<V2QueryCounts*>(plan.existing_buffer("visibility.counters"));
    cuda_check(cudaMemsetAsync(totals,0,sizeof(V2QueryCounts),plan.stream->get()),"clear V2 segment test counters");
    auto launch=[&](auto scalar) {
        using T=decltype(scalar);
        auto* a=static_cast<double*>(plan.existing_buffer("probe.segment.starts"));
        auto* b=static_cast<double*>(plan.existing_buffer("probe.segment.ends"));
        const auto blocks=static_cast<unsigned>(std::min<std::size_t>((count+127)/128,65535));
        if(view.bvh) segment_kernel<T,true><<<blocks,128,0,plan.stream->get()>>>(view,a,b,output,count,capacity,totals);
        else segment_kernel<T,false><<<blocks,128,0,plan.stream->get()>>>(view,a,b,output,count,capacity,totals);
    };
    if(plan.precision==V2Precision::Mixed) launch(double{});else launch(float{});
    cuda_check(cudaGetLastError(),"launch production V2 segment test");
    std::vector<unsigned char> result(count);V2QueryCounts counts;
    cuda_check(cudaMemcpyAsync(result.data(),output,count,cudaMemcpyDeviceToHost,plan.stream->get()),"read V2 segment test");
    cuda_check(cudaMemcpyAsync(&counts,totals,sizeof(counts),cudaMemcpyDeviceToHost,plan.stream->get()),"read V2 segment counters");
    cuda_check(cudaStreamSynchronize(plan.stream->get()),"finish V2 segment test");
    auto* a=reinterpret_cast<unsigned long long*>(&plan.visibility_counts);const auto* b=reinterpret_cast<const unsigned long long*>(&counts);
    for(int j=0;j<9;++j) a[j]+=b[j];
    return result;
}
#endif
void configure_v2_visibility_resources(NativeV2Plan& plan) {
    cudaFuncAttributes attributes{};
    const bool bvh=plan.controls->visibility_algorithm=="bvh" ||
        (plan.controls->visibility_algorithm=="auto" && plan.controls->scene_occlusion);
    plan.visibility_local_per_thread=bvh?v2_bvh_stack_capacity*sizeof(std::uint32_t):0;
    auto query=[&](auto kernel) {
        cuda_check(cudaFuncGetAttributes(&attributes,kernel),"query compiled V2 traversal local memory");
        plan.visibility_local_per_thread=std::max(plan.visibility_local_per_thread,attributes.localSizeBytes);
    };
    auto inspect=[&](auto scalar,auto flag) {
        using T=decltype(scalar);constexpr bool Bvh=decltype(flag)::value;
        query(visibility_kernel<T,Bvh>);
#if MUSS_CPP_TEST_HOOKS
        query(segment_kernel<T,Bvh>);
#endif
    };
    if(plan.precision==V2Precision::Mixed) {
        if(bvh) inspect(double{},std::true_type{});else inspect(double{},std::false_type{});
    } else {
        if(bvh) inspect(float{},std::true_type{});else inspect(float{},std::false_type{});
    }
}
V2SupportResult support_v2(NativeV2Plan& plan,std::size_t target_index,const std::vector<double>& corners) {
    plan.require_open();ContextScope scope(*plan.context);
    if(plan.scene->interfaces || plan.scene->layers!=1 || target_index>=plan.scene->targets.size())
        throw std::invalid_argument("Streamed support requires a homogeneous target scene");
    const auto& target=plan.scene->targets[target_index];
    auto prefix="target."+std::to_string(target_index)+".";
    auto get=[&](const char* name) { return static_cast<double*>(plan.existing_buffer(prefix+name)); };
    plan.upload("support.corners",corners.data(),corners.size()*sizeof(double));
    SupportView view;
    view.corners=static_cast<double*>(plan.existing_buffer("support.corners"));view.vertices=get("edge_vertices");
    view.apertures=static_cast<double*>(plan.existing_buffer("aperture_points"));view.normals=get("patch_normals");view.offsets=get("patch_offsets");
    view.elements=plan.scene->elements;view.sources=v2_mul(view.elements,plan.scene->aperture_nodes);
    view.vertex_count=target.vertices;view.patches=target.patches;view.convex=target.topology==1;
    view.speed=plan.scene->real.at("layers")[3*target.layer];
    for(int axis=0;axis<3;++axis) {
        view.low[axis]=std::numeric_limits<double>::infinity();view.high[axis]=-view.low[axis];
        for(std::size_t j=0;j<target.vertices;++j) {
            auto value=target.real.at("edge_vertices")[3*j+axis];
            view.low[axis]=std::min(view.low[axis],value);view.high[axis]=std::max(view.high[axis],value);
        }
    }
    auto bytes=v2_mul(view.sources,sizeof(SupportRow));
    auto* output=static_cast<SupportRow*>(plan.buffer("support.results",bytes));
    support_kernel<<<static_cast<unsigned>((view.sources+127)/128),128,0,plan.stream->get()>>>(view,output);
    cuda_check(cudaGetLastError(),"launch V2 streamed support probe");
    std::vector<SupportRow> rows(view.sources);
    cuda_check(cudaMemcpyAsync(rows.data(),output,bytes,cudaMemcpyDeviceToHost,plan.stream->get()),"read V2 streamed support probe");
    cuda_check(cudaStreamSynchronize(plan.stream->get()),"finish V2 streamed support probe");
    ++plan.counters.gpu_executions;++plan.counters.probe_executions;plan.counters.device_to_host_bytes+=bytes;
    V2SupportResult result;result.minimum=std::numeric_limits<double>::infinity();
    for(std::size_t j=0;j<rows.size();++j) {
        if(j<view.elements) { result.minimum=std::min(result.minimum,rows[j].minimum);result.maximum=std::max(result.maximum,rows[j].maximum); }
        result.ambiguous+=rows[j].ambiguous;result.outside=result.outside && !rows[j].inside;
    }
    if(!std::isfinite(result.minimum) || !std::isfinite(result.maximum)) throw std::invalid_argument("Nonfinite V2 record support bounds");
    return result;
}
}
