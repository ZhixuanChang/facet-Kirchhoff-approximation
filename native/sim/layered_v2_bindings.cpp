#include "layered_v2_bindings.hpp"
#include "layered_v2_plan.hpp"
#include "layered_v2_visibility.cuh"
#include "layered_v2_surface.cuh"
#include "layered_v2_edges.cuh"
#include "layered_v2_spectral.cuh"
#include "layered_v2_finish.cuh"
#include "layered_v2_spreading.cuh"
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <algorithm>
#include <climits>
#include <cmath>
#include <cstring>
#include <limits>
#include <chrono>

namespace py=pybind11;
namespace muss {
namespace {
struct HostReservation {
    NativeV2Plan& plan;std::size_t bytes;
    HostReservation(NativeV2Plan& p,std::size_t n):plan(p),bytes(n) {
        ContextScope scope(*plan.context);plan.make_room(bytes);plan.workspace.add_host(bytes);
    }
    ~HostReservation() { plan.workspace.remove_host(bytes); }
};
std::size_t input_bytes(py::handle value,int depth=0) {
    if(depth>8) throw std::invalid_argument("Excessive native input nesting");
    if(py::isinstance<py::array>(value)) return py::cast<py::array>(value).nbytes();
    std::size_t result=0;
    if(py::isinstance<py::dict>(value)) for(auto item:py::reinterpret_borrow<py::dict>(value)) result=v2_add(result,input_bytes(item.second,depth+1));
    if(py::isinstance<py::tuple>(value)) for(auto item:py::reinterpret_borrow<py::tuple>(value)) result=v2_add(result,input_bytes(item,depth+1));
    return result;
}
std::int64_t integer(const py::dict& data,const char* key,std::int64_t minimum=0) {
    auto value=data[key];
    if(PyBool_Check(value.ptr()) || !py::isinstance<py::int_>(value))
        throw std::invalid_argument(std::string("Expected native integer: ")+key);
    auto result=py::cast<std::int64_t>(value);
    if(result<minimum) throw std::invalid_argument(std::string("Native integer is out of range: ")+key);
    return result;
}
double scalar(const py::dict& data,const char* key) {
    if(PyBool_Check(data[key].ptr())) throw std::invalid_argument("Boolean is not a physical scalar");
    auto result=py::cast<double>(data[key]);
    if(!std::isfinite(result)) throw std::invalid_argument(std::string("Nonfinite native scalar: ")+key);
    return result;
}
bool boolean(const py::dict& data,const char* key) {
    if(!PyBool_Check(data[key].ptr())) throw std::invalid_argument(std::string("Expected native boolean: ")+key);
    return py::cast<bool>(data[key]);
}
py::ssize_t extent(const py::dict& data,const char* name,int dimensions) {
    if(!py::isinstance<py::array>(data[name])) throw std::invalid_argument("Expected a native NumPy array");
    auto array=py::cast<py::array>(data[name]);
    if(array.ndim()!=dimensions) throw std::invalid_argument(std::string("Invalid native dimensions: ")+name);
    return array.shape(0);
}
template<class T> std::vector<T> array(const py::dict& data,const char* name,std::initializer_list<py::ssize_t> shape) {
    auto input=py::cast<py::array>(data[name]);
    if(!input.dtype().is(py::dtype::of<T>()) || !(input.flags()&py::array::c_style) || input.ndim()!=shape.size())
        throw std::invalid_argument(std::string("Invalid native dtype/layout: ")+name);
    std::size_t count=1,index=0;
    for(auto dimension:shape) {
        if(dimension<0 || input.shape(index++)!=dimension) throw std::invalid_argument(std::string("Invalid native shape: ")+name);
        count=v2_mul(count,static_cast<std::size_t>(dimension));
    }
    const auto bytes=v2_mul(count,sizeof(T));
    std::vector<T> result(count);
    if(bytes) std::memcpy(result.data(),input.data(),bytes);
    for(const auto& value:result) {
        if constexpr(std::is_floating_point_v<T>) {
            if(!std::isfinite(value)) throw std::invalid_argument(std::string("Nonfinite native array: ")+name);
        } else if constexpr(std::is_same_v<T,std::complex<double>>) {
            if(!std::isfinite(value.real()) || !std::isfinite(value.imag())) throw std::invalid_argument("Nonfinite native complex array");
        }
    }
    return result;
}
void indices(const std::vector<std::int32_t>& values,std::size_t limit,const char* label) {
    for(auto value:values) if(value<0 || static_cast<std::size_t>(value)>=limit)
        throw std::invalid_argument(std::string("Native index is out of range: ")+label);
}
V2Controls parse_controls(const py::dict& data) {
    V2Controls c;
    auto device=integer(data,"device");
    if(device>INT_MAX) throw std::invalid_argument("Device exceeds native integer range");
    c.device=static_cast<int>(device);
    auto precision=py::cast<std::string>(data["precision"]);
    if(precision!="mixed" && precision!="fp32_execution") throw std::invalid_argument("Unknown V2 precision");
    c.precision=precision=="mixed"?V2Precision::Mixed:V2Precision::Fp32Execution;
    if(data.contains("visibility_algorithm")) {
        c.visibility_algorithm=py::cast<std::string>(data["visibility_algorithm"]);
        if(c.visibility_algorithm!="auto" && c.visibility_algorithm!="brute_force" && c.visibility_algorithm!="bvh")
            throw std::invalid_argument("Unknown V2 visibility algorithm");
        auto scope=py::cast<std::string>(data["occlusion_scope"]);
        if(scope!="target" && scope!="scene") throw std::invalid_argument("Unknown V2 occlusion scope");
        c.scene_occlusion=scope=="scene";c.surface_only=boolean(data,"surface_only");
        c.visibility_diagnostics=boolean(data,"visibility_diagnostics");
        if(c.scene_occlusion && !c.surface_only) throw std::invalid_argument("Scene occlusion requires surface only");
    }
    c.samples=integer(data,"samples",32); c.transform_nfft=integer(data,"transform_nfft",32);
    if(c.transform_nfft>INT_MAX || c.transform_nfft<c.samples || c.samples%2 || c.transform_nfft%c.samples)
        throw std::overflow_error("Invalid or oversized native transform length");
    c.workspace_bytes=integer(data,"workspace_bytes",1); c.host_snapshot_bytes=integer(data,"host_snapshot_bytes");
    c.snapshot_peak=integer(data,"snapshot_peak_bytes");c.geometry_scratch=integer(data,"geometry_scratch_bytes");
    c.host_bookkeeping=integer(data,"host_bookkeeping_bytes");
    c.fs=scalar(data,"fs"); c.fc=scalar(data,"fc"); c.t0=scalar(data,"t0"); c.pulse_center=scalar(data,"pulse_center");
    if(!(c.fc>0 && c.fs>=4*c.fc && c.pulse_center>0)) throw std::invalid_argument("Invalid native record scalars");
    auto policy=py::cast<py::dict>(data["policy"]);
    c.frequency_block=integer(policy,"frequency_block",1); c.tx_block=integer(policy,"tx_block",1);
    c.integration_chunk_size=integer(policy,"integration_chunk_size");
    const auto order=integer(policy,"triangle_order",1);c.surface_panel=v2_mul(order,order);c.edge_panel=integer(policy,"edge_order",1);
    auto temporal=integer(policy,"temporal_spreading_order");
    if(temporal && (temporal<8 || temporal>20 || temporal%2)) throw std::invalid_argument("Invalid temporal spreading order");
    c.temporal_order=static_cast<int>(temporal);
    if(c.integration_chunk_size && c.temporal_order) throw std::invalid_argument("Streaming requires direct frequency execution");
    c.visibility=boolean(policy,"visibility"); c.cache_edge_pairs=boolean(policy,"cache_edge_pairs");
    c.min_cos=scalar(policy,"min_cos"); c.critical_cos=scalar(policy,"critical_cos");
    c.min_interface_distance=scalar(policy,"min_interface_distance");
    if(!(c.min_cos>0 && c.min_cos<1 && c.critical_cos>0 && c.critical_cos<1 && c.min_interface_distance>=0))
        throw std::invalid_argument("Invalid native ray guards");
    auto nf=extent(data,"frequencies",1);
    if(nf<1) throw std::invalid_argument("Empty native frequency set");
    c.frequencies=array<double>(data,"frequencies",{nf});
    c.active=array<std::int64_t>(data,"active_indices",{nf});
    c.pulse=array<std::complex<double>>(data,"pulse",{nf});
    for(std::size_t j=0;j<c.active.size();++j) {
        auto bin=c.active[j];
        if(bin<=0 || bin>=static_cast<std::int64_t>(c.transform_nfft/2) || (j && bin<=c.active[j-1]))
            throw std::invalid_argument("Invalid active native frequency bins");
        const auto expected=bin*(c.fs/c.transform_nfft);
        if(std::abs(c.frequencies[j]-expected)>4*std::numeric_limits<double>::epsilon()*expected)
            throw std::invalid_argument("Native frequencies do not match transform bins");
    }
    return c;
}
V2SceneData parse_scene(const py::dict& data,const V2Controls& controls) {
    if(integer(data,"schema",1)!=1) throw std::invalid_argument("Unsupported native V2 schema");
    V2SceneData scene;
    const auto nl=extent(data,"layers",2),ni=extent(data,"interface_offsets",1),ne=extent(data,"port_centers",2);
    const auto na=extent(data,"aperture_weights",1),np=extent(data,"paths",2);
    if(nl<1 || ne<1 || na<1 || np<1) throw std::invalid_argument("Empty native scene dimensions");
    scene.layers=nl; scene.interfaces=ni; scene.elements=ne; scene.aperture_nodes=na; scene.paths=np;
    v2_mul(v2_mul(v2_mul(3,np),ne),v2_mul(controls.transform_nfft,16));
    scene.real["layers"]=array<double>(data,"layers",{nl,3});
    for(py::ssize_t j=0;j<nl;++j) {
        const auto* layer=scene.real["layers"].data()+j*3;
        if(layer[0]<=0 || layer[1]<=0 || layer[2]<0) throw std::invalid_argument("Invalid native layer properties");
    }
    scene.real["interface_offsets"]=array<double>(data,"interface_offsets",{ni});
    scene.index["interface_links"]=array<std::int32_t>(data,"interface_links",{ni,3});
    for(py::ssize_t j=0;j<ni;++j) {
        auto* link=scene.index["interface_links"].data()+3*j;
        if(link[0]<-1 || link[0]>=nl || link[1]<-1 || link[1]>=nl || link[0]==link[1]
            || link[2]<0 || link[2]>2 || (link[2]==0 && (link[0]<0 || link[1]<0))
            || (link[2]!=0 && ((link[0]<0)==(link[1]<0)))) throw std::invalid_argument("Invalid native interface links");
        if(j && scene.real["interface_offsets"][j]<=scene.real["interface_offsets"][j-1])
            throw std::invalid_argument("Native interfaces must be ordered");
    }
    scene.real["normal"]=array<double>(data,"normal",{3}); scene.real["origin"]=array<double>(data,"origin",{3});
    double norm=0; for(auto x:scene.real["normal"]) norm+=x*x;
    if(std::abs(norm-1)>2e-12) throw std::invalid_argument("Native medium normal must be unit length");
    scene.real["port_centers"]=array<double>(data,"port_centers",{ne,3});
    scene.real["aperture_points"]=array<double>(data,"aperture_points",{ne,na,3});
    scene.real["aperture_weights"]=array<double>(data,"aperture_weights",{na});
    if(controls.scene_occlusion) {
        if(nl!=1 || ni || !controls.visibility) throw std::invalid_argument("Unsupported native scene occlusion domain");
        auto count=extent(data,"occluder_triangles",3);
        if(!count) throw std::invalid_argument("Empty scene occluders");
        scene.real["occluder_triangles"]=array<double>(data,"occluder_triangles",{count,3,3});
    }
    double weight_sum=0; for(auto weight:scene.real["aperture_weights"]) {
        if(weight<=0) throw std::invalid_argument("Native aperture weights must be positive"); weight_sum+=weight;
    }
    if(std::abs(weight_sum-1)>1e-12) throw std::invalid_argument("Native aperture weights must sum to one");
    for(auto value:py::cast<py::tuple>(data["routes"])) {
        auto route_data=py::cast<py::dict>(value); const auto count=extent(route_data,"events",2);
        V2RouteData route;
        route.events=array<std::int32_t>(route_data,"events",{count,2});
        route.layers=array<std::int32_t>(route_data,"layers",{count+1});
        indices(route.layers,nl,"route layers");
        for(py::ssize_t j=0;j<count;++j) {
            auto kind=route.events[2*j], interface_id=route.events[2*j+1];
            if(kind<0 || kind>1 || interface_id<0 || interface_id>=ni) throw std::invalid_argument("Invalid native route event");
            auto* link=scene.index["interface_links"].data()+3*interface_id;
            auto before=route.layers[j],after=route.layers[j+1];
            if(before!=link[0] && before!=link[1]) throw std::invalid_argument("Native route is disconnected");
            auto expected=kind==1?before:(before==link[0]?link[1]:link[0]);
            if(after!=expected || (kind==0 && link[2]!=0)) throw std::invalid_argument("Invalid native layer transition");
        }
        scene.routes.push_back(std::move(route));
    }
    for(auto value:py::cast<py::tuple>(data["targets"])) {
        auto target_data=py::cast<py::dict>(value); V2TargetData target;
        auto layer=integer(target_data,"layer"),material=integer(target_data,"material"),topology=integer(target_data,"topology");
        if(layer>=nl || layer>INT_MAX || material>1 || topology>1) throw std::invalid_argument("Invalid native target attributes");
        target.layer=static_cast<int>(layer); target.material=static_cast<int>(material); target.topology=static_cast<int>(topology);
        auto nf=extent(target_data,"triangles",3),nt=extent(target_data,"trace_triangles",3);
        auto patches=extent(target_data,"patch_normals",2),edges=extent(target_data,"edge_sector",1),vertices=extent(target_data,"edge_vertices",2);
        if(nf<1 || nt<1 || patches<1 || edges<1 || vertices<1) throw std::invalid_argument("Empty native target geometry");
        target.facets=nf; target.traces=nt; target.patches=patches; target.edges=edges; target.vertices=vertices;
        target.real["triangles"]=array<double>(target_data,"triangles",{nf,3,3});
        target.real["trace_triangles"]=array<double>(target_data,"trace_triangles",{nt,3,3});
        target.real["normals"]=array<double>(target_data,"normals",{nt,3});
        target.real["patch_normals"]=array<double>(target_data,"patch_normals",{patches,3});
        target.real["patch_offsets"]=array<double>(target_data,"patch_offsets",{patches});
        target.index["patch_ids"]=array<std::int32_t>(target_data,"patch_ids",{nt});
        target.index["source_facet_ids"]=array<std::int32_t>(target_data,"source_facet_ids",{nt});
        target.real["edge_vertices"]=array<double>(target_data,"edge_vertices",{vertices,3});
        target.index["edge_ends"]=array<std::int32_t>(target_data,"edge_ends",{edges,2});
        target.index["edge_adjacent"]=array<std::int32_t>(target_data,"edge_adjacent",{edges,2});
        target.real["edge_sector"]=array<double>(target_data,"edge_sector",{edges});
        target.real["edge_tangent"]=array<double>(target_data,"edge_tangent",{edges,3});
        target.real["edge_basis"]=array<double>(target_data,"edge_basis",{edges,2,3});
        indices(target.index["patch_ids"],patches,"patch ids"); indices(target.index["source_facet_ids"],nf,"facet ids");
        indices(target.index["edge_ends"],vertices,"edge vertices"); indices(target.index["edge_adjacent"],patches,"edge adjacency");
        scene.targets.push_back(std::move(target));
    }
    scene.index["paths"]=array<std::int32_t>(data,"paths",{np,3});
    for(py::ssize_t j=0;j<np;++j) {
        auto* path=scene.index["paths"].data()+3*j;
        if(path[0]<0 || path[0]>=scene.routes.size() || path[1]<-1 || path[1]>=static_cast<std::int64_t>(scene.targets.size())
            || (path[1]==-1?path[2]!=-1:(path[2]<0 || path[2]>=scene.routes.size())))
            throw std::invalid_argument("Invalid native path indices");
        if(path[1]>=0 && (scene.routes[path[0]].layers.back()!=scene.targets[path[1]].layer
            || scene.routes[path[2]].layers.back()!=scene.targets[path[1]].layer))
            throw std::invalid_argument("Native route does not terminate in the target layer");
    }
    return scene;
}
py::dict stats(const NativeV2Plan& plan) {
    auto lock=plan.acquire();
    py::dict d;
    d["owned_host_bytes"]=plan.workspace.host; d["owned_device_bytes"]=plan.workspace.device; d["workspace_peak_bytes"]=plan.workspace.peak;
    d["host_scratch_reservation_bytes"]=plan.scratch_host_reservation;
    d["host_input_bookkeeping_reservation_bytes"]=plan.controls?plan.controls->host_bookkeeping:0;
    d["preparation_peak_bytes"]=plan.preparation_peak;
    d["planned_workspace_bytes"]=plan.decision.peak;
    d["cache_bytes"]=plan.cache_bytes();d["cache_capacity_bytes"]=plan.decision.cache_capacity;d["cache_rebuildable"]=true;
    d["budget_bytes"]=plan.workspace.budget();
    d["execution_route"]=plan.decision.buffers.count("spreading.table")?"spreading":"direct";
#define COUNTER(name) d[#name]=plan.counters.name
    COUNTER(returned_bytes); COUNTER(fft_work_bytes); COUNTER(gpu_executions); COUNTER(probe_executions); COUNTER(fft_executions);
    COUNTER(host_to_device_bytes); COUNTER(device_to_host_bytes); COUNTER(cache_hits); COUNTER(cache_evictions);
    COUNTER(edge_pair_cache_hits);
#undef COUNTER
    py::dict blocks;
    blocks["frequency"]=plan.closed?0:plan.decision.frequency;
    blocks["tx"]=plan.closed?0:plan.decision.tx; blocks["nodes"]=plan.closed?0:plan.decision.nodes;
    d["effective_blocks"]=blocks;
    py::dict precision;
    precision["planning_probes"]="float64"; precision["geometry_storage"]="float64";
    precision["execution_arithmetic"]=plan.precision==V2Precision::Mixed?"float64":"float32";
    precision["numerical_execution_status"]="direct and lossless spreading FMC";
    precision["fft_type"]=plan.precision==V2Precision::Mixed?"cuFFT Z2D / Z2Z":"cuFFT C2R / C2C";
    precision["rf_output"]="float32"; precision["spectrum_output"]="complex64"; precision["time_output"]="float64";
    py::dict stages,fp64,fp32;
    for(int j=0;j<9;++j) {
        const auto name=v2_stage_names[j];
        precision[name]=plan.precision==V2Precision::Mixed?"float64":"float32";
        fp64[name]=plan.counters.stages[0][j];fp32[name]=plan.counters.stages[1][j];
    }
    stages["float64"]=fp64;stages["float32"]=fp32;d["native_stage_counts"]=stages;
    d["precision_map"]=precision;
    py::dict visibility;
    visibility["queries"]=plan.visibility_counts.queries;visibility["blocked_queries"]=plan.visibility_counts.blocked;
    visibility["box_tests"]=plan.visibility_counts.boxes;visibility["triangle_tests"]=plan.visibility_counts.triangles;
    visibility["fallback_queries"]=plan.visibility_counts.fallbacks;visibility["failed_queries"]=0;
    visibility["brute_force_queries"]=plan.visibility_counts.brute;visibility["bvh_queries"]=plan.visibility_counts.bvh;
    visibility["convex_queries"]=plan.visibility_counts.convex;visibility["cached_queries"]=plan.visibility_counts.cached;
    std::size_t nodes=0,depth=0,bytes=0;
    for(const auto& tree:plan.bvhs) { nodes+=tree.nodes;depth=std::max(depth,tree.depth);bytes+=tree.bytes; }
    visibility["bvh_nodes"]=nodes;visibility["bvh_depth"]=depth;visibility["bvh_device_bytes"]=bytes;
    visibility["leaf_capacity"]=v2_bvh_leaf_capacity;visibility["stack_capacity"]=v2_bvh_stack_capacity;
    visibility["traversal_budget_reservation_bytes"]=plan.workspace.local_reservation;
    visibility["kernel_local_bytes_per_thread"]=plan.visibility_local_per_thread;
    visibility["tree_build_seconds"]=plan.bvh_build_seconds;visibility["tree_upload_seconds"]=plan.bvh_upload_seconds;
    visibility["preparation_visibility_seconds"]=plan.prepare_visibility_seconds;
    visibility["response_visibility_seconds"]=plan.response_visibility_seconds;
    visibility["rf_synthesis_seconds"]=plan.rf_synthesis_seconds;
    visibility["timing_boundary"]="stream synchronized before launch and after counter download; includes kernel and counters";
    if(plan.controls) {
        const auto& c=*plan.controls;
        visibility["requested_algorithm"]=c.visibility_algorithm;visibility["occlusion_scope"]=c.scene_occlusion?"scene":"target";
        visibility["diagnostics_enabled"]=c.visibility_diagnostics;
        std::string actual=c.visibility_algorithm;
        if(!c.visibility) actual="disabled";
        else if(actual=="auto") {
            actual=c.scene_occlusion?"bvh":"brute_force";
            if(!c.scene_occlusion && c.integration_chunk_size) {
                std::size_t convex=0;for(const auto& target:plan.scene->targets) convex+=target.topology==1;
                if(convex) actual=convex==plan.scene->targets.size()?"convex":"convex_or_brute_force";
            }
        }
        visibility["resolved_algorithm"]=actual;
    }
    d["visibility"]=visibility;
    return d;
}
template<class T> py::array_t<T> shaped(std::initializer_list<py::ssize_t> dimensions) {
    return py::array_t<T>(std::vector<py::ssize_t>(dimensions));
}
py::dict probe_arrays(const V2ProbeResult& result) {
    const auto ns=static_cast<py::ssize_t>(result.sources),nq=static_cast<py::ssize_t>(result.nodes);
    auto tau=shaped<double>({ns,nq}),loss=shaped<double>({ns,nq});
    auto amplitude=shaped<std::complex<double>>({ns,nq}),ga=shaped<std::complex<double>>({ns,nq,3});
    auto ds=shaped<double>({ns,nq,3}),de=shaped<double>({ns,nq,3});
    auto gt=shaped<double>({ns,nq,3}),gl=shaped<double>({ns,nq,3}),h=shaped<double>({ns,nq,3,3});
    auto vertices=shaped<double>({ns,nq,static_cast<py::ssize_t>(result.vertex_count),3});
    auto valid=shaped<bool>({ns,nq});
    py::array status(py::dtype("U32"),std::vector<py::ssize_t>{ns,nq});
    auto* characters=static_cast<std::uint32_t*>(status.mutable_data());
    std::memset(characters,0,status.nbytes());
    const char* names[]={"ok","unsupported_near_interface","unsupported_grazing","unsupported_critical"};
    for(std::size_t j=0;j<result.rays.size();++j) {
        const auto& ray=result.rays[j];
        tau.mutable_data()[j]=ray.tau;loss.mutable_data()[j]=ray.attenuation;
        amplitude.mutable_data()[j]={ray.amplitude.real,ray.amplitude.imag};valid.mutable_data()[j]=ray.status==0;
        const auto* label=names[ray.status];
        for(std::size_t k=0;label[k];++k) characters[j*32+k]=static_cast<unsigned char>(label[k]);
        const V2Vector<double> vectors[]={ray.directions_start,ray.directions_end,ray.time_gradient,ray.loss_gradient};
        double* destinations[]={ds.mutable_data()+3*j,de.mutable_data()+3*j,gt.mutable_data()+3*j,gl.mutable_data()+3*j};
        for(int k=0;k<4;++k) { destinations[k][0]=vectors[k].x;destinations[k][1]=vectors[k].y;destinations[k][2]=vectors[k].z; }
        for(int k=0;k<3;++k) ga.mutable_data()[3*j+k]={ray.amplitude_gradient[k].real,ray.amplitude_gradient[k].imag};
        std::copy(ray.travel_hessian,ray.travel_hessian+9,h.mutable_data()+9*j);
    }
    std::copy(result.vertices.begin(),result.vertices.end(),vertices.mutable_data());
    py::dict out;
    out["tau"]=tau;out["amplitude"]=amplitude;out["attenuation"]=loss;out["directions_start"]=ds;out["directions_end"]=de;
    out["time_gradient"]=gt;out["loss_gradient"]=gl;out["amplitude_gradient"]=ga;out["travel_hessian"]=h;
    out["vertices"]=vertices;out["valid"]=valid;out["status"]=status;
    return out;
}
struct ParsedChunk {
    std::vector<double> points,normals,weights;
    std::vector<std::int64_t> edges,patches;
    std::size_t count{},target{},route{};
    bool edge{};
    V2NodeChunkView upload(NativeV2Plan& plan) const {
        plan.upload("chunk.points",points.data(),points.size()*sizeof(double));
        plan.upload("chunk.normals",normals.data(),normals.size()*sizeof(double));
        plan.upload("chunk.weights",weights.data(),weights.size()*sizeof(double));
        plan.upload("chunk.edges",edges.data(),edges.size()*sizeof(std::int64_t));
        plan.upload("chunk.patches",patches.data(),patches.size()*sizeof(std::int64_t));
        return {static_cast<double*>(plan.existing_buffer("chunk.points")),static_cast<double*>(plan.existing_buffer("chunk.normals")),
            static_cast<double*>(plan.existing_buffer("chunk.weights")),static_cast<std::int64_t*>(plan.existing_buffer("chunk.edges")),
            static_cast<std::int64_t*>(plan.existing_buffer("chunk.patches")),count,target,route,edge,bool(plan.controls->integration_chunk_size)};
    }
};
ParsedChunk parse_chunk(const NativeV2Plan& plan,std::size_t target,const std::string& kind,const py::dict& data,std::size_t route=0) {
    plan.require_open();
    if(target>=plan.scene->targets.size() || route>=plan.scene->routes.size() || (kind!="surface" && kind!="edge"))
        throw std::invalid_argument("Invalid V2 chunk target, kind or route");
    const auto nq=extent(data,"points",2);
    if(nq<1) throw std::invalid_argument("Empty V2 node chunk");
    ParsedChunk parsed;parsed.count=nq;parsed.target=target;parsed.route=route;parsed.edge=kind=="edge";
    parsed.points=array<double>(data,"points",{nq,3});parsed.weights=array<double>(data,"weights",{nq});
    for(auto weight:parsed.weights) if(weight<=0) throw std::invalid_argument("V2 node weights must be positive");
    if(parsed.edge) {
        parsed.edges=array<std::int64_t>(data,"edge_ids",{nq});
        for(auto edge:parsed.edges) if(edge<0 || edge>=plan.scene->targets[target].edges) throw std::invalid_argument("Invalid physical edge index");
    } else {
        parsed.normals=array<double>(data,"normals",{nq,3});parsed.patches=array<std::int64_t>(data,"patch_ids",{nq});
        for(auto patch:parsed.patches) if(patch<-1 || patch>=static_cast<std::int64_t>(plan.scene->targets[target].patches))
            throw std::invalid_argument("Invalid physical patch index");
    }
    return parsed;
}
int material_code(const std::string& material) {
    if(material!="soft" && material!="rigid") throw std::invalid_argument("Expected soft or rigid material");
    return material=="rigid"?1:0;
}
V2Vector<double> vector3(const std::vector<double>& data,std::size_t start=0) { return {data[start],data[start+1],data[start+2]}; }
void unit(V2Vector<double> vector) {
    if(std::abs(std::sqrt(v2_dot(vector,vector))-1)>1e-12) throw std::invalid_argument("Edge geometry must have unit length");
}
py::dict fmc_arrays(NativeV2Plan& plan,V2SpectrumView view,int outputs) {
    const auto b=static_cast<py::ssize_t>(view.batch),p=static_cast<py::ssize_t>(view.paths),e=static_cast<py::ssize_t>(view.receivers);
    const auto n=static_cast<py::ssize_t>(plan.controls->samples),h=static_cast<py::ssize_t>(view.bins);
    py::dict result;V2OutputViews destination;
    auto rf=shaped<float>({b,e,n});result["rf"]=rf;destination.rf=rf.mutable_data();
    for(auto name:{"spectrum","component_rf","mechanism_rf","relative_error","mechanism_norms"}) result[name]=py::none();
    if(outputs&1) { auto value=shaped<std::complex<float>>({b,e,h});result["spectrum"]=value;destination.spectrum=value.mutable_data(); }
    if(outputs&2) { auto value=shaped<float>({b,p,e,n});result["component_rf"]=value;destination.components=value.mutable_data(); }
    if(outputs&4) {
        auto value=shaped<float>({b,3,p,e,n});result["mechanism_rf"]=value;destination.mechanisms=value.mutable_data();
        if(!plan.controls->integration_chunk_size) {
            auto norms=shaped<double>({b,3,p});result["mechanism_norms"]=norms;destination.mechanism_norms=norms.mutable_data();
        }
    }
    if(outputs&6) { auto value=shaped<double>({b});result["relative_error"]=value;destination.relative_error=value.mutable_data(); }
    py::dict legs;std::vector<std::pair<std::string,py::array_t<std::uint64_t>>> counts;
    for(std::size_t target=0;!plan.controls->integration_chunk_size && target<plan.scene->targets.size();++target)
        for(auto route:v2_target_routes(plan,target)) for(auto kind:{"surface","edge"}) {
            const auto key="counts."+std::to_string(target)+"."+std::to_string(route)+"."+kind;
            auto value=shaped<std::uint64_t>({e,5});legs[key.c_str()]=value;counts.emplace_back(key,value);
        }
    {
        py::gil_scoped_release release;ContextScope scope(*plan.context);
        cuda_check(cudaStreamSynchronize(plan.stream->get()),"begin V2 RF synthesis timing");
        const auto rf_started=std::chrono::steady_clock::now();
        finish_v2_fmc(plan,view,outputs);download_v2_fmc(plan,view,outputs,destination);
        for(auto& item:counts) {
            const auto bytes=item.second.nbytes();
            cuda_check(cudaMemcpyAsync(item.second.mutable_data(),plan.existing_buffer(item.first),bytes,cudaMemcpyDeviceToHost,plan.stream->get()),"read V2 path diagnostics");
            plan.counters.device_to_host_bytes+=bytes;plan.counters.returned_bytes+=bytes;
        }
        cuda_check(cudaStreamSynchronize(plan.stream->get()),"finish V2 diagnostics");
        plan.rf_synthesis_seconds+=std::chrono::duration<double>(std::chrono::steady_clock::now()-rf_started).count();
    }
    result["leg_counts"]=legs;return result;
}
}
void bind_layered_v2(py::module_& module) {
    module.attr("layered_v2_schema_version")=1;
    module.attr("layered_v2_visibility_version")=1;
    py::register_exception<V2NotImplemented>(module,"_V2NotImplementedError",PyExc_NotImplementedError);
    py::register_exception<V2FloatingPointError>(module,"_V2FloatingPointError",PyExc_FloatingPointError);
    py::register_exception<V2BudgetError>(module,"_V2BudgetError",PyExc_MemoryError);
    py::class_<NativeV2Plan,std::shared_ptr<NativeV2Plan>>(module,"NativeV2Plan")
        .def("stats",&stats)
        .def("close",[](NativeV2Plan& plan) { py::gil_scoped_release release; plan.close(); })
        .def("configure_workspace",[](NativeV2Plan& plan,std::size_t tx,std::size_t frequencies,int outputs) {
            auto lock=plan.acquire();py::gil_scoped_release release;plan.configure_workspace(tx,frequencies,outputs);
        })
        .def("_reserve_host",[](NativeV2Plan& plan,std::size_t bytes) {
            auto lock=plan.acquire();plan.require_open();ContextScope scope(*plan.context);plan.make_room(bytes);plan.workspace.add_host(bytes);
        })
        .def("_can_reserve",[](NativeV2Plan& plan,std::size_t bytes) {
            auto lock=plan.acquire();plan.require_open();plan.discard_prefix("probe.");plan.discard_prefix("support.");
            return v2_add(v2_add(plan.workspace.host,plan.workspace.device),bytes)<=plan.workspace.budget();
        })
        .def("_release_host",[](NativeV2Plan& plan,std::size_t bytes) {
            auto lock=plan.acquire();if(!plan.closed) plan.workspace.remove_host(bytes);
        })
        .def("_retain_prepared",[](NativeV2Plan& plan,std::size_t bytes) {
            auto lock=plan.acquire();plan.require_open();plan.workspace.add_host(bytes);plan.prepared_host=v2_add(plan.prepared_host,bytes);
        })
        .def("_release_prepared",[](NativeV2Plan& plan,std::size_t bytes) {
            auto lock=plan.acquire();plan.require_open();
            if(bytes>plan.prepared_host) throw std::logic_error("Invalid V2 prepared host release");
            plan.workspace.remove_host(bytes);plan.prepared_host-=bytes;++plan.counters.cache_evictions;
        })
        .def("_probe_node_limit",[](NativeV2Plan& plan,std::size_t sources,std::size_t route) {
            auto lock=plan.acquire();plan.require_open();
            if(!sources || route>=plan.scene->routes.size()) throw std::invalid_argument("Invalid probe extent");
            plan.discard_prefix("probe.");
            const auto used=v2_add(plan.workspace.host,plan.workspace.device),vertex=plan.scene->routes[route].layers.size()+1;
            const auto per=v2_add(v2_mul(sources,v2_add(1400,v2_mul(vertex,96))),512);
            const auto overhead=v2_add(v2_mul(sources,48),plan.controls->geometry_scratch);
            if(v2_add(used,v2_add(overhead,per))>plan.workspace.budget()) throw V2BudgetError("Insufficient workspace for one planning probe");
            return (plan.workspace.budget()-used-overhead)/per;
        })
        .def("_probe_return_bytes",[](NativeV2Plan& plan,std::size_t sources,std::size_t nodes,std::size_t route) {
            auto lock=plan.acquire();plan.require_open();
            if(route>=plan.scene->routes.size()) throw std::invalid_argument("Invalid probe route");
            return v2_mul(v2_mul(sources,nodes),v2_add(377,v2_mul(plan.scene->routes[route].layers.size()+1,24)));
        })
        .def("probe",[](NativeV2Plan& plan,py::array sources,py::array points,py::object route_id) {
            auto lock=plan.acquire();plan.require_open();
            py::dict data;data["sources"]=sources;data["points"]=points;data["route"]=route_id;
            const auto ns=extent(data,"sources",2),nq=extent(data,"points",2);
            if(ns<1 || nq<1) throw std::invalid_argument("Probe endpoints must be nonempty");
            auto route=integer(data,"route");
            if(route>=plan.scene->routes.size()) throw std::invalid_argument("Invalid probe route");
            const auto vertices=plan.scene->routes[route].layers.size()+1;
            HostReservation reserve(plan,v2_add(v2_mul(ns+nq,24),v2_mul(v2_mul(ns,nq),v2_add(sizeof(V2Ray<double>),v2_mul(vertices,24)))));
            auto s=array<double>(data,"sources",{ns,3}),p=array<double>(data,"points",{nq,3});
            V2ProbeResult result;
            { py::gil_scoped_release release; result=probe_v2(plan,s,p,route); }
            return probe_arrays(result);
        })
        .def("_support_bounds",[](NativeV2Plan& plan,std::size_t target,py::array corners) {
            auto lock=plan.acquire();plan.require_open();
            py::dict data;data["corners"]=corners;
            HostReservation reserve(plan,v2_add(v2_mul(plan.scene->elements,96),v2_mul(v2_mul(plan.scene->elements,plan.scene->aperture_nodes),32)));
            auto values=array<double>(data,"corners",{static_cast<py::ssize_t>(plan.scene->elements),4,3});
            V2SupportResult result;
            { py::gil_scoped_release release;result=support_v2(plan,target,values); }
            py::dict out;out["min_delay"]=result.minimum;out["max_delay"]=result.maximum;
            out["ambiguous_patch_signs"]=result.ambiguous;out["outside"]=result.outside;return out;
        })
        .def("begin_spectral",[](NativeV2Plan& plan,py::array frequencies,py::array tx) {
            auto lock=plan.acquire();plan.require_open();py::dict data;data["frequencies"]=frequencies;data["tx"]=tx;
            auto f=array<double>(data,"frequencies",{extent(data,"frequencies",1)});
            auto indices=array<std::int64_t>(data,"tx",{extent(data,"tx",1)});
            py::gil_scoped_release release;begin_v2_spectral(plan,std::move(f),std::move(indices));
        })
        .def("accumulate_chunk",[](NativeV2Plan& plan,std::size_t target,std::string kind,py::dict data) {
            auto lock=plan.acquire();plan.require_open();
            if(!plan.execution_active) throw std::runtime_error("No active V2 response execution");
            auto parsed=parse_chunk(plan,target,kind,data);
            plan.current_chunk_key=data.contains("_cache_key")?py::cast<std::string>(data["_cache_key"]):std::string();
            struct Unpin { NativeV2Plan& plan;~Unpin() { plan.unpin_cache(); } } unpin{plan};
            py::gil_scoped_release release;ContextScope scope(*plan.context);
            auto chunk=parsed.upload(plan);
            if(plan.spreading_active) deposit_v2_chunk(plan,chunk);
            else if(chunk.edge) accumulate_v2_edges(plan,chunk);else accumulate_v2_surface(plan,chunk);
            check_v2_execution(plan);
            plan.validate_cache();
        })
        .def("end_spectral",[](NativeV2Plan& plan) {
            auto lock=plan.acquire();plan.require_open();
            if(!plan.execution_active) throw std::runtime_error("No active V2 response execution");
            auto output=shaped<std::complex<float>>({3,static_cast<py::ssize_t>(plan.scene->paths),static_cast<py::ssize_t>(plan.execution_tx.size()),
                static_cast<py::ssize_t>(plan.scene->elements),static_cast<py::ssize_t>(plan.execution_frequencies.size())});
            { py::gil_scoped_release release;end_v2_spectral(plan,output.mutable_data()); }
            return output;
        })
        .def("abort_execution",[](NativeV2Plan& plan) { auto lock=plan.acquire();py::gil_scoped_release release;abort_v2_execution(plan); })
        .def("begin_fmc",[](NativeV2Plan& plan,py::array tx,int outputs) {
            auto lock=plan.acquire();plan.require_open();py::dict data;data["tx"]=tx;
            auto indices=array<std::int64_t>(data,"tx",{extent(data,"tx",1)});
            py::gil_scoped_release release;begin_v2_fmc(plan,std::move(indices),outputs);
        })
        .def("store_fmc_block",[](NativeV2Plan& plan,std::size_t first) {
            auto lock=plan.acquire();plan.require_open();py::gil_scoped_release release;store_v2_fmc_block(plan,first);
        })
        .def("finish_spreading",[](NativeV2Plan& plan) {
            auto lock=plan.acquire();plan.require_open();py::gil_scoped_release release;finish_v2_spreading(plan);
        })
        .def("end_fmc",[](NativeV2Plan& plan) {
            auto lock=plan.acquire();plan.require_open();
            if(!plan.fmc_active || plan.execution_active || plan.fmc_next!=plan.controls->active.size()) throw std::runtime_error("V2 FMC is not complete");
            V2SpectrumView view{plan.existing_buffer("fmc.full"),plan.scene->paths,plan.fmc_tx.size(),plan.scene->elements,plan.controls->transform_nfft/2+1};
            auto result=fmc_arrays(plan,view,plan.fmc_outputs);
            { py::gil_scoped_release release;abort_v2_fmc(plan); }
            return result;
        })
        .def("abort_fmc",[](NativeV2Plan& plan) { auto lock=plan.acquire();py::gil_scoped_release release;abort_v2_fmc(plan); })
        .def("install_preparation",[](NativeV2Plan& plan,py::dict summary) {
            auto lock=plan.acquire();plan.require_open();
            if(plan.prepared) throw std::runtime_error("V2 preparation is already installed");
            if(integer(summary,"schema",1)!=1) throw std::invalid_argument("Invalid V2 preparation schema");
            auto counts=py::cast<py::tuple>(summary["node_counts"]);
            if(counts.size()!=plan.scene->targets.size()) throw std::invalid_argument("V2 preparation target count differs");
            std::vector<std::pair<std::size_t,std::size_t>> nodes;
            for(auto row:counts) {
                auto item=py::cast<py::tuple>(row);
                if(item.size()!=2) throw std::invalid_argument("Invalid V2 node counts");
                py::dict values;values["surface"]=item[0];values["edge"]=item[1];
                nodes.emplace_back(integer(values,"surface",1),integer(values,"edge",plan.controls->surface_only?0:1));
            }
            auto auxiliary=integer(summary,"auxiliary_factor",1);
            if(auxiliary&(auxiliary-1)) throw std::invalid_argument("Auxiliary factor must be a power of two");
            auto minimum=scalar(summary,"min_delay"),maximum=scalar(summary,"max_delay");
            if(minimum<0 || maximum<minimum || plan.controls->t0>minimum+1e-12
                || plan.controls->t0+plan.controls->samples/plan.controls->fs<=maximum+2*plan.controls->pulse_center)
                throw std::invalid_argument("record truncates V2 propagation or pulse support");
            const auto prepared_bytes=static_cast<std::size_t>(integer(summary,"host_prepared_bytes"));
            if(plan.prepared_host && plan.prepared_host!=prepared_bytes) throw std::logic_error("V2 prepared host reservation differs from owned arrays");
            plan.workspace.add_host(v2_add(plan.prepared_host?0:prepared_bytes,v2_mul(nodes.capacity(),sizeof(nodes[0]))));
            plan.node_counts=std::move(nodes);plan.auxiliary_factor=auxiliary;plan.prepared=true;
            plan.preparation_peak=plan.workspace.peak;
            plan.discard_prefix("probe.");plan.discard_prefix("support.");
        });
    module.def("create_layered_v2_plan",[](py::dict geometry,py::dict controls) {
        const auto budget=static_cast<std::size_t>(integer(controls,"workspace_bytes",1));
        const auto host=static_cast<std::size_t>(integer(controls,"host_snapshot_bytes"));
        const auto payload=v2_add(input_bytes(geometry),input_bytes(controls));
        if(v2_add(host,v2_add(payload,sizeof(V2SceneData)+sizeof(V2Controls)))>budget)
            throw V2BudgetError("Native input copies exceed the declared workspace before allocation");
        auto settings=parse_controls(controls); auto data=parse_scene(geometry,settings);
        py::gil_scoped_release release;
        return std::make_shared<NativeV2Plan>(std::move(data),std::move(settings));
    });
#if MUSS_CPP_TEST_HOOKS
    module.def("_v2_test_surface_pair",[](std::complex<double> u,std::complex<double> du,std::complex<double> v,
        std::complex<double> dv,bool tx_lit,bool rx_lit,double rho) {
        if(!(rho>0) || !std::isfinite(rho)) throw std::invalid_argument("Invalid surface pair density");
        py::gil_scoped_release release;return test_v2_surface_pair(u,du,v,dv,tx_lit,rx_lit,rho);
    });
    module.def("_v2_test_segments",[](NativeV2Plan& plan,std::size_t target,py::array starts,py::array ends,int capacity) {
        auto lock=plan.acquire();plan.require_open();
        if(target>=plan.scene->targets.size() || capacity<1 || capacity>v2_bvh_stack_capacity)
            throw std::invalid_argument("Invalid segment test target or stack capacity");
        py::dict data;data["starts"]=starts;data["ends"]=ends;
        const auto count=extent(data,"starts",2);
        if(count<1) throw std::invalid_argument("Empty segment query");
        HostReservation reservation(plan,v2_mul(count,64));
        auto a=array<double>(data,"starts",{count,3}),b=array<double>(data,"ends",{count,3});
        std::vector<unsigned char> values;
        { py::gil_scoped_release release;values=test_v2_segments(plan,target,a,b,capacity); }
        auto result=shaped<bool>({count});
        for(py::ssize_t j=0;j<count;++j) result.mutable_data()[j]=values[j]!=0;
        return result;
    });
    module.def("_v2_test_set_failure",[](py::object stage,int after) {
        v2_set_failure(stage.is_none()?std::string():py::cast<std::string>(stage),after);
    },py::arg("stage"),py::arg("after")=1);
    module.def("_v2_test_set_allocation_failure",&v2_set_allocation_failure,py::arg("after")=1);
    module.def("_v2_test_resource_counts",[] {
        py::dict out;out["context_leases"]=live_v2_context_leases.load();out["allocations"]=live_allocations.load();
        out["streams"]=live_streams.load();out["fft_plans"]=live_fft_plans.load();return out;
    });
    module.def("_v2_test_spreading",[](py::array positions,py::array constant,py::array slope,std::size_t length,int order,py::array active,py::array frequencies) {
        if(length<2 || length>INT_MAX || order<8 || order>20 || order%2) throw std::invalid_argument("Invalid spreading test dimensions");
        py::dict data;data["positions"]=positions;data["constant"]=constant;data["slope"]=slope;data["active"]=active;data["frequencies"]=frequencies;
        const auto n=extent(data,"positions",1),nf=extent(data,"active",1);
        if(n<1 || nf<1) throw std::invalid_argument("Empty spreading test input");
        auto x=array<double>(data,"positions",{n}),f=array<double>(data,"frequencies",{nf});
        auto c=array<std::complex<double>>(data,"constant",{n}),d=array<std::complex<double>>(data,"slope",{n});
        auto bins=array<std::int64_t>(data,"active",{nf});
        for(auto bin:bins) if(bin<0 || bin>=length) throw std::invalid_argument("Invalid spreading test bin");
        V2SpreadingTestResult result;
        { py::gil_scoped_release release;result=test_v2_spreading(x,c,d,length,order,bins,f); }
        auto table=shaped<double>({4100,order});std::copy(result.table.begin(),result.table.end(),table.mutable_data());
        auto train=shaped<std::complex<double>>({static_cast<py::ssize_t>(length)}),derivative=shaped<std::complex<double>>({static_cast<py::ssize_t>(length)});
        auto response=shaped<std::complex<double>>({nf});
        std::copy(result.train.begin(),result.train.end(),train.mutable_data());std::copy(result.derivative.begin(),result.derivative.end(),derivative.mutable_data());
        std::copy(result.response.begin(),result.response.end(),response.mutable_data());
        py::dict out;out["table"]=table;out["train"]=train;out["derivative"]=derivative;out["response"]=response;return out;
    });
    module.def("_v2_test_cast",[](py::array values) {
        if(!(values.flags()&py::array::c_style) || (!values.dtype().is(py::dtype::of<double>()) && !values.dtype().is(py::dtype::of<std::complex<double>>())))
            throw std::invalid_argument("Expected contiguous float64 or complex128 values");
        const bool complex=values.dtype().is(py::dtype::of<std::complex<double>>());
        std::vector<py::ssize_t> shape(values.shape(),values.shape()+values.ndim());
        py::array output(complex?py::dtype::of<std::complex<float>>():py::dtype::of<float>(),shape);
        V2SceneData scene;V2Controls controls;controls.workspace_bytes=std::size_t(1024)*1024*1024;
        NativeV2Plan plan(std::move(scene),std::move(controls));
        {
            py::gil_scoped_release release;ContextScope scope(*plan.context);
            plan.upload("test.cast",values.data(),values.nbytes());
            auto* out=static_cast<float*>(plan.buffer("test.output",output.nbytes()));
            auto* error=plan.buffer("execution.error",sizeof(int));cuda_check(cudaMemsetAsync(error,0,sizeof(int),plan.stream->get()),"clear V2 cast test status");
            cast_v2_float(plan,static_cast<double*>(plan.existing_buffer("test.cast")),out,values.size()*(complex?2:1));check_v2_execution(plan);
            cuda_check(cudaMemcpyAsync(output.mutable_data(),out,output.nbytes(),cudaMemcpyDeviceToHost,plan.stream->get()),"read V2 cast test");
            cuda_check(cudaStreamSynchronize(plan.stream->get()),"finish V2 cast test");
        }
        return output;
    });
    module.def("_v2_test_finish",[](py::array spectrum,std::size_t nfft,std::size_t samples,int outputs,std::string precision) {
        if(precision!="mixed" && precision!="fp32_execution") throw std::invalid_argument("Invalid finish precision");
        const auto dtype=precision=="mixed"?py::dtype::of<std::complex<double>>():py::dtype::of<std::complex<float>>();
        if(!(spectrum.flags()&py::array::c_style) || !spectrum.dtype().is(dtype) || spectrum.ndim()!=5
            || spectrum.shape(0)!=3 || nfft<2 || nfft%2 || samples<1 || samples>nfft || spectrum.shape(4)!=nfft/2+1 || outputs<0 || outputs>7)
            throw std::invalid_argument("Invalid V2 finish test shape or controls");
        for(int axis=1;axis<4;++axis) if(spectrum.shape(axis)<1) throw std::invalid_argument("Empty V2 finish axis");
        V2SceneData scene;scene.paths=spectrum.shape(1);scene.elements=spectrum.shape(3);
        V2Controls controls;controls.precision=precision=="mixed"?V2Precision::Mixed:V2Precision::Fp32Execution;controls.samples=samples;controls.transform_nfft=nfft;controls.workspace_bytes=std::size_t(1024)*1024*1024;
        NativeV2Plan plan(std::move(scene),std::move(controls));
        {
            py::gil_scoped_release release;ContextScope scope(*plan.context);plan.upload("test.full",spectrum.data(),spectrum.nbytes());
            auto* error=plan.buffer("execution.error",sizeof(int));cuda_check(cudaMemsetAsync(error,0,sizeof(int),plan.stream->get()),"clear V2 finish test status");
        }
        V2SpectrumView view{plan.existing_buffer("test.full"),plan.scene->paths,static_cast<std::size_t>(spectrum.shape(2)),plan.scene->elements,nfft/2+1};
        return fmc_arrays(plan,view,outputs);
    });
    module.def("_v2_test_edge_kernel",[](py::array s,py::array r,py::object frame,py::array cu,py::array cv,double rho,std::string material,bool visible) {
        py::dict data;data["s"]=s;data["r"]=r;data["tangent"]=frame.attr("tangent");data["basis"]=frame.attr("basis");data["cu"]=cu;data["cv"]=cv;
        auto source=array<double>(data,"s",{3}),receiver=array<double>(data,"r",{3}),tangent=array<double>(data,"tangent",{3}),basis=array<double>(data,"basis",{2,3});
        auto u=array<double>(data,"cu",{2}),v=array<double>(data,"cv",{2});V2EdgeTestInput input;
        input.s=vector3(source);input.r=vector3(receiver);input.tangent=vector3(tangent);input.e0=vector3(basis);input.e1=vector3(basis,3);
        unit(input.s);unit(input.r);unit(input.tangent);unit(input.e0);unit(input.e1);
        auto residual=v2_cross(input.tangent,input.e0)-input.e1;
        if(std::sqrt(v2_dot(residual,residual))>1e-12) throw std::invalid_argument("Inconsistent edge frame orientation");
        input.sector=py::cast<double>(frame.attr("sector"));input.rho=rho;input.material=material_code(material);input.canonical=visible;
        if(!std::isfinite(rho) || rho<=0 || !std::isfinite(input.sector) || input.sector<=v2_pi<double>() || input.sector>2*v2_pi<double>()+1e-12)
            throw std::invalid_argument("Invalid edge material or sector");
        for(int j=0;j<2;++j) {
            if(u[j]<0 || u[j]>1 || v[j]<0 || v[j]>1) throw std::invalid_argument("Invalid illumination weight");
            input.cu[j]=u[j];input.cv[j]=v[j];
        }
        py::gil_scoped_release release;return test_v2_edge_kernel(input);
    },py::arg("s"),py::arg("r"),py::arg("frame"),py::arg("chi_u"),py::arg("chi_v"),py::arg("rho"),py::arg("material"),py::arg("canonical_visible")=true);
    module.def("_v2_test_surface_aperture",[](py::array g,py::array dg,py::array lit,py::array weights,double rho,std::string material) {
        py::dict data;data["g"]=g;data["dg"]=dg;data["lit"]=lit;data["weights"]=weights;
        const auto count=extent(data,"g",1);
        if(count<1 || !std::isfinite(rho) || rho<=0) throw std::invalid_argument("Invalid aperture test input");
        auto field=array<std::complex<double>>(data,"g",{count}),derivative=array<std::complex<double>>(data,"dg",{count});
        auto mask=array<double>(data,"lit",{count}),w=array<double>(data,"weights",{count});
        for(std::size_t j=0;j<mask.size();++j) if(mask[j]<0 || mask[j]>1 || w[j]<=0) throw std::invalid_argument("Invalid aperture test weights");
        auto code=material_code(material);py::gil_scoped_release release;return test_v2_surface_aperture(field,derivative,mask,w,rho,code);
    });
    module.def("_v2_test_trace_chunk",[](NativeV2Plan& plan,std::size_t target,std::string kind,py::dict data,std::size_t route) {
        auto lock=plan.acquire();auto parsed=parse_chunk(plan,target,kind,data,route);
        const auto ns=static_cast<py::ssize_t>(plan.scene->elements*plan.scene->aperture_nodes),nq=static_cast<py::ssize_t>(parsed.count);
        std::vector<V2Mask> masks(ns*nq);
        {
            py::gil_scoped_release release;ContextScope scope(*plan.context);
            auto chunk=parsed.upload(plan);auto rays=trace_v2_chunk(plan,chunk);apply_v2_visibility(plan,chunk,rays);
            cuda_check(cudaMemcpyAsync(masks.data(),rays.masks,masks.size()*sizeof(V2Mask),cudaMemcpyDeviceToHost,plan.stream->get()),"read V2 visibility test");
            cuda_check(cudaStreamSynchronize(plan.stream->get()),"finish V2 visibility test");
            plan.counters.device_to_host_bytes+=masks.size()*sizeof(V2Mask);
        }
        auto visible=shaped<bool>({ns,nq}),canonical=shaped<bool>({ns,nq}),valid=shaped<bool>({ns,nq});
        auto lit=parsed.edge?shaped<bool>({ns,nq,2}):shaped<bool>({ns,nq});
        auto front=parsed.edge?shaped<bool>({ns,nq,2}):shaped<bool>({ns,nq});
        for(std::size_t j=0;j<masks.size();++j) {
            visible.mutable_data()[j]=masks[j].visible;canonical.mutable_data()[j]=masks[j].canonical;
            valid.mutable_data()[j]=masks[j].valid;
            if(parsed.edge) { front.mutable_data()[2*j]=masks[j].front0;front.mutable_data()[2*j+1]=masks[j].front1; }
            else front.mutable_data()[j]=masks[j].front0;
            if(parsed.edge) { lit.mutable_data()[2*j]=masks[j].lit0;lit.mutable_data()[2*j+1]=masks[j].lit1; }
            else lit.mutable_data()[j]=masks[j].lit0;
        }
        py::dict out;out["visible"]=visible;out["canonical_visible"]=canonical;out["lit"]=lit;out["front"]=front;out["valid"]=valid;return out;
    });
#endif
}
}
