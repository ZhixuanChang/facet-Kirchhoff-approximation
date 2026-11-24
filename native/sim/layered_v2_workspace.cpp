#include "layered_v2_workspace.hpp"
#include <algorithm>
#include <limits>
#include <set>
#include "layered_v2_rays.cuh"

namespace muss {
std::size_t v2_mul(std::size_t a, std::size_t b) {
    const auto limit=static_cast<std::size_t>(std::numeric_limits<std::ptrdiff_t>::max());
    if(b && a>limit/b) throw std::overflow_error("Facet V2 array extent exceeds signed address space");
    return a*b;
}
std::size_t v2_add(std::size_t a, std::size_t b) {
    const auto limit=static_cast<std::size_t>(std::numeric_limits<std::ptrdiff_t>::max());
    if(a>limit || b>limit-a) throw std::overflow_error("Facet V2 workspace size overflow");
    return a+b;
}
std::size_t v2_buffer_host_bytes(const std::string& name) { return v2_add(256,name.size()); }
void V2WorkspaceDecision::require(std::size_t extra) const {
    if(v2_add(v2_add(v2_add(host,device),local_reservation),extra)>budget_)
        throw V2BudgetError("Facet V2 minimum working set exceeds the declared combined host/device budget");
}
void V2WorkspaceDecision::add_host(std::size_t bytes) {
    require(bytes); host=v2_add(host,bytes); peak=std::max(peak,v2_add(v2_add(host,device),local_reservation));
}
void V2WorkspaceDecision::add_device(std::size_t bytes) {
    require(bytes); device=v2_add(device,bytes); peak=std::max(peak,v2_add(v2_add(host,device),local_reservation));
}
void V2WorkspaceDecision::add_local(std::size_t bytes) {
    require(bytes);local_reservation=v2_add(local_reservation,bytes);peak=std::max(peak,v2_add(v2_add(host,device),local_reservation));
}
template<class T> std::size_t bytes(const std::vector<T>& value) { return v2_mul(value.capacity(),sizeof(T)); }
std::size_t V2SceneData::storage_bytes() const {
    std::size_t result=sizeof(*this);
    for(const auto& item:real) result=v2_add(result,v2_add(bytes(item.second),v2_buffer_host_bytes(item.first)));
    for(const auto& item:index) result=v2_add(result,v2_add(bytes(item.second),v2_buffer_host_bytes(item.first)));
    result=v2_add(result,bytes(routes)); result=v2_add(result,bytes(targets));
    for(const auto& route:routes) result=v2_add(result,v2_add(bytes(route.events),bytes(route.layers)));
    for(const auto& target:targets) {
        for(const auto& item:target.real) result=v2_add(result,v2_add(bytes(item.second),v2_buffer_host_bytes(item.first)));
        for(const auto& item:target.index) result=v2_add(result,v2_add(bytes(item.second),v2_buffer_host_bytes(item.first)));
    }
    return result;
}
std::size_t V2Controls::storage_bytes() const {
    return v2_add(sizeof(*this),v2_add(bytes(active),v2_add(bytes(frequencies),bytes(pulse))));
}
bool v2_uses_spreading(const V2SceneData& s,const V2Controls& c) {
    if(!c.temporal_order) return false;
    for(std::size_t layer=0;layer<s.layers;++layer) if(s.real.at("layers")[3*layer+2]!=0) return false;
    return true;
}
V2WorkspaceDecision plan_v2_workspace(const V2SceneData& s,const V2PreparedSummary& summary,
    std::size_t requested_tx,std::size_t requested_frequencies,int outputs) {
    const auto& c=summary.controls;
    if(!requested_tx || !requested_frequencies || outputs<-1 || outputs>7) throw std::invalid_argument("Invalid V2 workspace request");
    auto b=std::min({requested_tx,c.tx_block,s.elements}),f=std::min(requested_frequencies,c.frequency_block);
    const auto panel=std::max(c.surface_panel,c.edge_panel);
    auto q=c.integration_chunk_size?c.integration_chunk_size:std::max(std::size_t(512),panel);
    std::size_t maximum=panel;
    for(const auto& count:summary.node_counts) maximum=std::max({maximum,count.first,count.second});
    q=std::min(q,maximum);
    const auto scalar=c.precision==V2Precision::Mixed?std::size_t(8):std::size_t(4),complex=2*scalar;
    const auto e=s.elements,a=s.aperture_nodes,p=s.paths,h=c.transform_nfft/2+1;
    const auto ray_bytes=c.precision==V2Precision::Mixed?sizeof(V2Ray<double>):sizeof(V2Ray<float>);
    const bool spread=outputs>=0 && v2_uses_spreading(s,c);
    const auto auxiliary=spread?v2_mul(summary.auxiliary_factor,c.transform_nfft):0;
    const auto& paths=s.index.at("paths");
    for(;;) {
        V2WorkspaceDecision d(c.workspace_bytes);d.tx=b;d.frequency=f;d.nodes=q;d.host=summary.host;d.device=summary.device;
        auto put=[&](const std::string& key,std::size_t count,std::size_t width) { d.buffers[key]=v2_mul(count,width); };
        const auto be=v2_mul(b,e),rows=v2_mul(3*p,be),sources=v2_mul(e,a);
        // Conservatively reserve the complete stack for every launched thread,
        // independently of which runtime algorithm branch each thread takes.
        const auto threads=v2_mul(std::min<std::size_t>((v2_mul(sources,q)+127)/128,65535),128);
        d.local_reservation=v2_mul(threads,summary.visibility_local_per_thread);
        if(!spread) put("execution.spectrum",v2_mul(rows,f),complex);
        put("execution.error",1,sizeof(int));
        put("execution.frequencies",f,8);put("execution.tx",b,8);
        if(outputs<0) put("execution.cast",v2_mul(rows,f),8);
        put("chunk.points",q,24);put("chunk.normals",q,24);put("chunk.weights",q,8);
        put("chunk.edges",q,8);put("chunk.patches",q,8);
        std::set<std::size_t> all_routes;std::size_t potential_cache=0;
        for(std::size_t target=0;target<s.targets.size();++target) {
            std::set<std::size_t> routes;std::size_t target_paths=0;
            for(std::size_t j=0;j<p;++j) if(paths[3*j+1]==target) { routes.insert(paths[3*j]);routes.insert(paths[3*j+2]);++target_paths; }
            all_routes.insert(routes.begin(),routes.end());
            auto active=v2_mul(v2_mul(routes.size(),v2_mul(sources,q)),ray_bytes+sizeof(V2Mask));
            if(c.cache_edge_pairs) active=v2_add(active,v2_mul(v2_mul(target_paths,v2_mul(v2_mul(be,a*a),q)),scalar));
            // Cache map/string ownership and lookup temporaries, independent of numerical data.
            active=v2_add(active,v2_mul(routes.size()+target_paths,v2_add(1024,v2_mul(b,32))));
            d.active_cache=std::max(d.active_cache,active);
            const auto counts=summary.node_counts[target];
            auto potential=v2_mul(v2_mul(routes.size(),v2_add(counts.first,counts.second)),v2_add(v2_mul(sources,ray_bytes+sizeof(V2Mask)),1024));
            if(c.cache_edge_pairs) potential=v2_add(potential,v2_mul(v2_mul(target_paths,v2_mul(v2_mul(e,e),a*a)),v2_mul(counts.second,scalar)));
            potential_cache=v2_add(potential_cache,potential);
            if(outputs>=0 && !c.integration_chunk_size) for(auto route:routes) for(auto kind:{"surface","edge"})
                put("counts."+std::to_string(target)+"."+std::to_string(route)+"."+kind,e*5,8);
        }
        for(auto route:all_routes) if(!spread) {
            put("surface.fields."+std::to_string(route),v2_mul(v2_mul(e,q),f),4*complex);
            put("edge.fields."+std::to_string(route),v2_mul(v2_mul(sources,q),f),complex);
        }
        for(std::size_t path=0;path<p;++path) if(paths[3*path+1]<0) {
            put("background.sources",b*a,24);
            put("background.rays."+std::to_string(paths[3*path]),v2_mul(b*a,sources),ray_bytes);
        }
        if(outputs>=0) {
            const auto group=outputs&4?3*p:(outputs&2?p:1),channels=v2_mul(be,group),total=v2_mul(be,c.samples);
            put("fmc.full",v2_mul(rows,h),complex);
            if(spread) {
                put("spreading.constant",v2_mul(rows,auxiliary),complex);put("spreading.slope",v2_mul(rows,auxiliary),complex);
                put("spreading.table",v2_mul(4100,c.temporal_order),scalar);
            }
            put("fft.packed",v2_mul(channels,h),complex);put("fft.raw",v2_mul(channels,c.transform_nfft),scalar);
            put("finish.rf_work",total,scalar);put("finish.rf32",total,4);
            if(outputs&1) { put("finish.total",be*h,complex);put("finish.spectrum32",be*h,8); }
            if(outputs&6) { put("finish.component_work",total*p,scalar);put("finish.errors",b,8); }
            if(outputs&2) put("finish.component32",total*p,4);
            if(outputs&4) {
                put("finish.mechanism_work",total*3*p,scalar);put("finish.mechanism32",total*3*p,4);
                if(!c.integration_chunk_size) put("finish.norms",b*3*p,8);
            }
        }
        // Simultaneous generated Python arrays, C++ upload copies, query vectors,
        // and a temporary returned tile when assembling a bounded response.
        d.scratch_host=v2_add(v2_mul(q,512),v2_add(v2_mul(b+f,32),outputs<0?v2_mul(rows*f,8):v2_mul(b,8)));
        d.scratch_host=v2_add(d.scratch_host,v2_add(16384,c.geometry_scratch));
        auto required=v2_add(d.local_reservation,v2_add(d.host,v2_add(d.device,v2_add(d.scratch_host,d.active_cache))));
        for(const auto& item:d.buffers) if(item.second) required=v2_add(required,v2_add(item.second,v2_buffer_host_bytes(item.first)));
        if(required<=c.workspace_bytes && outputs>=0) {
            const auto group=outputs&4?3*p:(outputs&2?p:1);
            auto work=summary.fft_bytes(be);
            if(group>1) work=std::max(work,summary.fft_bytes(be*group));
            if(spread) work=std::max(work,summary.complex_fft_bytes(rows,auxiliary));
            put("fft.work",work,1);required=v2_add(required,work?work+v2_buffer_host_bytes("fft.work"):0);
        }
        if(required<=c.workspace_bytes) {
            if(spread) d.frequency=c.active.size();
            d.cache_capacity=std::min(std::max(potential_cache,d.active_cache),c.workspace_bytes-(required-d.active_cache));
            d.peak=std::max(required-d.active_cache+d.cache_capacity,summary.preparation_peak);return d;
        }
        if(f>1 && !spread) f=std::max(std::size_t(1),f/2);
        else if(b>1) b=std::max(std::size_t(1),b/2);
        else if(q>panel) q=std::max(panel,q/2);
        else throw V2BudgetError("Facet V2 minimum working set exceeds the declared combined host/device budget");
    }
}
}
