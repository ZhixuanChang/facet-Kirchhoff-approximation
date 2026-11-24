#include "layered_v2_bvh.hpp"
#include "layered_v2_plan.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <numeric>

namespace muss {
namespace {
struct Primitive { double low[3],high[3],center[3]; };
struct Builder {
    std::vector<Primitive> primitives;
    std::vector<std::uint32_t> indices;
    std::vector<V2BvhNode> nodes;
    std::size_t depth=0;
    std::uint32_t build(std::size_t first,std::size_t count,std::size_t level) {
        const auto index=static_cast<std::uint32_t>(nodes.size());nodes.emplace_back();
        V2BvhNode node;
        for(int axis=0;axis<3;++axis) {
            node.low[axis]=std::numeric_limits<double>::infinity();node.high[axis]=-node.low[axis];
            for(std::size_t j=first;j<first+count;++j) {
                const auto& p=primitives[indices[j]];
                node.low[axis]=std::min(node.low[axis],p.low[axis]);node.high[axis]=std::max(node.high[axis],p.high[axis]);
            }
        }
        depth=std::max(depth,level);
        if(count<=v2_bvh_leaf_capacity) { node.first=static_cast<std::uint32_t>(first);node.count=static_cast<std::uint32_t>(count); }
        else {
            int axis=0;
            for(int k=1;k<3;++k) if(node.high[k]-node.low[k]>node.high[axis]-node.low[axis]) axis=k;
            auto begin=indices.begin()+first,end=begin+count,middle=begin+count/2;
            std::nth_element(begin,middle,end,[&](auto a,auto b) {
                const auto x=primitives[a].center[axis],y=primitives[b].center[axis];return x==y?a<b:x<y;
            });
            node.left=build(first,count/2,level+1);node.right=build(first+count/2,count-count/2,level+1);
        }
        nodes[index]=node;return index;
    }
};
template<class T> void initialize(Builder& b,const std::vector<double>& triangles) {
    const auto count=triangles.size()/9;
    b.primitives.resize(count);b.indices.resize(count);std::iota(b.indices.begin(),b.indices.end(),0);
    b.nodes.reserve(2*count);
    const double eps=std::numeric_limits<T>::epsilon(),bary=std::max(1e-10,8*eps);
    for(std::size_t j=0;j<count;++j) for(int axis=0;axis<3;++axis) {
        double p[3];for(int k=0;k<3;++k) p[k]=static_cast<T>(triangles[j*9+k*3+axis]);
        const auto low=std::min({p[0],p[1],p[2]}),high=std::max({p[0],p[1],p[2]});
        const auto pad=8*bary*(std::abs(p[1]-p[0])+std::abs(p[2]-p[0]))+64*eps*std::max(std::abs(low),std::abs(high));
        b.primitives[j].low[axis]=std::nextafter(low-pad,-std::numeric_limits<double>::infinity());
        b.primitives[j].high[axis]=std::nextafter(high+pad,std::numeric_limits<double>::infinity());
        b.primitives[j].center[axis]=low/2+high/2;
        if(!std::isfinite(low) || !std::isfinite(high) || !std::isfinite(pad))
            throw std::invalid_argument("BVH geometry exceeds execution precision range");
    }
}
}
void build_v2_bvhs(NativeV2Plan& plan) {
    const bool use=plan.controls->visibility_algorithm=="bvh" ||
        (plan.controls->visibility_algorithm=="auto" && plan.controls->scene_occlusion);
    if(!use) return;
    const auto count=plan.controls->scene_occlusion?std::size_t(1):plan.scene->targets.size();
    plan.make_room(v2_mul(count,sizeof(V2BvhInfo)));plan.bvhs.resize(count);
    plan.workspace.add_host(v2_mul(plan.bvhs.capacity(),sizeof(V2BvhInfo)));
    for(std::size_t j=0;j<count;++j) {
        const auto& triangles=plan.controls->scene_occlusion?plan.scene->real.at("occluder_triangles"):plan.scene->targets[j].real.at("triangles");
        const auto facets=triangles.size()/9;
        if(facets>std::numeric_limits<std::uint32_t>::max()/2) throw std::overflow_error("BVH index range exceeded");
        const auto scratch=v2_add(1024,v2_mul(facets,sizeof(Primitive)+sizeof(std::uint32_t)+2*sizeof(V2BvhNode)));
        plan.make_room(scratch);plan.workspace.add_host(scratch);
        try {
            const auto start=std::chrono::steady_clock::now();
            Builder builder;
            if(plan.precision==V2Precision::Mixed) initialize<double>(builder,triangles);else initialize<float>(builder,triangles);
            if(facets) builder.build(0,facets,1);
            plan.bvh_build_seconds+=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
            auto prefix=std::string("bvh.")+std::to_string(j)+".";
            const auto upload=std::chrono::steady_clock::now();
            plan.upload(prefix+"nodes",builder.nodes.data(),v2_mul(builder.nodes.size(),sizeof(V2BvhNode)));
            v2_test_failure("bvh_upload");
            plan.upload(prefix+"indices",builder.indices.data(),v2_mul(builder.indices.size(),sizeof(std::uint32_t)));
            cuda_check(cudaStreamSynchronize(plan.stream->get()),"finish V2 BVH upload");
            plan.bvh_upload_seconds+=std::chrono::duration<double>(std::chrono::steady_clock::now()-upload).count();
            plan.bvhs[j]={builder.nodes.size(),builder.depth,facets,
                v2_add(v2_mul(builder.nodes.size(),sizeof(V2BvhNode)),v2_mul(builder.indices.size(),sizeof(std::uint32_t)))};
        } catch(...) { plan.workspace.remove_host(scratch);throw; }
        plan.workspace.remove_host(scratch);
    }
}
V2IntersectionView v2_intersection_view(NativeV2Plan& plan,std::size_t target) {
    V2IntersectionView view;
    const bool scene=plan.controls->scene_occlusion;
    const auto prefix=std::string("bvh.")+std::to_string(scene?0:target)+".";
    view.triangles=static_cast<const double*>(plan.existing_buffer(scene?"occluder_triangles":"target."+std::to_string(target)+".triangles"));
    view.facets=scene?plan.scene->real.at("occluder_triangles").size()/9:plan.scene->targets.at(target).facets;
    view.bvh=plan.controls->visibility_algorithm=="bvh" || (scene && plan.controls->visibility_algorithm=="auto");
    view.nodes=static_cast<const V2BvhNode*>(plan.existing_buffer(prefix+"nodes"));
    view.indices=static_cast<const std::uint32_t*>(plan.existing_buffer(prefix+"indices"));
    view.diagnostics=plan.controls->visibility_diagnostics;
    if(view.bvh && view.facets && (!view.nodes || !view.indices)) throw std::logic_error("Missing prepared V2 BVH");
    return view;
}
}
