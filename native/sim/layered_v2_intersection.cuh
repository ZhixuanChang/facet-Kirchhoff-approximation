#pragma once
#include "layered_v2_bvh.hpp"
#include "layered_v2_rays.cuh"

namespace muss {
template<class T> __device__ T v2_sub_down(T a,T b) {
    if constexpr(std::is_same_v<T,float>) return __fsub_rd(a,b);else return __dsub_rd(a,b);
}
template<class T> __device__ T v2_sub_up(T a,T b) {
    if constexpr(std::is_same_v<T,float>) return __fsub_ru(a,b);else return __dsub_ru(a,b);
}
template<class T> __device__ T v2_add_up(T a,T b) {
    if constexpr(std::is_same_v<T,float>) return __fadd_ru(a,b);else return __dadd_ru(a,b);
}
template<class T> __device__ T v2_div_down(T a,T b) {
    if constexpr(std::is_same_v<T,float>) return __fdiv_rd(a,b);else return __ddiv_rd(a,b);
}
template<class T> __device__ T v2_div_up(T a,T b) {
    if constexpr(std::is_same_v<T,float>) return __fdiv_ru(a,b);else return __ddiv_ru(a,b);
}
template<class T> __device__ T v2_bound_cast(double value,bool upper) {
    if constexpr(std::is_same_v<T,float>) return upper?__double2float_ru(value):__double2float_rd(value);
    else return value;
}
template<class T> __device__ bool v2_triangle_hit(V2Vector<T> start,V2Vector<T> end,const double* triangle) {
    const auto direction=end-start;
    const T bary=v2_max(T(1e-10),T(8)*v2_epsilon<T>()),endpoint=v2_max(T(1e-9),T(8)*v2_epsilon<T>());
    if(v2_dot(direction,direction)<T(1e-30)) return false;
    const auto a=v2_read<T>(triangle),b=v2_read<T>(triangle+3),c=v2_read<T>(triangle+6);
    const auto e1=b-a,e2=c-a,p=v2_cross(direction,e2);
    if constexpr(std::is_same_v<T,float>) {
        const auto normal=v2_cross(e1,e2);
        const T scale=v2_abs(normal.x)*(v2_abs(end.x)+v2_abs(a.x))+
            v2_abs(normal.y)*(v2_abs(end.y)+v2_abs(a.y))+v2_abs(normal.z)*(v2_abs(end.z)+v2_abs(a.z));
        if(v2_abs(v2_dot(end-a,normal))<=T(8)*v2_epsilon<T>()*scale) return false;
    }
    const auto determinant=v2_dot(e1,p);
    if(v2_abs(determinant)<T(1e-30)) return false;
    const auto inverse=T(1)/determinant;
    const auto s=start-a;
    const auto u=v2_dot(s,p)*inverse;
    if(u<-bary || u>T(1)+bary) return false;
    const auto q=v2_cross(s,e1);
    const auto v=v2_dot(direction,q)*inverse;
    if(v<-bary || u+v>T(1)+bary) return false;
    const auto t=v2_dot(e2,q)*inverse;
    if(!(t>endpoint && t<T(1)-endpoint)) return false;
    // Reject inconsistent reconstructed hits. BVH bounds use twice these
    // primitive/ray margins plus directed rounding, covering T-arithmetic
    // reconstruction error while preserving the selected execution precision.
    const T av[3]={a.x,a.y,a.z},bv[3]={b.x,b.y,b.z},cv[3]={c.x,c.y,c.z};
    const T sv[3]={start.x,start.y,start.z},dv[3]={direction.x,direction.y,direction.z};
    for(int axis=0;axis<3;++axis) {
        const T low=-v2_max(-av[axis],v2_max(-bv[axis],-cv[axis])),high=v2_max(av[axis],v2_max(bv[axis],cv[axis]));
        const T pad=T(4)*bary*(v2_abs(bv[axis]-av[axis])+v2_abs(cv[axis]-av[axis]))+
            T(32)*v2_epsilon<T>()*v2_max(v2_abs(low),v2_abs(high))+
            T(64)*v2_epsilon<T>()*(v2_abs(sv[axis])+v2_abs(dv[axis]));
        const T point=sv[axis]+t*dv[axis];
        if(!isfinite(point) || point<low-pad || point>high+pad) return false;
    }
    return true;
}
template<class T> __device__ bool v2_box_hit(V2Vector<T> start,V2Vector<T> end,const V2BvhNode& box) {
    const auto d=end-start;
    const T s[3]={start.x,start.y,start.z},v[3]={d.x,d.y,d.z};
    T lo=0,hi=1;
    for(int axis=0;axis<3;++axis) {
        const T pad=T(128)*v2_epsilon<T>()*(v2_abs(s[axis])+v2_abs(v[axis]));
        const T low=v2_sub_down(v2_bound_cast<T>(box.low[axis],false),pad);
        const T high=v2_add_up(v2_bound_cast<T>(box.high[axis],true),pad);
        if(v[axis]==0) { if(s[axis]<low || s[axis]>high) return false;continue; }
        const T lower=v2_sub_down(low,s[axis]),upper=v2_sub_up(high,s[axis]);
        const T a=v2_div_down(v[axis]>0?lower:upper,v[axis]);
        const T b=v2_div_up(v[axis]>0?upper:lower,v[axis]);
        if(!isfinite(a) || !isfinite(b)) continue;
        lo=v2_max(lo,a);hi=-v2_max(-hi,-b);
        if(lo>hi) return false;
    }
    return true;
}
template<class T> __device__ bool v2_brute_hit(V2Vector<T> start,V2Vector<T> end,V2IntersectionView view,V2QueryCounts& counts) {
    for(std::size_t j=0;j<view.facets;++j) {
        if(view.diagnostics) ++counts.triangles;
        if(v2_triangle_hit(start,end,view.triangles+9*j)) return true;
    }
    return false;
}
template<class T,bool Bvh> __device__ bool v2_blocked(V2Vector<T> start,V2Vector<T> end,V2IntersectionView view,V2QueryCounts& counts,int capacity=v2_bvh_stack_capacity) {
    ++counts.queries;
    if constexpr(!Bvh) { ++counts.brute;return v2_brute_hit(start,end,view,counts); }
    else {
    ++counts.bvh;
    if(!view.facets) return false;
    std::uint32_t stack[v2_bvh_stack_capacity];int size=1;stack[0]=0;
    while(size) {
        const auto& node=view.nodes[stack[--size]];
        if(view.diagnostics) ++counts.boxes;
        if(!v2_box_hit(start,end,node)) continue;
        if(node.count) {
            for(std::uint32_t k=0;k<node.count;++k) {
                if(view.diagnostics) ++counts.triangles;
                if(v2_triangle_hit(start,end,view.triangles+9*view.indices[node.first+k])) return true;
            }
        } else {
            if(size+2>capacity) { ++counts.fallbacks;return v2_brute_hit(start,end,view,counts); }
            stack[size++]=node.right;stack[size++]=node.left;
        }
    }
    return false;
    }
}
__device__ inline void v2_add_query_counts(V2QueryCounts* target,const V2QueryCounts& value) {
    auto* a=reinterpret_cast<unsigned long long*>(target);const auto* b=reinterpret_cast<const unsigned long long*>(&value);
    for(int j=0;j<9;++j) if(b[j]) atomicAdd(a+j,b[j]);
}
}
