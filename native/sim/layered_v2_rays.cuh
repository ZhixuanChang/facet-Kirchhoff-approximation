#pragma once
#include "layered_v2_plan.hpp"
#include "layered_v2_math.cuh"

namespace muss {
struct V2RayEnvironment {
    const double *layers{},*offsets{},*normal{},*origin{};
    const std::int32_t *links{},*events{},*route_layers{};
    std::size_t interfaces{},event_count{};
    double min_cos{},critical_cos{},min_distance{};
};
struct V2NodeChunkView {
    const double *points{},*normals{},*weights{};
    const std::int64_t *edge_ids{},*patch_ids{};
    std::size_t nodes{},target{},route{};
    bool edge{},streamed{};
};
struct V2Mask { unsigned char visible{},front0{},front1{},lit0{},lit1{},canonical{},valid{}; };
struct V2RayView {
    void* rays{};
    V2Mask* masks{};
    std::size_t sources{},nodes{};
    bool cached{};
    template<class T> __host__ __device__ V2Ray<T>* typed() const { return static_cast<V2Ray<T>*>(rays); }
};
struct V2ProbeResult {
    std::vector<V2Ray<double>> rays;
    std::vector<double> vertices;
    std::size_t sources{},nodes{},vertex_count{};
};
V2RayEnvironment v2_environment(NativeV2Plan& plan,std::size_t route);
V2ProbeResult probe_v2(NativeV2Plan& plan,const std::vector<double>& sources,const std::vector<double>& points,std::size_t route);
V2RayView trace_v2_chunk(NativeV2Plan& plan,const V2NodeChunkView& chunk);
V2RayView trace_v2_pairs(NativeV2Plan& plan,const std::string& name,std::size_t route,
    const double* sources,const double* points,std::size_t source_count,std::size_t point_count);
}
