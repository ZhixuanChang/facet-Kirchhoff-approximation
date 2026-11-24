#pragma once
#include "cuda_resources.hpp"
#include <complex>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace muss {
struct V2NotImplemented : std::logic_error { using std::logic_error::logic_error; };
struct V2FloatingPointError : std::runtime_error { using std::runtime_error::runtime_error; };
struct V2BudgetError : AllocationError { using AllocationError::AllocationError; };
enum class V2Precision { Mixed, Fp32Execution };
enum class V2Stage { Rays, Visibility, Surface, Edges, Background, Accumulation, InterpolationTable, Deposition, FFT };
inline constexpr const char* v2_stage_names[]={"rays","visibility","surface","edges","background","accumulation","interpolation_table","deposition","fft"};
enum class V2Status : int { Ok, NearInterface, Grazing, Critical, Singular, InvalidTopology, NonConverged };
struct V2RouteData {
    std::vector<std::int32_t> events, layers;
};
struct V2TargetData {
    int layer{}, material{}, topology{};
    std::size_t facets{}, traces{}, patches{}, edges{}, vertices{};
    std::map<std::string, std::vector<double>> real;
    std::map<std::string, std::vector<std::int32_t>> index;
};
struct V2SceneData {
    std::size_t layers{}, interfaces{}, elements{}, aperture_nodes{}, paths{};
    std::map<std::string, std::vector<double>> real;
    std::map<std::string, std::vector<std::int32_t>> index;
    std::vector<V2RouteData> routes;
    std::vector<V2TargetData> targets;
    std::size_t storage_bytes() const;
};
struct V2Controls {
    int device{};
    V2Precision precision=V2Precision::Mixed;
    std::size_t samples{}, transform_nfft{}, workspace_bytes{}, host_snapshot_bytes{};
    std::size_t frequency_block{}, tx_block{}, integration_chunk_size{};
    std::size_t surface_panel{}, edge_panel{};
    std::size_t snapshot_peak{},geometry_scratch{},host_bookkeeping{};
    int temporal_order{};
    bool visibility{}, cache_edge_pairs{};
    bool surface_only=false, scene_occlusion=false, visibility_diagnostics=false;
    std::string visibility_algorithm="auto";
    double fs{}, fc{}, t0{}, pulse_center{}, min_cos{}, critical_cos{}, min_interface_distance{};
    std::vector<std::int64_t> active;
    std::vector<double> frequencies;
    std::vector<std::complex<double>> pulse;
    std::size_t storage_bytes() const;
};
struct V2Counters {
    std::size_t stages[2][9]{};
    std::size_t returned_bytes{}, fft_work_bytes{}, gpu_executions{}, probe_executions{}, fft_executions{};
    std::size_t host_to_device_bytes{}, device_to_host_bytes{}, cache_hits{}, cache_evictions{};
    std::size_t edge_pair_cache_hits{};
};
std::size_t v2_mul(std::size_t a, std::size_t b);
std::size_t v2_add(std::size_t a, std::size_t b);
std::size_t v2_buffer_host_bytes(const std::string& name);
}
