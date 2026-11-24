#pragma once
#include "layered_v2_rays.cuh"
#include "layered_v2_finish.cuh"
namespace muss {
void begin_v2_spreading(NativeV2Plan& plan);
void deposit_v2_chunk(NativeV2Plan& plan,const V2NodeChunkView& chunk);
V2SpectrumView finish_v2_spreading(NativeV2Plan& plan);
void deposit_v2_background(NativeV2Plan& plan,V2RayView rays,std::size_t path);
struct V2SpreadingTestResult {
    std::vector<double> table;
    std::vector<std::complex<double>> train,derivative,response;
};
V2SpreadingTestResult test_v2_spreading(const std::vector<double>& positions,const std::vector<std::complex<double>>& constant,
    const std::vector<std::complex<double>>& slope,std::size_t length,int order,const std::vector<std::int64_t>& active,const std::vector<double>& frequencies);
}
