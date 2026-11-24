#pragma once
#include "layered_v2_rays.cuh"
namespace muss {
void begin_v2_spectral(NativeV2Plan& plan,std::vector<double> frequencies,std::vector<std::int64_t> tx);
void end_v2_spectral(NativeV2Plan& plan,std::complex<float>* output);
void abort_v2_execution(NativeV2Plan& plan);
void check_v2_execution(NativeV2Plan& plan);
std::vector<std::size_t> v2_target_routes(const NativeV2Plan& plan,std::size_t target);
void accumulate_v2_background(NativeV2Plan& plan);
}
