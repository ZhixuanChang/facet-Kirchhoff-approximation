#pragma once
#include "layered_v2_rays.cuh"
namespace muss {
void apply_v2_visibility(NativeV2Plan& plan,const V2NodeChunkView& chunk,V2RayView& rays);
void configure_v2_visibility_resources(NativeV2Plan& plan);
#if MUSS_CPP_TEST_HOOKS
std::vector<unsigned char> test_v2_segments(NativeV2Plan& plan,std::size_t target,const std::vector<double>& starts,
    const std::vector<double>& ends,int capacity);
#endif
struct V2SupportResult { double minimum{},maximum{};std::size_t ambiguous{};bool outside=true; };
V2SupportResult support_v2(NativeV2Plan& plan,std::size_t target,const std::vector<double>& corners);
}
