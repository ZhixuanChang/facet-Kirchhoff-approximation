#pragma once
#include "layered_v2_plan.hpp"
#include "layered_v2_math.cuh"

namespace muss {
struct V2SpectrumView {
    void* data{};
    std::size_t paths{},batch{},receivers{},bins{};
};
struct V2OutputViews {
    float* rf{};
    std::complex<float>* spectrum{};
    float* components{};
    float* mechanisms{};
    double* relative_error{};
    double* mechanism_norms{};
};
void begin_v2_fmc(NativeV2Plan& plan,std::vector<std::int64_t> tx,int outputs);
void store_v2_fmc_block(NativeV2Plan& plan,std::size_t first);
void abort_v2_fmc(NativeV2Plan& plan);
void finish_v2_fmc(NativeV2Plan& plan,V2SpectrumView spectrum,int outputs);
void download_v2_fmc(NativeV2Plan& plan,V2SpectrumView spectrum,int outputs,V2OutputViews destination);
void cast_v2_float(NativeV2Plan& plan,const double* source,float* destination,std::size_t count);
}
