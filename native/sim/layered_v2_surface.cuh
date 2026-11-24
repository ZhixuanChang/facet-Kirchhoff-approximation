#pragma once
#include "layered_v2_visibility.cuh"
namespace muss {
template<class T> struct V2SurfaceField { V2Complex<T> g{},dg{},lg{},ldg{}; };
template<class T> __host__ __device__ V2Complex<T> v2_ka(V2SurfaceField<T> a,V2SurfaceField<T> b,T rho,int material) {
    return material?(a.lg*b.dg+a.dg*b.lg)/rho:(a.ldg*b.g+a.g*b.ldg)*(T(-1)/rho);
}
void accumulate_v2_surface(NativeV2Plan& plan,const V2NodeChunkView& chunk);
std::complex<double> test_v2_surface_aperture(const std::vector<std::complex<double>>& g,
    const std::vector<std::complex<double>>& dg,const std::vector<double>& lit,const std::vector<double>& weights,double rho,int material);
#if MUSS_CPP_TEST_HOOKS
std::complex<double> test_v2_surface_pair(std::complex<double> u,std::complex<double> du,std::complex<double> v,
    std::complex<double> dv,bool tx_lit,bool rx_lit,double rho);
#endif
}
