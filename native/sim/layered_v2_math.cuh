#pragma once
#include "layered_v2_types.hpp"
#include <cuComplex.h>
#include <type_traits>

namespace muss {
template<class T> struct V2Vector { T x{}, y{}, z{}; };
template<class T> struct V2Complex { T real{}, imag{}; };
template<V2Precision P> struct V2Arithmetic;
template<> struct V2Arithmetic<V2Precision::Mixed> { using Real=double; };
template<> struct V2Arithmetic<V2Precision::Fp32Execution> { using Real=float; };
template<class T> __host__ __device__ V2Vector<T> operator+(V2Vector<T> a,V2Vector<T> b) { return {a.x+b.x,a.y+b.y,a.z+b.z}; }
template<class T> __host__ __device__ V2Vector<T> operator-(V2Vector<T> a,V2Vector<T> b) { return {a.x-b.x,a.y-b.y,a.z-b.z}; }
template<class T> __host__ __device__ V2Vector<T> operator*(V2Vector<T> a,T b) { return {a.x*b,a.y*b,a.z*b}; }
template<class T> __host__ __device__ V2Vector<T> operator/(V2Vector<T> a,T b) { return {a.x/b,a.y/b,a.z/b}; }
template<class T> __host__ __device__ T v2_dot(V2Vector<T> a,V2Vector<T> b) { return a.x*b.x+a.y*b.y+a.z*b.z; }
template<class T> __host__ __device__ V2Vector<T> v2_cross(V2Vector<T> a,V2Vector<T> b) { return {a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x}; }
template<class T> __device__ V2Vector<T> v2_read(const double* a) { return {T(a[0]),T(a[1]),T(a[2])}; }
template<class T> __host__ __device__ T v2_sqrt(T x) { if constexpr(std::is_same_v<T,float>) return sqrtf(x); else return sqrt(x); }
template<class T> __host__ __device__ T v2_abs(T x) { return x<T(0)?-x:x; }
template<class T> __host__ __device__ T v2_max(T a,T b) { if constexpr(std::is_same_v<T,float>) return fmaxf(a,b);else return fmax(a,b); }
template<class T> __host__ __device__ T v2_hypot(T a,T b) { if constexpr(std::is_same_v<T,float>) return hypotf(a,b);else return hypot(a,b); }
template<class T> __host__ __device__ float v2_float(T x) { return static_cast<float>(x); }
template<class T> __device__ V2Complex<T> v2_complex(const V2Complex<double>& x) { return {T(x.real),T(x.imag)}; }
template<class T> __host__ __device__ T v2_atan2(T y,T x) { if constexpr(std::is_same_v<T,float>) return atan2f(y,x); else return atan2(y,x); }
template<class T> __host__ __device__ T v2_pi() { return T(3.1415926535897932384626433832795); }
template<class T> __host__ __device__ T v2_epsilon() { if constexpr(std::is_same_v<T,float>) return T(1.1920928955078125e-7); else return T(2.2204460492503130808472633361816e-16); }
template<class T> __host__ __device__ V2Complex<T> operator+(V2Complex<T> a,V2Complex<T> b) { return {a.real+b.real,a.imag+b.imag}; }
template<class T> __host__ __device__ V2Complex<T> operator-(V2Complex<T> a,V2Complex<T> b) { return {a.real-b.real,a.imag-b.imag}; }
template<class T> __host__ __device__ V2Complex<T> operator*(V2Complex<T> a,V2Complex<T> b) { return {a.real*b.real-a.imag*b.imag,a.real*b.imag+a.imag*b.real}; }
template<class T> __host__ __device__ V2Complex<T> operator*(V2Complex<T> a,T b) { return {a.real*b,a.imag*b}; }
template<class T> __host__ __device__ V2Complex<T> operator/(V2Complex<T> a,T b) { return {a.real/b,a.imag/b}; }
template<class T> __host__ __device__ V2Complex<T> operator/(V2Complex<T> a,V2Complex<T> b) {
    const T denominator=b.real*b.real+b.imag*b.imag;
    return {(a.real*b.real+a.imag*b.imag)/denominator,(a.imag*b.real-a.real*b.imag)/denominator};
}
template<class T> __host__ __device__ T v2_tiny() {
    if constexpr(std::is_same_v<T,float>) return T(1.1754943508222875e-38);else return T(2.2250738585072014e-308);
}
template<class T> __device__ V2Complex<T> v2_root_real(T value) {
    return value<T(0)?V2Complex<T>{T(0),v2_sqrt(-value)}:V2Complex<T>{v2_sqrt(value),T(0)};
}
template<class T> __host__ __device__ T v2_sin(T x) {
    if constexpr(std::is_same_v<T,float>) {
#if defined(__CUDA_ARCH__)
        // sinpif avoids libdevice sinf's FP64 large-argument reduction.
        // Preserve tiny values directly, including float subnormals.
        return v2_abs(x)<0x1p-12f?x:sinpif(x/v2_pi<float>());
#else
        return sinf(x);
#endif
    } else return sin(x);
}
template<class T> __host__ __device__ T v2_cos(T x) {
    if constexpr(std::is_same_v<T,float>) {
#if defined(__CUDA_ARCH__)
        return cospif(x/v2_pi<float>());
#else
        return cosf(x);
#endif
    } else return cos(x);
}
template<class T> __host__ __device__ T v2_exp(T x) { if constexpr(std::is_same_v<T,float>) return expf(x); else return exp(x); }
template<class T> __host__ __device__ T v2_sinh(T x) { if constexpr(std::is_same_v<T,float>) return sinhf(x); else return sinh(x); }
template<class T> __host__ __device__ T v2_asinh(T x) { if constexpr(std::is_same_v<T,float>) return asinhf(x); else return asinh(x); }
template<class T> __host__ __device__ T v2_fmod(T x,T y) { if constexpr(std::is_same_v<T,float>) return fmodf(x,y); else return fmod(x,y); }
template<class T> __device__ V2Complex<T> v2_phase(T tau,T attenuation,T frequency) {
    const T magnitude=v2_exp(-attenuation*frequency);
    if constexpr(std::is_same_v<T,float>) {
        const T cycles=(T(2)*tau)*frequency;
        return {magnitude*cospif(cycles),magnitude*sinpif(cycles)};
    } else {
        const T angle=T(2)*v2_pi<T>()*tau*frequency;
        return {magnitude*v2_cos(angle),magnitude*v2_sin(angle)};
    }
}
template<class T> struct V2Ray {
    T tau{}, attenuation{};
    V2Complex<T> amplitude{}, amplitude_gradient[3]{};
    V2Vector<T> directions_start{},directions_end{},loss_gradient{},time_gradient{},last_vertex{};
    T travel_hessian[9]{};
    int status{};
};
}
