#pragma once
#include "layered_v2_visibility.cuh"
namespace muss {
struct V2EdgeTestInput {
    V2Vector<double> s{},r{},tangent{},e0{},e1{};
    double sector{},rho{},cu[2]{},cv[2]{};
    int material{};bool canonical{};
};
template<class T> __device__ T v2_weighted(T weight,T nu,T delta,T eta,int& error) {
    if(weight==T(0)) return T(0);
    T reduced=v2_fmod(nu*delta+v2_pi<T>(),T(2)*v2_pi<T>());
    if(reduced<T(0)) reduced+=T(2)*v2_pi<T>();
    reduced-=v2_pi<T>();
    T sh=v2_sinh(nu*eta/T(2)),sn=v2_sin(reduced/T(2));
    T denominator=T(2)*(sh*sh+sn*sn);
    if(denominator==T(0)) { error=3;return T(0); }
    return weight*(nu*v2_sin(reduced)/denominator);
}
template<class T> __device__ T v2_paired(T c,T d,T nu,T delta,T eta,int& error) {
    if(v2_sqrt(delta*delta+eta*eta)>=T(.05)) return v2_weighted(c,nu,delta,eta,error)+v2_weighted(d,T(1),delta,eta,error);
    V2Complex<T> z{delta,eta},z2=z*z,z3=z2*z,z5=z3*z2,z7=z5*z2;
    T n2=nu*nu,n4=n2*n2,n6=n4*n2,n8=n4*n4;
    T difference=-(n2-T(1))*z.real/T(6)-(n4-T(1))*z3.real/T(360)
        -(n6-T(1))*z5.real/T(15120)-(n8-T(1))*z7.real/T(604800);
    return c*difference+v2_weighted(c+d,T(1),delta,eta,error);
}
template<class T> __device__ T v2_fringe(V2Vector<T> s,V2Vector<T> r,V2Vector<T> tangent,V2Vector<T> e0,V2Vector<T> e1,
    T sector,T cu0,T cu1,T cv0,T cv1,T rho,int material,bool visible,int& error) {
    s=s/v2_sqrt(v2_dot(s,s));r=r/v2_sqrt(v2_dot(r,r));
    const T cs=v2_dot(s,tangent),cr=v2_dot(r,tangent);
    auto st=s-tangent*cs,rt=r-tangent*cr;
    const T ss=v2_sqrt(v2_dot(st,st)),sr=v2_sqrt(v2_dot(rt,rt));
    if(ss<=T(1e-12) || sr<=T(1e-12)) { error=1;return T(0); }
    T ts=v2_atan2(v2_dot(s,e1),v2_dot(s,e0)),tr=v2_atan2(v2_dot(r,e1),v2_dot(r,e0));
    if(ts<T(0)) ts+=T(2)*v2_pi<T>();if(tr<T(0)) tr+=T(2)*v2_pi<T>();
    if(visible && !(ts>T(1e-13) && tr>T(1e-13) && ts<sector-T(1e-13) && tr<sector-T(1e-13))) { error=2;return T(0); }
    const T denominator=v2_sqrt(T(2)*ss*sr*(T(1)+cs*cr+ss*sr));
    const T eta=T(2)*v2_asinh(v2_abs(cs+cr)/denominator),pi=v2_pi<T>(),nu=pi/sector;
    const T total=ts+tr,difference=ts-tr;
    const T delta[4]={pi+total-T(2)*sector,pi+difference,pi-difference,pi-total};
    const T reflection=material?T(1):T(-1),a=(cv0-cu0)/T(2)-(cv1-cu1)/T(2);
    const T b0=-reflection*(cu0+cv0)/T(2),b1=-reflection*(cu1+cv1)/T(2);
    const T c0=visible?(material?T(-1):T(1)):T(0),c1=visible?T(-1):T(0);
    const bool choose=v2_abs(delta[1])<=v2_abs(delta[2]);
    return (v2_paired(c0,-b1,nu,delta[0],eta,error)+v2_paired(c1,choose?-a:T(0),nu,delta[1],eta,error)
        +v2_paired(c1,choose?T(0):a,nu,delta[2],eta,error)+v2_paired(c0,-b0,nu,delta[3],eta,error))/rho;
}
void accumulate_v2_edges(NativeV2Plan& plan,const V2NodeChunkView& chunk);
const void* v2_edge_pair_cache(NativeV2Plan& plan,const V2NodeChunkView& chunk,std::size_t path,V2RayView a,V2RayView b);
double test_v2_edge_kernel(const V2EdgeTestInput& input);
void check_v2_edge_error(int status);
}
