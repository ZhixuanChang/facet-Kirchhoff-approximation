#include "layered_v2_rays.cuh"
#include <algorithm>

namespace muss {
namespace {
template<class T> __device__ int layer_at(V2RayEnvironment e,T depth) {
    if(!e.interfaces) return e.route_layers[0];
    for(std::size_t j=0;j<e.interfaces;++j) {
        if(v2_abs(depth-T(e.offsets[j]))<=T(1e-12)) return -1;
        if(depth<T(e.offsets[j])) return e.links[3*j];
    }
    return e.links[3*(e.interfaces-1)+1];
}
template<class T> __device__ V2Ray<T> direct_ray(V2RayEnvironment e,V2Vector<T> source,V2Vector<T> point) {
    V2Ray<T> ray;
    auto delta=point-source;
    auto distance=v2_sqrt(v2_dot(delta,delta));
    if(distance<=T(1e-15)) { ray.status=int(V2Status::Singular); return ray; }
    auto normal=v2_read<T>(e.normal),origin=v2_read<T>(e.origin);
    auto zs=v2_dot(source-origin,normal),zp=v2_dot(point-origin,normal);
    auto layer=e.route_layers[0];
    if(layer_at(e,zs)!=layer || layer_at(e,zp)!=layer) { ray.status=int(V2Status::InvalidTopology); return ray; }
    bool near=false;
    for(std::size_t j=0;j<e.interfaces;++j)
        near=near || v2_abs(zs-T(e.offsets[j]))<T(e.min_distance) || v2_abs(zp-T(e.offsets[j]))<T(e.min_distance);
    const T c=T(e.layers[3*layer]),rho=T(e.layers[3*layer+1]),alpha=T(e.layers[3*layer+2]);
    auto direction=delta/distance;
    ray.tau=distance/c;
    ray.amplitude={near?T(0):rho/(T(4)*v2_pi<T>()*distance),T(0)};
    ray.attenuation=alpha*distance*T(100)/T(1e6)*T(2.302585092994045684)/T(20);
    ray.directions_start=ray.directions_end=direction;
    ray.last_vertex=source;
    ray.status=near?int(V2Status::NearInterface):int(V2Status::Ok);
    if(!near) {
        ray.time_gradient=direction/c;
        ray.loss_gradient=direction*(alpha*T(100)/T(1e6)*T(2.302585092994045684)/T(20));
        const T d[3]={direction.x,direction.y,direction.z};
        for(int i=0;i<3;++i) {
            ray.amplitude_gradient[i]={-ray.amplitude.real*d[i]/distance,T(0)};
            for(int j=0;j<3;++j) ray.travel_hessian[3*i+j]=((i==j?T(1):T(0))-d[i]*d[j])/(c*distance);
        }
    }
    return ray;
}
template<class T> __device__ T node_depth(V2RayEnvironment e,std::size_t node,T source,T point) {
    return node==0?source:(node==e.event_count+1?point:T(e.offsets[e.events[2*(node-1)+1]]));
}
template<class T> __device__ T vertical(T speed,T p) {
    const T square=T(1)/(speed*speed)-p*p;
    return v2_sqrt(square>v2_tiny<T>()?square:v2_tiny<T>());
}
template<class T> __device__ void coefficients(V2RayEnvironment e,T p,bool derivatives,
    V2Complex<T>& product,V2Complex<T>& derivative,bool& critical) {
    product={T(1),T(0)};derivative={};
    for(std::size_t j=0;j<e.event_count;++j) {
        const auto boundary=e.events[2*j+1],kind=e.links[3*boundary+2],incident=e.route_layers[j];
        V2Complex<T> value{},slope{};
        if(kind!=0) value={kind==1?T(-1):T(1),T(0)};
        else {
            const auto other=e.links[3*boundary]==incident?e.links[3*boundary+1]:e.links[3*boundary];
            const T ci_speed=T(e.layers[3*incident]),co_speed=T(e.layers[3*other]);
            const T zi=ci_speed*T(e.layers[3*incident+1]),zo=co_speed*T(e.layers[3*other+1]);
            const T other_square=T(1)-(co_speed*p)*(co_speed*p);
            critical=critical || v2_abs(other_square)<T(e.critical_cos)*T(e.critical_cos);
            const auto ci=v2_root_real(T(1)-(ci_speed*p)*(ci_speed*p)),co=v2_root_real(other_square);
            const auto denominator=ci*zo+co*zi,numerator=ci*zo-co*zi;
            value=e.events[2*j]==1?numerator/denominator:(ci*(T(2)*zo))/denominator;
            if(derivatives) {
                const auto di=V2Complex<T>{-ci_speed*ci_speed*p,T(0)}/ci,dother=V2Complex<T>{-co_speed*co_speed*p,T(0)}/co;
                const auto dden=di*zo+dother*zi,dnum=di*zo-dother*zi;
                slope=e.events[2*j]==1?(dnum*denominator-numerator*dden)/(denominator*denominator)
                    :((di*denominator-ci*dden)*(T(2)*zo))/(denominator*denominator);
            }
        }
        derivative=derivative*value+product*slope;product=product*value;
    }
}
template<class T> __device__ V2Ray<T> layered_ray(V2RayEnvironment e,V2Vector<T> source,V2Vector<T> point,T* vertices) {
    V2Ray<T> ray;
    const auto normal=v2_read<T>(e.normal),origin=v2_read<T>(e.origin),delta=point-source;
    const T zs=v2_dot(source-origin,normal),zp=v2_dot(point-origin,normal),distance=v2_sqrt(v2_dot(delta,delta));
    if(layer_at(e,zs)!=e.route_layers[0] || layer_at(e,zp)!=e.route_layers[e.event_count]) {
        ray.status=int(V2Status::InvalidTopology);return ray;
    }
    int outgoing=0;T previous=zs;
    for(std::size_t j=0;j<e.event_count;++j) {
        const auto boundary=e.events[2*j+1];const T depth=T(e.offsets[boundary]);
        const int sign=depth>previous?1:(depth<previous?-1:0);
        if(!sign || (outgoing && sign!=outgoing) || e.route_layers[j]!=e.links[3*boundary+(sign<0?1:0)]) {
            ray.status=int(V2Status::InvalidTopology);return ray;
        }
        outgoing=e.events[2*j]==0?sign:-sign;previous=depth;
    }
    if((zp>previous?1:(zp<previous?-1:0))!=outgoing) { ray.status=int(V2Status::InvalidTopology);return ray; }
    bool near=false;
    for(std::size_t j=0;j<e.interfaces;++j) near=near || v2_abs(zs-T(e.offsets[j]))<T(e.min_distance) || v2_abs(zp-T(e.offsets[j]))<T(e.min_distance);
    const auto horizontal=delta-normal*v2_dot(delta,normal);
    const T radius=v2_sqrt(v2_dot(horizontal,horizontal));
    const auto radial=radius>T(0)?horizontal/radius:V2Vector<T>{};
    T maximum_speed=0;
    for(std::size_t j=0;j<=e.event_count;++j) maximum_speed=v2_max(maximum_speed,T(e.layers[3*e.route_layers[j]]));
    T low=0,high=(T(1)-T(4)*v2_epsilon<T>())/maximum_speed;
    for(int iteration=0;iteration<64;++iteration) {
        const T mid=(low+high)/T(2);T projection=0;
        for(std::size_t j=0;j<=e.event_count;++j) {
            const T height=v2_abs(node_depth(e,j+1,zs,zp)-node_depth(e,j,zs,zp)),speed=T(e.layers[3*e.route_layers[j]]);
            projection+=height*mid/vertical(speed,mid);
        }
        if(projection<radius) low=mid;else high=mid;
    }
    const T p=radius==T(0)?T(0):(low+high)/T(2);T b=0,c=0,loss=0;bool grazing=false;
    auto vertex=source;
    if(vertices) { vertices[0]=source.x;vertices[1]=source.y;vertices[2]=source.z; }
    for(std::size_t j=0;j<=e.event_count;++j) {
        const auto layer=e.route_layers[j];const T speed=T(e.layers[3*layer]),s=vertical(speed,p),cosine=speed*s;
        const T dz=node_depth(e,j+1,zs,zp)-node_depth(e,j,zs,zp),height=v2_abs(dz),sign=dz>T(0)?T(1):T(-1);
        grazing=grazing || cosine<T(e.min_cos);ray.tau+=height/(speed*speed*s);
        b+=height/s;c+=height/(s*s*s);loss+=T(e.layers[3*layer+2])*height/cosine;
        const auto direction=radial*(speed*p)+normal*(sign*cosine);
        if(j==0) ray.directions_start=direction;
        if(j==e.event_count) { ray.directions_end=direction;ray.last_vertex=vertex; }
        vertex=vertex+radial*(height*p/s)+normal*dz;
        if(vertices) {
            const auto value=j==e.event_count?point:vertex;
            vertices[3*(j+1)]=value.x;vertices[3*(j+1)+1]=value.y;vertices[3*(j+1)+2]=value.z;
        }
    }
    bool critical=false;V2Complex<T> coefficient{},derivative{};coefficients(e,p,false,coefficient,derivative,critical);
    ray.status=grazing?int(V2Status::Grazing):(critical?int(V2Status::Critical):(near?int(V2Status::NearInterface):0));
    const T conversion=T(100)/T(1e6)*T(2.302585092994045684)/T(20);
    ray.attenuation=loss*T(100)/T(1e6)*T(2.302585092994045684)/T(20);
    if(ray.status) return ray;
    const auto residual=vertex-point;
    if(v2_sqrt(v2_dot(residual,residual))>v2_max(T(1e-9),T(8)*v2_epsilon<T>())*v2_max(T(1),distance)) { ray.status=int(V2Status::NonConverged);return ray; }
    const T source_speed=T(e.layers[3*e.route_layers[0]]),rho=T(e.layers[3*e.route_layers[0]+1]);
    ray.amplitude=coefficient*(rho/(T(4)*v2_pi<T>()*vertical(source_speed,p)*v2_sqrt((b+p*p*c)*b)));
    // Derivatives use the same axial limit and endpoint vertices as the reference.
    const bool axial=radius<=T(64)*v2_epsilon<T>()*v2_max(distance,T(1e-30));
    const auto direction=axial?V2Vector<T>{}:radial;
    const auto horizontal_start=ray.directions_start-normal*v2_dot(ray.directions_start,normal);
    const T pd=axial?T(0):v2_sqrt(v2_dot(horizontal_start,horizontal_start))/source_speed;
    T bd=0,cd=0,dd=0,loss_p=0,last_height=0;vertex=source;previous=zs;
    for(std::size_t j=0;j<=e.event_count;++j) {
        const auto layer=e.route_layers[j];const T speed=T(e.layers[3*layer]),alpha=T(e.layers[3*layer+2]);
        const T dz=node_depth(e,j+1,zs,zp)-node_depth(e,j,zs,zp);
        vertex=j==e.event_count?point:vertex+radial*(v2_abs(dz)*p/vertical(speed,p))+normal*dz;
        const T depth=v2_dot(vertex-origin,normal),height=v2_abs(depth-previous),s=vertical(speed,pd),s3=s*s*s;
        bd+=height/s;cd+=height/s3;dd+=height/(s3*s*s);loss_p+=alpha*height*pd/(speed*s3);
        last_height=depth-previous;previous=depth;
    }
    const auto last_layer=e.route_layers[e.event_count];const T last_speed=T(e.layers[3*last_layer]);
    const T s0=vertical(source_speed,pd),sl=vertical(last_speed,pd),sigma=last_height>T(0)?T(1):T(-1),ad=bd+pd*pd*cd;
    const T db=pd*cd,da=T(3)*pd*cd+T(3)*pd*pd*pd*dd;
    const auto w=direction-normal*(sigma*pd/sl),grad_p=w/ad;
    ray.time_gradient=direction*pd+normal*(sigma*sl);
    const T logp=pd/(s0*s0)-T(.5)*(da/ad+db/bd);
    const T height_term=-T(.5)*sigma*((T(1)/(last_speed*last_speed))/(sl*sl*sl*ad)+T(1)/(sl*bd));
    const auto log_gradient=grad_p*logp+normal*height_term;
    const T a0=rho/(T(4)*v2_pi<T>()*s0*v2_sqrt(ad*bd));
    coefficients(e,pd,true,coefficient,derivative,critical);
    const T lg[3]={log_gradient.x,log_gradient.y,log_gradient.z},gp[3]={grad_p.x,grad_p.y,grad_p.z};
    const T nv[3]={normal.x,normal.y,normal.z},rv[3]={direction.x,direction.y,direction.z},wv[3]={w.x,w.y,w.z};
    for(int i=0;i<3;++i) {
        ray.amplitude_gradient[i]=(coefficient*lg[i]+derivative*gp[i])*a0;
        for(int j=0;j<3;++j) ray.travel_hessian[3*i+j]=wv[i]*wv[j]/ad+((i==j?T(1):T(0))-nv[i]*nv[j]-rv[i]*rv[j])/bd;
    }
    const T loss_height=sigma*T(e.layers[3*last_layer+2])/(last_speed*sl);
    ray.loss_gradient=(grad_p*loss_p+normal*loss_height)*conversion;
    return ray;
}
template<class T> __global__ void trace_kernel(V2RayEnvironment env,const double* sources,const double* points,
    std::size_t ns,std::size_t nq,V2Ray<T>* rays,T* vertices) {
    const auto total=ns*nq;
    for(std::size_t index=blockIdx.x*std::size_t(blockDim.x)+threadIdx.x;index<total;index+=std::size_t(gridDim.x)*blockDim.x) {
        const auto source=v2_read<T>(sources+3*(index/nq)),point=v2_read<T>(points+3*(index%nq));
        auto* out=vertices?vertices+index*(env.event_count+2)*3:nullptr;
        rays[index]=env.event_count?layered_ray(env,source,point,out):direct_ray(env,source,point);
        if(out && !env.event_count) {
            out[0]=source.x;out[1]=source.y;out[2]=source.z;out[3]=point.x;out[4]=point.y;out[5]=point.z;
        }
    }
}
template<class T> void launch(NativeV2Plan& plan,V2RayEnvironment env,const double* sources,const double* points,
    std::size_t ns,std::size_t nq,V2Ray<T>* rays,T* vertices) {
    const auto count=v2_mul(ns,nq);
    auto blocks=static_cast<unsigned>(std::min<std::size_t>((count+127)/128,65535));
    trace_kernel<<<blocks,128,0,plan.stream->get()>>>(env,sources,points,ns,nq,rays,vertices);
    cuda_check(cudaGetLastError(),"launch V2 ray kernel"); ++plan.counters.gpu_executions;
}
}
V2RayEnvironment v2_environment(NativeV2Plan& plan,std::size_t route) {
    if(route>=plan.scene->routes.size()) throw std::invalid_argument("Native route index is out of range");
    auto prefix="route."+std::to_string(route)+".";
    return {static_cast<double*>(plan.existing_buffer("layers")),static_cast<double*>(plan.existing_buffer("interface_offsets")),
        static_cast<double*>(plan.existing_buffer("normal")),static_cast<double*>(plan.existing_buffer("origin")),
        static_cast<std::int32_t*>(plan.existing_buffer("interface_links")),static_cast<std::int32_t*>(plan.existing_buffer(prefix+"events")),
        static_cast<std::int32_t*>(plan.existing_buffer(prefix+"layers")),plan.scene->interfaces,plan.scene->routes[route].events.size()/2,
        plan.controls->min_cos,plan.controls->critical_cos,plan.controls->min_interface_distance};
}
V2ProbeResult probe_v2(NativeV2Plan& plan,const std::vector<double>& sources,const std::vector<double>& points,std::size_t route) {
    plan.require_open(); ContextScope scope(*plan.context);
    const auto ns=sources.size()/3,nq=points.size()/3,count=v2_mul(ns,nq);
    auto env=v2_environment(plan,route);
    const auto vertex_count=v2_add(env.event_count,2),vertex_values=v2_mul(v2_mul(count,vertex_count),3);
    auto ray_bytes=v2_mul(count,sizeof(V2Ray<double>)),vertex_bytes=v2_mul(vertex_values,sizeof(double));
    plan.upload("probe.sources",sources.data(),sources.size()*sizeof(double));
    plan.upload("probe.points",points.data(),points.size()*sizeof(double));
    auto* rays=static_cast<V2Ray<double>*>(plan.buffer("probe.rays",ray_bytes));
    auto* vertices=static_cast<double*>(plan.buffer("probe.vertices",vertex_bytes));
    launch(plan,env,static_cast<double*>(plan.existing_buffer("probe.sources")),static_cast<double*>(plan.existing_buffer("probe.points")),ns,nq,rays,vertices);
    V2ProbeResult result; result.sources=ns;result.nodes=nq;result.vertex_count=vertex_count;
    result.rays.resize(count); result.vertices.resize(vertex_values);
    cuda_check(cudaMemcpyAsync(result.rays.data(),rays,ray_bytes,cudaMemcpyDeviceToHost,plan.stream->get()),"read V2 probe rays");
    cuda_check(cudaMemcpyAsync(result.vertices.data(),vertices,vertex_bytes,cudaMemcpyDeviceToHost,plan.stream->get()),"read V2 probe vertices");
    cuda_check(cudaStreamSynchronize(plan.stream->get()),"finish V2 probe");
    v2_test_failure("probe");
    ++plan.counters.probe_executions; plan.counters.device_to_host_bytes+=ray_bytes+vertex_bytes;
    for(const auto& ray:result.rays) {
        if(ray.status==int(V2Status::NonConverged)) throw std::runtime_error("Native V2 slowness solver did not converge");
        if(ray.status>=int(V2Status::Singular)) throw std::invalid_argument("Invalid or singular native V2 ray endpoints");
    }
    return result;
}
template<class T> V2RayView trace_pairs(NativeV2Plan& plan,const std::string& name,std::size_t route,
    const double* sources,const double* points,std::size_t source_count,std::size_t point_count) {
    plan.require_open();
    const auto count=v2_mul(source_count,point_count);
    auto* rays=static_cast<V2Ray<T>*>(plan.buffer(name,v2_mul(count,sizeof(V2Ray<T>))));
    launch<T>(plan,v2_environment(plan,route),sources,points,source_count,point_count,rays,nullptr);
    plan.note_stage<T>(V2Stage::Rays);
    return {rays,nullptr,source_count,point_count};
}
template<class T> V2RayView trace_chunk(NativeV2Plan& plan,const V2NodeChunkView& chunk) {
    const auto ns=v2_mul(plan.scene->elements,plan.scene->aperture_nodes);
    if(!plan.current_chunk_key.empty()) {
        const auto count=v2_mul(ns,chunk.nodes),ray_bytes=v2_mul(count,sizeof(V2Ray<T>));bool hit=false;
        auto* data=static_cast<char*>(plan.cache_buffer("ray."+std::to_string(chunk.route)+"."+plan.current_chunk_key,
            v2_add(ray_bytes,v2_mul(count,sizeof(V2Mask))),hit));
        auto* rays=reinterpret_cast<V2Ray<T>*>(data);
        if(!hit) launch<T>(plan,v2_environment(plan,chunk.route),static_cast<double*>(plan.existing_buffer("aperture_points")),chunk.points,ns,chunk.nodes,rays,nullptr);
        if(!hit) plan.note_stage<T>(V2Stage::Rays);
        return {rays,reinterpret_cast<V2Mask*>(data+ray_bytes),ns,chunk.nodes,hit};
    }
    auto result=trace_pairs<T>(plan,"chunk.rays."+std::to_string(chunk.route),chunk.route,
        static_cast<double*>(plan.existing_buffer("aperture_points")),chunk.points,ns,chunk.nodes);
    result.masks=static_cast<V2Mask*>(plan.buffer("chunk.masks."+std::to_string(chunk.route),v2_mul(v2_mul(ns,chunk.nodes),sizeof(V2Mask))));
    return result;
}

V2RayView trace_v2_pairs(NativeV2Plan& plan,const std::string& name,std::size_t route,
    const double* sources,const double* points,std::size_t ns,std::size_t nq) {
    return plan.precision==V2Precision::Mixed?trace_pairs<double>(plan,name,route,sources,points,ns,nq):trace_pairs<float>(plan,name,route,sources,points,ns,nq);
}
V2RayView trace_v2_chunk(NativeV2Plan& plan,const V2NodeChunkView& chunk) {
    return plan.precision==V2Precision::Mixed?trace_chunk<double>(plan,chunk):trace_chunk<float>(plan,chunk);
}
}
