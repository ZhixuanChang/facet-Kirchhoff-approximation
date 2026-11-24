#include "layered_v2_plan.hpp"
#include "layered_v2_visibility.cuh"
#include <utility>
#include <climits>
#include <algorithm>

namespace muss {
std::atomic<std::size_t> live_v2_context_leases{0};
#if MUSS_CPP_TEST_HOOKS
namespace {
thread_local std::string failure_stage;
thread_local int failure_after=0,allocation_after=0;
}
#endif
void v2_set_failure(std::string stage,int after) {
#if MUSS_CPP_TEST_HOOKS
    bool valid=stage.empty();
    for(auto name:{"context","upload","bvh_upload","probe","execute","fft","return"}) valid=valid || stage==name;
    if(!valid || after<1) throw std::invalid_argument("Invalid V2 failure injection");
    failure_stage=std::move(stage);failure_after=after;
#endif
}
void v2_set_allocation_failure(int after) {
#if MUSS_CPP_TEST_HOOKS
    if(after<0) throw std::invalid_argument("Invalid V2 allocation injection");
    allocation_after=after;
#endif
}
void v2_test_failure(const char* stage) {
#if MUSS_CPP_TEST_HOOKS
    if(failure_stage==stage && --failure_after==0) {
        failure_stage.clear();throw std::runtime_error(std::string("injected V2 failure: ")+stage);
    }
#endif
}
void v2_test_allocation() {
#if MUSS_CPP_TEST_HOOKS
    if(allocation_after && --allocation_after==0) cuda_check(cudaErrorMemoryAllocation,"injected V2 allocation");
#endif
}
V2ContextLease::V2ContextLease(int device) {
    driver_check(cuInit(0),"initialize V2 CUDA driver");
    int count{};
    driver_check(cuDeviceGetCount(&count),"query V2 CUDA devices");
    if(device<0 || device>=count) throw std::invalid_argument("Facet V2 CUDA device index is out of range");
    driver_check(cuDeviceGet(&device_,device),"select V2 CUDA device");
    driver_check(cuDevicePrimaryCtxRetain(&context,device_),"retain V2 primary context");
    try { v2_test_failure("context"); }
    catch(...) { cuDevicePrimaryCtxRelease(device_);context=nullptr;throw; }
    ++live_v2_context_leases;
}
V2ContextLease::~V2ContextLease() { if(context) { cuDevicePrimaryCtxRelease(device_);--live_v2_context_leases; } }
namespace {
bool working_buffer(const std::string& key) {
    return key.compare(0,6,"probe.")==0 || key.compare(0,8,"support.")==0 || key.compare(0,6,"chunk.")==0
        || key.compare(0,10,"execution.")==0 || key.compare(0,4,"fmc.")==0 || key.compare(0,7,"finish.")==0
        || key.compare(0,4,"fft.")==0 || key.compare(0,7,"counts.")==0 || key.compare(0,11,"background.")==0
        || key.compare(0,15,"surface.fields.")==0 || key.compare(0,12,"edge.fields.")==0 || key.compare(0,10,"spreading.")==0;
}
struct PrimaryScope {
    bool pushed=false;
    explicit PrimaryScope(CUcontext owner) {
        CUcontext current{};
        driver_check(cuCtxGetCurrent(&current),"read caller CUDA context");
        if(current!=owner) { driver_check(cuCtxPushCurrent(owner),"enter V2 CUDA context"); pushed=true; }
    }
    ~PrimaryScope() { if(pushed) { CUcontext old{}; cuCtxPopCurrent(&old); } }
};
}
NativeV2Plan::NativeV2Plan(V2SceneData data,V2Controls settings):
    scene(std::make_unique<V2SceneData>(std::move(data))),
    controls(std::make_unique<V2Controls>(std::move(settings))),
    workspace(controls->workspace_bytes),decision(controls->workspace_bytes),precision(controls->precision) {
    workspace.add_host(v2_add(sizeof(*this)+512,v2_add(controls->host_snapshot_bytes,v2_add(scene->storage_bytes(),controls->storage_bytes()))));
    if(controls->snapshot_peak>workspace.budget()) throw V2BudgetError("Input preparation exceeds declared workspace");
    workspace.peak=std::max(workspace.peak,controls->snapshot_peak);
    lease_=std::make_unique<V2ContextLease>(controls->device);
    PrimaryScope scope(lease_->context);
    context=std::make_shared<DeviceContext>();
    stream=std::make_unique<OwnedStream>(context);
    configure_v2_visibility_resources(*this);
    for(const auto& item:scene->real) upload(item.first,item.second.data(),v2_mul(item.second.size(),sizeof(double)));
    for(const auto& item:scene->index) upload(item.first,item.second.data(),v2_mul(item.second.size(),sizeof(std::int32_t)));
    for(std::size_t j=0;j<scene->routes.size();++j) {
        const auto prefix="route."+std::to_string(j)+".";
        const auto& route=scene->routes[j];
        upload(prefix+"events",route.events.data(),v2_mul(route.events.size(),sizeof(std::int32_t)));
        upload(prefix+"layers",route.layers.data(),v2_mul(route.layers.size(),sizeof(std::int32_t)));
    }
    for(std::size_t j=0;j<scene->targets.size();++j) {
        const auto prefix="target."+std::to_string(j)+".";
        for(const auto& item:scene->targets[j].real) upload(prefix+item.first,item.second.data(),v2_mul(item.second.size(),sizeof(double)));
        for(const auto& item:scene->targets[j].index) upload(prefix+item.first,item.second.data(),v2_mul(item.second.size(),sizeof(std::int32_t)));
    }
    upload("active_indices",controls->active.data(),v2_mul(controls->active.size(),sizeof(std::int64_t)));
    upload("frequencies",controls->frequencies.data(),v2_mul(controls->frequencies.size(),sizeof(double)));
    upload("pulse",controls->pulse.data(),v2_mul(controls->pulse.size(),sizeof(std::complex<double>)));
    cuda_check(cudaStreamSynchronize(stream->get()),"finish V2 geometry upload");
    build_v2_bvhs(*this);
    buffer("visibility.counters",sizeof(V2QueryCounts));
    permanent_device=workspace.device;
}
NativeV2Plan::~NativeV2Plan() { try { close(); } catch(...) {} }
void NativeV2Plan::require_open() const { if(closed) throw std::runtime_error("Facet V2 CUDA plan is closed"); }
void* NativeV2Plan::buffer(const std::string& name,std::size_t bytes) {
    require_open();
    if(!bytes) return nullptr;
    auto found=buffers_.find(name);
    if(found!=buffers_.end() && found->second->bytes()>=bytes) return found->second->data();
    if(found!=buffers_.end()) {
        cuda_check(cudaStreamSynchronize(stream->get()),"release replaced V2 working buffer");
        workspace.remove_device(found->second->bytes());workspace.remove_host(v2_buffer_host_bytes(name));buffers_.erase(found);
    }
    make_room(v2_add(bytes,v2_buffer_host_bytes(name)));
    v2_test_allocation();
    auto allocation=std::make_unique<DeviceBuffer>(context,bytes);
    workspace.add_device(bytes);
    workspace.add_host(v2_buffer_host_bytes(name));
    auto pointer=allocation->data();
    buffers_[name]=std::move(allocation);
    return pointer;
}
void NativeV2Plan::upload(const std::string& name,const void* source,std::size_t bytes) {
    if(!bytes) return;
    auto destination=buffer(name,bytes);
    cuda_check(cudaMemcpyAsync(destination,source,bytes,cudaMemcpyHostToDevice,stream->get()),"upload V2 input");
    v2_test_failure("upload");
    counters.host_to_device_bytes=v2_add(counters.host_to_device_bytes,bytes);
}
void* NativeV2Plan::existing_buffer(const std::string& name) const {
    auto found=buffers_.find(name);
    return found==buffers_.end()?nullptr:found->second->data();
}
std::size_t NativeV2Plan::fft_bytes(std::size_t channels) {
    if(channels>INT_MAX || controls->transform_nfft>INT_MAX) throw std::overflow_error("V2 FFT exceeds cuFFT integer bounds");
    auto found=fft_plans.find(channels);
    if(found==fft_plans.end()) {
        v2_test_allocation();
        auto next=std::make_unique<OwnedFFT>(context);std::size_t bytes=0;
        fft_check(cufftMakePlan1d(next->get(),static_cast<int>(controls->transform_nfft),
            precision==V2Precision::Mixed?CUFFT_Z2D:CUFFT_C2R,static_cast<int>(channels),&bytes),"plan V2 inverse FFT");
        found=fft_plans.emplace(channels,std::make_pair(std::move(next),bytes)).first;
    }
    return found->second.second;
}
cufftHandle NativeV2Plan::fft(std::size_t channels) {
    fft_bytes(channels);auto found=fft_plans.find(channels);
    auto* work=buffer("fft.work",found->second.second);
    counters.fft_work_bytes=std::max(counters.fft_work_bytes,found->second.second);
    fft_check(cufftSetWorkArea(found->second.first->get(),work),"set V2 FFT workspace");
    fft_check(cufftSetStream(found->second.first->get(),stream->get()),"set V2 FFT stream");
    return found->second.first->get();
}
std::size_t NativeV2Plan::complex_fft_bytes(std::size_t channels,std::size_t length) {
    if(channels>INT_MAX || length>INT_MAX) throw std::overflow_error("V2 auxiliary FFT exceeds cuFFT integer bounds");
    const auto key=std::make_pair(channels,length);auto found=complex_fft_plans.find(key);
    if(found==complex_fft_plans.end()) {
        v2_test_allocation();
        auto next=std::make_unique<OwnedFFT>(context);std::size_t bytes=0;
        fft_check(cufftMakePlan1d(next->get(),static_cast<int>(length),precision==V2Precision::Mixed?CUFFT_Z2Z:CUFFT_C2C,
            static_cast<int>(channels),&bytes),"plan V2 auxiliary FFT");
        found=complex_fft_plans.emplace(key,std::make_pair(std::move(next),bytes)).first;
    }
    return found->second.second;
}
cufftHandle NativeV2Plan::complex_fft(std::size_t channels,std::size_t length) {
    const auto bytes=complex_fft_bytes(channels,length);auto found=complex_fft_plans.find({channels,length});
    auto* work=buffer("fft.work",bytes);counters.fft_work_bytes=std::max(counters.fft_work_bytes,bytes);
    fft_check(cufftSetWorkArea(found->second.first->get(),work),"set V2 auxiliary FFT workspace");
    fft_check(cufftSetStream(found->second.first->get(),stream->get()),"set V2 auxiliary FFT stream");
    return found->second.first->get();
}
void NativeV2Plan::discard_prefix(const std::string& prefix) {
    ContextScope scope(*context);cuda_check(cudaStreamSynchronize(stream->get()),"release V2 scratch buffers");
    for(auto item=buffers_.begin();item!=buffers_.end();) {
        if(item->first.compare(0,prefix.size(),prefix)==0) {
            workspace.remove_device(item->second->bytes());workspace.remove_host(v2_buffer_host_bytes(item->first));item=buffers_.erase(item);
        }
        else ++item;
    }
}
bool NativeV2Plan::evict_cache() {
        auto oldest=cache_.end();
        for(auto it=cache_.begin();it!=cache_.end();++it)
            if(!it->second.pinned && (oldest==cache_.end() || it->second.age<oldest->second.age)) oldest=it;
        if(oldest==cache_.end()) return false;
        cuda_check(cudaStreamSynchronize(stream->get()),"finish V2 cache readers before eviction");
        workspace.remove_device(oldest->second.data->bytes());workspace.remove_host(oldest->second.host);
        cache_.erase(oldest);++counters.cache_evictions;return true;
}
void NativeV2Plan::make_room(std::size_t bytes) {
    while(v2_add(v2_add(v2_add(workspace.host,workspace.device),workspace.local_reservation),bytes)>workspace.budget()) {
        if(!evict_cache()) { workspace.require(bytes);return; }
    }
}
void* NativeV2Plan::cache_buffer(const std::string& key,std::size_t bytes,bool& hit) {
    auto found=cache_.find(key);hit=found!=cache_.end() && found->second.valid;
    if(found!=cache_.end()) {
        if(found->second.data->bytes()!=bytes) throw std::logic_error("Inconsistent V2 cache extent");
        found->second.age=++cache_age_;found->second.pinned=true;if(hit) ++counters.cache_hits;return found->second.data->data();
    }
    const auto host=v2_add(key.size(),320);
    while(v2_add(cache_bytes(),v2_add(host,bytes))>decision.cache_capacity && evict_cache()) {}
    make_room(v2_add(host,bytes));
    v2_test_allocation();
    auto data=std::make_unique<DeviceBuffer>(context,bytes);auto* result=data->data();
    workspace.add_host(host);workspace.add_device(bytes);
    cache_.emplace(key,CacheEntry{std::move(data),host,++cache_age_,true});return result;
}
void NativeV2Plan::unpin_cache() { for(auto& item:cache_) item.second.pinned=false;current_chunk_key.clear(); }
void NativeV2Plan::validate_cache() { for(auto& item:cache_) if(item.second.pinned) item.second.valid=true; }
std::size_t NativeV2Plan::cache_bytes() const {
    std::size_t result=0;for(const auto& item:cache_) result=v2_add(result,v2_add(item.second.host,item.second.data->bytes()));return result;
}
void NativeV2Plan::configure_workspace(std::size_t tx,std::size_t frequencies,int outputs) {
    require_open();
    if(!prepared || execution_active || fmc_active) throw std::runtime_error("V2 workspace can only be configured while idle");
    ContextScope scope(*context);unpin_cache();
    workspace.local_reservation=0;
    workspace.remove_host(scratch_host_reservation);scratch_host_reservation=0;
    std::size_t cached_host=0;for(const auto& item:cache_) cached_host=v2_add(cached_host,item.second.host);
    for(const auto& item:buffers_) if(working_buffer(item.first)) cached_host=v2_add(cached_host,v2_buffer_host_bytes(item.first));
    V2PreparedSummary summary{*controls,node_counts,workspace.host-cached_host,permanent_device,preparation_peak,
        [&](std::size_t channels) { return fft_bytes(channels); },auxiliary_factor,
        [&](std::size_t channels,std::size_t length) { return complex_fft_bytes(channels,length); },visibility_local_per_thread};
    decision=plan_v2_workspace(*scene,summary,tx,frequencies,outputs);
    while(cache_bytes()>decision.cache_capacity && evict_cache()) {}
    cuda_check(cudaStreamSynchronize(stream->get()),"configure V2 working buffers");
    for(auto item=buffers_.begin();item!=buffers_.end();) {
        const auto& key=item->first;
        const bool working=working_buffer(key);
        auto wanted=decision.buffers.find(key);
        if(working && (wanted==decision.buffers.end() || wanted->second!=item->second->bytes())) {
            workspace.remove_device(item->second->bytes());workspace.remove_host(v2_buffer_host_bytes(key));item=buffers_.erase(item);
        } else ++item;
    }
    make_room(decision.local_reservation);workspace.add_local(decision.local_reservation);
    make_room(decision.scratch_host);workspace.add_host(decision.scratch_host);scratch_host_reservation=decision.scratch_host;
    for(const auto& item:decision.buffers) buffer(item.first,item.second);
    if(decision.buffers.count("fft.work")) counters.fft_work_bytes=std::max(counters.fft_work_bytes,decision.buffers.at("fft.work"));
}
std::unique_lock<std::mutex> NativeV2Plan::acquire() const {
    std::unique_lock<std::mutex> lock(mutex_,std::try_to_lock);
    if(!lock.owns_lock()) throw std::runtime_error("Facet V2 plan is not reentrant");
    return lock;
}
void NativeV2Plan::close() {
    auto lock=acquire();
    if(closed) return;
    if(context) {
        ContextScope scope(*context);
        if(stream) cudaStreamSynchronize(stream->get());
        fft_plans.clear();complex_fft_plans.clear();cache_.clear();buffers_.clear(); stream.reset();
    }
    context.reset(); lease_.reset(); scene.reset(); controls.reset();
    std::vector<std::pair<std::size_t,std::size_t>>().swap(node_counts);
    std::vector<V2BvhInfo>().swap(bvhs);
    std::vector<double>().swap(execution_frequencies);std::vector<std::int64_t>().swap(execution_tx);
    execution_active=false;execution_host_bytes=0;
    std::vector<std::int64_t>().swap(fmc_tx);fmc_active=false;spreading_active=false;fmc_host_bytes=0;
    workspace.clear();scratch_host_reservation=0;closed=true;
}
}
