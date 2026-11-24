#pragma once
#include "layered_v2_workspace.hpp"
#include "layered_v2_bvh.hpp"
#include <mutex>
#include <type_traits>

namespace muss {
extern std::atomic<std::size_t> live_v2_context_leases;
void v2_test_failure(const char* stage);
void v2_test_allocation();
void v2_set_failure(std::string stage,int after);
void v2_set_allocation_failure(int after);
class V2ContextLease {
    CUdevice device_{};
public:
    CUcontext context{};
    explicit V2ContextLease(int device);
    ~V2ContextLease();
    V2ContextLease(const V2ContextLease&)=delete;
    V2ContextLease& operator=(const V2ContextLease&)=delete;
};
class NativeV2Plan {
    std::unique_ptr<V2ContextLease> lease_;
    mutable std::mutex mutex_;
public:
    std::unique_ptr<V2SceneData> scene;
    std::unique_ptr<V2Controls> controls;
    std::shared_ptr<DeviceContext> context;
    std::unique_ptr<OwnedStream> stream;
    V2WorkspaceDecision workspace;
    V2WorkspaceDecision decision;
    std::size_t permanent_device=0,preparation_peak=0,scratch_host_reservation=0,prepared_host=0;
    std::string current_chunk_key;
    V2Counters counters;
    V2Precision precision;
    std::vector<V2BvhInfo> bvhs;
    V2QueryCounts visibility_counts;
    double bvh_build_seconds=0,bvh_upload_seconds=0,prepare_visibility_seconds=0,response_visibility_seconds=0;
    double rf_synthesis_seconds=0;
    std::size_t visibility_local_per_thread=0;
    bool closed=false;
    bool prepared=false;
    std::vector<std::pair<std::size_t,std::size_t>> node_counts;
    std::size_t auxiliary_factor=1;
    bool execution_active=false;
    std::vector<double> execution_frequencies;
    std::vector<std::int64_t> execution_tx;
    std::size_t execution_host_bytes=0;
    bool fmc_active=false;
    bool spreading_active=false;
    std::vector<std::int64_t> fmc_tx;
    std::size_t fmc_next=0,fmc_host_bytes=0;
    int fmc_outputs=0;
    std::map<std::size_t,std::pair<std::unique_ptr<OwnedFFT>,std::size_t>> fft_plans;
    std::map<std::pair<std::size_t,std::size_t>,std::pair<std::unique_ptr<OwnedFFT>,std::size_t>> complex_fft_plans;
private:
    std::map<std::string,std::unique_ptr<DeviceBuffer>> buffers_;
    struct CacheEntry { std::unique_ptr<DeviceBuffer> data;std::size_t host{},age{};bool pinned{},valid{}; };
    std::map<std::string,CacheEntry> cache_;
    std::size_t cache_age_=0;
public:
    NativeV2Plan(V2SceneData data,V2Controls settings);
    ~NativeV2Plan();
    void close();
    std::unique_lock<std::mutex> acquire() const;
    void require_open() const;
    void* buffer(const std::string& name,std::size_t bytes);
    void upload(const std::string& name,const void* source,std::size_t bytes);
    void* existing_buffer(const std::string& name) const;
    cufftHandle fft(std::size_t channels);
    std::size_t fft_bytes(std::size_t channels);
    std::size_t complex_fft_bytes(std::size_t channels,std::size_t length);
    cufftHandle complex_fft(std::size_t channels,std::size_t length);
    void configure_workspace(std::size_t tx,std::size_t frequencies,int outputs);
    void discard_prefix(const std::string& prefix);
    void make_room(std::size_t bytes);
    bool evict_cache();
    void* cache_buffer(const std::string& key,std::size_t bytes,bool& hit);
    void unpin_cache();
    void validate_cache();
    std::size_t cache_bytes() const;
    template<class T> void note_stage(V2Stage stage) { ++counters.stages[std::is_same_v<T,float>?1:0][static_cast<int>(stage)]; }
    std::size_t scalar_bytes() const { return precision==V2Precision::Mixed?sizeof(double):sizeof(float); }
};
}
