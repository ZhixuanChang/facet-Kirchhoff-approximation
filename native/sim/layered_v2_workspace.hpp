#pragma once
#include "layered_v2_types.hpp"
#include <functional>

namespace muss {
class V2WorkspaceDecision {
    std::size_t budget_{};
public:
    std::size_t host{}, device{}, peak{}, local_reservation{};
    std::size_t tx{}, frequency{}, nodes{}, scratch_host{}, active_cache{}, cache_capacity{};
    std::map<std::string,std::size_t> buffers;
    explicit V2WorkspaceDecision(std::size_t budget):budget_(budget) {}
    void require(std::size_t extra) const;
    void add_host(std::size_t bytes);
    void add_device(std::size_t bytes);
    void add_local(std::size_t bytes);
    void remove_local(std::size_t bytes) { local_reservation-=bytes; }
    void remove_host(std::size_t bytes) { host-=bytes; }
    void remove_device(std::size_t bytes) { device-=bytes; }
    void clear() { host=0; device=0;local_reservation=0; }
    std::size_t budget() const { return budget_; }
};
struct V2PreparedSummary {
    const V2Controls& controls;
    const std::vector<std::pair<std::size_t,std::size_t>>& node_counts;
    std::size_t host{}, device{}, preparation_peak{};
    std::function<std::size_t(std::size_t)> fft_bytes;
    std::size_t auxiliary_factor=1;
    std::function<std::size_t(std::size_t,std::size_t)> complex_fft_bytes;
    std::size_t visibility_local_per_thread=0;
};
bool v2_uses_spreading(const V2SceneData& scene,const V2Controls& controls);
V2WorkspaceDecision plan_v2_workspace(const V2SceneData& scene,const V2PreparedSummary& prepared,
    std::size_t requested_tx,std::size_t requested_frequencies,int outputs);
}
