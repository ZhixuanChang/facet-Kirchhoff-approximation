#pragma once
#include <cstddef>
#include <cstdint>
#include <vector>

namespace muss {
class NativeV2Plan;
struct V2BvhNode {
    double low[3]{}, high[3]{};
    std::uint32_t left{}, right{}, first{}, count{};
};
struct V2BvhInfo { std::size_t nodes{}, depth{}, facets{}, bytes{}; };
struct V2QueryCounts {
    unsigned long long queries{}, blocked{}, boxes{}, triangles{}, fallbacks{};
    unsigned long long brute{}, bvh{}, convex{}, cached{};
};
struct V2IntersectionView {
    const double* triangles{};
    const V2BvhNode* nodes{};
    const std::uint32_t* indices{};
    std::size_t facets{};
    bool bvh{}, diagnostics{};
};
inline constexpr std::size_t v2_bvh_leaf_capacity=4;
inline constexpr int v2_bvh_stack_capacity=64;
void build_v2_bvhs(NativeV2Plan& plan);
V2IntersectionView v2_intersection_view(NativeV2Plan& plan,std::size_t target);
}
