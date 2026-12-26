#pragma once
// The launch that suits a grounding: the cost variant, the threads that evaluate one state together and the scratch of
// such a group. Both device heuristics (heuristics.cpp, row_heuristics.cpp) take it; no value depends on it.

#include "mymyr/cuda/heuristics.hpp"
#include "mymyr/cuda/heuristics_kernels.hpp"

namespace mymyr::cuda::hk
{
/// The most dynamic shared memory per block that a group's scratch takes; larger scratch lives in global memory.
inline constexpr u64 k_shared_bytes = u64{48} << 10;

struct Shape
{
    HeuristicVariant variant = HeuristicVariant::Sweep;
    bool warp = false;   // a warp per state, else a block
    u32 threads = 128;   // per block
    u64 group_bytes = 0;  // scratch_bytes of the group
};

/// The shape for a grounding of P propositions, O operators and GA ground actions, of which `uniform` says whether its
/// costs are uniform (Relaxed::uniform_cost). The frontier wins on the large groundings and on those of many
/// propositions with few operators each, the sweeps elsewhere (their rounds are cheap when they sweep a few hundred
/// operators); a warp per state wins on the smallest groundings, wider blocks on the largest. h² has its own kernel:
/// a block per state. `variant` and `warp_groups` (0 or 1) replace the choice (tests, benchmarks).
[[nodiscard]] inline Shape shape_of(u32 P, u32 O, u32 GA, bool uniform, u32 kind,
                                    HeuristicVariant variant = HeuristicVariant::Auto, int warp_groups = -1)
{
    Shape s;
    s.variant = variant;
    if (s.variant == HeuristicVariant::Auto)
        s.variant = O >= 2048 || (P >= 128 && O <= 2 * P) ? HeuristicVariant::Frontier : HeuristicVariant::Sweep;
    const bool h2 = kind == k_h2;
    if (h2)
        s.variant = HeuristicVariant::Sweep;
    s.warp = !h2 && (warp_groups >= 0 ? warp_groups == 1 : (P <= 56 && O <= 200));
    s.threads = s.warp ? 128 : (O >= 2048 ? 512 : O >= 1024 ? 256 : 128);
    s.group_bytes = scratch_bytes(P, O, GA, kind, s.variant == HeuristicVariant::Frontier ? k_frontier : k_sweep, uniform);
    return s;
}
}  // namespace mymyr::cuda::hk
