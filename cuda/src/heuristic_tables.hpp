#pragma once
// The arrays of a relaxed grounding in the layout that the kernels read (hk::Relaxed, but for the state's atom slots),
// and their places in the two blocks of a device copy. Both device heuristics upload a grounding this way.

#include "mymyr/cuda/heuristics_kernels.hpp"
#include "mymyr/heuristics/lm_cut_graph.hpp"
#include "mymyr/heuristics/relaxed_task.hpp"

#include <algorithm>
#include <vector>

namespace mymyr::cuda::hk
{
/// Lanes per list of a CSR (begin[0..n]): the mean length of the list an entry is in (the sum of the squared lengths
/// over the entries), rounded up to a power of two, at most 32.
[[nodiscard]] inline u32 mean_lanes(const std::vector<u32>& begin)
{
    u64 sq = 0;
    for (u64 p = 0; p + 1 < begin.size(); ++p)
    {
        const u64 len = begin[p + 1] - begin[p];
        sq += len * len;
    }
    u32 lanes = 1;
    while (lanes < 32 && u64{lanes} * begin.back() < sq)
        lanes *= 2;
    return lanes;
}

/// Appends sections to a block of host memory, each at a multiple of 16 bytes, and returns their element offsets.
template<class T>
u64 append_section(std::vector<T>& block, const std::vector<T>& v)
{
    const u64 at = block.size();
    block.insert(block.end(), v.begin(), v.end());
    while (block.size() * sizeof(T) % 16)
        block.push_back(T{});
    return at;
}

/// One grounding's arrays in a block of u32 and a block of u8, as element offsets, and the counts of hk::Relaxed.
struct PackedRelaxed
{
    u64 pre_begin = 0, pre = 0, eff_begin = 0, eff = 0, opcost = 0, op_ga = 0, ga_cost = 0, pre_of_begin = 0,
        pre_of = 0, zero_ops = 0, goal = 0, ach_begin = 0, ach = 0, axiom = 0, negative = 0, is_goal = 0;
    u64 complement = 0, excl_begin = 0, excl = 0, ga_ops_begin = 0, ga_ops = 0;  // h²
    bool h2 = false;
    u32 P = 0, O = 0, G = 0, GA = 0, num_zero = 0, pre_of_lanes = 1, ach_lanes = 1, uniform_cost = 0,
        goal_unreachable = 0;

    /// The record of the copy whose blocks are at `words` and `bytes`; the atom slots are not set.
    [[nodiscard]] Relaxed view(const u32* words, const u8* bytes) const noexcept
    {
        Relaxed r;
        r.P = P;
        r.O = O;
        r.G = G;
        r.GA = GA;
        r.pre_begin = words + pre_begin;
        r.pre = words + pre;
        r.eff_begin = words + eff_begin;
        r.eff = words + eff;
        r.opcost = words + opcost;
        r.axiom = bytes + axiom;
        r.op_ga = words + op_ga;
        r.ga_cost = words + ga_cost;
        r.pre_of_begin = words + pre_of_begin;
        r.pre_of = words + pre_of;
        r.pre_of_lanes = pre_of_lanes;
        r.ach_begin = words + ach_begin;
        r.ach = words + ach;
        r.uniform_cost = uniform_cost;
        r.ach_lanes = ach_lanes;
        r.zero_ops = words + zero_ops;
        r.num_zero = num_zero;
        r.goal = words + goal;
        r.is_goal = bytes + is_goal;
        r.negative = bytes + negative;
        r.goal_unreachable = goal_unreachable;
        if (h2)
        {
            r.complement = words + complement;
            r.excl_begin = words + excl_begin;
            r.excl = words + excl;
            r.ga_ops_begin = words + ga_ops_begin;
            r.ga_ops = words + ga_ops;
        }
        return r;
    }
};

/// Appends the arrays of `X` to the blocks, with real action costs or unit ones, and those of h² if `h2`.
[[nodiscard]] PackedRelaxed pack_relaxed(const heuristics::RelaxedTask& X, bool real, bool h2, std::vector<u32>& words,
                                         std::vector<u8>& bytes);

/// LM-cut's arrays of one grounding in a block of u32, as element offsets, and the counts of hk::LmCut.
struct PackedLmCut
{
    u64 pre_begin = 0, pre = 0, eff_begin = 0, eff = 0, pre_of_begin = 0, pre_of = 0, ach_begin = 0, ach = 0, op_ga = 0,
        ga_cost = 0, ga_ops_begin = 0, ga_ops = 0, false_props = 0, goal = 0;
    u32 P = 0, O = 0, GA = 0, G = 0, num_false = 0, goal_unreachable = 0;

    /// The record of the copy whose block is at `words`; the atom slots are not set.
    [[nodiscard]] LmCut view(const u32* words) const noexcept
    {
        LmCut r;
        r.P = P;
        r.O = O;
        r.GA = GA;
        r.G = G;
        r.num_false = num_false;
        r.goal_unreachable = goal_unreachable;
        r.pre_begin = words + pre_begin;
        r.pre = words + pre;
        r.eff_begin = words + eff_begin;
        r.eff = words + eff;
        r.pre_of_begin = words + pre_of_begin;
        r.pre_of = words + pre_of;
        r.ach_begin = words + ach_begin;
        r.ach = words + ach;
        r.op_ga = words + op_ga;
        r.ga_cost = words + ga_cost;
        r.ga_ops_begin = words + ga_ops_begin;
        r.ga_ops = words + ga_ops;
        r.false_props = words + false_props;
        r.goal = words + goal;
        return r;
    }
};

/// Appends the arrays of LM-cut's operators over `X` (lm_cut_graph.hpp), with real action costs or unit ones, and its
/// goal to the block.
[[nodiscard]] PackedLmCut pack_lm_cut(const heuristics::RelaxedTask& X, bool real, std::vector<u32>& words);
}  // namespace mymyr::cuda::hk
