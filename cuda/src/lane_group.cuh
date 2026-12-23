#pragma once
// The lanes that share a graph on the device, as the group functions of encoding/detail/lanes.hpp and the bodies of
// encoding/wl.hpp use them (cuda/src only, compiled by nvcc as C++23). encoding::detail::SoloGroup is the group of one
// lane.

#include "mymyr/core/types.hpp"

namespace mymyr::cuda::detail
{
/// A group of `Lanes` consecutive lanes of a warp.
template<u32 Lanes>
struct LaneGroup
{
    static_assert(Lanes == 4 || Lanes == 8 || Lanes == 32);
    u32 mask;

    __device__ LaneGroup()
        : mask(Lanes == 32 ? 0xffffffffu : (((1u << Lanes) - 1u) << (threadIdx.x & 31u & ~(Lanes - 1u))))
    {
    }
    __device__ u32 lane() const { return threadIdx.x & (Lanes - 1u); }
    __device__ u32 size() const { return Lanes; }
    __device__ void sync() const { __syncwarp(mask); }
    template<class X>
    __device__ X sum_of(X x) const
    {
        for (u32 offset = Lanes / 2; offset > 0; offset >>= 1)
            x += __shfl_xor_sync(mask, x, offset, Lanes);
        return x;
    }
    __device__ u32 sum(u32 x) const { return sum_of(x); }
    __device__ u64 sum(u64 x) const { return sum_of(x); }
    __device__ u32 bit_or(u32 x) const
    {
        for (u32 offset = Lanes / 2; offset > 0; offset >>= 1)
            x |= __shfl_xor_sync(mask, x, offset, Lanes);
        return x;
    }
    __device__ u32 exclusive_scan(u32 x, u32& total) const
    {
        const u32 mine = lane();
        u32 inclusive = x;
        for (u32 offset = 1; offset < Lanes; offset <<= 1)
        {
            const u32 below = __shfl_up_sync(mask, inclusive, offset, Lanes);
            if (mine >= offset)
                inclusive += below;
        }
        total = __shfl_sync(mask, inclusive, Lanes - 1, Lanes);
        return inclusive - x;
    }
};

/// All lanes of a block of whole warps, at most 32 of them.
class BlockGroup
{
public:
    /// What the warps tell each other, in the shared memory of the block.
    struct Words
    {
        u64 word[32];
    };

    __device__ explicit BlockGroup(Words& words) : m_word(words.word), m_warps(blockDim.x / 32) {}
    __device__ u32 lane() const { return threadIdx.x; }
    __device__ u32 size() const { return blockDim.x; }
    __device__ void sync() const { __syncthreads(); }
    __device__ u32 sum(u32 x) const { return sum_of(x); }
    __device__ u64 sum(u64 x) const { return sum_of(x); }
    __device__ u32 bit_or(u32 x) const
    {
        x = m_warp.bit_or(x);
        tell(x);
        u32 all = 0;
        for (u32 i = 0; i < m_warps; ++i)
            all |= static_cast<u32>(m_word[i]);
        __syncthreads();
        return all;
    }
    __device__ u32 exclusive_scan(u32 x, u32& total) const
    {
        u32 mine = 0;
        u32 at = m_warp.exclusive_scan(x, mine);
        tell(mine);
        total = 0;
        for (u32 i = 0; i < m_warps; ++i)
        {
            const u32 other = static_cast<u32>(m_word[i]);
            at += i < threadIdx.x / 32 ? other : 0;
            total += other;
        }
        __syncthreads();
        return at;
    }

private:
    /// Puts the word of each warp where the others read it, until the next __syncthreads().
    __device__ void tell(u64 x) const
    {
        if (m_warp.lane() == 0)
            m_word[threadIdx.x / 32] = x;
        __syncthreads();
    }
    template<class X>
    __device__ X sum_of(X x) const
    {
        tell(m_warp.sum_of(x));
        X all = 0;
        for (u32 i = 0; i < m_warps; ++i)
            all += static_cast<X>(m_word[i]);
        __syncthreads();
        return all;
    }

    LaneGroup<32> m_warp;
    u64* m_word;
    u32 m_warps;
};
}  // namespace mymyr::cuda::detail
