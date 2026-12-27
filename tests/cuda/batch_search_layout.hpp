#pragma once
// Launcher of the kernel that uses the layout and key functions of the searches of a batch on the device
// (tests/cuda/batch_search_layout.cu).

#include "mymyr/rl/batch_search_layout.hpp"

#include <cuda_runtime_api.h>

namespace mymyr::test
{
/// The inputs of one evaluation of the functions.
struct KeyCase
{
    f64 g = 0, g0 = 0, weight = 1;
    f32 h = 0;
    u32 seq = 0, goal = 0;
    u64 row[3] = {};
};

/// What they give.
struct KeyValues
{
    u64 h_hi, h_lo, f_hi, f_lo, ordered_g, ordered_h, hash, slot, capacity;
    bool operator==(const KeyValues&) const = default;
};

/// The functions of rl::batch_search on one case, as the host and the device evaluate them.
MYMYR_HD KeyValues key_values(const KeyCase& c)
{
    namespace bs = rl::batch_search;
    const bs::Key h = bs::h_key(c.h, c.g, c.seq), f = bs::f_key(c.g, c.g0, c.weight, c.h, c.goal != 0, c.seq);
    const u64 hash = bs::row_hash(c.row, 3);
    return {h.hi,
            h.lo,
            f.hi,
            f.lo,
            bs::ordered(c.g),
            bs::ordered(c.h),
            hash,
            bs::table_slot(hash, c.seq),
            bs::table_capacity(c.seq)};
}

/// out[i] = key_values(cases[i]) for i < n, and the status word of search b of `arrays` is set to Solved; both
/// stream-ordered.
cudaError_t launch_batch_search_layout(const KeyCase* cases, u32 n, KeyValues* out,
                                       const rl::BatchSearchArrays& arrays, cudaStream_t s);
}  // namespace mymyr::test
