#pragma once
// Rows copied from the arrays of one environment batch into those of another (environments that continue from saved
// states): a column of the host loop (restore_rows, rl/env.hpp) and of the device kernels
// (cuda::envk::launch_restore_narrow, launch_restore_wide).
//
// Device-code subset: included by .cu files compiled by nvcc as C++23; POD and raw pointers.

#include "mymyr/core/types.hpp"

namespace mymyr::rl
{
/// An array of a batch, one entry of `bytes` bytes per row (0: nothing to copy). `dst` and `src` do not overlap.
struct RestoreColumn
{
    void* dst = nullptr;        // [rows, bytes]
    const void* src = nullptr;  // [source rows, bytes]
    u64 bytes = 0;
};
}  // namespace mymyr::rl
