#pragma once
// The device kernel of the goals of state rows (cuda/row_goals.hpp drives it; rl/row_goals.hpp is the host reference):
// one thread per row tests the row (rl::row_status) and counts the parts of its goal that do not hold
// (rl::dev::open_parts, or rl::dev::open_literals for goals given as masks). Destination-passing: caller-owned device
// memory, one stream, no allocation, no synchronization.
//
// Device-code subset: included by .cu files compiled by nvcc as C++23; POD, raw pointers and cudaStream_t.

#include "mymyr/rl/row_goals_view.hpp"
#include "mymyr/rl/row_status.hpp"

#include <cuda_runtime_api.h>

namespace mymyr::cuda::rowk
{
/// The rows of a launch and its outputs [rows]; a null output is not written.
struct Rows
{
    const u64* states = nullptr;    // [rows, stride]: atom words, then numeric words
    u64 stride = 0;
    u32 words = 0;                  // atom words
    u64 rows = 0;
    const i32* task_ids = nullptr;  // [rows] (null: instance 0)
    const u64* derived = nullptr;   // [rows, derived_words] of the instances whose goals have derived literals
    u32 derived_words = 0;
    u8* holds = nullptr;    // 1: the row satisfies its goal; 0 for an invalid row
    i32* count = nullptr;   // the parts of the goal that do not hold; -1 for an invalid row
    u8* status = nullptr;   // rl::RowStatus bits
};

/// Goals that replace those of the instances: masks [rows, words], one row for each state or one for all of them.
struct Masks
{
    const u64* pos = nullptr;
    const u64* neg = nullptr;
    u64 rows = 0;
    u32 words = 0;
};

/// `goals` null: the goals of the rows' instances.
cudaError_t launch_row_goals(const rl::dev::RowGoalView& v, const Rows& r, const Masks* goals, cudaStream_t s);
}  // namespace mymyr::cuda::rowk
