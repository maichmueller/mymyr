#pragma once
// The kernels of the heuristics of state rows (mymyr/cuda/row_heuristics.hpp): one that settles the status of every row
// and sorts the valid ones into their launch classes, and one per launch form, whose groups take the rows of a class
// one after the other.
//
// Device-code subset: included by .cu files compiled by nvcc as C++23.

#include "mymyr/cuda/heuristics_kernels.hpp"

namespace mymyr::cuda::rowh
{
/// What the kernels of a call read and write: device memory, the same for every class.
struct Call
{
    const u64* states = nullptr;  // row i at states + i * stride
    u64 stride = 0;
    u32 words = 0;  // the atom words of a row
    u32 rows = 0;
    const i32* task_ids = nullptr;  // null: every row is of instance 0
    // by instance
    u32 instances = 0;
    const hk::Relaxed* relaxed = nullptr;
    const f64* scale = nullptr;
    const u32* instance_words = nullptr;
    const u32* slots = nullptr;
    const u8* classes = nullptr;  // the class of an instance
    // given goals (has_goals): masks of goal_words words, one row of them or one per state
    bool has_goals = false;
    const u64* goal_pos = nullptr;
    const u64* goal_neg = nullptr;
    u64 goal_rows = 0;
    u32 goal_words = 0;
    f32* value = nullptr;
    u8* status = nullptr;
};

/// The status of every row and NaN for the invalid ones; with `list` (several classes) the index of each valid row is
/// appended to the list of its class c, list + c * rows, of count[c] entries (zero before).
cudaError_t launch_rows_begin(const Call& c, u32* count, u32* list, cudaStream_t s);

/// The launch of one class.
struct Form
{
    u32 kind = hk::k_ff;
    u32 variant = hk::k_sweep;
    bool warp = false;    // a warp per row, else a block
    bool shared = true;   // scratch in dynamic shared memory, else in global memory
    bool goals = false;   // the call gives goal masks
    u32 threads = 128;    // per block
    u32 blocks = 1;
    u64 group_bytes = 0;  // scratch of a group
};

/// The groups of a class's launch take the rows list[0, *count) from *cursor (zero before), or with list null every row
/// of status 0. `scratch`: blocks * group_bytes (global forms).
cudaError_t launch_rows(const Form& f, const Call& c, const u32* list, const u32* count, u32* cursor, void* scratch,
                        cudaStream_t s);

/// The kernel of a form (null: there is no such form). The forms of h² are one kernel.
[[nodiscard]] const void* kernel_of(const Form& f);
}  // namespace mymyr::cuda::rowh
