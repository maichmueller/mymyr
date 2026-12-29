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
    const hk::LmCut* lm_cut = nullptr;  // LM-cut's, by instance
    const f64* scale = nullptr;
    const u32* instance_words = nullptr;
    const u32* slots = nullptr;
    const u8* classes = nullptr;  // the class of an instance
    const struct Distances* distances = nullptr;  // the perfect heuristic's, by instance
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

/// The most blocks of a form's kernel that are resident on a multiprocessor of the current device with `dynamic_bytes`
/// of dynamic shared memory; a shared form is first allowed up to `shared_limit` bytes of it
/// (cudaErrorInvalidDeviceFunction: there is no such form). The forms of h² are one kernel.
cudaError_t occupancy(const Form& f, u64 dynamic_bytes, u64 shared_limit, int* blocks_per_multiprocessor);

/// LM-cut's launch of one class (lm_cut.cu): every thread is a lane that takes rows of its own; `scratch`: blocks *
/// max(1, threads / 32) slices of group_bytes, each of min(32, threads) interleaved lanes.
cudaError_t launch_lm_cut_rows(const Form& f, const Call& c, const u32* list, const u32* count, u32* cursor,
                               void* scratch, cudaStream_t s);
[[nodiscard]] const void* lm_cut_rows_kernel();

/// The state space of one instance of the perfect heuristic: its state rows, their values and a hash table over them.
struct Distances
{
    const u64* rows = nullptr;    // [n, stride] state words: the atom words, then the numeric words
    const f32* value = nullptr;   // [n]: the goal distance (+inf: no goal is reachable)
    const u32* table = nullptr;   // [mask + 1]: state id + 1, 0 for an empty slot (linear probing)
    u32 mask = 0;
    u32 n = 0;  // 0: the instance has no space
    u32 stride = 0;
    u32 words = 0;    // the atom words of a state row
    u32 numeric = 0;  // its numeric words
};

/// Fills `table` (zero before) of the space `d`, whose other members are set.
cudaError_t launch_distance_table(const Distances& d, u32* table, cudaStream_t s);
/// value[i] of n states as a float32, from the unit distances `unit` (-1: unsolvable) or, where `unit` is null, the
/// cost distances `cost`.
cudaError_t launch_distance_values(const i32* unit, const f64* cost, u32 n, f32* value, cudaStream_t s);
/// The values and status of the rows of `c` from their instances' spaces (c.distances); a row that its space does not
/// hold gets NaN and rl::k_row_outside.
cudaError_t launch_distance_rows(const Call& c, cudaStream_t s);
}  // namespace mymyr::cuda::rowh
