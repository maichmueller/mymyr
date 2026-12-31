#pragma once
// The device kernels of the tree searches of a batch (cuda::DeviceBatchSearch drives them; rl/batch_search.hpp is the
// host reference, whose arrays they reproduce byte for byte). What one search does with its arrays is the code of
// rl/tree_search.hpp, on one thread per search; the expansion between the two halves of a step is that of all searches.
// Destination-passing as the kernels of cuda/batch_search_kernels.hpp: no allocation and no synchronization, and every
// kernel of a step does nothing while batch_control[k_halted] is set.
//
// Device-code subset: included by .cu files compiled by nvcc as C++23; POD, raw pointers and cudaStream_t.

#include "mymyr/cuda/batch_search_kernels.hpp"

namespace mymyr::cuda::searchk
{
/// rl::TreeSearchOutputs in device memory, with room for `rows` successors of the starts.
struct TreeOutputs
{
    const i64* begin = nullptr;  // [S]
    i32* action = nullptr;       // [S]
    i32* schema = nullptr;       // [S]
    i32* binding = nullptr;      // [S, L]
    f32* value = nullptr;        // [S]
    f32* raw_value = nullptr;    // [S]
    f32* policy = nullptr;       // [rows]
    i32* visits = nullptr;       // [rows]
    f32* q = nullptr;            // [rows]
    u64 rows = 0;
};

/// The starts of the searches: the root alone, waiting for its expansion. `max_edges`: the edges of one search.
cudaError_t launch_tree_init(const Args& x, const Starts& from, u32 max_edges, cudaStream_t s);

// advance, in this order, after launch_begin and around the expansion
/// Walks every search that waits for nothing to the edge that it expands next.
cudaError_t launch_tree_select(const Args& x, const rl::tree_search::Params& p, cudaStream_t s);
/// One parent row for each search that waits for an expansion, in the order of the searches.
cudaError_t launch_tree_gather(const Args& x, const rl::tree_search::Params& p, cudaStream_t s);
/// launch_numeric_failures for tree searches.
cudaError_t launch_tree_numeric_failures(const Args& x, const rl::tree_search::Params& p, cudaStream_t s);
/// The parents whose successors fit the step (before launch_action_batch).
cudaError_t launch_tree_accept(const Args& x, const rl::tree_search::Params& p, cudaStream_t s);

/// The logits [M] of the successor rows and the values [P] of the parents (after launch_halt).
cudaError_t launch_tree_insert(const Args& x, const rl::tree_search::Params& p, const f32* logits, const f32* values,
                               u32 flat_exponent, cudaStream_t s);
cudaError_t launch_tree_result(const Args& x, const rl::tree_search::Params& p, const TreeOutputs& out,
                               cudaStream_t s);
}  // namespace mymyr::cuda::searchk
