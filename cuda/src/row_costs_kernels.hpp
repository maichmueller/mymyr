#pragma once
// The kernels of mymyr::cuda::RowCosts (row_costs.cu).

#include "mymyr/cuda/cost_program.hpp"
#include "mymyr/cuda/runtime.hpp"

namespace mymyr::cuda::costs
{
/// The device tables of the instances of a suite.
struct RowView
{
    const Program* programs = nullptr;  // [domains]
    const u32* domain_of = nullptr;     // [instances]
    const u32* local_of = nullptr;      // [instances]
    const u32* objects = nullptr;       // [instances]
    const u32* arity = nullptr;         // [instances * schemas]
    u32 instances = 0;
    u32 schemas = 0;  // the most of any domain
};

/// The actions of a call (rl::ActionLabels) and their states' instances.
struct RowActions
{
    const i32* ids = nullptr;     // [states] (null: instance 0)
    const i32* parent = nullptr;  // [count] (null: action i is of state i / per_state)
    const i32* schema = nullptr;
    const i32* binding = nullptr;  // [count, width]
    u64 states = 0;
    u64 count = 0;
    u64 per_state = 1;
    u32 width = 0;
};

[[nodiscard]] cudaError_t launch_row_costs(const RowView& v, const RowActions& a, f32* out, cudaStream_t s);
[[nodiscard]] cudaError_t launch_pad_costs(const f32* cost, const i32* index, const u8* mask, u64 n, f32* out,
                                           cudaStream_t s);
}  // namespace mymyr::cuda::costs
