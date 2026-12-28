#pragma once
// The host side of the device action costs (mymyr/cuda/cost_program.hpp): builds the programs of instances'
// state-independent costs and uploads them.

#include "mymyr/cuda/cost_program.hpp"
#include "mymyr/cuda/runtime.hpp"

#include <span>
#include <string>
#include <vector>

namespace mymyr
{
class Task;
namespace rl
{
class StepCosts;
class TaskSuite;
}
namespace heuristics
{
class ActionCosts;
}
}  // namespace mymyr

namespace mymyr::cuda::costs
{
/// The programs of a set of instances of one domain, or why the device cannot evaluate their costs.
struct Programs
{
    Program view;          // the device arrays (valid while `buf` lives)
    DeviceBuffer buf;      // every array in one allocation
    std::string why;       // non-empty: no programs (costs that depend on the state)
    bool integral = true;  // ActionCosts::integral of every instance
};

/// The programs of instances `tasks` with their costs (one per task; `why` when a cost depends on the state,
/// ActionCosts::step_needs_state; the instances have the same schemas), uploaded on stream s (the call
/// waits for it). `partial`: programs also then, NaN for the schemas whose costs depend on the state (the caller
/// computes those from the states).
[[nodiscard]] Programs build(const ContextPtr& ctx, std::span<const Task* const> tasks,
                             std::span<const heuristics::ActionCosts* const> costs, cudaStream_t s,
                             bool partial = false);

/// The programs of every domain of a suite and the array of their views on the device (step_at's `programs`).
struct SuitePrograms
{
    std::vector<Programs> programs;  // per domain
    DeviceBuffer views;              // [domains] Program
};

/// The programs of the suite's instances with their step costs, which must not depend on the state unless `partial`
/// (build()); the call waits for the uploads.
[[nodiscard]] SuitePrograms build_suite(const ContextPtr& ctx, const rl::TaskSuite& suite, const rl::StepCosts& costs,
                                        cudaStream_t s, bool partial = false);
}  // namespace mymyr::cuda::costs
