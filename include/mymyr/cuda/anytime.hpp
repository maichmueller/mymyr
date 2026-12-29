#pragma once
// Device anytime search: restarting weighted A* on the device, search::anytime_astar's schedule over cuda::astar.
//
//   mymyr::cuda::DeviceAnytimeOptions o;  // weights 5, 3, 2, 1
//   o.search.heuristic.kind = mymyr::heuristics::Kind::FF;
//   o.search.control.budget.max_seconds = 60;
//   mymyr::cuda::DeviceAnytimeResult r = mymyr::cuda::anytime_astar(ctx, task, o);  // the best plan: r.result.plan
//
// Iteration k runs device A* (cuda/astar.hpp) from the start state with the weight weights[min(k, n - 1)] and the cost
// bound of the best plan found so far (before the first plan: search.cost_bound). The schedule, the budgets over the
// whole search, the iteration records, the solutions, status and `optimal` are those of search::anytime_astar
// (search/anytime.hpp). The heuristic, its grounding and the successor generator are built once, and every iteration
// reuses the state set, the search nodes, the open list and the captured steps of the ones before (emptied).
//
// The options of cuda::astar apply to every iteration; search.weight must stay 1. Lazy evaluation (lazy) is refused.
// With batch 1 every iteration expands what the CPU's iteration expands and finds its plan.

#include "mymyr/cuda/astar.hpp"
#include "mymyr/search/anytime.hpp"

#include <vector>

namespace mymyr::cuda
{
struct DeviceAnytimeOptions : DeviceBestFirstOptions
{
    std::vector<double> weights{5, 3, 2, 1};  // the weight of iteration k: weights[min(k, n - 1)]
    bool lazy = false;                        // refused: the device evaluates eagerly
    u64 max_expanded_local = ~u64{0};         // the expansions of each iteration (control.budget.max_expanded: all)
};

struct DeviceAnytimeResult
{
    search::AnytimeResult result;
    DeviceBestFirstStats device;  // summed over the iterations (max_batch, table_slots, device_bytes: the largest)
};

/// Anytime search on the device (see above). Throws std::invalid_argument for what it refuses.
[[nodiscard]] DeviceAnytimeResult anytime_astar(ContextPtr ctx, TaskPtr task, const DeviceAnytimeOptions& options = {});
}  // namespace mymyr::cuda
