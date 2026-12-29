#pragma once
// A device best-first search of one task that is prepared once and run as often as needed: cuda::astar() and gbfs() run
// it once, cuda::anytime_astar() once per weight.

#include "mymyr/cuda/astar.hpp"

#include <limits>
#include <memory>

namespace mymyr::cuda::detail
{
/// What one run takes of its own; the rest of the options holds for every run.
struct RunParams
{
    f64 weight = 1;
    f64 cost_bound = std::numeric_limits<f64>::infinity();
    u64 max_expanded = std::numeric_limits<u64>::max();
    u64 max_states = std::numeric_limits<u64>::max();
    f64 max_seconds = std::numeric_limits<f64>::infinity();  // from the call of run()
    // an undefined metric value in a successor ends the run with status Failed and its statistics, as
    // search::astar (anytime); else std::domain_error
    bool undefined_metric_fails = false;
};

/// The parameters of a single search of `o`.
[[nodiscard]] inline RunParams run_params(const search::BestFirstOptions& o)
{
    const search::Budget& b = o.control.budget;
    return {o.weight, o.cost_bound, b.max_expanded, b.max_states, b.max_seconds};
}

/// The prepared search: a later run reuses the heuristic, the generator, the device memory and the captured steps.
class BestFirstRunner
{
public:
    virtual ~BestFirstRunner() = default;
    [[nodiscard]] virtual DeviceBestFirstResult run(const RunParams& p) = 0;
    /// admissible_heuristic() of the runner's search.
    [[nodiscard]] virtual bool admissible() const = 0;
};

/// Whether the device heuristic of `o` never overestimates the search's costs, as the CPU heuristic's admissible().
[[nodiscard]] bool admissible_heuristic(const Task& task, const search::BestFirstOptions& o);

/// Checks and prepares the search (`options` must outlive the runner). Refusals throw std::invalid_argument; a task
/// whose costs fail the search (a negative constant cost) gives a runner whose runs report status Failed.
[[nodiscard]] std::unique_ptr<BestFirstRunner>
make_best_first_runner(ContextPtr ctx, TaskPtr task, const DeviceBestFirstOptions& options, bool greedy);
/// The same for a numeric task (checked by make_best_first_runner).
[[nodiscard]] std::unique_ptr<BestFirstRunner> make_numeric_runner(ContextPtr ctx, TaskPtr task,
                                                                   const DeviceBestFirstOptions& options, bool greedy);
}  // namespace mymyr::cuda::detail
