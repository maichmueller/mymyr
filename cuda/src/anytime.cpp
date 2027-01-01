// The device anytime search (include/mymyr/cuda/anytime.hpp): search::anytime_astar's schedule over one prepared device
// A* (best_first_run.hpp).

#include "mymyr/cuda/anytime.hpp"

#include "best_first_run.hpp"

#include "mymyr/cuda/waits.hpp"

#include <algorithm>
#include <chrono>
#include <stdexcept>
#include <utility>

namespace mymyr::cuda
{
namespace
{
using Clock = std::chrono::steady_clock;

double s_since(Clock::time_point t0) { return std::chrono::duration<double>(Clock::now() - t0).count(); }

/// The statistics of one more iteration.
void add(DeviceBestFirstStats& sum, const DeviceBestFirstStats& x)
{
    sum.steps += x.steps;
    sum.chunks += x.chunks;
    sum.popped += x.popped;
    sum.stale += x.stale;
    sum.max_batch = std::max(sum.max_batch, x.max_batch);
    sum.open_entries += x.open_entries;
    sum.graph_steps += x.graph_steps;
    sum.host_steps += x.host_steps;
    sum.loops += x.loops;
    sum.captures += x.captures;
    sum.aborts += x.aborts;
    sum.host_rounds += x.host_rounds;
    sum.widenings += x.widenings;
    sum.rehashes += x.rehashes;
    sum.wide_searches += x.wide_searches;
    sum.uploads = std::max(sum.uploads, x.uploads);  // (the generator's count, over its life)
    sum.table_slots = std::max(sum.table_slots, x.table_slots);
    sum.device_bytes = std::max(sum.device_bytes, x.device_bytes);
    sum.host_ms += x.host_ms;
    sum.heuristic_ms += x.heuristic_ms;
    // (the heuristic is one: its sizes, launches and grounding time are the latest's)
    DeviceHeuristicStats h = x.heuristic;
    h.evaluations += sum.heuristic.evaluations;
    h.fallbacks += sum.heuristic.fallbacks;
    sum.heuristic = h;
}
}  // namespace

DeviceAnytimeResult anytime_astar(ContextPtr ctx, TaskPtr task, const DeviceAnytimeOptions& options)
{
    if (task)
        task->require_deterministic("anytime_astar");
    const WaitScope scope("anytime_astar", "the search's progress");
    const auto t0 = Clock::now();
    search::AnytimeOptions schedule;
    static_cast<search::BestFirstOptions&>(schedule) = options.search;
    schedule.weights = options.weights;
    schedule.lazy = options.lazy;
    schedule.max_expanded_local = options.max_expanded_local;
    search::detail::check_anytime(schedule);
    if (options.lazy)
        throw std::invalid_argument("mymyr: the CUDA backend cannot run this search: lazy evaluation (lazy=True); "
                                    "the device evaluates the new states of a batch at once: use lazy=False, "
                                    "or the CPU search");
    if (!ctx || !task)
        throw std::invalid_argument("mymyr: device best-first search: null context or task");

    DeviceAnytimeResult out;
    search::AnytimeResult& r = out.result;
    r.algorithm = "anytime_astar (device)";
    const std::unique_ptr<detail::BestFirstRunner> runner = detail::make_best_first_runner(ctx, task, options, false);
    r.setup_seconds = s_since(t0);
    const auto search_t0 = Clock::now();
    heuristics::HeuristicStats heuristic;
    search::detail::run_anytime(schedule, runner->admissible(), t0, search_t0, r, [&](search::BestFirstOptions& it) {
        DeviceBestFirstResult x;
        // an undefined metric value fails the iteration, as search::anytime_astar: the plans found before it stand
        detail::RunParams p = detail::run_params(it);
        p.undefined_metric_fails = true;
        try
        {
            x = runner->run(p);
            add(out.device, x.device);
        }
        catch (const std::domain_error& e)  // (the start state's metric)
        {
            if (!task->numeric_slots())
                throw;
            x.result.status = search::SearchStatus::Failed;
            x.result.message = e.what();
        }
        const heuristics::HeuristicStats& h = x.result.heuristic;
        heuristic.evaluations += h.evaluations;
        heuristic.dead_ends += h.dead_ends;
        heuristic.grounded += h.grounded;
        heuristic.lifted += h.lifted;
        heuristic.grounding_seconds = std::max(heuristic.grounding_seconds, h.grounding_seconds);
        return std::move(x.result);
    });
    r.heuristic = heuristic;
    r.stats.seconds = s_since(search_t0);
    r.fluent_slots = task->atoms().fluent_slots();
    return out;
}
}  // namespace mymyr::cuda
