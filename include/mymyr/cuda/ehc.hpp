#pragma once
// Enforced hill-climbing with its lookaheads expanded and evaluated in batches on the device:
//
//   mymyr::cuda::DeviceEhcOptions o;  // h_FF, helpful actions first, device GBFS when hill-climbing fails
//   mymyr::cuda::DeviceEhcResult r = mymyr::cuda::ehc(ctx, task, o);
//
// The search is search::ehc's (search/ehc.hpp): from the current state a breadth-first lookahead for a state with a
// strictly smaller h, first in first out, a goal state ending the search when it is generated; helpful actions
// (Auto, Off, Only, First) as there; then the fallback. The device takes the next `batch` states of the queue (fewer at
// first), evaluates them in one batch (h_FF and set-additive with their relaxed plans, whose actions are the preferred
// operators, ties broken as the CPU's), and expands together those that stand before the first better one. The
// committed states, the plan, the lookaheads, improvements and retries are the CPU search's whatever the batch, and so
// are expanded, generated, stats.states, evaluations, dead_ends and pruned: they count what search::ehc would have
// done; the device evaluates and expands ahead (DeviceEhcStats). The fallback is cuda::gbfs with the same batch and
// heuristic grounding and what is left of the budgets: its counts are the device's. A state metric that is undefined
// in a successor the search generates ends it with status Failed and a message, as search::ehc (in the fallback too).
//
// Supported and refused as cuda::astar (cuda/astar.hpp): the task's goal, budgets (max_expanded, max_states,
// max_depth, max_seconds, cancellation), start, unit and state-independent integral action costs, numeric tasks,
// conditional effects and axioms; no other goals, blocked states, observers or caller-owned evaluators.

#include "mymyr/cuda/astar.hpp"
#include "mymyr/search/ehc.hpp"

namespace mymyr::cuda
{
struct DeviceEhcOptions
{
    /// control.budget and control.cancel, heuristic (kind, costs, grounding budget, a shared grounding), start,
    /// witness_pruning, canonical_order, helpful_actions and fallback are honored; store is the device's.
    search::EhcOptions search;
    u32 batch = 1000;  // the most states of a lookahead evaluated and expanded together; the fallback's batch
    DeviceHeuristicOptions heuristic;  // the device heuristic's launch configuration
};

struct DeviceEhcStats
{
    u64 batches = 0;     // batches of queued states evaluated
    u64 chunks = 0;      // expansions launched
    u64 evaluated = 0;   // states the device evaluated (hill-climbing)
    u64 expanded = 0;    // states the device expanded
    u64 candidates = 0;  // successors the device generated
    u64 max_batch = 0;
    u32 widenings = 0, rehashes = 0, uploads = 0;
    u64 table_slots = 0;
    u64 device_bytes = 0;  // peak device memory of the context
    DeviceHeuristicStats heuristic;
    DeviceBestFirstStats fallback;  // the fallback search's, when it ran
};

struct DeviceEhcResult
{
    search::EhcResult result;
    DeviceEhcStats device;
};

/// Enforced hill-climbing on the device (see above). Throws std::invalid_argument for what it refuses; helpful actions
/// (Only, First) with a heuristic without preferred operators give status Failed with a message, as search::ehc.
[[nodiscard]] DeviceEhcResult ehc(ContextPtr ctx, TaskPtr task, const DeviceEhcOptions& options = {});
}  // namespace mymyr::cuda
