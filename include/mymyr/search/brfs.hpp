#pragma once
// Breadth-first search.
//
//   auto task = mymyr::Task::from_text_file("p.txt");
//   mymyr::BrfsResult r = mymyr::brfs(*task, {.threads = 8});
//
// Single-threaded (threads == 1 and a Flat, Chunked or Compact store): a BrFS loop over the
// chosen store, with the stored state list as the queue and SoA parent / schema / binding records.
// Multi-threaded (threads > 1, or store == Concurrent): a layer-synchronous search over the
// concurrent store. Ids are deterministic by default: an atomic-min discoverer key (parent id,
// successor index) plus a per-layer counting sort reproduces the single-threaded ids at every thread count.
//
// Every expanded state is goal-tested (num_goal_states counts them). The plan reaches the first goal state expanded, a
// shortest plan, and the status is then Solved. stop_at_goal (the
// default) ends the search there; without it the search expands the whole reachable space (or what its budgets allow)
// and `exhausted` says whether it did. max_depth caps the expanded layers: with max_depth = D the states of depth < D
// are expanded and those of depth D stored (exhausted then says whether depth D was empty).
//
// Numeric tasks: states are [bits | slots] rows; every store keeps the numeric words next to the atom part and
// deduplicates on both.
//
// Control (search/control.hpp): max_states stops the search (OutOfStates) as soon as that many states are stored, at
// the new state that fills the store, inside its parent's expansion; max_expanded stops it (OutOfStates) before the
// expansion that would exceed it; max_seconds, cancel and max_bytes stop it (OutOfTime, Cancelled, OutOfMemory),
// checked every few expansions and every search::k_check_transitions transitions inside one. max_bytes bounds what the
// search holds as memory_bytes counts it (the store and the search nodes); the flat, chunked and compact stores take
// it, the concurrent store refuses it (std::invalid_argument): its threads fill their own arenas while a check would
// read them. `start` replaces the initial state; `blocked_states` are never stored (compared by content; the start
// state is exempt) and count as pruned. The store and the search nodes of a large single-threaded search are freed on
// a background thread once it has ended, so that a stop returns at once (one such free runs at a time per process; a
// search that ends while one runs frees its own before it returns).
//
// The thread count does not change the result: status, plan, counts and (with deterministic_ids) ids. A layer in
// which the goal (under stop_at_goal), max_states or max_expanded stops the search is settled in id order: the threads
// stop claiming states, finish the expansions the result can need (one thread: none past the stop), and the result
// stops where the single-threaded search stops. While they finish, the layer can hold the successors of at most one
// chunk of 256 expansions per thread beyond max_states, and worker observers get the events of those expansions
// past the stop. max_seconds, the cancellation and on_progress stop the threads where they are. Observer
// events: on_start(start state) and, at the end, on_solution(plan, cost) when a plan was found, then on_end(status,
// totals), all on the calling thread; on_expand(id, state)
// for every counted expansion; on_generate(parent, action, child, state, is_new) for every generated successor
// (is_new: it was stored by this transition; a blocked one: child ~0, is_new false), followed by
// on_prune(parent, action, state) for a blocked successor; on_pass(depth, layer statistics) for every layer expanded (partly, if the search stopped
// inside it; depth 0 is the initial state's layer); on_progress(statistics so far) every progress_interval
// expansions (false stops the search: Cancelled). Multi-threaded, the hot events (on_expand, on_generate, on_prune,
// on_progress) come from the worker threads: the search calls observer->make_worker(t) for every thread t on the
// calling thread first, and thread t sends them to the observer it got (with child = ~0: ids are assigned when the
// layer ends; on_progress counts that thread's expansions). If make_worker returns null for some thread, the search
// runs on the calling thread alone (BrfsResult::threads_used = 1, and BrfsResult::message says why) with every event
// on the root observer, and the same result. A beam with an observer runs on the calling thread too.

#include "mymyr/core/types.hpp"
#include "mymyr/search/control.hpp"
#include "mymyr/search/layer_ordering.hpp"
#include "mymyr/successor/action.hpp"

#include <array>
#include <limits>
#include <optional>
#include <string>
#include <vector>

namespace mymyr
{
class Task;

struct BrfsOptions
{
    enum class Store : u8
    {
        Auto,        // Flat when the estimated width is at most 8 words, Chunked above; Concurrent if threads > 1
                     // (but for ordered layers)
        Flat,        // fixed-stride bitset arena (single-threaded, but for a beam's layer step)
        Chunked,     // hash-consed 64 B chunks (single-threaded, but for a beam's layer step)
        Compact,     // 128-bit fingerprints of closed states plus two full layers (single-threaded; opt-in)
        Concurrent,  // per-thread arenas plus one lock-free table (any thread count)
    };

    u32 threads = 1;  // 0: std::thread::hardware_concurrency()
    Store store = Store::Auto;
    bool witness_pruning = true;
    bool canonical_order = true;     // per state, successors in (schema, binding) order
    bool deterministic_ids = true;   // multi-threaded: ids independent of the thread count
    u64 max_states = ~u64{0};        // stop (OutOfStates) once this many states are stored (search/control.hpp)
    u64 max_expanded = ~u64{0};      // stop (OutOfStates) before the expansion that would exceed this many
    u32 max_depth = ~u32{0};         // expand only states of depth < max_depth (depth-max_depth states are stored)
    std::optional<State> start{};    // default: the task's initial state
    std::vector<State> blocked_states{};  // never stored (compared by content; the start state is exempt)
    bool layer_stats = false;        // fill BrfsResult::layer_counts
    bool stop_at_goal = true;        // false: go on through the whole space after the first goal state
    /// What counts as a goal state (stop_at_goal, BrfsResult::num_goal_states): the task's goal by default. A custom test
    /// (GoalSpec::Kind::Custom) needs threads == 1.
    search::GoalSpec goal{};
    bool fingerprint = false;        // hash over (id, canonical state) of the whole store (tests, determinism gates)
    /// The order in which a layer is expanded (search/layer_ordering.hpp; default: the queued BrFS). An ordered kind
    /// needs the flat or chunked store and, without a beam, threads == 1; state ids then follow the expansion order.
    /// With a beam the states it drops stay stored (counted in BrfsResult::states, never expanded, never entered
    /// again), and AllTested and SurvivorsOnly behave alike (there is no novelty table).
    /// threads > 1 runs the beam's layer step on that many threads, with the single-threaded result (ids included).
    /// RelaxedSurvivorsOnly stores only the selected successors (search/layer_ordering.hpp).
    search::LayerOrdering layers{};
    double max_seconds = std::numeric_limits<double>::infinity();  // wall time of the search (status OutOfTime)
    /// Bytes the search may hold at once, as BrfsResult::memory_bytes counts them (status OutOfMemory); needs the flat,
    /// chunked or compact store.
    u64 max_bytes = ~u64{0};
    search::CancelToken cancel{};               // request() from any thread stops the search (status Cancelled)
    search::SearchObserver* observer = nullptr;  // not owned; must outlive the search
    u64 progress_interval = u64{1} << 16;       // expansions between on_progress calls
};

struct BrfsResult
{
    /// Solved (a goal state was expanded; the plan reaches the first one), Exhausted (every state of depth below
    /// max_depth was expanded), Unsolvable (under stop_at_goal, a compiled goal that no state satisfies: the start
    /// state alone is stored and nothing is expanded), OutOfStates (max_states or max_expanded stopped it), OutOfTime,
    /// OutOfMemory (max_bytes) or Cancelled (the token, or an observer's on_progress).
    search::SearchStatus status = search::SearchStatus::Exhausted;
    u64 states = 0;     // stored states (at most max(max_states, 1))
    u64 expanded = 0;
    u64 generated = 0;  // successors generated (with duplicates and blocked ones)
    u64 pruned = 0;     // successors not stored because they are blocked
    u64 num_goal_states = 0;
    u32 layers = 0;          // layers expanded (partly, if the search stopped inside one)
    /// With layer_stats: per expanded layer {expanded, generated, new states}.
    std::vector<std::array<u64, 3>> layer_counts;
    bool exhausted = false;  // the whole reachable space was expanded
    bool solved = false;     // a goal state was expanded
    std::vector<Action> plan;  // to the first goal state expanded (empty unless solved)
    /// The plan's cost: the metric value of the goal state (heuristics::ActionCosts), counted from the start state's
    /// metric value as BestFirstResult::cost; between two consecutive states of the plan the cheapest action is taken
    /// (as in IwResult). 0 unless solved.
    double cost = 0;
    std::optional<State> goal_state;  // the state the plan reaches (unless solved: none)
    double search_s = 0;
    u32 words = 0;         // fluent width at the end
    u32 fluent_slots = 0;  // assigned fluent atom slots at the end
    /// Bytes allocated by the store and the search nodes. The concurrent store allocates a thread's arena when that
    /// thread stores its first state, so with several threads the value depends on which threads stored states.
    u64 memory_bytes = 0;
    u64 fingerprint = 0;
    u32 threads_used = 1;
    std::string store;  // "flat", "chunked", "compact" or "concurrent"
    /// Why the search stopped early, and why a search given several threads ran on the calling thread alone (empty
    /// when it ran to its end as asked; options it does not take throw instead).
    std::string message;
};

BrfsResult brfs(const Task& task, const BrfsOptions& options = {});

/// The fingerprint term of state `id`: brfs(...).fingerprint is the xor of these over all stored states.
[[nodiscard]] u64 brfs_fingerprint_term(u64 id, u64 canonical_state_hash);
}  // namespace mymyr
