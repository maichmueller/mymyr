#pragma once
// Many IW searches at once on the device:
//
//   auto ctx = mymyr::cuda::DeviceContext::create(0);
//   mymyr::cuda::MultiIwOptions o;               // max_width = 1: optimized IW(1)
//   std::vector<mymyr::search::IwResult> r = mymyr::cuda::multi_iw(ctx, task, starts, o);
//
// B searches, each with its own start state (and optionally its own goal), share one uploaded task and run the IW
// ladder of search::iw() in lock step: every search expands its layer d in the same launches, the search id is part
// of every key (novelty tuples, the root-successor set, per-search counters and budgets), and each search owns its
// novelty table (arity 1: one bit per fluent slot; arity 2: a symmetric bit matrix of the slots, "where the table
// fits": groups of searches are sized to MultiIwOptions::table_bytes and run one after the other). With
// MultiIwOptions::landmarks the ladder is search::liw()'s, up to LIW(2), and the table holds those bits per landmark
// rank of the search (BOT included). Numeric tasks run as on the CPU: novelty counts the atoms only.
//
// Semantics: per search, exactly search::iw(task, {start, max_width, optimize_iw1, width_zero, witness_pruning,
// canonical_order, budgets}): the width-0 pass, optimized IW(1), goal test on
// pop, expanded / generated / generated_in_tree / skipped per pass, the plan and the goal state. The candidates of a
// chunk come in canonical order (search, pop position, schema, binding; the lifted kernels, with their per-schema
// CPU fallback and CPU axioms), and exact batch novelty (the default) resolves every unseen tuple's
// owner as its smallest candidate, so the tree of every search equals the sequential one for every number of searches,
// group size and chunk size. The budgets are exact too: max_expanded and a goal stop at their row, max_states (tree
// nodes) at the admission that reaches it, both over a search's whole ladder as in search::iw()
// (MultiIwOptions::max_expanded_local: each pass). MultiIwOptions::exact = false is relaxed batch novelty (opt-in:
// one atomicOr pass; IW(k)'s guarantees hold but the kept set depends on timing).
// With max_next_layer_states set, the CPU equivalent uses LayerOrdering::Kind::InOrder and the same layer limit:
// filling the next layer ends the current expansion and drops the remaining current-layer entries. With seeds,
// use Kind::Randomized and the same per-search seed instead. Positive max_seconds limits depend on elapsed wall
// time, so searches interrupted by them need not have equal trees or counts across backends or launch configurations.
//
// Rollouts (cuda/rollouts.hpp; search::find_rollouts_parallel): with per-search seeds, every next layer is shuffled by
// the search's own SplitMix64 stream (cuda/device_rng.hpp) before it is popped, and max_next_layer_states truncates the
// next layer, as the CPU's randomized layer ordering does.
//
// Refused with std::invalid_argument ("mymyr: ..."): arities above 2 and tasks beyond ChunkGenerator::search_unsupported limits.
// Not offered: callable goals, blocked states, observers and successor-order hooks. Goals are the task's or, per search,
// one ground conjunction of fluent/derived literals and numeric constraints (search::GoalSpec::AtomGoal: the CPU's
// AnyOf with a single goal). Numeric goal programs use at most 64 stack values; derived goals use the device axiom
// closure or its CPU fallback. These goal evaluations run between chunks, outside graph capture.
// The driver is host-driven and synchronous (run() returns when the searches are done). A chunk is one launch
// sequence sized by capacities the driver estimates from earlier chunks; the kernels count on the device, an overflow
// marks the chunk aborted (its committing kernels do nothing) and the driver redoes it at the reported sizes; the host
// reads a few bytes of control per chunk, once (the last chunk of a layer ends the layer in the same sequence). Parents
// of equal content in a chunk are expanded once (MultiIwOptions::dedup_parents): rollouts from one start state pop the
// same states in many searches.

#include "mymyr/task/atom_index.hpp"
#include "mymyr/cuda/runtime.hpp"
#include "mymyr/rl/task_table.hpp"
#include "mymyr/search/iw.hpp"
#include "mymyr/search/iw_family.hpp"
#include "mymyr/task/task.hpp"

#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace mymyr::cuda
{
/// Bytes of one search's novelty table of `arity` over rows of `words` atom words (`ranks` > 0: LIW's tables of that
/// many landmark ranks; the largest u64 when the bytes do not fit 64 bits): what MultiIwOptions::table_bytes bounds per
/// search.
[[nodiscard]] u64 novelty_table_bytes(u32 arity, u32 words, u32 ranks = 0);

/// The landmark ranks (BOT included) of a search of `task` with those landmarks: the `ranks` of novelty_table_bytes.
[[nodiscard]] u32 liw_ranks(const Task& task, const search::LandmarkNovelty& landmarks);

struct MultiIwOptions
{
    u32 max_width = 1;  // the ladder 0..max_width (the device runs widths 0, 1 and 2)
    bool optimize_iw1 = true;
    /// Present: the LIW ladder 0..max_width (LIW(1) and LIW(2); wider is refused), without optimized IW(1). One
    /// grouping shared by all searches, or one per search. A null graph gives every state the BOT coordinate.
    std::optional<std::vector<search::LandmarkNovelty>> landmarks;
    search::WidthZero width_zero = search::WidthZero::ExpandDepthOne;
    bool witness_pruning = false;  // search::iw()'s default: every applicable action is a transition
    bool canonical_order = true;
    bool exact = true;             // exact batch novelty; false: relaxed (nondeterministic kept sets)
    search::Budget budget;         // per search as in search::iw() (all passes together); max_seconds spans the call
    u64 max_expanded_local = ~u64{0};  // the expansions of each pass (search::IwOptions::max_expanded_local)
    u32 max_next_layer_states = ~u32{0};  // CPU layers: InOrder, or Randomized with seeds; stop generation at this size
    bool track_reached = false;    // the fluent atoms of every state each search created (the rollouts' report)
    bool plans = true;             // plans and goal states of the solved searches
    bool costs = true;             // plan costs (heuristics::plan_metric; may rewrite actions, as search::iw())
    // launch configuration: exact results are independent of it unless a wall-time limit interrupts the search
    u32 max_searches = 0;          // searches per group (0: as many as fit table_bytes)
    // Novelty tables of a group. When no search's width-1 table fits it, run() throws std::invalid_argument (unless
    // fail_unfit_tables: then every search that width 0 does not solve ends at width 1 with status Failed). A wider
    // pass (or, with landmarks, a search's own width-1 table) beyond it is refused when a search reaches that pass:
    // the searches that reach it end with status Failed (the refusal in MultiIwBatch::message), and the others keep
    // the results of the passes before it. Groups also shrink to what the context can still allocate, and a single
    // search's table beyond that is refused the same way.
    u64 table_bytes = u64{1} << 30;
    bool fail_unfit_tables = false;
    u32 chunk_states = u32{1} << 20;  // layer entries per chunk at most
    u64 view_bytes = 0;            // per-chunk budget of the lifted views (0: half the device's L2 cache)
    u64 emit_budget = u64{1} << 24;  // unseen tuples per chunk (exact mode); larger chunks are split
    bool dedup_parents = true;     // parents of equal content in a chunk are expanded once
    double capacity_per_row = 8;   // first capacity estimates per chunk row (candidates, unseen tuples; grown from
                                   // the counts: a chunk over them is redone)
    u64 chunk_bytes = u64{1} << 28;  // a chunk's candidates and unseen tuples at the estimated capacities; chunks
                                     // are split below it
    bool graphs = true;            // a chunk shape met again replays as a captured CUDA graph (not with CPU work
                                   // inside a chunk: the CPU fallback, host axioms, goals over derived atoms); the
                                   // chunks of a layer chain in a device loop. The environment overrides it for
                                   // compute-sanitizer: MYMYR_CUDA_GRAPHS=0 (no graphs), MYMYR_CUDA_DEVICE_LOOPS=0 (no
                                   // device loops; GraphExec::enabled, loops_enabled)
};

struct MultiIwStats
{
    double seconds = 0;  // wall time of the call
    double host_ms = 0;  // CPU work: fallback schemas, axioms, lazy interning, uploads, host goal tests
    u64 groups = 0;
    u64 regroups = 0;    // groups rerun with fewer searches after lazy growth outgrew their novelty tables; the other
                         // counts exclude the discarded attempts
    u64 passes = 0;      // group passes
    u64 layers = 0;
    u64 chunks = 0;
    u64 splits = 0;      // chunks redone smaller (emit_budget)
    u64 redone = 0;      // chunks redone at larger capacities, or after atoms were interned (lazy slots)
    u64 distinct = 0;    // parents expanded (distinct rows per chunk with dedup_parents; 0 without)
    u64 replays = 0;     // chunks replayed from captured CUDA graphs
    u32 captures = 0;    // chunk shapes captured
    u64 device_loops = 0;  // device loops run (graphs of one WHILE node over a chunk: their chunks replay too)
    u64 loop_handoffs = 0;  // one-row chunks over emit_budget that stopped a device loop (the host ran them)
    u64 nodes = 0;       // tree nodes of all searches and passes
    u64 candidates = 0;  // generated transitions
    u32 uploads = 0;     // device task uploads
    u32 widenings = 0;   // state width growths (lazy slots)
    u32 host_schemas = 0;
    u64 device_bytes = 0;  // high-water mark of the context's pool
};

/// Flat per-search results (host arrays; index = search).
struct MultiIwBatch
{
    u32 n = 0;
    u32 words = 0;         // atom words of goal rows
    u32 numeric_words = 0;  // CPU numeric encoding follows the atom words
    u32 label_width = 0;   // plan labels hold 1 + label_width u32: schema, binding (0xFFFFFFFF past the arity)
    std::vector<search::SearchStatus> status;
    std::vector<u32> effective_width;
    std::vector<i32> plan_length;   // -1 unless solved
    std::vector<u64> plan_offsets;  // [n + 1] steps
    std::vector<u32> plan_labels;   // [steps, 1 + label_width]
    std::vector<u64> goal_rows;     // [n, words + numeric_words] (zero unless solved)
    u32 pass_slots = 0;                               // passes per search at most (the stride of pass_stats)
    std::vector<search::IwPassStatistics> pass_stats;  // [n, pass_slots]: search i's passes first
    std::vector<u8> num_passes;                        // [n]
    u32 reached_words = 0;
    std::vector<u64> reached;  // [n, reached_words] fluent slots (track_reached)
    std::string message;       // why the searches could not run (status Failed), if so
    MultiIwStats stats;

    /// The IW passes of search i (as search::IwResult::passes).
    [[nodiscard]] std::span<const search::IwPassStatistics> passes(u32 i) const;
    [[nodiscard]] u64 expanded(u32 i) const;
    [[nodiscard]] u64 generated(u32 i) const;
    /// The plan of search i as actions.
    [[nodiscard]] std::vector<Action> plan(u32 i, const Task& task) const;
    /// search::iw()'s result for search i (plan cost when `costs`; start: the search's start state); its message is
    /// the batch's when the search failed, else empty.
    [[nodiscard]] search::IwResult result(u32 i, const Task& task, const State& start, bool costs) const;
};

/// Start states on the device: rows of `words` total words (atom words followed by numeric values), `stride` words
/// apart (stride 0: every search starts from the one row, as rollouts do).
struct DeviceStarts
{
    const u64* data = nullptr;
    u64 stride = 0;
    u32 words = 0;
    u32 rows = 0;
    u32 numeric_words = 0;  // 0: doubles at the tail; otherwise CPU numeric encoding at the tail of the total words
};

class DeviceMultiIw
{
public:
    /// Throws std::invalid_argument for tasks or options the device does not run (see above).
    DeviceMultiIw(ContextPtr ctx, TaskPtr task, const MultiIwOptions& options = {});
    ~DeviceMultiIw();
    DeviceMultiIw(const DeviceMultiIw&) = delete;
    DeviceMultiIw& operator=(const DeviceMultiIw&) = delete;

    /// One search per start row (read on `stream`, null: the context's stream; the call waits for the work enqueued
    /// on it). goals: empty (the task's goal) or one per search. seeds: empty (layers in order) or one per search.
    MultiIwBatch run(DeviceStarts starts, std::span<const search::GoalSpec::AtomGoal> goals = {},
                     std::span<const u64> seeds = {}, cudaStream_t stream = nullptr);
    /// The same from host states.
    MultiIwBatch run(std::span<const State> starts, std::span<const search::GoalSpec::AtomGoal> goals = {},
                     std::span<const u64> seeds = {});

    [[nodiscard]] const MultiIwOptions& options() const noexcept;

    struct Impl;

private:
    std::unique_ptr<Impl> m;
};

/// Why the device cannot run these searches (empty: it can).
[[nodiscard]] std::string multi_iw_unsupported(const Task& task, const MultiIwOptions& options);

/// search::iw() from every start state, on the device: results[i] equals iw(task, {.start = starts[i], ...}).
[[nodiscard]] std::vector<search::IwResult> multi_iw(ContextPtr ctx, TaskPtr task, std::span<const State> starts,
                                                     const MultiIwOptions& options = {},
                                                     std::span<const search::GoalSpec::AtomGoal> goals = {});

/// Landmark-restricted IW (LIW, up to options.max_width = 2) from each start. A missing landmark option uses BOT for
/// every state.
[[nodiscard]] std::vector<search::IwResult> liw(ContextPtr ctx, TaskPtr task, std::span<const State> starts,
                                               MultiIwOptions options = {},
                                               std::span<const search::GoalSpec::AtomGoal> goals = {});

/// Exact batched IW(1) (an RL building block): optimized IW(1) from each of the device start rows; per search
/// the status, plan length, goal row and counts (MultiIwBatch). options.max_width is forced to 1.
[[nodiscard]] MultiIwBatch batched_iw1(ContextPtr ctx, TaskPtr task, DeviceStarts starts, MultiIwOptions options = {},
                                       cudaStream_t stream = nullptr);

// ------------------------------------------------------------------------------------------------ over task tables
// IW over a task table: search i runs on instance task_ids[i] of the table (its start row in the table's row
// layout, rl/task_table.hpp; its goal the instance's, or goals[i]), with that instance's results: search i of a table
// run equals search 0 of DeviceMultiIw(ctx, table->task(task_ids[i])) from the same start, and so search::iw(). The
// searches are grouped by instance (stable: ascending search index within an instance) and each group runs as the
// DeviceMultiIw of its instance, the groups one after the other (a DeviceTableIw keeps the instances' DeviceMultiIw
// between runs); the batch lists the searches in input order.

/// The per-instance DeviceMultiIw of a table's searches.
class DeviceTableIw
{
public:
    /// Throws std::invalid_argument when an instance cannot run on the device (multi_iw_unsupported).
    DeviceTableIw(ContextPtr ctx, rl::TaskTablePtr table, const MultiIwOptions& options = {});
    ~DeviceTableIw();
    DeviceTableIw(const DeviceTableIw&) = delete;
    DeviceTableIw& operator=(const DeviceTableIw&) = delete;

    /// One search per start row on instance task_ids[i], read on `stream` (null: the context's stream).
    /// CPU-encoded rows use the table's atom width and numeric_words; internal rows use the same atom width and
    /// one double per slot of the widest instance, with numeric_words = 0. Numeric tails are padded across
    /// instances. Goal rows use the table's CPU encoding; reached atoms use the widest instance's atom width.
    /// Plans are labels of the search's instance.
    MultiIwBatch run(DeviceStarts starts, std::span<const u32> task_ids, std::span<const search::GoalSpec::AtomGoal> goals = {},
                     std::span<const u64> seeds = {}, cudaStream_t stream = nullptr);
    /// The same from host states (each a state of its instance's task).
    MultiIwBatch run(std::span<const State> starts, std::span<const u32> task_ids,
                     std::span<const search::GoalSpec::AtomGoal> goals = {}, std::span<const u64> seeds = {});

    [[nodiscard]] const rl::TaskTablePtr& table() const noexcept;
    [[nodiscard]] const MultiIwOptions& options() const noexcept;

    struct Impl;

private:
    std::unique_ptr<Impl> m;
};

/// search::iw() from every start state, each on its instance: results[i] equals iw(table->task(task_ids[i]), {.start =
/// starts[i], ...}).
[[nodiscard]] std::vector<search::IwResult> multi_iw(ContextPtr ctx, rl::TaskTablePtr table, std::span<const u32> task_ids,
                                                     std::span<const State> starts, const MultiIwOptions& options = {},
                                                     std::span<const search::GoalSpec::AtomGoal> goals = {});

/// LIW over a task table, with landmark groupings in input search order.
[[nodiscard]] std::vector<search::IwResult> liw(ContextPtr ctx, rl::TaskTablePtr table, std::span<const u32> task_ids,
                                               std::span<const State> starts, MultiIwOptions options = {},
                                               std::span<const search::GoalSpec::AtomGoal> goals = {});

/// batched_iw1 over a table: optimized IW(1) from each device start row on its instance task_ids[i].
[[nodiscard]] MultiIwBatch batched_iw1(ContextPtr ctx, rl::TaskTablePtr table, DeviceStarts starts, std::span<const u32> task_ids,
                                       MultiIwOptions options = {}, cudaStream_t stream = nullptr);
}  // namespace mymyr::cuda
