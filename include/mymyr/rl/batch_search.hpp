#pragma once
// Searches of a batch (mymyr.rl.BatchSearch): B independent beam, greedy best-first or weighted A* searches whose trees
// live in fixed arrays that the caller owns, with the values of a function that sees the states of all searches at
// once.
//
//   rl::BatchSearchConfig c{.algorithm = rl::batch_search::Algorithm::Beam, .searches = B, .width = 64,
//                           .max_states = 32768, .parents = 4096, .successors = 65536, .evaluations = 65536};
//   rl::HostBatchSearch engine(suite, c, pool);
//   rl::BatchSearchArrays a;                      // a buffer per entry of engine.layout(), zeroed, assigned by name
//   engine.init(a, task_ids, starts, nullptr);
//   while (a.batch_control[rl::batch_search::k_running])
//   {
//       engine.advance(a);                        // close rounds, expand, remove duplicates, collect a batch
//       ...                                       // value the a.count[0] live rows of the batch
//       engine.supply(a, values, false);
//   }
//
// A step is advance and supply. Each search proceeds in rounds: a round selects up to `width` states (the frontier),
// expands them, values the new successors and then selects again. One step expands at most `parents` states and
// `successors` successor rows and values at most `evaluations` states, taken from the searches in order; what does not
// fit waits, so these capacities (and the number and order of the searches) change the number of steps and nothing
// else.
//
// Scores. State: the values are those of the new states, as of an evaluator of search.beam, search.gbfs and
// search.astar (smaller is better, +inf is a dead end), and a search has the result of the host search with the same
// options. Action: one value per successor row of the expanded states; a state keeps the value of the row that reached
// it first. Policy: one log-probability per row; the search minimizes the sum of -log p along a path.
//
// An object is used from one thread at a time; its calls run the searches on the pool.

#include "mymyr/core/hash.hpp"
#include "mymyr/core/thread_pool.hpp"
#include "mymyr/core/types.hpp"
#include "mymyr/rl/expand.hpp"
#include "mymyr/rl/row_goals.hpp"
#include "mymyr/rl/step_costs.hpp"
#include "mymyr/rl/task_suite.hpp"
#include "mymyr/search/control.hpp"
#include "mymyr/successor/action.hpp"

#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace mymyr::rl
{
/// The layout of the arrays of a batch of searches and the keys by which its states are ordered.
namespace batch_search
{
enum class Algorithm : u8
{
    Beam,
    Gbfs,
    Astar,
};
enum class Scores : u8
{
    State,
    Action,
    Policy,
};

/// The status of a search (the control word k_status): 0 while it runs, else 1 + search::SearchStatus.
inline constexpr u32 k_running_status = 0;
[[nodiscard]] MYMYR_HD constexpr u32 status_code(search::SearchStatus s) { return 1 + static_cast<u32>(s); }

/// The control words of a search, control[b * k_control_words + word].
enum Control : u32
{
    k_status,          // status_code, 0: running
    k_nodes,           // stored states; node 0 is the start
    k_frontier_count,  // states of the round
    k_frontier_next,   // the first of them that is not expanded yet
    k_pending,         // nodes [pending, nodes) wait for their value
    k_expanded,
    k_generated,
    k_evaluations,
    k_reopened,
    k_goal_node,     // i32: the goal node, -1 without one
    k_cut,           // max_expanded ends the search after this round
    k_batch_take,    // the parents of the search that this step expands
    k_batch_begin,   // their first row in the expansion batch
    k_fail_next,     // the Failure that ends the search once those parents are expanded
    k_stale,         // entries of stale_g, stale_seq and stale_node
    k_reason,        // the Failure of a failed search
    k_control_words  // 16
};

/// The control words of the steps of one set of searches.
enum BatchControl : u32
{
    k_halted,    // an observation did not fit its capacities: steps do nothing until the word is cleared
    k_running,   // searches that run
    k_rows,      // live rows of the batch of this step (also in `count`)
    k_batch_words = 8
};

/// Why a search has status Failed (the control word k_reason).
enum class Failure : u32
{
    None,
    Value,         // NaN or a negative value (a policy: NaN or a value above 1e-5)
    Successors,    // a state with more than `successors` successors
    Table,         // a state with more successors than the table has room for, which did not fill the store
    NegativeCost,  // A*: a transition lowered g
};

/// The bits of a node's flags (the low two: its state in the search).
inline constexpr u8 k_new = 0, k_open = 1, k_closed = 2, k_dead_end = 3, k_status_mask = 3;
inline constexpr u8 k_goal_flag = 4, k_evaluated = 8, k_candidate = 16;

/// Slots of the table of one search: the least power of two that is at least max(2 * max_states, max_states + 4096).
/// A step takes at most slots - max_states successor rows of one search, so an insertion always finds a slot; of a
/// state with more successors than that it takes the first ones, and fails the search unless they fill the store.
[[nodiscard]] MYMYR_HD constexpr u64 table_capacity(u64 max_states)
{
    const u64 least = max_states < 4096 ? max_states + 4096 : 2 * max_states;
    u64 n = 1;
    while (n < least)
        n *= 2;
    return n;
}

/// The hash of a state row of `words` words; its low bits are the first slot, its high 32 bits the slot's tag.
[[nodiscard]] MYMYR_HD_HOT u64 row_hash(const u64* row, u32 words) { return hash::words(row, words); }
/// A table slot: tag | node + 1 (0: empty).
[[nodiscard]] MYMYR_HD_HOT constexpr u64 table_slot(u64 h, u32 node)
{
    return (h & 0xFFFFFFFF00000000ull) | (node + u64{1});
}

/// Unsigned order of the result is the order of the values (-0 and +0 share a key).
[[nodiscard]] MYMYR_HD_HOT u64 ordered(f64 v)
{
    const u64 b = __builtin_bit_cast(u64, v + 0.0);
    return (b >> 63) ? ~b : (b | (u64{1} << 63));
}
[[nodiscard]] MYMYR_HD_HOT u32 ordered(f32 v)
{
    const u32 b = __builtin_bit_cast(u32, v + 0.0f);
    return (b >> 31) ? ~b : (b | (u32{1} << 31));
}

/// A total order of the states of one search (smaller first). `seq` is the number of the successor row that last gave
/// the state its place, so no tie depends on scheduling.
struct Key
{
    u64 hi = 0, lo = 0;
};
[[nodiscard]] MYMYR_HD_HOT bool operator<(const Key& a, const Key& b)
{
    return a.hi != b.hi ? a.hi < b.hi : a.lo < b.lo;
}

/// Beam search (h, g, seq) and GBFS (h, g - g(start), seq).
[[nodiscard]] MYMYR_HD_HOT Key h_key(f32 h, f64 g, u32 seq)
{
    const u64 gk = ordered(g);
    return {(u64{ordered(h)} << 32) | (gk >> 32), (gk << 32) | seq};
}
/// A*: (f, goal states first, h, seq) with f = (g - g(start)) + weight * h.
[[nodiscard]] MYMYR_HD_HOT Key f_key(f64 g, f64 g0, f64 weight, f32 h, bool goal, u32 seq)
{
    const f64 f = (g - g0) + weight * static_cast<f64>(h);
    return {ordered(f), (u64{goal ? 0u : __builtin_bit_cast(u32, h + 0.0f) + 1u} << 32) | seq};
}
}  // namespace batch_search

struct BatchSearchConfig
{
    batch_search::Algorithm algorithm = batch_search::Algorithm::Beam;
    batch_search::Scores scores = batch_search::Scores::State;
    u32 searches = 1;            // B: the searches that the arrays are sized for
    u32 width = 1;               // beam: the beam width; GBFS and A*: expansions per round
    u32 max_states = 1;          // N: states of one search, the start included
    u32 parents = 1;             // P: states expanded in one step
    u32 successors = 1;          // M: successor rows of one step
    u32 evaluations = 1;         // E: states valued in one step (state scores; else `parents`)
    f64 weight = 1;              // A*: f = g + weight * h
    bool reopen = true;          // A*: reopen states reached with a smaller g
    u64 max_expanded = ~u64{0};  // expansions of one search
    u32 max_depth = ~u32{0};     // beam and GBFS: states of this depth are not expanded
    bool unit_costs = false;     // every action costs 1
};

/// The arrays of a batch of searches, C-contiguous. The arrays of the searches have `searches` rows, so a call works on
/// the first `searches` of them; a pointer of an array that the configuration does not have is null.
struct BatchSearchArrays
{
    u32 searches = 0;
    u32 pad_instance = 0;  // rows of a batch past its count hold the initial state of this instance
    // per search b and node n: [B, N] rows; R = atom words + numeric words of a row, L = label width
    u64* states = nullptr;      // [B, N, R]
    i32* parent = nullptr;      // [B, N]: -1 for the start
    i32* index = nullptr;       // [B, N]: the action's position among the parent's successors
    i32* schema = nullptr;      // [B, N]
    i32* binding = nullptr;     // [B, N, L]
    i32* depth = nullptr;       // [B, N]
    f64* g = nullptr;           // [B, N]: absolute, as the host searches count it (policy: the sum of -log p)
    f32* h = nullptr;           // [B, N]
    u32* seq = nullptr;         // [B, N]
    u8* flags = nullptr;        // [B, N]
    f64* path_cost = nullptr;   // [B, N]: the cheapest real cost of the path (beam and GBFS with costs; policy)
    // per search
    u64* table = nullptr;           // [B, H]
    u32* control = nullptr;         // [B, k_control_words]
    i32* frontier = nullptr;        // [B, K]
    f64* frontier_g = nullptr;      // [B, K]: g of the frontier's states when they were selected
    i32* frontier_depth = nullptr;  // [B, K]
    i32* task_ids = nullptr;        // [B]
    u64* goal_pos = nullptr;        // [B, W]: the goal masks, with goals given to init
    u64* goal_neg = nullptr;        // [B, W]
    u32* has_goals = nullptr;       // [B]: 1 with goals given to init
    // A* with max_expanded: the open-list entries that a cheaper path replaced and no selection has passed yet
    f64* stale_g = nullptr;    // [B, N]
    u32* stale_seq = nullptr;  // [B, N]
    i32* stale_node = nullptr; // [B, N]
    // of one set of searches
    u32* batch_control = nullptr;  // [k_batch_words]
    i32* count = nullptr;          // [1]: live rows of the batch
    u64* batch_states = nullptr;   // [E, R]: state scores
    i32* batch_task_ids = nullptr; // [E]
    i32* batch_search = nullptr;   // [E]: the search of each row, -1 past count
    // the scratch of a step; with action and policy scores the first four are its batch
    u64* parent_states = nullptr;  // [P, R]
    i32* parent_ids = nullptr;     // [P]
    i32* parent_search = nullptr;  // [P]
    i32* offsets = nullptr;        // [P + 1]
    u64* succ = nullptr;           // [M, R]
    i32* succ_schema = nullptr;    // [M]
    i32* succ_binding = nullptr;   // [M, L]
    i32* succ_parent = nullptr;    // [M]
    u8* succ_goal = nullptr;       // [M]
    u32* scratch_control = nullptr;  // [1]: successor rows that may hold values
};

/// One array of BatchSearchArrays: how to allocate it.
struct BatchSearchArray
{
    enum class Scope : u8
    {
        Search,   // first dimension: the searches (a set of searches can take a slice)
        Set,      // of one set of searches
        Scratch,  // of a step: sets that do not step at once may share it
    };
    const char* name;
    DType dtype;
    std::vector<i64> shape;
    Scope scope;
};

class HostBatchSearch
{
public:
    /// The searches of `suite` (its instances' action costs are taken unless config.unit_costs). Throws
    /// std::invalid_argument (with a `mymyr: BatchSearch:` message) for option values out of range and for instances
    /// whose step costs depend on the state.
    HostBatchSearch(TaskSuitePtr suite, const BatchSearchConfig& config, std::shared_ptr<ThreadPool> pool = nullptr);
    ~HostBatchSearch();
    HostBatchSearch(const HostBatchSearch&) = delete;
    HostBatchSearch& operator=(const HostBatchSearch&) = delete;

    [[nodiscard]] const BatchSearchConfig& config() const noexcept;
    [[nodiscard]] const TaskSuitePtr& suite() const noexcept;

    /// The arrays of this configuration, in the order of BatchSearchArrays.
    [[nodiscard]] std::vector<BatchSearchArray> layout() const;
    /// Sets the pointer of the array `name` of layout(). Throws std::invalid_argument for another name.
    static void assign(BatchSearchArrays& arrays, std::string_view name, void* data);

    /// Starts the a.searches searches: search b of instance task_ids[b] from row b of `starts` (rows of the suite, the
    /// atom words possibly narrower), with goal masks of its own (rows of atom words) or the instances' goals. The
    /// arrays are zero before the first call; later calls may reuse them. Throws std::invalid_argument for an invalid
    /// task id, state row or goal before anything is written.
    void init(const BatchSearchArrays& a, const i32* task_ids, StateBatchView starts, const RowGoalMasks* goals);
    /// Closes the finished rounds, expands the next parents, removes duplicates and collects the batch. Does nothing
    /// while batch_control[k_halted] is set.
    void advance(const BatchSearchArrays& a);
    /// Takes the values of the batch: [E] of its states, or [M] of its successor rows (action and policy scores). With
    /// `overflow` (the batch's observation did not fit) it takes nothing and sets batch_control[k_halted].
    void supply(const BatchSearchArrays& a, const f32* values, bool overflow);

    /// The actions to node[b] (-1: none) of each search: schema [B, T], binding [B, T, L] and index [B, T], padded with
    /// -1, and length [B], the number of actions of the whole path (a path longer than T gives its first T actions).
    void paths(const BatchSearchArrays& a, const i32* node, u32 steps, i32* schema, i32* binding, i32* index,
               i32* length) const;
    /// The plan to the goal node of search b: the recorded actions, and in beam and GBFS searches each replaced by the
    /// cheapest action between its two states, as the host searches report plans. Empty without a goal node.
    [[nodiscard]] std::vector<Action> plan(const BatchSearchArrays& a, u32 b) const;

private:
    struct Impl;
    std::unique_ptr<Impl> m;
};
}  // namespace mymyr::rl
