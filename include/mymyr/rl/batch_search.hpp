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
// options. The states of a round are valued once all its parents are expanded, and only those that the host search
// evaluates: none in a round that a goal of beam search, a full store or max_expanded ends, and in GBFS those before
// the goal. A NaN or negative value fails the search then. Action: one value per successor row of the expanded states;
// a state keeps the value of the row that reached it first. Policy: one log-probability per row; the search minimizes
// the sum of -log p along a path. A row with a bad value fails the search when its parent's rows are applied. In beam
// search and GBFS with state or action values a goal counts as reached whatever the value of the row that reached it.
//
// An action of probability 0 (a policy row of value -inf) is never taken: its row counts in `generated` and does
// nothing else. A state that only such rows lead to is not reached, a goal included: it is not stored, and a later row
// of nonzero probability reaches it as a new state.
//
// path_cost (beam and GBFS with action costs; policy) is what the plan to a node costs: path_cost of the parent plus
// the least cost of the rows of the parent's expansion that lead to the node (policy: of those of nonzero
// probability; `cheaper` records which action that is).
//
// IW (Algorithm::Iw, rl.IwLookahead): B width-1 lookaheads, whose trees are those of search.iw(max_width=1) (with
// root_successors) or search.iw_pass(1) node by node. A search expands its nodes in the order of their numbers, ends at
// the first node that satisfies the goal (stop_at_goal), and takes as a node every successor with an atom that no node
// has; with root_successors it takes every distinct successor of the start but the start itself, and expands of those
// only the novel ones. Nodes of depth max_depth are not expanded. There are no values: advance() does everything and
// supply() is not called.
//
// Tree (Algorithm::Tree, rl.TreeSearch): B Monte Carlo tree searches of Gumbel MuZero (rl/tree_search.hpp says what
// one does). Scores::Policy. A step expands at most one state of each search; init, then draws, then advance and
// supply_tree while searches run, and result for the answers.
//
// Limit. With max_expanded, A* keeps at most max_states replaced open-list entries (stale_g); with more, it can go on
// where search::astar_eager ends with OutOfStates.
//
// An object is used from one thread at a time; its calls run the searches on the pool.

#include "mymyr/core/thread_pool.hpp"
#include "mymyr/core/types.hpp"
#include "mymyr/rl/batch_search_layout.hpp"
#include "mymyr/rl/expand.hpp"
#include "mymyr/rl/row_goals.hpp"
#include "mymyr/rl/step_costs.hpp"
#include "mymyr/rl/task_suite.hpp"
#include "mymyr/successor/action.hpp"

#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace mymyr::rl
{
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
    // IW (rl.IwLookahead; max_states is its max_nodes, width the parents of one search in one step)
    bool root_successors = true;  // every distinct successor of the start becomes a node, the optimized IW(1) rule
    bool stop_at_goal = true;     // a search ends at the first node that satisfies the goal
    // Tree search (max_states is simulations + 1, parents = searches, max_depth bounds the depth that is searched)
    u32 simulations = 0;       // leaves of one search after its root
    u32 considered = 16;       // actions of the root that sequential halving considers
    u32 max_edges = 1;         // successors that the nodes of one search can have in all
    f64 gamma = 1;             // discount
    f64 step_reward = 0;       // the rewards of an action, as the environments give them
    f64 goal_reward = 1;
    f64 dead_end_reward = 0;
    f64 cost_weight = 0;       // times the action's cost is subtracted; with 0 (unit_costs) no costs are read
    f64 visit_offset = 50;     // sigma: (visit_offset + the largest visit count) * value_scale
    f64 value_scale = 0.1;
    bool mask_revisits = true;  // an action back to a state on the path is never taken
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

/// The arrays that HostBatchSearch::result writes for a tree search: per search, and over the successors of the starts,
/// where search b writes [begin[b], begin[b] + num_edges[b][0]).
struct TreeSearchOutputs
{
    const i64* begin = nullptr;  // [n]
    i32* action = nullptr;       // [n]: the position of the chosen action among the successors, -1 without one
    i32* schema = nullptr;       // [n]: its schema, -1
    i32* binding = nullptr;      // [n, L]: its objects, then -1
    f32* value = nullptr;        // [n]: the value of the start after the search
    f32* raw_value = nullptr;    // [n]: the function's value of it
    f32* policy = nullptr;       // [M]: the improved policy
    i32* visits = nullptr;       // [M]
    f32* q = nullptr;            // [M]: the completed values
};

/// What a search starts with (HostBatchSearch::starts).
struct BatchSearchStart
{
    u64 hash = 0;       // of the start row (batch_search::row_hash)
    f64 g = 0;          // g of the start state (policy: 0)
    f64 path_cost = 0;  // its real cost
    u32 status = 0;     // the control word k_status: 0 runs
    i32 goal_node = -1;
    u32 pending = 0;    // the control word k_pending
    u32 flags = 0;      // the node's flags
    i32 instance = 0;   // the search's instance
    u32 reason = 0;     // the control word k_reason (IW: an invalid start that was not refused)
};

/// The searches that init starts, computed on the host.
struct BatchSearchStarts
{
    std::vector<BatchSearchStart> searches;  // [n]
    std::vector<u64> rows;                   // [n, R]: the start rows
    std::vector<u64> goal_pos, goal_neg;     // [n, W]: the goal masks given (zeros without)
    bool has_goals = false;
};

/// exp and log as a tree search computes them on every backend (rl/tree_search.hpp), compiled as the engine is.
[[nodiscard]] f64 tree_exp(f64 x) noexcept;
[[nodiscard]] f64 tree_log(f64 x) noexcept;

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
    /// Tree search: the options that the steps of rl/tree_search.hpp take, on the host and on a device.
    [[nodiscard]] const tree_search::Params& tree_params() const noexcept;

    /// The arrays of this configuration, in the order of BatchSearchArrays.
    [[nodiscard]] std::vector<BatchSearchArray> layout() const;
    /// Sets the pointer of the array `name` of layout(). Throws std::invalid_argument for another name.
    static void assign(BatchSearchArrays& arrays, std::string_view name, void* data);

    /// Starts the a.searches searches: search b of instance task_ids[b] from row b of `starts` (rows of the suite, the
    /// atom words possibly narrower), with goal masks of its own (rows of atom words) or the instances' goals. The
    /// arrays are zero before the first call; later calls may reuse them. Throws std::invalid_argument for an invalid
    /// task id, state row or goal before anything is written. IW with Invalid::Mark does not throw for those: the search
    /// has status Failed (Failure::Start) and the initial state of the pad instance as its only node.
    void init(const BatchSearchArrays& a, const i32* task_ids, StateBatchView starts, const RowGoalMasks* goals,
              Invalid invalid = Invalid::Throw);
    /// What init writes for each of n searches, with its checks and exceptions.
    [[nodiscard]] BatchSearchStarts starts(u32 n, const i32* task_ids, StateBatchView starts,
                                           const RowGoalMasks* goals, u32 pad_instance,
                                           Invalid invalid = Invalid::Throw) const;
    /// Closes the finished rounds, expands the next parents, removes duplicates and collects the batch. Does nothing
    /// while batch_control[k_halted] is set.
    void advance(const BatchSearchArrays& a);
    /// Takes the values of the batch: [E] of its states, or [M] of its successor rows (action and policy scores). With
    /// `overflow` (the batch's observation did not fit) it takes nothing and sets batch_control[k_halted].
    void supply(const BatchSearchArrays& a, const f32* values, bool overflow);
    /// Tree search, after init: the noise of search b comes from (seed, env_ids[b], draws[b]); none without `noise`.
    void draws(const BatchSearchArrays& a, u64 seed, const u64* env_ids, const u64* draws, bool noise) const;
    /// Tree search: takes what the function returned for the batch, a logit per successor row [M] and a value per
    /// expanded state [P]. `flat_exponent`: tree_search::k_flat_exponent, or that of the half precision type the values
    /// came in. `overflow` as for supply.
    void supply_tree(const BatchSearchArrays& a, const f32* logits, const f32* values, u32 flat_exponent,
                     bool overflow);
    /// Tree search: the result of the simulations done so far.
    void result(const BatchSearchArrays& a, const TreeSearchOutputs& out);

    /// The actions to node[b] (-1: none) of each search: schema [B, T], binding [B, T, L] and index [B, T], padded with
    /// -1, and length [B], the number of actions of the whole path (a path longer than T gives its first T actions).
    /// `replaced` [B, T] (may be null): per step, the position among the successors of the action that plan() takes
    /// instead of the recorded one (policy with costs: `cheaper`), else -1.
    void paths(const BatchSearchArrays& a, const i32* node, u32 steps, i32* schema, i32* binding, i32* index,
               i32* length, i32* replaced = nullptr) const;
    /// The plan to the goal node of search b: the recorded actions, and in beam and GBFS searches each replaced by the
    /// cheapest action between its two states, as the host searches report plans (policy: the cheapest one of nonzero
    /// probability). Empty without a goal node.
    [[nodiscard]] std::vector<Action> plan(const BatchSearchArrays& a, u32 b) const;
    /// plan() from the recorded actions to a goal (`actions`, from the start) of a search of `instance` whose start row
    /// is `start` [R] and whose start state costs `start_cost` (the path_cost of node 0). Policy: `replaced` is that of
    /// paths(), empty or one per action.
    [[nodiscard]] std::vector<Action> finish_plan(u32 instance, const u64* start, f64 start_cost,
                                                  std::vector<Action> actions,
                                                  std::span<const i32> replaced = {}) const;

private:
    struct Impl;
    std::unique_ptr<Impl> m;
};
}  // namespace mymyr::rl
