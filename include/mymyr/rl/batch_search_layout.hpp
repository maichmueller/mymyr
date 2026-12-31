#pragma once
// The layout of the arrays of a batch of searches (mymyr/rl/batch_search.hpp) and the keys by which the states of a
// search are ordered. This header is for host and device code: it includes core headers and the status enum only.

#include "mymyr/core/hash.hpp"
#include "mymyr/core/types.hpp"
#include "mymyr/search/status.hpp"

namespace mymyr::rl
{
namespace tree_search
{
/// The options of a tree search (rl/tree_search.hpp) and the sizes of its arrays.
struct Params
{
    u32 simulations = 0;
    u32 considered = 16;
    u32 max_depth = ~u32{0};  // nodes of this depth are not searched below
    u32 max_nodes = 1;        // simulations + 1
    u32 max_edges = 1;        // edges of one search
    u32 row_words = 0;        // R: atom words and numeric words
    u32 label_width = 0;      // L
    f64 gamma = 1;
    f64 step_reward = 0, goal_reward = 1, dead_end_reward = 0, cost_weight = 0;
    f64 visit_offset = 50, value_scale = 0.1;
    bool mask_revisits = true;  // an action back to a state on the path has probability 0
};
}  // namespace tree_search

/// The layout of the arrays of a batch of searches and the keys by which its states are ordered.
namespace batch_search
{
enum class Algorithm : u8
{
    Beam,
    Gbfs,
    Astar,
    Iw,  // width-1 lookahead (rl.IwLookahead): nodes are expanded in the order of their numbers and only novel
         // successors become nodes
    Tree,  // Gumbel MuZero tree search (rl.TreeSearch, rl/tree_search.hpp)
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
    k_pending,         // nodes [pending, nodes) wait for their value (state scores; valued once the round is expanded);
                       // IW: the first node that is not popped
    k_expanded,
    k_generated,
    k_evaluations,
    k_reopened,
    k_goal_node,     // i32: the goal node, -1 without one; IW: the first node that satisfies the goal
    k_cut,           // max_expanded ends the search after this round
    k_batch_take,    // the parents of the search that this step expands
    k_batch_begin,   // their first row in the expansion batch
    k_fail_next,     // the Failure that ends the search once those parents are expanded
    k_stale,         // entries of stale_g, stale_seq and stale_node
    k_reason,        // the Failure of a failed search
    k_round_reopened,  // k_reopened when the round started: a round that a budget stops does not count
    k_control_words    // 17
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
    NegativeCost,  // A*: a transition lowered g; tree search: with masked revisits, a cost made an action's reward
                   // positive
    Start,         // IW: a start state, task id or goal mask that the instance does not have (inputs read on a device
                   // or under jax.jit, which a call cannot refuse)
    NotInt32,      // a successor's numeric value is not an int32 (i32 storage), found by an expansion that does not
                   // wait for the device (a waiting step raises std::overflow_error instead)
    Edges,         // tree search: the successors of the start do not fit into `max_edges`
    Inconsistent,  // tree search: the links of the tree's nodes form no tree (arrays written from outside, or a
                   // step that did not wait for the reset on another stream)
};

/// The bits of a node's flags (the low two: its state in the search).
inline constexpr u8 k_new = 0, k_open = 1, k_closed = 2, k_dead_end = 3, k_status_mask = 3;
inline constexpr u8 k_goal_flag = 4, k_evaluated = 8, k_candidate = 16;

/// The bits of a node's flags in an IW lookahead: those of search::TreeNodeFlag.
inline constexpr u8 k_node_expanded = 1, k_node_goal = 2, k_node_skipped = 4;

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
    // Policy with costs: 0 where the plan takes the recorded action into a node, else 1 + the position, among the
    // parent's successors, of a cheaper action of nonzero probability, which the plan takes instead.
    i32* cheaper = nullptr;  // [B, N]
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
    // IW
    u64* seen = nullptr;    // [B, W]: the atoms of the nodes
    u8* pruned = nullptr;   // [B, N], with root_successors: 1 for a successor of the start that is not novel
    // A* with max_expanded: the open-list entries that a cheaper path replaced and no selection has passed yet, which
    // still count against the budget. At most N are kept: of the kept ones and a further one, the entry with the
    // largest g is given up (the further one unless its g is smaller; among kept ones of that g, the first in the
    // array). A passed entry leaves the array for the last one, a selection's passed entries from the back.
    f64* stale_g = nullptr;    // [B, N]
    u32* stale_seq = nullptr;  // [B, N]
    i32* stale_node = nullptr; // [B, N]
    // Tree search (rl/tree_search.hpp): per node (N = simulations + 1), and per edge (A = max_edges), the successors of
    // the expanded nodes
    u64* node_hash = nullptr;     // [B, N]: batch_search::row_hash of the state
    i32* node_edge = nullptr;     // [B, N]: the edge into the node, -1 for the start
    f64* reward = nullptr;        // [B, N]: the reward of that edge
    i32* visits = nullptr;        // [B, N]: backups through the node
    f64* returns = nullptr;       // [B, N]: the sum of their returns
    f32* raw_value = nullptr;     // [B, N]: the function's value
    i32* first_edge = nullptr;    // [B, N]
    i32* num_edges = nullptr;     // [B, N]
    u64* edge_states = nullptr;   // [B, A, R]
    i32* edge_schema = nullptr;   // [B, A]
    i32* edge_binding = nullptr;  // [B, A, L]
    f32* edge_logit = nullptr;    // [B, A]
    f64* edge_reward = nullptr;   // [B, A]
    i32* edge_child = nullptr;    // [B, A]: -1 without a node
    u8* edge_flags = nullptr;     // [B, A]
    f64* edge_gumbel = nullptr;   // [B, A]: the noise of the start's edges
    u64* seeds = nullptr;         // [B]: the noise of a search is a function of seed, env id and draw
    u64* env_ids = nullptr;       // [B]
    u64* draws = nullptr;         // [B]
    u32* noise = nullptr;         // [B]: 0: no noise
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
}  // namespace mymyr::rl
