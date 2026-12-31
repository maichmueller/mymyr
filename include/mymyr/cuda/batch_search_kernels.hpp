#pragma once
// The device kernels of the searches of a batch (cuda/batch_search.hpp drives them; rl/batch_search.hpp is the host
// reference, whose arrays they reproduce byte for byte). Destination-passing: caller-owned device memory, one stream, no
// allocation, no synchronization, so the calls can be captured into CUDA graphs. Every kernel of a step does nothing
// while batch_control[k_halted] is set.
//
// Device-code subset: included by .cu files compiled by nvcc as C++23; POD, raw pointers and cudaStream_t.

#include "mymyr/cuda/cost_program.hpp"
#include "mymyr/rl/batch_search_layout.hpp"

#include <cuda_runtime_api.h>

namespace mymyr::cuda::searchk
{
/// The options of the searches and the sizes of their arrays.
struct Config
{
    u32 K = 1, N = 1, P = 1, M = 1, E = 1, L = 0;  // width, max_states, parents, successors, evaluations, label width
    u32 W = 1, NN = 0, R = 1;                      // atom words, numeric words and words of a row
    u32 algorithm = 0, scores = 0;                 // rl::batch_search::Algorithm, Scores
    u32 reopen = 1, stale = 0, path_costs = 0, unit_costs = 0;
    u32 cheaper = 0;  // policy with costs: the searches keep `cheaper`
    u32 root_successors = 0, stop_at_goal = 0;  // IW
    u32 max_depth = ~u32{0};
    u64 H = 0;  // slots of the table of one search
    u64 max_expanded = ~u64{0};
    f64 weight = 1;
};

/// What the constructor uploads, of the instances of the suite.
struct Tables
{
    const u64* initial_rows = nullptr;  // [I, R]
    const i32* local_ids = nullptr;     // [I]: the instance's number in its domain
    costs::Program program{};           // the action costs of the domain (unused with unit_costs)
    const u8* bits = nullptr;           // [I], IW: 1 of an instance of the domain, +2 with a goal that never holds
    u32 instances = 0;
};

/// The words of SearchStep, the state of one search within a step.
struct SearchStep
{
    u32 active;    // the search applies rows in this step
    u32 first;     // its first row
    u32 end;       // past the rows that it may apply
    u32 stop;      // past the rows that it applies
    u32 np;        // parents that it expands
    u32 nodes0;    // stored states before the step
    u32 gen0;      // generated before the step
    u32 bad;       // the first parent with a bad value (~0: none)
    u32 neg;       // the first row with a negative cost (~0)
    u32 full;      // the row that fills the store (~0)
    u32 limit;     // past the rows whose new states are tested for the goal
    u32 goal_row;  // the first new goal row (~0)
    u32 added;     // new states
    u32 reopen;    // states reopened in this step
    u32 outcome;   // Outcome
    u32 begin;     // its first parent
    u32 take;      // its parents
};
inline constexpr u32 k_step_words = sizeof(SearchStep) / sizeof(u32);

/// The words of Scratch::words.
enum Word : u32
{
    k_used,     // parents gathered
    k_written,  // rows of their expansion that the arrays hold
    k_fit,      // leading parents whose rows fit entirely
    k_total,    // the rows of those
    k_dirty,    // successor rows that may hold values
    k_words = 8,
};

/// The scratch of a step, beyond the arrays of rl::BatchSearchArrays. Sets of searches that do not step at once may
/// share it. `first` is zero between steps.
struct Scratch
{
    u32* words = nullptr;         // [k_words]
    SearchStep* steps = nullptr;  // [B]
    u32* want = nullptr;          // [B + 1]: rows that each search asks for
    u32* begins = nullptr;        // [B + 1]: their prefix sums
    u32* flags = nullptr;         // [M + 1]: rows that add a state
    u32* rank = nullptr;          // [M + 1]: their prefix sums
    u32* slot = nullptr;          // [M]: the table slot of each row
    u32* node = nullptr;          // [M]: the node of each row
    f64* g = nullptr;             // [M]: g through each row
    f64* cost = nullptr;          // [M]: the cost of each row's action (path_costs)
    u8* goal = nullptr;           // [M]: new states that are goals
    u32* first = nullptr;         // [B, N]: ~r of the first row r that relaxes a node, 0 without one
    u64* least = nullptr;         // [M]: at the first such row, the least g
    u32* arg = nullptr;           // [M]: and the first row that has it
    i32* ids = nullptr;           // [P]: the parents' instances as their domain numbers them
    u32* status = nullptr;        // [1]: the expansion's status
    u32* atoms = nullptr;         // [B, 64 W], IW: ~r of the first row r of the step with an atom that no node has
    u8* holds = nullptr;          // [B], IW: the start satisfies its goal
    u8* invalid = nullptr;        // [B], IW: the start's instance is unknown
    u8* row_status = nullptr;     // [B], IW: the status of the start row (rl::RowStatus)
    u8* goals = nullptr;          // IW: the scratch of the goals' evaluation (RowGoals::Scratch)
    void* scan = nullptr;         // cub::DeviceScan's temporary storage
    u64 scan_bytes = 0;
};

/// The arguments of the kernels of a step.
struct Args
{
    Config c;
    Tables t;
    rl::BatchSearchArrays a;
    Scratch d;
};

/// How a search ends a step.
enum class Outcome : u32
{
    None,      // it goes on (or fails after its parents: fail_next)
    BadValue,  // a parent with a bad value
    Negative,  // A*: a transition that lowered g
    Full,      // the store is full
    Solved,    // beam: a goal among a parent's successors
};

/// The starts of the searches in device memory, which init copies into the arrays.
struct Starts
{
    const u64* rows = nullptr;      // [S, R]
    const u64* goal_pos = nullptr;  // [S, W]
    const u64* goal_neg = nullptr;  // [S, W]
    const u64* hash = nullptr;      // [S]
    const f64* g = nullptr;         // [S]
    const f64* path_cost = nullptr;  // [S]
    const i32* task_ids = nullptr;  // [S]
    const u32* status = nullptr;    // [S]
    const i32* goal_node = nullptr; // [S]
    const u32* pending = nullptr;   // [S]
    const u32* flags = nullptr;     // [S]
    const u32* reason = nullptr;    // [S]
    u32 has_goals = 0;
};

/// The starts of IW lookaheads in device memory (null states: the initial states; null masks: the instances' goals).
struct StartRows
{
    const i32* task_ids = nullptr;  // [S] (null: instance 0)
    const u64* states = nullptr;    // [S, words + the suite's numeric words]
    u32 words = 0;                  // atom words of a row
    const u64* goal_pos = nullptr;  // [S, goal_words]
    const u64* goal_neg = nullptr;
    u32 goal_words = 0;
};

/// The bytes of cub::DeviceScan's temporary storage for `n` elements.
[[nodiscard]] u64 scan_bytes(u64 n);

cudaError_t launch_init(const Args& x, const Starts& from, cudaStream_t s);
/// Clears the words of the set of searches (batch_control, count) and of the step.
cudaError_t launch_init_set(const Args& x, cudaStream_t s);

// IW from start states in device memory, in this order, with the goals of the starts (RowGoals, into d.holds and
// d.row_status) between the two
/// Clears the searches and writes their start rows, task ids and goal masks.
cudaError_t launch_iw_rows(const Args& x, const StartRows& from, cudaStream_t s);
/// The searches of those rows, with their first selection.
cudaError_t launch_iw_start(const Args& x, bool has_goals, cudaStream_t s);

// advance, in this order
cudaError_t launch_begin(const Args& x, cudaStream_t s);
cudaError_t launch_select(const Args& x, cudaStream_t s);
cudaError_t launch_compact_stale(const Args& x, cudaStream_t s);
/// The parents that each search expands, and their rows in parent_states, parent_ids, parent_search and d.ids.
cudaError_t launch_gather(const Args& x, cudaStream_t s);
/// offsets[0] = 0 and no successor rows (a step without parents, on the waiting path).
cudaError_t launch_no_rows(const Args& x, cudaStream_t s);
/// After a numeric table's expand_async: fails the searches of a step whose status has bit 2 (before launch_accept).
cudaError_t launch_numeric_failures(const Args& x, cudaStream_t s);
/// The parents that each search accepts of the expansion.
cudaError_t launch_accept(const Args& x, cudaStream_t s);
/// Action and policy scores: the batch of the parents that fit.
cudaError_t launch_action_batch(const Args& x, cudaStream_t s);
/// Inserts the successors of the accepted parents (`values`: of the rows, null for state scores) and ends the searches
/// that they end.
cudaError_t launch_apply(const Args& x, const f32* values, cudaStream_t s);
/// IW: inserts the successors of the accepted parents, ends the searches that they end and selects the next parents.
cudaError_t launch_iw_apply(const Args& x, cudaStream_t s);
/// State scores: the batch of the states that wait for their value.
cudaError_t launch_collect(const Args& x, cudaStream_t s);
cudaError_t launch_count_running(const Args& x, cudaStream_t s);

// supply
/// Sets batch_control[k_halted] if *overflow (null: never) is not zero.
cudaError_t launch_halt(const Args& x, const i64* overflow, cudaStream_t s);
cudaError_t launch_supply_state(const Args& x, const f32* values, cudaStream_t s);

/// The actions to node[b] of each search (rl::HostBatchSearch::paths); `replaced` may be null.
cudaError_t launch_paths(const Args& x, const i32* node, u32 steps, i32* schema, i32* binding, i32* index, i32* length,
                         i32* replaced, cudaStream_t s);
/// The successors of a domain whose numeric rows are narrower than the arrays' (`in` [M, W + numeric_words]), at the
/// arrays' width.
cudaError_t launch_widen(const Args& x, const u64* in, u32 numeric_words, cudaStream_t s);
}  // namespace mymyr::cuda::searchk
