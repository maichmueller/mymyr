#pragma once
// The device kernels of the environment step (cuda/env.hpp drives them): destination-passing
// launchers over POD parameters (caller-owned buffers, one stream, no allocation, no synchronization). The step's
// successor generation is lifted.hpp's (launch_view, launch_count, launch_pick, or the flat expand of DeviceExpander);
// these kernels choose, move, and finish a step (rewards, termination, truncation, autoreset), with the semantics of
// the host reference rl::HostEnv (rl/env.hpp), bit for bit.
//
// Device-code subset: included by .cu files compiled by nvcc as C++23; POD, raw pointers and cudaStream_t.

#include "mymyr/cuda/cost_program.hpp"
#include "mymyr/rl/inputs.hpp"
#include "mymyr/rl/restore.hpp"
#include "mymyr/rl/task_arrays_view.hpp"

#include <cuda_runtime_api.h>

namespace mymyr::cuda::envk
{
/// Status of an environment's move (the host reference's statuses).
enum Status : u8
{
    k_ok = 0,
    k_stuck = 1,    // the state has no successors
    k_invalid = 2,  // the given action is outside [0, count)
    k_goal = 3,
};

/// Choose every environment's successor: an index into its canonical successor order (the action, or the counter-based
/// draw of rl/rng.hpp), and advance the draw counters.
struct Select
{
    u64 rows = 0;
    // the successor counts: per (row, schema) from the fast path's cache, or CSR offsets of a flat expansion
    const u32* counts = nullptr;  // [rows, count_stride]: the first num_schemas columns (lifted::CountCache)
    u32 num_schemas = 0;
    u64 count_stride = 0;          // 0: num_schemas
    const i32* offsets = nullptr;  // [rows + 1] (when counts is null)
    const i64* action = nullptr;   // [rows] or null (random policy)
    const i32* action32 = nullptr;  // [rows] int32 actions (instead of `action`)
    u64* draws = nullptr;          // [rows] (advanced by one; may be null with actions)
    u64 seed = 0;
    const u64* seed_dev = nullptr;  // the key in device memory instead of `seed` (captured steps follow set_seed)
    u64 first_env = 0;
    const u64* seeds = nullptr;    // [rows] per-row seeds (null: seed)
    const u32* env_ids = nullptr;  // [rows] per-row env ids (null: first_env + row)
    // outputs
    u32* pick_schema = nullptr;  // [rows] (cache): the schema of the pick, k_none for no move
    u32* pick_rank = nullptr;    // [rows] (cache): the index in the (row, schema) segment
    i64* pick_row = nullptr;     // [rows] (flat): the flat row of the pick, -1 for no move
    u8* status = nullptr;        // [rows]
    const u8* goal = nullptr;    // [rows] whether the current state is a goal (rl::EnvBatch::at_goal): no move
    // multi-instance tables: the cached row order (columns order_col, order_col + 1 of the count cache: the row at
    // position i, the position of row i); *order_bad is set when it is not a permutation of the rows (a batch
    // rearranged since the order was computed: the launches then take the rows in batch order)
    u32 order_col = 0;           // 0: no order
    u32* order_bad = nullptr;
    // and (starts not null) the order's key starts for range launches (lifted::Multi::starts): starts[x] = the first
    // position of key x's rows, starts[keys] = rows, with row r's key key[inst[r]] as lifted::launch_order's (0 for a
    // task id outside [0, instances), at most keys - 1); *order_bad is also set when the order is not sorted by key
    const u32* inst = nullptr;  // [rows] the rows' task ids
    const u32* key = nullptr;   // [instances]
    u32 instances = 0, keys = 0;
    u32* starts = nullptr;      // [keys + 1]
};
cudaError_t launch_select(const Select& p, cudaStream_t s);

/// The label-mode step's choice and move (rl::ActionSpace::Label): status[i] = k_goal for a row at a goal, k_stuck for
/// one without applicable actions (its 0/1 count any[i * any_stride] is 0), else k_ok if its label (schema[i],
/// binding[i * binding_stride ..], the instance's schema and object ids) is applicable (rl::dev::is_applicable), which
/// then moves the row in place (rl::dev::apply_action: no conditional effects, frozen slots) and writes the label
/// outputs (the arity's objects, -1 past it), and k_invalid otherwise. The draw counters advance by one.
struct LabelStep
{
    u64 rows = 0;
    u32 words = 0;      // atom words per row (the rows have no numeric words)
    u64* states = nullptr;
    const i32* inst = nullptr;                 // [rows] task ids (null: instance 0; outside [0, instances): 0)
    const rl::dev::TaskView* views = nullptr;  // [instances] (device)
    u32 instances = 1;
    const u8* at_goal = nullptr;  // [rows]
    const u32* any = nullptr;     // [rows, any_stride]: the current states' 0/1 counts (column 0)
    u64 any_stride = 1;
    const i32* schema = nullptr;   // [rows]
    const i32* binding = nullptr;  // [rows, binding_stride]
    u32 binding_stride = 0;
    u64* draws = nullptr;  // [rows] (may be null)
    u8* status = nullptr;  // [rows] out
    i32* out_schema = nullptr;   // [rows] (null: not written; the moves' only, launch_finish writes the others)
    i32* out_binding = nullptr;  // [rows, out_width]
    u32 out_width = 0;
    u32 label_width = 0;  // columns of the suite's labels (larger out_width columns are -1)
    u32* error = nullptr;  // value 8: a move added an atom outside the rows (internal error)
};
cudaError_t launch_label_step(const LabelStep& p, cudaStream_t s);

/// The per-environment visited tables of rl::EnvBatch (rl/visited.hpp): table [rows, capacity] of keys, count [rows],
/// and the sticky overflow status (bit 0) [rows]. capacity 0: no tracking.
struct VisitedRows
{
    u64* table = nullptr;
    i32* count = nullptr;
    u32 capacity = 0;
    i32* status = nullptr;
};

/// The flat path's move: states[i] = succ[pick_row[i]] (in place), the goal flag and the label of the successor row.
struct Move
{
    u64 rows = 0;
    u32 row_words = 0;
    u64* states = nullptr;         // [rows, row_words]
    const i64* pick_row = nullptr;  // [rows]
    const u64* succ = nullptr;     // [M, row_words]
    const u8* succ_goal = nullptr;  // [M]
    const i32* succ_schema = nullptr;   // [M] (may be null without label outputs)
    const i32* succ_binding = nullptr;  // [M, flat_width]
    u32 flat_width = 0;
    u8* goal_flag = nullptr;  // [rows] out
    i32* schema = nullptr;    // [rows] out (null: not written)
    i32* binding = nullptr;   // [rows, label_width] out
    u32 label_width = 0;
};
cudaError_t launch_move(const Move& p, cudaStream_t s);

/// The instances of a batch over a task table and their initial rows, counts and caches, as the environment
/// kernels read them: row i is of instance inst[i] (inst null: instance 0). Per-instance arrays have one row per
/// instance, `init_row` [I, row_words], `init_count` [I], `init_cache` [I, cache_words], `init_view` [I, view_words],
/// `goal_pos` / `goal_neg` [I, words] (the instances' goals as masks, for per-env goals).
struct Instances
{
    u32 count = 1;                 // I
    i32* inst = nullptr;           // [rows] the batch's task ids (written by autoresets into next_task_ids)
    const rl::dev::TaskView* views = nullptr;  // [I] device views (goal tests of several instances; null: the kernel's t)
    const u64* init_row = nullptr;
    const u32* init_count = nullptr;
    const u32* init_cache = nullptr;
    u64 cache_words = 0;           // the count cache's words that an autoreset copies (not the row-order columns)
    const u64* init_view = nullptr;
    u64 view_words = 0;
    // axioms (the fast path): a views row ends in its state's derived words, words [derived_at, derived_at +
    // derived_words) of the row, which an autoreset copies from init_view too
    u64 derived_at = 0;
    u32 derived_words = 0;
    const u64* goal_pos = nullptr;
    const u64* goal_neg = nullptr;
    const u32* fluent_slots = nullptr;  // [I], bounds of per-env goal masks
    const u8* init_goal = nullptr;  // [I] whether the initial state passes the instance's goal test
    // the fast path: per instance its view words (an autoreset copies the instance's own view) and, without derived
    // goal literals, its goal as the words of its masks that are not zero (CSR: instance k's are [goal_off[k],
    // goal_off[k + 1]); word goal_word[j] must hold goal_wpos[j] and none of goal_wneg[j]) and whether it is statically
    // false; the goal test is then this mask test (goal_off null: goal_holds of the instance)
    const u64* inst_view_words = nullptr;  // [I]
    const u32* goal_off = nullptr;         // [I + 1]
    const u32* goal_word = nullptr;
    const u64* goal_wpos = nullptr;
    const u64* goal_wneg = nullptr;
    const u8* goal_never = nullptr;  // [I]
    // with visited tables: per instance the key of its initial state, and the numeric words its state hashes cover
    // (the instance's own; null: none)
    const u64* init_hash = nullptr;      // [I]
    const u32* numeric_words = nullptr;  // [I]
    const u32* max_steps = nullptr;      // [I] the step limits of the instances' episodes (0: none; null: none has one)
    // with a bank of starts (starts = B > 0, rl/starts.hpp): an autoreset or reset begins from an entry k of the bank.
    // The arrays of the initial rows above, init_hash and goal_pos / goal_neg then have a row per entry, the entry's
    // instance is start_inst[k] (the other per-instance arrays stay per instance), and the row's entry and length are
    // written to start_ids and start_length
    u32 starts = 0;
    const i32* start_inst = nullptr;   // [B]
    const i32* bank_length = nullptr;  // [B]
    i32* start_ids = nullptr;          // [rows] (required with a bank)
    i32* start_length = nullptr;       // [rows]
};

/// The distribution of the instances of autoresets and sampling resets (rl/sampling.hpp, rl::rng::instance_draw) and
/// the rows' reset counters (rl::EnvBatch::reset_counts): a row's next sampled instance is the draw of (its key, its
/// env id, its counter).
struct Sampling
{
    u32* reset_counts = nullptr;      // [rows], advanced by every reset and autoreset of the row (null: no counting)
    u32 instances = 0;                // 0: no sampling (with a bank of starts: its entries)
    const u32* thresholds = nullptr;  // [instances] (device)
    u64 seed = 0;
    const u64* seed_dev = nullptr;  // the key in device memory instead of `seed` (captured steps follow set_seed)
    const u64* seeds = nullptr;     // [rows] per-row keys (null: the key)
    u64 first_env = 0;
    const u32* env_ids = nullptr;   // [rows] per-row env ids (null: first_env + row)
};

/// The end of a step: goal test (or given flags, or per-env goal masks), dead ends, rewards, termination, truncation,
/// step counters, the episodes' records, final states, the labels of non-moves, counts, the visited tables (the
/// reached state's membership and insert, unless the row's episode is over without autoreset), and the autoreset (the
/// initial row of the row's instance, or of next_task_ids[i], and, on the fast path, its cache; its visited table then
/// holds the initial state only).
struct Finish
{
    u64 rows = 0;
    u32 words = 0;      // atom words per row
    u32 row_words = 0;  // words + numeric words
    u64* states = nullptr;
    i32* steps = nullptr;
    const u8* status = nullptr;
    // successor counts of the reached states: the fast path's cache (sums over the schemas) or CSR offsets
    const u32* counts = nullptr;  // [rows, count_stride]
    u32 num_schemas = 0;
    u64 count_stride = 0;  // 0: num_schemas
    const i32* offsets = nullptr;
    // goal flags of the reached states: per-env goal masks (goal_pos / goal_neg, rl::EnvBatch), else given (flat
    // path), else the instance's goal masks (Instances::goal_off), else goal_holds of the row's instance over its
    // derived words (derived [rows, derived_words]; null: none, for goals without derived literals)
    const u8* goal_flag = nullptr;
    const u64* derived = nullptr;
    u32 derived_words = 0;
    u64* goal_pos = nullptr;  // [rows, words]
    u64* goal_neg = nullptr;
    f32 step_reward = 0, goal_reward = 0, dead_end_reward = 0;
    u32 autoreset = 0;
    u32 dead_end = 1;           // 1: a non-goal state without successors (and a stuck one) is a dead end; 0: none
    u32 dead_end_terminal = 1;  // a dead end terminates
    Instances in;
    const i32* next_task_ids = nullptr;  // [rows]: instance (bank entry) an autoresetting row restarts in (null: own)
    Sampling sampling;                   // without a next task id: the row's next sampled instance (with a sampler)
    u32* error = nullptr;                // bit 4 (16): per-env goals outside the instance's fluent slots;
                                         // value 4: a task id outside the table or a start id outside the bank (a next
                                         // id of any row, used or not; an autoresetting row keeps its own; the row's
                                         // own: instance or entry 0)
    u32* order_bad = nullptr;            // reset to 0 for the next step (Select sets it)
    // outputs (null: not written)
    f32* reward = nullptr;
    u8* terminated = nullptr;
    u8* truncated = nullptr;
    u8* goal = nullptr;
    u8* invalid = nullptr;
    i32* count = nullptr;
    u64* final_states = nullptr;
    u8* outcome = nullptr;          // rl::Outcome; this and the next three: the episode before the autoreset
    i32* final_task_ids = nullptr;
    i32* final_steps = nullptr;
    f32* final_return = nullptr;
    f32* final_cost = nullptr;
    i32* final_start_ids = nullptr;     // with a bank: the entry and length the episode began with
    i32* final_start_length = nullptr;
    f32* cost = nullptr;            // the cost of the row's move (0: none)
    // the running episode's record [rows] (rl::EnvBatch: required as there)
    f32* episode_return = nullptr;
    f32* episode_cost = nullptr;
    u8* episode_over = nullptr;
    // where the costs come from (read with cost, final_cost or episode_cost only): given, or the cost program of the
    // row's instance at the label of its move (each row that moved has one; other rows' labels are not read)
    const f32* move_cost = nullptr;             // [rows]
    const costs::Program* programs = nullptr;   // [domains] (device)
    const u32* domain_of = nullptr;             // [instances] (null: one domain, whose ids are the instances')
    const u32* local_of = nullptr;
    const i32* move_schema = nullptr;           // [rows]
    const i32* move_binding = nullptr;          // [rows, move_width]
    u32 move_width = 0;
    u8* at_goal = nullptr;   // [rows]: whether the state after the step (and the autoreset) is a goal
    i32* schema = nullptr;   // written for non-moves only (-1)
    i32* binding = nullptr;  // idem
    u32 label_width = 0;
    // on the fast path, the rows' cache (an autoreset copies its instance's initial cache)
    u32* cache_counts = nullptr;
    u64* views = nullptr;
    VisitedRows visited;          // capacity 0: no tracking (revisited, if given, is written 0)
    u8* revisited = nullptr;      // [rows] out: the reached state was in the row's table before the step
    // scratch [2 rows + 2] for the autoresets of wide visited tables (capacity >= k_wide_visited), zero before the first
    // step (the restart kernel leaves its two counters zero): the finish lists the restarting rows and a kernel over the
    // whole grid rewrites their tables; null: each block restarts its rows' tables
    u64* restarts = nullptr;
};
/// Visited tables of at least this many words restart in a kernel of their own after an autoreset (see
/// Finish::restarts): the stores of the few blocks that hold the restarting rows cannot use the memory bandwidth. The
/// kernel runs on every step with autoreset, also when no row restarts; below this capacity the blocks' own stores
/// cost less than that launch.
inline constexpr u32 k_wide_visited = 8192;
cudaError_t launch_finish(const rl::dev::TaskView& t, const Finish& p, cudaStream_t s);
cudaError_t launch_goal(const rl::dev::TaskView& t, const Finish& p, u8* goal, cudaStream_t s);

/// Resets rows with mask[i] != 0 (all without a mask) to the initial state of their instance: the initial row, step 0,
/// an empty episode record, the initial count and cache, (unless keep_goals) the instance's goal masks, whether the
/// row is at a goal (its goal masks' test with per-env goals, else the instance's init_goal) and a visited table
/// holding the initial state.
/// With `sample` a row's instance is first its next sampled one (in.inst written); with reset counters every reset
/// row's counter advances.
struct Reset
{
    u64 rows = 0;
    u32 words = 0;
    u32 row_words = 0;
    u64* states = nullptr;
    i32* steps = nullptr;
    f32* episode_return = nullptr;  // [rows] (null: not written)
    f32* episode_cost = nullptr;    // [rows] (null: not written)
    u8* episode_over = nullptr;     // [rows] (null: not written)
    const u8* mask = nullptr;
    i32* count = nullptr;
    Instances in;
    u32* cache_counts = nullptr;
    u64 count_stride = 0;
    u64* views = nullptr;
    u64* goal_pos = nullptr;  // [rows, words] (null: no per-env goals)
    u64* goal_neg = nullptr;
    u32 keep_goals = 0;
    u8* at_goal = nullptr;  // [rows] (null: not written)
    u32* error = nullptr;  // value 4: a task or start id outside the table or bank (the row is reset into 0)
    VisitedRows visited;
    Sampling sampling;
    u32 sample = 0;
};
cudaError_t launch_reset(const Reset& p, cudaStream_t s);

/// Writes starts into a device bank (rl::HostEnv::write_starts): entry k where valid[k] and mask[k] (each null: all)
/// takes its instance, its state's and goals' words (its instance's words; zeros elsewhere), its length (null: 0) and
/// the state's hash (State::hash). An entry with a task id outside the instances (error value 4) or a state or goal
/// with slots its instance does not have (value 16) stays as it is.
struct WriteStarts
{
    u64 entries = 0;
    u32 words = 0, row_words = 0;  // the bank's atom words and row words
    u32 from_words = 0;            // atom words of the given rows (>= words)
    const u64* states = nullptr;   // [entries, from_words + row_words - words]
    const i32* task_ids = nullptr;
    const u64* goal_pos = nullptr;  // [entries, from_words]
    const u64* goal_neg = nullptr;
    const i32* length = nullptr;
    const u8* valid = nullptr;
    const u8* mask = nullptr;
    u32 instances = 0;
    const u32* fluent_slots = nullptr;   // [instances]
    const u32* numeric_words = nullptr;  // [instances] (null: none)
    u64* bank_states = nullptr;          // [entries, row_words]
    i32* bank_inst = nullptr;
    u64* bank_goal_pos = nullptr;  // [entries, words]
    u64* bank_goal_neg = nullptr;
    i32* bank_length = nullptr;
    u64* bank_hash = nullptr;
    u32* error = nullptr;
};
cudaError_t launch_write_starts(const WriteStarts& p, cudaStream_t s);

/// rl::HostEnv::clear_visited: the visited tables of the rows with mask[i] != 0 (all without a mask) are cleared and
/// hold the row's current state only (its key: the row's atom words and its instance's numeric words); the overflow
/// status is kept. A task id outside the instances hashes as instance 0 and sets error value 4.
struct ClearVisited
{
    u64 rows = 0;
    u32 words = 0;
    u32 row_words = 0;
    const u64* states = nullptr;
    const u8* mask = nullptr;
    const i32* inst = nullptr;           // [rows] task ids (null: instance 0)
    u32 instances = 1;
    const u32* numeric_words = nullptr;  // [instances] (null: none)
    VisitedRows visited;
    u32* error = nullptr;
};
cudaError_t launch_clear_visited(const ClearVisited& p, cudaStream_t s);

/// count[i] = the sum of counts[i, :num_schemas] (the fast path's cache, rows `stride` words apart; 0: num_schemas), or
/// offsets[i + 1] - offsets[i] when counts is null.
cudaError_t launch_row_counts(const u32* counts, u32 num_schemas, u64 stride, const i32* offsets, u64 rows, i32* count,
                              cudaStream_t s);

/// dst[r * dst_stride + w] = src[r * src_stride + w] for rows r < rows and words w < words: a strided copy as a kernel
/// node, whose pointers a captured graph's update may change (a 2D memcpy node's may not).
cudaError_t launch_copy_words(u64* dst, u64 dst_stride, const u64* src, u64 src_stride, u32 words, u64 rows,
                              cudaStream_t s);

/// The distribution of the weights [n] (device; doubles when f64, else floats) into thresholds [n] (device): the table
/// of rl::instance_thresholds (rl/sampling.hpp). A negative or non-finite weight, or weights that are all zero, leave
/// `thresholds` as it is and set value 32 of `error`. `scratch`: device memory of instance_thresholds_scratch(n) bytes,
/// aligned to 256.
u64 instance_thresholds_scratch(u32 n);
cudaError_t launch_instance_thresholds(const void* weights, bool f64, u32 n, u32* thresholds, void* scratch,
                                       u64 scratch_bytes, u32* error, cudaStream_t s);

/// rl::restore_rows of `rows` rows on the device: row i of a column's `dst` takes row index[i] of its `src` (null: row
/// i) where mask[i] != 0 (null: everywhere).
struct Restore
{
    u64 rows = 0;
    u64 source_rows = 0;
    const i64* index = nullptr;  // [rows] an index outside [0, source_rows) in a selected row copies nothing
    const u8* mask = nullptr;    // [rows]
    u32* error = nullptr;        // value 64: such an index
};
/// The most columns of one launch_restore_narrow.
inline constexpr u32 k_restore_columns = 64;
/// The `n` columns of 1, 4 or 8 bytes a row in one launch, which sets `error`.
cudaError_t launch_restore_narrow(const rl::RestoreColumn* columns, u32 n, const Restore& p, cudaStream_t s);
/// A column of any width, which leaves `error` alone.
cudaError_t launch_restore_wide(const rl::RestoreColumn& column, const Restore& p, cudaStream_t s);

/// *dst = value, stream-ordered (the value is the launch's parameter: a later host change does not reach it).
cudaError_t launch_store(u64* dst, u64 value, cudaStream_t s);

/// The rollout inputs of every environment after its step (rl::Inputs; rl::inputs_row by a warp per environment).
cudaError_t launch_inputs(const rl::Inputs& p, cudaStream_t s);

/// The outcomes of the actions of probabilistic tasks (rl::TaskTable::num_outcomes, outcome_schemas,
/// outcome_thresholds), per domain: the actions of a domain are its first actions[d] schemas, and the outcomes of
/// action a are the entries [begin[d * (stride + 1) + a], begin[d * (stride + 1) + a + 1]) of row d of `schema` and
/// `threshold` (rows `stride` apart). A deterministic domain among them has one outcome per schema, the schema itself.
struct Outcomes
{
    const i32* inst = nullptr;       // [rows] task ids (null: instance 0; an id outside the instances reads as 0)
    u32 instances = 1;
    const u32* domain_of = nullptr;  // [instances] (null: one domain)
    u32 stride = 0;
    const u32* actions = nullptr;    // [domains]
    const u32* begin = nullptr;      // [domains, stride + 1]
    const u32* schema = nullptr;     // [domains, stride]
    const u64* threshold = nullptr;  // [domains, stride]
};

/// The RNG stream of the rows' outcome draws (rl::rng::outcome_draw): the key and env id of Select, and the draw
/// counter of the step, draws[i] - advanced (1: the step's select has advanced it already).
struct Draws
{
    u64 rows = 0;
    u64 seed = 0;
    const u64* seed_dev = nullptr;
    const u64* seeds = nullptr;
    const u32* env_ids = nullptr;
    u64 first_env = 0;
    const u64* draws = nullptr;
    u32 advanced = 0;
};

/// After launch_select over the count cache: where pick_schema[i] is an action (not ~0), draws its outcome and replaces
/// pick_schema[i] by the outcome's schema (the rank stays: the outcomes' successors are in the same order). out_schema
/// [rows] (null: none) gets the action and drawn [rows] (null: none) the outcome's index, both -1 without a move.
cudaError_t launch_outcome_picks(const Outcomes& o, const Draws& d, u32* pick_schema, i32* out_schema, i32* drawn,
                                 cudaStream_t s);

/// counts[i] = the successors of row i of a flat expansion under actions: the rows [offsets[i], offsets[i + 1]), in
/// schema order, whose schema is below the number of actions of the row's domain.
cudaError_t launch_action_counts(const Outcomes& o, const i32* offsets, const i32* schema, u64 rows, u32* counts,
                                 cudaStream_t s);

/// The general path's choice over a flat expansion of all outcomes: rank[i] is the action's index among the row's
/// successors under actions (launch_select over launch_action_counts). pick_row[i] becomes the row of the drawn
/// outcome of that action (-1 where status[i] is not k_ok); out_schema and drawn as launch_outcome_picks.
cudaError_t launch_outcome_rows(const Outcomes& o, const Draws& d, const i32* offsets, const i32* schema,
                                const u8* status, const u32* rank, i64* pick_row, i32* out_schema, i32* drawn,
                                cudaStream_t s);

/// Before the label step (d.advanced 0): applied[i] is the schema of the drawn outcome where schema[i] is an action,
/// else -1 (a label of another schema is invalid); drawn[i] (null: none) is the outcome's index.
cudaError_t launch_label_outcomes(const Outcomes& o, const Draws& d, const i32* schema, i32* applied, i32* drawn,
                                  cudaStream_t s);

/// After the label step: out_schema[i] (null: none) = schema[i] where status[i] is k_ok, and drawn[i] (null: none) is
/// -1 where it is not.
cudaError_t launch_label_actions(const u8* status, const i32* schema, i32* out_schema, i32* drawn, u64 rows,
                                 cudaStream_t s);

/// drawn[i] of the steps of deterministic tasks: 0 where status[i] is k_ok, else -1.
cudaError_t launch_drawn(const u8* status, i32* drawn, u64 rows, cudaStream_t s);

/// The Philox-4x32-10 block of each counter (tests: cuRAND and the host agree with rl/rng.hpp).
cudaError_t launch_philox(const u32* counters, const u32* keys, u64 n, u32* out, cudaStream_t s);

/// The random policy's next choices without stepping (TorchRL's rand_action): out[i] = rl::rng::successor_index(
/// seed, first_env + i, draws[i], c) with c = count[i], limited to max_actions (~u32{0}: no limit); 0 where c is 0 (the key
/// is *seed_dev where given). The environment's own random step at the same draw counter takes the same successor
/// (when count <= max_actions).
cudaError_t launch_random_actions(const u64* draws, const i32* count, u64 rows, u64 seed, const u64* seed_dev,
                                  u64 first_env, u32 max_actions, i64* out, cudaStream_t s);
}  // namespace mymyr::cuda::envk
