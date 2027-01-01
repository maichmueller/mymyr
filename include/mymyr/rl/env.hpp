#pragma once
// Batched planning environments: N environments over a TaskSuite (rl/task_suite.hpp; a TaskTable is the suite of
// its one domain), stepped in lockstep. This is the host implementation, the reference of the device step
// (cuda/env.hpp), the CPU backend of mymyr.rl.torch and the step of the CPU pool (rl/pool.hpp).
//
// An environment's state is a row of state words, its instance (task_ids: a global index into the suite; a Task
// is a table of one), its episode step counter, its RNG draw counter and, optionally, its goal as masks (goal_pos /
// goal_neg); every array is caller-owned (EnvBatch, StepOutputs). One step of environment i of instance t:
//   1. choose: a caller-given index into the canonical successor order of s (schema, then binding; the action
//      representation is "successor slots"), or, without actions, a uniform index from the counter-
//      based RNG (rl/rng.hpp: seed, env id = first_env + i, the draw counter, purpose k_successor; per-row seeds and
//      env ids replace the config's seed and first_env + i where the batch has them, e.g. the JAX env's keys). The
//      draw counter advances by one in every step, used or not. In Label mode the caller supplies a schema and
//      binding directly; the random policy is unavailable;
//   2. move to that successor s' (rows byte-equal to rl::expand's; the label (schema, binding) is reported, with
//      the schema ids of t's domain and instance t's object ids);
//   3. goal: s' is a goal state by instance t's goal test (derived literals included) or, when the batch carries goal
//      masks, by the mask test (s' & goal_pos) == goal_pos and (s' & goal_neg) == 0;
//   4. dead end (EnvConfig::dead_end): under DeadEnd::NoSuccessors a non-goal s' without successors is a dead end, and
//      so is a state without successors that cannot move (stuck: s' = s); under DeadEnd::None nothing is;
// Probabilistic tasks (TaskTable::probabilistic()): the actions of 1 and 2 are the task's actions, and the successors,
// counts and labels are about them. A move draws the outcome of the chosen action from the row's RNG stream (the draw
// counter of 1, purpose k_outcome; rng::outcome_draw with the table's thresholds) and s' is that outcome's successor
// (StepOutputs::drawn). The draw does not depend on the action: two actions tried from one saved row in one
// environment see the same random number (the draw belongs to (seed, env id, counter): other environments that take the
// row draw their own). Every rule below is about the reached state, and the step needs the draw counters, with actions too.
//   5. rewards and termination: reward = step_reward, plus goal_reward at a goal, plus dead_end_reward
//      at a dead end; terminated = goal, or dead end when dead_end_terminal; truncated = not terminated and
//      the episode's step count reaches the limit of instance t (EnvConfig::max_steps);
//   6. the episode's record: episode_return adds the reward (in float32, in step order), and the outputs outcome,
//      final_task_ids, final_steps and final_return describe the episode up to and including this step, before an
//      autoreset. outcome is nonzero in the one step that ends the episode. Without autoreset the episode is then over
//      (episode_over) until the row is reset: later steps report outcome 0 and leave episode_return as it is, while
//      states, steps, reward, terminated and truncated go on as the rules above say. With EnvConfig::costs the step has
//      a cost, too (rl/step_costs.hpp; 0 for a row that does not move), which episode_cost adds up and final_cost
//      reports likewise;
//   7. count: the successors of s' in Index mode; in Label mode 0/1 (whether an applicable action exists);
//   8. autoreset (SAME_STEP): a terminated or truncated environment restarts in the same
//      step from the initial state of next_task_ids[i] when the step is given next_task_ids (the caller's curriculum;
//      over a suite the next instance may be of another domain), else of its next sampled instance when the config
//      or the batch has a distribution of the instances (instance_thresholds) and the batch reset counters, else of
//      its own instance; the row's task id and goal masks follow the new instance. With reset counters every autoreset
//      advances its row's counter, sampled or not. final_states keeps s' (the bootstrap state), count is the initial
//      state's, steps and episode_return start at 0. Without autoreset the caller resets finished environments with
//      reset(mask) (TorchRL's convention).
// Starts: with a bank (EnvConfig::starts, rl/starts.hpp) a reset and an autoreset begin from an entry of the bank, its
// start state and goal, instead of the initial state of an instance. Where the rules above name instances to draw or to
// give (instance_thresholds, next_task_ids), they name the bank's entries then; a row keeps its entry's number and
// length (EnvBatch::start_ids, start_length) until its next reset, and the step reports those of the episode
// (final_start_ids, final_start_length). Each row needs goal masks: every entry has its own goal.
// Special cases: goals and terminal dead ends are absorbing until reset: no move, reward zero and no step-counter
// advance; draw counters still advance. Whether the current state is a goal (the start of an absorbing step) is the
// batch's at_goal flag where it has one: reset, step and refresh keep it (a reset into a goal state, a relabelled goal
// mask that already holds), so a step reads it instead of testing the state again. With goal masks the goal test is
// the masks' test throughout (resets included). An index outside [0, count) or an inapplicable label in a
// nonterminal state with applicable actions does not move
// (s' = s, reward step_reward, not a goal, not a dead end; flagged in `invalid`); a stuck environment does not move
// either.
//
// Rows are `words` atom words wide (at least the suite's words(), so a reset into any instance fits), plus the suite's
// numeric words ([bits | slots]; the numeric encoding follows each instance's storage mode). A step reads and writes
// the row's own instance's words only (TaskSuite::instance(t).words): the words past them are padding, never read,
// and zero once a reset has written the row. Per-env goal masks must be zero past the instance's fluent slots,
// including unused bits of its last word and padding words; host calls reject invalid masks. Every step of a row is a
// function of that row's state, action and RNG stream alone, so results do not depend on the batch composition, the
// batch split or the thread count.

#include "mymyr/core/thread_pool.hpp"
#include "mymyr/core/types.hpp"
#include "mymyr/rl/expand.hpp"
#include "mymyr/rl/outcome.hpp"
#include "mymyr/rl/restore.hpp"
#include "mymyr/rl/sampling.hpp"
#include "mymyr/rl/starts.hpp"
#include "mymyr/rl/task_suite.hpp"
#include "mymyr/rl/task_table.hpp"

#include <algorithm>
#include <memory>
#include <span>
#include <utility>
#include <vector>

namespace mymyr::rl
{
class StepCosts;

/// What makes a state a dead end.
enum class DeadEnd : u8
{
    NoSuccessors,  // a non-goal state without successors (and a stuck state)
    None,          // nothing: such states are not terminal and get no dead-end reward; episodes end by truncation
};

/// How a caller identifies the action to apply.
enum class ActionSpace : u8
{
    Index,  // an index into the successor order; count is the number of successors
    Label,  // a schema and binding; count is 0/1 (whether an applicable action exists)
};

struct EnvConfig
{
    ActionSpace actions = ActionSpace::Index;
    u64 seed = 0;              // key of the successor draws (rl/rng.hpp)
    /// Truncation after this many steps of an episode: one limit for every instance, or one per instance of the suite
    /// (empty, or a limit of 0: never).
    std::vector<u32> max_steps = {};
    f32 step_reward = 0.0f;
    f32 goal_reward = 1.0f;
    f32 dead_end_reward = 0.0f;  // added when the step reaches (or is stuck in) a dead end
    DeadEnd dead_end = DeadEnd::NoSuccessors;
    bool dead_end_terminal = true;  // a dead end terminates the episode
    bool autoreset = true;     // SAME_STEP autoreset; false: the caller resets finished environments
    bool canonical_order = true;   // the order successor indices refer to
    bool witness_pruning = false;  // off: every applicable ground action is a successor
    /// The distribution of the instances that autoresets and sampling resets draw for batches with reset counters
    /// (EnvBatch::reset_counts): a table of rl/sampling.hpp over the suite's instances (instance_thresholds(weights),
    /// uniform_thresholds(instances)). Empty: no sampling.
    std::vector<u32> instance_thresholds = {};
    /// Steps have costs (StepOutputs::cost, final_cost, EnvBatch::episode_cost): the task's action costs, 1 without
    /// (rl/step_costs.hpp). The reward does not include them. The environments' constructors throw
    /// std::invalid_argument for a task whose steps have no cost of their own.
    bool costs = false;
    /// A bank of this many starts (rl/starts.hpp) that resets and autoresets begin from; instance_thresholds is then a
    /// distribution over its entries. The bank begins with the instances' own problems (entry b: the initial state and
    /// goal of instance b modulo the number of instances) and set_starts() replaces entries. 0: none, the instances'
    /// initial states.
    u32 starts = 0;

    /// The step limit of an instance's episodes (0: none).
    [[nodiscard]] u32 limit(u32 instance) const noexcept
    {
        return max_steps.empty() ? 0 : max_steps[max_steps.size() == 1 ? 0 : instance];
    }
    /// The largest step limit (0: none has one).
    [[nodiscard]] u32 largest_limit() const noexcept
    {
        return max_steps.empty() ? 0 : *std::max_element(max_steps.begin(), max_steps.end());
    }
};

/// The per-environment state: caller-owned arrays of `rows` environments. A null array is not read or written, except
/// `states`, which is required.
struct EnvBatch
{
    u64* states = nullptr;  // [rows, words + numeric_words], contiguous
    u64 rows = 0;
    u32 words = 0;          // atom words per row (>= TaskSuite::words())
    u32 numeric_words = 0;  // TaskSuite::numeric_words()
    i32* task_ids = nullptr;  // [rows] the (global) instance of each row (required over several instances)
    u64* goal_pos = nullptr;  // [rows, words] per-env goal masks (null: the instances' goal tests); both or neither
    u64* goal_neg = nullptr;  // [rows, words]
    i32* steps = nullptr;   // [rows] steps of the current episode
    u64* draws = nullptr;   // [rows] RNG draw counters (required without actions)
    u64 first_env = 0;      // the RNG stream (env id) of row 0
    // the device fast path's per-environment cache (cuda/env.hpp): the count cache (successor counts per schema,
    // recorded canonical keys and, for tables of several instances, the instance-grouped row order) and the matcher
    // views of the current states; unused by the host
    u32* counts = nullptr;  // [rows, cache_schemas]
    u64* views = nullptr;   // [rows, cache_view_words]
    // per-row RNG streams (e.g. the JAX env's keys and env ids)
    const u64* seeds = nullptr;    // [rows] per-row RNG keys (null: EnvConfig::seed)
    const u32* env_ids = nullptr;  // [rows] per-row env ids (null: first_env + row)
    /// [rows] the instance sampler's per-row counters (rl/sampling.hpp): a row's next sampled instance is the draw of
    /// (its sampling key, its env id, reset_counts[row]); every reset and autoreset of the row advances it (mod 2^32),
    /// sampled or given. null: no counting and no sampling.
    u32* reset_counts = nullptr;
    const u64* sampling_seeds = nullptr;  // [rows] per-row sampling keys (null: EnvConfig::seed)
    const u32* instance_thresholds = nullptr;  // [instances or bank entries] the distribution (null: the config's)
    /// [rows] whether each row's state is a goal (by its goal masks, else its instance's goal test): written by reset,
    /// step and refresh, read by step instead of testing the state (null: the host env tests it; the device env
    /// requires it). Writing states or goal masks directly needs refresh().
    u8* at_goal = nullptr;

    // with a bank of starts (EnvConfig::starts): the entry each row's episode began from and its length, written by
    // reset and autoreset (required)
    i32* start_ids = nullptr;     // [rows]
    i32* start_length = nullptr;  // [rows]
    // the bank that resets and autoresets read in place of the environment's own (entries 0: its own), as
    // write_starts() filled it: EnvConfig::starts entries of the suite's widths, host memory for the host env and
    // device memory for the device env
    BankView bank;

    u64* visited = nullptr;       // [rows, visited_capacity]; null with tracking disabled
    i32* visited_count = nullptr;  // [rows]; capacity denotes overflow
    u32 visited_capacity = 0;      // 0: disabled; otherwise a power of two in [2, 2^20]
    i32* visited_status = nullptr;  // [rows]; sticky bit 0: the row's table overflowed

    /// The running episode's record, zeroed by reset and autoreset and updated by step. refresh and clear_visited leave
    /// it alone: who starts an episode by writing states zeroes steps and these too.
    f32* episode_return = nullptr;  // [rows] the sum of the episode's rewards (required for StepOutputs::final_return)
    f32* episode_cost = nullptr;    // [rows] the sum of its costs (EnvConfig::costs; required for final_cost)
    u8* episode_over = nullptr;     // [rows] the episode has ended and the row was not reset (required without
                                    // autoreset; with autoreset a step does not read it)

    [[nodiscard]] u32 row_words() const noexcept { return words + numeric_words; }
    [[nodiscard]] bool goals() const noexcept { return goal_pos != nullptr; }
    [[nodiscard]] u32 instance(u64 row) const noexcept { return task_ids ? static_cast<u32>(task_ids[row]) : 0; }
};

/// Outputs of step(): caller-owned arrays of `rows` entries; null arrays are not written.
struct StepOutputs
{
    f32* reward = nullptr;      // [rows]
    u8* terminated = nullptr;   // [rows]: goal reached, or a dead end (dead_end_terminal)
    u8* truncated = nullptr;    // [rows]: max_steps reached (not terminated)
    i32* count = nullptr;       // [rows]: successor count (Label: 0/1) after the step and autoreset
    u64* final_states = nullptr;  // [rows, words + numeric_words]: the state the step reached (before the autoreset)
    i32* schema = nullptr;      // [rows]: the label of the step's action (-1: no move)
    i32* binding = nullptr;     // [rows, label_width]: its objects, -1 past the arity (and for no move)
    u32 label_width = 0;        // columns of `binding` (>= the suite's label_width() when set)
    u8* invalid = nullptr;      // [rows]: an out-of-range index or inapplicable label in a nonterminal, non-stuck row
    u8* goal = nullptr;         // [rows]: the reached state is a goal state
    u32 words = 0;  // atom words of a final_states row (0: the batch's; at least each stepped row's instance width)
    u8* revisited = nullptr;    // [rows]: reached hash was present before the step; false when tracking is off
    // the episode up to and including this step, before the autoreset (valid in every row)
    u8* outcome = nullptr;          // [rows]: how this step ended the episode (rl::Outcome; 0: it did not)
    i32* final_task_ids = nullptr;  // [rows]: the instance the step was taken in
    i32* final_steps = nullptr;     // [rows]: the episode's steps
    f32* final_return = nullptr;    // [rows]: the sum of the episode's rewards
    f32* final_cost = nullptr;      // [rows]: the sum of the episode's costs (EnvConfig::costs)
    f32* cost = nullptr;            // [rows]: the cost of the step's action (EnvConfig::costs; 0: no move)
    // [rows]: the index of the drawn outcome among those of the step's action (-1: no move; 0 in the rows of
    // deterministic instances)
    i32* drawn = nullptr;
    // with a bank of starts: the entry and length that the episode began with (EnvBatch::start_ids, start_length)
    i32* final_start_ids = nullptr;     // [rows]
    i32* final_start_length = nullptr;  // [rows]
};

/// The given actions of a step: [rows] indices into the canonical successor order, as int64 or int32 (at most one of
/// them; neither: the random policy).
struct Actions
{
    const i64* v64 = nullptr;
    const i32* v32 = nullptr;

    [[nodiscard]] bool given() const noexcept { return v64 || v32; }
    [[nodiscard]] i64 at(u64 row) const noexcept { return v64 ? v64[row] : v32[row]; }
};

/// Explicit action labels: schema [rows], binding [rows, stride], in each row's domain and instance.
/// stride is at least the suite's largest schema arity; padding past an action's arity is ignored.
struct Labels
{
    const i32* schema;
    const i32* binding;
    u32 stride;

    Labels(const i32* schema, const i32* binding, u32 stride) : schema(schema), binding(binding), stride(stride) {}
};

/// Throws std::invalid_argument when the configuration or the arrays' shapes do not fit the suite. Reads no array (the
/// arrays may be device memory): HostEnv checks the task ids itself (TaskSuite::check_task_ids).
void check_env(const TaskSuite& suite, const EnvBatch& b, const StepOutputs* out);
/// Throws std::invalid_argument when a step of the batch lacks an array that the configuration or an output needs: the
/// step counters, the episode's record, the costs. Reads no array.
void check_records(const EnvConfig& config, const EnvBatch& b, const StepOutputs& out);

/// Throws std::invalid_argument when a batch of an environment with a bank of starts lacks goal masks, start_ids or
/// start_length. Reads no array.
void check_bank_batch(const EnvBatch& b);
/// Throws std::invalid_argument when a bank of EnvBatch::bank or write_starts() is not one of the suite under the
/// configuration: a bank without EnvConfig::starts, another number of entries, other widths or a missing array (the
/// device env's caches are checked by the device env). A bank of 0 entries passes. Reads no array.
void check_bank(const TaskSuite& suite, const EnvConfig& config, const BankView& bank);
/// Throws std::invalid_argument when the arrays of `starts` cannot be written into a bank of `entries` starts of the
/// suite: another number of rows, too narrow rows or a missing array. Reads no array.
void check_starts(const TaskSuite& suite, const StartsView& starts, u64 entries);

/// Throws std::invalid_argument when rows cannot be copied between the columns' arrays: without an index the source has
/// `rows` rows, a source of no rows fills no rows, and the arrays do not overlap. No rows are always copied. Reads no
/// array.
void check_restore(std::span<const RestoreColumn> columns, u64 rows, u64 source_rows, bool indexed);
/// Row i of every column takes row index[i] of its source (null: row i) where mask[i] != 0 (null: everywhere). Throws
/// std::invalid_argument, and copies nothing, where check_restore() does and for an index of such a row outside
/// [0, source_rows).
void restore_rows(std::span<const RestoreColumn> columns, u64 rows, u64 source_rows, const i64* index, const u8* mask);

/// The host environment step (single-threaded, or split over a ThreadPool: the same results bit for bit).
class HostEnv
{
public:
    HostEnv(TaskSuitePtr suite, const EnvConfig& config);
    HostEnv(const TaskTablePtr& table, const EnvConfig& config) : HostEnv(TaskSuite::of(table), config) {}
    ~HostEnv();
    HostEnv(const HostEnv&) = delete;
    HostEnv& operator=(const HostEnv&) = delete;

    [[nodiscard]] const TaskSuitePtr& suite() const noexcept { return m_suite; }
    [[nodiscard]] const EnvConfig& config() const noexcept { return m_config; }
    void set_seed(u64 seed) noexcept { m_config.seed = seed; }
    /// Row width in atom words (TaskSuite::words()).
    [[nodiscard]] u32 words() const noexcept { return m_suite->words(); }
    [[nodiscard]] u32 numeric_words() const noexcept { return m_suite->numeric_words(); }
    /// Successors of an instance's initial state (Label mode: 0/1, whether an applicable action exists).
    [[nodiscard]] u32 initial_count(u32 instance) const { return m_init_count.at(instance); }
    /// Whether an instance's initial state passes its goal test.
    [[nodiscard]] bool initial_goal(u32 instance) const { return m_init_goal.at(instance) != 0; }

    /// Resets the rows with mask[i] != 0 (every row if mask is null) to the initial states of their instances
    /// (task_ids, which the caller sets first; with a bank of starts: to the starts start_ids, which the caller sets
    /// first, with their goals, instances and lengths): steps and the episode's record 0, goal masks (if the batch has
    /// them and keep_goals is false) the instances' goals, count (if set) the initial states' successor counts (Label:
    /// 0/1), at_goal (if set) their goal tests (kept goal masks included). Draw counters are kept (set_seed and the
    /// caller decide when streams restart).
    /// Reset clears each selected visited table and inserts its initial state. `sample`: the selected rows' task ids
    /// are first drawn from the config's sampler (it needs one and the batch's reset counters). With reset counters
    /// every selected row's counter advances.
    void reset(EnvBatch& b, const u8* mask = nullptr, i32* count = nullptr, bool keep_goals = false,
               bool sample = false) const;
    /// Clears the masked visited rows and inserts their current states; leaves the sticky overflow status alone.
    void clear_visited(EnvBatch& b, const u8* mask = nullptr) const;
    /// One step of every row (see the file comment); `action` [rows] indexes the canonical successor order (none: the
    /// random policy); `next_task_ids` [rows] (optional) names the instance an autoresetting row restarts in.
    void step(EnvBatch& b, const StepOutputs& out, Actions action = {}, const i32* next_task_ids = nullptr,
              ThreadPool* pool = nullptr);
    /// Label-mode step: applies each applicable label directly; an inapplicable label does not move and sets invalid.
    /// A goal or terminal dead end absorbs the step regardless of the label. No random policy is available.
    void step(EnvBatch& b, const StepOutputs& out, Labels labels, const i32* next_task_ids = nullptr,
              ThreadPool* pool = nullptr);

    /// Successors of rows (Label mode: 0/1, whether an applicable action exists).
    void count(const EnvBatch& b, i32* count, ThreadPool* pool = nullptr);
    /// The goal tests of the rows' states (goal[i] for i < b.rows); at_goal is not read.
    void goal(const EnvBatch& b, u8* goal) const;
    /// After the caller wrote states, task ids or goal masks: count (if set) and at_goal (if the batch has it).
    /// Keeps valid goals in the current instance's slot layout; throws std::invalid_argument for masks that set
    /// slots outside it. Changing an instance may therefore require writing new goals before refreshing.
    void refresh(EnvBatch& b, i32* count, ThreadPool* pool = nullptr);

    /// Scratch of one thread's row steps (grown as needed).
    struct Scratch
    {
        std::vector<u64> succ;
        std::vector<i32> schema, binding;
        std::vector<ObjectId> label;
        StateBuilder next;
    };
    /// One step of row `row` of b, its outputs at row `out_row` of `out` (the unit step() and the CPU pool run;
    /// the batch must have passed check_env and step()'s argument checks). `random` draws from the row's RNG stream,
    /// otherwise `action` is the given one (outside [0, count): invalid); an autoreset restarts in instance
    /// `next_instance` (< 0: the row's next sampled one with reset counters and a sampler, else its own). Thread-safe
    /// for distinct rows (each thread with its own scratch).
    void step_row(EnvBatch& b, u64 row, const StepOutputs& out, u64 out_row, i64 action, bool random,
                  i32 next_instance, Scratch& scratch) const;
    /// step_row in Label mode: `schema` and `binding` are the row's own label, the binding with at least the suite's
    /// largest schema arity entries (null when every schema is nullary).
    void step_row(EnvBatch& b, u64 row, const StepOutputs& out, u64 out_row, i32 schema, const i32* binding,
                  i32 next_instance, Scratch& scratch) const;
    /// Resets row `row` into `next`, an instance, or with a bank of starts an entry of it (steps and the episode's
    /// record 0, goal masks unless keep_goals, the task id; with a bank also start_ids and start_length); returns the
    /// new state's successor count (Label: 0/1). `dirty`: how many of the row's atom words (and goal mask words) may be
    /// nonzero, the words of the instance it held (the rest is zero padding); the reset writes max(dirty, the new
    /// instance's words).
    u32 reset_row(EnvBatch& b, u64 row, u32 next, bool keep_goals, u32 dirty) const;
    /// Successors of one row (Label: 0/1).
    [[nodiscard]] u32 count_row(const EnvBatch& b, u64 row) const;
    [[nodiscard]] bool goal_row(const EnvBatch& b, u64 row) const;
    /// goal_row of a row that reset_row just put into `instance` (or into a start of it): its goal masks' test (with
    /// masks), else the instance's initial_goal.
    [[nodiscard]] bool reset_goal(const EnvBatch& b, u64 row, u32 instance) const;
    /// The bank of starts that the batch's resets and autoresets begin from: EnvBatch::bank, else the env's own
    /// (entries 0: the env has none, EnvConfig::starts is 0).
    [[nodiscard]] BankView bank_of(const EnvBatch& b) const noexcept
    {
        if (!m_bank)
            return {};
        return b.bank.entries ? b.bank : std::as_const(*m_bank).view();
    }
    /// The env's own bank (null: EnvConfig::starts is 0).
    [[nodiscard]] const std::shared_ptr<StartBank>& bank() const noexcept { return m_bank; }
    /// Writes `starts` into `bank`, the env's own or a caller's of the same size and widths: entry b becomes starts'
    /// row b where starts.valid[b] != 0 and mask[b] != 0 (null: everywhere). The other entries keep what `bank` held,
    /// so a caller that makes a new bank from another one copies that one's arrays into it first. Throws
    /// std::invalid_argument, and writes nothing, for a bank that does not fit (check_bank), arrays that do not fit
    /// (check_starts) and for a written row whose task id is outside the suite or whose state or goal masks set fluent
    /// slots its instance does not have. Counts the successors of the new states (over `pool` where given).
    void write_starts(const BankOut& bank, const StartsView& starts, const u8* mask = nullptr,
                      ThreadPool* pool = nullptr) const;
    /// write_starts into the env's own bank (throws without one). Running episodes keep their states and goals.
    void set_starts(const StartsView& starts, const u8* mask = nullptr, ThreadPool* pool = nullptr);
    /// The entries of `bank` into `out` (rows: the bank's size; words past the suite's are zero).
    static void copy_starts(const BankView& bank, const StartsOut& out);

    /// The distribution of the weights [instances] (with a bank of starts: its entries; doubles, or floats without f64;
    /// rl::instance_thresholds) into `thresholds` of as many (null: the config's own, EnvConfig::instance_thresholds).
    /// Throws std::invalid_argument for weights that are negative, not finite or all zero; the distribution is then
    /// unchanged.
    void set_instance_weights(const void* weights, bool f64, u32* thresholds = nullptr);
    /// The distribution that the batch's resets and autoresets draw instances from (null: no sampling).
    [[nodiscard]] const u32* thresholds_of(const EnvBatch& b) const noexcept
    {
        return b.instance_thresholds                   ? b.instance_thresholds
               : m_config.instance_thresholds.empty() ? nullptr
                                                       : m_config.instance_thresholds.data();
    }
    /// The number of choices of the env's resets: the entries of a bank of starts, else the suite's instances (what the
    /// distributions of instance_thresholds range over).
    [[nodiscard]] u32 choices() const noexcept { return m_config.starts ? m_config.starts : m_suite->size(); }
    /// Row `row`'s next sampled instance, or start of a bank (the batch needs reset counters and a distribution).
    [[nodiscard]] i32 sample_row(const EnvBatch& b, u64 row) const noexcept
    {
        return rng::instance_draw(b.sampling_seeds ? b.sampling_seeds[row] : m_config.seed,
                                  b.env_ids ? u64{b.env_ids[row]} : b.first_env + row, b.reset_counts[row],
                                  choices(), thresholds_of(b));
    }

private:
    /// The label of one row's step.
    struct RowLabel
    {
        i32 schema;
        const i32* binding;
    };

    void check_step(const EnvBatch& b, const StepOutputs& out, Actions action, const i32* next_task_ids) const;
    void step_impl(EnvBatch& b, const StepOutputs& out, Actions action, const Labels* labels,
                   const i32* next_task_ids, ThreadPool* pool);
    void step_row_impl(EnvBatch& b, u64 row, const StepOutputs& out, u64 out_row, i64 action, bool random,
                       i32 next_instance, Scratch& scratch, const RowLabel* label) const;

    TaskSuitePtr m_suite;
    EnvConfig m_config;
    std::shared_ptr<StartBank> m_bank;  // EnvConfig::starts
    std::vector<u32> m_init_count;       // per instance
    std::vector<u8> m_init_goal;
    std::vector<u64> m_init_hash;        // per instance
    std::vector<const Task*> m_tasks;    // per instance: its task (the rows' lookup without the suite's indirections)
    // per instance: the schemas that are its actions are those below this; the table of a probabilistic one (else null)
    std::vector<u32> m_actions;
    std::vector<const TaskTable*> m_probabilistic;
    std::unique_ptr<const StepCosts> m_costs;  // EnvConfig::costs
    u32 m_label_width = 0;               // the suite's label width (0: every schema is nullary)
    std::vector<Scratch> m_scratch;      // per pool member
};
}  // namespace mymyr::rl
