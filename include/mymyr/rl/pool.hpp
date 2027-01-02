#pragma once
// CpuEnvPool: EnvPool-style asynchronous environments on the CPU.
//
//   rl::CpuEnvPool pool(table, config, /*num_envs=*/4096, {.threads = 32});
//   pool.reset(nullptr, 0, task_ids, nullptr, nullptr);         // every env into its instance
//   const u64 t = pool.send(env_ids, n, rl::Actions{actions});  // enqueue steps, return at once
//   rl::PoolBatch out = pool.recv();                            // the oldest send's results (blocks until done)
//
// The pool owns N environments over a TaskSuite or a TaskTable (states, task ids, step and draw counters, optional
// per-env goal masks) and worker threads that step them. A batch's rows are as wide as the widest instance among its
// envs (PoolOptions::words fixes the width), and a step reads and writes an env's own instance words only, so its
// cost follows the env's instance, not the suite's widest. A send enqueues a step of some environments (env ids, each at
// most once, none of them in flight); the workers step the queued sends' rows in send order; recv returns the results
// of whole sends in send order (or of one given ticket). An environment's step is rl::HostEnv::step_row, the host env's
// own row step: the same semantics, the same RNG streams (env id = PoolOptions::first_env + the env's index, draws from
// the config's seed), so a result depends only on the env's actions, never on the thread count, the batch composition
// or the order of sends.
//
// Instances: with a distribution (EnvConfig::instance_thresholds) every env starts in a sampled instance, and resets
// without task ids and autoresets without next_task_ids restart it in its next sampled one (rl/sampling.hpp: the draw
// of the config's seed, the env's index and its reset counter, which every reset and every autoresetting step
// advances): the draws of a torch BatchedEnv with the same seed and sampler. set_instance_weights replaces the
// distribution while environments run. Without one every env starts at instance 0 and keeps its instance unless told
// otherwise.
//
// With a bank of starts (EnvConfig::starts, per-env goals only) resets and autoresets begin from its entries, and every
// call and array that names or draws an instance above names or draws an entry instead; without a distribution every
// env starts at entry 0 and keeps its entry. set_starts replaces entries while environments run.
//
// Thread safety: every member function may be called from any number of threads at once (free-threaded Python calls
// them without holding a lock of its own). Sends from several threads are ordered by the pool's lock; each thread's
// recv(ticket) gets its own sends' results. A send's rows are cut into home ranges, one per worker (at least 128 rows
// each); a worker claims pieces of its own range, then of the others, through the ranges' atomic cursors (the lock is
// taken per send, never per piece), and a receiver waits on the send's own completion counter (std::atomic::wait).
// Batch arrays are not zeroed (PoolArray) and recycle() hands them back for later sends.

#include "mymyr/core/types.hpp"
#include "mymyr/rl/env.hpp"
#include "mymyr/rl/sampling.hpp"
#include "mymyr/rl/task_suite.hpp"
#include "mymyr/rl/task_table.hpp"

#include <functional>
#include <memory>
#include <new>
#include <span>
#include <type_traits>
#include <utility>
#include <vector>

namespace mymyr::rl
{
/// std::allocator, except that a value-initializing construct() (resize) default-initializes: the pool writes every
/// element of its results itself, so a batch's arrays are not zeroed first.
template<class T>
struct NoInitAllocator : std::allocator<T>
{
    using value_type = T;
    NoInitAllocator() noexcept = default;
    template<class U>
    NoInitAllocator(const NoInitAllocator<U>&) noexcept  // NOLINT: allocator conversion
    {
    }
    template<class U>
    void construct(U* p) noexcept(std::is_nothrow_default_constructible_v<U>)
    {
        ::new (static_cast<void*>(p)) U;
    }
    template<class U, class... A>
    void construct(U* p, A&&... a)
    {
        ::new (static_cast<void*>(p)) U(std::forward<A>(a)...);
    }
    template<class U>
    friend bool operator==(const NoInitAllocator&, const NoInitAllocator<U>&) noexcept
    {
        return true;
    }
};

/// The arrays of a PoolBatch.
template<class T>
using PoolArray = std::vector<T, NoInitAllocator<T>>;

struct PoolOptions
{
    u32 visited_capacity = 0;  // 0: disabled; power of two in [2, 2^20]
    u32 threads = 0;     // worker threads (0: the hardware's)
    bool goals = false;  // per-env goal masks
    /// Atom words of every batch's rows (at least the suite's words()); 0: each batch is as wide as the widest instance
    /// of its envs (after a reset: their new instances; after a step: their instances and those they autoreset into).
    u32 words = 0;
    /// The RNG stream (env id) of env 0: env e draws its successors and instances as env first_env + e (a pool that
    /// continues another's env ids; env ids in calls stay the pool's indices 0 .. N - 1).
    u64 first_env = 0;
};

/// The results of one or more sends (recv), or of a reset: arrays of B rows in the order of their env ids.
struct PoolBatch
{
    u64 rows = 0;
    u32 words = 0, numeric_words = 0, label_width = 0;  // words: PoolOptions::words, or the batch's widest instance's
    bool goals = false;  // per-env goal masks (goal_pos, goal_neg) are set
    bool costs = false;  // the steps have costs (EnvConfig::costs): episode_cost and a step's cost and final_cost are set
    bool step = false;   // step results (reward ... binding) are set: a send's, not a reset's
    PoolArray<u32> env_ids;       // [B]
    PoolArray<u64> states;        // [B, words + numeric_words]: the states after the step (and the autoreset)
    PoolArray<i32> task_ids;      // [B]: their instances
    PoolArray<i32> count;         // [B]: their successor counts
    PoolArray<i32> steps;         // [B]: the episodes' step counts
    PoolArray<f32> episode_return;  // [B]: the sums of the episodes' rewards
    PoolArray<f32> episode_cost;    // [B] with costs, else empty: the sums of their steps' costs
    PoolArray<u64> goal_pos, goal_neg;  // [B, words] with per-env goals, else empty
    PoolArray<f32> reward;         // [B]
    PoolArray<u8> terminated, truncated, invalid, goal, revisited;  // [B]; terminated and goal also report reset states
    PoolArray<u8> at_goal;         // [B]: the observed states are goals (after the step: the autoresets' states)
    PoolArray<u64> final_states;   // [B, words + numeric_words]: the reached states (before the autoreset)
    PoolArray<i32> schema;         // [B]: the actions' labels (-1: no move)
    PoolArray<i32> binding;        // [B, label_width]
    // the episodes up to and including the step, before the autoreset (StepOutputs' fields of these names)
    PoolArray<u8> outcome;                     // [B]
    PoolArray<i32> final_task_ids, final_steps;  // [B]
    PoolArray<f32> final_return;               // [B]
    PoolArray<f32> cost, final_cost;           // [B] with costs, else empty
    PoolArray<i32> drawn;                      // [B] over a probabilistic suite (StepOutputs::drawn), else empty
    // with a bank of starts, else empty: the entry each env's episode began from and its length, and (a step) those of
    // the episode up to and including it
    PoolArray<i32> start_ids, start_length;              // [B]
    PoolArray<i32> final_start_ids, final_start_length;  // [B]

    [[nodiscard]] u32 row_words() const noexcept { return words + numeric_words; }
};

/// The result of CpuEnvPool::step_path: B rows in the order of its env ids.
struct PoolPath
{
    /// The paths summed up, as a step batch: reward the discounted sum of the steps' rewards and cost the sum of their
    /// costs; terminated, truncated, goal, invalid, final_states (final only) and the episode records (outcome,
    /// final_task_ids, final_steps, final_return, final_cost) of the last step a row made. A row that made none reports
    /// false, outcome 0, its current state and its running episode's record. states and the other fields are not set.
    PoolBatch path;
    PoolArray<i32> steps;   // [B]: the steps each row made
    PoolBatch observation;  // the envs after their paths, as a reset returns them
};

/// The state of environments of a pool, column by column: caller-owned arrays of `rows` entries, which save() writes
/// and restore() reads. The rows are as wide as the suite's widest instance, whatever PoolOptions::words is. An array
/// of something the pool does not have (goals, costs, visited tables) is null.
struct PoolState
{
    u64 rows = 0;
    u64* states = nullptr;  // [rows, words + numeric_words]
    i32* task_ids = nullptr;
    i32* steps = nullptr;
    u64* draws = nullptr;
    u32* reset_counts = nullptr;
    u64* goal_pos = nullptr;  // [rows, words]
    u64* goal_neg = nullptr;
    u64* visited = nullptr;  // [rows, visited_capacity]
    i32* visited_count = nullptr;
    i32* visited_status = nullptr;
    f32* episode_return = nullptr;
    f32* episode_cost = nullptr;
    u8* episode_over = nullptr;
    i32* start_ids = nullptr;  // with a bank of starts
    i32* start_length = nullptr;
    // what follows from the others: restore() computes it where the array is null
    i32* count = nullptr;   // the successors of the state
    u8* at_goal = nullptr;  // whether it is a goal
};

class CpuEnvPool
{
public:
    CpuEnvPool(TaskSuitePtr suite, const EnvConfig& config, u32 num_envs, const PoolOptions& options = {});
    CpuEnvPool(const TaskTablePtr& table, const EnvConfig& config, u32 num_envs, const PoolOptions& options = {})
        : CpuEnvPool(TaskSuite::of(table), config, num_envs, options)
    {
    }
    ~CpuEnvPool();
    CpuEnvPool(const CpuEnvPool&) = delete;
    CpuEnvPool& operator=(const CpuEnvPool&) = delete;

    [[nodiscard]] const TaskSuitePtr& suite() const noexcept;
    /// The configuration the pool was made with; seed() and instance_thresholds() are what load() and
    /// set_instance_weights() made of its.
    [[nodiscard]] const EnvConfig& config() const noexcept;
    [[nodiscard]] u64 seed() const;
    [[nodiscard]] u32 num_envs() const noexcept;
    /// The env id of env 0 (PoolOptions::first_env).
    [[nodiscard]] u64 first_env() const noexcept;
    [[nodiscard]] u32 threads() const noexcept;
    [[nodiscard]] bool goals() const noexcept;
    /// PoolOptions::words (0: each batch has its own width, PoolBatch::words).
    [[nodiscard]] u32 words() const noexcept;
    [[nodiscard]] u32 numeric_words() const noexcept;
    [[nodiscard]] u32 label_width() const noexcept;
    [[nodiscard]] u32 visited_capacity() const noexcept;
    /// A copy of the envs' sticky overflow status (bit 0) [num_envs], safely readable while steps run; empty with
    /// tracking disabled.
    [[nodiscard]] std::vector<i32> visited_status() const;
    /// The distribution that resets and later sends draw instances from [instances] (rl/sampling.hpp), as
    /// set_instance_weights left it; null without sampling. Never written: a new distribution is a new table.
    [[nodiscard]] std::shared_ptr<const std::vector<u32>> instance_thresholds() const;
    /// The distribution of the weights [instances] (doubles, or floats without f64; rl::instance_thresholds) for the
    /// resets and sends after the call; a step in flight draws from the one it was sent with. Seed, reset counters and
    /// running episodes stay. Throws std::invalid_argument for weights that are negative, not finite or all zero, and
    /// for a pool without sampling (over one instance the weight is only checked).
    void set_instance_weights(const void* weights, bool f64);
    /// The bank of starts that resets and later sends begin from (EnvConfig::starts; null: none). Never written: a
    /// change makes a new bank.
    [[nodiscard]] std::shared_ptr<const StartBank> bank() const;
    /// Replaces entries of the bank (HostEnv::write_starts) for the resets and sends after the call; a step in flight
    /// reads the bank it was sent with, and no env has to be idle. Running episodes stay. Throws, and changes nothing,
    /// for a pool without a bank and for starts that do not fit (write_starts).
    void set_starts(const StartsView& starts, const u8* mask = nullptr);
    /// Clears selected idle environments and inserts their current states.
    void clear_visited(const u32* env_ids = nullptr, u64 n = 0);

    /// Gives envs env_ids [n] (null: every env) RNG keys of their own, seeds [n], for the successor and outcome draws
    /// of their steps (EnvBatch::seeds); the others keep theirs, the config's seed until they are given one. With
    /// `restart` their draw counters begin at 0 again. Instance draws go on with the config's seed. The keys stay
    /// through resets, restores and loads. Throws for an env with a step in flight.
    void set_env_seeds(const u32* env_ids, u64 n, const u64* seeds, bool restart);
    /// Gives envs env_ids [n] (null: every env) RNG streams (env ids) of their own, ids [n], in place of first_env + e,
    /// and starts their draw counters at 0 again. For the successor, outcome and instance draws of their steps; the
    /// others keep theirs. Throws for an env with a step in flight.
    void set_env_ids(const u32* env_ids, u64 n, const u32* ids);
    /// The RNG stream (env id) of env e: first_env + e unless set_env_ids gave it another.
    [[nodiscard]] u64 stream_of(u32 e) const noexcept;

    /// Resets envs `env_ids` [n] (null: every env, n ignored) into instances `task_ids` [n] (with a bank of starts:
    /// into its entries `task_ids`; null: sampled ones with a distribution, else their current ones) with goal masks
    /// `goal_pos` / `goal_neg` [n, goal_words] (null: their instances' goals; per-env goals only; bits past the
    /// instance's fluent slots must be zero); returns their observations. Draw counters are kept. Throws if one of them
    /// has a step in flight.
    PoolBatch reset(const u32* env_ids, u64 n, const i32* task_ids, const u64* goal_pos = nullptr,
                    const u64* goal_neg = nullptr, u32 goal_words = 0);
    /// Copies the state of every env into `out` (num_envs rows; every array of something the pool has). Throws if one
    /// has a step in flight.
    void save(const PoolState& out) const;
    /// Envs `env_ids` [n] (null: every env, n ignored) continue from rows `index` [n] of `from` (null: env e from row
    /// e) and return their observations, as reset does. `rng`: with their draw and reset counters, else each env keeps
    /// its own. The pool's seed, env ids and distribution of the instances stay. Throws, and changes nothing, for an
    /// env with a step in flight, a row outside `from`, a task id outside the suite, and states or goal masks with
    /// slots their instance does not have.
    PoolBatch restore(const PoolState& from, const u32* env_ids, u64 n, const i64* index, bool rng = true);
    /// restore() of every env from its own row, with the seed of the random streams and, unless `thresholds` is empty
    /// or the pool does not sample, the distribution that resets and later sends draw instances from
    /// (instance_thresholds()). `starts` (null: the bank stays) replaces the whole bank of starts (set_starts).
    PoolBatch load(const PoolState& from, u64 seed, std::span<const u32> thresholds,
                   const StartsView* starts = nullptr);
    /// Enqueues one step of envs `env_ids` [n] (null: every env): `actions` [n] (none: the random policy),
    /// `next_task_ids` [n] (optional: the instances autoresetting envs restart in; null: sampled ones with
    /// a distribution, else their own). Returns the send's ticket.
    /// Throws for an unknown or repeated env id, or one with a step in flight.
    u64 send(const u32* env_ids, u64 n, Actions actions, const i32* next_task_ids);
    /// send() of a pool in Label mode (EnvConfig::actions): env p of the call takes the label schema[p],
    /// binding[p * stride ...] in its domain and instance (read during the call). There is no random policy.
    u64 send(const u32* env_ids, u64 n, Labels labels, const i32* next_task_ids);
    /// The results of the oldest pending sends, in send order: at least `min_rows` rows (0: exactly one send),
    /// whole sends only. Blocks until they are done. Throws if fewer rows are pending, or rethrows a step's error.
    PoolBatch recv(u64 min_rows = 0);
    /// The results of the send with this ticket (blocks until done).
    PoolBatch recv_ticket(u64 ticket);
    /// send + recv_ticket.
    PoolBatch step(const u32* env_ids, u64 n, Actions actions, const i32* next_task_ids);
    PoolBatch step(const u32* env_ids, u64 n, Labels labels, const i32* next_task_ids);
    /// Steps envs `env_ids` [n] (null: every env) along paths of actions: row p takes actions index[p * T + k] for
    /// k < min(length[p], T), each step a step() of the envs whose paths go on, and stops after the step that ends its
    /// episode or got an inapplicable action. The reward of step k counts gamma^k times. `next_task_ids` [n]: as in
    /// send. `final`: with the reached states. An env without a step keeps its state. Throws, before any step, for an
    /// unknown or repeated env id, one with a step in flight or a next task id outside the suite. The envs must not be
    /// used by other calls while this one runs. `each`: takes the batch of every step after it (of the envs whose paths
    /// go on).
    PoolPath step_path(const u32* env_ids, u64 n, const i64* index, u64 T, const i64* length, double gamma,
                       const i32* next_task_ids, bool final, const std::function<void(PoolBatch&&)>& each = {});
    /// step_path() of a pool in Label mode: step k of row p takes the label labels.schema[p * T + k],
    /// labels.binding[(p * T + k) * labels.stride ...].
    PoolPath step_path(const u32* env_ids, u64 n, Labels labels, u64 T, const i64* length, double gamma,
                       const i32* next_task_ids, bool final, const std::function<void(PoolBatch&&)>& each = {});
    /// Hands a batch back once its arrays are no longer needed: later calls fill their results into its arrays instead
    /// of allocating fresh ones (optional; it saves the allocations and the page faults of new arrays). Thread-safe.
    void recycle(PoolBatch&& batch);
    /// Sends not yet received.
    [[nodiscard]] u64 pending() const;

    struct Impl;

private:
    /// send() of the actions or of the labels (the other is empty).
    u64 enqueue(const u32* env_ids, u64 n, Actions actions, const Labels* labels, const i32* next_task_ids);
    /// step_path() over successor indices or labels (the other is null).
    PoolPath walk(const u32* env_ids, u64 n, const i64* index, const Labels* labels, u64 T, const i64* length,
                  double gamma, const i32* next_task_ids, bool final, const std::function<void(PoolBatch&&)>& each);

    std::unique_ptr<Impl> m_impl;
};
}  // namespace mymyr::rl
