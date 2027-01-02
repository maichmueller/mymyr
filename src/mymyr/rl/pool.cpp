// CpuEnvPool: EnvPool-style asynchronous environments on the CPU (include/mymyr/rl/pool.hpp).

#include "mymyr/rl/pool.hpp"

#include "mymyr/rl/goal_masks.hpp"

#include "mymyr/core/threads.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <deque>
#include <exception>
#include <limits>
#include <mutex>
#include <span>
#include <stdexcept>
#include <string>
#include <thread>

namespace mymyr::rl
{
namespace
{
struct Job
{
    u64 ticket = 0;
    bool all = false;          // every env, in order (env_ids is empty)
    std::vector<u32> env_ids;
    std::vector<i64> actions;  // empty: the random policy (Label mode: always)
    bool labelled = false;     // Label mode: the rows' labels, schema [rows] and binding [rows, label width]
    std::vector<i32> schema, binding;
    std::vector<i32> next;     // empty: autoresets sample (sample) or keep the instance
    bool sample = false;       // autoresets restart in the envs' next sampled instances (next is empty)
    std::shared_ptr<const std::vector<u32>> thresholds;  // sample: the distribution when the send was made
    std::shared_ptr<const StartBank> bank;               // the bank of starts when the send was made (null: none)
    bool count_resets = false;  // the step advances the reset counters of the envs that finish
    PoolBatch out;
    StepOutputs so;
    // the rows in home ranges, one per worker: worker t claims pieces of range t first, then of the others (so an
    // env stays on its worker's cores from step to step while the loads balance)
    struct alignas(64) Range
    {
        std::atomic<u64> next{0};  // the range's next unclaimed row (may run past hi)
        u64 lo = 0, hi = 0;
    };
    std::unique_ptr<Range[]> ranges;
    u32 parts = 0;
    u64 piece = 1;                      // rows per claim
    alignas(64) std::atomic<u64> finished{0};  // rows done

    [[nodiscard]] bool claimable() const
    {
        for (u32 p = 0; p < parts; ++p)
            if (ranges[p].next.load(std::memory_order_relaxed) < ranges[p].hi)
                return true;
        return false;
    }
    bool receiving = false;        // a recv owns it (under the pool's lock)
    std::exception_ptr error;      // the first step error (under the pool's lock)
};

void size_batch(PoolBatch& b, u64 n, u32 W, u32 NN, u32 L, bool goals, bool costs, bool step, bool bank)
{
    b.rows = n;
    b.words = W;
    b.numeric_words = NN;
    b.label_width = L;
    b.goals = goals;
    b.costs = costs;
    b.step = step;
    b.env_ids.resize(n);
    b.states.resize(n * (W + NN));
    b.task_ids.resize(n);
    b.count.resize(n);
    b.steps.resize(n);
    b.episode_return.resize(n);
    b.episode_cost.resize(costs ? n : 0);
    b.goal_pos.resize(goals ? n * W : 0);
    b.goal_neg.resize(goals ? n * W : 0);
    b.reward.resize(step ? n : 0);
    b.terminated.resize(n);
    b.truncated.resize(step ? n : 0);
    b.invalid.resize(step ? n : 0);
    b.revisited.resize(step ? n : 0);
    b.goal.resize(n);
    b.at_goal.resize(n);
    b.final_states.resize(step ? n * (W + NN) : 0);
    b.schema.resize(step ? n : 0);
    b.binding.resize(step ? n * L : 0);
    b.outcome.resize(step ? n : 0);
    b.final_task_ids.resize(step ? n : 0);
    b.final_steps.resize(step ? n : 0);
    b.final_return.resize(step ? n : 0);
    b.cost.resize(costs && step ? n : 0);
    b.final_cost.resize(costs && step ? n : 0);
    b.drawn.clear();  // a step of a probabilistic suite sizes it
    b.start_ids.resize(bank ? n : 0);
    b.start_length.resize(bank ? n : 0);
    b.final_start_ids.resize(bank && step ? n : 0);
    b.final_start_length.resize(bank && step ? n : 0);
}

template<class V>
void append(V& dst, const V& src)
{
    dst.insert(dst.end(), src.begin(), src.end());
}

/// Re-lays `rows` rows of `from` words, each followed by `tail` words, as rows of `to` >= `from` words (zeros between).
template<class V>
void widen_rows(V& v, u64 rows, u32 from, u32 to, u32 tail)
{
    if (rows == 0 || from == to || v.empty())
        return;
    v.resize(rows * (to + tail));
    for (u64 r = rows; r-- > 0;)
    {
        u64* src = v.data() + r * (from + tail);
        u64* dst = v.data() + r * (to + tail);
        std::copy_backward(src + from, src + from + tail, dst + to + tail);
        std::fill(dst + from, dst + to, u64{0});
        std::copy_backward(src, src + from, dst + from);
    }
}

/// Widens a batch's rows to W atom words (W >= b.words).
void widen(PoolBatch& b, u32 W)
{
    widen_rows(b.states, b.rows, b.words, W, b.numeric_words);
    widen_rows(b.final_states, b.rows, b.words, W, b.numeric_words);
    widen_rows(b.goal_pos, b.rows, b.words, W, 0);
    widen_rows(b.goal_neg, b.rows, b.words, W, 0);
    b.words = W;
}
}  // namespace

struct CpuEnvPool::Impl
{
    HostEnv env;
    u32 N = 0, T = 1, W = 1, NN = 0, L = 0;
    u32 fixed_words = 0;  // PoolOptions::words: the batches' row width (0: each batch's widest instance's)
    std::vector<u32> inst_words;  // the atom words of each instance (global ids)
    bool uniform = true;          // every instance has W atom words
    bool goals = false;
    std::vector<u64> states, draws, gpos, gneg;
    std::vector<u64> env_seeds;  // per env: its RNG key (set_env_seeds; empty: every env has the config's seed)
    std::vector<u32> streams;    // per env: its env id (set_env_ids; empty: first_env + e)
    std::vector<i32> task_ids, steps;
    std::vector<i32> start_ids, start_length;  // per env (empty without a bank of starts)
    std::vector<i32> count;   // per env: the successors of its state
    std::vector<u8> at_goal;  // per env: its state is a goal (EnvBatch::at_goal)
    // per env: the running episode's record (EnvBatch's arrays of these names; episode_cost: empty without costs)
    std::vector<f32> episode_return, episode_cost;
    std::vector<u8> episode_over;
    std::vector<u64> visited;
    std::vector<i32> visited_count;
    std::vector<i32> visited_status;
    EnvBatch batch;
    std::vector<u32> resets;  // per env: the sampler's reset counter
    u64 first_env = 0;        // the RNG stream (env id) of env 0
    bool samples = false;     // resets and autoresets draw instances (of `thresholds`)

    // under mu: the envs held by sends in flight, the marks of the env id checks and the instances' distribution
    // (replaced as a whole: the sends hold the one they were made with)
    mutable std::mutex mu;
    std::shared_ptr<const std::vector<u32>> thresholds;
    std::shared_ptr<const StartBank> bank;  // (replaced as a whole, as the thresholds; null: no bank)
    std::mutex starts_mu;                   // set_starts calls, one at a time
    std::vector<u8> busy;
    u64 busy_count = 0;
    std::vector<u32> mark;
    u32 stamp = 0;
    std::condition_variable work_cv;
    std::deque<std::shared_ptr<Job>> jobs;  // sent, not yet received, in send order
    u64 next_ticket = 1;
    bool quit = false;
    std::vector<std::thread> workers;
    // per worker, a cache line apart (a row's step writes its scratch vectors' sizes)
    struct alignas(64) WorkerScratch
    {
        HostEnv::Scratch s;
    };
    std::vector<WorkerScratch> scratch;
    // recycled batches (recycle()), under spare_mu
    std::mutex spare_mu;
    std::vector<PoolBatch> spare;

    Impl(TaskSuitePtr suite, const EnvConfig& config) : env(std::move(suite), config) {}

    /// Ends the workers' loops and joins them.
    void stop_workers() noexcept
    {
        {
            std::lock_guard lock(mu);
            quit = true;
        }
        work_cv.notify_all();
        for (std::thread& t : workers)
            t.join();
        workers.clear();
    }

    /// A recycled batch (arrays with capacity), or an empty one.
    PoolBatch take_spare()
    {
        std::lock_guard lock(spare_mu);
        if (spare.empty())
            return {};
        PoolBatch b = std::move(spare.back());
        spare.pop_back();
        return b;
    }

    void put_spare(PoolBatch&& b)
    {
        std::lock_guard lock(spare_mu);
        if (spare.size() < std::max<usize>(8, 2 * usize{T}))
            spare.push_back(std::move(b));
    }

    /// The instance that a reset's or autoreset's choice leads to: itself, or that of the entry of the bank.
    [[nodiscard]] i32 instance_of_choice(i32 choice, const StartBank* starts) const
    {
        return starts ? starts->task_ids[static_cast<u32>(choice)] : choice;
    }

    /// Throws unless every choice is an instance, or an entry of the bank.
    void check_choices(const i32* ids, u64 n) const
    {
        if (!ids)
            return;
        if (!env.config().starts)
        {
            env.suite()->check_task_ids(ids, n);
            return;
        }
        for (u64 p = 0; p < n; ++p)
            if (ids[p] < 0 || static_cast<u32>(ids[p]) >= env.config().starts)
                throw std::invalid_argument("mymyr: env: start id " + std::to_string(ids[p]) + " of row " +
                                            std::to_string(p) + " is outside the bank of " +
                                            std::to_string(env.config().starts) + " starts");
    }

    /// Env e's next sampled instance (with a bank: entry) under the distribution t.
    [[nodiscard]] i32 sample(u32 e, const std::vector<u32>& t) const
    {
        return rng::instance_draw(env.config().seed, first_env + e, resets[e], static_cast<u32>(t.size()), t.data());
    }

    /// The atom words of instance g's rows.
    [[nodiscard]] u32 instance_words(i32 g) const { return inst_words[static_cast<u32>(g)]; }

    /// The row width of a batch of envs `ids` (under the lock: none in flight) whose rows end in the instances of the
    /// choices `next` (null: their current ones; else both count, the step may autoreset into `next`).
    [[nodiscard]] u32 batch_words(const u32* ids, u64 n, const i32* next, bool current, const StartBank* starts) const
    {
        if (fixed_words)
            return fixed_words;
        if (uniform)
            return W;
        u32 w = 1;
        for (u64 p = 0; p < n; ++p)
        {
            const u32 e = ids ? ids[p] : static_cast<u32>(p);
            if (current)
                w = std::max(w, instance_words(task_ids[e]));
            if (next)
                w = std::max(w, instance_words(instance_of_choice(next[p], starts)));
        }
        return w;
    }

    /// Copies env `e`'s observation into row `pos` of `out`: its instance's words, zeros up to out.words, its numeric
    /// words.
    void observe(u32 e, PoolBatch& out, u64 pos) const
    {
        const u32 RW = W + NN, OW = out.words, w = instance_words(task_ids[e]);
        const u64* s = states.data() + u64{e} * RW;
        u64* d = out.states.data() + pos * (OW + NN);
        std::copy_n(s, w, d);
        std::fill(d + w, d + OW, u64{0});
        std::copy_n(s + W, NN, d + OW);
        out.task_ids[pos] = task_ids[e];
        out.steps[pos] = steps[e];
        out.episode_return[pos] = episode_return[e];
        if (!episode_cost.empty())
            out.episode_cost[pos] = episode_cost[e];
        out.at_goal[pos] = at_goal[e];
        out.env_ids[pos] = e;
        if (!start_ids.empty())
        {
            out.start_ids[pos] = start_ids[e];
            out.start_length[pos] = start_length[e];
        }
        if (goals)
        {
            u64* gp = out.goal_pos.data() + pos * OW;
            u64* gn = out.goal_neg.data() + pos * OW;
            std::copy_n(gpos.data() + u64{e} * W, w, gp);
            std::fill(gp + w, gp + OW, u64{0});
            std::copy_n(gneg.data() + u64{e} * W, w, gn);
            std::fill(gn + w, gn + OW, u64{0});
        }
    }

    /// observe() of an env that starts or continues an episode without a step: with whether its state is terminal.
    void observe_start(u32 e, PoolBatch& out, u64 pos) const
    {
        const EnvConfig& config = env.config();
        out.count[pos] = count[e];
        out.goal[pos] = at_goal[e];
        const bool stuck = count[e] == 0 && config.dead_end == DeadEnd::NoSuccessors && config.dead_end_terminal;
        out.terminated[pos] = at_goal[e] || stuck ? 1 : 0;
        observe(e, out, pos);
    }

    /// The row of a saved state that env ids[p] continues from.
    static u64 state_row(const std::vector<u32>& ids, const i64* index, u64 p)
    {
        return index ? static_cast<u64>(index[p]) : u64{ids[p]};
    }

    /// Throws unless envs `ids` can continue from their rows of `from`: they are inside it, and hold states and goal
    /// masks of the suite's instances.
    void check_state(const PoolState& from, const std::vector<u32>& ids, const i64* index) const
    {
        const bool costs = env.config().costs;
        if (!from.states || !from.task_ids || !from.steps || !from.draws || !from.reset_counts ||
            !from.episode_return || !from.episode_over || (goals && (!from.goal_pos || !from.goal_neg)) ||
            (batch.visited_capacity && (!from.visited || !from.visited_count || !from.visited_status)) ||
            (costs && !from.episode_cost) || (!start_ids.empty() && (!from.start_ids || !from.start_length)))
            throw std::invalid_argument("mymyr: CpuEnvPool.restore: an array of the state is missing");
        const TaskSuite& suite = *env.suite();
        for (u64 p = 0; p < ids.size(); ++p)
        {
            const u64 r = state_row(ids, index, p);
            const auto fail = [&](const std::string& what)
            {
                throw std::invalid_argument("mymyr: CpuEnvPool.restore: env " + std::to_string(ids[p]) + ": " + what);
            };
            if (r >= from.rows)
                fail("row " + std::to_string(static_cast<i64>(r)) + " is outside the " + std::to_string(from.rows) +
                     " rows to restore from");
            const i32 g = from.task_ids[r];
            if (g < 0 || static_cast<u32>(g) >= suite.size())
                fail("task id " + std::to_string(g) + " is outside the " + suite.noun() + "'s " +
                     std::to_string(suite.size()) + " instances");
            if (!start_ids.empty() &&
                (from.start_ids[r] < 0 || static_cast<u32>(from.start_ids[r]) >= env.config().starts))
                fail("start id " + std::to_string(from.start_ids[r]) + " is outside the bank of " +
                     std::to_string(env.config().starts) + " starts");
            const u32 slots = suite.task(static_cast<u32>(g))->atoms().fluent_slots();
            const u64* s = from.states + r * (W + NN);
            if (!goal_masks_fit(s, s, W, slots))
                fail("the state sets atom slots its instance does not have");
            if (goals && !goal_masks_fit(from.goal_pos + r * W, from.goal_neg + r * W, W, slots))
                fail("goal masks set fluent slots their instance does not have");
        }
    }

    /// Envs `ids` continue from their rows of `from` (check_state): their observations.
    PoolBatch take_state(const PoolState& from, const std::vector<u32>& ids, const i64* index, bool rng)
    {
        const auto copy = [](const auto* rows, u64 r, u64 width, auto& to, u32 e)
        { std::copy_n(rows + r * width, width, to.data() + u64{e} * width); };
        for (u64 p = 0; p < ids.size(); ++p)
        {
            const u32 e = ids[p];
            const u64 r = state_row(ids, index, p);
            copy(from.states, r, W + NN, states, e);
            task_ids[e] = from.task_ids[r];
            steps[e] = from.steps[r];
            if (rng)
            {
                draws[e] = from.draws[r];
                resets[e] = from.reset_counts[r];
            }
            if (goals)
            {
                copy(from.goal_pos, r, W, gpos, e);
                copy(from.goal_neg, r, W, gneg, e);
            }
            if (batch.visited_capacity)
            {
                copy(from.visited, r, batch.visited_capacity, visited, e);
                visited_count[e] = from.visited_count[r];
                std::atomic_ref<i32>(visited_status[e]).store(from.visited_status[r], std::memory_order_relaxed);
            }
            episode_return[e] = from.episode_return[r];
            if (!episode_cost.empty())
                episode_cost[e] = from.episode_cost[r];
            episode_over[e] = from.episode_over[r];
            if (!start_ids.empty())
            {
                start_ids[e] = from.start_ids[r];
                start_length[e] = from.start_length[r];
            }
            count[e] = from.count ? from.count[r] : static_cast<i32>(env.count_row(batch, e));
            at_goal[e] = from.at_goal ? from.at_goal[r] : static_cast<u8>(env.goal_row(batch, e));
        }
        PoolBatch out = take_spare();
        size_batch(out, ids.size(), batch_words(ids.data(), ids.size(), nullptr, true, nullptr), NN, L, goals,
                   env.config().costs, false, !start_ids.empty());
        for (u64 p = 0; p < ids.size(); ++p)
            observe_start(ids[p], out, p);
        return out;
    }

    void run_rows(Job& j, u64 lo, u64 hi, HostEnv::Scratch& s)
    {
        const bool random = !j.labelled && j.actions.empty();
        const u32 width = env.suite()->label_width();
        EnvBatch b = batch;  // with the send's sampling: an env that finishes draws its next instance and counts the reset
        b.reset_counts = j.count_resets ? resets.data() : nullptr;
        b.instance_thresholds = j.sample ? j.thresholds->data() : nullptr;
        b.bank = j.bank ? j.bank->view() : BankView{};
        for (u64 p = lo; p < hi; ++p)
        {
            const u32 e = j.all ? static_cast<u32>(p) : j.env_ids[p];
            const i32 next = j.next.empty() ? -1 : j.next[p];
            if (j.labelled)
                env.step_row(b, e, j.so, p, j.schema[p], width ? j.binding.data() + p * width : nullptr, next, s);
            else
                env.step_row(b, e, j.so, p, random ? 0 : j.actions[p], random, next, s);
            count[e] = j.out.count[p];
            observe(e, j.out, p);
        }
    }

    /// Workers: take the oldest send with unclaimed rows (under the lock), then claim pieces of its home ranges (their
    /// own first) with the ranges' atomic cursors until none is left.
    void worker(u32 t)
    {
        for (;;)
        {
            std::shared_ptr<Job> j;
            {
                std::unique_lock lock(mu);
                work_cv.wait(lock,
                             [&]
                             {
                                 if (quit)
                                     return true;
                                 for (const auto& x : jobs)
                                     if (x->claimable())
                                     {
                                         j = x;
                                         return true;
                                     }
                                 return false;
                             });
                if (quit)
                    return;
            }
            for (u32 k = 0; k < j->parts; ++k)
            {
                Job::Range& r = j->ranges[(t + k) % j->parts];
                for (u64 lo = r.next.fetch_add(j->piece); lo < r.hi; lo = r.next.fetch_add(j->piece))
                {
                    const u64 hi = std::min(r.hi, lo + j->piece);
                    try
                    {
                        run_rows(*j, lo, hi, scratch[t].s);
                    }
                    catch (...)
                    {
                        std::lock_guard lock(mu);
                        if (!j->error)
                            j->error = std::current_exception();
                    }
                    // (release: the rows' results before the count; the receiver waits on the count)
                    if (j->finished.fetch_add(hi - lo, std::memory_order_acq_rel) + (hi - lo) == j->out.rows)
                        j->finished.notify_all();
                }
            }
        }
    }

    /// Waits for the given jobs (owned by the caller: receiving; without the lock), removes them, frees their envs and
    /// merges them.
    PoolBatch collect(const std::vector<std::shared_ptr<Job>>& take)
    {
        for (const auto& j : take)
            for (u64 f = j->finished.load(std::memory_order_acquire); f != j->out.rows;
                 f = j->finished.load(std::memory_order_acquire))
                j->finished.wait(f, std::memory_order_acquire);
        std::unique_lock lock(mu);
        std::exception_ptr err;
        for (const auto& j : take)
        {
            if (j->all)
                std::fill(busy.begin(), busy.end(), u8{0});
            else
                for (u32 e : j->env_ids)
                    busy[e] = 0;
            busy_count -= j->out.rows;
            std::erase(jobs, j);
            if (j->error && !err)
                err = j->error;
        }
        lock.unlock();
        if (err)
            std::rethrow_exception(err);
        if (take.size() == 1)
            return std::move(take[0]->out);
        u32 width = 1;
        for (const auto& j : take)
            width = std::max(width, j->out.words);
        PoolBatch out = std::move(take[0]->out);
        widen(out, width);
        for (usize k = 1; k < take.size(); ++k)
        {
            PoolBatch& o = take[k]->out;
            widen(o, width);
            out.rows += o.rows;
            append(out.env_ids, o.env_ids);
            append(out.states, o.states);
            append(out.task_ids, o.task_ids);
            append(out.count, o.count);
            append(out.steps, o.steps);
            append(out.episode_return, o.episode_return);
            append(out.episode_cost, o.episode_cost);
            append(out.goal_pos, o.goal_pos);
            append(out.goal_neg, o.goal_neg);
            append(out.reward, o.reward);
            append(out.terminated, o.terminated);
            append(out.truncated, o.truncated);
            append(out.invalid, o.invalid);
            append(out.revisited, o.revisited);
            append(out.goal, o.goal);
            append(out.at_goal, o.at_goal);
            append(out.final_states, o.final_states);
            append(out.schema, o.schema);
            append(out.binding, o.binding);
            append(out.outcome, o.outcome);
            append(out.final_task_ids, o.final_task_ids);
            append(out.final_steps, o.final_steps);
            append(out.final_return, o.final_return);
            append(out.cost, o.cost);
            append(out.final_cost, o.final_cost);
            append(out.drawn, o.drawn);
            append(out.start_ids, o.start_ids);
            append(out.start_length, o.start_length);
            append(out.final_start_ids, o.final_start_ids);
            append(out.final_start_length, o.final_start_length);
            put_spare(std::move(o));
        }
        return out;
    }

    /// The env ids of a call: `ids` [n], or every env (null).
    [[nodiscard]] std::vector<u32> env_list(const u32* ids, u64 n) const
    {
        std::vector<u32> v;
        if (!ids)
        {
            v.resize(N);
            for (u32 e = 0; e < N; ++e)
                v[e] = e;
        }
        else
            v.assign(ids, ids + n);
        return v;
    }

    /// Checks env ids under the lock: known, distinct, not in flight (`all`: they are every env, in order).
    void check_envs(const std::vector<u32>& v, bool all, const char* what)
    {
        auto fail = [&](u32 e, const char* why)
        {
            throw std::invalid_argument(std::string("mymyr: CpuEnvPool.") + what + ": env " + std::to_string(e) + why);
        };
        if (all)
        {
            if (busy_count)
                for (u32 e = 0; e < N; ++e)
                    if (busy[e])
                        fail(e, " has a step in flight (recv its results first)");
            return;
        }
        if (++stamp == 0)
        {
            std::fill(mark.begin(), mark.end(), 0u);
            stamp = 1;
        }
        for (u32 e : v)
        {
            if (e >= N)
                throw std::invalid_argument(std::string("mymyr: CpuEnvPool.") + what + ": env id " + std::to_string(e) +
                                            " is outside the pool's " + std::to_string(N) + " envs");
            if (mark[e] == stamp)
                fail(e, " is given twice");
            if (busy[e])
                fail(e, " has a step in flight (recv its results first)");
            mark[e] = stamp;
        }
    }
};

CpuEnvPool::CpuEnvPool(TaskSuitePtr suite, const EnvConfig& config, u32 num_envs, const PoolOptions& options)
    : m_impl(std::make_unique<Impl>(std::move(suite), config))
{
    Impl& I = *m_impl;
    const TaskSuite& tt = *I.env.suite();
    if (num_envs == 0)
        throw std::invalid_argument("mymyr: CpuEnvPool: no envs");
    if (num_envs > static_cast<u32>(std::numeric_limits<i32>::max()))
        throw std::invalid_argument("mymyr: CpuEnvPool: more than 2^31 - 1 envs");
    I.N = num_envs;
    I.first_env = options.first_env;
    I.T = resolve_threads(options.threads);
    I.W = tt.words();
    I.NN = tt.numeric_words();
    if (options.words && options.words < I.W)
        throw std::invalid_argument("mymyr: CpuEnvPool: rows of " + std::to_string(options.words) + " words; the " +
                                    tt.noun() + "'s widest instance has " + std::to_string(I.W));
    I.fixed_words = options.words;
    I.inst_words.resize(tt.size());
    for (u32 g = 0; g < tt.size(); ++g)
    {
        I.inst_words[g] = tt.instance(g).words;
        I.uniform = I.uniform && I.inst_words[g] == I.W;
    }
    I.L = tt.label_width();
    I.goals = options.goals;
    const u64 RW = I.W + I.NN;
    I.states.assign(u64{I.N} * RW, 0);
    I.draws.assign(I.N, 0);
    I.task_ids.assign(I.N, 0);
    I.steps.assign(I.N, 0);
    I.count.assign(I.N, 0);
    I.at_goal.assign(I.N, 0);
    I.episode_return.assign(I.N, 0.0f);
    I.episode_cost.assign(config.costs ? I.N : 0, 0.0f);
    I.episode_over.assign(I.N, 0);
    if (I.goals)
    {
        I.gpos.assign(u64{I.N} * I.W, 0);
        I.gneg.assign(u64{I.N} * I.W, 0);
    }
    I.busy.assign(I.N, 0);
    I.mark.assign(I.N, 0);
    I.samples = !config.instance_thresholds.empty();
    I.resets.assign(I.N, 0);
    I.bank = I.env.bank();
    if (I.bank && !I.goals)
        throw std::invalid_argument("mymyr: CpuEnvPool: a bank of starts needs per-env goals (goals=True): every start "
                                    "has its own goal");
    I.start_ids.assign(I.bank ? I.N : 0, 0);
    I.start_length.assign(I.bank ? I.N : 0, 0);
    if (I.samples)
    {
        I.thresholds = std::make_shared<const std::vector<u32>>(config.instance_thresholds);
        std::vector<i32>& drawn = I.bank ? I.start_ids : I.task_ids;
        for (u32 e = 0; e < I.N; ++e)
            drawn[e] = I.sample(e, *I.thresholds);
        std::fill(I.resets.begin(), I.resets.end(), 1u);
    }
    if (options.visited_capacity && (options.visited_capacity < 2 || options.visited_capacity > (1u << 20) ||
                                     (options.visited_capacity & (options.visited_capacity - 1))))
        throw std::invalid_argument("mymyr: CpuEnvPool: visited capacity must be a power of two in [2, 2^20]");
    I.visited.resize(u64{I.N} * options.visited_capacity);
    I.visited_count.resize(options.visited_capacity ? I.N : 0);
    I.visited_status.resize(options.visited_capacity ? I.N : 0);
    EnvBatch& b = I.batch;
    b.visited_capacity = options.visited_capacity;
    b.visited = I.visited.data();
    b.visited_count = I.visited_count.data();
    b.visited_status = I.visited_status.data();
    b.states = I.states.data();
    b.rows = I.N;
    b.words = I.W;
    b.numeric_words = I.NN;
    b.task_ids = I.task_ids.data();
    b.goal_pos = I.goals ? I.gpos.data() : nullptr;
    b.goal_neg = I.goals ? I.gneg.data() : nullptr;
    b.steps = I.steps.data();
    b.draws = I.draws.data();
    b.at_goal = I.at_goal.data();
    b.episode_return = I.episode_return.data();
    b.episode_cost = config.costs ? I.episode_cost.data() : nullptr;
    b.episode_over = I.episode_over.data();
    b.first_env = options.first_env;
    b.start_ids = I.bank ? I.start_ids.data() : nullptr;
    b.start_length = I.bank ? I.start_length.data() : nullptr;
    check_env(tt, b, nullptr);
    // every env at its instance's initial state (instance 0 without sampling), or at its entry of the bank
    I.env.reset(b, nullptr, I.count.data());
    I.scratch.resize(I.T);
    I.workers.reserve(I.T);
    for (u32 t = 0; t < I.T; ++t)
    {
        try
        {
            I.workers.emplace_back([&I, t] { I.worker(t); });
        }
        catch (const std::exception& e)
        {
            I.stop_workers();
            throw ThreadStartError(t, I.T, e);
        }
    }
}

CpuEnvPool::~CpuEnvPool() { m_impl->stop_workers(); }

const TaskSuitePtr& CpuEnvPool::suite() const noexcept { return m_impl->env.suite(); }
const EnvConfig& CpuEnvPool::config() const noexcept { return m_impl->env.config(); }
u64 CpuEnvPool::seed() const
{
    std::lock_guard lock(m_impl->mu);
    return m_impl->env.config().seed;
}
u32 CpuEnvPool::num_envs() const noexcept { return m_impl->N; }
u64 CpuEnvPool::first_env() const noexcept { return m_impl->first_env; }
u32 CpuEnvPool::threads() const noexcept { return m_impl->T; }
bool CpuEnvPool::goals() const noexcept { return m_impl->goals; }
u32 CpuEnvPool::words() const noexcept { return m_impl->fixed_words; }
u32 CpuEnvPool::numeric_words() const noexcept { return m_impl->NN; }
u32 CpuEnvPool::label_width() const noexcept { return m_impl->L; }

u32 CpuEnvPool::visited_capacity() const noexcept { return m_impl->batch.visited_capacity; }
std::vector<i32> CpuEnvPool::visited_status() const
{
    std::vector<i32> out(m_impl->visited_status.size());
    for (usize e = 0; e < out.size(); ++e)
        out[e] = std::atomic_ref<i32>(m_impl->visited_status[e]).load(std::memory_order_relaxed);
    return out;
}

std::shared_ptr<const std::vector<u32>> CpuEnvPool::instance_thresholds() const
{
    std::lock_guard lock(m_impl->mu);
    return m_impl->thresholds;
}

void CpuEnvPool::set_instance_weights(const void* weights, bool f64)
{
    Impl& I = *m_impl;
    const u32 instances = I.env.config().starts ? I.env.config().starts : suite()->size();
    if (!weights)
        throw std::invalid_argument("mymyr: CpuEnvPool.set_instance_weights: the weights are missing");
    if (!I.samples && instances > 1)
        throw std::invalid_argument("mymyr: CpuEnvPool.set_instance_weights needs environments that sample their "
                                    "instances (a sampler)");
    std::vector<u32> table(instances);
    rl::instance_thresholds(weights, f64, instances, table.data());
    if (!I.samples)
        return;
    auto next = std::make_shared<const std::vector<u32>>(std::move(table));
    std::lock_guard lock(I.mu);
    I.thresholds.swap(next);
}

std::shared_ptr<const StartBank> CpuEnvPool::bank() const
{
    std::lock_guard lock(m_impl->mu);
    return m_impl->bank;
}

void CpuEnvPool::set_starts(const StartsView& starts, const u8* mask)
{
    Impl& I = *m_impl;
    if (!I.env.config().starts)
        throw std::invalid_argument("mymyr: CpuEnvPool.set_starts needs a pool with a bank of starts (starts=)");
    std::lock_guard serial(I.starts_mu);
    auto next = std::make_shared<StartBank>(*bank());
    I.env.write_starts(next->out(), starts, mask);  // without the pool's lock: steps and receives go on
    std::shared_ptr<const StartBank> held = std::move(next);
    std::lock_guard lock(I.mu);
    I.bank.swap(held);
}

void CpuEnvPool::clear_visited(const u32* env_ids, u64 n)
{
    Impl& I = *m_impl;
    const std::vector<u32> ids = I.env_list(env_ids, n);
    std::lock_guard lock(I.mu);
    I.check_envs(ids, env_ids == nullptr, "clear_visited");
    std::vector<u8> mask(I.N, 0);
    for (u32 e : ids)
        mask[e] = 1;
    I.env.clear_visited(I.batch, mask.data());
}

void CpuEnvPool::set_env_seeds(const u32* env_ids, u64 n, const u64* seeds, bool restart)
{
    Impl& I = *m_impl;
    const std::vector<u32> ids = I.env_list(env_ids, n);
    std::lock_guard lock(I.mu);
    I.check_envs(ids, env_ids == nullptr, "set_env_seeds");
    if (I.env_seeds.empty())
    {
        I.env_seeds.assign(I.N, I.env.config().seed);
        I.batch.seeds = I.env_seeds.data();
    }
    for (u64 p = 0; p < ids.size(); ++p)
    {
        I.env_seeds[ids[p]] = seeds[p];
        if (restart)
            I.draws[ids[p]] = 0;
    }
}

void CpuEnvPool::set_env_ids(const u32* env_ids, u64 n, const u32* ids)
{
    Impl& I = *m_impl;
    const std::vector<u32> envs = I.env_list(env_ids, n);
    std::lock_guard lock(I.mu);
    I.check_envs(envs, env_ids == nullptr, "set_env_ids");
    if (I.streams.empty())
    {
        I.streams.resize(I.N);
        for (u32 e = 0; e < I.N; ++e)
            I.streams[e] = static_cast<u32>(I.batch.first_env + e);
        I.batch.env_ids = I.streams.data();
    }
    for (u64 p = 0; p < envs.size(); ++p)
    {
        I.streams[envs[p]] = ids[p];
        I.draws[envs[p]] = 0;
    }
}

u64 CpuEnvPool::stream_of(u32 e) const noexcept
{
    return m_impl->streams.empty() ? m_impl->batch.first_env + e : m_impl->streams[e];
}

PoolBatch CpuEnvPool::reset(const u32* env_ids, u64 n, const i32* task_ids, const u64* goal_pos, const u64* goal_neg,
                            u32 goal_words)
{
    Impl& I = *m_impl;
    if ((goal_pos == nullptr) != (goal_neg == nullptr))
        throw std::invalid_argument("mymyr: CpuEnvPool.reset: goals need both goal_pos and goal_neg");
    if (goal_pos && !I.goals)
        throw std::invalid_argument("mymyr: CpuEnvPool.reset: goal masks given, but the pool has no per-env goals");
    const std::vector<u32> ids = I.env_list(env_ids, n);
    I.check_choices(task_ids, ids.size());
    std::lock_guard lock(I.mu);
    I.check_envs(ids, env_ids == nullptr, "reset");
    const StartBank* starts = I.bank.get();
    std::vector<i32> chosen;  // without task ids: the sampled ones, or (with a bank) the envs' entries
    if (!task_ids && (I.samples || starts))
    {
        chosen.resize(ids.size());
        for (u64 p = 0; p < ids.size(); ++p)
            chosen[p] = I.samples ? I.sample(ids[p], *I.thresholds) : I.start_ids[ids[p]];
        task_ids = chosen.data();
    }
    // the instance env ids[p] is reset into
    const auto instance = [&](u64 p)
    { return task_ids ? I.instance_of_choice(task_ids[p], starts) : I.task_ids[ids[p]]; };
    const bool current = task_ids == nullptr;
    const u32 W = I.batch_words(ids.data(), ids.size(), task_ids, current, starts);
    if (goal_pos)
        for (u64 p = 0; p < ids.size(); ++p)
        {
            const u32 w = I.instance_words(instance(p));
            if (goal_words < w)
                throw std::invalid_argument("mymyr: CpuEnvPool.reset: goal masks of " + std::to_string(goal_words) +
                                            " words; env " + std::to_string(ids[p]) + "'s instance has " +
                                            std::to_string(w));
            const u32 inst = static_cast<u32>(instance(p));
            if (!goal_masks_fit(goal_pos + p * goal_words, goal_neg + p * goal_words, goal_words,
                                I.env.suite()->task(inst)->atoms().fluent_slots()))
                throw std::invalid_argument("mymyr: CpuEnvPool.reset: goal masks set fluent slots their instance does not have");
        }
    PoolBatch out = I.take_spare();
    size_batch(out, ids.size(), W, I.NN, I.L, I.goals, I.env.config().costs, false, starts != nullptr);
    EnvBatch b = I.batch;  // (the workers read I.batch: the bank goes into a copy)
    b.bank = starts ? starts->view() : BankView{};
    for (u64 p = 0; p < ids.size(); ++p)
    {
        const u32 e = ids[p];
        const u32 inst = static_cast<u32>(instance(p));
        const u32 held = I.instance_words(I.task_ids[e]);  // the env's words that may be nonzero
        const u32 next = task_ids ? static_cast<u32>(task_ids[p]) : inst;
        I.count[e] = static_cast<i32>(I.env.reset_row(b, e, next, goal_pos != nullptr, held));
        if (goal_pos)
        {
            // the instance's words of the given masks; the rest of the env's masks is zero
            const u32 w = I.instance_words(static_cast<i32>(inst)), z = std::max(w, held);
            u64* gp = I.gpos.data() + u64{e} * I.W;
            u64* gn = I.gneg.data() + u64{e} * I.W;
            std::copy_n(goal_pos + p * goal_words, w, gp);
            std::fill(gp + w, gp + z, u64{0});
            std::copy_n(goal_neg + p * goal_words, w, gn);
            std::fill(gn + w, gn + z, u64{0});
        }
        if (I.samples)
            ++I.resets[e];
        I.at_goal[e] = I.env.reset_goal(b, e, inst) ? 1 : 0;
        I.observe_start(e, out, p);
    }
    return out;
}

void CpuEnvPool::save(const PoolState& out) const
{
    Impl& I = *m_impl;
    if (out.rows != I.N)
        throw std::invalid_argument("mymyr: CpuEnvPool.snapshot: arrays of " + std::to_string(out.rows) + " rows for " +
                                    std::to_string(I.N) + " envs");
    std::lock_guard lock(I.mu);
    I.check_envs({}, true, "snapshot");
    const auto copy = [](const auto& from, auto* to)
    {
        if (!from.empty() && !to)
            throw std::invalid_argument("mymyr: CpuEnvPool.snapshot: an array is missing");
        std::copy(from.begin(), from.end(), to);
    };
    copy(I.states, out.states);
    copy(I.task_ids, out.task_ids);
    copy(I.steps, out.steps);
    copy(I.draws, out.draws);
    copy(I.resets, out.reset_counts);
    copy(I.gpos, out.goal_pos);
    copy(I.gneg, out.goal_neg);
    copy(I.visited, out.visited);
    copy(I.visited_count, out.visited_count);
    copy(I.visited_status, out.visited_status);
    copy(I.episode_return, out.episode_return);
    copy(I.episode_cost, out.episode_cost);
    copy(I.episode_over, out.episode_over);
    copy(I.start_ids, out.start_ids);
    copy(I.start_length, out.start_length);
    copy(I.count, out.count);
    copy(I.at_goal, out.at_goal);
}

PoolBatch CpuEnvPool::restore(const PoolState& from, const u32* env_ids, u64 n, const i64* index, bool rng)
{
    Impl& I = *m_impl;
    const std::vector<u32> ids = I.env_list(env_ids, n);
    std::lock_guard lock(I.mu);
    I.check_envs(ids, env_ids == nullptr, "restore");
    I.check_state(from, ids, index);
    return I.take_state(from, ids, index, rng);
}

PoolBatch CpuEnvPool::load(const PoolState& from, u64 seed, std::span<const u32> thresholds, const StartsView* starts)
{
    Impl& I = *m_impl;
    const std::vector<u32> ids = I.env_list(nullptr, 0);
    if (from.rows != I.N)
        throw std::invalid_argument("mymyr: CpuEnvPool.load_state_dict: a state of " + std::to_string(from.rows) +
                                    " envs; the pool has " + std::to_string(I.N));
    const u32 choices = I.env.config().starts ? I.env.config().starts : suite()->size();
    if (!thresholds.empty() && thresholds.size() != choices)
        throw std::invalid_argument("mymyr: CpuEnvPool.load_state_dict: instance thresholds for " +
                                    std::to_string(thresholds.size()) + " instances; the pool has " +
                                    std::to_string(choices));
    std::shared_ptr<const std::vector<u32>> next;
    if (I.samples && !thresholds.empty())
        next = std::make_shared<const std::vector<u32>>(thresholds.begin(), thresholds.end());
    std::unique_lock<std::mutex> serial;
    std::shared_ptr<const StartBank> held;
    if (starts)
    {
        if (!I.env.config().starts)
            throw std::invalid_argument("mymyr: CpuEnvPool.load_state_dict: a bank of starts for a pool without one");
        serial = std::unique_lock(I.starts_mu);
        auto made = std::make_shared<StartBank>(*bank());
        I.env.write_starts(made->out(), *starts);
        held = std::move(made);
    }
    std::lock_guard lock(I.mu);
    I.check_envs(ids, true, "load_state_dict");
    I.check_state(from, ids, nullptr);
    I.env.set_seed(seed);  // no worker reads it: every env is idle
    if (next)
        I.thresholds.swap(next);
    if (held)
        I.bank.swap(held);
    return I.take_state(from, ids, nullptr, true);
}

u64 CpuEnvPool::send(const u32* env_ids, u64 n, Actions actions, const i32* next_task_ids)
{
    if (m_impl->env.config().actions != ActionSpace::Index)
        throw std::invalid_argument(
            "mymyr: env: label mode requires explicit labels; the random policy is unavailable");
    return enqueue(env_ids, n, actions, nullptr, next_task_ids);
}

u64 CpuEnvPool::send(const u32* env_ids, u64 n, Labels labels, const i32* next_task_ids)
{
    if (m_impl->env.config().actions != ActionSpace::Label)
        throw std::invalid_argument("mymyr: env: explicit labels require actions=Label");
    return enqueue(env_ids, n, {}, &labels, next_task_ids);
}

u64 CpuEnvPool::enqueue(const u32* env_ids, u64 n, Actions actions, const Labels* labels, const i32* next_task_ids)
{
    Impl& I = *m_impl;
    if (actions.v64 && actions.v32)
        throw std::invalid_argument("mymyr: CpuEnvPool.send: actions given as int64 and as int32");
    auto job = std::make_shared<Job>();
    job->all = env_ids == nullptr;
    if (!job->all)
        job->env_ids.assign(env_ids, env_ids + n);
    const u64 B = job->all ? I.N : n;
    I.check_choices(next_task_ids, B);
    if (actions.given())
    {
        job->actions.resize(B);
        for (u64 p = 0; p < B; ++p)
            job->actions[p] = actions.at(p);
    }
    if (labels)
    {
        if (B && (!labels->schema || (I.L && !labels->binding)))
            throw std::invalid_argument("mymyr: env: label mode needs schema and binding arrays");
        if (labels->stride < I.L)
            throw std::invalid_argument("mymyr: env: label binding stride is below the suite's largest schema arity");
        job->labelled = true;
        job->schema.assign(labels->schema, labels->schema + B);
        job->binding.resize(B * I.L);
        for (u64 p = 0; I.L && p < B; ++p)
            std::copy_n(labels->binding + p * labels->stride, I.L, job->binding.data() + p * I.L);
    }
    if (next_task_ids)
        job->next.assign(next_task_ids, next_task_ids + B);
    job->count_resets = I.samples && I.env.config().autoreset;
    job->sample = job->count_resets && !next_task_ids;
    job->out = I.take_spare();
    // home ranges of at least 128 rows, at most one per worker, claimed in pieces of about a quarter of a range
    job->parts = static_cast<u32>(std::clamp<u64>(B / 128, 1, I.T));
    job->ranges = std::make_unique<Job::Range[]>(job->parts);
    for (u32 p = 0; p < job->parts; ++p)
    {
        job->ranges[p].lo = B * p / job->parts;
        job->ranges[p].hi = B * (p + 1) / job->parts;
        job->ranges[p].next.store(job->ranges[p].lo, std::memory_order_relaxed);
    }
    job->piece = std::clamp<u64>(B / (u64{job->parts} * 4), 16, 256);
    {
        std::lock_guard lock(I.mu);
        I.check_envs(job->env_ids, job->all, "send");
        if (job->sample)
            job->thresholds = I.thresholds;
        job->bank = I.bank;
        // the batch's width: the envs' instances' and those they may autoreset into (read under the lock: no env of
        // the send is in flight); sampled ones are drawn here when they decide it, else by the workers
        if (job->sample && !I.fixed_words && !I.uniform)
        {
            job->next.resize(B);
            for (u64 p = 0; p < B; ++p)
                job->next[p] = I.sample(job->all ? static_cast<u32>(p) : job->env_ids[p], *I.thresholds);
            job->sample = false;
        }
        // an autoreset into the env's own entry of a bank that may have been written since: another instance's width
        else if (job->bank && job->next.empty() && !job->sample && I.env.config().autoreset && !I.fixed_words &&
                 !I.uniform)
        {
            job->next.resize(B);
            for (u64 p = 0; p < B; ++p)
                job->next[p] = I.start_ids[job->all ? static_cast<u32>(p) : job->env_ids[p]];
        }
        const u32 W = I.batch_words(job->all ? nullptr : job->env_ids.data(), B,
                                    job->next.empty() ? nullptr : job->next.data(), true, job->bank.get());
        size_batch(job->out, B, W, I.NN, I.L, I.goals, I.env.config().costs, true, job->bank != nullptr);
        PoolBatch& o = job->out;
        if (I.env.suite()->probabilistic())
            o.drawn.resize(B);
        job->so = StepOutputs{.reward = o.reward.data(),
                              .terminated = o.terminated.data(),
                              .truncated = o.truncated.data(),
                              .count = o.count.data(),
                              .final_states = o.final_states.data(),
                              .schema = o.schema.data(),
                              .binding = o.binding.data(),
                              .label_width = I.L,
                              .invalid = o.invalid.data(),
                              .goal = o.goal.data(),
                              .words = W,
                              .revisited = o.revisited.data(),
                              .outcome = o.outcome.data(),
                              .final_task_ids = o.final_task_ids.data(),
                              .final_steps = o.final_steps.data(),
                              .final_return = o.final_return.data(),
                              .final_cost = I.env.config().costs ? o.final_cost.data() : nullptr,
                              .cost = I.env.config().costs ? o.cost.data() : nullptr,
                              .drawn = o.drawn.empty() ? nullptr : o.drawn.data(),
                              .final_start_ids = job->bank ? o.final_start_ids.data() : nullptr,
                              .final_start_length = job->bank ? o.final_start_length.data() : nullptr};
        job->ticket = I.next_ticket++;
        if (job->all)
            std::fill(I.busy.begin(), I.busy.end(), u8{1});
        else
            for (u32 e : job->env_ids)
                I.busy[e] = 1;
        I.busy_count += B;
        I.jobs.push_back(job);
    }
    // as many workers as the send has home ranges
    if (job->parts >= I.T)
        I.work_cv.notify_all();
    else
        for (u32 p = 0; p < job->parts; ++p)
            I.work_cv.notify_one();
    return job->ticket;
}

PoolBatch CpuEnvPool::recv(u64 min_rows)
{
    Impl& I = *m_impl;
    std::unique_lock lock(I.mu);
    std::vector<std::shared_ptr<Job>> take;
    u64 rows = 0;
    for (const auto& j : I.jobs)
    {
        if (j->receiving)
            continue;
        take.push_back(j);
        rows += j->out.rows;
        if (rows >= min_rows)
            break;
    }
    if (take.empty() || rows < min_rows)
        throw std::invalid_argument("mymyr: CpuEnvPool.recv: " + std::to_string(rows) + " rows pending, " +
                                    std::to_string(std::max<u64>(min_rows, 1)) + " asked for (send first)");
    for (const auto& j : take)
        j->receiving = true;
    lock.unlock();
    return I.collect(take);
}

PoolBatch CpuEnvPool::recv_ticket(u64 ticket)
{
    Impl& I = *m_impl;
    std::shared_ptr<Job> job;
    {
        std::lock_guard lock(I.mu);
        for (const auto& j : I.jobs)
            if (j->ticket == ticket && !j->receiving)
            {
                j->receiving = true;
                job = j;
                break;
            }
    }
    if (!job)
        throw std::invalid_argument("mymyr: CpuEnvPool.recv: no pending send has ticket " + std::to_string(ticket));
    return I.collect({job});
}

PoolBatch CpuEnvPool::step(const u32* env_ids, u64 n, Actions actions, const i32* next_task_ids)
{
    return recv_ticket(send(env_ids, n, actions, next_task_ids));
}

PoolBatch CpuEnvPool::step(const u32* env_ids, u64 n, Labels labels, const i32* next_task_ids)
{
    return recv_ticket(send(env_ids, n, labels, next_task_ids));
}

PoolPath CpuEnvPool::step_path(const u32* env_ids, u64 n, const i64* index, u64 T, const i64* length, double gamma,
                               const i32* next_task_ids, bool final, const std::function<void(PoolBatch&&)>& each)
{
    if (m_impl->env.config().actions != ActionSpace::Index)
        throw std::invalid_argument(
            "mymyr: env: label mode requires explicit labels; the random policy is unavailable");
    return walk(env_ids, n, index, nullptr, T, length, gamma, next_task_ids, final, each);
}

PoolPath CpuEnvPool::step_path(const u32* env_ids, u64 n, Labels labels, u64 T, const i64* length, double gamma,
                               const i32* next_task_ids, bool final, const std::function<void(PoolBatch&&)>& each)
{
    if (m_impl->env.config().actions != ActionSpace::Label)
        throw std::invalid_argument("mymyr: env: explicit labels require actions=Label");
    if (labels.stride < m_impl->L)
        throw std::invalid_argument("mymyr: env: label binding stride is below the suite's largest schema arity");
    return walk(env_ids, n, nullptr, &labels, T, length, gamma, next_task_ids, final, each);
}

PoolPath CpuEnvPool::walk(const u32* env_ids, u64 n, const i64* index, const Labels* labels, u64 T, const i64* length,
                          double gamma, const i32* next_task_ids, bool final,
                          const std::function<void(PoolBatch&&)>& each)
{
    Impl& I = *m_impl;
    // an index would name a successor of a state that chance decides
    if (index && T > 1)
        I.env.suite()->require_deterministic("step_path with successor indices (label mode takes the actions of a path)");
    const std::vector<u32> ids = I.env_list(env_ids, n);
    const u64 B = ids.size();
    I.check_choices(next_task_ids, B);
    const bool banked = I.env.config().starts != 0;
    const bool costs = I.env.config().costs;
    PoolPath out;
    out.steps.assign(B, 0);
    PoolBatch& path = out.path;
    path = I.take_spare();
    {
        std::lock_guard lock(I.mu);
        I.check_envs(ids, env_ids == nullptr, "step_path");
        // the rows are wide enough for the instances the steps are taken in and those of the next tasks
        size_batch(path, B, I.batch_words(ids.data(), B, next_task_ids, true, I.bank.get()), I.NN, I.L, I.goals, costs,
                   true, banked);
        for (u64 p = 0; p < B; ++p)
            I.observe(ids[p], path, p);
    }
    // what a row without a step reports
    std::fill(path.reward.begin(), path.reward.end(), 0.0f);
    std::fill(path.cost.begin(), path.cost.end(), 0.0f);
    std::fill(path.terminated.begin(), path.terminated.end(), u8{0});
    std::fill(path.truncated.begin(), path.truncated.end(), u8{0});
    std::fill(path.goal.begin(), path.goal.end(), u8{0});
    std::fill(path.invalid.begin(), path.invalid.end(), u8{0});
    std::fill(path.outcome.begin(), path.outcome.end(), u8{0});
    path.drawn.resize(I.env.suite()->probabilistic() ? B : 0);
    std::fill(path.drawn.begin(), path.drawn.end(), -1);
    path.final_task_ids = path.task_ids;
    path.final_start_ids = path.start_ids;
    path.final_start_length = path.start_length;
    path.final_steps = path.steps;
    path.final_return = path.episode_return;
    if (costs)
        path.final_cost = path.episode_cost;
    if (final)
        path.final_states = path.states;

    std::vector<u8> over(B, 0);  // the path has ended
    std::vector<u64> rows;       // the rows of a step, and their envs, actions and next task ids
    std::vector<u32> moving;
    std::vector<i64> actions;
    std::vector<i32> schema, binding, next;
    for (u64 k = 0; k < T; ++k)
    {
        rows.clear();
        moving.clear();
        actions.clear();
        schema.clear();
        binding.clear();
        next.clear();
        for (u64 p = 0; p < B; ++p)
            if (!over[p] && static_cast<i64>(k) < length[p])
            {
                rows.push_back(p);
                moving.push_back(ids[p]);
                if (labels)
                {
                    schema.push_back(labels->schema[p * T + k]);
                    if (I.L)
                    {
                        const i32* at = labels->binding + (p * T + k) * labels->stride;
                        binding.insert(binding.end(), at, at + I.L);
                    }
                }
                else
                    actions.push_back(index[p * T + k]);
                if (next_task_ids)
                    next.push_back(next_task_ids[p]);
            }
        if (rows.empty())
            break;  // no row starts to move again
        const i32* into = next_task_ids ? next.data() : nullptr;
        PoolBatch b = labels ? step(moving.data(), moving.size(), Labels{schema.data(), binding.data(), I.L}, into)
                             : step(moving.data(), moving.size(), Actions{.v64 = actions.data()}, into);
        const f32 factor = static_cast<f32>(std::pow(gamma, static_cast<double>(k)));
        for (u64 j = 0; j < rows.size(); ++j)
        {
            const u64 p = rows[j];
            ++out.steps[p];
            path.reward[p] += factor * b.reward[j];
            path.terminated[p] = b.terminated[j];
            path.truncated[p] = b.truncated[j];
            path.goal[p] = b.goal[j];
            path.invalid[p] = b.invalid[j];
            over[p] = b.terminated[j] | b.truncated[j] | b.invalid[j];
            path.outcome[p] = b.outcome[j];
            if (!path.drawn.empty())
                path.drawn[p] = b.drawn[j];
            path.final_task_ids[p] = b.final_task_ids[j];
            if (banked)
            {
                path.final_start_ids[p] = b.final_start_ids[j];
                path.final_start_length[p] = b.final_start_length[j];
            }
            path.final_steps[p] = b.final_steps[j];
            path.final_return[p] = b.final_return[j];
            if (costs)
            {
                path.cost[p] += b.cost[j];
                path.final_cost[p] = b.final_cost[j];
            }
            if (final)
            {
                // (the words past the instance's are zero in both)
                const u64* from = b.final_states.data() + j * b.row_words();
                u64* to = path.final_states.data() + p * path.row_words();
                const u32 w = std::min(b.words, path.words);
                std::copy_n(from, w, to);
                std::fill(to + w, to + path.words, u64{0});
                std::copy_n(from + b.words, I.NN, to + path.words);
            }
        }
        if (each)
            each(std::move(b));
        else
            recycle(std::move(b));
    }

    PoolBatch& seen = out.observation;
    seen = I.take_spare();
    std::lock_guard lock(I.mu);
    I.check_envs(ids, env_ids == nullptr, "step_path");
    // both batches as wide as the wider one, as a step's states and final_states
    const u32 W = std::max(path.words, I.batch_words(ids.data(), B, nullptr, true, nullptr));
    widen(path, W);
    size_batch(seen, B, W, I.NN, I.L, I.goals, costs, false, banked);
    for (u64 p = 0; p < B; ++p)
        I.observe_start(ids[p], seen, p);
    return out;
}

void CpuEnvPool::recycle(PoolBatch&& batch) { m_impl->put_spare(std::move(batch)); }

u64 CpuEnvPool::pending() const
{
    std::lock_guard lock(m_impl->mu);
    return m_impl->jobs.size();
}
}  // namespace mymyr::rl
