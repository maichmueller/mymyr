#pragma once
// The device env harness of the CUDA env tests (tests/cuda/test_device_table.cpp, test_device_graphs.cpp,
// test_device_task_suite.cpp): the table instance sets as tables, batches on the host (rl::HostEnv) and in device
// memory (cuda::DeviceEnv, with the fast path's cache arrays), their snapshots and comparison, and the actions and
// configuration of the tests. Needs GPU 0 (CUDA_VISIBLE_DEVICES=0); the tests skip without a device.

#include "../cpp/rl/table_instance_sets.hpp"
#include "mymyr/core/hash.hpp"
#include "mymyr/cuda/env.hpp"
#include "mymyr/cuda/runtime.hpp"
#include "mymyr/rl/env.hpp"
#include "mymyr/rl/step_costs.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#define SKIP_WITHOUT_GPU()                                                                                              \
    do                                                                                                                  \
    {                                                                                                                   \
        if (mymyr::cuda::device_count() == 0)                                                                           \
            GTEST_SKIP() << "no CUDA device";                                                                           \
    } while (0)

namespace mymyr::test
{
inline cuda::ContextPtr context()
{
    cuda::ContextOptions o;
    o.max_bytes = u64{2} << 30;  // the GPU is shared
    return cuda::DeviceContext::create(0, o);
}

struct Set
{
    std::string name;
    std::vector<TaskPtr> tasks;
    rl::TaskTablePtr table;
};

inline std::vector<Set> sets(TaskOptions::Atoms atoms)
{
    std::vector<Set> out;
    for (const InstanceSet& s : table_instance_sets())
    {
        std::vector<TaskPtr> tasks = load_set(s, atoms);
        if (tasks.empty())
        {
            ADD_FAILURE() << "missing PDDL of set " << s.name << "";
            continue;
        }
        auto table = rl::TaskTable::create(tasks);
        out.push_back({s.name, std::move(tasks), std::move(table)});
    }
    return out;
}

inline const char* atoms_name(TaskOptions::Atoms a) { return a == TaskOptions::Atoms::Dense ? " dense" : " reachable"; }

template<class T>
std::vector<T> to_host(const void* d, u64 n, cudaStream_t s)
{
    std::vector<T> out(n);
    if (n)
    {
        cuda::check(cudaMemcpyAsync(out.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost, s), "D2H");
        cuda::check(cudaStreamSynchronize(s), "sync");
    }
    return out;
}

template<class T>
cuda::DeviceBuffer to_device(const cuda::ContextPtr& ctx, const std::vector<T>& v, cudaStream_t s)
{
    cuda::DeviceBuffer d(ctx, std::max<u64>(v.size(), 1) * sizeof(T), s);
    if (!v.empty())
        cuda::check(cudaMemcpyAsync(d.data(), v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice, s), "H2D");
    cuda::check(cudaStreamSynchronize(s), "sync");
    return d;
}

template<class T>
void upload(void* d, const std::vector<T>& v, cudaStream_t s)
{
    if (!v.empty())
        cuda::check(cudaMemcpyAsync(d, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice, s), "H2D");
    cuda::check(cudaStreamSynchronize(s), "sync");
}

/// One step's state and outputs of a batch, on the host (for comparisons).
struct Snapshot
{
    std::vector<u64> states, final_states, draws, gpos, gneg;
    std::vector<i32> task_ids, steps, count, schema, binding;
    std::vector<f32> reward;
    std::vector<u8> terminated, truncated, invalid, goal, at_goal;
    // the episodes' records: the running ones and the step's
    std::vector<f32> episode_return, final_return;
    std::vector<u8> episode_over, outcome;
    std::vector<i32> final_task_ids, final_steps;
    std::vector<f32> episode_cost, cost, final_cost;  // empty without costs (rl::EnvConfig::costs)
};

inline bool same_bits(const std::vector<f32>& a, const std::vector<f32>& b)
{
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(f32)) == 0;
}

/// Equal bit for bit, or both undefined (the NaNs of different processors differ in their bits).
inline bool same_costs(const std::vector<f32>& a, const std::vector<f32>& b)
{
    return std::ranges::equal(a, b, [](f32 x, f32 y)
                              { return std::bit_cast<u32>(x) == std::bit_cast<u32>(y) || (std::isnan(x) && std::isnan(y)); });
}

inline void expect_equal(const Snapshot& d, const Snapshot& h, int t)
{
    ASSERT_EQ(d.at_goal, h.at_goal) << "step " << t;
    ASSERT_EQ(d.task_ids, h.task_ids) << "step " << t;
    ASSERT_EQ(d.states, h.states) << "step " << t;
    ASSERT_EQ(d.final_states, h.final_states) << "step " << t;
    ASSERT_EQ(d.steps, h.steps) << "step " << t;
    ASSERT_EQ(d.draws, h.draws) << "step " << t;
    ASSERT_EQ(d.count, h.count) << "step " << t;
    ASSERT_EQ(d.schema, h.schema) << "step " << t;
    ASSERT_EQ(d.binding, h.binding) << "step " << t;
    ASSERT_EQ(d.terminated, h.terminated) << "step " << t;
    ASSERT_EQ(d.truncated, h.truncated) << "step " << t;
    ASSERT_EQ(d.goal, h.goal) << "step " << t;
    ASSERT_EQ(d.invalid, h.invalid) << "step " << t;
    ASSERT_EQ(d.gpos, h.gpos) << "step " << t;
    ASSERT_EQ(d.gneg, h.gneg) << "step " << t;
    ASSERT_TRUE(same_bits(d.reward, h.reward)) << "step " << t;
    ASSERT_EQ(d.outcome, h.outcome) << "step " << t;
    ASSERT_EQ(d.final_task_ids, h.final_task_ids) << "step " << t;
    ASSERT_EQ(d.final_steps, h.final_steps) << "step " << t;
    ASSERT_TRUE(same_bits(d.final_return, h.final_return)) << "step " << t;
    ASSERT_TRUE(same_bits(d.episode_return, h.episode_return)) << "step " << t;
    ASSERT_EQ(d.episode_over, h.episode_over) << "step " << t;
    ASSERT_TRUE(same_costs(d.cost, h.cost)) << "step " << t;
    ASSERT_TRUE(same_costs(d.final_cost, h.final_cost)) << "step " << t;
    ASSERT_TRUE(same_costs(d.episode_cost, h.episode_cost)) << "step " << t;
}

/// A batch on the host (rl::HostEnv).
struct HostEnvs
{
    Snapshot v;
    rl::EnvBatch b;
    rl::StepOutputs out;

    /// Over a table or a suite (rl::TaskTable, rl::TaskSuite: rows of its words(), labels of its label_width());
    /// `costs`: rl::EnvConfig::costs of the environment.
    template<class Table>
    HostEnvs(const Table& T, const std::vector<i32>& ids, bool goals, bool costs = false)
    {
        const u64 n = ids.size();
        const u32 W = T.words(), NN = T.numeric_words(), L = T.label_width();
        v.states.assign(n * (W + NN), 0);
        v.final_states.assign(n * (W + NN), 0);
        v.draws.assign(n, 0);
        v.task_ids = ids;
        v.steps.assign(n, 0);
        v.count.assign(n, 0);
        v.schema.assign(n, 0);
        v.binding.assign(n * L, 0);
        v.reward.assign(n, 0);
        v.terminated.assign(n, 0);
        v.truncated.assign(n, 0);
        v.invalid.assign(n, 0);
        v.goal.assign(n, 0);
        v.at_goal.assign(n, 0);
        v.episode_return.assign(n, 0);
        v.final_return.assign(n, 0);
        v.episode_over.assign(n, 0);
        v.outcome.assign(n, 0);
        v.final_task_ids.assign(n, 0);
        v.final_steps.assign(n, 0);
        for (std::vector<f32>* c : {&v.episode_cost, &v.cost, &v.final_cost})
            c->assign(costs ? n : 0, 0);
        if (goals)
        {
            v.gpos.assign(n * W, 0);
            v.gneg.assign(n * W, 0);
        }
        bind(W);
        b.numeric_words = NN;
        out = rl::StepOutputs{v.reward.data(), v.terminated.data(), v.truncated.data(), v.count.data(), v.final_states.data(),
                              v.schema.data(), v.binding.data(), L, v.invalid.data(), v.goal.data()};
        out.outcome = v.outcome.data();
        out.final_task_ids = v.final_task_ids.data();
        out.final_steps = v.final_steps.data();
        out.final_return = v.final_return.data();
        out.cost = costs ? v.cost.data() : nullptr;
        out.final_cost = costs ? v.final_cost.data() : nullptr;
    }

    void bind(u32 W)
    {
        b = rl::EnvBatch{};
        b.states = v.states.data();
        b.rows = v.task_ids.size();
        b.words = W;
        b.task_ids = v.task_ids.data();
        b.goal_pos = v.gpos.empty() ? nullptr : v.gpos.data();
        b.goal_neg = v.gneg.empty() ? nullptr : v.gneg.data();
        b.steps = v.steps.data();
        b.draws = v.draws.data();
        b.at_goal = v.at_goal.data();
        b.episode_return = v.episode_return.data();
        b.episode_over = v.episode_over.data();
        b.episode_cost = v.episode_cost.empty() ? nullptr : v.episode_cost.data();
    }
};

/// A batch in device memory (cuda::DeviceEnv), with the fast path's cache arrays.
struct DeviceEnvs
{
    u64 N;
    u32 W, NN, L, C;
    u64 V;
    cudaStream_t s;
    cuda::DeviceBuffer states, final_states, draws, task_ids, steps, count, schema, binding, reward, terminated, truncated,
        invalid, goal, counts, views, gpos, gneg, action, next, at_goal, episode_return, episode_over, outcome,
        final_task_ids, final_steps, final_return, episode_cost, cost, final_cost;
    bool goals, costs;
    rl::EnvBatch b;
    rl::StepOutputs out;

    DeviceEnvs(const cuda::ContextPtr& ctx, const cuda::DeviceEnv& env, const std::vector<i32>& ids, bool with_goals)
        : N(ids.size()), W(env.words()), NN(env.suite()->numeric_words()), L(env.label_width()), C(env.cache_schemas()), V(env.cache_view_words()),
          s(env.stream()), states(ctx, N * (W + NN) * 8, s), final_states(ctx, N * (W + NN) * 8, s), draws(ctx, N * 8, s),
          task_ids(to_device(ctx, ids, s)), steps(ctx, N * 4, s), count(ctx, N * 4, s), schema(ctx, N * 4, s),
          binding(ctx, N * L * 4, s), reward(ctx, N * 4, s), terminated(ctx, N, s), truncated(ctx, N, s),
          invalid(ctx, N, s), goal(ctx, N, s), counts(ctx, std::max<u64>(N * C, 1) * 4, s),
          views(ctx, std::max<u64>(N * V, 1) * 8, s), gpos(ctx, N * W * 8, s), gneg(ctx, N * W * 8, s),
          action(ctx, N * 8, s), next(ctx, N * 4, s), at_goal(ctx, std::max<u64>(N, 1), s),
          episode_return(ctx, N * 4, s), episode_over(ctx, N, s), outcome(ctx, N, s), final_task_ids(ctx, N * 4, s),
          final_steps(ctx, N * 4, s), final_return(ctx, N * 4, s), episode_cost(ctx, N * 4, s), cost(ctx, N * 4, s),
          final_cost(ctx, N * 4, s), goals(with_goals), costs(env.config().costs)
    {
        cuda::check(cudaMemsetAsync(draws.data(), 0, N * 8, s), "memset");
        cuda::check(cudaMemsetAsync(steps.data(), 0, N * 4, s), "memset");
        cuda::check(cudaMemsetAsync(episode_return.data(), 0, N * 4, s), "memset");
        cuda::check(cudaMemsetAsync(episode_over.data(), 0, N, s), "memset");
        cuda::check(cudaMemsetAsync(episode_cost.data(), 0, N * 4, s), "memset");
        // the views cache as a caller allocates it (torch.zeros): the env writes a row's own instance's V_i words of
        // the widest V, and the row permutation below copies whole rows
        cuda::check(cudaMemsetAsync(views.data(), 0, std::max<u64>(N * V, 1) * 8, s), "memset");
        bind();
        out = rl::StepOutputs{static_cast<f32*>(reward.data()),   static_cast<u8*>(terminated.data()),
                              static_cast<u8*>(truncated.data()), static_cast<i32*>(count.data()),
                              static_cast<u64*>(final_states.data()), static_cast<i32*>(schema.data()),
                              static_cast<i32*>(binding.data()),  L,
                              static_cast<u8*>(invalid.data()),   static_cast<u8*>(goal.data())};
        out.outcome = static_cast<u8*>(outcome.data());
        out.final_task_ids = static_cast<i32*>(final_task_ids.data());
        out.final_steps = static_cast<i32*>(final_steps.data());
        out.final_return = static_cast<f32*>(final_return.data());
        out.cost = costs ? static_cast<f32*>(cost.data()) : nullptr;
        out.final_cost = costs ? static_cast<f32*>(final_cost.data()) : nullptr;
    }

    void bind()
    {
        b = rl::EnvBatch{};
        b.states = static_cast<u64*>(states.data());
        b.rows = N;
        b.words = W;
        b.numeric_words = NN;
        b.task_ids = static_cast<i32*>(task_ids.data());
        b.goal_pos = goals ? static_cast<u64*>(gpos.data()) : nullptr;
        b.goal_neg = goals ? static_cast<u64*>(gneg.data()) : nullptr;
        b.steps = static_cast<i32*>(steps.data());
        b.draws = static_cast<u64*>(draws.data());
        b.counts = C ? static_cast<u32*>(counts.data()) : nullptr;
        b.views = V ? static_cast<u64*>(views.data()) : nullptr;
        b.at_goal = static_cast<u8*>(at_goal.data());
        b.episode_return = static_cast<f32*>(episode_return.data());
        b.episode_over = static_cast<u8*>(episode_over.data());
        b.episode_cost = costs ? static_cast<f32*>(episode_cost.data()) : nullptr;
    }

    [[nodiscard]] Snapshot snapshot() const
    {
        Snapshot v;
        v.task_ids = to_host<i32>(task_ids.data(), N, s);
        v.states = to_host<u64>(states.data(), N * (W + NN), s);
        v.final_states = to_host<u64>(final_states.data(), N * (W + NN), s);
        v.draws = to_host<u64>(draws.data(), N, s);
        v.steps = to_host<i32>(steps.data(), N, s);
        v.count = to_host<i32>(count.data(), N, s);
        v.schema = to_host<i32>(schema.data(), N, s);
        v.binding = to_host<i32>(binding.data(), N * L, s);
        v.reward = to_host<f32>(reward.data(), N, s);
        v.terminated = to_host<u8>(terminated.data(), N, s);
        v.truncated = to_host<u8>(truncated.data(), N, s);
        v.invalid = to_host<u8>(invalid.data(), N, s);
        v.goal = to_host<u8>(goal.data(), N, s);
        v.at_goal = to_host<u8>(at_goal.data(), N, s);
        v.episode_return = to_host<f32>(episode_return.data(), N, s);
        v.episode_over = to_host<u8>(episode_over.data(), N, s);
        v.outcome = to_host<u8>(outcome.data(), N, s);
        v.final_task_ids = to_host<i32>(final_task_ids.data(), N, s);
        v.final_steps = to_host<i32>(final_steps.data(), N, s);
        v.final_return = to_host<f32>(final_return.data(), N, s);
        if (costs)
        {
            v.episode_cost = to_host<f32>(episode_cost.data(), N, s);
            v.cost = to_host<f32>(cost.data(), N, s);
            v.final_cost = to_host<f32>(final_cost.data(), N, s);
        }
        if (goals)
        {
            v.gpos = to_host<u64>(gpos.data(), N * W, s);
            v.gneg = to_host<u64>(gneg.data(), N * W, s);
        }
        return v;
    }
};

/// Custom goals for every third row of a reset batch: the instance's goal without its first literal, plus a negative
/// literal of the initial state.
inline void custom_goals(Snapshot& v, u32 W)
{
    const u64 N = v.task_ids.size();
    for (u64 i = 0; i < N; i += 3)
    {
        u64* gp = v.gpos.data() + i * W;
        for (u32 w = 0; w < W; ++w)
            if (gp[w])
            {
                gp[w] &= gp[w] - 1;
                break;
            }
        const u64* s0 = v.states.data() + i * W;
        for (u32 w = 0; w < W; ++w)
            if (s0[w])
            {
                v.gneg[i * W + w] |= s0[w] & ~(s0[w] - 1);  // a literal of the initial state must go
                v.gneg[i * W + w] &= ~gp[w];
                break;
            }
    }
}

/// Actions of step t: an index in [0, count] from a hash (count itself is invalid; so is anything for count 0).
inline std::vector<i64> actions(const std::vector<i32>& count, int t)
{
    std::vector<i64> a(count.size());
    for (usize i = 0; i < count.size(); ++i)
        a[i] = static_cast<i64>(hash::mix64((static_cast<u64>(t) << 32) ^ i) % (static_cast<u64>(std::max(count[i], 0)) + 1));
    return a;
}

/// The tests' configuration: truncation after 9 steps, goal and dead-end rewards.
inline rl::EnvConfig config(u64 seed)
{
    rl::EnvConfig cfg;
    cfg.seed = seed;
    cfg.max_steps = {9};
    cfg.goal_reward = 5.0f;
    cfg.dead_end_reward = -3.0f;
    return cfg;
}

/// Whether the steps of a suite have costs (rl::StepCosts refuses e.g. a metric that is maximized).
inline bool has_step_costs(const rl::TaskSuitePtr& suite)
{
    try
    {
        const rl::StepCosts costs(suite);
        return true;
    }
    catch (const std::invalid_argument&)
    {
        return false;
    }
}

/// A step limit per instance: 3 to 9, neighbours differ, and none for every sixth instance.
inline std::vector<u32> instance_limits(u32 instances)
{
    std::vector<u32> limits(instances);
    for (u32 i = 0; i < instances; ++i)
        limits[i] = i % 6 == 5 ? 0 : 3 + (i * 5) % 7;
    return limits;
}
}  // namespace mymyr::test
