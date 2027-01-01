// Host environments (rl/env.hpp) and the counter-based RNG (rl/rng.hpp):
//   - Philox-4x32-10 equals Random123's known-answer vectors; successor_index stays in range and is close to uniform;
//   - the random policy moves to successor rng::successor_index(seed, env, draw, count) of the canonical order
//     (rl::expand's rows and labels), with goal flags, rewards and counts as documented;
//   - truncation, autoreset (final states), goal termination along a BrFS plan given as actions, dead ends and stuck
//     environments (pegsol), invalid actions;
//   - the episodes' records (outcome, instance, steps, return) against a loop of their own, with a limit per instance;
//   - the costs of the steps against the searches' costs of the same transitions;
//   - a ThreadPool gives the same results, and an environment's trajectory does not depend on its batch.

#include "../support/suite.hpp"
#include "mymyr/core/bitset.hpp"
#include "mymyr/core/thread_pool.hpp"
#include "mymyr/formalism/text_format.hpp"
#include "mymyr/heuristics/action_costs.hpp"
#include "mymyr/rl/env.hpp"
#include "mymyr/rl/expand.hpp"
#include "mymyr/rl/rng.hpp"
#include "mymyr/rl/visited.hpp"
#include "mymyr/search/brfs.hpp"
#include "mymyr/successor/successors.hpp"
#include "mymyr/task/task.hpp"
#include "mymyr/task/workspace.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <filesystem>
#include <map>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

using namespace mymyr;
using namespace mymyr::test;

namespace
{
TaskPtr load(const std::string& name, TaskOptions::Atoms atoms = TaskOptions::Atoms::Dense)
{
    TaskOptions o;
    o.atoms = atoms;
    return Task::from_text_file(task_path(name), o);
}

/// Host arrays of a batch and of one step's outputs.
struct Batch
{
    u32 RW = 0, L = 0;
    std::vector<u64> states, final_states;
    std::vector<i32> steps, count, schema, binding;
    std::vector<u64> draws;
    std::vector<f32> reward;
    std::vector<u8> terminated, truncated, invalid, goal;
    std::vector<f32> episode_return, final_return;
    std::vector<u8> episode_over, outcome;
    std::vector<i32> final_task_ids, final_steps;
    std::vector<f32> episode_cost, cost, final_cost;  // with rl::EnvConfig::costs
    rl::EnvBatch b;
    rl::StepOutputs out;

    Batch(const rl::HostEnv& env, u64 rows, u64 first_env = 0)
    {
        RW = env.words() + env.numeric_words();
        L = std::max<u32>(1, env.suite()->label_width());
        states.assign(rows * RW, 0);
        final_states.assign(rows * RW, 0);
        steps.assign(rows, 0);
        count.assign(rows, 0);
        schema.assign(rows, 0);
        binding.assign(rows * L, 0);
        draws.assign(rows, 0);
        reward.assign(rows, 0);
        terminated.assign(rows, 0);
        truncated.assign(rows, 0);
        invalid.assign(rows, 0);
        goal.assign(rows, 0);
        episode_return.assign(rows, 0);
        final_return.assign(rows, 0);
        episode_over.assign(rows, 0);
        outcome.assign(rows, 0);
        final_task_ids.assign(rows, 0);
        final_steps.assign(rows, 0);
        b.states = states.data();
        b.rows = rows;
        b.words = env.words();
        b.numeric_words = env.numeric_words();
        b.steps = steps.data();
        b.draws = draws.data();
        b.first_env = first_env;
        b.episode_return = episode_return.data();
        b.episode_over = episode_over.data();
        out.reward = reward.data();
        out.terminated = terminated.data();
        out.truncated = truncated.data();
        out.count = count.data();
        out.final_states = final_states.data();
        out.schema = schema.data();
        out.binding = binding.data();
        out.label_width = L;
        out.invalid = invalid.data();
        out.goal = goal.data();
        out.outcome = outcome.data();
        out.final_task_ids = final_task_ids.data();
        out.final_steps = final_steps.data();
        out.final_return = final_return.data();
        if (env.config().costs)
        {
            episode_cost.assign(rows, 0);
            cost.assign(rows, 0);
            final_cost.assign(rows, 0);
            b.episode_cost = episode_cost.data();
            out.cost = cost.data();
            out.final_cost = final_cost.data();
        }
    }
    [[nodiscard]] const u64* row(u64 i) const { return states.data() + i * RW; }
};

/// The flat expansion of rows (canonical order, goal flags, labels).
struct Flat
{
    std::vector<u64> succ;
    std::vector<i32> schema, binding, offsets;
    std::vector<u8> goal;
};

/// rows are RW = W + NN words wide (NN: the table's numeric words), of instances task_ids (null: instance 0).
Flat expand_rows(const rl::TaskSuite& table, const u64* rows, u64 n, u32 RW, u32 L, const i32* task_ids = nullptr)
{
    const u32 NN = table.numeric_words(), W = RW - NN;
    Flat f;
    rl::Expansion x;
    x.words = W;
    x.numeric_words = NN;
    x.label_width = L;
    f.offsets.resize(n + 1);
    x.offsets = f.offsets.data();
    rl::expand(table, rl::StateBatchView{rows, n, W, 0, NN}, task_ids, x);
    f.succ.resize(std::max<u64>(x.total, 1) * RW);
    f.schema.resize(std::max<u64>(x.total, 1));
    f.binding.resize(std::max<u64>(x.total, 1) * L);
    f.goal.resize(std::max<u64>(x.total, 1));
    x.capacity = x.total;
    x.succ = f.succ.data();
    x.schema = f.schema.data();
    x.binding = f.binding.data();
    x.goal = f.goal.data();
    rl::expand(table, rl::StateBatchView{rows, n, W, 0, NN}, task_ids, x);
    return f;
}

/// Checks one random-policy step of rows [0, n) against rl::expand of the rows before it.
void check_random_step(const rl::HostEnv& env, const Batch& x, const std::vector<u64>& before,
                       const std::vector<u64>& draws, u64 first_env, u64 n)
{
    const rl::EnvConfig& cfg = env.config();
    const Flat f = expand_rows(*env.suite(), before.data(), n, x.RW, x.L);
    for (u64 i = 0; i < n; ++i)
    {
        const u64* previous = before.data() + i * x.RW;
        const Task& task = *env.suite()->task(0);
        if (task.is_goal(StateView{previous, x.b.words, task.numeric_words() ? previous + x.b.words : nullptr,
                                  task.numeric_words()}))
        {
            EXPECT_EQ(x.goal[i], 1);
            EXPECT_EQ(x.terminated[i], 1);
            EXPECT_EQ(x.reward[i], 0.0f);
            EXPECT_EQ(x.schema[i], -1);
            EXPECT_TRUE(std::equal(previous, previous + x.RW, x.final_states.begin() + static_cast<std::ptrdiff_t>(i * x.RW)));
            continue;
        }
        const i32 c = f.offsets[i + 1] - f.offsets[i];
        ASSERT_GT(c, 0);
        const u64 j = static_cast<u64>(f.offsets[i]) + rl::rng::successor_index(cfg.seed, first_env + i, draws[i], static_cast<u32>(c));
        EXPECT_EQ(x.draws[i], draws[i] + 1);
        EXPECT_TRUE(std::equal(f.succ.begin() + static_cast<std::ptrdiff_t>(j * x.RW),
                               f.succ.begin() + static_cast<std::ptrdiff_t>((j + 1) * x.RW),
                               x.final_states.begin() + static_cast<std::ptrdiff_t>(i * x.RW)));
        EXPECT_EQ(x.schema[i], f.schema[j]);
        for (u32 k = 0; k < x.L; ++k)
            EXPECT_EQ(x.binding[i * x.L + k], f.binding[j * x.L + k]);
        EXPECT_EQ(x.goal[i], f.goal[j]);
        EXPECT_EQ(x.invalid[i], 0);
        const Flat g = expand_rows(*env.suite(), x.final_states.data() + i * x.RW, 1, x.RW, x.L);
        const i32 c2 = g.offsets[1];
        const bool dead = !f.goal[j] && c2 == 0;
        EXPECT_EQ(x.terminated[i], f.goal[j] || dead ? 1 : 0);
        EXPECT_EQ(x.reward[i], cfg.step_reward + (f.goal[j] ? cfg.goal_reward : 0.0f) + (dead ? cfg.dead_end_reward : 0.0f));
        const bool trunc = !x.terminated[i] && cfg.limit(0) && x.truncated[i];
        if (!x.terminated[i] && !trunc)
        {
            EXPECT_EQ(x.count[i], c2);
            EXPECT_TRUE(std::equal(x.row(i), x.row(i) + x.RW, x.final_states.begin() + static_cast<std::ptrdiff_t>(i * x.RW)));
        }
        else
            EXPECT_EQ(x.count[i], static_cast<i32>(env.initial_count(0)));
    }
}
}  // namespace

TEST(Rng, PhiloxKnownAnswers)
{
    // Random123 kat_vectors: philox4x32 10
    struct Kat
    {
        std::array<u32, 4> ctr;
        std::array<u32, 2> key;
        std::array<u32, 4> out;
    };
    const Kat kats[] = {
        {{0, 0, 0, 0}, {0, 0}, {0x6627e8d5u, 0xe169c58du, 0xbc57ac4cu, 0x9b00dbd8u}},
        {{0xffffffffu, 0xffffffffu, 0xffffffffu, 0xffffffffu}, {0xffffffffu, 0xffffffffu},
         {0x408f276du, 0x41c83b0eu, 0xa20bc7c6u, 0x6d5451fdu}},
        {{0x243f6a88u, 0x85a308d3u, 0x13198a2eu, 0x03707344u}, {0xa4093822u, 0x299f31d0u},
         {0xd16cfe09u, 0x94fdccebu, 0x5001e420u, 0x24126ea1u}},
    };
    for (const Kat& k : kats)
    {
        const rl::rng::Block4 r = rl::rng::philox4x32_10(rl::rng::Block4{{k.ctr[0], k.ctr[1], k.ctr[2], k.ctr[3]}}, k.key[0], k.key[1]);
        for (u32 j = 0; j < 4; ++j)
            EXPECT_EQ(r.v[j], k.out[j]) << "word " << j;
    }
    // the draw layout: counter (draw lo, draw hi, env, purpose), key (seed lo, seed hi)
    const rl::rng::Block4 a = rl::rng::block(0x0123456789abcdefull, 7, 0x100000002ull, rl::rng::k_successor);
    const rl::rng::Block4 b = rl::rng::philox4x32_10(rl::rng::Block4{{2, 1, 7, 0}}, 0x89abcdefu, 0x01234567u);
    for (u32 j = 0; j < 4; ++j)
        EXPECT_EQ(a.v[j], b.v[j]);
}

TEST(Rng, OutcomeIndexAtTheThresholds)
{
    // outcome k takes the words from threshold k - 1 up to, not including, threshold k
    const u64 thresholds[] = {1000, 1000 + (u64{1} << 63), ~u64{0}};
    for (u32 j = 0; j < 3; ++j)
    {
        const u64 t = thresholds[j];
        EXPECT_EQ(rl::rng::outcome_index(t - 1, thresholds, 4), j) << "below threshold " << j;
        EXPECT_EQ(rl::rng::outcome_index(t, thresholds, 4), j + 1) << "at threshold " << j;
        if (t != ~u64{0})
        {
            EXPECT_EQ(rl::rng::outcome_index(t + 1, thresholds, 4), j + 1) << "above threshold " << j;
        }
    }
    EXPECT_EQ(rl::rng::outcome_index(0, thresholds, 4), 0u);
    EXPECT_EQ(rl::rng::outcome_index(~u64{0}, thresholds, 1), 0u);  // one outcome reads no threshold
    // the draw is that of the outcome purpose
    const u64 x = rl::rng::bits64(9, 4, 7, rl::rng::k_outcome);
    const u64 around[] = {x};
    EXPECT_EQ(rl::rng::outcome_draw(9, 4, 7, around, 2), 1u);
    const u64 above[] = {x + 1};
    EXPECT_EQ(rl::rng::outcome_draw(9, 4, 7, above, 2), 0u);
}

TEST(Rng, SuccessorIndexIsInRangeAndUniform)
{
    for (u32 n : {1u, 2u, 3u, 7u, 1000u, 0xFFFFFFFFu})
        for (u64 d = 0; d < 200; ++d)
            EXPECT_LT(rl::rng::successor_index(42, d % 13, d, n), n);
    EXPECT_EQ(rl::rng::below(~u64{0}, 10), 9u);
    EXPECT_EQ(rl::rng::below(0, 10), 0u);
    // 7 buckets over 70000 draws of one stream and over 70000 streams: chi-square (6 dof) well below 30
    for (int mode = 0; mode < 2; ++mode)
    {
        std::array<u64, 7> h{};
        for (u64 d = 0; d < 70000; ++d)
            ++h[mode ? rl::rng::successor_index(3, d, 0, 7) : rl::rng::successor_index(3, 0, d, 7)];
        double chi = 0;
        for (u64 c : h)
            chi += (static_cast<double>(c) - 10000.0) * (static_cast<double>(c) - 10000.0) / 10000.0;
        EXPECT_LT(chi, 30.0) << "mode " << mode;
    }
}

TEST(HostEnv, RandomPolicyFollowsTheCanonicalOrder)
{
    for (const char* name : {"gripper__prob05", "blocks__probBLOCKS-8-0", "depot__p02", "miconic-simpleadl__s10-2"})
    {
        SCOPED_TRACE(name);
        const auto task = load(name);
        rl::EnvConfig cfg;
        cfg.seed = 0x5eed;
        cfg.goal_reward = 10.0f;
        cfg.dead_end_reward = -7.0f;
        rl::HostEnv env(rl::TaskTable::single(task), cfg);
        Batch x(env, 24, 100);
        env.reset(x.b, nullptr, x.count.data());
        for (i32 c : x.count)
            ASSERT_EQ(c, static_cast<i32>(env.initial_count(0)));
        for (int t = 0; t < 30; ++t)
        {
            const std::vector<u64> before = x.states;
            const std::vector<u64> draws = x.draws;
            env.step(x.b, x.out);
            check_random_step(env, x, before, draws, 100, 24);
            for (u64 i = 0; i < 24; ++i)
                EXPECT_EQ(x.truncated[i], 0);
        }
    }
}

TEST(HostEnv, TruncationAndAutoreset)
{
    const auto task = load("blocks__probBLOCKS-8-0");
    rl::EnvConfig cfg;
    cfg.max_steps = {5};
    rl::HostEnv env(rl::TaskTable::single(task), cfg);
    Batch x(env, 16);
    env.reset(x.b);
    for (int t = 1; t <= 12; ++t)
    {
        env.step(x.b, x.out);
        for (u64 i = 0; i < 16; ++i)
        {
            EXPECT_EQ(x.terminated[i], 0);  // blocks: no dead ends, and the goal is 20+ steps away
            EXPECT_EQ(x.truncated[i], t % 5 == 0 ? 1 : 0);
            EXPECT_EQ(x.steps[i], t % 5);
            if (t % 5 == 0)
            {
                EXPECT_TRUE(std::equal(x.row(i), x.row(i) + x.RW, env.suite()->instance(0).init.begin()));
            }
        }
    }
    // without autoreset the caller resets (TorchRL's convention): states stay at the reached state
    cfg.autoreset = false;
    rl::HostEnv manual(rl::TaskTable::single(task), cfg);
    Batch y(manual, 4);
    manual.reset(y.b);
    for (int t = 0; t < 5; ++t)
        manual.step(y.b, y.out);
    std::vector<u8> mask{1, 0, 1, 0};
    for (u64 i = 0; i < 4; ++i)
    {
        EXPECT_EQ(y.truncated[i], 1);
        EXPECT_EQ(y.steps[i], 5);
        EXPECT_TRUE(std::equal(y.row(i), y.row(i) + y.RW, y.final_states.begin() + static_cast<std::ptrdiff_t>(i * y.RW)));
    }
    manual.reset(y.b, mask.data(), y.count.data());
    EXPECT_EQ(y.steps[0], 0);
    EXPECT_EQ(y.steps[1], 5);
    EXPECT_TRUE(std::equal(y.row(0), y.row(0) + y.RW, manual.suite()->instance(0).init.begin()));
}

namespace
{
/// Two atoms p and q, an action from p to q and the goal p: starting with p (atom 0) in the goal, with q (atom 1) in a
/// dead end.
TaskPtr tiny_task(u32 initial_atom)
{
    std::istringstream text("O 1\nP 2\nF 0 p\nF 0 q\nSI 0\nFI 1\n" + std::to_string(initial_atom) +
                            "\nG 1\n0 1\nA 1\na 0\nL 1\n0 1\nE 1\n0\nL 0\nF 1\n1 1\n");
    return Task::create(formalism::read_task_text(text));
}

/// The records of a batch's steps against a loop of its own: per row the instance, the steps and the sum of the rewards
/// since the last start.
struct Records
{
    std::vector<i32> task_ids, steps;
    std::vector<f32> total;
    std::vector<u8> over;
    std::array<u64, rl::k_outcomes + 1> outcomes{};

    explicit Records(const std::vector<i32>& ids)
        : task_ids(ids), steps(ids.size(), 0), total(ids.size(), 0.0f), over(ids.size(), 0)
    {
    }

    /// One step's outputs in x; `ids`: the instances after it; `absorbed`: the rows that did not count the step.
    void check(const Batch& x, const std::vector<i32>& ids, const rl::EnvConfig& cfg, const std::vector<u8>& absorbed)
    {
        for (u64 i = 0; i < ids.size(); ++i)
        {
            SCOPED_TRACE("row " + std::to_string(i));
            steps[i] += absorbed[i] ? 0 : 1;
            if (!over[i])
                total[i] += x.reward[i];
            const bool ended = x.terminated[i] || x.truncated[i];
            const u8 outcome = over[i] || !ended ? 0 : x.truncated[i] ? 3 : x.goal[i] ? 1 : 2;
            ++outcomes[outcome];
            EXPECT_EQ(x.outcome[i], outcome);
            EXPECT_EQ(x.final_task_ids[i], task_ids[i]);
            EXPECT_EQ(x.final_steps[i], steps[i]);
            EXPECT_EQ(x.final_return[i], total[i]);
            const u32 limit = cfg.limit(static_cast<u32>(task_ids[i]));
            EXPECT_EQ(x.truncated[i], !x.terminated[i] && limit && steps[i] >= static_cast<i32>(limit) ? 1 : 0);
            if (cfg.autoreset && ended)
            {
                task_ids[i] = ids[i];
                steps[i] = 0;
                total[i] = 0.0f;
            }
            else if (ended)
                over[i] = 1;
            EXPECT_EQ(ids[i], task_ids[i]);
            EXPECT_EQ(x.steps[i], steps[i]);
            EXPECT_EQ(x.episode_return[i], total[i]);
            EXPECT_EQ(x.episode_over[i], over[i]);
        }
    }
};
}  // namespace

// Three instances with a limit each, among them one that starts in its goal, and random restarts in other instances:
// the records are those of the instance that the step was taken in.
TEST(HostEnv, EpisodeRecords)
{
    const auto suite =
        rl::TaskSuite::group({load("pegsol-08-strips__p22"), load("gripper__prob05"), tiny_task(0), tiny_task(1)});
    for (bool autoreset : {true, false})
        for (bool terminal : {true, false})
        {
            SCOPED_TRACE(std::string(autoreset ? "autoreset" : "no autoreset") + (terminal ? "" : ", soft dead ends"));
            rl::EnvConfig cfg;
            cfg.seed = 3;
            cfg.autoreset = autoreset;
            cfg.dead_end_terminal = terminal;
            cfg.step_reward = -0.1f;
            cfg.goal_reward = 7.3f;
            cfg.dead_end_reward = -0.7f;
            cfg.max_steps = {9, 4, 2, 3};
            rl::HostEnv env(suite, cfg);
            const u64 N = 40;
            Batch x(env, N);
            std::vector<i32> ids(N), next(N);
            for (u64 i = 0; i < N; ++i)
                ids[i] = static_cast<i32>(i % 4);
            x.b.task_ids = ids.data();
            std::vector<u8> at_goal(N);
            x.b.at_goal = at_goal.data();
            env.reset(x.b, nullptr, x.count.data());
            Records records(ids);
            for (int t = 0; t < 60; ++t)
            {
                SCOPED_TRACE("step " + std::to_string(t));
                // absorbing rows do not count steps: goals, and terminal dead ends that cannot move
                std::vector<u8> absorbed(N);
                for (u64 i = 0; i < N; ++i)
                {
                    absorbed[i] = at_goal[i] || (terminal && x.count[i] == 0) ? 1 : 0;
                    next[i] = static_cast<i32>((i + static_cast<u64>(t)) % 4);
                }
                env.step(x.b, x.out, {}, next.data());
                records.check(x, ids, cfg, absorbed);
                if (::testing::Test::HasFailure())
                    return;
            }
            EXPECT_GT(records.outcomes[1], 0u);
            EXPECT_EQ(records.outcomes[2] > 0, terminal);
            EXPECT_GT(records.outcomes[3], 0u);
            if (!autoreset)
            {
                EXPECT_EQ(records.outcomes[1] + records.outcomes[2] + records.outcomes[3], N);  // each episode once
                const std::vector<u8> mask{1, 0, 1};
                std::vector<u8> all(N, 0);
                std::copy(mask.begin(), mask.end(), all.begin());
                env.reset(x.b, all.data());
                EXPECT_EQ(x.episode_over[0], 0);
                EXPECT_EQ(x.episode_return[0], 0.0f);
                EXPECT_EQ(x.episode_over[1], 1);
                EXPECT_EQ(x.episode_return[1], records.total[1]);
            }
        }
}

TEST(HostEnv, RecordsNeedTheirArrays)
{
    const auto table = rl::TaskTable::single(load("gripper__prob05"));
    rl::EnvConfig cfg;
    cfg.max_steps = {5};
    rl::HostEnv env(table, cfg);
    auto raises = [](rl::HostEnv& e, rl::EnvBatch b, const rl::StepOutputs& out, const std::string& what) {
        try
        {
            e.step(b, out);
            ADD_FAILURE() << "no error about " << what;
        }
        catch (const std::invalid_argument& x)
        {
            EXPECT_NE(std::string(x.what()).find(what), std::string::npos) << x.what();
        }
    };
    Batch x(env, 2);
    env.reset(x.b);
    rl::EnvBatch b = x.b;
    b.steps = nullptr;
    raises(env, b, x.out, "max_steps");
    b = x.b;
    b.episode_return = nullptr;
    raises(env, b, x.out, "episode_return");
    b = x.b;
    b.episode_over = nullptr;
    EXPECT_NO_THROW(env.step(b, x.out));  // with autoreset no episode stays over
    rl::StepOutputs out = x.out;
    out.final_return = nullptr;
    b = x.b;
    b.episode_return = nullptr;
    EXPECT_NO_THROW(env.step(b, out));
    cfg.autoreset = false;
    cfg.max_steps = {};
    rl::HostEnv manual(table, cfg);
    b = x.b;
    b.episode_over = nullptr;
    raises(manual, b, x.out, "episode_over");
    b = x.b;
    b.steps = nullptr;
    raises(manual, b, x.out, "final_steps");
    // the costs: with EnvConfig::costs only
    out = x.out;
    out.cost = x.reward.data();
    raises(env, x.b, out, "no costs");
    cfg.autoreset = true;
    cfg.costs = true;
    rl::HostEnv priced(table, cfg);
    EXPECT_NO_THROW(priced.step(x.b, x.out));
    EXPECT_NO_THROW(priced.step(x.b, out));
    out.final_cost = x.reward.data();
    raises(priced, x.b, out, "episode_cost");
    // one limit, or one per instance
    cfg.max_steps = {3, 4};
    EXPECT_THROW(rl::HostEnv(table, cfg), std::invalid_argument);
    cfg.max_steps = {0x80000000u};
    EXPECT_THROW(rl::HostEnv(table, cfg), std::invalid_argument);
    cfg.max_steps = {0x7FFFFFFFu};
    EXPECT_NO_THROW(rl::HostEnv(table, cfg));
}

TEST(HostEnv, PlanActionsReachTheGoal)
{
    for (const char* name : {"gripper__prob05", "depot__p02", "philosophers__p03-phil4"})
    {
        SCOPED_TRACE(name);
        const auto task = load(name);
        const BrfsResult r = brfs(*task, {.stop_at_goal = true});
        ASSERT_TRUE(r.solved);
        rl::EnvConfig cfg;
        cfg.goal_reward = 100.0f;
        cfg.step_reward = -1.0f;
        rl::HostEnv env(rl::TaskTable::single(task), cfg);
        Batch x(env, 3);
        env.reset(x.b);
        for (usize k = 0; k < r.plan.size(); ++k)
        {
            // the plan action's index in the canonical order of the current state
            const Flat f = expand_rows(*env.suite(), x.states.data(), 3, x.RW, x.L);
            std::vector<i64> act(3, -1);
            for (u64 i = 0; i < 3; ++i)
                for (i32 j = f.offsets[i]; j < f.offsets[i + 1]; ++j)
                {
                    bool same = f.schema[static_cast<usize>(j)] == static_cast<i32>(r.plan[k].schema.v);
                    for (usize a = 0; a < r.plan[k].binding.size() && same; ++a)
                        same = f.binding[static_cast<usize>(j) * x.L + a] == static_cast<i32>(r.plan[k].binding[a].v);
                    if (same)
                        act[i] = j - f.offsets[i];
                }
            ASSERT_GE(act[0], 0) << "plan step " << k;
            env.step(x.b, x.out, rl::Actions{act.data()});
            const bool last = k + 1 == r.plan.size();
            for (u64 i = 0; i < 3; ++i)
            {
                EXPECT_EQ(x.goal[i], last ? 1 : 0);
                EXPECT_EQ(x.terminated[i], last ? 1 : 0);
                EXPECT_EQ(x.reward[i], last ? 99.0f : -1.0f);
                EXPECT_EQ(x.schema[i], static_cast<i32>(r.plan[k].schema.v));
            }
        }
        for (u64 i = 0; i < 3; ++i)
            EXPECT_EQ(x.steps[i], 0);  // reset after the goal
    }
}

TEST(HostEnv, DeadEndsStuckAndInvalidActions)
{
    const auto task = load("pegsol-08-strips__p22");
    rl::EnvConfig cfg;
    cfg.autoreset = false;
    cfg.dead_end_reward = -50.0f;
    cfg.step_reward = -1.0f;
    rl::HostEnv env(rl::TaskTable::single(task), cfg);
    Batch x(env, 64);
    env.reset(x.b, nullptr, x.count.data());
    std::vector<u8> done(64, 0);
    u64 dead_ends = 0;
    for (int t = 0; t < 40; ++t)
    {
        const std::vector<u64> before = x.states;
        const std::vector<u8> was_done = done;
        env.step(x.b, x.out);
        for (u64 i = 0; i < 64; ++i)
        {
            if (was_done[i])
            {
                EXPECT_TRUE(std::equal(x.row(i), x.row(i) + x.RW, before.begin() + static_cast<std::ptrdiff_t>(i * x.RW)));
                EXPECT_EQ(x.terminated[i], 1);
                EXPECT_EQ(x.schema[i], -1);
                EXPECT_EQ(x.reward[i], 0.0f);
                EXPECT_EQ(x.count[i], 0);
                continue;
            }
            if (x.terminated[i] && !x.goal[i])
            {
                ++dead_ends;
                EXPECT_EQ(x.count[i], 0);
                EXPECT_EQ(x.reward[i], -51.0f);
                done[i] = 1;
            }
            else if (x.terminated[i])
                done[i] = 1;
        }
    }
    EXPECT_GT(dead_ends, 0u);
    // invalid actions: no move, not terminal, flagged
    Batch y(env, 4);
    env.reset(y.b, nullptr, y.count.data());
    const std::vector<i64> act{-1, y.count[1], 1000000, 0};
    env.step(y.b, y.out, rl::Actions{act.data()});
    for (u64 i = 0; i < 3; ++i)
    {
        EXPECT_EQ(y.invalid[i], 1);
        EXPECT_EQ(y.terminated[i], 0);
        EXPECT_EQ(y.reward[i], env.config().step_reward);
        EXPECT_EQ(y.schema[i], -1);
        EXPECT_EQ(y.steps[i], 1);
        EXPECT_TRUE(std::equal(y.row(i), y.row(i) + y.RW, env.suite()->instance(0).init.begin()));
    }
    EXPECT_EQ(y.invalid[3], 0);
    EXPECT_EQ(y.draws[0], 1u);  // the draws advance with actions too
}

TEST(HostEnv, DeadEndModes)
{
    // pegsol reaches dead ends quickly: compare the three dead-end settings on the same random trajectories
    const auto task = load("pegsol-08-strips__p22");
    const auto table = rl::TaskTable::single(task);
    rl::EnvConfig cfg;
    cfg.autoreset = false;
    cfg.dead_end_reward = -50.0f;
    rl::EnvConfig soft = cfg, none = cfg;
    soft.dead_end_terminal = false;
    none.dead_end = rl::DeadEnd::None;
    rl::HostEnv a(table, cfg), b(table, soft), c(table, none);
    Batch x(a, 32), y(b, 32), z(c, 32);
    a.reset(x.b);
    b.reset(y.b);
    c.reset(z.b);
    u64 dead = 0;
    for (int t = 0; t < 40; ++t)
    {
        a.step(x.b, x.out);
        b.step(y.b, y.out);
        c.step(z.b, z.out);
        ASSERT_EQ(x.states, y.states);  // the same moves: only termination and rewards differ
        ASSERT_EQ(x.states, z.states);
        for (u64 i = 0; i < 32; ++i)
        {
            const bool is_dead = x.terminated[i] && !x.goal[i];
            dead += is_dead ? 1 : 0;
            EXPECT_EQ(y.terminated[i], x.goal[i]);  // not terminal
            const bool stuck = is_dead && x.count[i] == 0 && x.schema[i] == -1;
            EXPECT_EQ(y.reward[i], stuck ? soft.step_reward + soft.dead_end_reward : x.reward[i]);
            EXPECT_EQ(z.terminated[i], x.goal[i]);
            EXPECT_EQ(z.reward[i], stuck ? none.step_reward : x.reward[i] - (is_dead ? cfg.dead_end_reward : 0.0f));
            if (stuck)
            {
                EXPECT_EQ(z.schema[i], -1);  // stuck: no move in any mode
            }
        }
    }
    EXPECT_GT(dead, 0u);
}

TEST(HostEnv, PoolAndBatchCompositionDoNotChangeTrajectories)
{
    for (const auto atoms : {TaskOptions::Atoms::Dense, TaskOptions::Atoms::Reachable})
    {
        const auto task = load("logistics00__probLOGISTICS-6-1", atoms);
        rl::EnvConfig cfg;
        cfg.seed = 99;
        cfg.max_steps = {17};
        const auto table = rl::TaskTable::single(task);
        rl::HostEnv a(table, cfg), b(table, cfg), c(table, cfg);
        Batch x(a, 48), y(b, 20, 0), z(c, 28, 20);
        a.reset(x.b);
        b.reset(y.b);
        c.reset(z.b);
        ThreadPool pool(4);
        for (int t = 0; t < 40; ++t)
        {
            a.step(x.b, x.out, {}, nullptr, &pool);
            b.step(y.b, y.out);
            c.step(z.b, z.out);
            ASSERT_TRUE(std::equal(y.states.begin(), y.states.end(), x.states.begin()));
            ASSERT_TRUE(std::equal(z.states.begin(), z.states.end(), x.states.begin() + 20 * x.RW));
            ASSERT_TRUE(std::equal(y.reward.begin(), y.reward.end(), x.reward.begin()));
            ASSERT_TRUE(std::equal(z.truncated.begin(), z.truncated.end(), x.truncated.begin() + 20));
            ASSERT_TRUE(std::equal(z.binding.begin(), z.binding.end(), x.binding.begin() + 20 * x.L));
        }
    }
}

TEST(HostEnv, NumericTasks)
{
    const auto task = Task::from_text_file(std::string(MYMYR_TEST_DATA_DIR) + "/numeric_tasks/cs-counters.txt");
    ASSERT_GT(task->numeric_words(), 0u);
    rl::EnvConfig cfg;
    cfg.seed = 5;
    rl::HostEnv env(rl::TaskTable::single(task), cfg);
    Batch x(env, 8);
    EXPECT_EQ(x.RW, env.words() + task->numeric_words());
    env.reset(x.b);
    for (int t = 0; t < 10; ++t)
    {
        const std::vector<u64> before = x.states;
        const std::vector<u64> draws = x.draws;
        env.step(x.b, x.out);
        check_random_step(env, x, before, draws, 0, 8);  // rows [bits | numeric slots]
    }
}

// The costs of the steps are those that the searches count for the same transitions (heuristics::ActionCosts), for
// indexed and for label actions, in every kind of objective; the episodes add them up. A task whose steps have no cost
// of their own is refused.
TEST(HostEnv, StepsCostWhatTheSearchesCount)
{
    std::vector<std::string> paths{task_path("gripper__prob05")};
    for (const auto& e : std::filesystem::directory_iterator(std::string(MYMYR_TEST_DATA_DIR) + "/numeric_tasks"))
        if (e.path().extension() == ".txt")
            paths.push_back(e.path().string());
    std::sort(paths.begin(), paths.end());
    using Kind = heuristics::ActionCosts::Kind;
    std::map<std::pair<Kind, bool>, u32> seen;  // (objective, a cost depends on the state) -> tasks
    for (const std::string& path : paths)
    {
        SCOPED_TRACE(path);
        const auto task = Task::from_text_file(path);
        const auto table = rl::TaskTable::single(task);
        const heuristics::ActionCosts costs(*task);
        rl::EnvConfig cfg;
        cfg.seed = 3;
        cfg.max_steps = {7};
        cfg.costs = true;
        try
        {
            costs.check_step_costs();
        }
        catch (const std::invalid_argument&)
        {
            EXPECT_THROW(rl::HostEnv(table, cfg), std::invalid_argument);
            continue;
        }
        ++seen[{costs.kind(), costs.step_needs_state()}];
        rl::HostEnv index(table, cfg);
        cfg.actions = rl::ActionSpace::Label;
        rl::HostEnv label(table, cfg);
        Batch x(index, 6), y(label, 6);
        index.reset(x.b);
        label.reset(y.b);
        std::vector<f32> sum(6, 0);
        const WorkspaceLease lease = task->workspace();
        for (int t = 0; t < 16; ++t)
        {
            const std::vector<u64> before = x.states;
            index.step(x.b, x.out);
            label.step(y.b, y.out, rl::Labels{x.schema.data(), x.binding.data(), x.L});
            for (usize i = 0; i < sum.size(); ++i)
            {
                f32 want = 0;
                if (x.schema[i] >= 0)
                {
                    const u64* row = before.data() + i * x.RW;
                    const u32 nn = task->numeric_words();
                    const StateView from{row, bits::trimmed_size(row, index.words()), nn ? row + index.words() : nullptr, nn};
                    std::vector<ObjectId> objects;
                    for (u32 k = 0; k < lease->successors().arity(static_cast<u32>(x.schema[i])); ++k)
                        objects.push_back(ObjectId{static_cast<u32>(x.binding[i * x.L + k])});
                    StateBuilder next;
                    const Delta d = lease->successors().apply_with_delta(
                        from, ActionLabel{SchemaId{static_cast<u32>(x.schema[i])}, objects}, next);
                    want = static_cast<f32>(costs.transition(costs.initial(from), d));
                }
                sum[i] += want;
                EXPECT_EQ(x.cost[i], want);
                EXPECT_EQ(x.final_cost[i], sum[i]);
                if (x.outcome[i])
                    sum[i] = 0;
                EXPECT_EQ(x.episode_cost[i], sum[i]);
            }
            EXPECT_EQ(x.cost, y.cost);
            EXPECT_EQ(x.final_cost, y.final_cost);
            EXPECT_EQ(x.episode_cost, y.episode_cost);
        }
    }
    EXPECT_GT((seen[{Kind::Unit, false}]), 0u);
    EXPECT_GT((seen[{Kind::TotalCost, false}]), 0u);
    EXPECT_GT((seen[{Kind::TotalCost, true}]), 0u);
    EXPECT_GT((seen[{Kind::StateMetric, true}]), 0u);
}

TEST(HostEnv, LabelsFollowIndexedTransitions)
{
    for (const char* name : {"gripper__prob05", "miconic-simpleadl__s10-2", "philosophers__p03-phil4",
                             "pegsol-08-strips__p22"})
    {
        SCOPED_TRACE(name);
        const auto table = rl::TaskTable::single(load(name));
        rl::EnvConfig cfg;
        cfg.seed = 17;
        cfg.max_steps = {9};
        cfg.step_reward = -1.0f;
        rl::HostEnv index(table, cfg);
        cfg.actions = rl::ActionSpace::Label;
        cfg.witness_pruning = true;
        rl::HostEnv label(table, cfg);
        Batch x(index, 8), y(label, 8);
        index.reset(x.b, nullptr, x.count.data());
        label.reset(y.b, nullptr, y.count.data());
        EXPECT_EQ(label.initial_count(0), index.initial_count(0) ? 1u : 0u);
        ThreadPool pool(3);
        for (int t = 0; t < 30; ++t)
        {
            index.step(x.b, x.out);
            label.step(y.b, y.out, rl::Labels{x.schema.data(), x.binding.data(), x.L}, nullptr, &pool);
            EXPECT_EQ(x.states, y.states);
            EXPECT_EQ(x.final_states, y.final_states);
            EXPECT_EQ(x.reward, y.reward);
            EXPECT_EQ(x.terminated, y.terminated);
            EXPECT_EQ(x.truncated, y.truncated);
            EXPECT_EQ(x.goal, y.goal);
            EXPECT_EQ(x.invalid, y.invalid);
            EXPECT_EQ(x.schema, y.schema);
            EXPECT_EQ(x.binding, y.binding);
            EXPECT_EQ(x.steps, y.steps);
            EXPECT_EQ(x.draws, y.draws);
            EXPECT_EQ(x.outcome, y.outcome);
            EXPECT_EQ(x.final_steps, y.final_steps);
            EXPECT_EQ(x.final_return, y.final_return);
            EXPECT_EQ(x.episode_return, y.episode_return);
            for (usize i = 0; i < x.count.size(); ++i)
                EXPECT_EQ(y.count[i], x.count[i] ? 1 : 0);
        }
    }
}

TEST(HostEnv, InvalidLabelsDoNotMove)
{
    const auto table = rl::TaskTable::single(load("blocks__probBLOCKS-8-0"));
    rl::EnvConfig cfg;
    cfg.actions = rl::ActionSpace::Label;
    cfg.step_reward = -3.0f;
    rl::HostEnv env(table, cfg);
    Batch x(env, 3);
    env.reset(x.b, nullptr, x.count.data());
    const auto before = x.states;
    const std::vector<i32> schemas{-1, 1000000, 0};
    const std::vector<i32> binding(3 * x.L, -1);
    env.step(x.b, x.out, rl::Labels{schemas.data(), binding.data(), x.L});
    EXPECT_EQ(x.states, before);
    for (usize i = 0; i < x.count.size(); ++i)
    {
        EXPECT_EQ(x.invalid[i], 1);
        EXPECT_EQ(x.reward[i], -3.0f);
        EXPECT_EQ(x.schema[i], -1);
        EXPECT_EQ(x.count[i], 1);
    }
    EXPECT_THROW(env.step(x.b, x.out), std::invalid_argument);
    EXPECT_THROW(env.step(x.b, x.out, rl::Labels{schemas.data(), binding.data(), 0}), std::invalid_argument);
    EXPECT_THROW(env.step(x.b, x.out, rl::Labels{nullptr, binding.data(), x.L}), std::invalid_argument);
    rl::HostEnv indexed(table, {});
    EXPECT_THROW(indexed.step(x.b, x.out, rl::Labels{schemas.data(), binding.data(), x.L}), std::invalid_argument);
}

TEST(Visited, ReservedKeyAndWraparound)
{
    constexpr u32 H = 8;
    std::array<u64, H> table{};
    i32 count = 0;
    EXPECT_FALSE(rl::visited_insert(table.data(), H, count, 0));
    EXPECT_TRUE(rl::visited_contains(table.data(), H, count, rl::k_visited_zero));
    EXPECT_TRUE(rl::visited_insert(table.data(), H, count, rl::k_visited_zero));
    EXPECT_EQ(count, 1);
    for (u64 key : {7, 15, 23, 31, 39})
        EXPECT_FALSE(rl::visited_insert(table.data(), H, count, key));
    EXPECT_EQ(table[7], 7);
    EXPECT_EQ(table[0], 15);
    EXPECT_EQ(table[1], 23);
    EXPECT_EQ(count, 6);
    EXPECT_FALSE(rl::visited_insert(table.data(), H, count, 47));
    EXPECT_EQ(count, 8);
    EXPECT_FALSE(rl::visited_contains(table.data(), H, count, 47));
    EXPECT_TRUE(rl::visited_contains(table.data(), H, count, 39));
    EXPECT_TRUE(rl::visited_insert(table.data(), H, count, 15));
    rl::visited_clear(table.data(), H, count);
    EXPECT_EQ(count, 0);
    EXPECT_EQ(table, (std::array<u64, H>{}));
}

TEST(Visited, TinyTableAndPadding)
{
    std::array<u64, 2> table{};
    i32 count = 0;
    EXPECT_FALSE(rl::visited_insert(table.data(), 2, count, 1));
    EXPECT_FALSE(rl::visited_insert(table.data(), 2, count, 3));
    EXPECT_EQ(count, 2);
    std::array<u64, 3> hashes{1, 3, 1};
    std::array<i32, 3> parent{0, 0, -1};
    std::array<u8, 3> mask{};
    rl::visited_mask(table.data(), &count, 2, hashes.data(), parent.data(), nullptr, 3, mask.data());
    EXPECT_EQ(mask, (std::array<u8, 3>{1, 0, 0}));
}

TEST(HostEnv, ClearVisitedOnlyReadsSelectedRows)
{
    auto task = load("gripper__prob05");
    rl::HostEnv env(rl::TaskTable::single(task), {});
    Batch x(env, 2);
    std::array<u64, 16> visited{};
    std::array<i32, 2> count{};
    std::array<i32, 2> ids{};
    std::array<i32, 2> status{};
    x.b.task_ids = ids.data();
    x.b.visited = visited.data();
    x.b.visited_count = count.data();
    x.b.visited_capacity = 8;
    x.b.visited_status = status.data();
    env.reset(x.b);
    const auto before = visited;
    ids[0] = -1;
    const std::array<u8, 2> mask{0, 1};
    EXPECT_NO_THROW(env.clear_visited(x.b, mask.data()));
    EXPECT_EQ(count[1], 1);
    EXPECT_EQ(visited, before);
}

TEST(HostEnv, RestoredRows)
{
    const std::vector<u8> small{1, 2, 3};
    const std::vector<u32> wide{10, 11, 12, 20, 21, 22, 30, 31, 32};  // 3 rows of 12 bytes
    const std::vector<i64> index{2, 0, 2, 7};
    const std::vector<u8> mask{1, 1, 0, 0};
    std::vector<u8> a(4, 9);
    std::vector<u32> b(12, 99);
    const std::vector<rl::RestoreColumn> columns{{a.data(), small.data(), 1}, {b.data(), wide.data(), 12},
                                                 {nullptr, nullptr, 0}};
    // an index outside the source raises before anything is copied, unless its row is not selected
    EXPECT_THROW(rl::restore_rows(columns, 4, 3, index.data(), nullptr), std::invalid_argument);
    const std::vector<i64> negative{0, -1, 0, 0};
    EXPECT_THROW(rl::restore_rows(columns, 4, 3, negative.data(), nullptr), std::invalid_argument);
    EXPECT_EQ(a, std::vector<u8>(4, 9));
    rl::restore_rows(columns, 4, 3, index.data(), mask.data());
    EXPECT_EQ(a, (std::vector<u8>{3, 1, 9, 9}));
    EXPECT_EQ(b, (std::vector<u32>{30, 31, 32, 10, 11, 12, 99, 99, 99, 99, 99, 99}));
    // without an index row by row
    EXPECT_THROW(rl::restore_rows(columns, 4, 3, nullptr, mask.data()), std::invalid_argument);
    rl::restore_rows(columns, 3, 3, nullptr, nullptr);
    EXPECT_EQ(a, (std::vector<u8>{1, 2, 3, 9}));
    EXPECT_TRUE(std::equal(wide.begin(), wide.end(), b.begin()));
    // rows of nothing: into none only
    rl::restore_rows(columns, 0, 0, index.data(), mask.data());
    rl::restore_rows(columns, 0, 3, nullptr, nullptr);
    EXPECT_THROW(rl::restore_rows(columns, 1, 0, index.data(), nullptr), std::invalid_argument);
    // the source is not the arrays themselves, and none is missing
    const std::vector<rl::RestoreColumn> own{{a.data(), a.data() + 1, 1}}, missing{{a.data(), nullptr, 1}};
    EXPECT_THROW(rl::restore_rows(own, 3, 3, index.data(), mask.data()), std::invalid_argument);
    EXPECT_THROW(rl::restore_rows(missing, 3, 3, nullptr, nullptr), std::invalid_argument);
}
