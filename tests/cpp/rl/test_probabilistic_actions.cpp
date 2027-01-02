// The actions of probabilistic tasks on the host and the env ids of the CPU pool:
//   - Task::actions_only() keeps the atom slots and the state layout of its task and holds the actions alone; it is
//     cached, and the task itself for a deterministic one;
//   - TaskTable::actions_table() expands states into exactly the rows of the determinization's expansion that are
//     actions (the first outcomes), with their labels and successors;
//   - CpuEnvPool::set_env_ids gives envs other RNG streams, restarts their draws and refuses envs with a step in flight.

#include "mymyr/formalism/task_data.hpp"
#include "mymyr/frontend/domain.hpp"
#include "mymyr/rl/expand.hpp"
#include "mymyr/rl/pool.hpp"
#include "mymyr/rl/task_table.hpp"
#include "mymyr/task/task.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>

using namespace mymyr;

namespace
{
TaskPtr probabilistic(const std::string& name, TaskOptions::Atoms atoms)
{
    const auto dir = std::filesystem::path(MYMYR_TEST_DATA_DIR) / "probabilistic";
    TaskOptions o;
    o.atoms = atoms;
    const auto domain = frontend::Domain::from_file(dir / (name + ".pddl"));
    return Task::create(*domain->instantiate_file(dir / (name + "-p1.pddl")), o);
}

TaskPtr determinized(const Task& task)
{
    formalism::TaskData data = task.data();
    data.determinized = true;
    return Task::create(data, task.options());
}

struct Rows
{
    std::vector<u64> succ;
    std::vector<i32> parent, schema, binding;
};

/// The successors of the rows with a schema below `schemas`.
Rows expanded(const rl::TaskTable& table, const std::vector<u64>& states, u32 schemas)
{
    const u32 W = table.words(), NN = table.numeric_words(), RW = W + NN, L = std::max<u32>(1, table.label_width());
    const rl::StateBatchView in{states.data(), states.size() / RW, W, 0, NN};
    rl::Expansion x;
    x.words = W;
    x.numeric_words = NN;
    x.label_width = L;
    rl::expand(table, in, nullptr, x);
    const u64 n = x.total;
    std::vector<u64> succ(std::max<u64>(n, 1) * RW);
    std::vector<i32> parent(std::max<u64>(n, 1)), schema(std::max<u64>(n, 1)), binding(std::max<u64>(n, 1) * L);
    x.capacity = n;
    x.succ = succ.data();
    x.parent = parent.data();
    x.schema = schema.data();
    x.binding = binding.data();
    rl::expand(table, in, nullptr, x);
    Rows out;
    for (u64 k = 0; k < n; ++k)
        if (static_cast<u32>(schema[k]) < schemas)
        {
            out.succ.insert(out.succ.end(), &succ[k * RW], &succ[(k + 1) * RW]);
            out.parent.push_back(parent[k]);
            out.schema.push_back(schema[k]);
            out.binding.insert(out.binding.end(), &binding[k * L], &binding[(k + 1) * L]);
        }
    return out;
}

std::vector<u64> states_of(const rl::PoolBatch& b) { return {b.states.data(), b.states.data() + b.rows * b.row_words()}; }

rl::EnvConfig config()
{
    rl::EnvConfig cfg;
    cfg.seed = 5;
    cfg.max_steps = {12};
    return cfg;
}

TEST(ProbabilisticActions, TheViewHoldsTheActionsInTheTasksLayout)
{
    for (const auto atoms : {TaskOptions::Atoms::Reachable, TaskOptions::Atoms::Dense})
        for (const char* name : {"tires", "courier", "pump"})
        {
            SCOPED_TRACE(name);
            const TaskPtr task = probabilistic(name, atoms);
            const auto view = task->actions_only();
            EXPECT_EQ(view->num_schemas(), task->num_actions());
            EXPECT_LT(view->num_schemas(), task->num_schemas());
            EXPECT_FALSE(view->is_probabilistic());
            EXPECT_EQ(view->words(), task->words());
            EXPECT_EQ(view->atoms().fluent_slots(), task->atoms().fluent_slots());
            EXPECT_EQ(view.get(), task->actions_only().get());
            EXPECT_EQ(view->actions_only().get(), view.get());
            const TaskPtr det = determinized(*task);
            EXPECT_EQ(det->actions_only().get(), det.get());
        }
}

TEST(ProbabilisticActions, TheTableExpandsTheActionsOfTheDeterminization)
{
    for (const auto atoms : {TaskOptions::Atoms::Reachable, TaskOptions::Atoms::Dense})
        for (const char* name : {"tires", "courier", "pump"})
        {
            SCOPED_TRACE(name);
            const TaskPtr task = probabilistic(name, atoms);
            const auto table = rl::TaskTable::single(task);
            const auto view = table->actions_table();
            EXPECT_EQ(view.get(), table->actions_table().get());
            EXPECT_EQ(view->words(), table->words());
            EXPECT_EQ(view->numeric_words(), table->numeric_words());
            const auto det = rl::TaskTable::single(determinized(*task));
            EXPECT_EQ(det->actions_table().get(), det.get());

            rl::CpuEnvPool pool(table, config(), 8, {.threads = 1});
            std::vector<u64> states = states_of(pool.reset(nullptr, 0, nullptr));
            for (int t = 0; t < 10; ++t)
            {
                const auto more = states_of(pool.step(nullptr, 0, rl::Actions{}, nullptr));
                states.insert(states.end(), more.begin(), more.end());
            }
            const Rows got = expanded(*view, states, view->num_schemas());
            const Rows want = expanded(*det, states, task->num_actions());
            ASSERT_FALSE(want.schema.empty());
            EXPECT_EQ(got.parent, want.parent);
            EXPECT_EQ(got.schema, want.schema);
            EXPECT_EQ(got.binding, want.binding);
            EXPECT_EQ(got.succ, want.succ);
        }
}

TEST(ProbabilisticActions, PoolEnvIdsNameTheStreams)
{
    const auto table = rl::TaskTable::single(probabilistic("tires", TaskOptions::Atoms::Dense));
    rl::CpuEnvPool pool(table, config(), 2, {.threads = 1});
    EXPECT_EQ(pool.stream_of(0), 0u);
    EXPECT_EQ(pool.stream_of(1), 1u);
    pool.reset(nullptr, 0, nullptr);
    for (int t = 0; t < 5; ++t)
        pool.step(nullptr, 0, rl::Actions{}, nullptr);

    const u32 env = 1, id = 7;
    pool.set_env_ids(&env, 1, &id);
    EXPECT_EQ(pool.stream_of(0), 0u);
    EXPECT_EQ(pool.stream_of(1), 7u);
    // env 1 now draws as env 0 of a new pool whose ids begin at 7, from draw 0
    rl::CpuEnvPool other(table, config(), 1, {.threads = 1, .first_env = 7});
    EXPECT_EQ(other.stream_of(0), 7u);
    pool.reset(&env, 1, nullptr);
    other.reset(nullptr, 0, nullptr);
    for (int t = 0; t < 30; ++t)
    {
        const auto a = pool.step(&env, 1, rl::Actions{}, nullptr);
        const auto b = other.step(nullptr, 0, rl::Actions{}, nullptr);
        EXPECT_EQ(states_of(a), states_of(b)) << "step " << t;
        EXPECT_EQ(a.schema[0], b.schema[0]) << "step " << t;
        EXPECT_EQ(a.drawn[0], b.drawn[0]) << "step " << t;
    }

    const u64 ticket = pool.send(&env, 1, rl::Actions{}, nullptr);
    EXPECT_THROW(pool.set_env_ids(&env, 1, &id), std::invalid_argument);
    pool.recv_ticket(ticket);
    pool.set_env_ids(&env, 1, &id);
}
}  // namespace
