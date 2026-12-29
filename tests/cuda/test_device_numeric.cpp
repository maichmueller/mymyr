#include "../cpp/support/benchmarks.hpp"
#include "mymyr/core/bitset.hpp"
#include "mymyr/cuda/brfs.hpp"
#include "mymyr/cuda/astar.hpp"
#include "mymyr/cuda/generator.hpp"
#include "mymyr/cuda/gbfs.hpp"
#include "mymyr/cuda/numeric_kernels.hpp"
#include "mymyr/cuda/suite_expand.hpp"
#include "mymyr/search/best_first.hpp"
#include "mymyr/heuristics/action_costs.hpp"
#include "mymyr/cuda/expand.hpp"
#include "mymyr/cuda/env.hpp"
#include "mymyr/cuda/rollouts.hpp"
#include "mymyr/cuda/state_space.hpp"
#include "mymyr/search/parallel_rollouts.hpp"
#include "env_harness.hpp"
#include "mymyr/cuda/multi_iw.hpp"
#include "mymyr/cuda/numeric.hpp"
#include "mymyr/cuda/waits.hpp"
#include "mymyr/frontend/domain.hpp"
#include "mymyr/rl/task_arrays.hpp"
#include "mymyr/search/brfs.hpp"
#include "mymyr/search/iw.hpp"
#include "mymyr/search/goal.hpp"
#include "mymyr/successor/successors.hpp"
#include "mymyr/task/workspace.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <format>
#include <array>
#include <bit>
#include <cstdlib>
#include <filesystem>
#include <limits>
#include <string>
#include <type_traits>
#include <vector>

using namespace mymyr;
namespace
{
std::vector<std::string> numeric_tasks()
{
    std::vector<std::string> names;
    for (const auto& p : std::filesystem::directory_iterator(std::string(MYMYR_SOURCE_DIR) + "/tests/data/numeric_tasks"))
        if (p.path().extension() == ".txt") names.push_back(p.path().stem().string());
    std::sort(names.begin(), names.end());
    return names;
}

cuda::ContextPtr context()
{
    cuda::ContextOptions options;
    options.max_bytes = u64{4} << 30;
    return cuda::DeviceContext::create(0, options);
}

TaskPtr task_of(const std::string& name, const TaskOptions& options = {})
{
    return Task::from_text_file(std::string(MYMYR_SOURCE_DIR) + "/tests/data/numeric_tasks/" + name + ".txt", options);
}

std::vector<State> walks(const Task& task, u32 n = 8)
{
    const WorkspaceLease lease = task.workspace();
    Successors& successors = lease->successors();
    std::vector<State> states{task.initial_state()};
    for (u32 i = 1; i < n; ++i)
    {
        const auto actions = successors.applicable_actions(states.back().view());
        states.push_back(actions.empty() ? task.initial_state() : successors.apply(states.back().view(), actions[(i * 7) % actions.size()].label()));
    }
    return states;
}

void compare_expand(const cuda::ContextPtr& ctx, TaskPtr task, const std::vector<State>& states, bool witness, u64 chunk = 0)
{
    const auto table = rl::TaskTable::single(task);
    const u32 W = std::max<u32>(1, task->words()), NN = task->numeric_words(), RW = W + NN;
    const u32 L = std::max<u32>(1, table->label_width());
    std::vector<u64> input(states.size() * RW, 0);
    for (u64 i = 0; i < states.size(); ++i)
    {
        std::copy(states[i].words().begin(), states[i].words().end(), input.begin() + static_cast<std::ptrdiff_t>(i * RW));
        std::copy(states[i].numeric().begin(), states[i].numeric().end(), input.begin() + static_cast<std::ptrdiff_t>(i * RW + W));
    }
    cuda::DeviceBuffer din(ctx, input.size() * 8);
    cuda::check(cudaMemcpy(din.data(), input.data(), input.size() * 8, cudaMemcpyHostToDevice), "numeric input");
    cuda::DeviceExpander expander(ctx, table);
    expander.set_chunk_rows(chunk);
    const rl::ExpandOptions options{true, witness, true};
    const u64 count = expander.count({static_cast<const u64*>(din.data()), states.size(), W, RW, NN}, nullptr, options);
    for (u64 capacity : {count, count ? count / 2 : 0})
    {
        const u64 cap = std::max<u64>(capacity, 1);
        std::vector<u64> expected(cap * RW), actual(cap * RW);
        std::vector<i32> parent(cap), schema(cap), binding(cap * L), offsets(states.size() + 1);
        std::vector<u8> goal(cap);
        rl::Expansion cpu;
        cpu.capacity = capacity; cpu.words = W; cpu.numeric_words = NN; cpu.label_width = L;
        cpu.succ = expected.data(); cpu.parent = parent.data(); cpu.schema = schema.data(); cpu.binding = binding.data();
        cpu.goal = goal.data(); cpu.offsets = offsets.data();
        rl::expand(*table, {input.data(), states.size(), W, RW, NN}, nullptr, cpu, options);
        ASSERT_EQ(count, cpu.total);
        cuda::DeviceBuffer dout(ctx, cap * RW * 8), dp(ctx, cap * 4), ds(ctx, cap * 4), db(ctx, cap * L * 4),
                           dg(ctx, cap), di(ctx, offsets.size() * 4);
        rl::Expansion gpu = cpu;
        gpu.succ = static_cast<u64*>(dout.data()); gpu.parent = static_cast<i32*>(dp.data()); gpu.schema = static_cast<i32*>(ds.data());
        gpu.binding = static_cast<i32*>(db.data()); gpu.goal = static_cast<u8*>(dg.data()); gpu.offsets = static_cast<i32*>(di.data());
        expander.write(gpu);
        EXPECT_EQ(gpu.total, cpu.total); EXPECT_EQ(gpu.words_needed, cpu.words_needed);
        const u64 valid = std::min(count, capacity);
        cuda::check(cudaMemcpy(actual.data(), dout.data(), valid * RW * 8, cudaMemcpyDeviceToHost), "numeric output");
        EXPECT_TRUE(std::equal(expected.begin(), expected.begin() + static_cast<std::ptrdiff_t>(valid * RW), actual.begin()));
        auto check = [&](const auto& expected_array, const cuda::DeviceBuffer& src, u64 n)
        {
            using Value = typename std::decay_t<decltype(expected_array)>::value_type;
            std::vector<Value> got(n);
            cuda::check(cudaMemcpy(got.data(), src.data(), n * sizeof(Value), cudaMemcpyDeviceToHost), "numeric labels");
            EXPECT_TRUE(std::equal(got.begin(), got.end(), expected_array.begin()));
        };
        check(parent, dp, valid); check(schema, ds, valid); check(binding, db, valid * L); check(goal, dg, valid); check(offsets, di, offsets.size());
    }
}

class DeviceNumeric : public testing::TestWithParam<std::string> {};

TEST_P(DeviceNumeric, ExpandEqualsCpu)
{
    if (cuda::device_count() == 0) GTEST_SKIP();
    const auto ctx = context();
    for (const auto atoms : {TaskOptions::Atoms::Dense, TaskOptions::Atoms::Reachable})
        for (const auto matching : {TaskOptions::Matching::FixedOrder, TaskOptions::Matching::ForwardChecking})
            for (const auto storage : {TaskOptions::NumericStorageMode::Auto, TaskOptions::NumericStorageMode::F64})
            {
                TaskOptions options; options.atoms = atoms; options.matching = matching; options.numeric_storage = storage;
                const auto task = task_of(GetParam(), options);
                const auto states = walks(*task);
                for (bool witness : {false, true})
                    compare_expand(ctx, task, states, witness, 3);
            }
}

TEST_P(DeviceNumeric, BrfsEqualsCpu)
{
    if (cuda::device_count() == 0) GTEST_SKIP();
    const auto ctx = context();
    for (const auto storage : {TaskOptions::NumericStorageMode::Auto, TaskOptions::NumericStorageMode::F64})
    {
        TaskOptions to; to.numeric_storage = storage;
        const auto task = task_of(GetParam(), to);
        BrfsOptions cpu; cpu.max_depth = 4; cpu.fingerprint = true; cpu.stop_at_goal = false;
        const auto expected = brfs(*task, cpu);
        cuda::DeviceBrfsOptions options; options.max_depth = 4; options.fingerprint = true; options.stop_at_goal = false; options.chunk_states = 17;
        const auto actual = cuda::brfs(ctx, task, options).result;
        EXPECT_EQ(actual.states, expected.states); EXPECT_EQ(actual.generated, expected.generated);
        EXPECT_EQ(actual.expanded, expected.expanded); EXPECT_EQ(actual.num_goal_states, expected.num_goal_states);
        EXPECT_EQ(actual.fingerprint, expected.fingerprint);
    }
}

TEST_P(DeviceNumeric, IwEqualsCpu)
{
    if (cuda::device_count() == 0) GTEST_SKIP();
    const auto ctx = context();
    const auto task = task_of(GetParam());
    const auto starts = walks(*task, 4);
    for (u32 width : {1u, 2u})
    {
        cuda::MultiIwOptions options; options.max_width = width; options.budget.max_states = 20000;
        options.chunk_states = 7; options.track_reached = true;
        const auto results = cuda::multi_iw(ctx, task, starts, options);
        search::IwOptions cpu; cpu.max_width = width; cpu.control.budget.max_states = 20000;
        for (u32 i = 0; i < starts.size(); ++i)
        {
            cpu.start = starts[i];
            const auto expected = search::iw(*task, cpu);
            EXPECT_EQ(results[i].status, expected.status);
            EXPECT_EQ(results[i].plan.size(), expected.plan.size());
            if (expected.status == search::SearchStatus::Solved)
            {
                EXPECT_EQ(results[i].cost, expected.cost);
                EXPECT_EQ(results[i].goal_state, expected.goal_state);
            }
        }
    }
}

void compare_env_and_rollouts(const cuda::ContextPtr& ctx, const TaskPtr& task)
{
    const auto table = rl::TaskTable::single(task);
    for (bool autoreset : {false, true})
        for (bool custom : {false, true})
        {
            if (custom && !table->instance(0).goal_undecided.empty()) continue;  // no goal masks
            rl::EnvConfig cfg; cfg.autoreset = autoreset; cfg.max_steps = {7}; cfg.seed = 17;
            cfg.costs = test::has_step_costs(rl::TaskSuite::of(table));
            const bool fast = cuda::DeviceEnv::fast_unsupported(*rl::TaskSuite::of(table), cfg).empty();
            for (const auto path : {cuda::DeviceEnv::Path::Auto, cuda::DeviceEnv::Path::General})
            {
            if (path == cuda::DeviceEnv::Path::General && !fast) continue;  // (auto is the general path)
            SCOPED_TRACE(path == cuda::DeviceEnv::Path::Auto ? "auto" : "general");
            cuda::DeviceEnv device(ctx, table, cfg, path);
            EXPECT_EQ(device.fast(), path == cuda::DeviceEnv::Path::Auto && fast);
            rl::HostEnv host(table, cfg);
            const std::vector<i32> ids(4, 0);
            test::HostEnvs h(*table, ids, custom, cfg.costs);
            test::DeviceEnvs d(ctx, device, ids, custom);
            host.reset(h.b, nullptr, h.v.count.data());
            device.reset(d.b, nullptr, static_cast<i32*>(d.count.data()));
            EXPECT_EQ(test::to_host<u64>(d.states.data(), h.v.states.size(), d.s), h.v.states);
            for (int step = 0; step < 20; ++step)
            {
                if (step % 2)
                {
                    const auto actions = test::actions(h.v.count, step);
                    test::upload(d.action.data(), actions, d.s);
                    host.step(h.b, h.out, rl::Actions{actions.data(), nullptr});
                    device.step(d.b, d.out, rl::Actions{static_cast<const i64*>(d.action.data()), nullptr});
                }
                else
                {
                    host.step(h.b, h.out);
                    device.step(d.b, d.out);
                }
                test::expect_equal(d.snapshot(), h.v, step);
            }
            EXPECT_NO_THROW(device.check_errors());
            }
        }
    for (u32 next : {3u, ~u32{0}})
    {
        cuda::DeviceRolloutOptions options;
        options.seeds = {17, 1017, 2017, 3017};
        options.iw.max_width = 2; options.iw.max_next_layer_states = next; options.iw.budget.max_states = 20000;
        search::ParallelRolloutOptions cpu;
        cpu.seeds = options.seeds; cpu.iw.max_width = 2; cpu.max_next_layer_states = next;
        cpu.iw.control.budget.max_states = 20000; cpu.threads = 2;
        search::ParallelRolloutsResult expected;
        if (!task->numeric_slots())
            expected = search::find_rollouts_parallel(*task, cpu);
        else
            for (u64 seed : cpu.seeds)
            {
                auto iw = cpu.iw;
                iw.layers = {.kind = search::LayerOrdering::Kind::Randomized, .seed = seed,
                                  .max_next_layer_states = next};
                search::RolloutResult rollout;
                rollout.search = search::iw(*task, iw);
                expected.rollouts.push_back(std::move(rollout));
            }
        const auto actual = cuda::find_rollouts(ctx, task, options);
        ASSERT_EQ(actual.rollouts.size(), expected.rollouts.size());
        for (u32 i = 0; i < actual.rollouts.size(); ++i)
        {
            const auto& a = actual.rollouts[i]; const auto& b = expected.rollouts[i];
            EXPECT_EQ(a.search.status, b.search.status);
            EXPECT_EQ(a.search.plan.size(), b.search.plan.size());
            if (!task->numeric_slots())
            {
                EXPECT_EQ(a.reached_fluent_atoms, b.reached_fluent_atoms);
            }
            if (b.search.status == search::SearchStatus::Solved)
            {
                EXPECT_EQ(a.search.goal_state, b.search.goal_state);
                EXPECT_EQ(a.search.cost, b.search.cost);
                for (u32 k = 0; k < a.search.plan.size(); ++k)
                {
                    EXPECT_EQ(a.search.plan[k].schema, b.search.plan[k].schema);
                    EXPECT_EQ(a.search.plan[k].binding, b.search.plan[k].binding);
                }
            }
        }
    }
}

void compare_cost_programs(const cuda::ContextPtr& ctx, TaskPtr task)
{
    const auto states = walks(*task);
    for (const auto kind : {heuristics::Kind::Max, heuristics::Kind::Add, heuristics::Kind::FF})
    {
        cuda::DeviceHeuristicOptions options; options.kind = kind;
        cuda::DeviceHeuristic h(ctx, task, options);
        const auto values = h.evaluate(states);
        heuristics::Options cpu_options;
        cpu_options.kind = kind;
        const auto cpu = heuristics::make_heuristic(*task, cpu_options);
        for (u32 i = 0; i < states.size(); ++i)
            EXPECT_EQ(values[i], cpu->evaluate(states[i].view()));
    }
    if (!task->numeric_slots()) return;
    cuda::ChunkGenerator gen(ctx, task);
    if (gen.placement(false).host_count) return;
    const cudaStream_t stream = ctx->stream();
    const heuristics::ActionCosts costs(*task);
    for (const State& state : walks(*task))
    {
        const u32 W = std::max<u32>(1, task->words()) + task->numeric_slots(), L = gen.label_width();
        std::vector<u64> row(W);
        cuda::numeric::encode(*task, state.view(), row.data(), W);
        cuda::DeviceBuffer input(ctx, W * 8), control(ctx, 8);
        cuda::check(cudaMemcpyAsync(input.data(), row.data(), W * 8, cudaMemcpyHostToDevice, stream), "cost input");
        gen.begin({static_cast<const u64*>(input.data()), W, W, 1, row.data(), W}, false, true);
        gen.views(); gen.count();
        u32 count = 0;
        cuda::check(cudaMemcpyAsync(&count, gen.seg_offsets() + gen.num_schemas(), 4, cudaMemcpyDeviceToHost, stream), "cost count");
        cuda::check(cudaStreamSynchronize(stream), "cost count sync");
        if (!count) continue;
        cuda::DeviceBuffer binding(ctx, u64{count} * L * 4), schema(ctx, u64{count} * 4), parent(ctx, u64{count} * 4),
                           next(ctx, u64{count} * W * 8), pg(ctx, 8), cg(ctx, u64{count} * 8);
        cuda::lifted::Labels labels{static_cast<u32*>(binding.data()), static_cast<u32*>(schema.data()),
                                   static_cast<u32*>(parent.data()), count, L};
        gen.write(labels, static_cast<u64*>(next.data()), W);
        cuda::DeviceBuffer labelled(ctx, u64{count} * W * 8), status(ctx, u64{count} * 4), applicable(ctx, count);
        cuda::check(cudaMemsetAsync(control.data(), 0, 8, stream), "label flags");
        cuda::check(cuda::numeric::launch_labels(gen.view(), gen.parents(), gen.parent_views(),
            {static_cast<const u32*>(parent.data()), static_cast<const u32*>(schema.data()), static_cast<const u32*>(binding.data()), count, L},
            static_cast<u8*>(applicable.data()), static_cast<u64*>(labelled.data()), W, static_cast<u32*>(status.data()),
            static_cast<u32*>(control.data()), stream), "numeric ground labels");
        EXPECT_EQ(test::to_host<u8>(applicable.data(), count, stream), std::vector<u8>(count, 1));
        EXPECT_EQ(test::to_host<u32>(status.data(), count, stream), std::vector<u32>(count, 0));
        EXPECT_EQ(test::to_host<u64>(labelled.data(), u64{count} * W, stream), test::to_host<u64>(next.data(), u64{count} * W, stream));
        for (const f64 g : {0.0, -0.0, -3.25, 7.0, 0.125, 9007199254740992.0})
        {
            cuda::check(cudaMemcpyAsync(pg.data(), &g, 8, cudaMemcpyHostToDevice, stream), "cost parent metric");
            cuda::check(cudaMemsetAsync(control.data(), 0, 8, stream), "cost flags");
            cuda::check(cuda::numeric::launch_costs(gen.view(), {static_cast<u32>(costs.kind()),
                task->compiled().num.metric.begin, task->compiled().num.metric.end}, gen.parents(), gen.parent_views(), labels,
                static_cast<const f64*>(pg.data()), count, static_cast<f64*>(cg.data()), static_cast<u32*>(control.data()), stream),
                "cost programs");
            std::vector<f64> actual(count), expected;
            const WorkspaceLease lease = task->workspace();
            auto& succ = lease->successors();
            succ.prepare(state.view());
            succ.generate<false>([&](u32, const ObjectId*, const Delta& delta) { expected.push_back(costs.next(g, delta)); return true; }, false, true);
            cuda::check(cudaMemcpyAsync(actual.data(), cg.data(), u64{count} * 8, cudaMemcpyDeviceToHost, stream), "cost values");
            u32 error = 0;
            cuda::check(cudaMemcpyAsync(&error, control.data(), 4, cudaMemcpyDeviceToHost, stream), "cost error");
            cuda::check(cudaStreamSynchronize(stream), "cost sync");
            ASSERT_EQ(error, 0u); ASSERT_EQ(actual.size(), expected.size());
            for (u32 i = 0; i < count; ++i)
                EXPECT_EQ(std::bit_cast<u64>(actual[i]), std::bit_cast<u64>(expected[i])) << i << " g=" << g;
        }
    }
}

void compare_best_first(const cuda::ContextPtr& ctx, TaskPtr task, bool complete = false)
{
    const bool sanitized = std::getenv("MYMYR_TEST_SANITIZER") != nullptr;
    for (const auto h : {heuristics::Kind::Blind, heuristics::Kind::Max})
        for (const bool greedy : {false, true})
        {
            cuda::DeviceBestFirstOptions options;
            options.search.heuristic.kind = h;
            options.search.control.budget.max_expanded = sanitized && task->numeric_slots() ? 24 : 512;
            options.search.control.budget.max_states = 20000;
            const auto expected = greedy ? search::gbfs_eager(*task, options.search) : search::astar_eager(*task, options.search);
            const auto actual = greedy ? cuda::gbfs(ctx, task, options).result : cuda::astar(ctx, task, options).result;
            EXPECT_EQ(actual.status, expected.status);
            EXPECT_EQ(actual.cost, expected.cost);
            if (!task->numeric_slots()) continue;
            EXPECT_EQ(actual.plan, expected.plan);
            EXPECT_EQ(actual.goal_state, expected.goal_state);
            EXPECT_EQ(actual.stats.states, expected.stats.states);
            EXPECT_EQ(actual.stats.expanded, expected.stats.expanded);
            EXPECT_EQ(actual.stats.generated, expected.stats.generated);
        }
    if (complete && !sanitized)
    {
        cuda::DeviceBestFirstOptions options;
        options.search.heuristic.kind = heuristics::Kind::Max;
        options.search.control.budget.max_states = 2'000'000;
        const auto expected = search::astar_eager(*task, options.search);
        if (expected.status == search::SearchStatus::Solved)
        {
            const auto actual = cuda::astar(ctx, task, options).result;
            EXPECT_EQ(actual.status, expected.status);
            EXPECT_EQ(actual.cost, expected.cost);
            if (task->numeric_slots())
            {
                EXPECT_EQ(actual.plan, expected.plan);
                EXPECT_EQ(actual.goal_state, expected.goal_state);
                EXPECT_EQ(actual.stats.generated, expected.stats.generated);
            }
        }
    }
}

TEST_P(DeviceNumeric, CostsAndBestFirstEqualCpu)
{
    if (cuda::device_count() == 0) GTEST_SKIP();
    const auto ctx = context();
    for (const auto storage : {TaskOptions::NumericStorageMode::Auto, TaskOptions::NumericStorageMode::F64})
    {
        TaskOptions options; options.numeric_storage = storage;
        const auto task = task_of(GetParam(), options);
        compare_cost_programs(ctx, task);
        compare_best_first(ctx, task, storage == TaskOptions::NumericStorageMode::Auto);
    }
}

TEST_P(DeviceNumeric, EnvAndRolloutsEqualCpu)
{
    if (cuda::device_count() == 0) GTEST_SKIP();
    const auto ctx = context();
    for (const auto storage : {TaskOptions::NumericStorageMode::Auto, TaskOptions::NumericStorageMode::F64})
    {
        TaskOptions options; options.numeric_storage = storage;
        const auto task = task_of(GetParam(), options);
        // the fast path, but for schemas on the CPU fallback and axioms with numeric comparisons
        const bool general = GetParam() == "cs-block-grouping" || GetParam() == "m-refuel-adl";
        EXPECT_EQ(cuda::DeviceEnv::fast_unsupported(*rl::TaskTable::single(task), {}).empty(), !general);
        compare_env_and_rollouts(ctx, task);
    }
}

INSTANTIATE_TEST_SUITE_P(Tasks, DeviceNumeric, testing::ValuesIn(numeric_tasks()),
    [](const auto& info) { std::string name = info.param; std::replace(name.begin(), name.end(), '-', '_'); return name; });

TEST(DeviceNumericRules, CanonicalValuesAndPrograms)
{
    const auto task = task_of("cs-farmland");
    const auto arrays = rl::device_arrays(*task);
    const auto view = rl::task_view(arrays);
    const State initial = task->initial_state();
    std::vector<u64> row(task->words() + task->numeric_slots());
    cuda::numeric::encode(*task, initial.view(), row.data(), static_cast<u32>(row.size()));
    std::vector<ObjectId> binding(task->compiled().max_bind, ObjectId{0});
    const auto& n = task->compiled().num;
    const auto check = [&](const plan::NumCheck& c)
    {
        for (const auto program : {c.lhs, c.rhs})
        {
            const f64 expected = plan::eval(n, program, initial.numeric().data(), binding.data());
            const f64 actual = rl::dev::numeric_eval(view.numeric, program.begin, program.end, row.data() + task->words(),
                                                    reinterpret_cast<const u32*>(binding.data()), view.num_objects);
            EXPECT_EQ(std::bit_cast<u64>(actual), std::bit_cast<u64>(expected));
        }
    };
    for (const auto& schema : task->compiled().schemas)
        for (const auto& m : schema.pre)
        {
            for (const auto& c : m.npre) check(c);
            for (const auto& c : m.nchecks) check(c);
        }
    EXPECT_EQ(std::bit_cast<u64>(rl::dev::numeric_canonical(view.numeric, -0.0)), u64{0});
    EXPECT_EQ(std::bit_cast<u64>(rl::dev::numeric_canonical(view.numeric, -std::numeric_limits<f64>::quiet_NaN())),
              std::bit_cast<u64>(plan::canonical(n, std::numeric_limits<f64>::quiet_NaN())));
}
const char* kDomain = R"(
(define (domain nd)
 (:requirements :strips :numeric-fluents :conditional-effects :action-costs)
 (:predicates (p) (q))
 (:functions (x) (y) (z) (u) (total-cost))
 (:action inc :parameters () :precondition (and) :effect (and (increase (x) 1)))
 (:action make-p :parameters () :precondition (and) :effect (and (p) (not (q))))
 (:action inc-undefined :parameters () :precondition (and) :effect (and (increase (u) 1)))
 (:action assign-undefined :parameters () :precondition (and) :effect (and (assign (u) 1)))
 (:action assign-and-increase :parameters () :precondition (and) :effect (and (increase (x) 1) (assign (x) 2)))
 (:action two-increases :parameters () :precondition (and) :effect (and (increase (x) 1) (increase (x) 2)))
 (:action increase-decrease :parameters () :precondition (and) :effect (and (increase (x) 1) (decrease (x) 3)))
 (:action two-scales :parameters () :precondition (and) :effect (and (scale-up (y) 2) (scale-up (y) 3)))
 (:action increase-scale :parameters () :precondition (and) :effect (and (increase (y) 1) (scale-up (y) 2)))
 (:action divide-by-zero :parameters () :precondition (and) :effect (and (assign (y) (/ (x) (z)))))
 (:action ce-not-firing :parameters () :precondition (and) :effect (and (increase (x) 1) (when (p) (assign (x) 5))))
 (:action ce-firing :parameters () :precondition (and) :effect (and (increase (x) 1) (when (q) (assign (x) 5))))
 (:action ce-families :parameters () :precondition (and) :effect (and (when (p) (assign (y) 5)) (when (q) (increase (y) 1))))
 (:action ce-families-conflict :parameters () :precondition (and) :effect (and (when (q) (assign (y) 5)) (when (p) (increase (y) 1))))
 (:action fluent-cost :parameters () :precondition (and) :effect (and (increase (y) 1) (increase (total-cost) (x))))
 (:action undefined-cost :parameters () :precondition (and) :effect (and (increase (y) 1) (increase (total-cost) (u))))
 (:action assign-cost :parameters () :precondition (and) :effect (and (assign (total-cost) (+ (x) 0.125))))
 (:action decrease-cost :parameters () :precondition (and) :effect (and (decrease (total-cost) (x))))
 (:action scale-cost-up :parameters () :precondition (and) :effect (and (scale-up (total-cost) (+ (x) 0.25))))
 (:action scale-cost-down :parameters () :precondition (and) :effect (and (scale-down (total-cost) (+ (x) 0.5))))
 (:action zero-cost-divisor :parameters () :precondition (and) :effect (and (scale-down (total-cost) (z))))
 (:action conditional-cost :parameters () :precondition (and)
   :effect (and (increase (y) 1) (increase (total-cost) 1) (when (q) (increase (total-cost) 10)) (when (p) (increase (total-cost) 100))))
 (:action numeric-pre :parameters () :precondition (and (>= (x) 1)) :effect (and (increase (y) 1)))
 (:action undefined-pre :parameters () :precondition (and (>= (u) 0)) :effect (and (increase (y) 1)))
 (:action negative-zero :parameters () :precondition (and) :effect (and (assign (y) (* -1 (z)))))
 (:action nan-value :parameters () :precondition (and) :effect (and (scale-down (z) 0)))
 (:action zero :parameters () :precondition (and) :effect (and (assign (y) 0)))
)
)";

const char* kProblem = R"(
(define (problem np) (:domain nd)
 (:init (q) (= (x) 1) (= (y) 2) (= (z) 0) (= (total-cost) 0))
 (:goal (and (>= (x) 3)))
 (:metric minimize (total-cost))
)
)";

std::shared_ptr<const Task> rules_task()
{
    const auto domain = frontend::Domain::from_string(kDomain, "nd.pddl");
    return Task::create(*domain->instantiate_string(kProblem, "np.pddl"));
}

TEST(DeviceNumericRules, EffectApplicabilityAndCanonicalZeros)
{
    if (cuda::device_count() == 0) GTEST_SKIP();
    const auto ctx = context();
    const auto task = rules_task();
    compare_cost_programs(ctx, task);
    compare_expand(ctx, task, walks(*task, 16), false, 3);
    compare_expand(ctx, task, walks(*task, 16), true, 3);
}
}  // namespace

TEST(DeviceNumericRules, ExhaustiveCountsOnFiniteTasks)
{
    if (cuda::device_count() == 0) GTEST_SKIP();
    const auto ctx = context();
    for (const char* name : {"cs-counters", "cs-drone", "cs-farmland", "cs-tpp", "m-refuel-adl",
                             "m-tpp-numeric", "m-woodworking", "m-barman", "m-transport"})
    {
        const auto task = task_of(name);
        BrfsOptions cpu; cpu.fingerprint = true; cpu.stop_at_goal = false;
        const auto expected = brfs(*task, cpu);
        cuda::DeviceBrfsOptions options; options.fingerprint = true; options.chunk_states = 257;
        options.stop_at_goal = false;
        const auto actual = cuda::brfs(ctx, task, options).result;
        EXPECT_TRUE(actual.exhausted) << name;
        EXPECT_EQ(actual.states, expected.states) << name;
        EXPECT_EQ(actual.generated, expected.generated) << name;
        EXPECT_EQ(actual.num_goal_states, expected.num_goal_states) << name;
        EXPECT_EQ(actual.fingerprint, expected.fingerprint) << name;
    }
}

TEST(DeviceNumericRules, QuantizationAndTolerantComparisons)
{
    if (cuda::device_count() == 0) GTEST_SKIP();
    const auto ctx = context();
    for (bool tolerant : {false, true})
        for (f64 quantum : {0.0, 0.01})
        {
            TaskOptions options;
            options.numeric_tolerant = tolerant;
            options.numeric_quantum = quantum;
            options.numeric_storage = TaskOptions::NumericStorageMode::F64;
            const auto task = task_of("cs-sailing", options);
            compare_expand(ctx, task, walks(*task, 12), true, 3);
        }
}

class DeviceNumericPddl : public testing::TestWithParam<std::string> {};

TEST_P(DeviceNumericPddl, ExpandBrfsAndIwEqualCpu)
{
    if (cuda::device_count() == 0) GTEST_SKIP();
    const auto name = GetParam();
    std::filesystem::path domain, problem;
    for (const auto& t : test::numeric_suite())
        if (t.name == name)
            domain = t.domain, problem = t.problem;
    ASSERT_FALSE(domain.empty()) << name;
    const auto parsed = frontend::Domain::from_file(domain);
    const auto task = Task::create(*parsed->instantiate_file(problem));
    const auto ctx = context();
    const auto states = walks(*task);
    compare_env_and_rollouts(ctx, task);
    compare_cost_programs(ctx, task);
    compare_best_first(ctx, task, true);
    compare_expand(ctx, task, states, true, 3);
    BrfsOptions cpu; cpu.max_depth = 4; cpu.fingerprint = true; cpu.stop_at_goal = false;
    const auto expected = brfs(*task, cpu);
    cuda::DeviceBrfsOptions options; options.max_depth = 4; options.fingerprint = true; options.stop_at_goal = false;
    const auto actual = cuda::brfs(ctx, task, options).result;
    EXPECT_EQ(actual.states, expected.states); EXPECT_EQ(actual.generated, expected.generated);
    EXPECT_EQ(actual.num_goal_states, expected.num_goal_states); EXPECT_EQ(actual.fingerprint, expected.fingerprint);
    cuda::MultiIwOptions iw; iw.max_width = 2; iw.budget.max_states = 20000;
    const auto results = cuda::multi_iw(ctx, task, std::span(states).first(4), iw);
    search::IwOptions reference; reference.max_width = 2; reference.control.budget.max_states = 20000;
    for (u32 i = 0; i < results.size(); ++i)
    {
        reference.start = states[i];
        const auto want = search::iw(*task, reference);
        EXPECT_EQ(results[i].status, want.status); EXPECT_EQ(results[i].plan.size(), want.plan.size());
        if (want.status == search::SearchStatus::Solved)
        {
            EXPECT_EQ(results[i].cost, want.cost);
        }
    }
}

INSTANTIATE_TEST_SUITE_P(Tasks, DeviceNumericPddl, testing::ValuesIn(numeric_tasks()),
    [](const auto& info) { std::string name = info.param; std::replace(name.begin(), name.end(), '-', '_'); return name; });

// A search step expands the next open nodes with the one that the search takes: no batch or budget may show it.
TEST(DeviceNumericRules, BestFirstEqualsCpuForEveryBatchAndBudget)
{
    if (cuda::device_count() == 0) GTEST_SKIP();
    const auto ctx = context();
    for (const char* name : {"cs-counters", "cs-sailing", "m-refuel-adl"})
    {
        const auto task = task_of(name);
        for (const auto h : {heuristics::Kind::Blind, heuristics::Kind::Max})
            for (const bool greedy : {false, true})
                for (const auto& [states, expanded, depth] : std::vector<std::array<u64, 3>>{
                         {2, 1000, 1000}, {7, 1000, 1000}, {60, 1000, 1000}, {20000, 1, 1000}, {20000, 37, 1000}, {20000, 60, 2}})
                {
                    cuda::DeviceBestFirstOptions options;
                    options.search.heuristic.kind = h;
                    options.search.control.budget.max_states = states;
                    options.search.control.budget.max_expanded = expanded;
                    options.search.control.budget.max_depth = static_cast<u32>(depth);
                    const auto want = greedy ? search::gbfs_eager(*task, options.search) : search::astar_eager(*task, options.search);
                    for (const u32 batch : {1u, 3u, 64u})
                    {
                        SCOPED_TRACE(std::format("{} {} batch {} states {} expanded {} depth {}", name, greedy ? "gbfs" : "astar",
                                                 batch, states, expanded, depth));
                        options.batch = batch;
                        const auto run = greedy ? cuda::gbfs(ctx, task, options) : cuda::astar(ctx, task, options);
                        const auto& got = run.result;
                        EXPECT_EQ(got.status, want.status);
                        EXPECT_EQ(got.cost, want.cost);
                        EXPECT_EQ(got.plan, want.plan);
                        EXPECT_EQ(got.stats.states, want.stats.states);
                        EXPECT_EQ(got.stats.expanded, want.stats.expanded);
                        EXPECT_EQ(got.stats.generated, want.stats.generated);
                        EXPECT_EQ(got.evaluations, want.evaluations);
                        EXPECT_EQ(got.reopened, want.reopened);
                        EXPECT_LE(run.device.max_batch, batch);
                    }
                }
    }
}

// Errors of a node that a step expands ahead of the search are not the search's, until it takes the node.
TEST(DeviceNumericRules, ErrorsAheadOfTheSearchDoNotShow)
{
    if (cuda::device_count() == 0) GTEST_SKIP();
    const auto ctx = context();
    const auto domain = frontend::Domain::from_string(R"(
(define (domain ahead)
 (:requirements :strips :numeric-fluents)
 (:predicates (s0) (s1) (s2) (goal) (wide) (zero) (never))
 (:functions (x) (c) (d))
 (:action a0 :parameters () :precondition (s0) :effect (and (not (s0)) (s1) (increase (c) 1)))
 (:action a1 :parameters () :precondition (s1) :effect (and (not (s1)) (s2) (increase (c) 1)))
 (:action a2 :parameters () :precondition (s2) :effect (and (not (s2)) (goal) (increase (c) 1)))
 (:action widen :parameters () :precondition (s0) :effect (and (not (s0)) (wide) (assign (x) 2147483647) (increase (c) 5)))
 (:action past :parameters () :precondition (wide) :effect (and (never) (increase (x) 1)))
 (:action undo :parameters () :precondition (s0) :effect (and (not (s0)) (zero) (increase (c) 6)))
 (:action nothing :parameters () :precondition (zero) :effect (and (never) (assign (d) 0) (assign (c) 0))))
)", "ahead.pddl");
    const auto task_for = [&](const char* start, const char* goal, i32 x = 0)
    {
        return Task::create(*domain->instantiate_string(std::format(R"(
(define (problem p) (:domain ahead) (:init {} (= (x) {}) (= (c) 0) (= (d) 1)) (:goal ({})) (:metric minimize (/ (c) (d))))
)", start, x, goal), "ahead1.pddl"));
    };
    for (const u32 batch : {1u, 64u})
    {
        SCOPED_TRACE(batch);
        cuda::DeviceBestFirstOptions options;
        options.search.heuristic.kind = heuristics::Kind::Blind;
        options.batch = batch;
        const auto near = task_for("(s0)", "goal");
        const auto want = search::astar_eager(*near, options.search);
        const auto run = cuda::astar(ctx, near, options);
        ASSERT_EQ(want.status, search::SearchStatus::Solved);
        EXPECT_EQ(run.result.status, want.status);
        EXPECT_EQ(run.result.cost, 3.0);
        EXPECT_EQ(run.result.plan, want.plan);
        EXPECT_EQ(run.result.stats.states, want.stats.states);
        if (batch > 1)
        {
            EXPECT_GT(run.device.max_batch, 1u);
        }
        // the nodes that the search takes tell: by an exception here, by the status on the CPU
        const auto wide = task_for("(wide)", "never", 2147483647);
        EXPECT_EQ(search::astar_eager(*wide, options.search).status, search::SearchStatus::Failed);
        EXPECT_THROW((void)cuda::astar(ctx, wide, options), std::overflow_error);
        const auto zero = task_for("(zero)", "never");
        EXPECT_EQ(search::astar_eager(*zero, options.search).status, search::SearchStatus::Failed);
        EXPECT_THROW((void)cuda::astar(ctx, zero, options), std::domain_error);
    }
}

TEST(DeviceNumericRules, Int32OverflowIsReportedBeforeWriting)
{
    if (cuda::device_count() == 0) GTEST_SKIP();
    const auto domain = frontend::Domain::from_string(R"(
(define (domain overflow) (:requirements :strips :numeric-fluents)
 (:predicates (p))
 (:functions (x))
 (:action inc :parameters () :precondition (and) :effect (and (increase (x) 1)))
)
)", "overflow.pddl");
    const auto data = domain->instantiate_string(R"(
(define (problem overflow1) (:domain overflow)
 (:init (= (x) 2147483647)) (:goal (and (>= (x) 2147483648)))
)
)", "overflow1.pddl");
    const auto task = Task::create(*data);
    ASSERT_EQ(task->numeric_storage(), NumericStorage::I32);
    const WorkspaceLease lease = task->workspace();
    EXPECT_THROW((void)lease->successors().applicable_actions(task->initial_state().view()), std::overflow_error);
    cuda::DeviceBrfsOptions options; options.max_depth = 1;
    EXPECT_THROW((void)cuda::brfs(context(), task, options), std::overflow_error);
    TaskOptions f64; f64.numeric_storage = TaskOptions::NumericStorageMode::F64;
    const auto wide = Task::create(*data, f64);
    EXPECT_EQ(cuda::brfs(context(), wide, options).result.states, 2u);
}

TEST(DeviceNumericRules, FiniteStateSpacesEqualCpu)
{
    if (cuda::device_count() == 0) GTEST_SKIP();
    const auto ctx = context();
    for (const char* name : {"cs-counters", "cs-drone", "cs-farmland", "cs-tpp", "m-refuel-adl",
                             "m-tpp-numeric", "m-woodworking", "m-barman", "m-transport"})
        for (const auto storage : {TaskOptions::NumericStorageMode::Auto, TaskOptions::NumericStorageMode::F64})
        {
            SCOPED_TRACE(name);
            TaskOptions options; options.numeric_storage = storage;
            const auto task = task_of(name, options);
            datasets::StateSpaceOptions cpu; cpu.remove_if_unsolvable = false; cpu.threads = 2;
            const auto expected = datasets::generate_state_space(task, cpu);
            cuda::DeviceStateSpaceOptions gpu; gpu.space = cpu; gpu.chunk_states = 257;
            gpu.output = cuda::StateSpaceOutput::Both;
            const auto actual = cuda::state_space(ctx, task, gpu);
            ASSERT_EQ(actual.status, expected.status);
            ASSERT_TRUE(actual.host && actual.space && expected.space);
            const auto compare = [&](const datasets::StateSpace& a)
            {
                EXPECT_EQ(a.num_states(), expected.space->num_states());
                EXPECT_EQ(a.num_transitions(), expected.space->num_transitions());
                const auto same = [](auto x, auto y) { return std::equal(x.begin(), x.end(), y.begin(), y.end()); };
                EXPECT_TRUE(same(a.state_words(), expected.space->state_words()));
                EXPECT_TRUE(same(a.forward_offsets(), expected.space->forward_offsets()));
                EXPECT_TRUE(same(a.forward_targets(), expected.space->forward_targets()));
                EXPECT_TRUE(same(a.label_schemas(), expected.space->label_schemas()));
                EXPECT_TRUE(same(a.label_bindings(), expected.space->label_bindings()));
                EXPECT_TRUE(same(a.costs(), expected.space->costs()));
                EXPECT_TRUE(same(a.goal_flags(), expected.space->goal_flags()));
                EXPECT_TRUE(same(a.unit_goal_distances(), expected.space->unit_goal_distances()));
                EXPECT_TRUE(same(a.cost_goal_distances(), expected.space->cost_goal_distances()));
            };
            compare(*actual.host); compare(*actual.space->to_host());
            const auto table = cuda::state_spaces(ctx, rl::TaskTable::single(task), gpu);
            ASSERT_EQ(table.results.front().status, expected.status);
            ASSERT_TRUE(table.results.front().host);
            compare(*table.results.front().host);
        }
}

namespace
{
TaskPtr instance(u32 objects, TaskOptions::NumericStorageMode storage, TaskOptions::Atoms atoms)
{
    const auto domain = frontend::Domain::from_string(R"(
(define (domain levels)
 (:requirements :strips :numeric-fluents :conditional-effects :action-costs :negative-preconditions)
 (:predicates (done ?o))
 (:functions (x ?o) (total-cost))
 (:action advance :parameters (?o) :precondition (and (< (x ?o) 2))
  :effect (and (increase (x ?o) 1) (increase (total-cost) (* (+ (x ?o) 1) 0.125))
               (when (not (done ?o)) (done ?o)))))
)", "levels.pddl");
    std::string problem = "(define (problem p) (:domain levels) (:objects";
    for (u32 i = 0; i < objects; ++i) problem += " o" + std::to_string(i);
    problem += ") (:init (= (total-cost) 0)";
    for (u32 i = 0; i < objects; ++i) problem += " (= (x o" + std::to_string(i) + ") 0)";
    problem += ") (:goal (and";
    for (u32 i = 0; i < objects; ++i) problem += " (done o" + std::to_string(i) + ")";
    problem += ")) (:metric minimize (total-cost)))";
    TaskOptions options; options.numeric_storage = storage; options.atoms = atoms;
    return Task::create(*domain->instantiate_string(problem, "levels-problem.pddl"), options);
}

void mixed_expand(const cuda::ContextPtr& ctx, const rl::TaskSuitePtr& suite, const std::vector<i32>& ids)
{
    const cudaStream_t stream = ctx->stream();
    const u32 W = suite->words(), NN = suite->numeric_words(), RW = W + NN, L = suite->label_width();
    std::vector<u64> rows(ids.size() * RW);
    for (u32 i = 0; i < ids.size(); ++i)
    {
        suite->initial_row(ids[i], rows.data() + u64{i} * RW, W, NN);
        const auto states = walks(*suite->task(ids[i]), 4);
        const State& state = states[i % states.size()];
        std::fill_n(rows.data() + u64{i} * RW, RW, 0);
        std::copy(state.words().begin(), state.words().end(), rows.data() + u64{i} * RW);
        std::copy(state.numeric().begin(), state.numeric().end(), rows.data() + u64{i} * RW + W);
    }
    auto input = test::to_device(ctx, rows, stream), tids = test::to_device(ctx, ids, stream);
    cuda::SuiteExpander expander(ctx, suite); expander.set_chunk_rows(2);
    u64 count = 0;
    ASSERT_NO_THROW(count = expander.count({static_cast<const u64*>(input.data()), ids.size(), W, RW, NN}, static_cast<const i32*>(tids.data())));
    for (u64 capacity : {count, count / 2, u64{0}})
    {
        const u64 cap = std::max<u64>(capacity, 1);
        std::vector<u64> states(cap * RW, 0);
        std::vector<i32> parent(cap), schema(cap), binding(cap * L), offsets(ids.size() + 1);
        std::vector<u8> goal(cap);
        rl::Expansion cpu;
        cpu.capacity = capacity; cpu.words = W; cpu.numeric_words = NN; cpu.label_width = L;
        cpu.succ = states.data(); cpu.parent = parent.data(); cpu.schema = schema.data(); cpu.binding = binding.data();
        cpu.goal = goal.data(); cpu.offsets = offsets.data();
        rl::expand(*suite, {rows.data(), ids.size(), W, RW, NN}, ids.data(), cpu);
        ASSERT_EQ(count, cpu.total);
        auto ds = test::to_device(ctx, states, stream), dp = test::to_device(ctx, std::vector<i32>(cap), stream),
             dc = test::to_device(ctx, std::vector<i32>(cap), stream), db = test::to_device(ctx, std::vector<i32>(cap * L), stream),
             dg = test::to_device(ctx, std::vector<u8>(cap), stream), doff = test::to_device(ctx, std::vector<i32>(ids.size() + 1), stream);
        rl::Expansion gpu = cpu;
        gpu.succ = static_cast<u64*>(ds.data()); gpu.parent = static_cast<i32*>(dp.data()); gpu.schema = static_cast<i32*>(dc.data());
        gpu.binding = static_cast<i32*>(db.data()); gpu.goal = static_cast<u8*>(dg.data()); gpu.offsets = static_cast<i32*>(doff.data());
        expander.write(gpu);
        EXPECT_EQ(gpu.total, cpu.total); EXPECT_EQ(gpu.words_needed, cpu.words_needed);
        EXPECT_EQ(test::to_host<u64>(ds.data(), cap * RW, stream), states);
        if (capacity)
        {
            parent.resize(capacity); schema.resize(capacity); binding.resize(capacity * L); goal.resize(capacity);
            EXPECT_EQ(test::to_host<i32>(dp.data(), capacity, stream), parent);
            EXPECT_EQ(test::to_host<i32>(dc.data(), capacity, stream), schema);
            EXPECT_EQ(test::to_host<i32>(db.data(), capacity * L, stream), binding);
            EXPECT_EQ(test::to_host<u8>(dg.data(), capacity, stream), goal);
        }
        EXPECT_EQ(test::to_host<i32>(doff.data(), offsets.size(), stream), offsets);
        const u32 K = 8;
        for (u32 extra : {0u, 2u})
        {
            std::vector<u64> padded(ids.size() * K * (RW + extra));
            rl::PaddedExpansion hp; hp.k = K; hp.words = W + extra; hp.numeric_words = NN; hp.succ = padded.data();
            rl::pad(cpu, ids.size(), hp);
            auto pd = test::to_device(ctx, std::vector<u64>(padded.size()), stream);
            rl::PaddedExpansion gd = hp; gd.succ = static_cast<u64*>(pd.data());
            expander.pad(gpu, ids.size(), gd);
            EXPECT_EQ(gd.overflow, hp.overflow);
            EXPECT_EQ(test::to_host<u64>(pd.data(), padded.size(), stream), padded);
        }
    }
    rl::EnvConfig config; config.max_steps = {5}; config.seed = 271;
    config.costs = test::has_step_costs(suite);
    cuda::DeviceEnv device(ctx, suite, config);
    rl::HostEnv host(suite, config);
    test::HostEnvs h(*suite, ids, false, config.costs);
    test::DeviceEnvs d(ctx, device, ids, false);
    host.reset(h.b, nullptr, h.v.count.data());
    ASSERT_NO_THROW(device.reset(d.b, nullptr, static_cast<i32*>(d.count.data())));
    for (u32 step = 0; step < 30; ++step)
    {
        host.step(h.b, h.out);
        ASSERT_NO_THROW(device.step(d.b, d.out));
        test::expect_equal(d.snapshot(), h.v, step);
    }
}
}  // namespace

// The environment over numeric tables against rl::HostEnv: several instances of one domain (their numbers of objects and
// so of numeric values differ) and one instance, in a canonical and a matcher order, with and without witness pruning;
// costs that depend on the state, goals, truncation and autoresets into other instances occur.
TEST(DeviceNumericRules, EnvStepsOfNumericTablesEqualHost)
{
    if (cuda::device_count() == 0) GTEST_SKIP();
    const auto ctx = context();
    for (const auto storage : {TaskOptions::NumericStorageMode::I32, TaskOptions::NumericStorageMode::F64})
    {
        const std::vector<rl::TaskTablePtr> tables{
            rl::TaskTable::create({instance(2, storage, TaskOptions::Atoms::Dense),
                                   instance(5, storage, TaskOptions::Atoms::Dense),
                                   instance(3, storage, TaskOptions::Atoms::Dense)}),
            rl::TaskTable::single(instance(4, storage, TaskOptions::Atoms::Dense))};
        for (const auto& table : tables)
            for (u32 variant = 0; variant < 4; ++variant)
            {
                SCOPED_TRACE(std::to_string(table->size()) + " instances, variant " + std::to_string(variant));
                rl::EnvConfig cfg;
                cfg.seed = 31 + variant;
                cfg.max_steps = {9};
                cfg.costs = true;
                cfg.canonical_order = (variant & 1) == 0;
                cfg.witness_pruning = (variant & 2) != 0;
                cuda::DeviceEnv device(ctx, table, cfg);
                ASSERT_TRUE(device.fast()) << cuda::DeviceEnv::fast_unsupported(*rl::TaskSuite::of(table), cfg);
                EXPECT_EQ(device.capture_unsupported(), "");
                rl::HostEnv host(table, cfg);
                std::vector<i32> ids(384);
                for (u32 i = 0; i < ids.size(); ++i)
                    ids[i] = static_cast<i32>(i % table->size());
                test::HostEnvs h(*table, ids, false, true);
                test::DeviceEnvs d(ctx, device, ids, false);
                host.reset(h.b, nullptr, h.v.count.data());
                device.reset(d.b, nullptr, static_cast<i32*>(d.count.data()));
                u64 goals = 0, truncated = 0, invalid = 0;
                std::vector<i32> next(ids.size());
                for (int step = 0; step < 24; ++step)
                {
                    const i32* host_next = nullptr;
                    const i32* device_next = nullptr;
                    if (step % 5 == 4)
                    {
                        for (u32 i = 0; i < next.size(); ++i)
                            next[i] = static_cast<i32>((i + static_cast<u32>(step)) % table->size());
                        test::upload(d.next.data(), next, d.s);
                        host_next = next.data();
                        device_next = static_cast<const i32*>(d.next.data());
                    }
                    if (step % 2)
                    {
                        const auto actions = test::actions(h.v.count, step);
                        test::upload(d.action.data(), actions, d.s);
                        host.step(h.b, h.out, rl::Actions{actions.data(), nullptr}, host_next);
                        device.step(d.b, d.out, rl::Actions{static_cast<const i64*>(d.action.data()), nullptr}, device_next);
                    }
                    else
                    {
                        host.step(h.b, h.out, rl::Actions{}, host_next);
                        device.step(d.b, d.out, rl::Actions{}, device_next);
                    }
                    test::expect_equal(d.snapshot(), h.v, step);
                    if (::testing::Test::HasFatalFailure())
                        return;
                    for (u32 i = 0; i < ids.size(); ++i)
                    {
                        goals += h.v.goal[i];
                        truncated += h.v.truncated[i];
                        invalid += h.v.invalid[i];
                    }
                }
                EXPECT_NO_THROW(device.check_errors());
                EXPECT_GT(goals, 0u);
                EXPECT_GT(truncated, 0u);
                EXPECT_GT(invalid, 0u);
            }
    }
}

TEST(DeviceNumericRules, MixedTablesAndSuitesPreserveInstanceEncodings)
{
    if (cuda::device_count() == 0) GTEST_SKIP();
    const auto ctx = context();
    // a table holds one numeric storage; a suite holds a table per domain, each with its own
    for (const auto atoms : {TaskOptions::Atoms::Dense, TaskOptions::Atoms::Reachable})
        for (const auto storage : {TaskOptions::NumericStorageMode::I32, TaskOptions::NumericStorageMode::F64})
        {
            const auto table = rl::TaskTable::create({instance(2, storage, atoms), instance(4, storage, atoms),
                                                    instance(3, storage, atoms)});
            const std::vector<i32> ids{2, 0, 1, 2, 1, 0, 1, 2};
            ASSERT_NO_THROW(mixed_expand(ctx, rl::TaskSuite::of(table), ids));
            const auto suite = rl::TaskSuite::group({table->task(0), task_of("cs-drone"), table->task(1), task_of("m-woodworking"), table->task(2)});
            ASSERT_NO_THROW(mixed_expand(ctx, suite, {4, 1, 2, 0, 3, 1, 4, 2}));
            const std::vector<u32> search_ids{2, 0, 1, 2, 1, 0};
            std::vector<State> starts;
            for (u32 i : search_ids) starts.push_back(table->task(i)->initial_state());
            cuda::MultiIwOptions options; options.max_width = 2;
            cuda::DeviceTableIw run(ctx, table, options);
            const auto results = run.run(starts, search_ids);
            ASSERT_EQ(results.numeric_words, table->numeric_words());
            const u32 RW = table->words() + table->numeric_words();
            std::vector<u64> rows(search_ids.size() * RW);
            for (u32 i = 0; i < search_ids.size(); ++i)
                rl::TaskSuite::of(table)->initial_row(search_ids[i], rows.data() + u64{i} * RW, table->words(), table->numeric_words());
            auto ds = test::to_device(ctx, rows, ctx->stream());
            const auto device_starts = run.run({static_cast<const u64*>(ds.data()), RW, RW, static_cast<u32>(search_ids.size()), table->numeric_words()}, search_ids);
            const u32 internal_width = table->words() + 4;
            std::vector<u64> internal(search_ids.size() * internal_width);
            for (u32 i = 0; i < search_ids.size(); ++i)
                cuda::numeric::encode(*table->task(search_ids[i]), starts[i].view(), internal.data() + u64{i} * internal_width,
                                      table->words() + table->task(search_ids[i])->numeric_slots());
            auto dis = test::to_device(ctx, internal, ctx->stream());
            const auto internal_starts = run.run({static_cast<const u64*>(dis.data()), internal_width, internal_width,
                                                 static_cast<u32>(search_ids.size()), 0}, search_ids);
            for (u32 i = 0; i < starts.size(); ++i)
            {
                search::IwOptions cpu; cpu.max_width = 2;
                const auto expected = search::iw(*table->task(search_ids[i]), cpu);
                const auto actual = results.result(i, *table->task(search_ids[i]), starts[i], true);
                const auto actual_device = device_starts.result(i, *table->task(search_ids[i]), starts[i], true);
                EXPECT_EQ(actual.status, expected.status); EXPECT_EQ(actual.plan, expected.plan);
                EXPECT_EQ(actual.cost, expected.cost); EXPECT_EQ(actual.goal_state, expected.goal_state);
                EXPECT_EQ(actual_device.status, expected.status); EXPECT_EQ(actual_device.goal_state, expected.goal_state);
                EXPECT_EQ(internal_starts.result(i, *table->task(search_ids[i]), starts[i], true).goal_state, expected.goal_state);
            }
            datasets::StateSpaceOptions cpu; cpu.remove_if_unsolvable = false;
            cuda::DeviceStateSpaceOptions gpu; gpu.space = cpu; gpu.output = cuda::StateSpaceOutput::Both;
            const auto spaces = cuda::state_spaces(ctx, table, gpu);
            for (u32 i = 0; i < table->size(); ++i)
            {
                const auto expected = datasets::generate_state_space(table->task(i), cpu);
                ASSERT_TRUE(spaces.results[i].host && expected.space);
                EXPECT_EQ(spaces.results[i].host->num_states(), expected.space->num_states());
                EXPECT_EQ(spaces.results[i].host->num_transitions(), expected.space->num_transitions());
                EXPECT_TRUE(std::ranges::equal(spaces.results[i].host->state_words(), expected.space->state_words()));
                EXPECT_TRUE(std::ranges::equal(spaces.results[i].host->costs(), expected.space->costs()));
            }
        }
}

namespace
{
TaskPtr ground_goal_task(bool numeric_axiom, TaskOptions options, bool goal_ready = false)
{
    std::string domain = R"(
(define (domain steps)
 (:requirements :strips :numeric-fluents :derived-predicates :negative-preconditions)
 (:predicates (p) (q) (r) (ready))
 (:functions (x) (limit) (unknown))
 (:action first :parameters () :precondition (and (= (x) 0)) :effect (and (p) (increase (x) 1)))
 (:action second :parameters () :precondition (and (= (x) 1)) :effect (and (q) (increase (x) 1)))
 (:action third :parameters () :precondition (and (= (x) 2)) :effect (and (r) (increase (x) 1)))
 (:derived (ready) (and (p) )";
    domain += numeric_axiom ? "(>= (x) 2)" : "(q)";
    domain += ")) )";
    const auto d = frontend::Domain::from_string(domain, "steps.pddl");
    return Task::create(*d->instantiate_string(std::string(R"(
(define (problem s) (:domain steps) (:init (= (x) 0) (= (limit) 3)) (:goal (and )") + (goal_ready ? "(ready)" : "(r)") +
                                               R"()))
)", "s.pddl"), options);
}

void user_goals_equal_cpu(const cuda::ContextPtr& ctx, const TaskPtr& task,
                          const std::vector<State>& starts, const std::vector<search::GoalSpec::AtomGoal>& goals)
{
    cuda::MultiIwOptions options; options.max_width = 2; options.budget.max_states = 5000;
    options.max_searches = 2; options.chunk_states = 3;
    cuda::DeviceMultiIw run(ctx, task, options);
    const auto actual = run.run(starts, goals);
    EXPECT_EQ(actual.stats.captures, 0u);
    EXPECT_EQ(actual.stats.device_loops, 0u);
    for (u32 i = 0; i < starts.size(); ++i)
    {
        search::IwOptions cpu; cpu.max_width = 2; cpu.control.budget = options.budget; cpu.start = starts[i];
        cpu.control.goal.kind = search::GoalSpec::Kind::AnyOf; cpu.control.goal.goals = {goals[i]};
        const auto expected = search::iw(*task, cpu);
        const auto result = actual.result(i, *task, starts[i], true);
        EXPECT_EQ(result.status, expected.status); EXPECT_EQ(result.plan, expected.plan);
        EXPECT_EQ(result.goal_state, expected.goal_state); EXPECT_EQ(result.cost, expected.cost);
        ASSERT_EQ(result.passes.size(), expected.passes.size());
        for (u32 j = 0; j < result.passes.size(); ++j)
        {
            EXPECT_EQ(result.passes[j].expanded, expected.passes[j].expanded);
            EXPECT_EQ(result.passes[j].generated, expected.passes[j].generated);
        }
    }
    const u32 width = std::max<u32>(1, task->words()) + task->numeric_slots();
    std::vector<u64> rows(u64{starts.size()} * width);
    for (u32 i = 0; i < starts.size(); ++i)
        cuda::numeric::encode(*task, starts[i].view(), rows.data() + u64{i} * width, width);
    auto device_rows = test::to_device(ctx, rows, ctx->stream());
    const auto from_device = run.run({static_cast<const u64*>(device_rows.data()), width, width,
                                      static_cast<u32>(starts.size())}, goals);
    EXPECT_EQ(from_device.status, actual.status); EXPECT_EQ(from_device.goal_rows, actual.goal_rows);
    if (task->atoms().frozen())  // a table takes fixed atom slots
    {
        const auto table = rl::TaskTable::create({task, task});
        const std::vector<u32> ids{0, 1, 0, 1, 0, 1, 0, 1};
        cuda::DeviceTableIw table_run(ctx, table, options);
        const auto batched = table_run.run(starts, ids, goals);
        EXPECT_EQ(batched.status, actual.status); EXPECT_EQ(batched.plan_length, actual.plan_length);
        const auto table_device = table_run.run({static_cast<const u64*>(device_rows.data()), width, width,
                                                static_cast<u32>(starts.size())}, ids, goals);
        EXPECT_EQ(table_device.status, batched.status); EXPECT_EQ(table_device.goal_rows, batched.goal_rows);
    }
    const std::vector<u64> seeds{7, 17, 37, 47};
    const std::vector<search::GoalSpec::AtomGoal> rollout_goals(goals.begin(), goals.begin() + 4);
    for (u32 truncation : {2u, ~u32{0}})
    {
        cuda::MultiIwOptions randomized = options; randomized.max_next_layer_states = truncation;
        cuda::DeviceRollouts batch(ctx, task, randomized);
        const auto result = batch.run(seeds, nullptr, rollout_goals);
        for (u32 i = 0; i < seeds.size(); ++i)
        {
            search::IwOptions cpu; cpu.max_width = 2; cpu.control.budget = options.budget;
            cpu.control.goal.kind = search::GoalSpec::Kind::AnyOf; cpu.control.goal.goals = {rollout_goals[i]};
            cpu.layers = {.kind = search::LayerOrdering::Kind::Randomized, .seed = seeds[i], .max_next_layer_states = truncation};
            const auto expected = search::iw(*task, cpu);
            const auto actual_rollout = result.result(i, *task, task->initial_state(), true);
            EXPECT_EQ(actual_rollout.status, expected.status); EXPECT_EQ(actual_rollout.plan, expected.plan);
            EXPECT_EQ(actual_rollout.goal_state, expected.goal_state); EXPECT_EQ(actual_rollout.cost, expected.cost);
        }
    }
    const auto task_goals = run.run(starts);
    EXPECT_EQ(task_goals.status, cuda::DeviceMultiIw(ctx, task, options).run(starts).status);
}
}  // namespace

TEST(DeviceNumericRules, UserGroundGoalsEqualCpu)
{
    if (cuda::device_count() == 0) GTEST_SKIP();
    const auto ctx = context();
    for (bool numeric_axiom : {false, true})
        for (auto atoms : {TaskOptions::Atoms::Dense, TaskOptions::Atoms::Lazy})
            for (auto storage : {TaskOptions::NumericStorageMode::Auto, TaskOptions::NumericStorageMode::F64})
            {
                TaskOptions options; options.atoms = atoms; options.numeric_storage = storage;
                const auto task = ground_goal_task(numeric_axiom, options);
                cuda::ChunkGenerator generator(ctx, task);
                EXPECT_EQ(generator.device_axioms(), !numeric_axiom);
                u32 ready = 0;
                while (ready < task->data().predicates.size() && task->data().str(task->data().predicates[ready].name) != "ready") ++ready;
                ASSERT_LT(ready, task->data().predicates.size());
                std::vector<GroundCondition> conditions(8);
                conditions[0].add_constraint(*task, "(>= (x) 2)");
                conditions[1].literals = {{{PredicateId{ready}, {}}, true}};
                conditions[2].literals = {{{PredicateId{ready}, {}}, false}};
                conditions[3] = conditions[1]; conditions[3].add_constraint(*task, "(= (x) (limit))");
                conditions[4].add_constraint(*task, "(!= (+ (x) 0.125) (/ (limit) 2))");
                conditions[5].add_constraint(*task, "(> (x) (unknown))");
                conditions[6].add_constraint(*task, "(= (/ (x) 0) 0)");
                conditions[7].add_constraint(*task, "(<= (- (x)) -2)");
                std::vector<search::GoalSpec::AtomGoal> goals;
                for (const auto& condition : conditions)
                {
                    const auto goal = search::atom_goal(*task, condition);
                    ASSERT_TRUE(goal);
                    goals.push_back(*goal);
                }
                user_goals_equal_cpu(ctx, task, walks(*task), goals);
            }
}

TEST(DeviceNumericRules, UserGoalProgramLimits)
{
    if (cuda::device_count() == 0) GTEST_SKIP();
    const auto task = ground_goal_task(false, {});
    GroundCondition condition;
    std::string expression = "(x)";
    for (u32 i = 0; i < 63; ++i) expression = "(+ (x) " + expression + ")";
    condition.add_constraint(*task, "(>= " + expression + " 0)");
    const auto accepted = search::atom_goal(*task, condition);
    ASSERT_TRUE(accepted);
    const auto results = cuda::multi_iw(context(), task, std::vector<State>{task->initial_state()}, {}, std::span(&*accepted, 1));
    EXPECT_EQ(results[0].status, search::SearchStatus::Solved);
    EXPECT_TRUE(results[0].plan.empty());
    condition = GroundCondition{};
    expression = "(+ (x) " + expression + ")";
    condition.add_constraint(*task, "(>= " + expression + " 0)");
    EXPECT_TRUE(holds(*task, task->initial_state().view(), condition));
    const auto goal = search::atom_goal(*task, condition);
    ASSERT_TRUE(goal);
    EXPECT_THROW((void)cuda::multi_iw(context(), task, std::vector<State>{task->initial_state()}, {}, std::span(&*goal, 1)),
                 std::invalid_argument);
}

TEST(DeviceNumericRules, StaticFunctionGoalsWithoutFluents)
{
    if (cuda::device_count() == 0) GTEST_SKIP();
    const auto d = frontend::Domain::from_string(R"(
(define (domain constants) (:requirements :strips :numeric-fluents)
 (:predicates (p)) (:functions (limit))
 (:action set :parameters () :precondition (and) :effect (and (p))))
)", "constants.pddl");
    const auto task = Task::create(*d->instantiate_string(R"(
(define (problem c) (:domain constants) (:init (= (limit) 3)) (:goal (and (p))))
)", "c.pddl"));
    ASSERT_EQ(task->numeric_slots(), 0u);
    std::vector<search::GoalSpec::AtomGoal> goals;
    for (const char* text : {"(= (limit) 3)", "(< (limit) 0)"})
    {
        GroundCondition condition; condition.add_constraint(*task, text);
        goals.push_back(*search::atom_goal(*task, condition));
    }
    const auto results = cuda::multi_iw(context(), task, std::vector<State>(2, task->initial_state()), {}, goals);
    for (u32 i = 0; i < goals.size(); ++i)
    {
        search::IwOptions cpu; cpu.max_width = 1;
        cpu.control.goal.kind = search::GoalSpec::Kind::AnyOf; cpu.control.goal.goals = {goals[i]};
        EXPECT_EQ(results[i].status, search::iw(*task, cpu).status);
    }
}

/// Conditional numeric effects that do not fire conflict with nothing, and an assign gives an undefined value a value:
/// the reachable states of a task where both matter (counted by hand), on the device as on the CPU.
TEST(DeviceNumericRules, OnlyEffectsThatFireConflictAndAssignDefines)
{
    if (cuda::device_count() == 0) GTEST_SKIP();
    const auto domain = frontend::Domain::from_string(R"((define (domain d) (:requirements :strips :negative-preconditions
                                                            :conditional-effects :numeric-fluents)
 (:predicates (p) (q) (done)) (:functions (y) (u))
 (:action set-p :parameters () :precondition (not (p)) :effect (p))
 (:action ce :parameters () :precondition (not (done)) :effect (and (done) (when (q) (assign (y) 5)) (when (p) (increase (y) 1))))
 (:action def-u :parameters () :precondition (and) :effect (assign (u) 1))))",
                                                      "d.pddl");
    const TaskPtr task = Task::create(*domain->instantiate_string(
        "(define (problem p) (:domain d) (:init (q) (= (y) 2)) (:goal (and (done) (>= (u) 0))))", "p.pddl"));
    BrfsOptions cpu; cpu.stop_at_goal = false;
    cuda::DeviceBrfsOptions device; device.stop_at_goal = false;
    for (const BrfsResult& r : {brfs(*task, cpu), cuda::brfs(context(), task, device).result})
    {
        EXPECT_TRUE(r.exhausted);
        EXPECT_EQ(r.states, 8u);
        EXPECT_EQ(r.generated, 14u);
        EXPECT_EQ(r.num_goal_states, 2u);
    }
}

/// A goal literal over an atom no state holds (no effect adds it, the initial state lacks it): negative, it always
/// holds; positive, no state is a goal. Device breadth-first search, A* and state space agree with the CPU.
TEST(DeviceGoals, AtomsNoStateHolds)
{
    if (cuda::device_count() == 0) GTEST_SKIP();
    const auto ctx = context();
    const auto domain = frontend::Domain::from_string(R"((define (domain d) (:requirements :strips :negative-preconditions)
 (:predicates (f ?x) (g ?x))
 (:action set :parameters (?x) :precondition (g ?x) :effect (f ?x))))",
                                                      "d.pddl");
    for (const auto& [goal, goals] : {std::pair{"(and (f a) (not (f b)))", 1u}, std::pair{"(and (f a) (f b))", 0u}})
    {
        SCOPED_TRACE(goal);
        const TaskPtr task = Task::create(*domain->instantiate_string(
            std::string("(define (problem p) (:domain d) (:objects a b) (:init (g a)) (:goal ") + goal + "))", "p.pddl"));
        cuda::DeviceBrfsOptions whole; whole.stop_at_goal = false;
        const BrfsResult r = cuda::brfs(ctx, task, whole).result;
        EXPECT_TRUE(r.exhausted);
        EXPECT_EQ(r.states, 2u);
        EXPECT_EQ(r.num_goal_states, goals);
        const search::BestFirstResult cpu = search::astar_eager(*task);
        const cuda::DeviceBestFirstResult a = cuda::astar(ctx, task, {});
        EXPECT_EQ(a.result.status, cpu.status);
        EXPECT_EQ(a.result.status, goals ? search::SearchStatus::Solved : search::SearchStatus::Unsolvable);
        cuda::DeviceStateSpaceOptions o; o.space.remove_if_unsolvable = false; o.output = cuda::StateSpaceOutput::Host;
        const cuda::DeviceStateSpaceResult s = cuda::state_space(ctx, task, o);
        ASSERT_EQ(s.status, search::SearchStatus::Exhausted);
        ASSERT_TRUE(s.host);
        EXPECT_EQ(s.host->num_states(), 2u);
        EXPECT_EQ(s.host->num_goal_states(), goals);
    }
}

/// Numeric conditions and effects in a task without numeric state values (its fluent function has no value and no
/// assign effect, the other one is static): the device refuses the task instead of ignoring them. With an assign
/// effect the function has a slot, and the device runs the task as the CPU does.
/// An action whose total-cost effect has no value is not applicable: in every expansion, search, state space and
/// environment of the device as on the CPU, whether the static preconditions say it (the environment keeps its fast
/// path) or only the state (the schema runs on the CPU).
TEST(DeviceNumericRules, ActionsWithoutACostAreNotApplicable)
{
    if (cuda::device_count() == 0) GTEST_SKIP();
    const auto ctx = context();
    auto trip = [](const std::string& effect)
    {
        const auto domain = frontend::Domain::from_string(
            "(define (domain trip) (:requirements :strips :typing :numeric-fluents :conditional-effects :action-costs)"
            " (:types place)"
            " (:predicates (at ?p - place) (road ?a ?b - place) (wet ?p - place) (seen ?p - place))"
            " (:functions (total-cost) (toll ?a ?b - place))"
            " (:action go :parameters (?a ?b - place) :precondition (and (at ?a) (road ?a ?b))"
            " :effect (and (at ?b) (not (at ?a)) (seen ?b) " + effect + "))"
            " (:action rain :parameters (?p - place) :precondition (at ?p) :effect (wet ?p)))",
            "d.pddl");
        std::string init;
        for (u32 a = 0; a < 5; ++a)
            for (u32 b = 0; b < 5; ++b)
                if (a != b)
                {
                    const std::string pair = " l" + std::to_string(a) + " l" + std::to_string(b);
                    init += " (road" + pair + ")";
                    if ((a * 3 + b) % 4)  // the other roads have no toll
                        init += " (= (toll" + pair + ") " + std::to_string((a + b) % 3) + ")";
                }
        return Task::create(*domain->instantiate_string("(define (problem p) (:domain trip) (:objects l0 l1 l2 l3 l4 - place)"
                                                        " (:init (at l0) (= (total-cost) 0)" + init +
                                                            ") (:goal (and (seen l1) (seen l2) (seen l3) (seen l4))))",
                                                        "p.pddl"));
    };
    struct Case
    {
        const char* name;
        const char* effect;
        bool fast;
        bool integral = false;  // what the device's A* takes
    };
    for (const Case& c : {Case{"a toll", "(increase (total-cost) (toll ?a ?b))", true, true},
                          Case{"a divisor", "(increase (total-cost) (/ 2 (toll ?a ?b)))", true},
                          Case{"a conditional toll", "(when (wet ?b) (increase (total-cost) (toll ?a ?b)))", false}})
    {
        SCOPED_TRACE(c.name);
        const TaskPtr task = trip(c.effect);
        ASSERT_EQ(task->numeric_slots(), 0u);
        EXPECT_EQ(cuda::ChunkGenerator::place(*task, false).host_count, c.fast ? 0u : 1u);
        for (const bool witness : {false, true})
            compare_expand(ctx, task, walks(*task, 24), witness);
        BrfsOptions cpu; cpu.stop_at_goal = false;
        cuda::DeviceBrfsOptions device; device.stop_at_goal = false;
        const BrfsResult want = brfs(*task, cpu), got = cuda::brfs(ctx, task, device).result;
        ASSERT_TRUE(want.exhausted);
        EXPECT_EQ(got.states, want.states);
        EXPECT_EQ(got.generated, want.generated);
        EXPECT_EQ(got.num_goal_states, want.num_goal_states);
        if (c.integral)
        {
            const auto a = search::astar_eager(*task);
            const auto b = cuda::astar(ctx, task);
            ASSERT_EQ(a.status, search::SearchStatus::Solved) << a.message;
            EXPECT_EQ(b.result.status, a.status) << b.result.message;
            EXPECT_EQ(b.result.cost, a.cost);
        }
        rl::EnvConfig config;
        EXPECT_EQ(cuda::DeviceEnv(ctx, rl::TaskTable::single(task), config).fast(), c.fast);
        compare_env_and_rollouts(ctx, task);
    }
}

TEST(DeviceNumericRules, NumericSemanticsWithoutSlotsAreRefused)
{
    if (cuda::device_count() == 0) GTEST_SKIP();
    const auto ctx = context();
    const std::string actions = R"(
 (:action a :parameters (?x) :precondition (>= (w ?x) 1) :effect (f ?x))
 (:action b :parameters (?x) :precondition (>= (c) 1) :effect (f ?x))
 (:action e :parameters (?x) :precondition (and (f ?x) (< (c) 2)) :effect (and (not (f ?x)) (increase (c) 1))))";
    auto make = [&](const std::string& extra)
    {
        const auto domain = frontend::Domain::from_string(
            "(define (domain d) (:requirements :strips :numeric-fluents) (:predicates (f ?x)) (:functions (w ?x) (c))" +
                extra + actions + ")",
            "d.pddl");
        return Task::create(*domain->instantiate_string(
            "(define (problem p) (:domain d) (:objects a b) (:init (= (w a) 1) (= (w b) 0)) (:goal (f b)))", "p.pddl"));
    };
    const TaskPtr slotless = make("");
    ASSERT_EQ(slotless->numeric_slots(), 0u);
    EXPECT_EQ(brfs(*slotless).states, 2u);
    EXPECT_NE(cuda::ChunkGenerator::unsupported(*slotless).find("numeric conditions or effects"), std::string::npos);
    EXPECT_THROW((void) cuda::brfs(ctx, slotless, {}), std::invalid_argument);
    // c only grows from the value reset gives it, up to 2: a finite state space
    const TaskPtr assigned = make(" (:action reset :parameters () :precondition (and) :effect (assign (c) 0))");
    ASSERT_EQ(assigned->numeric_slots(), 1u);
    BrfsOptions bounded; bounded.max_states = 1000; bounded.stop_at_goal = false;
    const BrfsResult cpu = brfs(*assigned, bounded);
    ASSERT_TRUE(cpu.exhausted);
    cuda::DeviceBrfsOptions device_bounded; device_bounded.max_states = 1000; device_bounded.stop_at_goal = false;
    const BrfsResult device = cuda::brfs(ctx, assigned, device_bounded).result;
    EXPECT_TRUE(device.exhausted);
    EXPECT_EQ(device.states, cpu.states);
    EXPECT_EQ(device.generated, cpu.generated);
    EXPECT_EQ(device.num_goal_states, cpu.num_goal_states);
}

namespace
{
/// The derived words and goal flags of the device expand against rl::expand over `states` of a numeric task, flat
/// (full and clipped capacity) and padded.
void expect_derived_equal_host(const cuda::ContextPtr& ctx, const TaskPtr& task, const std::vector<State>& states)
{
    const auto table = rl::TaskTable::single(task);
    const u32 W = std::max<u32>(1, task->words()), NN = task->numeric_words(), RW = W + NN, DW = table->derived_words();
    const u32 L = std::max<u32>(1, table->label_width()), N = static_cast<u32>(states.size()), K = 4;
    ASSERT_GT(DW, 0u);
    std::vector<u64> input(u64{N} * RW, 0);
    for (u64 i = 0; i < N; ++i)
    {
        std::copy(states[i].words().begin(), states[i].words().end(), input.begin() + static_cast<std::ptrdiff_t>(i * RW));
        std::copy(states[i].numeric().begin(), states[i].numeric().end(), input.begin() + static_cast<std::ptrdiff_t>(i * RW + W));
    }
    cuda::DeviceBuffer din(ctx, input.size() * 8);
    cuda::check(cudaMemcpy(din.data(), input.data(), input.size() * 8, cudaMemcpyHostToDevice), "numeric input");
    cuda::DeviceExpander expander(ctx, table);
    const rl::StateBatchView device_in{static_cast<const u64*>(din.data()), N, W, RW, NN};
    const u64 count = expander.count(device_in, nullptr, {});
    for (u64 capacity : {count, count / 2})
    {
        const u64 cap = std::max<u64>(capacity, 1);
        std::vector<u64> succ(cap * RW), derived(cap * DW);
        std::vector<i32> parent(cap), schema(cap), binding(cap * L), offsets(N + 1);
        std::vector<u8> goal(cap);
        rl::Expansion host;
        host.capacity = capacity; host.words = W; host.numeric_words = NN; host.label_width = L;
        host.succ = succ.data(); host.parent = parent.data(); host.schema = schema.data(); host.binding = binding.data();
        host.goal = goal.data(); host.offsets = offsets.data(); host.derived = derived.data(); host.derived_words = DW;
        rl::expand(*table, {input.data(), N, W, RW, NN}, nullptr, host, {});
        ASSERT_EQ(host.total, count);
        cuda::DeviceBuffer dsucc(ctx, cap * RW * 8), dparent(ctx, cap * 4), dschema(ctx, cap * 4), dbinding(ctx, cap * L * 4),
                           dgoal(ctx, cap), doffsets(ctx, offsets.size() * 4), dderived(ctx, cap * DW * 8);
        rl::Expansion device = host;
        device.succ = static_cast<u64*>(dsucc.data()); device.parent = static_cast<i32*>(dparent.data());
        device.schema = static_cast<i32*>(dschema.data()); device.binding = static_cast<i32*>(dbinding.data());
        device.goal = static_cast<u8*>(dgoal.data()); device.offsets = static_cast<i32*>(doffsets.data());
        device.derived = static_cast<u64*>(dderived.data());
        expander.write(device);
        const u64 valid = std::min(count, capacity);
        auto equal = [&](const auto& expected, const cuda::DeviceBuffer& src, u64 n)
        {
            using Value = typename std::decay_t<decltype(expected)>::value_type;
            std::vector<Value> got(n);
            cuda::check(cudaMemcpy(got.data(), src.data(), n * sizeof(Value), cudaMemcpyDeviceToHost), "readback");
            EXPECT_TRUE(std::equal(got.begin(), got.end(), expected.begin()));
        };
        equal(succ, dsucc, valid * RW);
        equal(goal, dgoal, valid);
        equal(derived, dderived, valid * DW);
        equal(offsets, doffsets, offsets.size());
        if (capacity != count)
            continue;
        // the padded view
        std::vector<u64> padded_succ(u64{N} * K * RW), padded_derived(u64{N} * K * DW, 0x77);
        std::vector<u8> padded_goal(u64{N} * K);
        rl::PaddedExpansion padded;
        padded.k = K; padded.words = W; padded.numeric_words = NN; padded.label_width = L;
        padded.succ = padded_succ.data(); padded.goal = padded_goal.data();
        padded.derived = padded_derived.data(); padded.derived_words = DW;
        rl::pad(host, N, padded);
        cuda::DeviceBuffer psucc(ctx, padded_succ.size() * 8), pgoal(ctx, padded_goal.size()), pderived(ctx, padded_derived.size() * 8);
        rl::PaddedExpansion on_device = padded;
        on_device.succ = static_cast<u64*>(psucc.data()); on_device.goal = static_cast<u8*>(pgoal.data());
        on_device.derived = static_cast<u64*>(pderived.data());
        expander.pad(device, N, on_device);
        EXPECT_EQ(on_device.overflow, padded.overflow);
        equal(padded_succ, psucc, padded_succ.size());
        equal(padded_goal, pgoal, padded_goal.size());
        equal(padded_derived, pderived, padded_derived.size());
    }
}
}  // namespace

TEST(DeviceExpandDerived, NumericTasksWithAxiomsEqualHost)
{
    if (cuda::device_count() == 0) GTEST_SKIP();
    const auto ctx = context();
    for (bool numeric_axiom : {false, true})
        for (bool goal_ready : {false, true})
        {
            SCOPED_TRACE(std::string(numeric_axiom ? "numeric axiom" : "classical axiom") + (goal_ready ? ", derived goal" : ", plain goal"));
            const auto task = ground_goal_task(numeric_axiom, {}, goal_ready);
            // an axiom with a numeric condition has no device kernel: the derived words are evaluated on the CPU
            EXPECT_EQ(cuda::ChunkGenerator(ctx, task).device_axioms(), !numeric_axiom);
            expect_derived_equal_host(ctx, task, walks(*task, 6));
        }
}

// ------------------------------------------------------------------------------------------------ asynchronous

namespace
{
/// The rows [N, W + NN] of walks of every instance of a table, the instances interleaved, and their task ids.
struct Batch
{
    std::vector<u64> rows;
    std::vector<i32> ids;
};

Batch table_walks(const rl::TaskTable& table, u32 steps)
{
    const u32 W = table.words(), RW = W + table.numeric_words();
    std::vector<std::vector<State>> walked;
    for (u32 i = 0; i < table.size(); ++i)
        walked.push_back(walks(*table.task(i), steps));
    Batch b;
    for (u32 k = 0; k < steps; ++k)
        for (u32 i = 0; i < table.size(); ++i)
        {
            const State& state = walked[(i + 1) % table.size()][k];
            const u32 g = (i + 1) % table.size();
            b.rows.resize(b.rows.size() + RW, 0);
            u64* row = b.rows.data() + b.rows.size() - RW;
            std::copy(state.words().begin(), state.words().end(), row);
            std::copy(state.numeric().begin(), state.numeric().end(), row + W);
            b.ids.push_back(static_cast<i32>(g));
        }
    return b;
}

/// The arrays of an expansion of N rows into `cap` rows: on the host, or copied down from the device.
struct Expanded
{
    std::vector<u64> succ, hashes;
    std::vector<i32> parent, schema, binding, offsets;
    std::vector<u8> goal, noop;
};

struct Shape
{
    u64 N = 0, cap = 0;
    u32 W = 0, NN = 0, L = 1;
    [[nodiscard]] u32 RW() const { return W + NN; }
};

rl::Expansion arrays(const Shape& s, u64* succ, u64* hashes, i32* parent, i32* schema, i32* binding, i32* offsets,
                     u8* goal, u8* noop)
{
    rl::Expansion x;
    x.capacity = s.cap;
    x.words = s.W;
    x.numeric_words = s.NN;
    x.label_width = s.L;
    x.succ = succ;
    x.succ_hash = hashes;
    x.parent = parent;
    x.schema = schema;
    x.binding = binding;
    x.offsets = offsets;
    x.goal = goal;
    x.noop = noop;
    return x;
}

Expanded on_host(const rl::TaskTable& table, const Batch& b, const Shape& s, const rl::ExpandOptions& options,
                 u64& total)
{
    const u64 c = std::max<u64>(s.cap, 1);
    Expanded e{std::vector<u64>(c * s.RW()), std::vector<u64>(c), std::vector<i32>(c), std::vector<i32>(c),
               std::vector<i32>(c * s.L), std::vector<i32>(s.N + 1), std::vector<u8>(c), std::vector<u8>(c)};
    rl::Expansion x = arrays(s, e.succ.data(), e.hashes.data(), e.parent.data(), e.schema.data(), e.binding.data(),
                             e.offsets.data(), e.goal.data(), e.noop.data());
    rl::expand(table, {b.rows.data(), s.N, s.W, s.RW(), s.NN}, b.ids.data(), x, options);
    total = x.total;
    return e;
}

/// Device destinations poisoned with 0x5A bytes.
struct Destinations
{
    cuda::DeviceBuffer succ, hashes, parent, schema, binding, offsets, goal, noop, status;
    Destinations(const cuda::ContextPtr& ctx, const Shape& s, cudaStream_t stream)
    {
        const u64 c = std::max<u64>(s.cap, 1);
        const auto poisoned = [&](u64 bytes)
        {
            cuda::DeviceBuffer d(ctx, bytes, stream);
            cuda::check(cudaMemsetAsync(d.data(), 0x5A, bytes, stream), "poison");
            return d;
        };
        succ = poisoned(c * s.RW() * 8);
        hashes = poisoned(c * 8);
        parent = poisoned(c * 4);
        schema = poisoned(c * 4);
        binding = poisoned(c * s.L * 4);
        offsets = poisoned((s.N + 1) * 4);
        goal = poisoned(c);
        noop = poisoned(c);
        status = poisoned(4);
    }
    [[nodiscard]] rl::Expansion expansion(const Shape& s) const
    {
        const auto ints = [](const cuda::DeviceBuffer& d) { return static_cast<i32*>(d.data()); };
        return arrays(s, static_cast<u64*>(succ.data()), static_cast<u64*>(hashes.data()), ints(parent), ints(schema),
                      ints(binding), ints(offsets), static_cast<u8*>(goal.data()), static_cast<u8*>(noop.data()));
    }
    [[nodiscard]] Expanded down(const Shape& s, cudaStream_t stream) const
    {
        const u64 c = std::max<u64>(s.cap, 1);
        return {test::to_host<u64>(succ.data(), c * s.RW(), stream), test::to_host<u64>(hashes.data(), c, stream),
                test::to_host<i32>(parent.data(), c, stream), test::to_host<i32>(schema.data(), c, stream),
                test::to_host<i32>(binding.data(), c * s.L, stream),
                test::to_host<i32>(offsets.data(), s.N + 1, stream),
                test::to_host<u8>(goal.data(), c, stream), test::to_host<u8>(noop.data(), c, stream)};
    }
};

/// The rows below v of two expansions, and their offsets.
void expect_same(const Expanded& got, const Expanded& want, const Shape& s, u64 v)
{
    const auto same = [](const auto& a, const auto& b, u64 n)
    { return std::equal(a.begin(), a.begin() + static_cast<std::ptrdiff_t>(n), b.begin()); };
    EXPECT_TRUE(same(got.succ, want.succ, v * s.RW())) << "successor rows";
    EXPECT_TRUE(same(got.hashes, want.hashes, v)) << "hashes";
    EXPECT_TRUE(same(got.parent, want.parent, v)) << "parents";
    EXPECT_TRUE(same(got.schema, want.schema, v)) << "schemas";
    EXPECT_TRUE(same(got.binding, want.binding, v * s.L)) << "bindings";
    EXPECT_TRUE(same(got.goal, want.goal, v)) << "goal flags";
    EXPECT_TRUE(same(got.noop, want.noop, v)) << "no-op flags";
    EXPECT_EQ(got.offsets, want.offsets);
}

/// The host, the waiting call and the call that does not wait, into capacities around the total.
void compare_tables(const cuda::ContextPtr& ctx, const rl::TaskTablePtr& table, u32 steps = 6, bool waits = false)
{
    const Batch b = table_walks(*table, steps);
    Shape s{b.ids.size(), 0, table->words(), table->numeric_words(), std::max<u32>(1, table->label_width())};
    cuda::DeviceExpander expander(ctx, table);
    const cudaStream_t stream = expander.stream();
    const auto rows = test::to_device(ctx, b.rows, stream);
    const auto ids = test::to_device(ctx, b.ids, stream);
    const rl::StateBatchView in{static_cast<const u64*>(rows.data()), s.N, s.W, s.RW(), s.NN};
    for (const bool witness : {false, true})
    {
        const rl::ExpandOptions options{true, witness, true};
        u64 total = 0;
        (void)on_host(*table, b, s, options, total);
        for (const u64 cap : {total + 3, total, total ? total - 1 : 0, total / 2, u64{0}})
        {
            SCOPED_TRACE(std::format("witness {} capacity {} of {}", witness, cap, total));
            s.cap = cap;
            u64 n = 0;
            const Expanded want = on_host(*table, b, s, options, n);
            const u64 v = std::min(n, cap);
            // the whole batch at once, and in chunks, whose views the write builds again
            for (const u64 chunk : {u64{0}, u64{3}})
            {
                SCOPED_TRACE(std::format("chunks of {} rows", chunk));
                expander.set_chunk_rows(chunk);
                const Destinations d(ctx, s, stream);
                rl::Expansion x = d.expansion(s);
                expander.expand(in, static_cast<const i32*>(ids.data()), x, options);
                EXPECT_EQ(x.total, n);
                expect_same(d.down(s, stream), want, s, v);
            }
            expander.set_chunk_rows(0);
            const std::string why = expander.async_unsupported(s.N, options);
            ASSERT_EQ(why.empty(), !waits) << why;
            if (waits)
                continue;
            const Destinations d(ctx, s, stream);
            rl::Expansion x = d.expansion(s);
            {
                const cuda::SyncModeScope strict(cuda::SyncMode::Error);
                expander.expand_async(in, static_cast<const i32*>(ids.data()), x, static_cast<u32*>(d.status.data()),
                                      options);
            }
            EXPECT_EQ(test::to_host<u32>(d.status.data(), 1, stream)[0], n > cap ? 1u : 0u);
            const Expanded got = d.down(s, stream);
            u64 written = v;  // an overflow leaves the (parent, schema) that crosses the capacity unspecified
            if (n > cap)
            {
                Shape all = s;
                all.cap = n;
                u64 m = 0;
                const Expanded full = on_host(*table, b, all, options, m);
                while (written && full.parent[written - 1] == full.parent[cap] &&
                       full.schema[written - 1] == full.schema[cap])
                    --written;
            }
            expect_same(got, want, s, written);
            const auto past = got.succ.begin() + static_cast<std::ptrdiff_t>(v * s.RW());
            EXPECT_TRUE(std::all_of(past, got.succ.begin() + static_cast<std::ptrdiff_t>(cap * s.RW()),
                                    [](u64 w) { return w == 0; }))
                << "successor rows past the total";
        }
    }
    if (waits)
        return;
    // a batch of no rows: every successor row is past the total
    s.N = 0;
    s.cap = 6;
    const Destinations d(ctx, s, stream);
    rl::Expansion x = d.expansion(s);
    expander.expand_async({nullptr, 0, s.W, s.RW(), s.NN}, nullptr, x, static_cast<u32*>(d.status.data()));
    EXPECT_EQ(test::to_host<u32>(d.status.data(), 1, stream)[0], 0u);
    const Expanded none = d.down(s, stream);
    EXPECT_EQ(none.offsets, std::vector<i32>{0});
    EXPECT_TRUE(std::all_of(none.succ.begin(), none.succ.end(), [](u64 w) { return w == 0; }))
        << "successor rows of an empty batch";
}
}  // namespace

class DeviceNumericAsync : public testing::TestWithParam<std::string> {};

TEST_P(DeviceNumericAsync, OneAndSeveralInstancesEqualCpu)
{
    if (cuda::device_count() == 0) GTEST_SKIP();
    const auto ctx = context();
    // schemas that run on the CPU, and axioms with numeric comparisons
    const bool waits = GetParam() == "cs-block-grouping" || GetParam() == "m-refuel-adl";
    for (const auto storage : {TaskOptions::NumericStorageMode::Auto, TaskOptions::NumericStorageMode::F64})
        for (const auto matching : {TaskOptions::Matching::FixedOrder, TaskOptions::Matching::ForwardChecking})
        {
            TaskOptions options;
            options.numeric_storage = storage;
            options.matching = matching;
            const auto task = task_of(GetParam(), options);
            SCOPED_TRACE("one instance");
            compare_tables(ctx, rl::TaskTable::single(task), 6, waits);
            const auto three = rl::TaskTable::create({task, task_of(GetParam(), options), task});
            const cuda::DeviceExpander expander(ctx, three);
            using Mode = cuda::DeviceExpander::Mode;
            EXPECT_EQ(expander.mode(), waits ? Mode::PerInstance : Mode::Multi);
            SCOPED_TRACE("three instances");
            compare_tables(ctx, three, 6, waits);
        }
}

INSTANTIATE_TEST_SUITE_P(Tasks, DeviceNumericAsync, testing::ValuesIn(numeric_tasks()),
    [](const auto& info)
    {
        std::string name = info.param;
        std::replace(name.begin(), name.end(), '-', '_');
        return name;
    });

// Instances of different numbers of slots and widths, with conditional effects, in one batch.
TEST(DeviceNumericRules, InstancesOfDifferentWidthsExpandInOneBatch)
{
    if (cuda::device_count() == 0) GTEST_SKIP();
    const auto ctx = context();
    for (const auto atoms : {TaskOptions::Atoms::Dense, TaskOptions::Atoms::Reachable})
        for (const auto storage : {TaskOptions::NumericStorageMode::I32, TaskOptions::NumericStorageMode::F64})
        {
            const auto table = rl::TaskTable::create({instance(2, storage, atoms), instance(7, storage, atoms),
                                                      instance(3, storage, atoms), instance(70, storage, atoms)});
            const cuda::DeviceExpander expander(ctx, table);
            // 71 slots (the cost beside them) are wider than the numeric kernels hold
            EXPECT_NE(expander.async_unsupported(8), "");
            const auto narrow = rl::TaskTable::create({table->task(0), table->task(1), table->task(2)});
            compare_tables(ctx, narrow);
            // rows with more atom words than the table: with the slots, wider than the numeric kernels hold
            const cuda::DeviceExpander held(ctx, narrow);
            EXPECT_EQ(held.async_unsupported(8), "");
            EXPECT_NE(held.async_unsupported(8, {}, 64).find("more than 64 words"), std::string::npos);
        }
}

// An instance with numeric conditions or effects but no numeric value keeps its table from the device's numeric
// kernels, and the reason says which instance and why.
TEST(DeviceNumericRules, AnInstanceWithoutSlotsExpandsTheTableApart)
{
    if (cuda::device_count() == 0) GTEST_SKIP();
    const auto ctx = context();
    const auto domain = frontend::Domain::from_string(R"(
(define (domain d) (:requirements :strips :typing :numeric-fluents) (:types a b) (:predicates (p ?x - a))
 (:functions (g ?y - b))
 (:action fill :parameters (?y - b) :precondition (and) :effect (and (increase (g ?y) 1)))
 (:action mark :parameters (?x - a) :precondition (and) :effect (p ?x)))
)", "d.pddl");
    const auto of = [&](const std::string& objects, const std::string& init)
    {
        return Task::create(*domain->instantiate_string(
            "(define (problem p) (:domain d) (:objects " + objects + ") (:init " + init + ") (:goal (p a1)))",
            "p.pddl"));
    };
    const TaskPtr with = of("a1 a2 - a b1 - b", "(= (g b1) 0)"), without = of("a1 a2 a3 - a", "");
    ASSERT_EQ(with->numeric_slots(), 1u);
    ASSERT_EQ(without->numeric_slots(), 0u);
    const std::string why = "numeric conditions or effects without numeric state values";
    const auto table = rl::TaskTable::create({with, without});
    const cuda::DeviceExpander expander(ctx, table);
    EXPECT_EQ(expander.mode(), cuda::DeviceExpander::Mode::PerInstance);
    EXPECT_NE(expander.async_unsupported(8).find("instance 1: " + why), std::string::npos)
        << expander.async_unsupported(8);
    compare_tables(ctx, table, 4, true);
    const cuda::DeviceExpander alone(ctx, rl::TaskTable::single(without));
    EXPECT_EQ(alone.mode(), cuda::DeviceExpander::Mode::Host);
    EXPECT_NE(alone.async_unsupported(8).find(why), std::string::npos) << alone.async_unsupported(8);
}

// Undefined functions, divisions by zero, scale-downs by zero and canonical zeros, asynchronously and over several
// instances.
TEST(DeviceNumericRules, AsynchronousEffectRulesEqualCpu)
{
    if (cuda::device_count() == 0) GTEST_SKIP();
    const auto ctx = context();
    compare_tables(ctx, rl::TaskTable::single(rules_task()), 16);
    const auto task = rules_task();
    compare_tables(ctx, rl::TaskTable::create({task, rules_task()}), 16);
}

// A successor value that is not an int32: count() throws, the status word of expand_async says so, and nothing is
// written.
TEST(DeviceNumericRules, Int32OverflowSetsTheStatus)
{
    if (cuda::device_count() == 0) GTEST_SKIP();
    const auto ctx = context();
    const auto domain = frontend::Domain::from_string(R"(
(define (domain overflow) (:requirements :strips :numeric-fluents)
 (:predicates (p))
 (:functions (x))
 (:action inc :parameters () :precondition (and) :effect (and (increase (x) 1)))
)
)", "overflow.pddl");
    const auto at = [&](const char* value)
    {
        const std::string problem = std::string("(define (problem o) (:domain overflow) (:init (= (x) ") + value +
                                    ")) (:goal (and (>= (x) 1))))";
        return Task::create(*domain->instantiate_string(problem, "overflow1.pddl"));
    };
    const auto top = at("2147483647"), low = at("0");
    for (const auto& table : {rl::TaskTable::single(top), rl::TaskTable::create({low, top})})
    {
        const Batch b = table_walks(*rl::TaskTable::create({low, low}), 1);
        std::vector<u64> rows;
        std::vector<i32> ids;
        for (u32 i = 0; i < table->size(); ++i)
        {
            const State state = table->task(i)->initial_state();
            const u64 before = rows.size();
            rows.resize(before + table->words() + table->numeric_words(), 0);
            std::copy(state.words().begin(), state.words().end(), rows.begin() + static_cast<std::ptrdiff_t>(before));
            std::copy(state.numeric().begin(), state.numeric().end(),
                      rows.begin() + static_cast<std::ptrdiff_t>(before + table->words()));
            ids.push_back(static_cast<i32>(i));
        }
        const Shape s{ids.size(), 4, table->words(), table->numeric_words(), 1};
        cuda::DeviceExpander expander(ctx, table);
        const cudaStream_t stream = expander.stream();
        const auto d_rows = test::to_device(ctx, rows, stream);
        const auto d_ids = test::to_device(ctx, ids, stream);
        const rl::StateBatchView in{static_cast<const u64*>(d_rows.data()), s.N, s.W, s.RW(), s.NN};
        EXPECT_THROW((void)expander.count(in, static_cast<const i32*>(d_ids.data())), std::overflow_error);
        const Destinations d(ctx, s, stream);
        rl::Expansion x = d.expansion(s);
        expander.expand_async(in, static_cast<const i32*>(d_ids.data()), x, static_cast<u32*>(d.status.data()));
        EXPECT_EQ(test::to_host<u32>(d.status.data(), 1, stream)[0], 6u);
        const Expanded got = d.down(s, stream);
        EXPECT_TRUE(std::all_of(got.succ.begin(), got.succ.end(), [](u64 w) { return w == 0; }));
        EXPECT_TRUE(std::all_of(got.parent.begin(), got.parent.end(), [](i32 w) { return w == 0x5A5A5A5A; }));
        EXPECT_TRUE(std::all_of(got.schema.begin(), got.schema.end(), [](i32 w) { return w == 0x5A5A5A5A; }));
    }
}

// Bad rows, bad task ids, a live prefix, and a captured graph that replays with other rows.
TEST(DeviceNumericRules, AsynchronousStatusLivePrefixAndReplay)
{
    if (cuda::device_count() == 0) GTEST_SKIP();
    const auto ctx = context();
    const auto a = instance(2, TaskOptions::NumericStorageMode::I32, TaskOptions::Atoms::Dense);
    const auto b2 = instance(3, TaskOptions::NumericStorageMode::I32, TaskOptions::Atoms::Dense);
    for (const auto& table : {rl::TaskTable::single(b2), rl::TaskTable::create({a, b2})})
    {
        const Batch b = table_walks(*table, 4);
        cuda::Stream capture;  // outlives the expander, whose buffers remember the streams that used them
        Shape s{b.ids.size(), 64, table->words(), table->numeric_words(), std::max<u32>(1, table->label_width())};
        cuda::DeviceExpander expander(ctx, table);
        const cudaStream_t stream = expander.stream();
        const auto rows = test::to_device(ctx, b.rows, stream);
        const auto ids = test::to_device(ctx, b.ids, stream);
        const rl::StateBatchView in{static_cast<const u64*>(rows.data()), s.N, s.W, s.RW(), s.NN};
        const auto* d_ids = static_cast<const i32*>(ids.data());
        const Destinations d(ctx, s, stream);
        rl::Expansion x = d.expansion(s);
        const auto run = [&](const u32* live = nullptr)
        {
            expander.expand_async(in, d_ids, x, static_cast<u32*>(d.status.data()), {}, live);
            return test::to_host<u32>(d.status.data(), 1, stream)[0];
        };
        u64 total = 0;
        const Expanded want = on_host(*table, b, s, {}, total);
        ASSERT_LE(total, s.cap);
        EXPECT_EQ(run(), 0u);
        expect_same(d.down(s, stream), want, s, total);

        // a live prefix: the successors of the first rows, and the offsets past them repeat their total
        const auto live = test::to_device(ctx, std::vector<u32>{3}, stream);
        EXPECT_EQ(run(static_cast<const u32*>(live.data())), 0u);
        const Expanded first = d.down(s, stream);
        for (u64 i = 0; i <= s.N; ++i)
            EXPECT_EQ(first.offsets[i], want.offsets[std::min<u64>(i, 3)]) << i;

        // an invalid batch writes no successor or label
        std::vector<u64> bad = b.rows;
        bad[0] |= u64{1} << 63;
        test::upload(rows.data(), bad, stream);
        Destinations clean(ctx, s, stream);
        rl::Expansion y = clean.expansion(s);
        expander.expand_async(in, d_ids, y, static_cast<u32*>(clean.status.data()));
        EXPECT_EQ(test::to_host<u32>(clean.status.data(), 1, stream)[0] & 6u, 2u);
        const Expanded none = clean.down(s, stream);
        EXPECT_TRUE(std::all_of(none.succ.begin(), none.succ.end(), [](u64 w) { return w == 0; }));
        EXPECT_TRUE(std::all_of(none.schema.begin(), none.schema.end(), [](i32 w) { return w == 0x5A5A5A5A; }));
        test::upload(rows.data(), b.rows, stream);
        std::vector<i32> wrong = b.ids;
        wrong[1] = 17;
        test::upload(ids.data(), wrong, stream);
        EXPECT_EQ(run() & 6u, 2u);
        test::upload(ids.data(), b.ids, stream);

        // a captured graph expands the rows that are at its inputs when it runs
        cuda::check(cudaStreamSynchronize(stream), "sync");
        expander.set_stream(capture.get());
        cudaGraph_t graph = nullptr;
        cuda::check(cudaStreamBeginCapture(capture.get(), cudaStreamCaptureModeThreadLocal), "begin capture");
        {
            const cuda::SyncModeScope strict(cuda::SyncMode::Error);
            expander.expand_async(in, d_ids, x, static_cast<u32*>(d.status.data()));
        }
        cuda::check(cudaStreamEndCapture(capture.get(), &graph), "end capture");
        cudaGraphExec_t exec = nullptr;
        cuda::check(cudaGraphInstantiate(&exec, graph, 0), "instantiate");
        for (u32 replay = 0; replay < 3; ++replay)
        {
            Batch next = b;
            const u32 RW = s.RW();
            for (u64 i = 0; i < s.N; ++i)  // the rows of each instance in another order
            {
                const u64 from = (i + table->size() * (replay + 1)) % s.N;
                std::copy_n(b.rows.begin() + static_cast<std::ptrdiff_t>(from * RW), RW,
                            next.rows.begin() + static_cast<std::ptrdiff_t>(i * RW));
            }
            test::upload(rows.data(), next.rows, stream);
            cuda::check(cudaGraphLaunch(exec, capture.get()), "launch");
            cuda::check(cudaStreamSynchronize(capture.get()), "sync");
            u64 n = 0;
            const Expanded expected = on_host(*table, next, s, {}, n);
            SCOPED_TRACE(replay);
            expect_same(d.down(s, stream), expected, s, std::min<u64>(n, s.cap));
        }
        cuda::check(cudaGraphExecDestroy(exec), "destroy");
        cuda::check(cudaGraphDestroy(graph), "destroy");
        expander.set_stream(stream);
    }
}
