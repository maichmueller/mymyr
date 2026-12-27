// Delete-relaxation heuristics of state rows on the host (rl::RowHeuristic):
//   - every kind equals heuristics::make_heuristic's value of each state, rounded to float32, over a suite of tasks of
//     different sizes whose rows are shuffled, and over rows of goals of every kind (derived, numeric, statically false,
//     atoms that no reachable state has);
//   - a state outside the relaxed grounding gives NaN and k_row_outside without a throw, and its neighbours are
//     unaffected; padding and invalid rows follow the rules of the row functions;
//   - pools of 1, 2 and 7 threads and four threads calling at once give equal values;
//   - so does a suite of more instances than evaluators stay between calls;
//   - goals given as masks equal the instance goal when they are its masks, and follow the rules of the grounding for
//     unreachable, negative and empty goals;
//   - groundings are shared while a RowHeuristic that uses them lives;
//   - the perfect heuristic gives every state of its instance's state space its goal distance, and states outside,
//     instances without a space and invalid rows their status; spaces that do not fit are refused.

#include "../support/distance_rows.hpp"
#include "../support/suite.hpp"
#include "mymyr/core/random.hpp"
#include "mymyr/core/thread_pool.hpp"
#include "mymyr/heuristics/grounded.hpp"
#include "mymyr/heuristics/heuristic.hpp"
#include "mymyr/rl/row_heuristic.hpp"
#include "mymyr/rl/task_suite.hpp"
#include "mymyr/successor/successors.hpp"
#include "mymyr/task/task.hpp"
#include "mymyr/task/workspace.hpp"
#include "row_goal_cases.hpp"

#include <gtest/gtest.h>

#include <bit>
#include <cmath>
#include <memory>
#include <string>
#include <thread>
#include <vector>

using namespace mymyr;
namespace H = mymyr::heuristics;

namespace
{
constexpr H::Kind k_kinds[] = {H::Kind::Max, H::Kind::Add, H::Kind::FF,
                               H::Kind::SetAdditive, H::Kind::H2, H::Kind::LmCut};

rl::RowHeuristicOptions options(H::Kind kind, H::GroundingBudget budget = {})
{
    rl::RowHeuristicOptions o;
    o.kind = kind;
    o.budget = budget;
    return o;
}

u32 bits_of(f32 x) { return std::bit_cast<u32>(x); }

/// Rows of random walks over the instances of a suite, in random order, and the states as State objects.
struct Mix
{
    rl::TaskSuitePtr suite;
    std::vector<u64> words;
    std::vector<i32> ids;
    std::vector<std::vector<State>> states;  // per instance
    std::vector<usize> pick;                 // row -> state index in its instance

    explicit Mix(const std::vector<TaskPtr>& tasks, u32 count = 600, u64 seed = 5)
    {
        suite = rl::TaskSuite::group(tasks);
        const u32 W = suite->words(), NN = suite->numeric_words();
        for (u32 g = 0; g < suite->size(); ++g)
        {
            auto& of = states.emplace_back();
            const Task& t = *suite->task(g);
            test::goals::walk(t, g + 1, 25, [&](StateView s) { of.emplace_back(s.w, s.nw); });
            (void) t;
        }
        SplitMix64 rng(seed);
        for (u32 i = 0; i < count; ++i)
        {
            const u32 g = static_cast<u32>(rng.bounded(suite->size()));
            const usize k = rng.bounded(states[g].size());
            std::vector<u64> row(W + NN, 0);
            std::copy_n(states[g][k].view().w, states[g][k].view().nw, row.begin());
            words.insert(words.end(), row.begin(), row.end());
            ids.push_back(static_cast<i32>(g));
            pick.push_back(k);
        }
    }
    [[nodiscard]] u64 size() const { return ids.size(); }
    [[nodiscard]] rl::StateBatchView view() const
    {
        const u32 W = suite->words(), NN = suite->numeric_words();
        return {words.data(), size(), W, W + NN, NN};
    }
};

std::vector<TaskPtr> benchmark_tasks()
{
    std::vector<TaskPtr> tasks;
    for (const char* name : {"depot__p02", "gripper__prob05", "blocks__probBLOCKS-8-0", "logistics00__probLOGISTICS-6-1",
                             "driverlog__p03", "philosophers__p03-phil4"})
        tasks.push_back(Task::from_text_file(test::task_path(name)));
    return tasks;
}

struct Values
{
    std::vector<f32> value;
    std::vector<u8> status;
    explicit Values(u64 n) : value(n, 7.f), status(n, 99) {}
};

Values run(const rl::RowHeuristic& h, rl::StateBatchView in, const std::vector<i32>& ids,
           const rl::RowGoalMasks* goals = nullptr, rl::Invalid invalid = rl::Invalid::Throw)
{
    Values v(in.rows);
    h.evaluate(in, ids.data(), goals, v.value.data(), v.status.data(), invalid);
    return v;
}

}  // namespace

TEST(RowHeuristic, EveryKindEqualsTheHeuristicOfEachState)
{
    const Mix mix(benchmark_tasks());
    for (const H::Kind kind : k_kinds)
    {
        SCOPED_TRACE(H::to_string(kind));
        const auto h = rl::RowHeuristic::create(mix.suite, options(kind), nullptr);
        const Values got = run(*h, mix.view(), mix.ids);
        std::vector<std::unique_ptr<H::Heuristic>> reference;
        for (u32 g = 0; g < mix.suite->size(); ++g)
        {
            H::Options o;
            o.kind = kind;
            reference.push_back(H::make_heuristic(*mix.suite->task(g), o));
        }
        u64 finite = 0;
        for (u64 i = 0; i < mix.size(); ++i)
        {
            const u32 g = static_cast<u32>(mix.ids[i]);
            const f32 want = static_cast<f32>(reference[g]->evaluate(mix.states[g][mix.pick[i]].view()));
            ASSERT_EQ(bits_of(got.value[i]), bits_of(want)) << i;
            ASSERT_EQ(got.status[i], 0) << i;
            finite += std::isfinite(want);
        }
        EXPECT_GT(finite, mix.size() / 2);
    }
}

TEST(RowHeuristic, LmCutUnderConditionalEffectsAxiomsAndCosts)
{
    std::vector<TaskPtr> tasks;
    for (const char* name : {"miconic-simpleadl__s10-2", "openstacks-opt08-adl__p03", "transport-opt08-strips__p23",
                             "sokoban-opt08-strips__p14", "parcprinter-opt11-strips__p03", "philosophers__p03-phil4"})
        tasks.push_back(Task::from_text_file(test::task_path(name)));
    const Mix mix(tasks, 240);
    for (const H::Costs costs : {H::Costs::Auto, H::Costs::Unit})
    {
        rl::RowHeuristicOptions o = options(H::Kind::LmCut);
        o.costs = costs;
        const auto h = rl::RowHeuristic::create(mix.suite, o, std::make_shared<ThreadPool>(4));
        const Values got = run(*h, mix.view(), mix.ids);
        std::vector<std::unique_ptr<H::Heuristic>> reference;
        for (u32 g = 0; g < mix.suite->size(); ++g)
        {
            H::Options r;
            r.kind = H::Kind::LmCut;
            r.costs = costs;
            reference.push_back(H::make_heuristic(*mix.suite->task(g), r));
        }
        for (u64 i = 0; i < mix.size(); ++i)
        {
            const u32 g = static_cast<u32>(mix.ids[i]);
            const f32 want = static_cast<f32>(reference[g]->evaluate(mix.states[g][mix.pick[i]].view()));
            ASSERT_EQ(bits_of(got.value[i]), bits_of(want)) << i;
            ASSERT_EQ(got.status[i], 0) << i;
        }
    }
}

TEST(RowHeuristic, RowsOfGoalsOfEveryKind)
{
    const test::goals::Rows b;
    for (const H::Kind kind : k_kinds)
    {
        SCOPED_TRACE(H::to_string(kind));
        const auto h = rl::RowHeuristic::create(b.suite, options(kind), nullptr);
        const Values got = run(*h, b.view(), b.ids);
        const u32 W = b.suite->words();
        std::vector<std::unique_ptr<H::Heuristic>> reference;
        for (u32 g = 0; g < b.suite->size(); ++g)
        {
            H::Options o;
            o.kind = kind;
            reference.push_back(H::make_heuristic(*b.suite->task(g), o));
        }
        u64 dead = 0;
        for (u64 i = 0; i < b.size(); ++i)
        {
            const u32 g = static_cast<u32>(b.ids[i]);
            const Task& t = *b.suite->task(g);
            const u64* row = b.view().row(i);
            const StateView s{row, t.words(), b.view().numeric_words ? row + W : nullptr, t.numeric_words()};
            const f32 want = static_cast<f32>(reference[g]->evaluate(s));
            ASSERT_EQ(bits_of(got.value[i]), bits_of(want)) << i << " goal " << g;
            dead += std::isinf(want);
        }
        EXPECT_GT(dead, 0u);  // the statically false goals
    }
}

TEST(RowHeuristic, PoolsAndCallersGiveEqualValues)
{
    const Mix mix(benchmark_tasks(), 900);
    const auto serial = rl::RowHeuristic::create(mix.suite, options(H::Kind::FF), nullptr);
    const Values want = run(*serial, mix.view(), mix.ids);
    for (const u32 threads : {1u, 2u, 7u})
    {
        const auto h = rl::RowHeuristic::create(mix.suite, options(H::Kind::FF), std::make_shared<ThreadPool>(threads));
        const Values got = run(*h, mix.view(), mix.ids);
        EXPECT_EQ(got.value.size(), want.value.size());
        for (u64 i = 0; i < mix.size(); ++i)
            ASSERT_EQ(bits_of(got.value[i]), bits_of(want.value[i])) << threads << " threads, row " << i;
    }
    // four threads at once on one object, over one shared pool
    const auto shared = rl::RowHeuristic::create(mix.suite, options(H::Kind::SetAdditive), std::make_shared<ThreadPool>(3));
    const Values reference = run(*shared, mix.view(), mix.ids);
    std::vector<Values> results(4, Values(mix.size()));
    std::vector<std::thread> callers;
    for (u32 t = 0; t < 4; ++t)
        callers.emplace_back(
            [&, t]
            {
                for (u32 repeat = 0; repeat < 5; ++repeat)
                    results[t] = run(*shared, mix.view(), mix.ids);
            });
    for (auto& c : callers)
        c.join();
    for (const Values& r : results)
        for (u64 i = 0; i < mix.size(); ++i)
            ASSERT_EQ(bits_of(r.value[i]), bits_of(reference.value[i])) << i;
}

TEST(RowHeuristic, RowsOutsideTheGroundingHaveNoValue)
{
    const TaskPtr task = Task::from_text_file(test::task_path("logistics00__probLOGISTICS-6-1"), {.atoms = TaskOptions::Atoms::Dense});
    const rl::TaskSuitePtr suite = rl::TaskSuite::group({task});
    const auto grounding = H::shared_grounding(task, {});
    ASSERT_TRUE(grounding);
    const u32 W = suite->words();
    // a slot of an atom that the relaxation never reaches
    u32 outside = ~0u;
    for (u32 s = 0; s < task->atoms().fluent_slots() && outside == ~0u; ++s)
        if (grounding->fluent_props(task->atoms().canonical(AtomKind::Fluent, s)).first == H::RelaxedTask::k_none)
            outside = s;
    ASSERT_NE(outside, ~0u) << "no atom outside the grounding in this task";
    std::vector<u64> words(3 * W, 0);
    const State initial = task->initial_state();
    for (u32 r = 0; r < 3; ++r)
        std::copy_n(initial.view().w, initial.view().nw, words.begin() + r * W);
    words[W + outside / 64] |= u64{1} << (outside % 64);
    const std::vector<i32> ids(3, 0);
    for (const H::Kind kind : k_kinds)
    {
        SCOPED_TRACE(H::to_string(kind));
        const auto h = rl::RowHeuristic::create(suite, options(kind), nullptr);
        const Values v = run(*h, {words.data(), 3, W, W, 0}, ids);
        EXPECT_EQ(v.status, (std::vector<u8>{0, rl::k_row_outside, 0}));
        EXPECT_TRUE(std::isnan(v.value[1]));
        EXPECT_EQ(bits_of(v.value[1]), 0x7FC00000u);
        EXPECT_EQ(bits_of(v.value[0]), bits_of(v.value[2]));
        EXPECT_TRUE(std::isfinite(v.value[0]));
    }
}

TEST(RowHeuristic, PaddingAndInvalidRows)
{
    const Mix mix(benchmark_tasks(), 20);
    const auto h = rl::RowHeuristic::create(mix.suite, options(H::Kind::Add), std::make_shared<ThreadPool>(2));
    std::vector<i32> ids = mix.ids;
    ids[3] = -1;
    const Values padded = run(*h, mix.view(), ids);
    EXPECT_EQ(padded.status[3], rl::k_row_task_id);
    EXPECT_EQ(bits_of(padded.value[3]), 0x7FC00000u);
    EXPECT_EQ(padded.status[4], 0);
    ids[5] = static_cast<i32>(mix.suite->size());
    Values before(mix.size());
    EXPECT_THROW(h->evaluate(mix.view(), ids.data(), nullptr, before.value.data(), before.status.data()),
                 std::invalid_argument);
    EXPECT_EQ(before.value, Values(mix.size()).value);  // nothing was written
    const Values marked = run(*h, mix.view(), ids, nullptr, rl::Invalid::Mark);
    EXPECT_EQ(marked.status[5], rl::k_row_task_id);
    EXPECT_TRUE(std::isnan(marked.value[5]));
    // zero rows
    EXPECT_NO_THROW(h->evaluate({nullptr, 0, mix.suite->words(), 0, 0}, nullptr, nullptr, nullptr, nullptr));
}

TEST(RowHeuristic, GoalsGivenAsMasks)
{
    const Mix mix(benchmark_tasks(), 300);
    const u32 W = mix.suite->words();
    for (const H::Kind kind : k_kinds)
    {
        SCOPED_TRACE(H::to_string(kind));
        const auto h = rl::RowHeuristic::create(mix.suite, options(kind), nullptr);
        const Values own = run(*h, mix.view(), mix.ids);
        std::vector<u64> pos, neg;
        for (const i32 g : mix.ids)
        {
            const auto& inst = mix.suite->instance(static_cast<u32>(g));
            pos.insert(pos.end(), inst.goal_pos.begin(), inst.goal_pos.end());
            neg.insert(neg.end(), inst.goal_neg.begin(), inst.goal_neg.end());
            pos.resize(pos.size() + W - inst.goal_pos.size(), 0);
            neg.resize(neg.size() + W - inst.goal_neg.size(), 0);
        }
        const rl::RowGoalMasks masks{{pos.data(), mix.size(), W, W, 0}, {neg.data(), mix.size(), W, W, 0}};
        const Values given = run(*h, mix.view(), mix.ids, &masks);
        // LM-cut takes the literals of a goal of masks in ascending proposition order, as for a goal of atoms, and not
        // in the order of the instance's goal, which decides among equally expensive literals
        std::vector<std::unique_ptr<H::Heuristic>> atoms;
        if (kind == H::Kind::LmCut)
            for (u32 g = 0; g < mix.suite->size(); ++g)
            {
                H::Options o;
                o.kind = kind;
                atoms.push_back(H::make_heuristic(*mix.suite->task(g), o));
            }
        for (u64 i = 0; i < mix.size(); ++i)
        {
            ASSERT_EQ(given.status[i], 0) << i;
            if (kind != H::Kind::LmCut)
            {
                ASSERT_EQ(bits_of(given.value[i]), bits_of(own.value[i])) << i;
                continue;
            }
            const u32 g = static_cast<u32>(mix.ids[i]);
            search::GoalSpec::AtomGoal goal;
            for (u32 slot = 0; slot < W * 64; ++slot)
            {
                if (pos[i * W + slot / 64] >> (slot % 64) & 1)
                    goal.positive.push_back(SlotId{slot});
                if (neg[i * W + slot / 64] >> (slot % 64) & 1)
                    goal.negative.push_back(SlotId{slot});
            }
            const State& state = mix.states[g][mix.pick[i]];
            const f32 want = static_cast<f32>(atoms[g]->evaluate(state.view(), std::span(&goal, 1)));
            ASSERT_EQ(bits_of(given.value[i]), bits_of(want)) << i;
        }
        // the empty goal costs 0 in every state, as one row for all
        const std::vector<u64> none(W, 0);
        const rl::RowGoalMasks empty{{none.data(), 1, W, W, 0}, {none.data(), 1, W, W, 0}};
        const Values zero = run(*h, mix.view(), mix.ids, &empty);
        EXPECT_EQ(zero.value, std::vector<f32>(mix.size(), 0.f));
        // a mask over the bits of other slots is refused
        std::vector<u64> wide(W, ~u64{0});
        const rl::RowGoalMasks wrong{{wide.data(), 1, W, W, 0}, {none.data(), 1, W, W, 0}};
        EXPECT_THROW((void) run(*h, mix.view(), mix.ids, &wrong), std::invalid_argument);
        const Values flagged = run(*h, mix.view(), mix.ids, &wrong, rl::Invalid::Mark);
        for (u64 i = 0; i < mix.size(); ++i)
            ASSERT_TRUE(flagged.status[i] & rl::k_row_goal) << i;
    }
}

TEST(RowHeuristic, MoreInstancesThanEvaluatorsStay)
{
    const std::vector<TaskPtr> tasks = benchmark_tasks();
    u64 bytes = 0;  // of an evaluator of each task
    for (const TaskPtr& t : tasks)
    {
        H::Options o;
        o.kind = H::Kind::FF;
        o.relaxed = H::shared_grounding(t, {});
        ASSERT_TRUE(o.relaxed);
        const auto e = H::make_grounded_evaluator(*t, o);
        EXPECT_GT(e->bytes(), u64{4} * (o.relaxed->num_props() + o.relaxed->num_ops()));
        bytes += e->bytes();
    }
    // 64 MiB of evaluators stay: a quarter more instances than that
    std::vector<TaskPtr> many;
    for (u64 k = 0; k < (u64{80} << 20) / bytes; ++k)
        many.insert(many.end(), tasks.begin(), tasks.end());
    const auto suite = rl::TaskSuite::group(many);
    const u32 I = suite->size(), W = suite->words(), NN = suite->numeric_words();
    std::vector<u64> words(u64{I} * (W + NN), 0);
    std::vector<i32> ids(I);
    for (u32 i = 0; i < I; ++i)
    {
        ids[i] = static_cast<i32>(i * u64{7919} % I);  // (a prime: every instance once)
        const State state = suite->task(static_cast<u32>(ids[i]))->initial_state();
        const StateView s = state.view();
        std::copy_n(s.w, s.nw, words.begin() + static_cast<std::ptrdiff_t>(u64{i} * (W + NN)));
    }
    std::vector<f32> want(I);
    for (const TaskPtr& t : tasks)
    {
        H::Options o;
        o.kind = H::Kind::FF;
        const State state = t->initial_state();
        const f32 h = static_cast<f32>(H::make_heuristic(*t, o)->evaluate(state.view()));
        for (u32 i = 0; i < I; ++i)
            if (suite->task(static_cast<u32>(ids[i])) == t)
                want[i] = h;
    }
    for (const u32 threads : {1u, 3u})
    {
        const auto h = rl::RowHeuristic::create(suite, options(H::Kind::FF), std::make_shared<ThreadPool>(threads));
        for (u32 repeat = 0; repeat < 3; ++repeat)
        {
            const Values got = run(*h, {words.data(), I, W, W + NN, NN}, ids);
            for (u32 i = 0; i < I; ++i)
                ASSERT_EQ(bits_of(got.value[i]), bits_of(want[i])) << threads << " threads, row " << i;
        }
    }
}

TEST(RowHeuristic, GroundingsAreSharedWhileOneLives)
{
    const TaskPtr task = Task::from_text_file(test::task_path("depot__p02"));
    std::weak_ptr<const H::RelaxedTask> weak;
    {
        const auto a = H::shared_grounding(task, {});
        const auto b = H::shared_grounding(task, {});
        ASSERT_TRUE(a);
        EXPECT_EQ(a.get(), b.get());
        H::GroundingBudget other;
        other.max_operators = 4'000'000;
        const auto c = H::shared_grounding(task, other);
        ASSERT_TRUE(c);
        EXPECT_NE(a.get(), c.get());
        // the time limit is no part of the key
        H::GroundingBudget slower;
        slower.max_seconds = 3600;
        EXPECT_EQ(H::shared_grounding(task, slower).get(), a.get());
        weak = a;
        // a RowHeuristic over the task uses it
        const auto suite = rl::TaskSuite::group({task});
        const auto h = rl::RowHeuristic::create(suite, options(H::Kind::Max), nullptr);
        EXPECT_EQ(&h->grounding(0), a.get());
    }
    EXPECT_TRUE(weak.expired());
}

TEST(RowHeuristic, RefusalsNameTheInstance)
{
    const std::vector<TaskPtr> tasks = benchmark_tasks();
    const auto suite = rl::TaskSuite::group(tasks);
    for (const H::Kind kind : {H::Kind::LmCount, H::Kind::Blind, H::Kind::GoalCount})
        EXPECT_THROW((void) rl::RowHeuristic::create(suite, options(kind), nullptr), std::invalid_argument);
    H::GroundingBudget tiny;
    tiny.max_operators = 100;  // depot, instance 0, has 210 operators
    for (const u32 threads : {0u, 4u})
        try
        {
            (void) rl::RowHeuristic::create(
                suite, options(H::Kind::FF, tiny),
                threads ? std::make_shared<ThreadPool>(threads) : std::shared_ptr<ThreadPool>());
            FAIL() << "accepted a grounding beyond the budget";
        }
        catch (const std::invalid_argument& e)
        {
            EXPECT_NE(std::string(e.what()).find("instance 0"), std::string::npos) << e.what();
        }
}

TEST(PerfectRowHeuristic, ValuesAreTheGoalDistancesOfTheSpaces)
{
    const test::distances::Rows r = test::distances::rows();
    std::vector<rl::DistanceSpacePtr> all, some;
    std::vector<datasets::StateSpacePtr> without = r.spaces;
    without[1] = nullptr;
    for (const auto& s : r.spaces)
        all.push_back(rl::distance_space(s));
    for (const auto& s : without)
        some.push_back(rl::distance_space(s));
    const auto pool = std::make_shared<ThreadPool>(5);
    u64 found = 0, outside = 0;
    for (const auto& [costs, mode] : {std::pair{H::Costs::Auto, 0}, {H::Costs::Unit, 1}, {H::Costs::Real, 2}})
        for (const bool missing : {false, true})
        {
            const auto h = rl::RowHeuristic::perfect(r.suite, missing ? some : all, costs, mode == 1 ? nullptr : pool);
            Values v(r.size());
            h->evaluate(r.view(), r.ids.data(), nullptr, v.value.data(), v.status.data(), rl::Invalid::Mark);
            for (u64 i = 0; i < r.size(); ++i)
            {
                const auto [value, status] = r.expected(i, missing ? without : r.spaces, mode);
                ASSERT_EQ(bits_of(v.value[i]), value) << "row " << i << " of instance " << r.ids[i];
                ASSERT_EQ(v.status[i], status) << "row " << i;
                found += status == 0;
                outside += status == rl::k_row_outside;
            }
        }
    EXPECT_GT(found, 100u);
    EXPECT_GT(outside, 100u);
}

TEST(PerfectRowHeuristic, SpacesThatDoNotFitAndGoalsAreRefused)
{
    const test::distances::Rows r = test::distances::rows(0);
    const auto a = rl::distance_space(r.spaces[0]), b = rl::distance_space(r.spaces[1]);
    EXPECT_EQ(rl::distance_space(datasets::StateSpacePtr{}), nullptr);
    EXPECT_THROW((void) rl::RowHeuristic::perfect(r.suite, {a, b}, H::Costs::Auto, nullptr), std::invalid_argument);
    try
    {
        (void) rl::RowHeuristic::perfect(r.suite, {b, a, nullptr}, H::Costs::Auto, nullptr);
        FAIL() << "spaces of other tasks are accepted";
    }
    catch (const std::invalid_argument& e)
    {
        EXPECT_NE(std::string(e.what()).find("instances 0, 1"), std::string::npos) << e.what();
    }
    const auto h = rl::RowHeuristic::perfect(r.suite, {a, b, nullptr}, H::Costs::Auto, nullptr);
    EXPECT_EQ(h->options().kind, H::Kind::Perfect);
    const std::vector<u64> empty(r.W, 0);
    const rl::StateBatchView none{empty.data(), 1, r.W, r.W, 0};
    const rl::RowGoalMasks goals{none, none};
    Values v(r.size());
    EXPECT_THROW(h->evaluate(r.view(), r.ids.data(), &goals, v.value.data(), v.status.data(), rl::Invalid::Mark),
                 std::invalid_argument);
}

TEST(PerfectRowHeuristic, PaddingWordsAreNotReadAndInstancesShareASpace)
{
    const test::distances::Rows clean = test::distances::rows();
    const test::distances::Rows r = clean.padded(2);
    std::vector<rl::DistanceSpacePtr> spaces;
    for (const auto& s : r.spaces)
        spaces.push_back(rl::distance_space(s));
    const auto h = rl::RowHeuristic::perfect(r.suite, spaces, H::Costs::Auto, nullptr);
    Values v(r.size());
    h->evaluate(r.view(), r.ids.data(), nullptr, v.value.data(), v.status.data(), rl::Invalid::Mark);
    u64 found = 0;
    for (u64 i = 0; i < r.size(); ++i)
    {
        const auto [value, status] = clean.expected(i, clean.spaces);
        ASSERT_EQ(bits_of(v.value[i]), value) << i;
        ASSERT_EQ(v.status[i], status) << i;
        found += status == 0;
    }
    EXPECT_GE(found, r.size() - 300);  // every state of every space

    // the instances of one space hold one object, however often it was wrapped
    const TaskPtr& task = r.suite->task(0);
    const auto twice = rl::RowHeuristic::perfect(
        rl::TaskSuite::group({task, task}),
        {rl::distance_space(r.spaces[0]), rl::distance_space(r.spaces[0])}, H::Costs::Auto, nullptr);
    EXPECT_EQ(twice->space(0).get(), twice->space(1).get());
    EXPECT_NE(h->space(0).get(), h->space(2).get());
}
