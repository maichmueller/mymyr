// Searches of a batch on the host (rl::HostBatchSearch) against the searches of search/best_first.hpp:
//   - with the values of states, beam search, greedy best-first search and weighted A* with and without reopening, of
//     several widths, end with the status, plan, cost, expansions, transitions and states of search::beam,
//     search::gbfs_eager and search::astar_eager over an evaluator of the same values, under every state and expansion
//     budget, numeric tasks included, their reopenings and evaluations too;
//   - the value of the successor given per action gives the same searches as the value of the state;
//   - the capacities of a step, the pool and the other searches of the batch change nothing, with NaN values too;
//   - arrays that a search used before start again as fresh ones;
//   - the refusals of the constructor.

#include "../support/distance_rows.hpp"
#include "mymyr/core/hash.hpp"
#include "mymyr/core/random.hpp"
#include "mymyr/core/thread_pool.hpp"
#include "mymyr/heuristics/heuristic.hpp"
#include "mymyr/rl/batch_search.hpp"
#include "mymyr/rl/task_suite.hpp"
#include "mymyr/search/best_first.hpp"
#include "mymyr/task/task.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

using namespace mymyr;
namespace bs = mymyr::rl::batch_search;

namespace
{
/// A value of a state with many ties that says nothing about the distance to a goal; now and then a dead end.
f32 value_of(StateView s, u32 modulus)
{
    const u64 h = hash::mix64(s.hash() + 17);
    if (modulus == 0 || h % 13 == 7)
        return modulus == 0 ? 0.0f : std::numeric_limits<f32>::infinity();
    return static_cast<f32>((h >> 20) % modulus);
}

class Hashed final : public heuristics::Heuristic
{
public:
    explicit Hashed(u32 modulus) : m_modulus(modulus) {}
    [[nodiscard]] heuristics::Kind kind() const noexcept override { return heuristics::Kind::Custom; }
    heuristics::Value evaluate(StateView s) override { return value_of(s, m_modulus); }
    heuristics::Value evaluate(StateView s, std::span<const search::GoalSpec::AtomGoal>) override
    {
        return evaluate(s);
    }
    [[nodiscard]] bool batched() const noexcept override { return true; }

private:
    u32 m_modulus;
};

/// The arrays of an engine, allocated by its layout.
struct Arrays
{
    rl::BatchSearchArrays a;
    std::vector<std::vector<u64>> buffers;

    Arrays(const rl::HostBatchSearch& engine, u32 searches)
    {
        a.searches = searches;
        for (const rl::BatchSearchArray& s : engine.layout())
        {
            u64 size = rl::dtype_bytes(s.dtype);
            for (const i64 d : s.shape)
                size *= static_cast<u64>(d);
            auto& buffer = buffers.emplace_back(size / 8 + 1, 0);
            rl::HostBatchSearch::assign(a, s.name, buffer.data());
        }
    }
    [[nodiscard]] u32 word(u32 b, bs::Control w) const { return a.control[usize{b} * bs::k_control_words + w]; }
};

struct Outcome
{
    u32 status = 0;
    u64 expanded = 0, generated = 0, states = 0, reopened = 0, evaluations = 0;
    f64 cost = 0;
    std::vector<Action> plan;
    bool operator==(const Outcome&) const = default;
};

std::ostream& operator<<(std::ostream& out, const Outcome& o)
{
    out << "status " << o.status << " expanded " << o.expanded << " generated " << o.generated << " states " << o.states
        << " reopened " << o.reopened << " evaluations " << o.evaluations << " cost " << o.cost << " plan";
    for (const Action& a : o.plan)
    {
        out << " (" << a.schema.v;
        for (const ObjectId object : a.binding)
            out << ' ' << object.v;
        out << ')';
    }
    return out;
}

Outcome outcome(const rl::HostBatchSearch& engine, const Arrays& x, u32 b)
{
    Outcome o;
    o.status = x.word(b, bs::k_status);
    o.expanded = x.word(b, bs::k_expanded);
    o.generated = x.word(b, bs::k_generated);
    o.states = x.word(b, bs::k_nodes);
    o.reopened = x.word(b, bs::k_reopened);
    o.evaluations = x.word(b, bs::k_evaluations);
    if (o.status == bs::status_code(search::SearchStatus::Solved))
    {
        const u32 goal = x.word(b, bs::k_goal_node);
        const f64* costs = x.a.path_cost ? x.a.path_cost : x.a.g;
        o.cost = costs[usize{b} * engine.config().max_states + goal];
        o.plan = engine.plan(x.a, b);
    }
    return o;
}

/// Runs the searches of the instances `ids` to their ends. With `bad`, the values of some states are NaN.
void run(rl::HostBatchSearch& engine, Arrays& x, const std::vector<i32>& ids, u32 modulus, bool bad = false)
{
    const rl::TaskSuite& suite = *engine.suite();
    const u32 n = static_cast<u32>(ids.size()), W = suite.words(), NN = suite.numeric_words(), R = W + NN;
    const bool per_state = engine.config().scores == bs::Scores::State;
    std::vector<u64> starts(usize{n} * R);
    for (u32 b = 0; b < n; ++b)
        suite.initial_row(static_cast<u32>(ids[b]), starts.data() + usize{b} * R, W, NN);
    engine.init(x.a, ids.data(), {starts.data(), n, W, R, NN}, nullptr);
    std::vector<f32> values(per_state ? engine.config().evaluations : engine.config().successors);
    for (u32 step = 0; x.a.batch_control[bs::k_running]; ++step)
    {
        ASSERT_LT(step, 1'000'000u);
        engine.advance(x.a);
        std::ranges::fill(values, std::numeric_limits<f32>::quiet_NaN());  // past the live rows: never read
        const u32 rows = static_cast<u32>(x.a.count[0]);
        const u64* from = per_state ? x.a.batch_states : x.a.succ;
        const u32 live = per_state ? rows : static_cast<u32>(x.a.offsets[rows]);
        for (u32 i = 0; i < live; ++i)
        {
            const u64* row = from + usize{i} * R;
            const StateView state{row, W, NN ? row + W : nullptr, NN};
            values[i] = bad && hash::mix64(state.hash() + 5) % 41 == 3 ? std::numeric_limits<f32>::quiet_NaN()
                                                                      : value_of(state, modulus);
        }
        engine.supply(x.a, values.data(), false);
    }
}

rl::BatchSearchConfig config(bs::Algorithm algorithm, u32 width, u32 max_states, u32 searches = 1)
{
    rl::BatchSearchConfig c;
    c.algorithm = algorithm;
    c.searches = searches;
    c.width = width;
    c.max_states = max_states;
    c.parents = searches * width;
    c.successors = 1u << 14;
    c.evaluations = 1u << 10;
    return c;
}

Outcome batch(const TaskPtr& task, const rl::BatchSearchConfig& c, u32 modulus, bool bad = false)
{
    rl::HostBatchSearch engine(rl::TaskSuite::group({task}), c);
    Arrays x(engine, c.searches);
    run(engine, x, std::vector<i32>(c.searches, 0), modulus, bad);
    const Outcome first = outcome(engine, x, 0);
    for (u32 b = 1; b < c.searches; ++b)
        EXPECT_EQ(outcome(engine, x, b), first) << "search " << b;
    return first;
}

/// The host search with the same options.
Outcome host(const Task& task, const rl::BatchSearchConfig& c, u32 modulus)
{
    Hashed evaluator(modulus);
    search::BestFirstOptions o;
    o.evaluator = &evaluator;
    o.control.budget.max_states = c.max_states;
    if (c.max_expanded != ~u64{0})
        o.control.budget.max_expanded = c.max_expanded;
    search::BestFirstResult r;
    if (c.algorithm == bs::Algorithm::Beam)
    {
        o.beam_width = c.width;
        r = search::beam(task, o);
    }
    else
    {
        o.expansion_batch = c.width;
        o.weight = c.weight;
        o.reopen = c.reopen;
        r = c.algorithm == bs::Algorithm::Astar ? search::astar_eager(task, o) : search::gbfs_eager(task, o);
    }
    Outcome out;
    out.status = bs::status_code(r.status);
    out.expanded = r.stats.expanded;
    out.generated = r.stats.generated;
    out.states = r.stats.states;
    out.reopened = r.reopened;
    out.evaluations = r.evaluations;
    out.cost = r.status == search::SearchStatus::Solved ? r.cost : 0;
    if (r.status == search::SearchStatus::Solved)
        out.plan = r.plan;
    return out;
}

/// Equal to the host search; returns the reopenings.
u64 expect_host(const TaskPtr& task, const rl::BatchSearchConfig& c, u32 modulus, const std::string& what)
{
    const Outcome got = batch(task, c, modulus);
    EXPECT_EQ(got, host(*task, c, modulus))
        << what << " algorithm " << static_cast<int>(c.algorithm) << " width " << c.width << " max_states "
        << c.max_states << " max_expanded " << c.max_expanded << " weight " << c.weight << " reopen " << c.reopen
        << " modulus " << modulus;
    return got.reopened;
}

constexpr bs::Algorithm k_algorithms[] = {bs::Algorithm::Beam, bs::Algorithm::Gbfs, bs::Algorithm::Astar};

struct Case
{
    const char* domain;
    const char* problem;
};
constexpr Case k_cases[] = {{"blocks", "probBLOCKS-8-0.pddl"}, {"rollout", "p02.pddl"}, {"gripper", "p02.pddl"},
                            {"counters", "p02.pddl"},          {"triage", "p01.pddl"},  {"linking", "p03.pddl"}};
}  // namespace

TEST(BatchSearch, AStarReopensAsTheHostDoesWithRoundsOfSeveralStates)
{
    u64 reopened = 0;
    for (const Case& k : k_cases)
    {
        const TaskPtr task = test::distances::pddl_task(k.domain, k.problem);
        for (const u32 modulus : {5u, 40u})
            for (const u32 width : {2u, 3u, 7u, 64u})
                for (const f64 weight : {1.0, 2.5})
                    for (const bool reopen : {true, false})
                    {
                        rl::BatchSearchConfig c = config(bs::Algorithm::Astar, width, 1500);
                        c.weight = weight;
                        c.reopen = reopen;
                        reopened += expect_host(task, c, modulus, k.domain);
                    }
    }
    EXPECT_GT(reopened, 0u);
}

TEST(BatchSearch, EveryStateBudgetEndsASearchWhereTheHostEnds)
{
    for (const char* problem : {"p02.pddl"})
    {
        const TaskPtr task = test::distances::pddl_task("rollout", problem);
        for (const bs::Algorithm algorithm : k_algorithms)
            for (const u32 width : {3u, 64u})
                for (u32 max_states = 1; max_states < 200; ++max_states)
                    expect_host(task, config(algorithm, width, max_states), 0, "rollout");
    }
}

TEST(BatchSearch, EveryExpansionBudgetEndsASearchWhereTheHostEnds)
{
    const TaskPtr task = test::distances::pddl_task("counters", "p02.pddl");
    for (const bs::Algorithm algorithm : k_algorithms)
        for (const u32 width : {1u, 3u, 64u})
            for (u64 max_expanded = 0; max_expanded < 130; ++max_expanded)
            {
                rl::BatchSearchConfig c = config(algorithm, width, 500);
                c.max_expanded = max_expanded;
                expect_host(task, c, 5, "counters");
            }
}

TEST(BatchSearch, SearchesEveryCaseAsTheHost)
{
    for (const Case& k : k_cases)
    {
        const TaskPtr task = test::distances::pddl_task(k.domain, k.problem);
        for (const bs::Algorithm algorithm : k_algorithms)
            for (const u32 width : {1u, 3u, 64u})
                for (const u32 modulus : {0u, 5u})
                    expect_host(task, config(algorithm, width, 600), modulus, k.domain);
    }
}

TEST(BatchSearch, ValuesPerActionSearchAsValuesPerState)
{
    for (const Case& k : k_cases)
    {
        const TaskPtr task = test::distances::pddl_task(k.domain, k.problem);
        for (const bs::Algorithm algorithm : k_algorithms)
            for (const u32 width : {1u, 3u, 64u})
            {
                rl::BatchSearchConfig c = config(algorithm, width, 600);
                Outcome per_state = batch(task, c, 40);
                if (per_state.status == bs::status_code(search::SearchStatus::Unsolvable))
                    continue;  // a start of value +inf, which a search of action values never asks for
                c.scores = bs::Scores::Action;
                const Outcome per_action = batch(task, c, 40);
                per_state.evaluations = per_action.evaluations;  // of states here, of expanded parents there
                EXPECT_EQ(per_action, per_state) << k.domain << " width " << width;
            }
    }
}

TEST(BatchSearch, CapacitiesPoolAndOtherSearchesChangeNothing)
{
    const std::vector<TaskPtr> tasks{test::distances::pddl_task("blocks", "smedium.pddl"),
                                     test::distances::pddl_task("blocks", "probBLOCKS-8-0.pddl")};
    const rl::TaskSuitePtr suite = rl::TaskSuite::group(tasks);
    const auto pool = std::make_shared<ThreadPool>(4);
    SplitMix64 rng(3);
    std::vector<i32> ids{0, 1};
    while (ids.size() < 17)
        ids.push_back(static_cast<i32>(rng.bounded(2)));
    for (const bs::Algorithm algorithm : k_algorithms)
        for (const auto& [scores, bad] : {std::pair{bs::Scores::State, false}, std::pair{bs::Scores::Action, false},
                                          std::pair{bs::Scores::State, true}, std::pair{bs::Scores::Action, true}})
        {
            rl::BatchSearchConfig c = config(algorithm, 5, 200);
            c.scores = scores;
            const Outcome alone[2] = {batch(tasks[0], c, 5, bad), batch(tasks[1], c, 5, bad)};
            if (bad)
            {
                const u32 failed = bs::status_code(search::SearchStatus::Failed);
                EXPECT_TRUE(alone[0].status == failed || alone[1].status == failed);
            }
            c.searches = 17;
            for (u32 round = 0; round < 8; ++round)
            {
                c.parents = 1 + static_cast<u32>(rng.bounded(90));
                c.successors = 30 + static_cast<u32>(rng.bounded(400));
                c.evaluations = 1 + static_cast<u32>(rng.bounded(60));
                rl::HostBatchSearch engine(suite, c, round % 2 ? pool : nullptr);
                Arrays x(engine, c.searches);
                // twice in the same arrays, the instances in another order the second time
                for (u32 again = 0; again < 2; ++again)
                {
                    run(engine, x, ids, 5, bad);
                    for (u32 b = 0; b < c.searches; ++b)
                        EXPECT_EQ(outcome(engine, x, b),
                                  alone[static_cast<usize>(ids[b])])
                            << "search " << b << " round " << round << " again " << again;
                    std::ranges::reverse(ids);
                }
            }
        }
}

TEST(BatchSearch, RefusesOptionsThatItDoesNotTake)
{
    const rl::TaskSuitePtr suite = rl::TaskSuite::group({test::distances::pddl_task("blocks", "smedium.pddl")});
    const auto refused = [&](auto change)
    {
        rl::BatchSearchConfig c = config(bs::Algorithm::Beam, 4, 16);
        change(c);
        EXPECT_THROW(rl::HostBatchSearch(suite, c), std::invalid_argument);
    };
    refused([](auto& c) { c.width = 0; });
    refused([](auto& c) { c.width = 1025; });
    refused([](auto& c) { c.max_states = 0; });
    refused([](auto& c) { c.searches = 1u << 20, c.max_states = 1u << 20; });
    refused([](auto& c) { c.parents = 0; });
    refused([](auto& c) { c.weight = 2; });
    refused([](auto& c) { c.reopen = false; });
    refused([](auto& c) { c.algorithm = bs::Algorithm::Astar, c.weight = 0.5; });
    refused([](auto& c) { c.algorithm = bs::Algorithm::Astar, c.max_depth = 3; });
    refused([](auto& c) { c.algorithm = bs::Algorithm::Astar, c.scores = bs::Scores::Policy; });
    rl::HostBatchSearch engine(suite, config(bs::Algorithm::Beam, 4, 16));
    rl::BatchSearchArrays a;
    EXPECT_THROW(rl::HostBatchSearch::assign(a, "no such array", nullptr), std::invalid_argument);
}
