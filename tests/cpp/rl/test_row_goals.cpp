// Goals of states: the goal count (Successors::unsatisfied_goals), its users, and the goals that masks do not decide.
//   - The goal count is the number of parts of the goal that do not hold, counted here by definition over walks of a
//     small domain whose goals repeat literals and mix fluent and derived literals, numeric constraints, atoms that no
//     reachable state has, and statically false parts. It is 0 exactly in goal states.
//   - The heuristic, the layer order, SIW and the subproblem goal test use this number.
//   - A statically false goal is a dead end of every relaxation.
//   - GoalMasks::undecided names why a mask test cannot decide a goal, and the environments refuse such goals per env.

#include "../../../src/mymyr/search/iw_detail.hpp"
#include "../../../src/mymyr/search/layer_order_detail.hpp"
#include "../support/suite.hpp"
#include "mymyr/core/random.hpp"
#include "mymyr/frontend/domain.hpp"
#include "mymyr/heuristics/heuristic.hpp"
#include "mymyr/rl/env.hpp"
#include "mymyr/rl/task_arrays.hpp"
#include "mymyr/rl/task_table.hpp"
#include "mymyr/search/siw.hpp"
#include "mymyr/successor/successors.hpp"
#include "mymyr/task/task.hpp"
#include "mymyr/task/workspace.hpp"

#include <gtest/gtest.h>

#include <functional>
#include <memory>
#include <set>
#include <string>
#include <vector>

using namespace mymyr;

namespace
{
// Things are switched on and off; switching on raises a level. (never ?x) is a fluent that no reachable state has,
// (fixed ?x) is static, (limit ?x) a static function, and (ready ?x) and (dead ?x) are derived.
constexpr const char* k_domain = R"((define (domain parts)
 (:requirements :strips :typing :negative-preconditions :derived-predicates :numeric-fluents)
 (:types thing)
 (:predicates (on ?x - thing) (fixed ?x - thing) (never ?x - thing) (ready ?x - thing) (dead ?x - thing))
 (:functions (level ?x - thing) (limit ?x - thing))
 (:derived (ready ?x - thing) (and (on ?x) (fixed ?x)))
 (:derived (dead ?x - thing) (never ?x))
 (:action switch-on :parameters (?x - thing) :precondition (not (on ?x)) :effect (and (on ?x) (increase (level ?x) 1)))
 (:action switch-off :parameters (?x - thing) :precondition (on ?x) :effect (not (on ?x)))
 (:action spread :parameters (?x ?y - thing) :precondition (never ?x) :effect (never ?y))))";

std::string problem(const std::string& goal)
{
    return "(define (problem p) (:domain parts) (:objects a b c - thing)\n"
           " (:init (on c) (fixed a) (fixed c) (= (level a) 0) (= (level b) 0) (= (level c) 0)\n"
           "  (= (limit a) 2) (= (limit b) 1) (= (limit c) 0))\n (:goal " + goal + "))";
}

/// The task of a goal, with the slots of the reachable atoms alone (Atoms::Auto gives so small a task a slot per atom).
std::shared_ptr<const Task> make(const std::string& goal, TaskOptions::Atoms atoms = TaskOptions::Atoms::Reachable)
{
    static const auto domain = frontend::Domain::from_string(k_domain, "parts.pddl");
    return Task::create(*domain->instantiate_string(problem(goal), "p.pddl"), {.atoms = atoms});
}

/// A state by name: the atoms that are on and the levels.
struct Named
{
    bool on[3] = {false, false, true};
    f64 level[3] = {0, 0, 0};
};

Named read(const Task& t, StateView s)
{
    Named n{{false, false, false}, {0, 0, 0}};
    const formalism::TaskData& d = t.data();
    for (const test::Atom& a : test::atoms_of(t, s))
        if (d.str(d.predicates[a[0]].name) == "on")
            n.on[d.str(d.objects[a[1]].name)[0] - 'a'] = true;
    for (u32 i = 0; i < t.numeric_slots(); ++i)
        for (u32 k = 0; k < 3; ++k)
            if (t.numeric_name(i) == "(level " + std::string(1, static_cast<char>('a' + k)) + ")")
                n.level[k] = t.numeric_value(s, i);
    return n;
}

struct GoalCase
{
    std::string goal;
    std::function<u32(const Named&)> open;  // the parts that do not hold, by definition
    std::string undecided;                  // GoalMasks::undecided
};

const std::vector<GoalCase>& cases()
{
    static const std::string derived = "derived literals", numeric = "numeric constraints",
                             fixed = "a statically false part",
                             unreachable = "a positive literal over an atom that no reachable state has";
    static const std::vector<GoalCase> all = {
        {"(and)", [](const Named&) { return 0; }, ""},
        {"(and (on a) (on b) (not (on c)))", [](const Named& s) { return !s.on[0] + !s.on[1] + s.on[2]; }, ""},
        {"(and (on a) (on a) (not (on c)) (not (on c)) (on a))", [](const Named& s) { return !s.on[0] + s.on[2]; }, ""},
        {"(and (fixed a) (not (fixed b)) (on b))", [](const Named& s) { return !s.on[1]; }, ""},
        {"(and (not (never a)) (on b))", [](const Named& s) { return !s.on[1]; }, ""},
        {"(and (ready a) (ready a) (not (ready c)) (not (ready b)) (on b))",
         [](const Named& s) { return !s.on[0] + s.on[2] + !s.on[1]; }, derived},
        {"(and (ready b) (dead a) (on a))", [](const Named& s) { return 2u + !s.on[0]; }, unreachable},
        {"(and (on a) (>= (level a) 2) (<= (level c) (level b)) (= (level b) 1))",
         [](const Named& s) { return !s.on[0] + (s.level[0] < 2) + (s.level[2] > s.level[1]) + (s.level[1] != 1); },
         numeric},
        {"(and (>= (level a) (limit a)) (on c))", [](const Named& s) { return (s.level[0] < 2) + !s.on[2]; }, numeric},
        {"(and (ready c) (not (on b)) (> (level c) 0))",
         [](const Named& s) { return !s.on[2] + s.on[1] + !(s.level[2] > 0); }, derived},
        {"(and (> (limit a) (limit b)) (on a))", [](const Named& s) { return !s.on[0]; }, ""},
        {"(and (< (limit a) (limit b)) (on a))", [](const Named& s) { return 1u + !s.on[0]; }, fixed},
        {"(and (< (limit a) (limit b)) (fixed b) (on a) (not (on c)))",
         [](const Named& s) { return 1u + !s.on[0] + s.on[2]; }, fixed},
        {"(and (never a) (on b))", [](const Named& s) { return 1u + !s.on[1]; }, unreachable},
        {"(and (never a) (never b) (not (on b)))", [](const Named& s) { return 2u + s.on[1]; }, unreachable},
        {"(and (fixed b) (on a) (not (on c)))", [](const Named& s) { return 1u + !s.on[0] + s.on[2]; }, fixed},
        {"(and (fixed b) (not (fixed a)) (on a))", [](const Named& s) { return 1u + !s.on[0]; }, fixed},
        {"(and (on a) (not (on a)))", [](const Named& s) { return 1u + !s.on[0] + s.on[0]; }, fixed},
    };
    return all;
}

std::unique_ptr<heuristics::Heuristic> heuristic(const Task& t, heuristics::Kind kind,
                                                 heuristics::Evaluation evaluation = heuristics::Evaluation::Auto)
{
    heuristics::Options o;
    o.kind = kind;
    o.evaluation = evaluation;
    return heuristics::make_heuristic(t, o);
}

/// Calls f on the states of a seeded walk (no longer than `steps`) from the initial state.
void walk(const Task& t, u64 seed, u32 steps, const std::function<void(StateView)>& f)
{
    const WorkspaceLease ws = t.workspace();
    State s = t.initial_state();
    f(s.view());
    SplitMix64 rng(seed);
    for (u32 i = 0; i < steps; ++i)
    {
        const std::vector<Action> actions = ws->successors().applicable_actions(s.view());
        if (actions.empty())
            return;
        s = ws->successors().apply(s.view(), actions[rng.bounded(actions.size())].label());
        f(s.view());
    }
}
}  // namespace

TEST(RowGoals, TheGoalCountIsTheNumberOfOpenParts)
{
    using Atoms = TaskOptions::Atoms;
    for (const Atoms atoms : {Atoms::Reachable, Atoms::Dense, Atoms::Lazy})
        for (const GoalCase& c : cases())
        {
            SCOPED_TRACE(c.goal);
            const auto t = make(c.goal, atoms);
            const WorkspaceLease ws = t->workspace(), other = t->workspace();
            Successors& succ = ws->successors();
            const auto h = heuristic(*t, heuristics::Kind::GoalCount);
            const auto counter = search::detail::GoalTest::counter(*t, 2);
            search::LayerOrdering fewest;
            fewest.kind = search::LayerOrdering::Kind::GoalCount;
            search::LayerOrdering most = fewest;
            most.prefer_more_satisfied_goals = false;
            const search::detail::LayerOrderer order(*t, fewest), reverse(*t, most);
            std::set<u32> seen;
            walk(*t, 7, 300,
                 [&](StateView s)
                 {
                     const u32 want = c.open(read(*t, s));
                     seen.insert(want);
                     ASSERT_EQ(succ.unsatisfied_goals(s), want);
                     ASSERT_EQ(succ.is_goal(s), want == 0);
                     ASSERT_EQ(h->evaluate(s), want);
                     ASSERT_EQ(counter.unsatisfied(succ, s, false), want);
                     ASSERT_EQ(counter.test(succ, s, false), want < 2);
                     ASSERT_EQ(order.key(succ, s), want);
                     ASSERT_EQ(reverse.key(succ, s), ~want);
                     other->successors().prepare(s);
                     ASSERT_EQ(other->successors().unsatisfied_goals(), want);
                     ASSERT_EQ(other->successors().goal_holds(), want == 0);
                     ASSERT_EQ(counter.unsatisfied(other->successors(), s, true), want);
                 });
            EXPECT_TRUE(seen.size() > 1 || c.goal == "(and)" || c.goal == "(and (on a) (not (on a)))");
        }
    // with a slot per atom, masks decide a goal over an atom that no reachable state has
    EXPECT_EQ(rl::goal_masks(*make("(and (never a) (on b))", Atoms::Dense)).undecided, "");
}

TEST(RowGoals, TheGoalCountOfTheSuite)
{
    for (const test::SuiteTask& st : test::suite())
    {
        SCOPED_TRACE(st.name);
        const auto t = Task::from_text_file(test::task_path(st.name));
        test::Oracle oracle(t->data());
        const WorkspaceLease ws = t->workspace();
        walk(*t, 3, 60,
             [&](StateView s)
             {
                 const test::AtomSet fluent = test::atoms_of(*t, s), derived = oracle.derive(fluent);
                 std::set<std::pair<bool, test::Atom>> open;
                 for (const auto& l : t->data().literals_of(t->data().goal))
                 {
                     test::Atom a{static_cast<u32>(l.pred.v)};
                     for (formalism::Term x : t->data().terms_of(l))
                         a.push_back(formalism::term_object(x).v);
                     const auto kind = t->data().predicates[l.pred.v].kind;
                     const bool in = kind == formalism::PredKind::Derived ? derived.contains(a) : fluent.contains(a);
                     if (kind != formalism::PredKind::Static && in != l.positive)
                         open.insert({l.positive, a});
                 }
                 ASSERT_EQ(ws->successors().unsatisfied_goals(s), open.size());
                 ASSERT_EQ(ws->successors().is_goal(s), open.empty());
             });
    }
}

TEST(RowGoals, AStaticallyFalseGoalIsADeadEndOfEveryRelaxation)
{
    using heuristics::Kind;
    for (const std::string goal :
         {"(and (fixed b) (on a))", "(and (< (limit a) (limit b)) (on a))", "(and (on a) (not (on a)))", "(fixed b)"})
    {
        SCOPED_TRACE(goal);
        const auto t = make(goal);
        const State start = t->initial_state();
        const StateView s = start.view();
        for (const Kind kind :
             {Kind::Max, Kind::Add, Kind::FF, Kind::SetAdditive, Kind::H2, Kind::LmCut, Kind::LmCount})
            EXPECT_EQ(heuristic(*t, kind)->evaluate(s), heuristics::k_dead_end) << heuristics::to_string(kind);
        for (const Kind kind : {Kind::Max, Kind::Add, Kind::FF})
            EXPECT_EQ(heuristic(*t, kind, heuristics::Evaluation::Lifted)->evaluate(s),
                      heuristics::k_dead_end)
                << "lifted " << heuristics::to_string(kind);
        EXPECT_GE(heuristic(*t, Kind::GoalCount)->evaluate(s), 1);
    }
    // the static parts of a goal that can hold are no dead end
    const auto t = make("(and (fixed a) (> (limit a) (limit b)) (on a))");
    for (const Kind kind : {Kind::Max, Kind::Add, Kind::FF, Kind::SetAdditive, Kind::H2, Kind::LmCut})
        EXPECT_EQ(heuristic(*t, kind)->evaluate(t->initial_state().view()), 1);
}

TEST(RowGoals, SiwServesNumericConstraintsOneByOne)
{
    const auto t = make("(and (>= (level a) 1) (>= (level b) 1))");
    search::SiwOptions options;
    options.max_width = 2;
    const search::SiwResult r = search::siw(*t, options);
    ASSERT_EQ(r.status, search::SearchStatus::Solved);
    ASSERT_EQ(r.subproblems.size(), 2u);
    EXPECT_EQ(r.subproblems[0].unsatisfied_at_start, 2u);
    EXPECT_EQ(r.subproblems[1].unsatisfied_at_start, 1u);
    EXPECT_EQ(r.plan.size(), 2u);
    ASSERT_TRUE(r.goal_state);
    const WorkspaceLease ws = t->workspace();
    EXPECT_TRUE(ws->successors().is_goal(r.goal_state->view()));
}

TEST(RowGoals, MasksNameWhatTheyCannotDecide)
{
    for (const GoalCase& c : cases())
    {
        SCOPED_TRACE(c.goal);
        const auto t = make(c.goal);
        const rl::GoalMasks g = rl::goal_masks(*t);
        EXPECT_EQ(g.undecided, c.undecided);
        const auto table = rl::TaskTable::create({make("(on a)"), t});
        EXPECT_EQ(table->instance(0).goal_undecided, "");
        EXPECT_EQ(table->instance(1).goal_undecided, c.undecided);
        // an environment whose rows carry goal masks takes the instances' goals as masks too
        const u32 W = table->words(), NN = table->numeric_words();
        std::vector<u64> states(W + NN), pos(W), neg(W);
        i32 id = 0;
        rl::EnvBatch b;
        b.rows = 1;
        b.states = states.data();
        b.words = W;
        b.numeric_words = NN;
        b.task_ids = &id;
        EXPECT_NO_THROW(rl::check_env(*rl::TaskSuite::of(table), b, nullptr));
        b.goal_pos = pos.data();
        b.goal_neg = neg.data();
        std::string error;
        try
        {
            rl::check_env(*rl::TaskSuite::of(table), b, nullptr);
        }
        catch (const std::invalid_argument& e)
        {
            error = e.what();
        }
        const std::string refused = "mymyr: env: per-env goal masks cannot express the goal of instance 1 (it has " +
                                    c.undecided + "); use the instances' goal tests (no goal masks)";
        EXPECT_EQ(error, c.undecided.empty() ? "" : refused);
        if (g.undecided.empty())
        {
            const WorkspaceLease ws = t->workspace();
            walk(*t, 11, 100,
                 [&](StateView s)
                 {
                     bool holds = true;
                     for (u32 i = 0; i < g.pos.size(); ++i)
                         holds &= ((i < s.nw ? s.w[i] : 0) & g.pos[i]) == g.pos[i];
                     for (u32 i = 0; i < g.neg.size(); ++i)
                         holds &= ((i < s.nw ? s.w[i] : 0) & g.neg[i]) == 0;
                     ASSERT_EQ(holds, ws->successors().is_goal(s));
                 });
        }
    }
}
