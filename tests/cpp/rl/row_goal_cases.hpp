#pragma once
// A small domain with a goal of every kind, and the states of its tasks with their goal counts by definition
// (tests/cpp/rl/test_row_goals.cpp, tests/cuda/test_device_row_goals.cpp): goals that repeat literals and mix fluent and
// derived literals, numeric constraints, atoms that no reachable state has, and statically false parts.

#include "../support/suite.hpp"
#include "mymyr/core/random.hpp"
#include "mymyr/frontend/domain.hpp"
#include "mymyr/rl/expand.hpp"
#include "mymyr/rl/task_suite.hpp"
#include "mymyr/rl/task_table.hpp"
#include "mymyr/successor/successors.hpp"
#include "mymyr/task/task.hpp"
#include "mymyr/task/workspace.hpp"

#include <algorithm>
#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace mymyr::test::goals
{
// Things are switched on and off; switching on raises a level. (never ?x) is a fluent that no reachable state has,
// (fixed ?x) is static, (limit ?x) a static function, and (ready ?x) and (dead ?x) are derived.
inline constexpr const char* k_domain = R"((define (domain parts)
 (:requirements :strips :typing :negative-preconditions :derived-predicates :numeric-fluents)
 (:types thing)
 (:predicates (on ?x - thing) (fixed ?x - thing) (never ?x - thing) (ready ?x - thing) (dead ?x - thing))
 (:functions (level ?x - thing) (limit ?x - thing))
 (:derived (ready ?x - thing) (and (on ?x) (fixed ?x)))
 (:derived (dead ?x - thing) (never ?x))
 (:action switch-on :parameters (?x - thing) :precondition (not (on ?x)) :effect (and (on ?x) (increase (level ?x) 1)))
 (:action switch-off :parameters (?x - thing) :precondition (on ?x) :effect (not (on ?x)))
 (:action spread :parameters (?x ?y - thing) :precondition (never ?x) :effect (never ?y))))";

inline std::string problem(const std::string& goal)
{
    return "(define (problem p) (:domain parts) (:objects a b c - thing)\n"
           " (:init (on c) (fixed a) (fixed c) (= (level a) 0) (= (level b) 0) (= (level c) 0)\n"
           "  (= (limit a) 2) (= (limit b) 1) (= (limit c) 0))\n (:goal " + goal + "))";
}

/// The task of a goal, with the slots of the reachable atoms alone (Atoms::Auto gives so small a task a slot per atom).
inline std::shared_ptr<const Task> make(const std::string& goal,
                                        const TaskOptions& options = {.atoms = TaskOptions::Atoms::Reachable})
{
    static const auto domain = frontend::Domain::from_string(k_domain, "parts.pddl");
    return Task::create(*domain->instantiate_string(problem(goal), "p.pddl"), options);
}

/// A state by name: the atoms that are on and the levels.
struct Named
{
    bool on[3] = {false, false, true};
    f64 level[3] = {0, 0, 0};
};

inline Named read(const Task& t, StateView s)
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

inline const std::vector<GoalCase>& cases()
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

/// Calls f on the states of a seeded walk (no longer than `steps`) from the initial state.
inline void walk(const Task& t, u64 seed, u32 steps, const std::function<void(StateView)>& f)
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

/// Rows of random instances of one table over every goal, with their goal counts by definition.
struct Rows
{
    rl::TaskSuitePtr suite;
    std::vector<u64> words;
    std::vector<i32> ids, open;

    explicit Rows(const TaskOptions& options = {.atoms = TaskOptions::Atoms::Reachable}, u32 count = 3000)
    {
        std::vector<TaskPtr> tasks;
        std::vector<std::vector<std::pair<std::vector<u64>, i32>>> states;
        for (const GoalCase& c : cases())
            tasks.push_back(make(c.goal, options));
        suite = rl::TaskSuite::of(rl::TaskTable::create(tasks));
        const u32 W = suite->words(), NN = suite->numeric_words();
        for (usize g = 0; g < tasks.size(); ++g)
        {
            auto& of = states.emplace_back();
            walk(*tasks[g], g, 60,
                 [&](StateView s)
                 {
                     std::vector<u64> row(W + NN);
                     std::copy_n(s.w, s.nw, row.begin());
                     std::copy_n(s.num, s.nnum, row.begin() + W);
                     of.emplace_back(std::move(row), static_cast<i32>(cases()[g].open(read(*tasks[g], s))));
                 });
        }
        SplitMix64 rng(1);
        for (u32 i = 0; i < count; ++i)
        {
            const usize g = rng.bounded(tasks.size());
            const auto& [row, parts] = states[g][rng.bounded(states[g].size())];
            words.insert(words.end(), row.begin(), row.end());
            ids.push_back(static_cast<i32>(g));
            open.push_back(parts);
        }
    }
    [[nodiscard]] u64 size() const { return ids.size(); }
    [[nodiscard]] rl::StateBatchView view() const
    {
        const u32 W = suite->words(), NN = suite->numeric_words();
        return {words.data(), size(), W, W + NN, NN};
    }
};
}  // namespace mymyr::test::goals
