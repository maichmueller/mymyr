// The supporters of h_FF and set-additive on random propositional tasks with zero-cost actions, axioms, repeated
// preconditions and costs that saturate: values, relaxed plans and the goal reached by the relaxed plan equal an
// independent evaluation of the rule (heuristics/heuristic.hpp) written here as rounds over all operators, for unit
// costs, real costs and costs near 2^31 units (where the shortcut of uniform costs must not apply).

#include "mymyr/core/bitset.hpp"
#include "mymyr/frontend/domain.hpp"
#include "mymyr/heuristics/heuristic.hpp"
#include "mymyr/task/task.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <memory>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <vector>

using namespace mymyr;
namespace H = mymyr::heuristics;

namespace
{
constexpr u32 k_inf = ~u32{0};
constexpr u32 k_none = ~u32{0};

u32 sat_add(u32 a, u32 b)
{
    const u64 s = u64{a} + b;
    return s >= k_inf ? k_inf - 1 : static_cast<u32>(s);
}

struct RandomTask
{
    std::shared_ptr<const Task> task;
};

/// A random propositional task of `props` fluents, some derived atoms and `actions` actions whose costs are drawn
/// from `costs` (empty: no action costs).
RandomTask random_task(std::mt19937_64& rng, const std::vector<u32>& costs, bool axioms = true)
{
    auto pick = [&](u32 n) { return static_cast<u32>(rng() % n); };
    const u32 props = 4 + pick(6), derived = axioms ? pick(3) : 0, actions = 5 + pick(10);
    const u32 atoms = props + derived;
    std::ostringstream domain;
    domain << "(define (domain r) (:requirements :strips :derived-predicates" << (costs.empty() ? "" : " :action-costs")
           << ")\n (:predicates";
    for (u32 i = 0; i < atoms; ++i)
        domain << " (" << (i < props ? "p" : "d") << (i < props ? i : i - props) << ")";
    domain << ")";
    if (!costs.empty())
        domain << " (:functions (total-cost))";
    domain << "\n";
    auto atom = [&](u32 limit)
    {
        const u32 i = pick(limit);
        return std::string("(") + (i < props ? "p" : "d") + std::to_string(i < props ? i : i - props) + ")";
    };
    for (u32 d = 0; d < derived; ++d)
    {
        domain << " (:derived (d" << d << ") (and";
        for (u32 k = 1 + pick(3); k; --k)
            domain << " " << atom(props + d);  // over the fluents and the earlier derived atoms
        domain << "))\n";
    }
    for (u32 a = 0; a < actions; ++a)
    {
        domain << " (:action a" << a << " :parameters () :precondition (and";
        for (u32 k = pick(4); k; --k)
            domain << " " << atom(atoms);
        domain << ") :effect (and";
        for (u32 k = 1 + pick(2); k; --k)
            domain << " (p" << pick(props) << ")";
        if (pick(3) == 0)
            domain << " (not (p" << pick(props) << "))";
        if (!costs.empty())
            domain << " (increase (total-cost) " << costs[pick(static_cast<u32>(costs.size()))] << ")";
        domain << "))\n";
    }
    domain << ")";
    std::ostringstream problem;
    problem << "(define (problem q) (:domain r) (:init";
    for (u32 i = 0; i < props; ++i)
        if (pick(3) == 0)
            problem << " (p" << i << ")";
    if (!costs.empty())
        problem << " (= (total-cost) 0)";
    problem << ") (:goal (and";
    for (u32 k = 1 + pick(3); k; --k)
        problem << " " << atom(atoms);
    problem << "))";
    if (!costs.empty())
        problem << " (:metric minimize (total-cost))";
    problem << ")";
    const auto d = frontend::Domain::from_string(domain.str(), "d.pddl");
    return {Task::create(*d->instantiate_string(problem.str(), "p.pddl"))};
}

/// The rule of heuristics/heuristic.hpp as rounds over all operators: the pair (cost, level) of every proposition is
/// the least fixpoint of key(o) = (largest cost of the preconditions + cost(o), largest level + 1); the supporter of a
/// proposition is the smallest operator with its key; h_FF replaces an axiom by the supporter of its precondition one
/// level down with the smallest id.
struct Reference
{
    const H::RelaxedTask& R;
    bool real;
    std::vector<u32> cost, level;

    u32 op_cost(u32 o) const { return R.is_axiom(o) ? 0 : (real ? R.real_cost(R.ground_action(o)) : 1); }

    bool key(u32 o, u32& c, u32& l) const
    {
        u32 mc = 0, ml = 0;
        for (u32 q : R.pre(o))
        {
            if (cost[q] == k_inf)
                return false;
            mc = std::max(mc, cost[q]);
            ml = std::max(ml, level[q]);
        }
        c = sat_add(mc, op_cost(o));
        l = ml + 1;
        return true;
    }

    Reference(const H::RelaxedTask& r, bool real_costs, const std::vector<u32>& start)
        : R(r), real(real_costs), cost(r.num_props(), k_inf), level(r.num_props(), k_inf)
    {
        for (u32 p : start)
            cost[p] = level[p] = 0;
        for (bool changed = true; changed;)
        {
            changed = false;
            for (u32 o = 0; o < R.num_ops(); ++o)
            {
                u32 c, l;
                if (!key(o, c, l))
                    continue;
                for (u32 q : R.eff(o))
                    if (std::pair(c, l) < std::pair(cost[q], level[q]))
                    {
                        cost[q] = c;
                        level[q] = l;
                        changed = true;
                    }
            }
        }
    }

    u32 supporter(u32 p) const
    {
        if (level[p] == 0)
            return k_none;
        for (u32 o = 0; o < R.num_ops(); ++o)
        {
            u32 c, l;
            if (key(o, c, l) && c == cost[p] && l == level[p] && std::ranges::find(R.eff(o), p) != R.eff(o).end())
                return o;
        }
        return k_none;
    }

    u32 supporter_ff(u32 p) const
    {
        const u32 o = supporter(p);
        if (o == k_none || !R.is_axiom(o))
            return o;
        u32 x = k_none;
        for (u32 q : R.pre(o))
            if (level[q] + 1 == level[p] && q < x)
                x = q;
        return x == k_none ? k_none : supporter_ff(x);
    }

    /// h and the ground actions of the relaxed plan; k_inf: a dead end.
    u64 value(bool ff, std::set<u32>& plan) const
    {
        for (u32 g : R.goal())
            if (cost[g] == k_inf)
                return k_inf;
        u64 h = 0;
        std::set<u32> seen;
        std::vector<u32> stack(R.goal().begin(), R.goal().end());
        while (!stack.empty())
        {
            const u32 x = stack.back();
            stack.pop_back();
            if (!seen.insert(x).second)
                continue;
            const u32 o = ff ? supporter_ff(x) : supporter(x);
            if (o == k_none)
                continue;
            for (u32 q : R.pre(o))
                stack.push_back(q);
            if (R.is_axiom(o))
                continue;
            const u32 ga = R.ground_action(o);
            const u32 c = real ? R.real_cost(ga) : 1;
            if (plan.insert(ga).second || !ff)
                h += c;
        }
        return std::min<u64>(h, k_inf - 1);
    }
};

/// Whether the ground actions of `plan` and every axiom reach the goal propositions from `start`.
bool plan_reaches_goal(const H::RelaxedTask& R, const std::vector<u32>& start, const std::set<u32>& plan)
{
    std::vector<u8> has(R.num_props(), 0);
    for (u32 p : start)
        has[p] = 1;
    for (bool changed = true; changed;)
    {
        changed = false;
        for (u32 o = 0; o < R.num_ops(); ++o)
        {
            if (!R.is_axiom(o) && !plan.contains(R.ground_action(o)))
                continue;
            if (!std::ranges::all_of(R.pre(o), [&](u32 q) { return has[q]; }))
                continue;
            for (u32 q : R.eff(o))
                if (!has[q])
                    has[q] = changed = true;
        }
    }
    return std::ranges::all_of(R.goal(), [&](u32 g) { return has[g]; });
}

void check(const std::vector<u32>& costs, H::Costs mode, u32 seed, u32 tasks, bool axioms = true)
{
    std::mt19937_64 rng(seed);
    u64 finite = 0;
    for (u32 t = 0; t < tasks; ++t)
    {
        const RandomTask r = random_task(rng, costs, axioms);
        const Task& task = *r.task;
        const auto R = H::ground(task);
        ASSERT_TRUE(R);
        const bool real = mode == H::Costs::Real;
        if (real && !R->real_costs_available())
            continue;
        std::vector<u32> start;
        const State initial = task.initial_state();
        const StateView s = initial.view();
        bits::for_each(s.w, s.nw,
                       [&](u64 slot)
                       {
                           const u32 p = R->fluent_props(task.atoms().canonical(AtomKind::Fluent, static_cast<u32>(slot))).first;
                           if (p != H::RelaxedTask::k_none)
                               start.push_back(p);
                       });
        const Reference ref(*R, real, start);
        bool has_axioms = false;
        for (u32 o = 0; o < R->num_ops(); ++o)
            has_axioms |= R->is_axiom(o);
        for (const bool ff : {true, false})
        {
            SCOPED_TRACE("task " + std::to_string(t) + (ff ? " ff" : " set_additive"));
            H::Options o;
            o.kind = ff ? H::Kind::FF : H::Kind::SetAdditive;
            o.costs = mode;
            o.relaxed = R;
            const auto h = H::make_heuristic(task, o);
            const f64 got = h->evaluate(s);
            std::set<u32> plan;
            const u64 want = R->goal_unreachable() ? k_inf : ref.value(ff, plan);
            if (want == k_inf)
            {
                EXPECT_EQ(got, H::k_dead_end);
                continue;
            }
            ++finite;
            EXPECT_EQ(got, static_cast<f64>(want) / (real ? R->cost_scale() : 1));
            std::set<u32> got_plan;
            for (const Action& a : h->relaxed_plan())
                got_plan.insert(R->find_ground_action(a.label()));
            EXPECT_EQ(got_plan, plan);
            // h_FF follows one precondition of an axiom, so its plan reaches the goal where no axiom has several
            if (!ff || !has_axioms)
            {
                EXPECT_TRUE(plan_reaches_goal(*R, start, got_plan));
            }
            if (ff)
            {
                u64 sum = 0;
                for (u32 ga : got_plan)
                    sum += real ? R->real_cost(ga) : 1;
                EXPECT_EQ(std::min<u64>(sum, k_inf - 1), want);
            }
        }
    }
    EXPECT_GT(finite, tasks / 2u);
}
}  // namespace

TEST(SupporterRule, UnitCosts) { check({}, H::Costs::Unit, 1, 400); }

TEST(SupporterRule, RealCostsWithZeroCostActions) { check({0, 0, 1, 2, 3}, H::Costs::Real, 2, 400); }

TEST(SupporterRule, EveryActionCostsTheSame) { check({2}, H::Costs::Real, 3, 200); }

TEST(SupporterRule, UnitCostsWithoutAxioms) { check({}, H::Costs::Unit, 7, 300, false); }

TEST(SupporterRule, CostsThatSaturateTheSumOfAChain)
{
    // three of these in a chain pass 2^32 - 2: the level, not the cost, orders the supporters then
    check({1500000000, 1500000000, 7, 0}, H::Costs::Real, 4, 400);
    check({1500000000}, H::Costs::Real, 5, 200);
}

TEST(SupporterRule, TheShortcutOfUniformCostsNeedsRoomBelowTheCap)
{
    std::mt19937_64 rng(6);
    bool shortcut = false, level_rule = false;
    for (u32 t = 0; t < 200; ++t)
        for (const u32 cost : {100000000u, 1500000000u})
        {
            const RandomTask r = random_task(rng, {cost}, false);
            const auto R = H::ground(*r.task);
            ASSERT_TRUE(R);
            ASSERT_TRUE(R->real_costs_available());
            const u32 c = H::uniform_cost(*R, true);
            if (R->num_ops() == 0)
                continue;
            EXPECT_EQ(c != 0, u64{cost} * R->num_props() < u64{k_inf});
            shortcut |= c != 0;
            level_rule |= c == 0;
        }
    EXPECT_TRUE(shortcut);
    EXPECT_TRUE(level_rule);
}
