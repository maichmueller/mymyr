// The arrays of a relaxed grounding for the device kernels (heuristic_tables.hpp).

#include "heuristic_tables.hpp"

namespace mymyr::cuda::hk
{
PackedRelaxed pack_relaxed(const heuristics::RelaxedTask& X, bool real, bool h2, std::vector<u32>& words,
                           std::vector<u8>& bytes)
{
    const u32 P = X.num_props(), O = X.num_ops(), GA = X.num_ground_actions();
    std::vector<u32> pre_begin{0}, pre, eff_begin{0}, eff, opcost(O), op_ga(O), ga_cost(GA), pre_of_begin{0}, pre_of;
    std::vector<u8> axiom(O), negative(P), is_goal(P, 0);
    for (u32 op = 0; op < O; ++op)
    {
        for (u32 q : X.pre(op))
            pre.push_back(q);
        pre_begin.push_back(static_cast<u32>(pre.size()));
        for (u32 q : X.eff(op))
            eff.push_back(q);
        eff_begin.push_back(static_cast<u32>(eff.size()));
        axiom[op] = X.is_axiom(op) ? 1 : 0;
        op_ga[op] = X.ground_action(op);
        opcost[op] = axiom[op] ? 0 : (real ? X.real_cost(op_ga[op]) : 1);
    }
    for (u32 ga = 0; ga < GA; ++ga)
        ga_cost[ga] = real ? X.real_cost(ga) : 1;
    for (u32 p = 0; p < P; ++p)
    {
        for (u32 op : X.pre_of(p))
            pre_of.push_back(op);
        pre_of_begin.push_back(static_cast<u32>(pre_of.size()));
        negative[p] = X.negative(p) ? 1 : 0;
    }
    // the achievers (ascending), and the uniform cost: every operator an action of one positive cost
    std::vector<u32> ach_begin(P + 1, 0), ach;
    for (u32 op = 0; op < O; ++op)
        for (u32 j = eff_begin[op]; j < eff_begin[op + 1]; ++j)
            ++ach_begin[eff[j] + 1];
    for (u32 p = 0; p < P; ++p)
        ach_begin[p + 1] += ach_begin[p];
    {
        ach.resize(ach_begin[P]);
        std::vector<u32> fill(ach_begin.begin(), ach_begin.end() - 1);
        for (u32 op = 0; op < O; ++op)
            for (u32 j = eff_begin[op]; j < eff_begin[op + 1]; ++j)
                ach[fill[eff[j]]++] = op;
    }
    const u32 uniform = heuristics::uniform_cost(X, real);
    std::vector<u32> zero(X.zero_ops().begin(), X.zero_ops().end()), goal(X.goal().begin(), X.goal().end());
    for (u32 g : goal)
        is_goal[g] = 1;
    PackedRelaxed t;
    t.h2 = h2;
    t.pre_begin = append_section(words, pre_begin);
    t.pre = append_section(words, pre);
    t.eff_begin = append_section(words, eff_begin);
    t.eff = append_section(words, eff);
    t.opcost = append_section(words, opcost);
    t.op_ga = append_section(words, op_ga);
    t.ga_cost = append_section(words, ga_cost);
    t.pre_of_begin = append_section(words, pre_of_begin);
    t.pre_of = append_section(words, pre_of);
    t.zero_ops = append_section(words, zero);
    t.goal = append_section(words, goal);
    t.ach_begin = append_section(words, ach_begin);
    t.ach = append_section(words, ach);
    t.axiom = append_section(bytes, axiom);
    t.negative = append_section(bytes, negative);
    t.is_goal = append_section(bytes, is_goal);
    if (h2)
    {
        std::vector<u32> comp(P, k_none), ga_begin(GA + 1, 0), ga_ops;
        for (u32 p = 0; p < P; ++p)
            if (X.negative(p))
            {
                const u32 pos = X.fluent_props(X.prop_atom(p)).first;
                comp[p] = pos;
                if (pos != k_none)
                    comp[pos] = p;
            }
        for (u32 op = 0; op < O; ++op)
            if (!X.is_axiom(op))
                ++ga_begin[X.ground_action(op) + 1];
        for (u32 ga = 0; ga < GA; ++ga)
            ga_begin[ga + 1] += ga_begin[ga];
        ga_ops.resize(ga_begin[GA]);
        std::vector<u32> fill = ga_begin;
        for (u32 op = 0; op < O; ++op)
            if (!X.is_axiom(op))
                ga_ops[fill[X.ground_action(op)]++] = op;
        std::vector<u32> excl_begin{0}, excl, tmp;
        auto falsified = [&](u32 op)
        {
            tmp.insert(tmp.end(), X.del(op).begin(), X.del(op).end());
            for (u32 p : X.eff(op))
                if (comp[p] != k_none)
                    tmp.push_back(comp[p]);
        };
        for (u32 op = 0; op < O; ++op)
        {
            tmp.assign(X.eff(op).begin(), X.eff(op).end());
            falsified(op);
            if (!X.is_axiom(op))
            {
                const u32 ga = X.ground_action(op);
                for (u32 j = ga_begin[ga]; j < ga_begin[ga + 1]; ++j)
                    if (ga_ops[j] != op && X.unconditional(ga_ops[j]))
                        falsified(ga_ops[j]);
            }
            std::sort(tmp.begin(), tmp.end());
            tmp.erase(std::unique(tmp.begin(), tmp.end()), tmp.end());
            excl.insert(excl.end(), tmp.begin(), tmp.end());
            excl_begin.push_back(static_cast<u32>(excl.size()));
        }
        t.complement = append_section(words, comp);
        t.excl_begin = append_section(words, excl_begin);
        t.excl = append_section(words, excl);
        t.ga_ops_begin = append_section(words, ga_begin);
        t.ga_ops = append_section(words, ga_ops);
    }
    t.P = P;
    t.O = O;
    t.G = static_cast<u32>(goal.size());
    t.GA = GA;
    t.num_zero = static_cast<u32>(zero.size());
    // the frontier reads a settled proposition's pre_of list with this many lanes (folding: thousands of entries per
    // list; most groundings: a few, with some long ones), the relaxed plan its achievers (uniform costs)
    t.pre_of_lanes = mean_lanes(pre_of_begin);
    t.ach_lanes = mean_lanes(ach_begin);
    t.uniform_cost = uniform;
    t.goal_unreachable = X.goal_unreachable() ? 1 : 0;
    return t;
}

PackedLmCut pack_lm_cut(const heuristics::RelaxedTask& X, bool real, std::vector<u32>& words)
{
    const heuristics::LmCutGraph g = heuristics::lm_cut_graph(X, real);
    const std::vector<u32> goal(X.goal().begin(), X.goal().end());
    PackedLmCut t;
    t.P = g.num_props;
    t.O = g.num_ops;
    t.GA = static_cast<u32>(g.ga_cost.size());
    t.G = static_cast<u32>(goal.size());
    t.num_false = static_cast<u32>(g.false_props.size());
    t.goal_unreachable = X.goal_unreachable() ? 1 : 0;
    t.pre_begin = append_section(words, g.pre_begin);
    t.pre = append_section(words, g.pre);
    t.eff_begin = append_section(words, g.eff_begin);
    t.eff = append_section(words, g.eff);
    t.pre_of_begin = append_section(words, g.pre_of_begin);
    t.pre_of = append_section(words, g.pre_of);
    t.ach_begin = append_section(words, g.ach_begin);
    t.ach = append_section(words, g.ach);
    t.op_ga = append_section(words, g.op_ga);
    t.ga_cost = append_section(words, g.ga_cost);
    t.ga_ops_begin = append_section(words, g.ga_ops_begin);
    t.ga_ops = append_section(words, g.ga_ops);
    t.false_props = append_section(words, g.false_props);
    t.goal = append_section(words, goal);
    return t;
}
}  // namespace mymyr::cuda::hk
