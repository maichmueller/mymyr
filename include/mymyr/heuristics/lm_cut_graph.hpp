#pragma once
// The operators of LM-cut over a grounded relaxation, shared by the CPU heuristic (search::Heuristic) and the CUDA
// ones: one operator per ground action and distinct precondition (the action's precondition with the condition of an
// effect instance; an instance whose static condition fails has none) and one per ground axiom, then the goal operator,
// whose preconditions are the goal of an evaluation. Two propositions join those of the grounding: `init`, the
// precondition of the operators without one, which holds in every state, and `goal`, which the goal operator adds.

#include "mymyr/core/types.hpp"
#include "mymyr/heuristics/relaxed_task.hpp"

#include <vector>

namespace mymyr::heuristics
{
struct LmCutGraph
{
    u32 num_props = 0;  // those of the grounding; init == num_props, goal == num_props + 1
    u32 num_ops = 0;    // without the goal operator, whose index this is
    u32 init = 0, goal = 0;
    // CSR, operator -> preconditions (each once, in the grounding's order) and effects (ascending, each once)
    std::vector<u32> pre_begin, pre, eff_begin, eff;
    // CSR, proposition (num_props + 2) -> the operators with it as a precondition / as an effect, ascending
    std::vector<u32> pre_of_begin, pre_of, ach_begin, ach;
    std::vector<u32> op_ga;    // [num_ops + 1] the ground action of an operator; ~0 for an axiom and the goal operator
    std::vector<u32> ga_cost;  // the cost of a ground action (the relaxation's integer cost, or 1)
    std::vector<u32> ga_ops_begin, ga_ops;  // CSR, ground action -> its operators
    std::vector<u32> false_props;           // the "false" propositions, ascending
};

/// The operators of `R` with its real costs (`real`) or unit costs.
[[nodiscard]] LmCutGraph lm_cut_graph(const RelaxedTask& R, bool real);
}  // namespace mymyr::heuristics
