#pragma once
// Serialized iterated width.
//
//   mymyr::search::SiwOptions o;
//   o.max_width = 2;
//   mymyr::search::SiwResult r = mymyr::search::siw(*task, o);
//
// SIW runs the IW ladder (search/iw.hpp, with all of its conventions and options) repeatedly: each subproblem starts
// at the state the previous one reached and ends at the first state with a smaller goal count than its start: fewer of
// the distinct fluent and derived literals and the numeric constraints of the task's goal are unsatisfied
// (Successors::unsatisfied_goals; goals achieved earlier may be undone). It stops when the search goal
// (SearchControl::goal, the task goal by default) holds, or when a subproblem's ladder exhausts every pass
// (status Exhausted) or stops on a budget. A solved SIW's plan is the concatenation of the subplans;
// an unsolved one has an empty plan, and partial_plan holds the subplans of the subproblems solved before the one
// that failed (the path to the state where that one started).
//
// Budgets: max_seconds, max_states and max_expanded bound the whole SIW (every pass of every subproblem together);
// IwOptions::max_expanded_local caps each IW pass and max_depth the depth within each pass, as in iw().
// blocked_states and the observer are forwarded to every pass of every subproblem.
// Observer: on_start and on_end once, on_pass per IW pass, on_solution once with the whole plan.

#include "mymyr/search/iw.hpp"

namespace mymyr::search
{
/// SIW takes the IW options: max_width is the width limit of every subproblem's ladder.
using SiwOptions = IwOptions;

struct SiwSubproblem
{
    SearchStatus status = SearchStatus::Exhausted;
    u32 unsatisfied_at_start = 0;  // the goal count of the subproblem's start state
    u32 plan_length = 0;
    u32 effective_width = 0;       // arity of the pass that solved it
    std::vector<IwPassStatistics> passes;
};

struct SiwResult
{
    SearchStatus status = SearchStatus::Exhausted;
    std::vector<Action> plan;          // empty unless solved
    std::vector<Action> partial_plan;  // unless solved: the subplans of the solved subproblems (empty when solved)
    double cost = 0;  // the plan's cost under the task's metric, from the start state; 0 unless solved
    std::optional<State> goal_state;
    std::vector<SiwSubproblem> subproblems;  // including a last one that failed
    SearchStatistics stats;                  // over every pass of every subproblem (memory_bytes: the largest pass's)
    u32 max_effective_width = 0;             // over the solved subproblems
    std::string message;
    u32 fluent_slots = 0;
};

[[nodiscard]] SiwResult siw(const Task& task, const SiwOptions& options = {});
}  // namespace mymyr::search
