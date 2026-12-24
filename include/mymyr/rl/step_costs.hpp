#pragma once
// The costs of the steps of batched environments (EnvConfig::costs, rl/env.hpp): the action costs of every instance of
// a suite, shared by the host's environments and the device's.
//
// The cost of a step is heuristics::ActionCosts::step_cost under the instance's objective: 1 without action costs, the
// sum of the action's increases of total-cost, or the change of a metric over the state's numeric fluents. It is
// computed in double precision and reported as a float. A step that does not move costs 0.
//
// Thread-safety: immutable after construction; every member may be called from any thread.

#include "mymyr/core/types.hpp"
#include "mymyr/heuristics/action_costs.hpp"
#include "mymyr/rl/task_suite.hpp"

#include <vector>

namespace mymyr::rl
{
class StepCosts
{
public:
    /// Throws std::invalid_argument for an instance whose steps have no cost of their own: a metric that is maximized or
    /// combines total-cost with other terms, a negative constant cost, an action that changes total-cost other than by
    /// increases (ActionCosts::check_step_costs).
    explicit StepCosts(TaskSuitePtr suite);

    /// The objective of a (global) instance.
    [[nodiscard]] const heuristics::ActionCosts& of(u32 instance) const noexcept { return m_costs[instance]; }
    /// Whether some instance has a cost that depends on the state (conditional effects on total-cost, costs over numeric
    /// fluents, a metric over them). Else every cost is a function of the instance, the schema and the binding.
    [[nodiscard]] bool needs_state() const noexcept { return m_needs_state; }
    /// The cost of the step of (global) instance `instance` from state `row` ([words | numeric words], `words` atom words)
    /// by action (schema, binding [the schema's arity]), which is applicable there; schema < 0: 0 (no move).
    [[nodiscard]] f32 step(u32 instance, const u64* row, u32 words, i32 schema, const i32* binding) const;
    /// The same with a successor generator of the instance's task, whose prepared state it may change, and scratch.
    [[nodiscard]] f32 step(u32 instance, const u64* row, u32 words, i32 schema, const i32* binding, Successors& succ,
                           std::vector<ObjectId>& label, StateBuilder& next) const;

private:
    TaskSuitePtr m_suite;
    std::vector<heuristics::ActionCosts> m_costs;  // per instance
    bool m_needs_state = false;
};
}  // namespace mymyr::rl
