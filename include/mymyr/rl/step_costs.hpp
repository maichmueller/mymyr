#pragma once
// The costs of the steps of batched environments (EnvConfig::costs, rl/env.hpp): the action costs of every instance of
// a suite, shared by the host's environments, the device's and the costs of the actions of an expansion.
//
// The cost of a step is heuristics::ActionCosts::step_cost under the instance's objective: 1 without action costs, the
// sum of the action's increases of total-cost, or the change of a metric over the state's numeric fluents. It is
// computed in double precision and reported as a float. A step that does not move costs 0.
//
// Thread-safety: immutable after construction; every member may be called from any thread.

#include "mymyr/core/types.hpp"
#include "mymyr/heuristics/action_costs.hpp"
#include "mymyr/rl/expand.hpp"
#include "mymyr/rl/task_suite.hpp"

#include <vector>

namespace mymyr
{
class ThreadPool;
}

namespace mymyr::rl
{
/// Actions that start in the states of a batch, as an expansion lists them.
struct ActionLabels
{
    const i32* parent = nullptr;   // [count] the state of each action; null: action i is of state i / (count / states)
    const i32* schema = nullptr;   // [count]; -1: no action
    const i32* binding = nullptr;  // [count, width] instance-local objects
    u64 count = 0;
    u32 width = 0;
};

class StepCosts
{
public:
    /// Throws std::invalid_argument for an instance whose steps have no cost of their own: a metric that is maximized or
    /// combines total-cost with other terms, a negative constant cost, an action that changes total-cost other than by
    /// increases (ActionCosts::check_step_costs).
    explicit StepCosts(TaskSuitePtr suite);
    /// The same of one task, as instance 0.
    explicit StepCosts(TaskPtr task);

    /// The objective of a (global) instance.
    [[nodiscard]] const heuristics::ActionCosts& of(u32 instance) const noexcept { return m_costs[instance]; }
    /// Whether some instance has a cost that depends on the state (conditional effects on total-cost, costs over numeric
    /// fluents, a metric over them). Else every cost is a function of the instance, the schema and the binding.
    [[nodiscard]] bool needs_state() const noexcept { return m_needs_state; }
    /// The cost of the step of (global) instance `instance` from state `row` ([words | numeric words], `words` atom words)
    /// by action (schema, binding [the schema's arity]); schema < 0: 0 (no move). The action is applicable there: for
    /// another one the result is the cost of (schema, binding) where it does not depend on the state, else NaN.
    [[nodiscard]] f32 step(u32 instance, const u64* row, u32 words, i32 schema, const i32* binding) const;
    /// The same with a successor generator of the instance's task, whose prepared state it may change, and scratch.
    [[nodiscard]] f32 step(u32 instance, const u64* row, u32 words, i32 schema, const i32* binding, Successors& succ,
                           std::vector<ObjectId>& label, StateBuilder& next) const;
    /// The costs of actions of `states`, whose instances are `ids` (null: instance 0): out[i] = step() of action i from
    /// its state. 0 where there is no action: a negative schema or parent, or a state with instance -1. An action that
    /// its state's instance does not have (a parent past the states, an instance outside, a schema or an object outside
    /// the instance, fewer binding columns than the schema's arity) raises std::invalid_argument (Invalid::Throw) or
    /// costs NaN (Invalid::Mark). An action that is not applicable in its state raises nothing and costs what step()
    /// says. The members of `pool` share the actions (Invalid::Throw then names some refused action, not always the
    /// first).
    void actions(const StateBatchView& states, const i32* ids, const ActionLabels& labels, f32* out, Invalid invalid,
                 ThreadPool* pool = nullptr) const;

private:
    void add(TaskPtr task);
    /// actions() of the labels [begin, end).
    void actions_between(const StateBatchView& states, const i32* ids, const ActionLabels& labels, u64 begin, u64 end,
                         f32* out, Invalid invalid) const;

    std::vector<TaskPtr> m_tasks;                  // per instance
    std::vector<heuristics::ActionCosts> m_costs;  // per instance
    bool m_needs_state = false;
};
}  // namespace mymyr::rl
