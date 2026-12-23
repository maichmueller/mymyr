// The costs of the steps of batched environments (include/mymyr/rl/step_costs.hpp).

#include "mymyr/rl/step_costs.hpp"

#include "mymyr/core/bitset.hpp"
#include "mymyr/successor/successors.hpp"
#include "mymyr/task/task.hpp"
#include "mymyr/task/workspace.hpp"

#include <algorithm>
#include <utility>

namespace mymyr::rl
{
StepCosts::StepCosts(TaskSuitePtr suite) : m_suite(std::move(suite))
{
    m_costs.reserve(m_suite->size());
    for (u32 i = 0; i < m_suite->size(); ++i)
    {
        const heuristics::ActionCosts& c = m_costs.emplace_back(*m_suite->task(i));
        c.check_step_costs();
        m_needs_state = m_needs_state || c.step_needs_state();
    }
}

f32 StepCosts::step(u32 instance, const u64* row, u32 words, i32 schema, const i32* binding) const
{
    if (schema < 0)
        return 0.0f;
    const WorkspaceLease lease = m_suite->task(instance)->workspace();
    std::vector<ObjectId> label;
    StateBuilder next;
    return step(instance, row, words, schema, binding, lease->successors(), label, next);
}

f32 StepCosts::step(u32 instance, const u64* row, u32 words, i32 schema, const i32* binding, Successors& succ,
                    std::vector<ObjectId>& label, StateBuilder& next) const
{
    if (schema < 0)
        return 0.0f;
    const heuristics::ActionCosts& costs = m_costs[instance];
    const u32 s = static_cast<u32>(schema);
    label.resize(succ.arity(s));
    for (usize k = 0; k < label.size(); ++k)
        label[k] = ObjectId{static_cast<u32>(binding[k])};
    if (!costs.step_needs_state(s))
        return static_cast<f32>(costs.step_cost(s, label.data()));
    const Task& task = *m_suite->task(instance);
    const u32 nn = task.numeric_words();
    const StateView from{row, bits::trimmed_size(row, std::min(words, task.words())), nn ? row + words : nullptr, nn};
    return static_cast<f32>(
        costs.step_cost(succ.apply_with_delta(from, ActionLabel{SchemaId{s}, label}, next), costs.value(from)));
}
}  // namespace mymyr::rl
