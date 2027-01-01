// The costs of the steps of batched environments (include/mymyr/rl/step_costs.hpp).

#include "mymyr/rl/step_costs.hpp"

#include "mymyr/core/bitset.hpp"
#include "mymyr/core/thread_pool.hpp"
#include "mymyr/successor/successors.hpp"
#include "mymyr/task/task.hpp"
#include "mymyr/task/workspace.hpp"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

namespace mymyr::rl
{
StepCosts::StepCosts(TaskSuitePtr suite)
{
    m_tasks.reserve(suite->size());
    m_costs.reserve(suite->size());
    for (u32 i = 0; i < suite->size(); ++i)
        add(suite->task(i));
}

StepCosts::StepCosts(TaskPtr task) { add(std::move(task)); }

void StepCosts::add(TaskPtr task)
{
    const heuristics::ActionCosts& c = m_costs.emplace_back(*task);
    c.check_step_costs();
    m_needs_state = m_needs_state || c.step_needs_state();
    m_tasks.push_back(std::move(task));
}

f32 StepCosts::step(u32 instance, const u64* row, u32 words, i32 schema, const i32* binding) const
{
    if (schema < 0)
        return 0.0f;
    const WorkspaceLease lease = m_tasks[instance]->workspace();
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
    const Task& task = *m_tasks[instance];
    const u32 nn = task.numeric_words();
    const StateView from{row, bits::trimmed_size(row, std::min(words, task.words())), nn ? row + words : nullptr, nn};
    succ.prepare(from);
    Delta delta;
    if (!succ.apply_prepared(from, ActionLabel{SchemaId{s}, label}, next, &delta))
        return std::numeric_limits<f32>::quiet_NaN();
    return static_cast<f32>(costs.step_cost(delta, costs.value(from)));
}

void StepCosts::actions(const StateBatchView& states, const i32* ids, const ActionLabels& labels, f32* out,
                        Invalid invalid, ThreadPool* pool) const
{
    if (!labels.count)
        return;
    for (const TaskPtr& task : m_tasks)
        task->require_deterministic("action_costs (the cost of an action is that of the outcome drawn; the steps of "
                                    "an environment with costs=True give it)");
    if (!labels.parent && (!states.rows || labels.count % states.rows != 0))
        throw std::invalid_argument("mymyr: action costs: " + std::to_string(labels.count) + " actions of " +
                                    std::to_string(states.rows) + " states without parents");
    // (splitting fewer actions than this costs more than it saves)
    constexpr u64 k_split_from = 1024;
    if (!pool || pool->size() < 2 || labels.count < k_split_from)
    {
        actions_between(states, ids, labels, 0, labels.count, out, invalid);
        return;
    }
    pool->run(
        [&](u32 t)
        {
            const auto [begin, end] = ThreadPool::slice(labels.count, t, pool->size());
            actions_between(states, ids, labels, begin, end, out, invalid);
        });
}

void StepCosts::actions_between(const StateBatchView& states, const i32* ids, const ActionLabels& labels, u64 begin,
                                u64 end, f32* out, Invalid invalid) const
{
    const u64 per_state = labels.parent ? 1 : labels.count / states.rows;
    WorkspaceLease lease;  // of the instance of the last action
    u32 leased = 0;
    std::vector<ObjectId> label;
    StateBuilder next;
    for (u64 i = begin; i < end; ++i)
    {
        const auto refuse = [&](const std::string& why)
        {
            if (invalid == Invalid::Throw)
                throw std::invalid_argument("mymyr: action costs: action " + std::to_string(i) + why);
            out[i] = std::numeric_limits<f32>::quiet_NaN();
        };
        const i32 schema = labels.schema[i];
        const i64 parent = labels.parent ? i64{labels.parent[i]} : static_cast<i64>(i / per_state);
        out[i] = 0.0f;
        if (schema < 0 || parent < 0)
            continue;
        if (static_cast<u64>(parent) >= states.rows)
        {
            refuse(": its state " + std::to_string(parent) + " is past the " + std::to_string(states.rows) + " states");
            continue;
        }
        const i32 id = ids ? ids[parent] : 0;
        if (id == -1)
            continue;
        if (id < 0 || static_cast<u32>(id) >= m_tasks.size())
        {
            refuse(": task id " + std::to_string(id) + " is outside the table of " + std::to_string(m_tasks.size()) +
                   " instances");
            continue;
        }
        const u32 k = static_cast<u32>(id);
        const Task& task = *m_tasks[k];
        if (static_cast<u32>(schema) >= task.num_schemas())
        {
            refuse(": instance " + std::to_string(k) + " has no schema " + std::to_string(schema));
            continue;
        }
        const u32 arity = task.data().schemas[static_cast<u32>(schema)].arity();
        const i32* binding = labels.binding + i * labels.width;
        if (arity > labels.width ||
            std::any_of(binding, binding + arity,
                        [&](i32 o) { return o < 0 || static_cast<u32>(o) >= task.num_objects(); }))
        {
            refuse(": its binding does not name " + std::to_string(arity) + " objects of instance " + std::to_string(k));
            continue;
        }
        if (!lease || leased != k)
        {
            lease = task.workspace();
            leased = k;
        }
        out[i] = step(k, states.row(static_cast<u64>(parent)), states.words, schema, binding, lease->successors(),
                      label, next);
    }
}
}  // namespace mymyr::rl
