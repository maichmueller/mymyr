#include "mymyr/encoding/capacity.hpp"

#include "mymyr/encoding/detail/lanes.hpp"
#include "mymyr/encoding/detail/relations.hpp"
#include "mymyr/heuristics/relaxed_task.hpp"
#include "mymyr/task/task.hpp"

#include <algorithm>
#include <array>
#include <functional>
#include <map>
#include <optional>
#include <stdexcept>
#include <tuple>

namespace mymyr::encoding
{
namespace
{
[[noreturn]] void invalid(const std::string& what) { throw std::invalid_argument("mymyr: encoding: " + what); }

// saturating at k_unbounded, which stays unbounded
u64 sat_add(u64 a, u64 b) { return a > k_unbounded - b ? k_unbounded : a + b; }
u64 sat_mul(u64 a, u64 b)
{
    if (a == 0 || b == 0)
        return 0;
    return a > k_unbounded / b ? k_unbounded : a * b;
}

/// Per action schema of `task`, its ground actions that the delete relaxation reaches and whose static preconditions
/// hold; nullopt (and `reason`) when the grounding exceeds its budget.
std::optional<std::vector<u64>> reachable_actions(const Task& task, std::string& reason)
{
    heuristics::GroundingStats stats;
    const auto relaxed = heuristics::RelaxedTask::build(task, {}, &stats);
    if (!relaxed)
    {
        reason = stats.reason.empty() ? std::string("the grounding exceeds its budget") : stats.reason;
        return std::nullopt;
    }
    std::vector<u64> out(task.data().schemas.size(), 0);
    for (u32 ga = 0; ga < relaxed->num_ground_actions(); ++ga)
        ++out[relaxed->ground_action_label(ga).schema.v];
    return out;
}

u64 history_steps(const EncodingSchema& schema, u64 given)
{
    if (!schema.has_history())
        return 0;
    if (const std::optional<u32> limit = schema.options().history_max_steps)
        return given ? std::min<u64>(given, *limit) : *limit;
    if (given == 0)
        invalid("the schema encodes every history step: give the most steps one row's history has");
    return given;
}

/// The literals a goal cell or a node cell can list in one graph: one per slot of its range, and with the instance's
/// goal the literals of fixed truth among them.
struct GoalCellBound
{
    u64 slots = 0, constants = 0;
};
template<bool Nodes>
GoalCellBound goal_cell_bound(const detail::InstanceView& inst, const detail::Cell& cell, bool row_goals)
{
    GoalCellBound out{cell.b - cell.a, 0};
    if (!row_goals && detail::goal_op_level(cell.op) == 0)
    {
        const detail::RowInput row{nullptr, nullptr};
        out.constants = detail::constant_count<false, Nodes>(inst, cell, detail::goal_words(inst, row), row);
    }
    return out;
}
}  // namespace

CapacityBounds capacity_bounds(const EncodingContext& context, const CapacityBoundsOptions& options)
{
    namespace ed = detail;
    const EncodingSchema& schema = context.schema();
    if (schema.has_horizon())
        invalid("capacity bounds need a schema without a horizon: a horizon's graphs grow with its nodes");
    if (options.graphs == 0)
        invalid("capacity bounds need at least one graph");
    // a custom schema: the inputs' declared extents, as the views of a call have them
    const SpecProgram* program = schema.custom() ? schema.spec().get() : nullptr;
    const usize num_inputs = program ? program->inputs.size() : 0;
    if (options.input_extents.size() != num_inputs)
        invalid("capacity bounds need the extent of each input of the schema's definition: " +
                std::to_string(num_inputs) + " inputs, " + std::to_string(options.input_extents.size()) +
                " extents are given");
    std::vector<ed::InputView> inputs(num_inputs, ed::InputView{});
    for (usize k = 0; k < num_inputs; ++k)
    {
        const SpecProgram::Input& input = program->inputs[k];
        inputs[k].kind = static_cast<u32>(input.kind);
        inputs[k].keep_last = input.keep_last;
        inputs[k].arity = input.arity;
        inputs[k].extent = input.kind == InputKind::StateWords ? 0 : options.input_extents[k];
    }
    const ed::CustomView custom = program ? context.custom_view() : ed::CustomView{};
    const u64 steps = history_steps(schema, options.history_steps);
    const bool actions = options.actions && schema.options().include_actions;
    const bool levels = schema.has_subgoals(), history = schema.has_history();
    const ed::ContextView view = context.view();
    const rl::TaskTable& table = context.table();
    const u32 relations = schema.num_relations();

    // the bounds of one graph, the largest over the instances and the cell lists
    std::vector<u64> tuples(relations, 0);
    std::vector<u8> inexact(relations, 0);
    u64 entities = 0, args = 0, targets = 0, numeric = 0, successors = 0;
    std::vector<u64> blocks;  // the static block arguments of each instance (shared statics)
    CapacityBounds out;
    for (u32 i = 0; i < table.size(); ++i)
    {
        const ed::InstanceView inst = ed::instance_view(view, i);
        std::optional<std::vector<u64>> ground;
        if (actions)
        {
            std::string reason;
            ground = reachable_actions(*table.instance(i).task, reason);
            if (!ground && out.unbounded_reason.empty())
                out.unbounded_reason = "instance " + std::to_string(i) + ": " + reason;
            u64 rows = ground ? 0 : k_unbounded;
            if (ground)
                for (u64 n : *ground)
                    rows = sat_add(rows, n);
            successors = std::max(successors, rows);
        }
        if (schema.stores_numeric_values())
            numeric = std::max<u64>(numeric, ed::numeric_slot_count(inst));
        if (schema.shared_statics())
            blocks.push_back(ed::static_block_totals(inst).args);
        for (const bool row_goals : {false, true})
        {
            const ed::CellList list = ed::cell_list(inst, row_goals, actions, levels, history);
            u64 graph_args = 0, graph_targets = 0, extra_entities = 0;
            bool nullary = false;
            u32 action_arity = 0;  // the widest history action cell that can hold a step's action
            u32 action_node = 0;   // what the tuples of such a cell start with (Cell::node)
            // per goal level, predicate and sign: the slots of the goal cells, and the arguments that the relations
            // give a literal that does not hold and one that holds
            struct GoalGroup
            {
                u64 slots = 0;
                std::array<u64, 2> arity{};
            };
            std::map<std::tuple<u32, i32, i8>, GoalGroup> goals;
            for (u32 c = 0; c < list.count; ++c)
            {
                const ed::Cell& cell = list.cells[c];
                u64 n = 0;
                if (ed::is_action_op(cell.op))
                {
                    // one tuple and, with action nodes, one entity (and target) per distinct ground action
                    for (u32 k = cell.a; k < cell.b; ++k)
                        n = sat_add(n, ground ? (*ground)[inst.action_schemas[k]] : k_unbounded);
                    if (cell.node != 0)
                        extra_entities = sat_add(extra_entities, n);
                    else
                        nullary = nullary || (n != 0 && cell.logical_arity == 0);
                    if (cell.node == ed::k_own_target)
                        graph_targets = sat_add(graph_targets, n);
                }
                else if (ed::is_history_action_op(cell.op))
                {
                    // every step may hold an action of the cell's schemas, but only one action: the graph's bound
                    // counts the steps once, with the widest cell's arity (after the loop)
                    n = cell.a < cell.b ? steps : 0;
                    tuples[cell.relation] = std::max(tuples[cell.relation], n);
                    inexact[cell.relation] = 1;
                    if (n != 0)
                    {
                        action_arity = std::max<u32>(action_arity, cell.arity);
                        action_node = std::max(action_node, cell.node);
                        nullary = nullary || cell.logical_arity == 0;
                    }
                    continue;
                }
                else if (ed::is_history_cell_op(cell.op))
                {
                    // every step may hold a literal in each slot of the cell; the order relation holds one pair per
                    // step after the first
                    n = ed::is_history_op(cell.op) ? sat_mul(steps, cell.b - cell.a) : steps > 0 ? steps - 1 : 0;
                    if (ed::history_cell_nodes(cell))
                        extra_entities = sat_add(extra_entities, n);
                    if (cell.node == ed::k_own_target)
                        graph_targets = sat_add(graph_targets, n);
                    nullary = nullary || (n != 0 && cell.logical_arity == 0 && !ed::is_history_order_op(cell.op));
                }
                else if (ed::is_goal_op(cell.op))
                {
                    const GoalCellBound bound = goal_cell_bound<false>(inst, cell, row_goals);
                    const ed::GoalMode mode = ed::goal_op_mode(cell.op);
                    n = bound.slots + bound.constants;
                    if (mode == ed::GoalMode::PlainNode)
                    {
                        extra_entities = sat_add(extra_entities, n);
                        if (cell.node == ed::k_own_target)
                            graph_targets = sat_add(graph_targets, n);
                    }
                    nullary = nullary || (n != 0 && cell.logical_arity == 0);
                    inexact[cell.relation] = 1;
                    tuples[cell.relation] = std::max(tuples[cell.relation], n);
                    // a literal over a slot holds or does not: its arguments are those of the relations of one of the
                    // two
                    const Relation& relation = schema.relation(cell.relation);
                    GoalGroup& group = goals[{ed::goal_op_level(cell.op), relation.predicate, relation.sign}];
                    group.slots = std::max(group.slots, bound.slots);
                    for (const bool satisfied : {false, true})
                        if (ed::goal_mode_takes(mode, satisfied))
                            group.arity[satisfied ? 1 : 0] += cell.arity;
                    graph_args = sat_add(graph_args, sat_mul(bound.constants, cell.arity));
                    continue;
                }
                else
                {
                    n = cell.b - cell.a;
                    nullary = nullary || (ed::cell_present(cell, static_cast<u32>(n)) && cell.logical_arity == 0);
                }
                const bool fixed = cell.op == static_cast<u32>(ed::CellOp::Static) || ed::is_numeric_op(cell.op);
                inexact[cell.relation] = inexact[cell.relation] || !fixed;
                tuples[cell.relation] = std::max(tuples[cell.relation], n);
                graph_args = sat_add(graph_args, sat_mul(n, cell.arity));
            }
            for (const auto& [key, group] : goals)
                graph_args = sat_add(graph_args, sat_mul(group.slots, std::ranges::max(group.arity)));
            // the goal nodes that node cells list, each literal once whichever relations carry it
            const ed::CellList nodes = ed::node_cells(inst, row_goals, actions, levels, history, false);
            for (u32 c = 0; c < nodes.count; ++c)
            {
                const GoalCellBound all = goal_cell_bound<true>(inst, nodes.cells[c], row_goals);
                extra_entities = sat_add(extra_entities, all.slots + all.constants);
                const u32 codes = nodes.cells[c].relation;
                bool slotted = false;
                for (const bool satisfied : {false, true})
                {
                    if (ed::node_group(codes, satisfied) == ed::k_no_code)
                        continue;
                    slotted = true;
                    const ed::Cell part = ed::with_goal_mode(
                        nodes.cells[c], satisfied ? ed::GoalMode::Satisfied : ed::GoalMode::Unsatisfied);
                    graph_targets = sat_add(graph_targets, goal_cell_bound<true>(inst, part, row_goals).constants);
                }
                graph_targets = sat_add(graph_targets, slotted ? all.slots : 0);
            }
            // each step has at most one action, in one history action cell
            if (action_arity != 0)
            {
                graph_args = sat_add(graph_args, sat_mul(steps, action_arity));
                if (action_node != 0)
                    extra_entities = sat_add(extra_entities, steps);
                if (action_node == ed::k_own_target)
                    graph_targets = sat_add(graph_targets, steps);
            }
            // objects, the auxiliary entity, the predicate virtual nodes, one entity per history step, and the goal,
            // action and history nodes
            u64 graph_entities = u64{inst.num_objects} + inst.num_virtual + steps;
            graph_entities += nullary && inst.nullary_auxiliary ? 1 : 0;
            graph_entities = sat_add(graph_entities, extra_entities);
            // the relations of a custom schema's definition and its collections' entities
            if (program)
            {
                const ed::CustomCells cells = ed::custom_cells(custom, i);
                bool auxiliary = nullary && inst.nullary_auxiliary;
                for (u32 c = 0; c < cells.count; ++c)
                {
                    const ed::CustomCell& cell = cells.cells[c];
                    const u64 n = ed::custom_cell_bound(cell, inputs.data());
                    tuples[cell.relation] = std::max(tuples[cell.relation], n);
                    inexact[cell.relation] = inexact[cell.relation] || cell.op != static_cast<u32>(ed::CustomOp::StaticFacts);
                    graph_args = sat_add(graph_args, sat_mul(n, cell.arity));
                    // a per-tuple target is an entity and an entry of the target arrays
                    const ed::CustomCellInfo& info = ed::cell_info(custom, cell);
                    if (info.target_group != ed::k_no_target_group)
                    {
                        graph_entities = sat_add(graph_entities, n);
                        graph_targets = sat_add(graph_targets, n);
                    }
                    if (!auxiliary && n != 0 && (info.flags & ed::k_cell_auxiliary) != 0u)
                    {
                        auxiliary = true;
                        graph_entities = sat_add(graph_entities, 1);
                    }
                }
                for (const SpecProgram::Collection& collection : program->collections)
                    graph_entities = sat_add(graph_entities, std::min<u64>(inputs[collection.input].extent,
                                                                           inputs[collection.input].keep_last));
            }
            entities = std::max(entities, graph_entities);
            args = std::max(args, graph_args);
            targets = std::max(targets, graph_targets);
        }
    }

    const u64 graphs = options.graphs;
    out.graphs = graphs;
    out.entities = sat_mul(graphs, entities);
    out.args = sat_mul(graphs, args);
    out.targets = sat_mul(graphs, targets);
    out.history = sat_mul(graphs, steps);
    out.numeric = sat_mul(graphs, numeric);
    out.successors = actions ? sat_mul(graphs, successors) : 0;
    if (schema.shared_statics())
    {
        // the largest blocks, one per instance among the rows
        std::ranges::sort(blocks, std::greater<>());
        out.static_instances = std::min<u64>(graphs, blocks.size());
        for (u64 k = 0; k < out.static_instances; ++k)
            out.static_args = sat_add(out.static_args, blocks[k]);
    }
    out.relation_tuples.resize(relations);
    out.relation_exact.resize(relations);
    for (u32 r = 0; r < relations; ++r)
    {
        out.relation_tuples[r] = sat_mul(graphs, tuples[r]);
        out.relation_exact[r] = inexact[r] ? 0 : 1;
    }
    if (program)
        for (const SpecProgram::Collection& collection : program->collections)
            out.collections.push_back(
                sat_mul(graphs, std::min<u64>(inputs[collection.input].extent, inputs[collection.input].keep_last)));
    return out;
}
}  // namespace mymyr::encoding
