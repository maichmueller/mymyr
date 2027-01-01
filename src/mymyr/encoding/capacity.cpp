#include "mymyr/encoding/capacity.hpp"

#include "mymyr/encoding/detail/goal_bounds.hpp"
#include "mymyr/encoding/detail/lanes.hpp"
#include "mymyr/encoding/detail/node_bounds.hpp"
#include "mymyr/encoding/detail/relations.hpp"
#include "mymyr/heuristics/relaxed_task.hpp"
#include "mymyr/task/task.hpp"

#include <algorithm>
#include <functional>
#include <optional>
#include <stdexcept>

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
/// hold (of a probabilistic task: zero for the schemas that are further outcomes of an action); nullopt (and `reason`) when the grounding exceeds its budget.
std::optional<std::vector<u64>> reachable_actions(const Task& task, std::string& reason)
{
    heuristics::GroundingStats stats;
    // of a probabilistic task: the determinization reaches what any outcome reaches
    const auto relaxed = heuristics::RelaxedTask::build(task, {}, &stats, {.every_outcome = true});
    if (!relaxed)
    {
        reason = stats.reason.empty() ? std::string("the grounding exceeds its budget") : stats.reason;
        return std::nullopt;
    }
    std::vector<u64> out(task.data().schemas.size(), 0);
    for (u32 ga = 0; ga < relaxed->num_ground_actions(); ++ga)
        if (const u32 s = relaxed->ground_action_label(ga).schema.v; s < task.num_actions())
            ++out[s];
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

/// What grows with the rows of the inputs whose rows of the whole batch are bounded (CapacityBoundsOptions::input_totals):
/// per input the bounds of one graph with the most rows a graph can have, the largest over the instances and cell lists.
/// The bound u of a graph is at least proportional to its rows (a rate that does not fall with more rows), so that
/// graphs with at most e rows each and M rows together have at most u(e) * M / e.
struct RowShares
{
    u64 entities = 0, args = 0, targets = 0;
    std::vector<u64> tuples, collections;  // per relation, per collection
};

/// The bound of `graphs` graphs with at most `rows` rows each and `total` together, of a bound `most` of one graph.
u64 share(u64 most, u64 rows, u64 total, u64 graphs)
{
    const u64 every = sat_mul(graphs, most), all = sat_mul(most, total);
    return rows == 0 || most == k_unbounded || all == k_unbounded ? every : std::min(every, all / rows);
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
        inputs[k].kind = input.kind == InputKind::StateWords ? ed::k_input_words
                         : input.list_arity() != 0           ? ed::k_input_rows
                                                              : ed::k_input_sequence;
        inputs[k].keep_last = input.keep_last;
        inputs[k].arity = input.list_arity();
        inputs[k].extent = input.kind == InputKind::StateWords ? 0 : options.input_extents[k];
    }
    if (!options.input_totals.empty() && options.input_totals.size() != num_inputs)
        invalid("the bounds' input_totals are one per input of the schema's definition: " + std::to_string(num_inputs) +
                " inputs, " + std::to_string(options.input_totals.size()) + " totals are given");
    // the inputs with a total that says more than the rows of each graph do, and their shares (else none)
    std::vector<std::optional<RowShares>> most(num_inputs), one(num_inputs);
    for (usize k = 0; k < num_inputs && !options.input_totals.empty(); ++k)
        if (inputs[k].kind != ed::k_input_words && options.input_totals[k] < sat_mul(options.graphs, inputs[k].extent))
            most[k] = RowShares{0, 0, 0, std::vector<u64>(schema.num_relations(), 0),
                                std::vector<u64>(program->collections.size(), 0)};
    const ed::CustomView custom = program ? context.custom_view() : ed::CustomView{};
    const u64 steps = history_steps(schema, options.history_steps);
    const bool actions = options.actions && schema.reads_actions();
    const bool levels = schema.has_subgoals(), history = schema.has_history();
    const ed::ContextView view = context.view();
    const rl::TaskTable& table = context.table();
    const u32 relations = schema.num_relations();

    // the bounds of one graph, the largest over the instances and the cell lists
    std::vector<u64> tuples(relations, 0);
    std::vector<u8> inexact(relations, 0);
    u64 entities = 0, args = 0, targets = 0, numeric = 0, successors = 0;
    std::vector<u64> collections(program ? program->collections.size() : 0, 0);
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
                    // the graph's goal literals are bounded together (goal_bounds, after the loop)
                    n = cell.b - cell.a + ed::fixed_goal_literals<false>(inst, cell, row_goals);
                    inexact[cell.relation] = 1;
                    tuples[cell.relation] = std::max(tuples[cell.relation], n);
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
            const ed::GoalLiteralBound goals =
                ed::goal_bounds(schema, inst, row_goals, actions, levels, history, false).graph;
            graph_args = sat_add(graph_args, goals.args);
            extra_entities = sat_add(extra_entities, goals.nodes);
            graph_targets = sat_add(graph_targets, goals.targets);
            nullary = nullary || goals.nullary;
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
                const auto of_schemas = [&](const u32* schemas, u32 count)
                {
                    u64 n = 0;
                    for (u32 k = 0; k < count && actions; ++k)
                        n = sat_add(n, ground ? (*ground)[schemas[k]] : k_unbounded);
                    return n;
                };
                // the expansion rows whose states the facts after actions are of: every ground action has one
                u64 expansion = 0;
                for (u32 s = 0; s < table.num_actions() && actions; ++s)
                    expansion = sat_add(expansion, ground ? (*ground)[s] : k_unbounded);
                const auto cell_bound = [&](const ed::CustomCell& cell)
                {
                    if (cell.op == static_cast<u32>(ed::CustomOp::Actions))
                        return of_schemas(custom.schemas + cell.a, cell.b - cell.a);
                    if (cell.op != static_cast<u32>(ed::CustomOp::Expression))
                        return ed::custom_cell_bound(cell, inputs.data());
                    const ed::MaskExpression& e = schema.nodes().expressions[cell.operand];
                    return sat_mul(ed::expression_bound(inst, e, row_goals),
                                   e.input == ed::k_no_node_input  ? 1
                                   : e.input == ed::k_action_input ? expansion
                                                                   : ed::used_items(inputs[e.input]));
                };
                // the shares of the cells over the rows of input `k`; null for the other cells
                const auto shares = [&](u32 k) { return k < num_inputs && one[k] ? &*one[k] : nullptr; };
                const auto cell_shares = [&](const ed::CustomCell& cell) -> RowShares*
                {
                    switch (static_cast<ed::CustomOp>(cell.op))
                    {
                    case ed::CustomOp::Rows:
                    case ed::CustomOp::Items:
                    case ed::CustomOp::Pairs:
                    case ed::CustomOp::ItemLiterals:
                    case ed::CustomOp::ItemActions:
                    case ed::CustomOp::Distinct:
                    case ed::CustomOp::DistinctActions:
                    case ed::CustomOp::Siblings:
                    case ed::CustomOp::Cousins: return shares(cell.operand);
                    case ed::CustomOp::Expression: return shares(schema.nodes().expressions[cell.operand].input);
                    default: return nullptr;
                    }
                };
                for (usize k = 0; k < num_inputs; ++k)
                    if (most[k])
                        one[k] = RowShares{0, 0, 0, std::vector<u64>(relations, 0),
                                           std::vector<u64>(collections.size(), 0)};
                bool auxiliary = nullary && inst.nullary_auxiliary;
                for (u32 c = 0; c < cells.count; ++c)
                {
                    const ed::CustomCell& cell = cells.cells[c];
                    const u64 n = cell_bound(cell);
                    RowShares* const own = cell_shares(cell);
                    u64& in_relation = own ? own->tuples[cell.relation] : tuples[cell.relation];
                    in_relation = std::max(in_relation, n);
                    inexact[cell.relation] = inexact[cell.relation] || cell.op != static_cast<u32>(ed::CustomOp::StaticFacts);
                    u64& in_args = own ? own->args : graph_args;
                    in_args = sat_add(in_args, sat_mul(n, cell.arity));
                    // a per-tuple target is an entity and an entry of the target arrays
                    const ed::CustomCellInfo& info = ed::cell_info(custom, cell);
                    if (info.target_group != ed::k_no_target_group)
                    {
                        u64& in_entities = own ? own->entities : graph_entities;
                        u64& in_targets = own ? own->targets : graph_targets;
                        in_entities = sat_add(in_entities, n);
                        in_targets = sat_add(in_targets, n);
                    }
                    if (!auxiliary && n != 0 && (info.flags & ed::k_cell_auxiliary) != 0u)
                    {
                        auxiliary = true;
                        graph_entities = sat_add(graph_entities, 1);
                    }
                }
                // the nodes of the definition's sets, and its targets
                std::vector<u64> nodes(collections.size(), 0);
                for (usize k = 0; k < nodes.size(); ++k)
                    if (const u32 input = program->collections[k].input; input != SpecProgram::k_none)
                    {
                        RowShares* const own = shares(input);
                        (own ? own->collections[k] : nodes[k]) = ed::used_items(inputs[input]);
                    }
                for (const ed::NodeCell& cell : schema.nodes().cells)
                {
                    const u64 n =
                        ed::node_cell_bound(custom, inst, cell, inputs.data(), row_goals, of_schemas, expansion);
                    RowShares* const own = shares(cell.input);
                    if (cell.block == static_cast<u32>(ed::NodeBlock::Own))
                    {
                        u64& in_nodes = own ? own->collections[cell.collection] : nodes[cell.collection];
                        in_nodes = sat_add(in_nodes, n);
                    }
                    if (cell.targets != 0)
                    {
                        u64& in_targets = own ? own->targets : graph_targets;
                        in_targets = sat_add(in_targets, n);
                    }
                }
                for (usize k = 0; k < nodes.size(); ++k)
                {
                    graph_entities = sat_add(graph_entities, nodes[k]);
                    collections[k] = std::max(collections[k], nodes[k]);
                }
                const auto grow = [](u64& a, u64 b) { a = std::max(a, b); };
                for (usize k = 0; k < num_inputs; ++k)
                {
                    if (!one[k])
                        continue;
                    for (const u64 n : one[k]->collections)
                        one[k]->entities = sat_add(one[k]->entities, n);
                    grow(most[k]->entities, one[k]->entities);
                    grow(most[k]->args, one[k]->args);
                    grow(most[k]->targets, one[k]->targets);
                    for (usize r = 0; r < relations; ++r)
                        grow(most[k]->tuples[r], one[k]->tuples[r]);
                    for (usize c = 0; c < collections.size(); ++c)
                        grow(most[k]->collections[c], one[k]->collections[c]);
                }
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
    for (const u64 nodes : collections)
        out.collections.push_back(sat_mul(graphs, nodes));
    for (usize k = 0; k < num_inputs; ++k)
    {
        if (!most[k])
            continue;
        const auto add = [&](u64& to, u64 n)
        { to = sat_add(to, share(n, ed::used_items(inputs[k]), options.input_totals[k], graphs)); };
        add(out.entities, most[k]->entities);
        add(out.args, most[k]->args);
        add(out.targets, most[k]->targets);
        for (u32 r = 0; r < relations; ++r)
            add(out.relation_tuples[r], most[k]->tuples[r]);
        for (usize c = 0; c < collections.size(); ++c)
            add(out.collections[c], most[k]->collections[c]);
    }
    return out;
}
}  // namespace mymyr::encoding
