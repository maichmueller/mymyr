#pragma once
// What the goal and subgoal literals of one graph add to its sizes at most (host only): the part of a cell list's bound
// that capacity_bounds and the device encoder's bounds share.

#include "mymyr/encoding/detail/lanes.hpp"
#include "mymyr/encoding/schema.hpp"

#include <algorithm>
#include <array>
#include <map>
#include <tuple>

namespace mymyr::encoding::detail
{
/// The sizes of literals of the goal and of the subgoal levels.
struct GoalLiteralBound
{
    u64 nodes = 0, targets = 0, tuples = 0, args = 0;
    bool nullary = false;  // a literal among them may be nullary
};

/// The most that a graph's goal and subgoal literals add: `graph` for the literals of the slots and, with the
/// instance's goal, its literals of fixed truth; and `literal` for each constant literal of a row's own goal or subgoal
/// layers. A literal holds or does not, now and in the previous state, so it has the tuples of the relations that list one
/// of the classes (goal_class).
struct GoalBounds
{
    GoalLiteralBound graph, literal;
};

/// The literals of fixed truth that a goal cell or a node cell of the instance's goal lists; other cells get theirs
/// from the rows.
template<bool Nodes>
u64 fixed_goal_literals(const InstanceView& v, const Cell& c, bool row_goals)
{
    if (row_goals || goal_op_level(c.op) != 0)
        return 0;
    const RowInput row{nullptr, nullptr};
    return constant_count<k_row_previous, Nodes>(v, c, goal_words(v, row), row);
}

/// The bounds over the goal cells of the list cell_list(v, row_goals, actions, levels, history, fixed) of a context of
/// `schema` and over the node cells of the list.
inline GoalBounds goal_bounds(const EncodingSchema& schema, const InstanceView& v, bool row_goals, bool actions,
                              bool levels, bool history, bool fixed)
{
    GoalBounds out;
    const bool previous = schema.reads_previous();
    // per goal level, predicate and sign: the slots, and the relations that a literal of each class has tuples in
    struct Group
    {
        u64 slots = 0;
        std::array<u64, 4> tuples{}, args{};
        bool own_nodes = false, own_targets = false;
    };
    std::map<std::tuple<u32, i32, i8>, Group> groups;
    const auto takes_row_literals = [row_goals](const Cell& c) { return row_goals || goal_op_level(c.op) != 0; };
    const CellList list = cell_list(v, row_goals, actions, levels, history, fixed);
    for (u32 i = 0; i < list.count; ++i)
    {
        const Cell& c = list.cells[i];
        if (!is_goal_op(c.op) || is_history_cell_op(c.op))
            continue;
        const GoalMode mode = goal_op_mode(c.op);
        const Relation& relation = schema.relation(c.relation);
        Group& group = groups[{goal_op_level(c.op), relation.predicate, relation.sign}];
        const u64 slots = c.b - c.a, literals = fixed_goal_literals<false>(v, c, row_goals);
        group.slots = std::max(group.slots, slots);
        for (u32 cls = 0; cls < 4; ++cls)
            if (((listed_classes(c.op) >> cls) & 1u) != 0)
            {
                group.tuples[cls] += 1;
                group.args[cls] += c.arity;
            }
        out.graph.tuples += literals;
        out.graph.args += literals * c.arity;
        out.graph.nullary = out.graph.nullary || (slots + literals != 0 && c.logical_arity == 0);
        if (mode == GoalMode::PlainNode)
        {
            const bool target = c.node == k_own_target;
            out.graph.nodes += slots + literals;
            out.graph.targets += target ? slots + literals : 0u;
            group.own_nodes = true;
            group.own_targets = target;
        }
        if (takes_row_literals(c))
            out.literal.nullary = out.literal.nullary || c.logical_arity == 0;
    }
    for (const auto& [key, group] : groups)
    {
        const u64 tuples = std::ranges::max(group.tuples), args = std::ranges::max(group.args);
        out.graph.tuples += group.slots * tuples;
        out.graph.args += group.slots * args;
        if (row_goals || std::get<0>(key) != 0)
        {
            out.literal.tuples = std::max(out.literal.tuples, tuples);
            out.literal.args = std::max(out.literal.args, args);
            out.literal.nodes = std::max<u64>(out.literal.nodes, group.own_nodes ? 1 : 0);
            out.literal.targets = std::max<u64>(out.literal.targets, group.own_targets ? 1 : 0);
        }
    }
    // the nodes that node cells list, each literal once whichever relations carry it
    const CellList nodes = node_cells(v, row_goals, actions, levels, history, fixed);
    for (u32 i = 0; i < nodes.count; ++i)
    {
        const Cell& c = nodes.cells[i];
        out.graph.nodes += (c.b - c.a) + fixed_goal_literals<true>(v, c, row_goals);
        bool targets = false;
        const auto targeted = [&](u32 op)
        {
            Cell part = c;
            part.op = op;
            targets = true;
            out.graph.targets += fixed_goal_literals<true>(v, part, row_goals);
        };
        if (previous)
        {
            if (const u32 classes = target_classes(c.relation); classes != 0)
                targeted(goal_op_of(goal_op_derived(c.op), goal_op_negative(c.op), classes, goal_op_level(c.op)));
        }
        else
            for (const bool satisfied : {false, true})
                if (node_group(c.relation, satisfied) != k_no_code)
                    targeted(with_goal_mode(c, satisfied ? GoalMode::Satisfied : GoalMode::Unsatisfied).op);
        out.graph.targets += targets ? c.b - c.a : 0u;
        if (takes_row_literals(c))
        {
            out.literal.nodes = 1;
            out.literal.targets = std::max<u64>(out.literal.targets, targets ? 1 : 0);
        }
    }
    return out;
}
}  // namespace mymyr::encoding::detail
