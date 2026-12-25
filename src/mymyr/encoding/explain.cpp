#include "mymyr/encoding/explain.hpp"

#include "mymyr/encoding/detail/node_bounds.hpp"
#include "mymyr/encoding/detail/relations.hpp"

#include <algorithm>
#include <ranges>
#include <set>
#include <utility>

namespace mymyr::encoding
{
namespace
{
std::string_view custom_op_name(SpecOp op, PredicateKind kind)
{
    switch (op)
    {
    case SpecOp::StateFacts:
        return kind == PredicateKind::Static ? "static_rows" : kind == PredicateKind::Derived ? "derived_slots"
                                                                                               : "fluent_slots";
    case SpecOp::InputFacts: return "input_slots";
    case SpecOp::Difference: return "mask_difference";
    case SpecOp::Intersection: return "mask_intersection";
    case SpecOp::Rows: return "row_items";
    case SpecOp::Items: return "row_items";
    case SpecOp::Pairs: return "row_pairs";
    case SpecOp::ItemLiterals: return "item_literals";
    case SpecOp::ItemActions: return "item_actions";
    case SpecOp::Expression: return "mask_conjunction";
    case SpecOp::Actions: return "ground_actions";
    case SpecOp::Distinct: return "distinct_pairs";
    case SpecOp::Siblings: return "siblings";
    case SpecOp::Cousins: return "cousins";
    case SpecOp::DistinctActions: return "distinct_actions";
    }
    return "";
}

std::string_view kernel_name(detail::CustomKernel kernel)
{
    switch (kernel)
    {
    case detail::CustomKernel::Objects1: return "objects1";
    case detail::CustomKernel::Objects2: return "objects2";
    case detail::CustomKernel::Objects3: return "objects3";
    case detail::CustomKernel::Objects4: return "objects4";
    case detail::CustomKernel::Item: return "item";
    case detail::CustomKernel::LeftRight: return "left_right";
    case detail::CustomKernel::Projection: return "projection";
    case detail::CustomKernel::Empty: return "empty";
    }
    return "";
}

std::string native_op_name(const Relation& r)
{
    switch (r.lane)
    {
    case Lane::Fluent: return r.sign == 0 && !r.level ? "fluent_slots" : "fluent_delta";
    case Lane::Derived: return r.sign == 0 && !r.level ? "derived_slots" : "derived_delta";
    case Lane::Static: return "static_rows";
    case Lane::Goal: return "goal_literals";
    case Lane::GoalDerivation:
    case Lane::GoalSatisfaction: return "goal_literals_in_state";
    case Lane::History:
        return r.predicate >= 0 ? "history_literals" : r.schema >= 0 ? "history_actions" : "history_order";
    case Lane::Action: return "ground_actions";
    case Lane::Numeric: return "numeric_slots";
    default: return std::string(to_string(r.lane));
    }
}

/// The bits of `mask` at the positions [begin, end).
u64 bits_between(const u64* mask, u32 begin, u32 end)
{
    u64 out = 0;
    for (u32 slot = begin; slot < end; ++slot)
        out += (mask[slot >> 6] >> (slot & 63u)) & 1u;
    return out;
}

/// The literals of the goal of `v` over the (predicate, sign) pairs `literals`: those of its masks and those of fixed
/// truth.
u64 goal_literals(const detail::InstanceView& v, const std::set<std::pair<i32, i8>>& literals)
{
    u64 out = 0;
    for (const auto& [predicate, sign] : literals)
    {
        const u32* r = v.literal_ranges + static_cast<u64>(predicate) * detail::k_literal_columns;
        const u32 kind = r[detail::k_literal_predicate_kind];
        if (kind == detail::k_literal_absent_predicate)
            continue;
        out += bits_between(sign > 0 ? v.goal_pos : v.goal_neg, r[detail::k_literal_fluent_begin],
                            r[detail::k_literal_fluent_end]);
        out += bits_between(sign > 0 ? v.goal_derived_pos : v.goal_derived_neg, r[detail::k_literal_derived_begin],
                            r[detail::k_literal_derived_end]);
        for (u32 k = 0; k < v.goal_constants.count; ++k)
        {
            const i32* row = v.goal_constants.row(k);
            out += row[detail::k_constant_predicate] == predicate &&
                           (row[detail::k_constant_negative] != 0) == (sign < 0)
                       ? 1u
                       : 0u;
        }
    }
    return out;
}

/// Which of the goal literals a part has, as the end of "the goal literals".
std::string holding(GoalDerivation part)
{
    switch (part)
    {
    case GoalDerivation::Plain: return "";
    case GoalDerivation::Satisfied: return " that hold";
    case GoalDerivation::Unsatisfied: return " that do not hold";
    case GoalDerivation::AddedSatisfied: return " that newly hold (not in the previous state)";
    case GoalDerivation::AddedUnsatisfied: return " that newly do not hold (they did in the previous state)";
    case GoalDerivation::KeptSatisfied: return " that still hold (as in the previous state)";
    case GoalDerivation::KeptUnsatisfied: return " that still do not hold (as in the previous state)";
    }
    return "";
}

/// The nodes of role `role` in declared set `c`, a set over other sources than one sequence.
NodePlan set_plan(const EncodingContext& context, const EncodingSchema& schema, const CustomCollection& c, u8 role,
                  std::vector<std::string> targets, std::vector<std::string> relations)
{
    const SpecProgram& program = *schema.spec();
    const SpecProgram::Collection& set = program.collections[c.collection];
    const std::string role_name(schema.entity_role_names()[role]);
    NodePlan plan;
    plan.name = role_name == set.name ? set.name : set.name + ":" + role_name;
    plan.role = role_name;
    plan.targets = std::move(targets);
    plan.relations = std::move(relations);
    for (const SpecProgram::NodeSource& source : set.sources)
        if ((source.role.empty() ? set.name : source.role) == role_name)
            plan.source += (plan.source.empty() ? "" : ", ") + program.operators[source.op].key;
    plan.bound = "the items of its sources";
    // the table alone decides the nodes of facts of a graph
    const BoundNodes& nodes = schema.nodes();
    const detail::ContextView view = context.view();
    u64 most = 0;
    for (u32 i = 0; i < view.num_instances; ++i)
    {
        const detail::InstanceView v = detail::instance_view(view, i);
        u64 total = 0;
        for (const detail::NodeCell& cell : nodes.cells)
        {
            const std::span<const detail::NodePart> parts = std::span(nodes.parts).subspan(cell.first_part, cell.parts);
            if (cell.collection != c.collection || std::ranges::find(parts, role, &detail::NodePart::code) == parts.end())
                continue;
            if (cell.kind != static_cast<u32>(detail::NodeCellKind::Facts) || cell.input != detail::k_no_node_input)
                return plan;
            total += detail::expression_bound(v, nodes.expressions[parts.front().expression], false);
        }
        most = std::max(most, total);
    }
    plan.max_nodes = most;
    return plan;
}

/// The nodes a graph of `context` can have. `schema` is its schema over the table's own domain.
std::vector<NodePlan> node_plans(const EncodingContext& context, const EncodingSchema& schema)
{
    const FlatOptions& options = schema.options();
    const detail::ContextView view = context.view();
    std::vector<NodePlan> out;
    // the relations with a slot of the role that `take` admits
    const auto relations_with = [&](SlotRole role, const auto& take)
    {
        std::vector<std::string> names;
        for (u32 id = 0; id < schema.num_relations(); ++id)
            if (std::ranges::find(schema.slot_roles(id), role) != schema.slot_roles(id).end() && take(id))
                names.push_back(schema.relation(id).name);
        return names;
    };
    const auto any = [](u32) { return true; };
    // whether a slot of relation `id` is a node of a node cell that `take` admits
    const auto holds_node = [&](u32 id, const auto& take)
    {
        const CustomRelation* custom = schema.custom_relation(id);
        return custom && std::ranges::any_of(custom->slots,
                                             [&](const detail::CustomSlot& s)
                                             {
                                                 const std::span<const detail::NodeCell> cells = schema.nodes().cells;
                                                 if (s.kind == detail::k_slot_named)
                                                 {
                                                     const detail::NodeName& name = schema.nodes().links[s.column];
                                                     return std::ranges::any_of(
                                                         cells.subspan(name.first_cell, name.cells), take);
                                                 }
                                                 return (s.kind == detail::k_slot_node || s.kind == detail::k_slot_row_node) &&
                                                        take(cells[s.column]);
                                             });
    };
    const auto has_role = [&](const detail::NodeCell& cell, u8 role)
    {
        return std::ranges::any_of(std::span(schema.nodes().parts).subspan(cell.first_part, cell.parts),
                                   [&](const detail::NodePart& part) { return part.code == role; });
    };
    // the groups of the definition that list nodes of a cell that `take` admits
    const auto listed_groups = [&](const auto& take)
    {
        std::vector<std::string> groups;
        for (const detail::NodeCell& cell : schema.nodes().cells)
            for (u32 t = 0; t < cell.targets && take(cell); ++t)
            {
                const std::string group(schema.target_group_names()[schema.nodes().targets[cell.first_target + t].code]);
                if (std::ranges::find(groups, group) == groups.end())
                    groups.push_back(group);
            }
        std::ranges::sort(groups);
        return groups;
    };
    const SpecProgram* program = schema.spec().get();
    const auto entity = [&](u8 role) { return std::string(schema.entity_role_names()[role]); };
    // adds the nodes of `slot` if a relation holds one
    const auto add = [&](std::string name, std::string source, u8 role, SlotRole slot, std::vector<std::string> targets,
                         std::string bound, std::optional<u64> most)
    {
        std::vector<std::string> names = relations_with(slot, any);
        if (!names.empty())
            out.push_back({std::move(name), std::move(source), entity(role), std::move(targets), std::move(bound), most,
                           std::move(names)});
    };

    u64 objects = 0, predicates = 0;
    for (u32 i = 0; i < view.num_instances; ++i)
    {
        const detail::InstanceView v = detail::instance_view(view, i);
        objects = std::max<u64>(objects, v.num_objects);
        predicates = std::max<u64>(predicates, v.num_virtual);
    }
    out.push_back({"object", "the objects of the instance", entity(static_cast<u8>(EntityRole::Object)), {}, "objects",
                   objects, relations_with(SlotRole::Argument, any)});

    // the literals of the goal and of the subgoal levels, one entry per name of the options
    for (const NodeKind kind : {NodeKind::Goal, NodeKind::Subgoal})
    {
        const GoalNodes nodes = goal_nodes(options, kind);
        if (!nodes.nodes)
            continue;
        const bool goal = kind == NodeKind::Goal;
        const std::string name(to_string(kind)), literals = goal ? "goal literals" : "subgoal literals";
        const auto role_of = [&](GoalDerivation part) { return entity(static_cast<u8>(goal_role(!goal, part))); };
        for (const NodeName& listed : *options.nodes)
        {
            if (listed.kind != kind)
                continue;
            const GoalClasses held = goal_classes(listed.part.value_or(GoalDerivation::Plain));
            NodePlan plan;
            plan.name = listed.str();
            plan.role = role_of(listed.part.value_or(GoalDerivation::Plain));
            plan.source = "the " + literals + holding(listed.part.value_or(GoalDerivation::Plain));
            if (nodes.targets & held)
            {
                if (!nodes.target_parts)
                    plan.targets.push_back(name);
                else
                    for (u32 part = 1; part <= static_cast<u32>(GoalDerivation::KeptUnsatisfied); ++part)
                        for (u32 cls = 0; cls < k_num_goal_classes; ++cls)
                            if ((((nodes.targets & held) >> cls) & 1u) != 0 &&
                                nodes.target_part[cls] == static_cast<GoalDerivation>(part))
                            {
                                plan.targets.push_back(role_of(static_cast<GoalDerivation>(part)));
                                break;
                            }
            }
            const detail::NodeBlock block = goal ? detail::NodeBlock::Goal : detail::NodeBlock::Subgoal;
            const u8 code = static_cast<u8>(goal_role(!goal, listed.part.value_or(GoalDerivation::Plain)));
            const auto of_plan = [&](const detail::NodeCell& cell)
            { return cell.block == static_cast<u32>(block) && has_role(cell, code); };
            plan.targets.append_range(listed_groups(of_plan));
            std::set<std::pair<i32, i8>> signs;  // the predicates and signs of the relations that carry the nodes
            plan.relations = relations_with(
                goal ? SlotRole::GoalTarget : SlotRole::SubgoalTarget,
                [&](u32 id)
                {
                    const Relation& r = schema.relation(id);
                    if (schema.custom_relation(id))
                        return holds_node(id, of_plan);
                    const GoalDerivation part = r.derivation.value_or(GoalDerivation::Plain);
                    if (!((schema.has_horizon() ? horizon_goals(options.horizon, part, r.state_anchored).listed
                                                : goal_classes(part)) &
                          held))
                        return false;
                    signs.emplace(r.predicate, r.sign);
                    return true;
                });
            plan.bound = goal ? "the goal's literals" : "the subgoal layers' literals";
            if (goal)
            {
                u64 most = 0;
                for (u32 i = 0; i < view.num_instances; ++i)
                    most = std::max(most, goal_literals(detail::instance_view(view, i), signs));
                plan.max_nodes = most;
            }
            out.push_back(std::move(plan));
        }
    }

    const auto target_of = [&](NodeKind kind)
    {
        return names_target(options, kind) ? std::vector<std::string>{std::string(to_string(kind))}
                                           : std::vector<std::string>{};
    };
    add("action", "the ground actions of a call", static_cast<u8>(EntityRole::Action), SlotRole::Action,
        target_of(NodeKind::Action), "the call's distinct ground actions", std::nullopt);
    if (options.history)  // the schema has the history's relations without it
        add("history_step", "the steps of the history", static_cast<u8>(EntityRole::History), SlotRole::History, {},
            "the history's steps",
            options.history_max_steps ? std::optional<u64>(*options.history_max_steps) : std::nullopt);
    if (names_node(options, NodeKind::History))
        add("history", "the literals and actions of the history's steps", static_cast<u8>(EntityRole::HistoryTarget),
            SlotRole::HistoryTarget, target_of(NodeKind::History), "the tuples of the history", std::nullopt);
    add("state", "the states of the horizon", static_cast<u8>(EntityRole::State), SlotRole::State,
        target_of(NodeKind::State), "the horizon's states", std::nullopt);
    add("predicate", "the predicates with a tuple", static_cast<u8>(EntityRole::PredicateVirtual), SlotRole::Predicate,
        {}, "predicates", predicates);
    if (program)
    {
        for (const CustomCollection& c : schema.custom_collections())
        {
            const SpecProgram::Collection& collection = program->collections[c.collection];
            const auto of_set = [&](const detail::NodeCell& cell) { return cell.collection == c.collection; };
            if (collection.input == SpecProgram::k_none)
            {
                for (const u8 role : schema.collection_roles(c.collection))
                    out.push_back(set_plan(context, schema, c, role, listed_groups(of_set),
                                           relations_with(static_cast<SlotRole>(c.slot_role),
                                                          [&](u32 id)
                                                          {
                                                              return holds_node(id, [&](const detail::NodeCell& cell) {
                                                                  return of_set(cell) && has_role(cell, role);
                                                              });
                                                          })));
                continue;
            }
            const SpecProgram::Input& input = program->inputs[collection.input];
            const bool all = input.keep_last == k_keep_all;
            out.push_back({collection.name, "the items of " + input.name, entity(c.entity_role), listed_groups(of_set),
                           "min(count[" + input.name + "], " + (all ? "H" : std::to_string(input.keep_last)) + ")",
                           all ? std::nullopt : std::optional<u64>(input.keep_last),
                           relations_with(static_cast<SlotRole>(c.slot_role), any)});
        }
        // the nodes that the definition's relations give their tuples, by group; those of a preset's group are above
        for (u32 group = 0; group < schema.target_group_names().size(); ++group)
        {
            const auto of_group = [&](u32 id)
            {
                const CustomRelation* custom = schema.custom_relation(id);
                return custom && program->relations[custom->relation].target == schema.target_group_names()[group];
            };
            const bool used = std::ranges::any_of(std::views::iota(0u, schema.num_relations()), of_group);
            if (!used)
                continue;
            const auto [role, slot] = schema.target_roles(static_cast<u8>(group));
            if (std::ranges::any_of(out, [&](const NodePlan& p) { return p.role == entity(role); }))
                continue;
            const std::string name(schema.target_group_names()[group]);
            out.push_back({name, "the tuples of the group's relations", entity(role), {name}, "the group's tuples",
                           std::nullopt, relations_with(static_cast<SlotRole>(slot), of_group)});
        }
    }
    add("auxiliary", "the argument of the nullary atoms", static_cast<u8>(EntityRole::Auxiliary), SlotRole::Auxiliary,
        {}, "1", 1);
    return out;
}
}  // namespace

Explanation explain(const EncodingContext& context)
{
    const EncodingSchema& schema = context.schema();
    const rl::TaskTable& table = context.table();
    // the schema over the table's own domain: its predicate ids are the table's
    const std::shared_ptr<const EncodingSchema> local = schema.rebind(DomainSignature::of(table));
    const detail::ContextView view = context.view();
    const u32 P = view.num_predicates;
    // the most slots (static rows) of table predicate `tp` that an instance has
    const auto most = [&](i32 tp, PredicateKind kind)
    {
        u64 out = 0;
        for (u64 i = 0; i < view.num_instances; ++i)
        {
            const u32* c = view.literal_ranges + (i * P + static_cast<u32>(tp)) * detail::k_literal_columns;
            if (c[detail::k_literal_predicate_kind] == detail::k_literal_absent_predicate)
                continue;
            const u32 begin = kind == PredicateKind::Static    ? c[detail::k_literal_static_begin]
                              : kind == PredicateKind::Derived ? c[detail::k_literal_derived_begin]
                                                               : c[detail::k_literal_fluent_begin];
            const u32 end = kind == PredicateKind::Static    ? c[detail::k_literal_static_end]
                            : kind == PredicateKind::Derived ? c[detail::k_literal_derived_end]
                                                             : c[detail::k_literal_fluent_end];
            out = std::max<u64>(out, end - begin);
        }
        return out;
    };
    const auto predicate_name = [&](i32 tp) { return tp >= 0 ? table.predicate_names()[static_cast<u32>(tp)] : ""; };
    const auto kind_of = [&](i32 tp)
    {
        const i32 code = table.predicate_kinds()[static_cast<u32>(tp)];
        return code == rl::k_pred_static ? PredicateKind::Static
               : code == rl::k_pred_fluent ? PredicateKind::Fluent
                                           : PredicateKind::Derived;
    };

    Explanation out;
    out.instances = static_cast<u32>(table.size());
    for (u32 i = 0; i < table.size(); ++i)
        out.derived_instances += context.needs_derived(i) ? 1u : 0u;
    const SpecProgram* program = schema.spec().get();
    // the kernel of each custom relation, from its cells (an instance's cells of one relation share their operator and
    // slots)
    std::vector<std::string_view> kernels(schema.num_relations());
    if (program)
    {
        const detail::CustomView custom = context.custom_view();
        for (u32 i = 0; i < table.size(); ++i)
        {
            const detail::CustomCells cells = detail::custom_cells(custom, i);
            for (u32 c = 0; c < cells.count; ++c)
            {
                const detail::CustomCell& cell = cells.cells[c];
                kernels[cell.relation] =
                    (detail::cell_info(custom, cell).flags & detail::k_cell_general) != 0
                        ? "nodes"
                        : kernel_name(detail::custom_kernel(cell.op, custom.slots + cell.projection, cell.arity));
            }
        }
    }
    for (u32 id = 0; id < schema.num_relations(); ++id)
    {
        const Relation& r = local->relation(id);
        RelationPlan plan;
        plan.id = id;
        plan.name = r.name;
        plan.lane = std::string(to_string(r.lane));
        const CustomRelation* custom = local->custom_relation(id);
        if (custom)
        {
            const SpecProgram::Relation& relation = program->relations[custom->relation];
            const SpecProgram::Operator& op = program->operators[custom->producer];
            // a family member's facts resolve to its relation's own predicate
            const bool member = op.family != SpecProgram::k_none;
            const ResolvedFacts resolved =
                member ? ResolvedFacts{custom->predicate, custom->kind} : local->resolved_operators()[custom->producer];
            plan.source = op.key;
            plan.op = std::string(custom_op_name(op.op, resolved.kind));
            plan.kernel = std::string(kernels[id]);
            const u32 over = custom->expression != SpecProgram::k_none
                                 ? local->nodes().expressions[custom->expression].input
                             : op.op == SpecOp::Siblings || op.op == SpecOp::Cousins || op.op == SpecOp::DistinctActions
                                 ? program->operators[op.a].input
                                 : op.input;
            const auto set_of = [&](const detail::NodeCell& cell) -> std::string
            {
                return cell.collection != detail::k_no_node_input ? program->collections[cell.collection].name
                       : cell.block == static_cast<u32>(detail::NodeBlock::Goal)    ? "goal"
                       : cell.block == static_cast<u32>(detail::NodeBlock::Subgoal) ? "subgoal"
                                                                                    : "action";
            };
            for (const detail::CustomSlot& slot : custom->slots)
                switch (slot.kind)
                {
                case detail::k_slot_row_object:
                    plan.slots.push_back(program->inputs[over].fields[slot.collection].name + " " +
                                         std::to_string(slot.column));
                    break;
                case detail::k_slot_named:
                {
                    static constexpr std::string_view k_places[] = {"item", "left", "right", "first", "last"};
                    const detail::NodeName& name = local->nodes().links[slot.column];
                    const std::string set = name.collection != detail::k_no_node_input
                                                ? program->collections[name.collection].name
                                            : name.cells == 0 ? "no node"
                                                              : set_of(local->nodes().cells[name.first_cell]);
                    const std::string place = name.what == detail::k_name_key || name.where == detail::k_at_ref
                                                  ? program->inputs[over].fields[name.field].name
                                                  : std::string(k_places[name.where]);
                    plan.slots.push_back(set + (name.what == detail::k_name_fact ? "[item, " : "[") + place + "]");
                    break;
                }
                case detail::k_slot_object: plan.slots.push_back("object " + std::to_string(slot.column)); break;
                case detail::k_slot_entity:
                    plan.slots.push_back(program->collections[slot.collection].name + "[" +
                                         std::string(to_string(static_cast<Position>(slot.position))) + "]");
                    break;
                case detail::k_slot_node:
                case detail::k_slot_row_node:
                    plan.slots.push_back(set_of(local->nodes().cells[slot.column]) + "[" +
                                         std::string(to_string(static_cast<Position>(slot.position))) + "]");
                    break;
                case detail::k_slot_predicate: plan.slots.emplace_back("predicate"); break;
                case detail::k_slot_auxiliary: plan.slots.emplace_back("auxiliary"); break;
                default: plan.slots.push_back("target " + relation.target); break;
                }
            // the retained rows of the relation's input, but the first `from`
            const std::string input = over == SpecProgram::k_none || over == detail::k_action_input
                                          ? ""
                                          : program->inputs[over].name;
            const u32 keep = input.empty() ? k_keep_all : program->inputs[over].keep_last;
            const std::string window =
                "min(count[" + input + "], " + (keep == k_keep_all ? "H" : std::to_string(keep)) + ")";
            if (custom->expression != SpecProgram::k_none)
            {
                const detail::MaskExpression& e = local->nodes().expressions[custom->expression];
                const std::string name(predicate_name(static_cast<i32>(e.predicate)));
                plan.bound = ((e.flags & detail::k_mask_static) != 0 ? "static_rows(" : "slots(") + name + ")";
                if (detail::literal_level(e) >= 0)
                    plan.bound += " + the goal's literals of fixed truth";
                u64 bound = 0;
                for (u32 i = 0; i < view.num_instances; ++i)
                    bound = std::max(bound, detail::expression_bound(detail::instance_view(view, i), e, false));
                plan.max_tuples = bound;
                if (e.input == detail::k_action_input)
                {
                    plan.bound = "the ground actions * " + plan.bound;
                    plan.max_tuples = 0;
                }
                else if (e.input != detail::k_no_node_input)
                {
                    plan.bound = window + " * " + plan.bound;
                    plan.max_tuples = keep == k_keep_all ? 0 : bound * keep;
                }
            }
            else switch (op.op)
            {
            case SpecOp::Expression: break;
            case SpecOp::Actions: plan.bound = "the ground actions of its schemas"; break;
            case SpecOp::StateFacts:
            case SpecOp::InputFacts:
            case SpecOp::Difference:
            case SpecOp::Intersection:
                plan.bound = (resolved.kind == PredicateKind::Static ? "static_rows(" : "slots(") +
                             (member ? std::string(predicate_name(custom->predicate)) : op.predicate) + ")";
                plan.max_tuples = most(resolved.predicate, resolved.kind);
                break;
            case SpecOp::Rows: plan.bound = "min(count[" + input + "], K[" + input + "])"; break;
            case SpecOp::Items:
            case SpecOp::Distinct:
            case SpecOp::DistinctActions:
                plan.bound = window;
                plan.max_tuples = keep == k_keep_all ? 0 : keep;
                break;
            case SpecOp::Siblings:
            case SpecOp::Cousins:
                plan.bound = window + " * (" + window + " - 1)";
                plan.max_tuples = keep == k_keep_all ? 0 : u64{keep} * (keep - 1);
                break;
            case SpecOp::Pairs:
            {
                const u32 gap = std::max(op.left, op.right);
                plan.bound = "max(" + window + " - " + std::to_string(gap) + ", 0)";
                plan.max_tuples = keep == k_keep_all ? 0 : keep > gap ? keep - gap : 0;
                break;
            }
            case SpecOp::ItemLiterals:
            case SpecOp::ItemActions:
            {
                const std::string& items = window;
                if (op.op == SpecOp::ItemActions)
                {
                    plan.bound = items;
                    plan.max_tuples = keep == k_keep_all ? 0 : keep;
                }
                else
                {
                    const PredicateKind kind = custom->kind;
                    plan.bound = items + " * slots(" + predicate_name(custom->predicate) + ")";
                    const u64 per_item = kind == PredicateKind::Static ? 0 : most(custom->predicate, kind);
                    plan.max_tuples = keep == k_keep_all ? 0 : per_item * keep;
                }
                break;
            }
            }
        }
        else
        {
            plan.op = native_op_name(r);
            plan.source = plan.lane;
            if (r.predicate >= 0)
                plan.source += " " + predicate_name(r.predicate);
            for (SlotRole role : local->slot_roles(id))
                plan.slots.emplace_back(local->slot_role_names()[static_cast<u8>(role)]);
            const std::string p = predicate_name(r.predicate);
            const bool state = (r.lane == Lane::Fluent || r.lane == Lane::Derived || r.lane == Lane::Static) &&
                               r.sign == 0 && !r.level && r.predicate >= 0;
            if (state)
            {
                const PredicateKind kind = kind_of(r.predicate);
                plan.bound = (kind == PredicateKind::Static ? "static_rows(" : "slots(") + p + ")";
                plan.max_tuples = schema.shared_statics() && kind == PredicateKind::Static ? 0 : most(r.predicate, kind);
            }
            else if (r.lane == Lane::Goal || r.lane == Lane::GoalDerivation)
                plan.bound = "slots(" + p + ") + the goal's literals of fixed truth";
            else if (r.lane == Lane::History)
                plan.bound = r.predicate >= 0 ? "H * slots(" + p + ")" : r.schema >= 0 ? "H" : "max(H - 1, 0)";
            else if (r.lane == Lane::Action)
                plan.bound = "the ground actions of its schemas";
            else if (r.lane == Lane::Numeric)
                plan.bound = "numeric slots";
            else
                plan.bound = "the graph's nodes";
        }
        out.relations.push_back(std::move(plan));
    }
    out.nodes = node_plans(context, *local);
    if (schema.reads_previous())
    {
        InputRequirement requirement{"previous", std::string(to_string(InputKind::StateWords)), false, {}};
        for (const SignatureArray& array : logical_signature(schema).operands)
            if (array.role == OperandRole::Previous || array.role == OperandRole::PreviousDerived)
                requirement.arrays.push_back(array);
        out.inputs.push_back(std::move(requirement));
    }
    if (program)
    {
        const LogicalSignature signature = logical_signature(schema);
        for (u32 k = 0; k < program->inputs.size(); ++k)
        {
            const SpecProgram::Input& in = program->inputs[k];
            InputRequirement requirement{in.name, std::string(to_string(in.kind)), in.optional, {}};
            for (const SignatureArray& array : signature.operands)
                if (array.input == k)
                    requirement.arrays.push_back(array);
            out.inputs.push_back(std::move(requirement));
        }
    }
    return out;
}

std::string Explanation::text() const
{
    std::string out;
    for (const RelationPlan& r : relations)
    {
        out += std::to_string(r.id) + " " + r.name + " [" + r.lane + "] " + r.op + (r.kernel.empty() ? "" : "/" + r.kernel) +
               " <- " + r.source + "; slots (";
        for (usize k = 0; k < r.slots.size(); ++k)
            out += (k ? ", " : "") + r.slots[k];
        out += "); tuples <= " + r.bound;
        if (r.max_tuples)
            out += " <= " + std::to_string(*r.max_tuples);
        out += "\n";
    }
    for (const NodePlan& n : nodes)
    {
        out += "nodes " + n.name + " [" + n.role;
        for (usize k = 0; k < n.targets.size(); ++k)
            out += (k ? ", " : "; target ") + n.targets[k];
        out += "] <- " + n.source + "; nodes <= " + n.bound;
        if (n.max_nodes && n.bound != std::to_string(*n.max_nodes))
            out += " <= " + std::to_string(*n.max_nodes);
        out += "; in " + std::to_string(n.relations.size()) + " relations";
        constexpr usize k_named = 8;  // NodePlan::relations has all of them
        if (n.name != "object")
        {
            for (usize k = 0; k < std::min(n.relations.size(), k_named); ++k)
                out += (k ? ", " : ": ") + n.relations[k];
            out += n.relations.size() > k_named ? ", ..." : "";
        }
        out += "\n";
    }
    for (const InputRequirement& in : inputs)
    {
        out += "input " + in.name + " (" + in.kind + (in.optional ? ", optional" : ", required") + "):";
        for (const SignatureArray& a : in.arrays)
        {
            out += " " + a.name + " " + a.dtype + "[";
            for (usize k = 0; k < a.extents.size(); ++k)
                out += (k ? ", " : "") + a.extents[k];
            out += a.optional && !in.optional ? "] (optional)" : "]";
        }
        out += "\n";
    }
    out += "derived words evaluated for " + std::to_string(derived_instances) + " of " + std::to_string(instances) +
           " instances\n";
    return out;
}
}
