#include "mymyr/encoding/explain.hpp"

#include "mymyr/encoding/detail/relations.hpp"

#include <algorithm>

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
    case SpecOp::Rows: return "object_rows";
    case SpecOp::Items: return "sequence_items";
    case SpecOp::Pairs: return "sequence_pairs";
    case SpecOp::ItemLiterals: return "item_literals";
    case SpecOp::ItemActions: return "item_actions";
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
                    kernel_name(detail::custom_kernel(cell.op, custom.slots + cell.projection, cell.arity));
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
            for (const detail::CustomSlot& slot : custom->slots)
                switch (slot.kind)
                {
                case detail::k_slot_object: plan.slots.push_back("object " + std::to_string(slot.column)); break;
                case detail::k_slot_entity:
                    plan.slots.push_back(program->collections[slot.collection].name + "[" +
                                         std::string(to_string(static_cast<Position>(slot.position))) + "]");
                    break;
                case detail::k_slot_predicate: plan.slots.emplace_back("predicate"); break;
                case detail::k_slot_auxiliary: plan.slots.emplace_back("auxiliary"); break;
                default: plan.slots.push_back("target " + relation.target); break;
                }
            const std::string input = op.input == SpecProgram::k_none ? "" : program->inputs[op.input].name;
            switch (op.op)
            {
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
            {
                const u32 keep = program->inputs[op.input].keep_last;
                plan.bound = "min(count[" + input + "], " + std::to_string(keep) + ")";
                plan.max_tuples = keep;
                break;
            }
            case SpecOp::Pairs:
            {
                const u32 keep = program->inputs[op.input].keep_last, gap = std::max(op.left, op.right);
                plan.bound = "max(min(count[" + input + "], " + std::to_string(keep) + ") - " + std::to_string(gap) +
                             ", 0)";
                plan.max_tuples = keep > gap ? keep - gap : 0;
                break;
            }
            case SpecOp::ItemLiterals:
            case SpecOp::ItemActions:
            {
                const u32 keep = program->inputs[op.input].keep_last;
                const std::string items =
                    "min(count[" + input + "], " + (keep == k_keep_all ? "H" : std::to_string(keep)) + ")";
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
    if (program)
    {
        const LogicalSignature signature = logical_signature(schema);
        for (const SpecProgram::Input& in : program->inputs)
        {
            InputRequirement requirement{in.name, std::string(to_string(in.kind)), in.optional, {}};
            for (const SignatureArray& array : signature.operands)
                if (array.name == in.name || array.name.starts_with(in.name + "."))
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
