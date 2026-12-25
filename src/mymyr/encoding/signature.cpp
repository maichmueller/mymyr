#include "mymyr/encoding/signature.hpp"

#include <algorithm>
#include <array>
#include <stdexcept>

namespace mymyr::encoding
{
namespace
{
[[noreturn]] void invalid(const std::string& why) { throw std::invalid_argument("mymyr: encoding: " + why); }

constexpr std::array<std::string_view, 29> k_core_operands = {
    "states", "task_ids", "derived", "goal_pos", "goal_neg", "goal_derived_pos", "goal_derived_neg", "subgoal_pos",
    "subgoal_neg", "subgoal_derived_pos", "subgoal_derived_neg", "history_pos", "history_neg", "history_dt",
    "history_count", "history_derived_pos", "history_derived_neg", "history_action_schema", "history_action_binding",
    "action_offsets", "action_schema", "action_binding", "action_parent", "action_index", "action_status",
    "action_succ", "action_succ_derived", "goal_constants", "subgoal_constants"};
}  // namespace

bool is_core_operand(std::string_view name) noexcept
{
    return std::ranges::find(k_core_operands, name) != k_core_operands.end();
}

bool is_rows_control_name(std::string_view name) noexcept
{
    return name == "count" || name == "head" || name == "first";
}

bool has_first_operand(const SpecProgram& program, u32 k) noexcept
{
    return program.find_field(k, "first") == SpecProgram::k_none &&
           std::ranges::any_of(program.inputs,
                               [&](const SpecProgram::Input& in)
                               {
                                   return std::ranges::any_of(in.fields,
                                                              [&](const SpecProgram::Field& f)
                                                              {
                                                                  return f.type == FieldType::Ref &&
                                                                         f.target == RefTarget::Rows && f.to == k;
                                                              });
                               });
}

usize input_operand_count(const SpecProgram& program, u32 k) noexcept
{
    const SpecProgram::Input& input = program.inputs[k];
    if (input.kind == InputKind::StateWords)
        return 1;
    usize n = (input.list_arity() != 0 ? 1 : 2) + (has_first_operand(program, k) ? 1 : 0);
    for (const SpecProgram::Field& field : input.fields)
        n += field.type == FieldType::SignedMasks                                         ? 4
             : field.type == FieldType::TaggedBinding || field.type == FieldType::States ? 2
                                                                                          : 1;
    return n;
}

void check_presence(const EncodingSchema& schema, const LogicalSignature& signature, std::span<const u8> present)
{
    using R = OperandRole;
    const std::vector<SignatureArray>& operands = signature.operands;
    if (present.size() != operands.size())
        invalid("the presence bitmap has " + std::to_string(present.size()) + " entries, the signature " +
                std::to_string(operands.size()) + " operands");
    // the core operands by role: they come first, at most one of each
    std::array<usize, static_cast<usize>(R::InputWords)> core;
    core.fill(operands.size());
    for (usize i = 0; i < operands.size() && operands[i].role < R::InputWords; ++i)
        core[static_cast<usize>(operands[i].role)] = i;
    const auto given = [&](R role)
    {
        const usize i = core[static_cast<usize>(role)];
        return i < operands.size() && present[i] != 0;
    };
    for (usize i = 0; i < operands.size(); ++i)
    {
        const SignatureArray& a = operands[i];
        if (!present[i] && !a.optional)
            invalid("the operand '" + a.name + "' is required");
        if (a.pair != SignatureArray::k_none && (present[i] != 0) != (present[a.pair] != 0))
            invalid("the operands '" + a.name + "' and '" + operands[a.pair].name + "' are given together");
    }
    if (schema.reads_actions())
    {
        const bool rows = given(R::ActionOffsets);
        if (given(R::ActionSchema) != rows || given(R::ActionBinding) != rows)
            invalid("the expansion rows are given with their offsets, schema and binding together");
        for (const R role : {R::ActionParent, R::ActionIndex, R::ActionStatus})
            if (given(role) && !rows)
                invalid("the operand '" + operands[core[static_cast<usize>(role)]].name +
                        "' is given without the expansion rows");
    }
    if (schema.reads_after())
    {
        if (given(R::ActionSucc) != given(R::ActionOffsets))
            invalid("the states after the actions ('action_succ') are given with the expansion rows");
        if (given(R::ActionSuccDerived) && !given(R::ActionSucc))
            invalid("the operand 'action_succ_derived' is given without 'action_succ'");
    }
    if (given(R::GoalConstants) && !given(R::GoalPos))
        invalid("the constant literals of the goals are given without the goal masks");
    if (given(R::SubgoalConstants) && !given(R::SubgoalPos))
        invalid("the constant literals of the subgoal layers are given without the subgoal masks");
    if (schema.has_history())
    {
        const bool masks = given(R::HistoryPos), actions = given(R::HistoryActionSchema);
        if (given(R::HistoryActionBinding) != actions)
            invalid("the history action schemas and bindings are given together");
        if (given(R::HistoryDerivedPos) && !masks)
            invalid("the history derived masks are given with the history masks");
        if (given(R::HistoryDt) != (masks || actions))
            invalid(given(R::HistoryDt) ? "the history dt is given with the history masks or actions"
                                        : "the history steps are given with their dt");
    }
    if (schema.custom())
    {
        usize first = operands.size();
        const SpecProgram& program = *schema.spec();
        for (u32 k = 0; k < program.inputs.size(); ++k)
            first -= input_operand_count(program, k);
        for (u32 k = 0; k < program.inputs.size(); ++k)
        {
            // the arrays of an input are given together, but for the ring head, the oldest serial number and the
            // derived words
            const std::string& name = program.inputs[k].name;
            const usize last = first + input_operand_count(program, k);
            const bool whole = present[first] != 0;
            for (usize j = first; j < last; ++j)
            {
                const R role = operands[j].role;
                if (role == R::InputHead || role == R::InputFirst)
                {
                    if (present[j] && !whole)
                        invalid(std::string("the ") + (role == R::InputHead ? "ring head" : "oldest serial number") +
                                " of the input '" + name + "' is given without its count");
                    continue;
                }
                const bool derived = role == R::InputMaskDerivedPos || role == R::InputMaskDerivedNeg ||
                                     role == R::InputStatesDerived;
                if ((present[j] != 0) != whole && !(derived && whole))
                    invalid("the operands of the input '" + name + "' are given together");
            }
            first = last;
        }
    }
}

LogicalSignature logical_signature(const EncodingSchema& schema)
{
    if (schema.has_horizon())
        throw std::invalid_argument("mymyr: encoding: a horizon schema has no flat call signature");
    const FlatOptions& o = schema.options();
    const std::string index = o.index == IndexType::I64 ? "int64" : "int32";
    LogicalSignature s;
    using R = OperandRole;
    auto operand = [&](std::string name, std::string dtype, std::vector<std::string> extents, bool optional, R role,
                       u32 input = SignatureArray::k_none, u32 field = SignatureArray::k_none)
    {
        s.operands.push_back({std::move(name), std::move(dtype), std::move(extents), 0, optional, role, input, field,
                              SignatureArray::k_none});
    };
    // the masks of a pair: the operand just added and the one before it
    auto pair = [&]
    {
        const u32 neg = static_cast<u32>(s.operands.size() - 1);
        s.operands[neg].pair = neg - 1;
        s.operands[neg - 1].pair = neg;
    };
    auto result = [&](std::string name, std::string dtype, std::vector<std::string> extents)
    { s.results.push_back({std::move(name), std::move(dtype), std::move(extents), 0, false}); };

    operand("states", "uint64", {"G", "W"}, false, R::States);
    operand("task_ids", "int32", {"G"}, true, R::TaskIds);
    operand("derived", "uint64", {"G", "D"}, true, R::Derived);
    if (schema.has_goal_complete())
    {
        operand("goal_pos", "uint64", {"G", "W"}, true, R::GoalPos);
        operand("goal_neg", "uint64", {"G", "W"}, true, R::GoalNeg);
        pair();
        operand("goal_derived_pos", "uint64", {"G", "D"}, true, R::GoalDerivedPos);
        operand("goal_derived_neg", "uint64", {"G", "D"}, true, R::GoalDerivedNeg);
        pair();
    }
    if (schema.has_subgoals())
    {
        operand("subgoal_pos", "uint64", {"G", "L", "W"}, true, R::SubgoalPos);
        operand("subgoal_neg", "uint64", {"G", "L", "W"}, true, R::SubgoalNeg);
        pair();
        operand("subgoal_derived_pos", "uint64", {"G", "L", "D"}, true, R::SubgoalDerivedPos);
        operand("subgoal_derived_neg", "uint64", {"G", "L", "D"}, true, R::SubgoalDerivedNeg);
        pair();
    }
    if (schema.has_history())
    {
        operand("history_pos", "uint64", {"G", "H", "W"}, true, R::HistoryPos);
        operand("history_neg", "uint64", {"G", "H", "W"}, true, R::HistoryNeg);
        pair();
        operand("history_dt", "int32", {"G", "H"}, true, R::HistoryDt);
        operand("history_count", "int32", {"G"}, true, R::HistoryCount);
        operand("history_derived_pos", "uint64", {"G", "H", "D"}, true, R::HistoryDerivedPos);
        operand("history_derived_neg", "uint64", {"G", "H", "D"}, true, R::HistoryDerivedNeg);
        pair();
        if (o.history_actions)
        {
            operand("history_action_schema", "int32", {"G", "H"}, true, R::HistoryActionSchema);
            operand("history_action_binding", "int32", {"G", "H", "B"}, true, R::HistoryActionBinding);
        }
    }
    if (schema.reads_actions())
    {
        operand("action_offsets", "int32", {"G+1"}, true, R::ActionOffsets);
        operand("action_schema", "int32", {"X"}, true, R::ActionSchema);
        operand("action_binding", "int32", {"X", "Bx"}, true, R::ActionBinding);
        operand("action_parent", "int32", {"X"}, true, R::ActionParent);
        operand("action_index", "int32", {"X"}, true, R::ActionIndex);
        operand("action_status", "int32", {"1"}, true, R::ActionStatus);
    }
    if (schema.reads_previous())
    {
        operand("previous", "uint64", {"G", "W"}, false, R::Previous);
        operand("previous_derived", "uint64", {"G", "D"}, true, R::PreviousDerived);
    }
    if (schema.reads_after())
    {
        operand("action_succ", "uint64", {"X", "W"}, true, R::ActionSucc);
        operand("action_succ_derived", "uint64", {"X", "D"}, true, R::ActionSuccDerived);
    }
    if (schema.has_goal_complete())
        operand("goal_constants", "int32", {"G", "Cg", "Mg"}, true, R::GoalConstants);
    if (schema.has_subgoals())
        operand("subgoal_constants", "int32", {"G", "Cs", "Ms"}, true, R::SubgoalConstants);
    if (schema.spec())
        for (u32 k = 0; k < schema.spec()->inputs.size(); ++k)
        {
            const SpecProgram::Input& in = schema.spec()->inputs[k];
            if (in.kind == InputKind::StateWords)
            {
                operand(in.name, "uint64", {"G", "W"}, in.optional, R::InputWords, k);
                continue;
            }
            const u32 list = in.list_arity();
            const std::string items = (list != 0 ? "K[" : "H[") + in.name + "]";
            operand(in.name + ".count", "int32", {"G"}, in.optional, R::InputCount, k);
            if (list == 0)
                operand(in.name + ".head", "int32", {"G"}, true, R::InputHead, k);
            if (has_first_operand(*schema.spec(), k))
                operand(in.name + ".first", "int32", {"G"}, true, R::InputFirst, k);
            for (u32 f = 0; f < in.fields.size(); ++f)
            {
                const SpecProgram::Field& field = in.fields[f];
                const std::string base = in.name + "." + field.name;
                switch (field.type)
                {
                case FieldType::I32:
                case FieldType::Ref: operand(base, "int32", {"G", items}, in.optional, R::InputField, k, f); break;
                case FieldType::Objects:
                    operand(base, "int32", {"G", items, std::to_string(field.arity)}, in.optional, R::InputObjects, k,
                            f);
                    break;
                case FieldType::States:
                    operand(base, "uint64", {"G", items, "W"}, in.optional, R::InputStates, k, f);
                    operand(base + ".derived", "uint64", {"G", items, "D"}, true, R::InputStatesDerived, k, f);
                    break;
                case FieldType::SignedMasks:
                    operand(base + ".pos", "uint64", {"G", items, "W"}, in.optional, R::InputMaskPos, k, f);
                    operand(base + ".neg", "uint64", {"G", items, "W"}, in.optional, R::InputMaskNeg, k, f);
                    pair();
                    operand(base + ".derived_pos", "uint64", {"G", items, "D"}, true, R::InputMaskDerivedPos, k, f);
                    operand(base + ".derived_neg", "uint64", {"G", items, "D"}, true, R::InputMaskDerivedNeg, k, f);
                    pair();
                    break;
                case FieldType::TaggedBinding:
                    operand(base + ".schema", "int32", {"G", items}, in.optional, R::InputSchema, k, f);
                    operand(base + ".binding", "int32", {"G", items, "B[" + base + "]"}, in.optional, R::InputBinding,
                            k, f);
                    break;
                }
            }
        }

    result("task_ids", "int32", {"G"});
    result("num_objects", index, {"G"});
    result("entity_offsets", index, {"G+1"});
    if (!schema.implicit_entity_arrays())
    {
        result("entity_role", "uint8", {"E"});
        result("entity_ref", index, {"E"});
    }
    if (schema.emits_relations())
    {
        if (schema.emits_counts())
            result("relation_counts", index, {"G", "R"});
        result("relation_offsets", index, {"G*R+1"});
        result("relation_arg_offsets", index, {"G*R+1"});
        result("relation_args", index, {"A"});
    }
    if (schema.has_goal_complete())
        result("goal_complete", "uint8", {"G"});
    if (schema.has_targets())
    {
        result("target_offsets", index, {"G+1"});
        result("target_entity", index, {"T"});
        result("target_group", "uint8", {"T"});
    }
    if (schema.has_history())
    {
        result("history_offsets", index, {"G+1"});
        result("history_entity", index, {"S"});
        result("history_dt", "int32", {"S"});
    }
    if (schema.emits_simple())
    {
        result("node_offsets", index, {"G+1"});
        result("node_label", "int32", {"E+A"});
        result("edge_offsets", index, {"G+1"});
        result("edge_index", index, {"2", "2*A"});
        result("edge_label", "int32", {"2*A"});
    }
    if (schema.stores_numeric_values())
        result("numeric_values", o.numeric_dtype == NumericDtype::F64 ? "float64" : "float32", {"N"});
    if (schema.shared_statics())
    {
        result("static_task_ids", "int32", {"I"});
        result("static_offsets", index, {"I*Rs+1"});
        result("static_arg_offsets", index, {"I*Rs+1"});
        result("static_args", index, {"As"});
        result("static_relations", index, {"Rs"});
    }
    s.size_words = {"entities", "tuples", "args", "targets", "history", "status"};
    if (schema.spec())
        for (const SpecProgram::Collection& c : schema.spec()->collections)
        {
            SpecProgram::CollectionArrays arrays = c.arrays();
            s.collections.push_back({c.name, static_cast<u32>(s.results.size()), {}});
            result(arrays.offsets, index, {"G+1"});
            result(arrays.entity, index, {"C[" + c.name + "]"});
            for (usize f = 0; f < c.fields.size(); ++f)
            {
                s.collections.back().fields.push_back(c.fields[f].name);
                result(std::move(arrays.fields[f]),
                       std::string(to_string(schema.spec()->inputs[c.input].fields[c.fields[f].field].type)),
                       {"C[" + c.name + "]"});
            }
            s.size_words.push_back(c.name);
        }
    if (schema.shared_statics())
        result("static_sizes", "uint64", {"3"});
    result("sizes", "uint64", {std::to_string(s.size_words.size())});
    return s;
}
}
