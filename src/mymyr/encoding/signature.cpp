#include "mymyr/encoding/signature.hpp"

#include <algorithm>
#include <array>
#include <stdexcept>

namespace mymyr::encoding
{
namespace
{
constexpr std::array<std::string_view, 25> k_core_operands = {
    "states", "task_ids", "derived", "goal_pos", "goal_neg", "goal_derived_pos", "goal_derived_neg", "subgoal_pos",
    "subgoal_neg", "subgoal_derived_pos", "subgoal_derived_neg", "history_pos", "history_neg", "history_dt",
    "history_count", "history_derived_pos", "history_derived_neg", "history_action_schema", "history_action_binding",
    "action_offsets", "action_schema", "action_binding", "action_parent", "action_index", "action_status"};
}  // namespace

bool is_core_operand(std::string_view name) noexcept
{
    return std::ranges::find(k_core_operands, name) != k_core_operands.end();
}

usize input_operand_count(const SpecProgram::Input& input) noexcept
{
    if (input.kind != InputKind::Sequence)
        return input.kind == InputKind::StateWords ? 1 : 2;
    usize n = 2;
    for (const SpecProgram::Field& field : input.fields)
        n += field.type == FieldType::I32 ? 1 : field.type == FieldType::SignedMasks ? 4 : 2;
    return n;
}

bool is_derived_mask_operand(std::string_view name) noexcept
{
    return name.ends_with(".derived_pos") || name.ends_with(".derived_neg");
}

std::string negative_mask_operand(std::string_view name)
{
    if (name.size() < 4 || !name.ends_with("pos") || (name[name.size() - 4] != '_' && name[name.size() - 4] != '.'))
        return {};
    return std::string(name.substr(0, name.size() - 3)) + "neg";
}

LogicalSignature logical_signature(const EncodingSchema& schema)
{
    if (schema.has_horizon())
        throw std::invalid_argument("mymyr: encoding: a horizon schema has no flat call signature");
    const FlatOptions& o = schema.options();
    const std::string index = o.index == IndexType::I64 ? "int64" : "int32";
    LogicalSignature s;
    auto operand = [&](std::string name, std::string dtype, std::vector<std::string> extents, bool optional)
    { s.operands.push_back({std::move(name), std::move(dtype), std::move(extents), 0, optional}); };
    auto result = [&](std::string name, std::string dtype, std::vector<std::string> extents)
    { s.results.push_back({std::move(name), std::move(dtype), std::move(extents), 0, false}); };

    operand("states", "uint64", {"G", "W"}, false);
    operand("task_ids", "int32", {"G"}, true);
    operand("derived", "uint64", {"G", "D"}, true);
    if (schema.has_goal_complete())
    {
        operand("goal_pos", "uint64", {"G", "W"}, true);
        operand("goal_neg", "uint64", {"G", "W"}, true);
        operand("goal_derived_pos", "uint64", {"G", "D"}, true);
        operand("goal_derived_neg", "uint64", {"G", "D"}, true);
    }
    if (schema.has_subgoals())
    {
        operand("subgoal_pos", "uint64", {"G", "L", "W"}, true);
        operand("subgoal_neg", "uint64", {"G", "L", "W"}, true);
        operand("subgoal_derived_pos", "uint64", {"G", "L", "D"}, true);
        operand("subgoal_derived_neg", "uint64", {"G", "L", "D"}, true);
    }
    if (schema.has_history())
    {
        operand("history_pos", "uint64", {"G", "H", "W"}, true);
        operand("history_neg", "uint64", {"G", "H", "W"}, true);
        operand("history_dt", "int32", {"G", "H"}, true);
        operand("history_count", "int32", {"G"}, true);
        operand("history_derived_pos", "uint64", {"G", "H", "D"}, true);
        operand("history_derived_neg", "uint64", {"G", "H", "D"}, true);
        if (o.history_actions)
        {
            operand("history_action_schema", "int32", {"G", "H"}, true);
            operand("history_action_binding", "int32", {"G", "H", "B"}, true);
        }
    }
    if (o.include_actions)
    {
        operand("action_offsets", "int32", {"G+1"}, true);
        operand("action_schema", "int32", {"X"}, true);
        operand("action_binding", "int32", {"X", "Bx"}, true);
        operand("action_parent", "int32", {"X"}, true);
        operand("action_index", "int32", {"X"}, true);
        operand("action_status", "int32", {"1"}, true);
    }
    if (schema.spec())
        for (const SpecProgram::Input& in : schema.spec()->inputs)
            switch (in.kind)
            {
            case InputKind::StateWords: operand(in.name, "uint64", {"G", "W"}, in.optional); break;
            case InputKind::ObjectRows:
                operand(in.name + ".count", "int32", {"G"}, in.optional);
                operand(in.name + ".objects", "int32", {"G", "K[" + in.name + "]", std::to_string(in.arity)},
                        in.optional);
                break;
            case InputKind::Sequence:
                operand(in.name + ".count", "int32", {"G"}, in.optional);
                operand(in.name + ".head", "int32", {"G"}, true);
                for (const SpecProgram::Field& field : in.fields)
                {
                    const std::string base = in.name + "." + field.name, items = "H[" + in.name + "]";
                    switch (field.type)
                    {
                    case FieldType::I32: operand(base, "int32", {"G", items}, in.optional); break;
                    case FieldType::SignedMasks:
                        operand(base + ".pos", "uint64", {"G", items, "W"}, in.optional);
                        operand(base + ".neg", "uint64", {"G", items, "W"}, in.optional);
                        operand(base + ".derived_pos", "uint64", {"G", items, "D"}, true);
                        operand(base + ".derived_neg", "uint64", {"G", items, "D"}, true);
                        break;
                    case FieldType::TaggedBinding:
                        operand(base + ".schema", "int32", {"G", items}, in.optional);
                        operand(base + ".binding", "int32", {"G", items, "B[" + base + "]"}, in.optional);
                        break;
                    }
                }
                break;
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
            const SpecProgram::Input& in = schema.spec()->inputs[c.input];
            SpecProgram::CollectionArrays arrays = c.arrays();
            s.collections.push_back({c.name, static_cast<u32>(s.results.size()), {}});
            result(arrays.offsets, index, {"G+1"});
            result(arrays.entity, index, {"C[" + c.name + "]"});
            for (usize f = 0; f < c.fields.size(); ++f)
            {
                s.collections.back().fields.push_back(c.fields[f].name);
                result(std::move(arrays.fields[f]), std::string(to_string(in.fields[c.fields[f].field].type)),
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
