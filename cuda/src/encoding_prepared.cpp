// Prepared encodes (PreparedEncode): the operands and results of a schema's logical signature bound once to the fields
// of DeviceEncodeInput and DeviceOutput, the shape checked and the scratch laid out when it is prepared, so that a call
// places the addresses and enqueues the launches of DeviceEncoder::encode.

#include "mymyr/cuda/encoding.hpp"

#include "encoding_kernels.hpp"
#include "encoding_rows.hpp"
#include "encoding_scratch.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>

namespace mymyr::cuda
{
namespace detail
{
/// The field of a call that one operand or result of the signature binds to, with the input or collection it belongs
/// to (`index`) and its field (`field`).
struct Binding
{
    enum Role : u8
    {
        States,
        TaskIds,
        Derived,
        GoalPos,
        GoalNeg,
        GoalDerivedPos,
        GoalDerivedNeg,
        SubgoalPos,
        SubgoalNeg,
        SubgoalDerivedPos,
        SubgoalDerivedNeg,
        HistoryPos,
        HistoryNeg,
        HistoryDt,
        HistoryCount,
        HistoryDerivedPos,
        HistoryDerivedNeg,
        HistoryActionSchema,
        HistoryActionBinding,
        ActionOffsets,
        ActionSchema,
        ActionBinding,
        ActionParent,
        ActionIndex,
        ActionStatus,
        Previous,
        PreviousDerived,
        ActionSucc,
        ActionSuccDerived,
        GoalConstants,
        SubgoalConstants,
        InputWords,
        InputCount,
        InputHead,
        InputFirst,
        InputObjects,
        InputField,
        InputStates,
        InputStatesDerived,
        InputMaskPos,
        InputMaskNeg,
        InputMaskDerivedPos,
        InputMaskDerivedNeg,
        InputSchema,
        InputBinding,
        OutTaskIds,
        NumObjects,
        EntityOffsets,
        EntityRole,
        EntityRef,
        RelationCounts,
        RelationOffsets,
        RelationArgOffsets,
        RelationArgs,
        GoalComplete,
        TargetOffsets,
        TargetEntity,
        TargetGroup,
        HistoryOffsets,
        HistoryEntity,
        OutHistoryDt,
        NodeOffsets,
        NodeLabel,
        EdgeOffsets,
        EdgeIndex,
        EdgeLabel,
        NumericValues,
        StaticTaskIds,
        StaticOffsets,
        StaticArgOffsets,
        StaticArgs,
        StaticRelations,
        CollectionOffsets,
        CollectionEntity,
        CollectionField,
        StaticSizes,
        Sizes,
    };
    Role role = States;
    u32 index = 0;
    u32 field = 0;
    u64 bytes = 1;       // the bytes of an element: the alignment of its address
    bool empty = false;  // no entry in this shape: the address may be null
};

struct PreparedState
{
    std::shared_ptr<const EncodingFacts> facts;
    BatchShape scratch_shape;
    ScratchLayout layout;
    DeviceEncodeInput in;  // the extents and strides of a call, its addresses null
    DeviceOutput out;      // the capacities of a call, its addresses null
    std::vector<encoding::InputArrays> inputs;
    std::vector<u32> input_fields;       // the first column of each input among those of all inputs
    std::vector<encoding::StateColumn> states;  // [columns] the widths of the columns of states, their addresses null
    std::vector<u32> collection_fields;  // the first field address of each collection
    std::vector<u64> collection_capacities;
    std::vector<Binding> operands, results;
};
}  // namespace detail

namespace
{
[[noreturn]] void invalid(const std::string& why) { throw std::invalid_argument("mymyr: encoding: " + why); }

u64 dtype_bytes(const std::string& dtype)
{
    if (dtype == "uint64" || dtype == "int64" || dtype == "float64")
        return 8;
    if (dtype == "int32" || dtype == "float32")
        return 4;
    return 1;
}

/// The binding of an operand by its role in the signature: the operand roles are the first binding roles, in order.
detail::Binding::Role operand_role(const encoding::SignatureArray& operand)
{
    using B = detail::Binding;
    using R = encoding::OperandRole;
    constexpr auto same = [](B::Role b, R r) { return static_cast<int>(b) == static_cast<int>(r); };
    static_assert(same(B::States, R::States) && same(B::GoalDerivedNeg, R::GoalDerivedNeg) &&
                  same(B::SubgoalDerivedNeg, R::SubgoalDerivedNeg) && same(B::HistoryCount, R::HistoryCount) &&
                  same(B::HistoryActionBinding, R::HistoryActionBinding) && same(B::ActionStatus, R::ActionStatus) &&
                  same(B::PreviousDerived, R::PreviousDerived) && same(B::SubgoalConstants, R::SubgoalConstants) &&
                  same(B::InputHead, R::InputHead) && same(B::InputMaskDerivedNeg, R::InputMaskDerivedNeg) &&
                  same(B::InputBinding, R::InputBinding));
    if (operand.role > R::InputBinding)
        invalid("the signature operand '" + operand.name + "' has no device binding");
    return static_cast<B::Role>(operand.role);
}

detail::Binding::Role result_role(const std::string& name)
{
    using B = detail::Binding;
    static const std::map<std::string, B::Role> roles = {
        {"task_ids", B::OutTaskIds},
        {"num_objects", B::NumObjects},
        {"entity_offsets", B::EntityOffsets},
        {"entity_role", B::EntityRole},
        {"entity_ref", B::EntityRef},
        {"relation_counts", B::RelationCounts},
        {"relation_offsets", B::RelationOffsets},
        {"relation_arg_offsets", B::RelationArgOffsets},
        {"relation_args", B::RelationArgs},
        {"goal_complete", B::GoalComplete},
        {"target_offsets", B::TargetOffsets},
        {"target_entity", B::TargetEntity},
        {"target_group", B::TargetGroup},
        {"history_offsets", B::HistoryOffsets},
        {"history_entity", B::HistoryEntity},
        {"history_dt", B::OutHistoryDt},
        {"node_offsets", B::NodeOffsets},
        {"node_label", B::NodeLabel},
        {"edge_offsets", B::EdgeOffsets},
        {"edge_index", B::EdgeIndex},
        {"edge_label", B::EdgeLabel},
        {"numeric_values", B::NumericValues},
        {"static_task_ids", B::StaticTaskIds},
        {"static_offsets", B::StaticOffsets},
        {"static_arg_offsets", B::StaticArgOffsets},
        {"static_args", B::StaticArgs},
        {"static_relations", B::StaticRelations},
    };
    const auto it = roles.find(name);
    if (it == roles.end())
        invalid("the signature result '" + name + "' has no device binding");
    return it->second;
}

u32 narrow(u64 extent, const std::string& name)
{
    if (extent > std::numeric_limits<u32>::max())
        invalid("the operand '" + name + "' has an extent past 32 bits");
    return static_cast<u32>(extent);
}

u64 mul(u64 a, u64 b, const std::string& name)
{
    if (a && b > std::numeric_limits<u64>::max() / a)
        invalid("the operand '" + name + "' has more entries than 64 bits count");
    return a * b;
}

/// The items of a present sequence without fields: no operand has its extent, any count of an int32 is in range.
}  // namespace

bool PreparedEncode::wide() const noexcept { return m_state->layout.wide; }

PreparedEncode DeviceEncoder::prepare(const PreparedShape& shape) const
{
    std::shared_lock lock(m_state_mutex);
    const encoding::EncodingSchema& schema = *m_schema;
    const encoding::FlatOptions& opts = schema.options();
    if (schema.has_horizon())
        invalid("a horizon schema has no prepared encode: its graphs are not operands of a signature");
    auto signature = std::make_shared<const encoding::LogicalSignature>(encoding::logical_signature(schema));
    const std::vector<encoding::SignatureArray>& operands = signature->operands;
    const std::vector<encoding::SignatureArray>& results = signature->results;
    if (shape.operands.size() != operands.size())
        invalid("the shape has " + std::to_string(shape.operands.size()) + " operands, the signature " +
                std::to_string(operands.size()));
    if (shape.capacities.graphs < shape.graphs)
        invalid("the graph capacity " + std::to_string(shape.capacities.graphs) + " is below the shape's " +
                std::to_string(shape.graphs) + " graphs");
    const encoding::SpecProgram* program = schema.custom() ? schema.spec().get() : nullptr;
    const usize num_inputs = program ? program->inputs.size() : 0;
    const usize num_collections = program ? program->collections.size() : 0;
    if (shape.collections.size() != num_collections)
        invalid("the shape has " + std::to_string(shape.collections.size()) +
                " collection capacities, the definition " + std::to_string(num_collections) + " collections");
    if (!schema.shared_statics() && shape.statics != encoding::StaticShape{})
        invalid("the schema repeats its static tuples in every graph: it has no static block capacities");

    auto state = std::make_shared<detail::PreparedState>();
    state->facts = m_context->facts();
    const detail::EncodingFacts& facts = *state->facts;
    const u64 G = shape.graphs;
    const auto& present = [&](usize i) { return shape.operands[i].present; };
    const auto& extent = [&](usize i, usize axis) { return shape.operands[i].extents[axis]; };

    // every operand: its presence and its extents, a symbol the same extent wherever it appears (the words of a mask
    // pair alike); the extents of the graphs G (G + 1) and of an arity are given
    std::map<std::string, u64> symbols;
    for (usize i = 0; i < operands.size(); ++i)
    {
        const encoding::SignatureArray& a = operands[i];
        const OperandShape& o = shape.operands[i];
        if (!o.present)
        {
            if (!a.optional)
                invalid("the operand '" + a.name + "' is required");
            if (!o.extents.empty())
                invalid("the operand '" + a.name + "' is absent but has extents");
            continue;
        }
        if (o.extents.size() != a.extents.size())
            invalid("the operand '" + a.name + "' has " + std::to_string(o.extents.size()) +
                    " extents, its signature " + std::to_string(a.extents.size()));
        for (usize axis = 0; axis < a.extents.size(); ++axis)
        {
            const std::string& symbol = a.extents[axis];
            u64 want = o.extents[axis];
            if (symbol == "G")
                want = G;
            else if (symbol == "G+1")
                want = G + 1;
            else if (symbol.find_first_not_of("0123456789") == std::string::npos)
                want = std::stoull(symbol);
            else if (symbol != "W" && symbol != "D")
                want = symbols.try_emplace(symbol, o.extents[axis]).first->second;
            if (o.extents[axis] != want)
                invalid("the operand '" + a.name + "' has extent " + std::to_string(o.extents[axis]) + " along " +
                        symbol + ", which is " + std::to_string(want));
        }
    }
    // the operands given together (encoding::check_presence, as for every call of the signature), the masks of a pair
    // alike
    {
        std::vector<u8> given(operands.size());
        for (usize i = 0; i < operands.size(); ++i)
            given[i] = present(i) ? 1 : 0;
        encoding::check_presence(schema, *signature, given);
    }
    for (usize i = 0; i < operands.size(); ++i)
        if (const u32 j = operands[i].pair; j != encoding::SignatureArray::k_none && present(i) &&
                                            shape.operands[i].extents != shape.operands[j].extents)
            invalid("the operands '" + operands[i].name + "' and '" + operands[j].name + "' have different extents");
    const auto at = [&](encoding::OperandRole role) -> usize
    {
        for (usize i = 0; i < operands.size(); ++i)
            if (operands[i].role == role)
                return i;
        return operands.size();
    };

    // the core operands, then each input's (logical_signature order)
    usize custom_operands = 0;
    for (usize k = 0; k < num_inputs; ++k)
        custom_operands += encoding::input_operand_count(*program, static_cast<u32>(k));
    const usize core = operands.size() - custom_operands;
    DeviceEncodeInput& in = state->in;
    in.graphs = G;
    in.numeric_words = facts.bounds.numeric_words;
    for (usize i = 0; i < core; ++i)
    {
        detail::Binding b;
        b.role = operand_role(operands[i]);
        b.bytes = dtype_bytes(operands[i].dtype);
        if (present(i))
        {
            const std::string& name = operands[i].name;
            b.empty = G == 0;
            for (const u64 e : shape.operands[i].extents)
                b.empty = b.empty || e == 0;
            switch (b.role)
            {
            case detail::Binding::States:
                if (extent(i, 1) < in.numeric_words)
                    invalid("the states have " + std::to_string(extent(i, 1)) + " words, fewer than the " +
                            std::to_string(in.numeric_words) + " numeric words of the table");
                in.state_words = narrow(extent(i, 1) - in.numeric_words, name);
                in.state_stride = extent(i, 1);
                break;
            case detail::Binding::Derived: in.derived_stride = extent(i, 1); break;
            case detail::Binding::Previous:
                if (extent(i, 1) != in.state_stride)
                    invalid("the previous states have rows of " + std::to_string(extent(i, 1)) +
                            " words, the states of " + std::to_string(in.state_stride));
                in.previous_stride = extent(i, 1);
                break;
            case detail::Binding::PreviousDerived: in.previous_derived_stride = extent(i, 1); break;
            case detail::Binding::GoalConstants:
            case detail::Binding::SubgoalConstants:
            {
                encoding::ConstantInput& c =
                    b.role == detail::Binding::GoalConstants ? in.goal_constants : in.subgoal_constants;
                c.capacity = narrow(extent(i, 1), name);
                c.width = narrow(extent(i, 2), name);
                c.stride = mul(extent(i, 1), extent(i, 2), name);
                break;
            }
            case detail::Binding::GoalPos:
                in.goal_words = narrow(extent(i, 1), name);
                in.goal_stride = extent(i, 1);
                break;
            case detail::Binding::GoalDerivedPos:
                in.goal_derived_words = narrow(extent(i, 1), name);
                in.goal_derived_stride = extent(i, 1);
                break;
            case detail::Binding::SubgoalPos:
                in.subgoals.layers = narrow(extent(i, 1), name);
                in.subgoals.words = narrow(extent(i, 2), name);
                in.subgoals.stride = mul(extent(i, 1), extent(i, 2), name);
                break;
            case detail::Binding::SubgoalDerivedPos:
                in.subgoals.layers = narrow(extent(i, 1), name);
                in.subgoals.derived_words = narrow(extent(i, 2), name);
                in.subgoals.derived_stride = mul(extent(i, 1), extent(i, 2), name);
                break;
            case detail::Binding::HistoryPos:
                in.history.masks.layers = narrow(extent(i, 1), name);
                in.history.masks.words = narrow(extent(i, 2), name);
                in.history.masks.stride = mul(extent(i, 1), extent(i, 2), name);
                break;
            case detail::Binding::HistoryDerivedPos:
                in.history.masks.layers = narrow(extent(i, 1), name);
                in.history.masks.derived_words = narrow(extent(i, 2), name);
                in.history.masks.derived_stride = mul(extent(i, 1), extent(i, 2), name);
                break;
            case detail::Binding::HistoryDt:
            case detail::Binding::HistoryActionSchema: in.history.masks.layers = narrow(extent(i, 1), name); break;
            case detail::Binding::HistoryActionBinding:
                in.history.masks.layers = narrow(extent(i, 1), name);
                in.history.action_width = narrow(extent(i, 2), name);
                break;
            case detail::Binding::ActionSchema: in.actions.capacity = extent(i, 0); break;
            case detail::Binding::ActionSucc:
                in.after.words = narrow(extent(i, 1), name);
                in.after.stride = extent(i, 1);
                break;
            case detail::Binding::ActionSuccDerived: in.after.derived_stride = extent(i, 1); break;
            case detail::Binding::ActionBinding:
                in.actions.capacity = extent(i, 0);
                in.actions.label_width = narrow(extent(i, 1), name);
                break;
            default: break;
            }
        }
        state->operands.push_back(b);
    }
    // the expansion rows: their offsets and labels together, the parent, index and status with them
    if (schema.reads_actions())
    {
        const bool rows = present(at(encoding::OperandRole::ActionOffsets));
        if (rows && opts.outputs != encoding::Outputs{encoding::Output::Relations})
            invalid("expansion rows require relational output");
        if (rows && facts.numeric_table)
            invalid("expansion rows do not encode numeric state rows");
        if (rows && in.actions.label_width < facts.label_width)
            invalid("the expansion rows have bindings of " + std::to_string(in.actions.label_width) +
                    " objects, fewer than the table's label width " + std::to_string(facts.label_width));
    }
    state->inputs.assign(num_inputs, encoding::InputArrays{});
    std::vector<u64> extents(num_inputs, 0);
    u32 input_fields = 0;
    for (usize k = 0, i = core; k < num_inputs; ++k)
    {
        const encoding::SpecProgram::Input& input = program->inputs[k];
        encoding::InputArrays& arrays = state->inputs[k];
        state->input_fields.push_back(input_fields);
        const auto bind = [&](detail::Binding::Role role, u32 field)
        {
            detail::Binding b;
            b.role = role;
            b.index = static_cast<u32>(k);
            b.field = field;
            b.bytes = dtype_bytes(operands[i].dtype);
            b.empty = G == 0;
            if (present(i))
                for (const u64 e : shape.operands[i].extents)
                    b.empty = b.empty || e == 0;
            state->operands.push_back(b);
            ++i;
        };
        if (input.kind == encoding::InputKind::StateWords)
        {
            if (present(i))
            {
                arrays.width = narrow(extent(i, 1), operands[i].name);
                arrays.stride = extent(i, 1);
            }
            extents[k] = arrays.width;
            bind(detail::Binding::InputWords, 0);
        }
        else if (input.list_arity() != 0)
        {
            const bool first = encoding::has_first_operand(*program, static_cast<u32>(k));
            if (const usize objects = i + (first ? 2 : 1); present(objects))
                arrays.rows = extent(objects, 1);
            extents[k] = arrays.rows;
            bind(detail::Binding::InputCount, 0);
            if (first)
                bind(detail::Binding::InputFirst, 0);
            bind(detail::Binding::InputObjects, 0);
        }
        else
        {
            const bool first = encoding::has_first_operand(*program, static_cast<u32>(k));
            if (present(i))
                arrays.items = input.fields.empty() ? k_fieldless_items : extent(i + (first ? 3 : 2), 1);
            if (input.fields.empty() && ((facts.kin_nodes >> k) & 1u))
                invalid("siblings or cousins are found among the rows of the input '" + input.name +
                        "', which has no column whose extent bounds their number: give it one");
            extents[k] = arrays.items;
            bind(detail::Binding::InputCount, 0);
            bind(detail::Binding::InputHead, 0);
            if (first)
                bind(detail::Binding::InputFirst, 0);
            state->states.resize(input_fields + input.fields.size());
            for (usize f = 0; f < input.fields.size(); ++f)
            {
                const u32 field = static_cast<u32>(f);
                encoding::LayerInput& masks = arrays.masks;
                switch (input.fields[f].type)
                {
                case encoding::FieldType::I32:
                case encoding::FieldType::Ref:
                case encoding::FieldType::Objects: bind(detail::Binding::InputField, field); break;
                case encoding::FieldType::States:
                {
                    encoding::StateColumn& s = state->states[input_fields + f];
                    if (present(i))
                    {
                        s.width = narrow(extent(i, 2), operands[i].name);
                        s.stride = extent(i, 2);
                    }
                    bind(detail::Binding::InputStates, field);
                    if (present(i))
                    {
                        s.derived_width = narrow(extent(i, 2), operands[i].name);
                        s.derived_stride = extent(i, 2);
                    }
                    bind(detail::Binding::InputStatesDerived, field);
                    break;
                }
                case encoding::FieldType::SignedMasks:
                    if (present(i))
                    {
                        masks.layers = narrow(extent(i, 1), operands[i].name);
                        masks.words = narrow(extent(i, 2), operands[i].name);
                        masks.stride = mul(extent(i, 1), extent(i, 2), operands[i].name);
                    }
                    bind(detail::Binding::InputMaskPos, field);
                    bind(detail::Binding::InputMaskNeg, field);
                    if (present(i))
                    {
                        masks.derived_words = narrow(extent(i, 2), operands[i].name);
                        masks.derived_stride = mul(extent(i, 1), extent(i, 2), operands[i].name);
                    }
                    bind(detail::Binding::InputMaskDerivedPos, field);
                    bind(detail::Binding::InputMaskDerivedNeg, field);
                    break;
                case encoding::FieldType::TaggedBinding:
                    bind(detail::Binding::InputSchema, field);
                    if (present(i))
                        arrays.binding_width = narrow(extent(i, 2), operands[i].name);
                    bind(detail::Binding::InputBinding, field);
                    break;
                }
            }
        }
        input_fields += static_cast<u32>(input.fields.size());
    }
    state->states.resize(input_fields);

    // the results: the core arrays, each collection's, the static blocks' sizes, then the size words (logical_signature
    // order)
    DeviceOutput& out = state->out;
    out.capacities = shape.capacities;
    out.zero_unused = shape.zero_unused;
    out.static_capacities = shape.statics;
    const BatchShape& c = shape.capacities;
    usize collection_results = 0;
    for (usize k = 0; k < num_collections; ++k)
        collection_results += 2 + program->collections[k].fields.size();
    const usize core_results = results.size() - 1 - (schema.shared_statics() ? 1 : 0) - collection_results;
    for (usize i = 0; i < core_results; ++i)
    {
        detail::Binding b;
        b.role = result_role(results[i].name);
        b.bytes = dtype_bytes(results[i].dtype);
        switch (b.role)
        {
        case detail::Binding::EntityRole:
        case detail::Binding::EntityRef: b.empty = c.entities == 0; break;
        case detail::Binding::RelationArgs:
        case detail::Binding::EdgeIndex:
        case detail::Binding::EdgeLabel: b.empty = c.args == 0; break;
        case detail::Binding::NodeLabel: b.empty = c.entities == 0 && c.args == 0; break;
        case detail::Binding::TargetEntity:
        case detail::Binding::TargetGroup: b.empty = c.targets == 0; break;
        case detail::Binding::HistoryEntity:
        case detail::Binding::OutHistoryDt: b.empty = c.history == 0; break;
        case detail::Binding::NumericValues: b.empty = c.numeric == 0; break;
        case detail::Binding::OutTaskIds:
        case detail::Binding::NumObjects:
        case detail::Binding::GoalComplete: b.empty = c.graphs == 0; break;
        case detail::Binding::RelationCounts: b.empty = c.graphs == 0 || schema.num_relations() == 0; break;
        case detail::Binding::StaticTaskIds: b.empty = shape.statics.instances == 0; break;
        case detail::Binding::StaticArgs: b.empty = shape.statics.args == 0; break;
        case detail::Binding::StaticRelations: b.empty = schema.static_relations().empty(); break;
        default: break;
        }
        state->results.push_back(b);
    }
    if (schema.emits_simple())
        out.arrays.edge_stride = 2 * c.args;
    u32 collection_fields = 0;
    for (usize k = 0; k < num_collections; ++k)
    {
        const encoding::SpecProgram::Collection& collection = program->collections[k];
        state->collection_fields.push_back(collection_fields);
        const auto bind = [&](detail::Binding::Role role, u32 field)
        {
            detail::Binding b;
            b.role = role;
            b.index = static_cast<u32>(k);
            b.field = field;
            b.bytes = dtype_bytes(results[state->results.size()].dtype);
            b.empty = role != detail::Binding::CollectionOffsets && shape.collections[k] == 0;
            state->results.push_back(b);
        };
        bind(detail::Binding::CollectionOffsets, 0);
        bind(detail::Binding::CollectionEntity, 0);
        for (usize f = 0; f < collection.fields.size(); ++f)
            bind(detail::Binding::CollectionField, static_cast<u32>(f));
        collection_fields += static_cast<u32>(collection.fields.size());
    }
    for (const auto role : {detail::Binding::StaticSizes, detail::Binding::Sizes})
    {
        if (role == detail::Binding::StaticSizes && !schema.shared_statics())
            continue;
        detail::Binding b;
        b.role = role;
        b.bytes = 8;
        state->results.push_back(b);
    }
    state->collection_capacities = shape.collections;

    // the 32-bit counters of a graph, which the extents bound
    // (constant literals count where the call has rows of them: any address stands for theirs)
    static constexpr i32 constant_row = 0;
    DeviceEncodeInput counted = in;
    if (counted.goal_constants.capacity != 0)
        counted.goal_constants.rows = &constant_row;
    if (counted.subgoal_constants.capacity != 0)
        counted.subgoal_constants.rows = &constant_row;
    detail::check_counters(*m_context->host(), facts, opts, counted, extents);
    // the scratch, laid out for the inputs' extents
    state->scratch_shape.graphs = G;
    std::optional<detail::CustomGraphBound> bound;
    const bool linked = program && program->has_links();
    LinkScratch links;
    if (linked)
    {
        // which of the arrays a call gives is known by their operands: any address stands for them
        static constexpr u64 given = 0;
        static constexpr i32 rows_given = 0;
        std::vector<encoding::InputArrays> arrays = state->inputs;
        std::vector<encoding::StateColumn> states = state->states;
        for (usize i = core; i < operands.size(); ++i)
        {
            const detail::Binding& b = state->operands[i];
            if (!present(i))
                continue;
            if (b.role == detail::Binding::InputCount)
                arrays[b.index].count = &rows_given;
            else if (b.role == detail::Binding::InputStates)
                states[state->input_fields[b.index] + b.field].words = &given;
            else if (b.role == detail::Binding::InputStatesDerived)
                states[state->input_fields[b.index] + b.field].derived = &given;
        }
        for (usize k = 0; k < num_inputs; ++k)
            if (std::ranges::any_of(program->inputs[k].fields, [](const encoding::SpecProgram::Field& f)
                                    { return f.type == encoding::FieldType::States; }))
                arrays[k].states = states.data() + state->input_fields[k];
        counted.inputs = arrays.data();
        counted.num_inputs = static_cast<u32>(num_inputs);
        if (const usize offsets = at(encoding::OperandRole::ActionOffsets); offsets < core && present(offsets))
            counted.actions.offsets = &rows_given;
        if (const usize derived = at(encoding::OperandRole::ActionSuccDerived); derived < core && present(derived))
            counted.after.derived = &given;
        links = detail::link_scratch(*program, facts, counted);
    }
    else if (program)
        bound = detail::custom_graph_bound(facts, extents.data());
    state->layout = detail::encoding_scratch_layout(state->scratch_shape, facts, opts.layout, schema.num_relations(),
                                                    bound ? &*bound : nullptr, links);
    if (const u64 literals = u64{in.goal_constants.capacity} + in.subgoal_constants.capacity;
        literals && !detail::constants_fit(facts.bounds, state->layout, G, literals))
        invalid("the constant literals of the rows could take the sizes past the 32-bit totals of the scratch: "
                "give fewer literals per row or fewer rows");
    if (program && !detail::custom_launch_fits(m_context->m_view.num_virtual, static_cast<u32>(schema.num_relations()),
                                               opts.layout == encoding::Layout::Relation,
                                               opts.index == encoding::IndexType::I64,
                                               detail::custom_shared_bytes(static_cast<u32>(num_inputs), input_fields,
                                                                           static_cast<u32>(num_collections),
                                                                           collection_fields, linked),
                                               detail::kernel_family(m_context->m_view, &facts.custom, linked)))
        invalid("the definition's inputs and collections, relations and predicate virtual nodes need more shared "
                "memory than a block has");
    PreparedEncode prepared;
    prepared.m_encoder = this;
    prepared.m_signature = std::move(signature);
    prepared.m_shape = shape;
    prepared.m_generation = m_context->generation();
    prepared.m_scratch_bytes = detail::required_bytes(
        state->layout, in.derived_stride == 0 || (schema.reads_previous() && in.previous_derived_stride == 0));
    prepared.m_addresses = linked    ? detail::link_block_words(*program)
                           : program ? detail::custom_addresses(*program)
                                     : 0;
    prepared.m_state = std::move(state);
    return prepared;
}

void PreparedEncode::encode(const EncodingAcquisition& context, cudaStream_t stream, void* scratch, u64 bytes,
                            std::span<const void* const> operands, std::span<void* const> results,
                            const i64* live) const
{
    const detail::PreparedState& s = *m_state;
    if (context.number != m_generation)
        invalid("the acquisition holds generation " + std::to_string(context.number) +
                " of the context, the encode is prepared on generation " + std::to_string(m_generation));
    if (operands.size() != s.operands.size() || results.size() != s.results.size())
        invalid("the call gives " + std::to_string(operands.size()) + " operands and " +
                std::to_string(results.size()) + " results, the signature has " + std::to_string(s.operands.size()) +
                " and " + std::to_string(s.results.size()));
    if (bytes < m_scratch_bytes)
        invalid("the scratch has " + std::to_string(bytes) + " bytes, the prepared encode needs " +
                std::to_string(m_scratch_bytes));
    DeviceEncodeInput in = s.in;
    DeviceOutput out = s.out;
    std::array<encoding::InputArrays, detail::k_custom_inputs> inputs{};
    std::array<const i32*, detail::LinkBlock::k_words> input_fields{};
    std::vector<encoding::StateColumn> states = s.states;
    std::array<encoding::CollectionBuffers, detail::k_custom_collections> collections{};
    std::array<i32*, detail::LinkBlock::k_words> collection_fields{};
    for (usize k = 0; k < s.inputs.size(); ++k)
    {
        inputs[k] = s.inputs[k];
        // the columns of rows; a list of objects has its one in `objects`
        const encoding::SpecProgram::Input& input = m_encoder->schema().spec()->inputs[k];
        if (!input.fields.empty() && input.list_arity() == 0)
        {
            inputs[k].fields = input_fields.data() + s.input_fields[k];
            if (std::ranges::any_of(input.fields, [](const encoding::SpecProgram::Field& f)
                                    { return f.type == encoding::FieldType::States; }))
                inputs[k].states = states.data() + s.input_fields[k];
        }
    }
    for (usize k = 0; k < s.collection_capacities.size(); ++k)
        collections[k].fields = collection_fields.data() + s.collection_fields[k];
    if (!s.inputs.empty())
    {
        in.inputs = inputs.data();
        in.num_inputs = static_cast<u32>(s.inputs.size());
    }
    if (!s.collection_capacities.empty())
    {
        out.arrays.collections = collections.data();
        out.collection_capacities = s.collection_capacities.data();
    }
    const auto check = [](const detail::Binding& b, const void* address, const std::string& name)
    {
        if (!address && !b.empty)
            invalid("the array '" + name + "' is null");
        if (reinterpret_cast<std::uintptr_t>(address) % b.bytes)
            invalid("the array '" + name + "' is not aligned to its " + std::to_string(b.bytes) + "-byte elements");
    };
    for (usize i = 0; i < operands.size(); ++i)
    {
        const detail::Binding& b = s.operands[i];
        const void* a = operands[i];
        if (!m_shape.operands[i].present)
        {
            if (a)
                invalid("the operand '" + m_signature->operands[i].name + "' is absent in the prepared shape");
            continue;
        }
        check(b, a, m_signature->operands[i].name);
        const auto* words = static_cast<const u64*>(a);
        const auto* ints = static_cast<const i32*>(a);
        switch (b.role)
        {
        case detail::Binding::States: in.states = words; break;
        case detail::Binding::TaskIds: in.task_ids = ints; break;
        case detail::Binding::Derived: in.derived = words; break;
        case detail::Binding::Previous: in.previous = words; break;
        case detail::Binding::PreviousDerived: in.previous_derived = words; break;
        case detail::Binding::GoalConstants: in.goal_constants.rows = ints; break;
        case detail::Binding::SubgoalConstants: in.subgoal_constants.rows = ints; break;
        case detail::Binding::GoalPos: in.goal_pos = words; break;
        case detail::Binding::GoalNeg: in.goal_neg = words; break;
        case detail::Binding::GoalDerivedPos: in.goal_derived_pos = words; break;
        case detail::Binding::GoalDerivedNeg: in.goal_derived_neg = words; break;
        case detail::Binding::SubgoalPos: in.subgoals.pos = words; break;
        case detail::Binding::SubgoalNeg: in.subgoals.neg = words; break;
        case detail::Binding::SubgoalDerivedPos: in.subgoals.derived_pos = words; break;
        case detail::Binding::SubgoalDerivedNeg: in.subgoals.derived_neg = words; break;
        case detail::Binding::HistoryPos: in.history.masks.pos = words; break;
        case detail::Binding::HistoryNeg: in.history.masks.neg = words; break;
        case detail::Binding::HistoryDt: in.history.dt = ints; break;
        case detail::Binding::HistoryCount: in.history.count = ints; break;
        case detail::Binding::HistoryDerivedPos: in.history.masks.derived_pos = words; break;
        case detail::Binding::HistoryDerivedNeg: in.history.masks.derived_neg = words; break;
        case detail::Binding::HistoryActionSchema: in.history.action_schema = ints; break;
        case detail::Binding::HistoryActionBinding: in.history.action_binding = ints; break;
        case detail::Binding::ActionOffsets: in.actions.offsets = ints; break;
        case detail::Binding::ActionSchema: in.actions.schema = ints; break;
        case detail::Binding::ActionBinding: in.actions.binding = ints; break;
        case detail::Binding::ActionParent: in.actions.parent = ints; break;
        case detail::Binding::ActionIndex: in.actions.index = ints; break;
        case detail::Binding::ActionStatus: in.actions.status = static_cast<const u32*>(a); break;
        case detail::Binding::ActionSucc: in.after.succ = words; break;
        case detail::Binding::ActionSuccDerived: in.after.derived = words; break;
        case detail::Binding::InputWords: inputs[b.index].words = words; break;
        case detail::Binding::InputCount: inputs[b.index].count = ints; break;
        case detail::Binding::InputObjects: inputs[b.index].objects = ints; break;
        case detail::Binding::InputHead: inputs[b.index].head = ints; break;
        case detail::Binding::InputFirst: inputs[b.index].first = ints; break;
        case detail::Binding::InputStates: states[s.input_fields[b.index] + b.field].words = words; break;
        case detail::Binding::InputStatesDerived: states[s.input_fields[b.index] + b.field].derived = words; break;
        case detail::Binding::InputField: input_fields[s.input_fields[b.index] + b.field] = ints; break;
        case detail::Binding::InputMaskPos: inputs[b.index].masks.pos = words; break;
        case detail::Binding::InputMaskNeg: inputs[b.index].masks.neg = words; break;
        case detail::Binding::InputMaskDerivedPos: inputs[b.index].masks.derived_pos = words; break;
        case detail::Binding::InputMaskDerivedNeg: inputs[b.index].masks.derived_neg = words; break;
        case detail::Binding::InputSchema: inputs[b.index].schema = ints; break;
        case detail::Binding::InputBinding: inputs[b.index].binding = ints; break;
        default: break;
        }
    }
    for (usize i = 0; i < results.size(); ++i)
    {
        const detail::Binding& b = s.results[i];
        void* a = results[i];
        check(b, a, m_signature->results[i].name);
        encoding::FlatBuffers& o = out.arrays;
        switch (b.role)
        {
        case detail::Binding::OutTaskIds: o.task_ids = static_cast<i32*>(a); break;
        case detail::Binding::NumObjects: o.num_objects = a; break;
        case detail::Binding::EntityOffsets: o.entity_offsets = a; break;
        case detail::Binding::EntityRole: o.entity_role = static_cast<u8*>(a); break;
        case detail::Binding::EntityRef: o.entity_ref = a; break;
        case detail::Binding::RelationCounts: o.relation_counts = a; break;
        case detail::Binding::RelationOffsets: o.relation_offsets = a; break;
        case detail::Binding::RelationArgOffsets: o.relation_arg_offsets = a; break;
        case detail::Binding::RelationArgs: o.relation_args = a; break;
        case detail::Binding::GoalComplete: o.goal_complete = static_cast<u8*>(a); break;
        case detail::Binding::TargetOffsets: o.target_offsets = a; break;
        case detail::Binding::TargetEntity: o.target_entity = a; break;
        case detail::Binding::TargetGroup: o.target_group = static_cast<u8*>(a); break;
        case detail::Binding::HistoryOffsets: o.history_offsets = a; break;
        case detail::Binding::HistoryEntity: o.history_entity = a; break;
        case detail::Binding::OutHistoryDt: o.history_dt = static_cast<i32*>(a); break;
        case detail::Binding::NodeOffsets: o.node_offsets = a; break;
        case detail::Binding::NodeLabel: o.node_label = static_cast<i32*>(a); break;
        case detail::Binding::EdgeOffsets: o.edge_offsets = a; break;
        case detail::Binding::EdgeIndex: o.edge_index = a; break;
        case detail::Binding::EdgeLabel: o.edge_label = static_cast<i32*>(a); break;
        case detail::Binding::NumericValues: o.numeric_values = a; break;
        case detail::Binding::StaticTaskIds: o.static_task_ids = static_cast<i32*>(a); break;
        case detail::Binding::StaticOffsets: o.static_offsets = a; break;
        case detail::Binding::StaticArgOffsets: o.static_arg_offsets = a; break;
        case detail::Binding::StaticArgs: o.static_args = a; break;
        case detail::Binding::StaticRelations: o.static_relations = a; break;
        case detail::Binding::CollectionOffsets: collections[b.index].offsets = a; break;
        case detail::Binding::CollectionEntity: collections[b.index].entity = a; break;
        case detail::Binding::CollectionField:
            collection_fields[s.collection_fields[b.index] + b.field] = static_cast<i32*>(a);
            break;
        case detail::Binding::StaticSizes: out.static_sizes = static_cast<encoding::StaticSizes*>(a); break;
        case detail::Binding::Sizes: out.sizes = static_cast<encoding::FlatSizes*>(a); break;
        default: break;
        }
    }
    if (live)
    {
        if (reinterpret_cast<std::uintptr_t>(live) % alignof(i64))
            invalid("the live rows are not aligned to their 8-byte word");
        in.graphs_device = live;
    }
    m_encoder->run(DeviceEncoder::Phase::Whole, {context, scratch, bytes, s.scratch_shape, s.layout, stream, true},
                   in, out, {});
}
}  // namespace mymyr::cuda
