// Prepared encodes (PreparedEncode): the operands and results of a schema's logical signature bound once to the fields
// of DeviceEncodeInput and DeviceOutput, the shape checked and the scratch laid out when it is prepared, so that a call
// places the addresses and enqueues the launches of DeviceEncoder::encode.

#include "mymyr/cuda/encoding.hpp"

#include "encoding_kernels.hpp"
#include "encoding_rows.hpp"
#include "encoding_scratch.hpp"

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
        InputWords,
        InputCount,
        InputObjects,
        InputHead,
        InputField,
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
    std::vector<u32> input_fields;       // the first field address of each input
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

detail::Binding::Role operand_role(const std::string& name)
{
    using B = detail::Binding;
    static const std::map<std::string, B::Role> roles = {
        {"states", B::States},
        {"task_ids", B::TaskIds},
        {"derived", B::Derived},
        {"goal_pos", B::GoalPos},
        {"goal_neg", B::GoalNeg},
        {"goal_derived_pos", B::GoalDerivedPos},
        {"goal_derived_neg", B::GoalDerivedNeg},
        {"subgoal_pos", B::SubgoalPos},
        {"subgoal_neg", B::SubgoalNeg},
        {"subgoal_derived_pos", B::SubgoalDerivedPos},
        {"subgoal_derived_neg", B::SubgoalDerivedNeg},
        {"history_pos", B::HistoryPos},
        {"history_neg", B::HistoryNeg},
        {"history_dt", B::HistoryDt},
        {"history_count", B::HistoryCount},
        {"history_derived_pos", B::HistoryDerivedPos},
        {"history_derived_neg", B::HistoryDerivedNeg},
        {"history_action_schema", B::HistoryActionSchema},
        {"history_action_binding", B::HistoryActionBinding},
        {"action_offsets", B::ActionOffsets},
        {"action_schema", B::ActionSchema},
        {"action_binding", B::ActionBinding},
        {"action_parent", B::ActionParent},
        {"action_index", B::ActionIndex},
        {"action_status", B::ActionStatus},
    };
    const auto it = roles.find(name);
    if (it == roles.end())
        invalid("the signature operand '" + name + "' has no device binding");
    return it->second;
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
    const auto at = [&](const std::string& name) -> usize
    {
        for (usize i = 0; i < operands.size(); ++i)
            if (operands[i].name == name)
                return i;
        return operands.size();
    };
    for (usize i = 0; i < operands.size(); ++i)
    {
        const std::string& name = operands[i].name;
        const std::string neg = encoding::negative_mask_operand(name);
        if (neg.empty())
            continue;
        const usize j = at(neg);
        if (j < operands.size() &&
            (present(i) != present(j) || shape.operands[i].extents != shape.operands[j].extents))
            invalid("the operands '" + name + "' and '" + operands[j].name + "' differ in presence or extents");
    }

    // the core operands, then each input's (logical_signature order)
    usize custom_operands = 0;
    for (usize k = 0; k < num_inputs; ++k)
        custom_operands += encoding::input_operand_count(program->inputs[k]);
    const usize core = operands.size() - custom_operands;
    DeviceEncodeInput& in = state->in;
    in.graphs = G;
    in.numeric_words = facts.bounds.numeric_words;
    for (usize i = 0; i < core; ++i)
    {
        detail::Binding b;
        b.role = operand_role(operands[i].name);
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
    if (opts.include_actions)
    {
        const bool rows = present(at("action_offsets"));
        if (present(at("action_schema")) != rows || present(at("action_binding")) != rows)
            invalid("the expansion rows are given with their offsets, schema and binding together");
        for (const char* name : {"action_parent", "action_index", "action_status"})
            if (present(at(name)) && !rows)
                invalid("the operand '" + std::string(name) + "' is given without the expansion rows");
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
        const usize first = i;
        // the arrays of an input are given together; a sequence's ring head and derived masks may be left out
        for (usize j = first; j < first + encoding::input_operand_count(input); ++j)
            if (present(j) != present(first) && !(input.kind == encoding::InputKind::Sequence && j == first + 1) &&
                !(encoding::is_derived_mask_operand(operands[j].name) && present(first)))
                invalid("the operands of the input '" + input.name + "' are given in part");
        if (input.kind == encoding::InputKind::Sequence && present(first + 1) && !present(first))
            invalid("the ring head of the input '" + input.name + "' is given without its count");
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
        switch (input.kind)
        {
        case encoding::InputKind::StateWords:
            if (present(i))
            {
                arrays.width = narrow(extent(i, 1), operands[i].name);
                arrays.stride = extent(i, 1);
            }
            extents[k] = arrays.width;
            bind(detail::Binding::InputWords, 0);
            break;
        case encoding::InputKind::ObjectRows:
            if (present(i + 1))
                arrays.rows = extent(i + 1, 1);
            extents[k] = arrays.rows;
            bind(detail::Binding::InputCount, 0);
            bind(detail::Binding::InputObjects, 0);
            break;
        case encoding::InputKind::Sequence:
            if (present(i))
                arrays.items = input.fields.empty() ? k_fieldless_items : extent(i + 2, 1);
            extents[k] = arrays.items;
            bind(detail::Binding::InputCount, 0);
            bind(detail::Binding::InputHead, 0);
            for (usize f = 0; f < input.fields.size(); ++f)
            {
                const u32 field = static_cast<u32>(f);
                encoding::LayerInput& masks = arrays.masks;
                switch (input.fields[f].type)
                {
                case encoding::FieldType::I32: bind(detail::Binding::InputField, field); break;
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
            input_fields += static_cast<u32>(input.fields.size());
            break;
        }
    }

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
    detail::check_counters(*m_context->host(), facts, opts, in, extents);
    // the scratch, laid out for the inputs' extents
    state->scratch_shape.graphs = G;
    std::optional<detail::CustomGraphBound> bound;
    if (program)
        bound = detail::custom_graph_bound(facts, extents.data());
    state->layout = detail::encoding_scratch_layout(state->scratch_shape, facts, opts.layout, schema.num_relations(),
                                                    bound ? &*bound : nullptr);
    if (program && !detail::custom_launch_fits(m_context->m_view.num_virtual, static_cast<u32>(schema.num_relations()),
                                               opts.layout == encoding::Layout::Relation,
                                               opts.index == encoding::IndexType::I64,
                                               detail::custom_shared_bytes(static_cast<u32>(num_inputs), input_fields,
                                                                           static_cast<u32>(num_collections),
                                                                           collection_fields)))
        invalid("the definition's inputs and collections, relations and predicate virtual nodes need more shared "
                "memory than a block has");
    PreparedEncode prepared;
    prepared.m_encoder = this;
    prepared.m_signature = std::move(signature);
    prepared.m_shape = shape;
    prepared.m_generation = m_context->generation();
    prepared.m_scratch_bytes = detail::required_bytes(state->layout, in.derived_stride == 0);
    prepared.m_addresses = program ? detail::custom_addresses(*program) : 0;
    prepared.m_state = std::move(state);
    return prepared;
}

void PreparedEncode::encode(const EncodingAcquisition& context, cudaStream_t stream, void* scratch, u64 bytes,
                            std::span<const void* const> operands, std::span<void* const> results,
                            const u64* live) const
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
    std::array<const i32*, detail::k_custom_addresses> input_fields{};
    std::array<encoding::CollectionBuffers, detail::k_custom_collections> collections{};
    std::array<i32*, detail::k_custom_addresses> collection_fields{};
    for (usize k = 0; k < s.inputs.size(); ++k)
    {
        inputs[k] = s.inputs[k];
        // a sequence's fields (the other kinds have none)
        if (!m_encoder->schema().spec()->inputs[k].fields.empty())
            inputs[k].fields = input_fields.data() + s.input_fields[k];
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
        case detail::Binding::InputWords: inputs[b.index].words = words; break;
        case detail::Binding::InputCount: inputs[b.index].count = ints; break;
        case detail::Binding::InputObjects: inputs[b.index].objects = ints; break;
        case detail::Binding::InputHead: inputs[b.index].head = ints; break;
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
        if (reinterpret_cast<std::uintptr_t>(live) % alignof(u64))
            invalid("the live rows are not aligned to their 8-byte word");
        in.graphs_device = live;
    }
    m_encoder->run(DeviceEncoder::Phase::Whole, {context, scratch, bytes, s.scratch_shape, s.layout, stream, true},
                   in, out, {});
}
}  // namespace mymyr::cuda
