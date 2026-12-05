#include "mymyr/encoding/call.hpp"

#include <algorithm>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace mymyr::encoding
{
namespace
{
[[noreturn]] void invalid(const std::string& why) { throw std::invalid_argument("mymyr: encoding: " + why); }

bool ends_with(const std::string& s, std::string_view suffix)
{
    return s.size() >= suffix.size() && s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0;
}

/// The items of a present sequence without fields: no operand has its extent, any count of an int32 is in range.
constexpr u64 k_fieldless_items = 0x7fffffffu;

u64 element_bytes(const std::string& dtype)
{
    if (dtype == "uint64" || dtype == "int64" || dtype == "float64")
        return 8;
    if (dtype == "int32" || dtype == "uint32" || dtype == "float32")
        return 4;
    return 1;
}

u64 product(const std::vector<u64>& extents)
{
    u64 n = 1;
    for (const u64 e : extents)
        n *= e;
    return n;
}

/// A byte that a present result without entries can point at: the encoder writes nothing there.
alignas(64) std::byte g_empty[64];
}  // namespace

CallSignature call_signature(const EncodingSchema& schema, std::span<const u8> present, const CallForm& form)
{
    if (schema.has_horizon())
        invalid("a horizon schema has no call signature: encode it with the torch op encode_flat");
    if (schema.has_numeric())
        invalid("a schema with numeric relations has no call signature: encode it with encode_flat");
    if (schema.emits_simple())
        invalid("the Simple graph has no call signature: encode it with encode_flat");
    if (schema.shared_statics())
        invalid("shared static blocks have no call signature: encode them with encode_flat");
    CallSignature s;
    s.logical = logical_signature(schema);
    s.form = form;
    const std::vector<SignatureArray>& operands = s.logical.operands;
    if (present.size() != operands.size())
        invalid("the presence bitmap has " + std::to_string(present.size()) + " entries, the signature " +
                std::to_string(operands.size()) + " operands");
    const auto at = [&](std::string_view name) -> usize
    {
        for (usize i = 0; i < operands.size(); ++i)
            if (operands[i].name == name)
                return i;
        return operands.size();
    };
    const auto given = [&](usize i) { return i < operands.size() && present[i] != 0; };
    for (usize i = 0; i < operands.size(); ++i)
    {
        if (!present[i] && !operands[i].optional)
            invalid("the operand '" + operands[i].name + "' is required");
        // a pair of masks is given together
        if (const std::string neg = negative_mask_operand(operands[i].name); !neg.empty())
        {
            const usize j = at(neg);
            if (j < operands.size() && given(i) != given(j))
                invalid("the operands '" + operands[i].name + "' and '" + operands[j].name + "' are given together");
        }
    }
    if (schema.options().include_actions)
    {
        const bool rows = given(at("action_offsets"));
        if (given(at("action_schema")) != rows || given(at("action_binding")) != rows)
            invalid("the expansion rows are given with their offsets, schema and binding together");
        for (const char* name : {"action_parent", "action_index", "action_status"})
            if (given(at(name)) && !rows)
                invalid("the operand '" + std::string(name) + "' is given without the expansion rows");
    }
    if (schema.custom())
    {
        usize first = operands.size();
        for (const SpecProgram::Input& input : schema.spec()->inputs)
            first -= input_operand_count(input);
        for (const SpecProgram::Input& input : schema.spec()->inputs)
        {
            // but for the ring head and the derived masks
            for (usize j = first; j < first + input_operand_count(input); ++j)
                if (given(j) != given(first) && !(input.kind == InputKind::Sequence && j == first + 1) &&
                    !(is_derived_mask_operand(operands[j].name) && given(first)))
                    invalid("the operands of the input '" + input.name + "' are given together");
            if (input.kind == InputKind::Sequence && given(first + 1) && !given(first))
                invalid("the ring head of the input '" + input.name + "' is given without its count");
            first += input_operand_count(input);
        }
    }
    for (usize i = 0; i < operands.size(); ++i)
    {
        if (!present[i])
            continue;
        SignatureArray a = operands[i];
        const bool words = a.dtype == "uint64";
        if (words && form.words == WordForm::Halves)
        {
            a.dtype = "uint32";
            a.extents.back() = "2*" + a.extents.back();
        }
        s.passed.push_back(static_cast<u32>(i));
        s.operands.push_back(std::move(a));
        s.words.push_back(words ? 1 : 0);
    }
    if (form.live)
    {
        s.passed.push_back(~u32{0});
        s.operands.push_back(form.sizes == WordForm::Halves || form.words == WordForm::Halves
                                 ? SignatureArray{"live", "uint32", {"2"}, 0, true}
                                 : SignatureArray{"live", "uint64", {"1"}, 0, true});
        s.words.push_back(0);
    }
    s.results = s.logical.results;
    for (SignatureArray& r : s.results)
        if (r.name == "sizes" && form.sizes == WordForm::Halves)
        {
            r.dtype = "uint32";
            r.extents.push_back("2");
        }
    if (form.scratch)
        s.results.push_back({"scratch", "uint8", {"Z"}, 0, false});
    return s;
}

CallExtents::CallExtents(const CallSignature& signature, const EncodingSchema& schema, const CallShape& shape)
    : m_signature(&signature), m_shape(&shape)
{
    const std::vector<SignatureArray>& passed = signature.operands;
    if (shape.extents.size() != passed.size())
        invalid("the call gives the extents of " + std::to_string(shape.extents.size()) + " operands, the variant has " +
                std::to_string(passed.size()));
    const usize collections = schema.custom() ? schema.spec()->collections.size() : 0;
    if (shape.collections.size() != collections)
        invalid("the call gives " + std::to_string(shape.collections.size()) + " collection capacities, the definition has " +
                std::to_string(collections) + " collections");
    if (passed.empty() || passed.front().name != "states" || shape.extents.front().size() != 2)
        invalid("the states must be the first operand, of rank 2");
    m_graphs = shape.extents.front()[0];
    auto set = [&](const std::string& symbol, u64 value, const std::string& name)
    {
        for (const auto& [s, v] : m_symbols)
            if (s == symbol)
            {
                if (v != value)
                    invalid("the operand '" + name + "' has extent " + std::to_string(value) + " along " + symbol +
                            ", which is " + std::to_string(v));
                return;
            }
        m_symbols.emplace_back(symbol, value);
    };
    for (usize i = 0; i < passed.size(); ++i)
    {
        const SignatureArray& a = passed[i];
        const std::vector<u64>& e = shape.extents[i];
        if (e.size() != a.extents.size())
            invalid("the operand '" + a.name + "' has rank " + std::to_string(e.size()) + ", its signature " +
                    std::to_string(a.extents.size()));
        const std::vector<u64> l = logical(i);
        const std::vector<std::string>& symbols =
            signature.passed[i] == ~u32{0} ? a.extents : signature.logical.operands[signature.passed[i]].extents;
        for (usize axis = 0; axis < symbols.size(); ++axis)
        {
            const std::string& symbol = symbols[axis];
            u64 want = l[axis];
            if (symbol == "G")
                want = m_graphs;
            else if (symbol == "G+1")
                want = m_graphs + 1;
            else if (symbol.find_first_not_of("0123456789") == std::string::npos)
                want = std::stoull(symbol);
            else if (symbol != "W" && symbol != "D")  // a mask may be wider than another
                set(symbol, l[axis], a.name);
            if (l[axis] != want)
                invalid("the operand '" + a.name + "' has extent " + std::to_string(l[axis]) + " along " + symbol +
                        ", which is " + std::to_string(want));
        }
    }
    for (usize i = 0; i < passed.size(); ++i)
        if (const std::string neg = negative_mask_operand(passed[i].name); !neg.empty())
            for (usize j = 0; j < passed.size(); ++j)
                if (passed[j].name == neg && shape.extents[j] != shape.extents[i])
                    invalid("the operands '" + passed[i].name + "' and '" + neg + "' have different extents");
    const BatchShape& c = shape.capacities;
    m_symbols.emplace_back("R", schema.num_relations());
    m_symbols.emplace_back("E", c.entities);
    m_symbols.emplace_back("A", c.args);
    m_symbols.emplace_back("T", c.targets);
    m_symbols.emplace_back("S", c.history);
    m_symbols.emplace_back("Z", 0);
    for (usize k = 0; k < collections; ++k)
        m_symbols.emplace_back("C[" + schema.spec()->collections[k].name + "]", shape.collections[k]);
}

std::vector<u64> CallExtents::logical(usize i) const
{
    std::vector<u64> e = m_shape->extents[i];
    if (m_signature->words[i] && m_signature->form.words == WordForm::Halves && !e.empty())
    {
        if (e.back() % 2)
            invalid("the operand '" + m_signature->operands[i].name + "' has an odd number of uint32 halves");
        e.back() /= 2;
    }
    return e;
}

u64 CallExtents::eval(const std::string& extent) const
{
    u64 sum = 0;
    usize start = 0;
    while (start <= extent.size())
    {
        const usize plus = std::min(extent.find('+', start), extent.size());
        const std::string term = extent.substr(start, plus - start);
        u64 value = 1;
        usize f = 0;
        while (f <= term.size())
        {
            const usize star = std::min(term.find('*', f), term.size());
            const std::string factor = term.substr(f, star - f);
            u64 v = 0;
            if (factor == "G")
                v = m_graphs;
            else if (!factor.empty() && factor.find_first_not_of("0123456789") == std::string::npos)
                v = std::stoull(factor);
            else
            {
                const auto it = std::ranges::find_if(m_symbols, [&](const auto& s) { return s.first == factor; });
                if (it == m_symbols.end())
                    invalid("the extent '" + extent + "' names '" + factor + "', which the call does not give");
                v = it->second;
            }
            if (v && value > std::numeric_limits<u64>::max() / v)
                invalid("the extent '" + extent + "' exceeds 64 bits");
            value *= v;
            f = star + 1;
        }
        if (sum > std::numeric_limits<u64>::max() - value)
            invalid("the extent '" + extent + "' exceeds 64 bits");
        sum += value;
        start = plus + 1;
    }
    return sum;
}

std::vector<std::vector<u64>> CallExtents::results() const
{
    std::vector<std::vector<u64>> out;
    for (const SignatureArray& r : m_signature->results)
    {
        std::vector<u64> e;
        for (const std::string& s : r.extents)
            e.push_back(eval(s));
        out.push_back(std::move(e));
    }
    return out;
}

namespace
{
/// Graph g of `in` as a batch of one row (`fields` holds the field arrays of its sequence inputs).
EncodeInput row_input(const EncodeInput& in, const SpecProgram* program, u64 g, std::vector<InputArrays>& inputs,
                      std::vector<std::vector<const i32*>>& fields)
{
    EncodeInput r = in;
    r.states.data = in.states.row(g);
    r.states.rows = 1;
    if (in.task_ids)
        r.task_ids = in.task_ids + g;
    if (in.derived)
        r.derived = in.derived + g * in.derived_stride;
    if (in.goal_pos)
    {
        r.goal_pos = in.goal_pos + g * in.goal_stride;
        r.goal_neg = in.goal_neg + g * in.goal_stride;
    }
    if (in.goal_derived_pos)
    {
        r.goal_derived_pos = in.goal_derived_pos + g * in.goal_derived_stride;
        r.goal_derived_neg = in.goal_derived_neg + g * in.goal_derived_stride;
    }
    if (in.goal_constants.rows)
        r.goal_constants.rows = in.goal_constants.rows + g * in.goal_constants.stride;
    if (in.subgoal_constants.rows)
        r.subgoal_constants.rows = in.subgoal_constants.rows + g * in.subgoal_constants.stride;
    auto layers = [g](LayerInput& l)
    {
        if (l.pos)
        {
            l.pos += g * l.stride;
            l.neg += g * l.stride;
        }
        if (l.derived_pos)
        {
            l.derived_pos += g * l.derived_stride;
            l.derived_neg += g * l.derived_stride;
        }
    };
    layers(r.subgoals);
    layers(r.history.masks);
    const u64 steps = in.history.masks.layers;
    if (in.history.dt)
        r.history.dt = in.history.dt + g * steps;
    if (in.history.count)
        r.history.count = in.history.count + g;
    if (in.history.action_schema)
        r.history.action_schema = in.history.action_schema + g * steps;
    if (in.history.action_binding)
        r.history.action_binding = in.history.action_binding + g * steps * in.history.action_width;
    inputs.assign(in.inputs, in.inputs + in.num_inputs);
    fields.assign(in.num_inputs, {});
    for (u32 k = 0; k < in.num_inputs; ++k)
    {
        InputArrays& a = inputs[k];
        if (a.words)
            a.words += g * a.stride;
        if (a.count)
            a.count += g;
        if (a.objects)
            a.objects += g * a.rows * program->inputs[k].arity;
        if (a.head)
            a.head += g;
        if (a.masks.pos)
        {
            a.masks.pos += g * a.masks.stride;
            a.masks.neg += g * a.masks.stride;
        }
        if (a.masks.derived_pos)
        {
            a.masks.derived_pos += g * a.masks.derived_stride;
            a.masks.derived_neg += g * a.masks.derived_stride;
        }
        if (a.schema)
            a.schema += g * a.items;
        if (a.binding)
            a.binding += g * a.items * a.binding_width;
        if (a.fields)
        {
            for (usize f = 0; f < program->inputs[k].fields.size(); ++f)
                fields[k].push_back(a.fields[f] ? a.fields[f] + g * a.items : nullptr);
            a.fields = fields[k].data();
        }
    }
    r.inputs = in.num_inputs ? inputs.data() : nullptr;
    return r;
}
}  // namespace

FlatSizes invalid_batch_sizes(const FlatEncoder& encoder, const EncodeInput& in, const BatchShape& capacities,
                              std::span<const u64> collection_capacities, ThreadPool& pool, EncodeScratch& scratch,
                              ExtraSizes* extra)
{
    const EncodingSchema& schema = encoder.schema();
    const SpecProgram* program = schema.custom() ? schema.spec().get() : nullptr;
    FlatSizes total;
    std::vector<u64> collections(collection_capacities.size(), 0);
    std::vector<InputArrays> inputs;
    std::vector<std::vector<const i32*>> fields;
    for (u64 g = 0; g < in.states.rows; ++g)
    {
        const EncodeInput row = row_input(in, program, g, inputs, fields);
        ExtraSizes e;
        FlatSizes s;
        try
        {
            s = encoder.count(row, pool, scratch, &e);
        }
        catch (const std::invalid_argument&)
        {
            continue;  // an invalid row: an empty graph
        }
        total.entities += s.entities;
        total.tuples += s.tuples;
        total.args += s.args;
        total.targets += s.targets;
        total.history += s.history;
        for (usize k = 0; k < collections.size() && k < e.collections.size(); ++k)
            collections[k] += e.collections[k];
    }
    total.overflow = k_overflow_input;
    const u64 limit = schema.options().index == IndexType::I64 ? u64{0x7fffffffffffffffull} : u64{0x7fffffffu};
    if (total.entities > capacities.entities || total.args > capacities.args || total.targets > capacities.targets ||
        total.history > capacities.history)
        total.overflow |= k_overflow_capacity;
    for (usize k = 0; k < collections.size(); ++k)
        if (collections[k] > collection_capacities[k])
            total.overflow |= k_overflow_capacity;
    if (total.entities > limit || total.tuples > limit || total.args > limit || total.targets > limit ||
        total.history > limit)
        total.overflow |= k_overflow_index;
    if (extra)
        extra->collections = std::move(collections);
    return total;
}

HostCall::HostCall(std::shared_ptr<const FlatEncoder> encoder, CallSignature signature, CallShape shape)
    : m_encoder(std::move(encoder)), m_signature(std::move(signature)), m_shape(std::move(shape))
{
    const EncodingSchema& schema = m_encoder->schema();
    const CallExtents extents(m_signature, schema, m_shape);
    m_graphs = extents.graphs();
    m_results = extents.results();
    for (usize i = 0; i < m_signature.operands.size(); ++i)
    {
        const SignatureArray& a = m_signature.operands[i];
        if (a.name.starts_with("action_"))
            invalid("the host call does not take expansion rows: encode them with FlatRelationEncoder.encode");
        m_logical.push_back(extents.logical(i));
    }
    for (usize i = 0; i < m_signature.operands.size(); ++i)
    {
        const std::string& name = m_signature.operands[i].name;
        const std::vector<u64>& e = m_logical[i];
        if (name == "states" && e[1] < m_encoder->table().numeric_words())
            invalid("the states have " + std::to_string(e[1]) + " words, fewer than the " +
                    std::to_string(m_encoder->table().numeric_words()) + " numeric words of the table");
        if (name == "history_action_binding" && e[2] > std::numeric_limits<u32>::max())
            invalid("the history action bindings are wider than 32 bits count");
    }
}

void HostCall::encode(std::span<const void* const> operands, std::span<void* const> results, ThreadPool& pool,
                      EncodeScratch& scratch) const
{
    const CallSignature& s = m_signature;
    if (operands.size() != s.operands.size() || results.size() != s.results.size())
        invalid("the call gives " + std::to_string(operands.size()) + " operands and " +
                std::to_string(results.size()) + " results, the variant has " + std::to_string(s.operands.size()) +
                " and " + std::to_string(s.results.size()));
    const EncodingSchema& schema = m_encoder->schema();
    const SpecProgram* program = schema.custom() ? schema.spec().get() : nullptr;
    const usize num_inputs = program ? program->inputs.size() : 0;
    const usize num_collections = program ? program->collections.size() : 0;
    const u64 G = m_graphs;
    u64 graphs = G;

    // the operands, by their logical name
    EncodeInput in;
    std::vector<InputArrays> inputs(num_inputs);
    std::vector<std::vector<const i32*>> input_fields(num_inputs);
    for (usize k = 0; k < num_inputs; ++k)
        input_fields[k].assign(program->inputs[k].fields.size(), nullptr);
    const auto input_of = [&](const std::string& name) -> usize
    {
        const std::string base = name.substr(0, name.find('.'));
        for (usize k = 0; k < num_inputs; ++k)
            if (program->inputs[k].name == base)
                return k;
        invalid("the operand '" + name + "' names no input of the definition");
    };
    for (usize i = 0; i < operands.size(); ++i)
    {
        const SignatureArray& a = s.operands[i];
        const std::vector<u64>& e = m_logical[i];
        const void* p = operands[i];
        if (!p && product(m_shape.extents[i]) != 0)
            invalid("the operand '" + a.name + "' is null");
        // words are read as u64, whatever their form
        if (reinterpret_cast<std::uintptr_t>(p) % (s.words[i] ? 8 : element_bytes(a.dtype)))
            invalid("the operand '" + a.name + "' is not aligned to its elements");
        const auto* words = static_cast<const u64*>(p);
        const auto* ints = static_cast<const i32*>(p);
        const std::string& n = a.name;
        if (n == "live")
        {
            graphs = std::min(G, *static_cast<const u64*>(p));
            continue;
        }
        if (n == "states")
        {
            const u32 numeric = m_encoder->table().numeric_words();
            in.states = rl::StateBatchView{words, G, static_cast<u32>(e[1] - numeric), e[1], numeric};
        }
        else if (n == "task_ids")
            in.task_ids = ints;
        else if (n == "derived")
        {
            in.derived = words;
            in.derived_stride = e[1];
        }
        else if (n == "goal_pos" || n == "goal_neg")
        {
            (n == "goal_pos" ? in.goal_pos : in.goal_neg) = words;
            in.goal_stride = e[1];
            in.goal_words = static_cast<u32>(e[1]);
        }
        else if (n == "goal_derived_pos" || n == "goal_derived_neg")
        {
            (n == "goal_derived_pos" ? in.goal_derived_pos : in.goal_derived_neg) = words;
            in.goal_derived_stride = e[1];
            in.goal_derived_words = static_cast<u32>(e[1]);
        }
        else if (n.starts_with("subgoal_") || (n.starts_with("history_") && (ends_with(n, "_pos") || ends_with(n, "_neg"))))
        {
            LayerInput& l = n.starts_with("subgoal_") ? in.subgoals : in.history.masks;
            l.layers = static_cast<u32>(e[1]);
            if (n.find("derived") != std::string::npos)
            {
                (ends_with(n, "_pos") ? l.derived_pos : l.derived_neg) = words;
                l.derived_stride = e[1] * e[2];
                l.derived_words = static_cast<u32>(e[2]);
            }
            else
            {
                (ends_with(n, "_pos") ? l.pos : l.neg) = words;
                l.stride = e[1] * e[2];
                l.words = static_cast<u32>(e[2]);
            }
        }
        else if (n == "history_dt")
        {
            in.history.dt = ints;
            in.history.masks.layers = static_cast<u32>(e[1]);
        }
        else if (n == "history_count")
            in.history.count = ints;
        else if (n == "history_action_schema")
        {
            in.history.action_schema = ints;
            in.history.masks.layers = static_cast<u32>(e[1]);
        }
        else if (n == "history_action_binding")
        {
            in.history.action_binding = ints;
            in.history.masks.layers = static_cast<u32>(e[1]);
            in.history.action_width = static_cast<u32>(e[2]);
        }
        else
        {
            const usize k = input_of(n);
            const SpecProgram::Input& input = program->inputs[k];
            InputArrays& arrays = inputs[k];
            const std::string part = n.substr(input.name.size() + 1 > n.size() ? n.size() : input.name.size() + 1);
            if (input.kind == InputKind::StateWords)
            {
                arrays.words = words;
                arrays.stride = e[1];
                arrays.width = static_cast<u32>(e[1]);
            }
            else if (part == "count")
            {
                arrays.count = ints;
                if (input.kind == InputKind::Sequence && input.fields.empty())
                    arrays.items = k_fieldless_items;
            }
            else if (part == "objects")
            {
                arrays.objects = ints;
                arrays.rows = e[1];
            }
            else if (part == "head")
                arrays.head = ints;
            else
            {
                // a field: `field`, or `field.part` for the arrays of signed masks and a tagged binding
                const usize dot = part.find('.');
                const std::string field = part.substr(0, dot), array = dot == std::string::npos ? "" : part.substr(dot + 1);
                const auto f = std::ranges::find_if(input.fields, [&](const SpecProgram::Field& x) { return x.name == field; });
                if (f == input.fields.end())
                    invalid("the operand '" + n + "' names no field of the input '" + input.name + "'");
                arrays.items = e[1];
                LayerInput& masks = arrays.masks;
                if (array.empty())
                    input_fields[k][static_cast<usize>(f - input.fields.begin())] = ints;
                else if (array == "pos" || array == "neg")
                {
                    (array == "pos" ? masks.pos : masks.neg) = words;
                    masks.layers = static_cast<u32>(e[1]);
                    masks.words = static_cast<u32>(e[2]);
                    masks.stride = e[1] * e[2];
                }
                else if (array == "derived_pos" || array == "derived_neg")
                {
                    (array == "derived_pos" ? masks.derived_pos : masks.derived_neg) = words;
                    masks.layers = static_cast<u32>(e[1]);
                    masks.derived_words = static_cast<u32>(e[2]);
                    masks.derived_stride = e[1] * e[2];
                }
                else if (array == "schema")
                    arrays.schema = ints;
                else
                {
                    arrays.binding = ints;
                    arrays.binding_width = static_cast<u32>(e[2]);
                }
            }
        }
    }
    for (usize k = 0; k < num_inputs; ++k)
        if (!input_fields[k].empty())
            inputs[k].fields = input_fields[k].data();
    if (num_inputs)
    {
        in.inputs = inputs.data();
        in.num_inputs = static_cast<u32>(num_inputs);
    }
    in.states.rows = graphs;

    // the results, by their logical name
    FlatBuffers out;
    std::vector<CollectionBuffers> collections(num_collections);
    std::vector<std::vector<i32*>> collection_fields(num_collections);
    for (usize k = 0; k < num_collections; ++k)
        collection_fields[k].assign(program->collections[k].fields.size(), nullptr);
    // the results of each collection, by their positions in the signature: (collection, part) of a result, the part 0
    // for the offsets, 1 for the entity ids and 2 + f for field f
    std::vector<std::pair<u32, u32>> collection_part(s.results.size(), {~u32{0}, 0});
    for (usize k = 0; k < s.logical.collections.size(); ++k)
    {
        const SignatureCollection& c = s.logical.collections[k];
        for (u32 part = 0; part < 2 + c.fields.size(); ++part)
            collection_part[c.first_result + part] = {static_cast<u32>(k), part};
    }
    u64* size_words = nullptr;
    std::vector<std::pair<void*, u64>> written;  // every result but the size words and the scratch: address, bytes
    for (usize i = 0; i < results.size(); ++i)
    {
        const SignatureArray& r = s.results[i];
        const u64 bytes = product(m_results[i]) * element_bytes(r.dtype);
        void* p = results[i];
        if (!p && bytes)
            invalid("the result '" + r.name + "' is null");
        if (reinterpret_cast<std::uintptr_t>(p) % element_bytes(r.dtype))
            invalid("the result '" + r.name + "' is not aligned to its elements");
        if (r.name == "scratch")
            continue;
        if (r.name == "sizes")
        {
            size_words = static_cast<u64*>(p);
            continue;
        }
        written.emplace_back(p, bytes);
        if (!p)
            p = g_empty;
        const std::string& n = r.name;
        if (const auto [k, part] = collection_part[i]; k < num_collections)
        {
            if (part == 0)
                collections[k].offsets = p;
            else if (part == 1)
                collections[k].entity = p;
            else
                collection_fields[k][part - 2] = static_cast<i32*>(p);
        }
        else if (n == "task_ids") out.task_ids = static_cast<i32*>(p);
        else if (n == "num_objects") out.num_objects = p;
        else if (n == "entity_offsets") out.entity_offsets = p;
        else if (n == "entity_role") out.entity_role = static_cast<u8*>(p);
        else if (n == "entity_ref") out.entity_ref = p;
        else if (n == "relation_counts") out.relation_counts = p;
        else if (n == "relation_offsets") out.relation_offsets = p;
        else if (n == "relation_arg_offsets") out.relation_arg_offsets = p;
        else if (n == "relation_args") out.relation_args = p;
        else if (n == "goal_complete") out.goal_complete = static_cast<u8*>(p);
        else if (n == "target_offsets") out.target_offsets = p;
        else if (n == "target_entity") out.target_entity = p;
        else if (n == "target_group") out.target_group = static_cast<u8*>(p);
        else if (n == "history_offsets") out.history_offsets = p;
        else if (n == "history_entity") out.history_entity = p;
        else if (n == "history_dt") out.history_dt = static_cast<i32*>(p);
        else
            invalid("the result '" + n + "' has no host binding");
    }
    for (usize k = 0; k < num_collections; ++k)
        collections[k].fields = collection_fields[k].data();
    if (num_collections)
        out.collections = collections.data();

    const BatchShape caps{graphs, m_shape.capacities.entities, m_shape.capacities.args, m_shape.capacities.targets,
                          m_shape.capacities.history, 0};
    const auto zero_all = [&]
    {
        for (const auto& [p, bytes] : written)
            if (p && bytes)
                std::memset(p, 0, bytes);
    };
    FlatSizes sizes;
    ExtraSizes extra;
    extra.collections.assign(num_collections, 0);
    if (graphs == 0)
        zero_all();
    else
    {
        try
        {
            sizes = m_encoder->encode_into(in, caps, out, pool, scratch, nullptr, &extra, m_shape.collections);
        }
        catch (const std::invalid_argument&)
        {
            // the rows' contents (the shapes are checked): the sizes of the valid rows, with the input flag
            sizes = invalid_batch_sizes(*m_encoder, in, caps, m_shape.collections, pool, scratch, &extra);
        }
        if (sizes.overflow)
            zero_all();
        else
        {
            m_encoder->clear_capacity_tails(out, sizes, extra, graphs, caps, StaticShape{}, m_shape.collections);
            if (graphs < G)  // the per-graph and per-cell entries past the live graphs
            {
                const u64 R = schema.num_relations();
                for (usize i = 0; i < results.size(); ++i)
                {
                    const SignatureArray& r = s.results[i];
                    if (!results[i] || r.extents.empty() ||
                        (r.extents[0] != "G" && r.extents[0] != "G+1" && r.extents[0] != "G*R+1"))
                        continue;
                    const u64 all = product(m_results[i]);
                    // the entries of the live graphs: the extents with G the live graphs
                    u64 used = 1;
                    for (usize axis = 0; axis < r.extents.size(); ++axis)
                    {
                        const std::string& e = r.extents[axis];
                        used *= e == "G" ? graphs : e == "G+1" ? graphs + 1 : e == "G*R+1" ? graphs * R + 1 : m_results[i][axis];
                    }
                    if (used < all)
                        std::memset(static_cast<std::byte*>(results[i]) + used * element_bytes(r.dtype), 0,
                                    (all - used) * element_bytes(r.dtype));
                }
            }
        }
    }
    if (size_words)
        write_size_words(size_words, sizes, extra);
}
}
