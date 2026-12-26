// The executor of a schema's relation definition on the CPU: binds the inputs of a call, and counts and fills each
// graph's native and custom cells in one traversal, with the entities and arrays of the definition's collections.

#include "encode_custom.hpp"

#include <algorithm>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace mymyr::encoding::detail
{
namespace
{
[[noreturn]] void invalid(const std::string& why) { throw std::invalid_argument("mymyr: encoding: " + why); }
}  // namespace

void bind_input_views(const SpecProgram& program, const EncodeInput& in, std::vector<detail::InputView>& views)
{
    const u32 n = static_cast<u32>(program.inputs.size());
    if (in.num_inputs != n || (n != 0 && !in.inputs))
        invalid("the definition has " + std::to_string(n) + " inputs, the call gives " + std::to_string(in.num_inputs) +
                (n != 0 && !in.inputs ? " and no array of them" : ""));
    const bool rows = in.states.rows != 0;  // an empty batch reads no input: its arrays may be missing
    views.assign(n, detail::InputView{});
    for (u32 k = 0; k < n; ++k)
    {
        const SpecProgram::Input& input = program.inputs[k];
        const InputArrays& a = in.inputs[k];
        detail::InputView& v = views[k];
        const auto name = [&input] { return "the input '" + input.name + "'"; };  // built for a message only
        const bool words = input.kind == InputKind::StateWords;
        if (!(words ? a.words != nullptr : a.count || a.offsets) && !input.optional && rows)
            invalid(name() + " is required: the call does not give it");
        if (words)
        {
            if (a.count || a.offsets || a.objects || a.head || a.first || a.fields || a.states)
                invalid(name() + " is state words: it takes words, not rows");
            if (a.words && a.stride < a.width)
                invalid("the row stride of " + name() + " is smaller than its width");
            v.kind = detail::k_input_words;
            v.words = a.words;
            v.stride = a.stride;
            v.extent = a.width;
            continue;
        }
        const u32 list = input.list_arity();
        const bool present = a.count || a.offsets;
        if (a.words)
            invalid(name() + " has rows: it takes a count or offsets and its columns, not words");
        if (a.count && a.offsets)
            invalid(name() + " has a count and offsets: give the count of padded rows or the offsets of ragged ones");
        if (a.offsets && a.head)
            invalid(name() + " has offsets and ring heads: only padded rows can be a ring");
        if (!present && rows && (a.objects || a.head || a.first || a.fields || a.states))
            invalid(name() + " has " + (a.objects ? "objects" : a.fields || a.states ? "columns" : "ring heads") +
                    " but no count");
        v.kind = list != 0 ? detail::k_input_rows : detail::k_input_sequence;
        v.arity = list;
        v.keep_last = input.keep_last;
        v.count = a.count;
        v.offsets = a.offsets;
        v.first = a.first;
        v.head = a.head;
        v.num_fields = static_cast<u32>(input.fields.size());
        if (list != 0)
        {
            if (a.head)
                invalid(name() + " is a list of objects, whose rows all stay: it has no ring heads");
            if (a.fields || a.states)
                invalid(name() + " is a list of objects: it takes them, not other columns");
            if (present && rows && a.rows != 0 && !a.objects)
                invalid(name() + " has " + std::to_string(a.rows) + " rows but no objects");
            v.objects = a.objects;
            v.fields = &a.objects;
            v.extent = a.rows;
            continue;
        }
        if (a.objects)
            invalid(name() + " has columns by their names: its objects are among the fields");
        if (present && rows && a.items != 0 && !input.fields.empty())
        {
            const auto in_fields = [](const SpecProgram::Field& f)
            { return f.type == FieldType::I32 || f.type == FieldType::Objects || f.type == FieldType::Ref; };
            if (!a.fields && std::ranges::any_of(input.fields, in_fields))
                invalid(name() + " has " + std::to_string(a.items) + " rows but no columns");
            for (usize f = 0; f < input.fields.size(); ++f)
            {
                const auto field = [&] { return "the column '" + input.fields[f].name + "' of " + name(); };
                switch (input.fields[f].type)
                {
                case FieldType::I32:
                case FieldType::Objects:
                case FieldType::Ref:
                    if (!a.fields[f])
                        invalid(field() + " is null");
                    break;
                case FieldType::SignedMasks:
                    if (!a.masks.pos || !a.masks.neg)
                        invalid(field() + " needs its positive and negative masks");
                    if ((a.masks.derived_pos == nullptr) != (a.masks.derived_neg == nullptr))
                        invalid(field() + " needs both derived masks or neither");
                    if (!a.offsets &&
                        (a.masks.stride < a.items * a.masks.words ||
                         (a.masks.derived_pos && a.masks.derived_stride < a.items * a.masks.derived_words)))
                        invalid("the row stride of " + field() + " is smaller than its rows' words");
                    break;
                case FieldType::TaggedBinding:
                    if (!a.schema || (!a.binding && a.binding_width != 0))
                        invalid(field() + " needs its schemas and bindings");
                    break;
                case FieldType::States:
                {
                    if (!a.states || (!a.states[f].words && a.states[f].width != 0))
                        invalid(field() + " needs its state words");
                    const StateColumn& s = a.states[f];
                    if (s.stride < s.width || (s.derived && s.derived_stride < s.derived_width))
                        invalid("the row stride of " + field() + " is smaller than its width");
                    break;
                }
                }
            }
        }
        v.fields = a.fields;
        v.extent = a.items;
        if (present && a.items != 0)
        {
            v.masks = a.masks;
            v.schema = a.schema;
            v.binding = a.binding;
            v.binding_width = a.binding_width;
            v.states = a.states;
        }
    }
}

void bind_inputs(const EncodingContext& context, const EncodeInput& in, EncodeScratch::Impl& s)
{
    const SpecProgram& program = *context.program();
    const u32 n = static_cast<u32>(program.inputs.size());
    bind_input_views(program, in, s.inputs);
    s.links = program.has_links() || std::ranges::any_of(std::span(in.inputs, n), &InputArrays::linked);
    const std::span<const detail::CollectionView> collections = context.collection_views();
    s.call = {s.links ? context.link_view() : context.custom_view(), s.inputs.data(), n, collections.data(),
              static_cast<u32>(collections.size()), context.input_driven() && !s.links ? 1u : 0u,
              nullptr, nullptr, nullptr, nullptr, 0u, 0u};
    if (s.links)
        bind_links(context, in, s);
}

void bind_links(const EncodingContext& context, const EncodeInput& in, EncodeScratch::Impl& s)
{
    const SpecProgram& program = *context.program();
    const u64 graphs = in.states.rows;
    // the derived words that the definition reads of the columns of states and of the states after the actions
    std::vector<std::pair<u32, u32>> columns;
    bool after = false;
    for (const detail::MaskExpression& e : context.schema().nodes().expressions)
        for (u32 t = 0; t < e.num_terms && (e.flags & detail::k_mask_derived) != 0; ++t)
        {
            const auto source = static_cast<detail::MaskSource>(e.terms[t] & 7u);
            const u32 index = e.terms[t] >> detail::k_term_index_shift, low = (1u << detail::k_term_column_bits) - 1u;
            if (source == detail::MaskSource::States)
                columns.emplace_back(index & low, (index >> detail::k_term_column_bits) & low);
            after = after || source == detail::MaskSource::After;
        }
    u64 derived_words = 0;
    if (!columns.empty() || after)
        for (u32 i = 0; i < context.table().size(); ++i)
            derived_words = std::max<u64>(derived_words, detail::instance_view(context.view(), i).derived_words);
    s.evaluated.clear();
    s.evaluate_after = false;
    const auto refuse_numeric = [&](const std::string& what)
    {
        if (context.numeric_axioms())
            invalid(what + " have no numeric values, which the derived atoms of this table depend on: give their derived "
                           "words");
    };
    s.state_columns.assign(program.inputs.size(), {});
    for (u32 k = 0; k < s.inputs.size(); ++k)
        if (detail::InputView& v = s.inputs[k]; v.states)
        {
            s.state_columns[k].assign(v.states, v.states + v.num_fields);
            v.states = s.state_columns[k].data();
        }
    std::ranges::sort(columns);
    columns.erase(std::ranges::unique(columns).begin(), columns.end());
    s.column_derived.resize(columns.size());
    for (usize c = 0; c < columns.size(); ++c)
    {
        const auto [k, f] = columns[c];
        const detail::InputView& v = s.inputs[k];
        if (!v.states || s.state_columns[k][f].derived || derived_words == 0)
            continue;
        refuse_numeric("the states of the column '" + program.inputs[k].fields[f].name + "' of the input '" +
                       program.inputs[k].name + "'");
        s.column_derived[c].resize((v.offsets ? 1u : graphs) * v.extent * derived_words);
        StateColumn& column = s.state_columns[k][f];
        column.derived = s.column_derived[c].data();
        column.derived_stride = derived_words;
        column.derived_width = detail::k_evaluated_width;
        s.evaluated.push_back({k, f, s.column_derived[c].data()});
    }
    if (const rl::Expansion* x = in.actions)
    {
        s.call.action_offsets = x->offsets;
        if (!context.schema().reads_after())
            return;
        if (!x->succ && x->offsets[graphs] > 0)
            invalid(
                "the definition reads the states that the actions lead to: the action expansion needs its successor "
                "states (succ)");
        s.call.succ = x->succ;
        s.call.succ_stride = u64{x->words} + x->numeric_words;
        s.call.succ_derived = x->derived;
        s.call.succ_derived_stride = x->derived_words;
        if (after && !x->derived && derived_words != 0)
        {
            s.after_derived.resize(static_cast<u64>(std::max(x->offsets[graphs], 0)) * derived_words);
            s.call.succ_derived = s.after_derived.data();
            s.call.succ_derived_stride = derived_words;
            s.evaluate_after = true;
        }
    }
}

namespace
{
/// Why input `k` of graph g cannot be read, for the forms of a call with links: names the input, the row, the column
/// and the value. `graph`: how the graph is named, empty for the only one of a call.
std::string link_fault_text(const SpecProgram& program, const detail::SpecCall& call, const detail::InstanceView& v,
                            const detail::ActionRows& actions, u64 g, u32 k, const std::string& graph)
{
    const detail::InputView& in = call.inputs[k];
    const SpecProgram::Input& input = program.inputs[k];
    u64 row = 0;
    u32 field = 0, column = 0;
    const detail::InputFault fault = detail::link_fault(call, v, actions, g, k, row, field, column);
    const std::string name = "the input " + input.name + graph, at = name + ", row " + std::to_string(row) + ": ";
    const auto value = [&](u32 column)
    {
        const u32 arity = std::max(input.fields[field].arity, 1u);
        return in.fields[field][detail::link_row(in, g, static_cast<u32>(row)) * arity + column];
    };
    switch (fault)
    {
    case detail::InputFault::BadOffsets:
        return name + ": its offsets " + std::to_string(in.offsets[g]) + ", " + std::to_string(in.offsets[g + 1]) +
               " are no slice of its " + std::to_string(in.extent) + " rows";
    case detail::InputFault::BadFirst:
        return name + ": the serial number first = " + std::to_string(in.first[g]) + " is negative";
    case detail::InputFault::BadCount:
        return name + " has the count " + std::to_string(in.count[g]) + ", outside [0, " + std::to_string(in.extent) +
               "]";
    case detail::InputFault::BadHead:
        return name + " has the ring head " + std::to_string(in.head[g]) + ", outside [0, " +
               std::to_string(in.extent) + ")";
    case detail::InputFault::NarrowWords:
        return name + " has " + std::to_string(in.extent) + " words, its instance needs " + std::to_string(v.words);
    case detail::InputFault::NarrowMasks:
        return name + " has masks of " + std::to_string(in.masks.words) + " words (" +
               std::to_string(in.masks.derived_words) + " derived), its instance needs " + std::to_string(v.words) +
               " (" + std::to_string(v.derived_words) + " derived)";
    case detail::InputFault::NarrowStates:
        return name + ": the states of " + input.fields[field].name + " have " +
               std::to_string(in.states[field].width) + " words (" + std::to_string(in.states[field].derived_width) +
               " derived), its instance needs " + std::to_string(v.words) + " (" + std::to_string(v.derived_words) +
               " derived)";
    case detail::InputFault::ForeignBits:
        if (in.kind == detail::k_input_words)
            return name + " sets an atom bit its instance does not have";
        return at + "its masks set an atom bit its instance does not have";
    case detail::InputFault::ForeignStates:
        return at + input.fields[field].name + " sets an atom bit its instance does not have";
    case detail::InputFault::BadAction:
        return at + "the action of schema " +
               std::to_string(in.schema[detail::link_row(in, g, static_cast<u32>(row))]) +
               " is not one of the table's schemas, or its binding is not its instance's objects up to the schema's "
               "arity and -1 past it";
    case detail::InputFault::BadObject:
        return at + input.fields[field].name + " has the object " + std::to_string(value(column)) + " in column " +
               std::to_string(column) + ", outside its instance's " + std::to_string(v.num_objects) + " objects";
    case detail::InputFault::BadKey:
        return at + input.fields[field].name + " = " + std::to_string(value(0)) + " is no literal key";
    case detail::InputFault::BadRef:
    {
        const SpecProgram::Field& f = input.fields[field];
        const bool rows = f.target == RefTarget::Rows;
        const u32 count = rows ? detail::link_count(call.inputs[f.to], g) : actions.count;
        return at + f.name + " = " + std::to_string(value(0)) + " is outside the " + std::to_string(count) + " " +
               (rows ? "rows of " + program.inputs[f.to].name : "actions of the call") +
               (rows && call.inputs[f.to].first
                    ? ", whose oldest has the serial number " + std::to_string(call.inputs[f.to].first[g])
                    : "");
    }
    case detail::InputFault::Valid: break;
    }
    return name + " is invalid";
}
}  // namespace

std::string link_input_fault_text(const SpecProgram& program, const detail::SpecCall& call,
                                  const detail::InstanceView& v, const rl::Expansion* x, u64 g, u64 graphs)
{
    const detail::ActionRows actions = detail::reference_rows(x, g);
    const std::string graph = graphs == 1 ? std::string() : " of graph " + std::to_string(g);
    u64 row = 0;
    u32 field = 0, column = 0;
    for (u32 k = 0; k < call.num_inputs; ++k)
        if (detail::link_fault(call, v, actions, g, k, row, field, column) != detail::InputFault::Valid)
            return link_fault_text(program, call, v, actions, g, k, graph);
    if (x && x->words < v.words)
        return "the states after the actions of row " + std::to_string(g) + " have " + std::to_string(x->words) +
               " words, its instance needs " + std::to_string(v.words);
    return "a state after an action of row " + std::to_string(g) + " sets an atom bit its instance does not have";
}

std::string input_fault_text(const SpecProgram& program, const detail::SpecCall& call, const detail::InstanceView& v,
                             u64 g)
{
    for (u32 k = 0; k < call.num_inputs; ++k)
    {
        const detail::InputView& in = call.inputs[k];
        u64 row = 0;
        u32 column = 0;
        const detail::InputFault fault = detail::input_fault(in, v, g, row, column);
        const std::string name = "the input '" + program.inputs[k].name + "' of row " + std::to_string(g);
        switch (fault)
        {
        case detail::InputFault::Valid: continue;
        case detail::InputFault::NarrowWords:
            return name + " has " + std::to_string(in.extent) + " words, its instance needs " + std::to_string(v.words);
        case detail::InputFault::ForeignBits:
            if (in.kind == detail::k_input_sequence)
                return name + ", item " + std::to_string(row) + ", sets an atom bit its instance does not have";
            return name + " sets an atom bit its instance does not have";
        case detail::InputFault::NarrowMasks:
            return name + " has masks of " + std::to_string(in.masks.words) + " words (" +
                   std::to_string(in.masks.derived_words) + " derived), its instance needs " +
                   std::to_string(v.words) + " (" + std::to_string(v.derived_words) + " derived)";
        case detail::InputFault::BadAction:
        {
            const u64 slot = in.head ? (static_cast<u64>(in.head[g]) + row) % in.extent : row;
            return name + ", item " + std::to_string(row) + ", has the action of schema " +
                   std::to_string(in.schema[g * in.extent + slot]) +
                   ": not one of the table's schemas, or a binding that is not its instance's objects up to the "
                   "schema's arity and -1 past it";
        }
        case detail::InputFault::BadCount:
            return name + " has the count " + std::to_string(in.count[g]) + ", outside [0, " +
                   std::to_string(in.extent) + "]";
        case detail::InputFault::BadObject:
            return name + " has the object " + std::to_string(in.objects[(g * in.extent + row) * in.arity + column]) +
                   " in column " + std::to_string(column) + " of its live row " + std::to_string(row) +
                   ", outside its instance's " + std::to_string(v.num_objects) + " objects";
        case detail::InputFault::BadHead:
            return name + " has the ring head " + std::to_string(in.head[g]) + ", outside [0, " +
                   std::to_string(in.extent) + ")";
        default: break;  // of calls with links (link_input_fault_text)
        }
    }
    return "the inputs of row " + std::to_string(g) + " are invalid";
}

void count_custom_range(const FlatPass& p, u32 t)
{
    if (p.lean)
        count_lean_range(p, t);
    else if (p.links)
        count_link_range(p, t);
    else if (p.sets)
        count_node_set_range(p, t);
    else
        p.dispatch([&](auto rows, auto lanes, auto nodes) { count_range<rows, lanes, nodes, true>(p, t); });
}

void fill_custom(const FlatPass& p, const FlatBuffers& work, const FlatBuffers& out, IndexType index, ThreadPool& pool)
{
    const auto fill = [&]<class I>(I)
    {
        // a preset's history steps write the history arrays, the definition's collections their own (in a local
        // array for the usual few collections)
        constexpr u32 k_local = 8;
        CollectionOut<I> local[k_local]{};
        std::vector<CollectionOut<I>> spilled(p.call.num_collections > k_local ? p.call.num_collections : 0u);
        CollectionOut<I>* collections = p.call.num_collections > k_local ? spilled.data() : local;
        i32* const history_dt[1] = {out.history_dt};
        for (u32 k = 0, own = 0; k < p.call.num_collections; ++k)
            if (p.call.collections[k].history)
                collections[k] = {static_cast<I*>(out.history_offsets), static_cast<I*>(out.history_entity),
                                  history_dt};
            else
            {
                collections[k] = {static_cast<I*>(out.collections[own].offsets),
                                  static_cast<I*>(out.collections[own].entity), out.collections[own].fields};
                ++own;
            }
        run(pool, p.members,
            [&p, &work, collections](u32 t)
            {
                if (p.lean)
                    fill_lean_range<I>(p, work, collections, t);
                else if (p.links)
                    fill_link_range<I>(p, work, collections, t);
                else if (p.sets)
                    fill_node_set_range<I>(p, work, collections, t);
                else
                    p.dispatch([&](auto rows, auto lanes, auto nodes)
                               { fill_custom_range<I, rows, lanes, nodes>(p, work, collections, t); });
            });
    };
    if (index == IndexType::I64)
        fill(i64{});
    else
        fill(i32{});
}
}  // namespace mymyr::encoding::detail
