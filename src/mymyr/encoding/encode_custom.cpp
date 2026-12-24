// The executor of a schema's relation definition on the CPU: binds the inputs of a call, and counts and fills each
// graph's native and custom cells in one traversal, with the entities and arrays of the definition's collections.

#include "encode_custom.hpp"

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
        v.kind = static_cast<u32>(input.kind);
        const bool present = input.kind == InputKind::StateWords ? a.words != nullptr : a.count != nullptr;
        if (!present && !input.optional && rows)
            invalid(name() + " is required: the call does not give it");
        switch (input.kind)
        {
        case InputKind::StateWords:
            if (a.count || a.objects || a.head || a.fields)
                invalid(name() + " is state words: it takes words, not counts, objects, heads or fields");
            if (present && a.stride < a.width)
                invalid("the row stride of " + name() + " is smaller than its width");
            v.words = a.words;
            v.stride = a.stride;
            v.extent = a.width;
            break;
        case InputKind::ObjectRows:
            if (a.words || a.head || a.fields)
                invalid(name() + " is object rows: it takes a count and objects");
            if (!present && a.objects)
                invalid(name() + " has objects but no count");
            if (present && rows && a.rows != 0 && !a.objects)
                invalid(name() + " has " + std::to_string(a.rows) + " rows but no objects");
            v.arity = input.arity;
            v.count = a.count;
            v.objects = a.objects;
            v.extent = a.rows;
            break;
        case InputKind::Sequence:
            if (a.words || a.objects)
                invalid(name() + " is a sequence: it takes a count, its fields and optionally ring heads");
            if (!present && (a.head || a.fields))
                invalid(name() + " has fields or heads but no count");
            if (present && rows && a.items != 0 && !input.fields.empty())
            {
                const auto i32_field = [](const SpecProgram::Field& f) { return f.type == FieldType::I32; };
                if (!a.fields && std::ranges::any_of(input.fields, i32_field))
                    invalid(name() + " has " + std::to_string(a.items) + " items but no fields");
                for (usize f = 0; f < input.fields.size(); ++f)
                {
                    const auto field = [&] { return "the field '" + input.fields[f].name + "' of " + name(); };
                    switch (input.fields[f].type)
                    {
                    case FieldType::I32:
                        if (!a.fields[f])
                            invalid(field() + " is null");
                        break;
                    case FieldType::SignedMasks:
                        if (!a.masks.pos || !a.masks.neg)
                            invalid(field() + " needs its positive and negative masks");
                        if ((a.masks.derived_pos == nullptr) != (a.masks.derived_neg == nullptr))
                            invalid(field() + " needs both derived masks or neither");
                        if (a.masks.stride < a.items * a.masks.words ||
                            (a.masks.derived_pos && a.masks.derived_stride < a.items * a.masks.derived_words))
                            invalid("the row stride of " + field() + " is smaller than its items' words");
                        break;
                    case FieldType::TaggedBinding:
                        if (!a.schema || (!a.binding && a.binding_width != 0))
                            invalid(field() + " needs its schemas and bindings");
                        break;
                    }
                }
            }
            v.keep_last = input.keep_last;
            v.num_fields = static_cast<u32>(input.fields.size());
            v.count = a.count;
            v.head = a.head;
            v.fields = a.fields;
            v.extent = a.items;
            if (present && a.items != 0)
            {
                v.masks = a.masks;
                v.schema = a.schema;
                v.binding = a.binding;
                v.binding_width = a.binding_width;
            }
            break;
        }
    }
}

void bind_inputs(const EncodingContext& context, const EncodeInput& in, EncodeScratch::Impl& s)
{
    const SpecProgram& program = *context.program();
    const u32 n = static_cast<u32>(program.inputs.size());
    bind_input_views(program, in, s.inputs);
    const std::span<const detail::CollectionView> collections = context.collection_views();
    s.call = {context.custom_view(), s.inputs.data(), n, collections.data(), static_cast<u32>(collections.size()),
              context.input_driven() ? 1u : 0u};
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
        }
    }
    return "the inputs of row " + std::to_string(g) + " are invalid";
}

void count_custom_range(const FlatPass& p, u32 t)
{
    if (p.lean)
        count_lean_range(p, t);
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
