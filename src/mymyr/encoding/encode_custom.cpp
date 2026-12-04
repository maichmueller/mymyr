// The executor of a schema's relation definition on the CPU: binds the inputs of a call, and counts and fills each
// graph's native and custom cells in one traversal, with the entities and arrays of the definition's collections.

#include "encode_range.hpp"

#include <stdexcept>
#include <string>
#include <vector>

namespace mymyr::encoding::detail
{
namespace
{
[[noreturn]] void invalid(const std::string& why) { throw std::invalid_argument("mymyr: encoding: " + why); }

/// Pass two of a member for a custom schema: like fill_range, with each graph's native and custom cells written in one
/// traversal (fill_graph_custom) and its collections' entities and arrays. Relation-major, the offsets of a tile's
/// segments are scanned from the counts of both kinds of cells before the tile's graphs are filled.
template<class I, bool Layered, bool Lanes, bool Lean = false>
void fill_custom_range(const FlatPass& p, const FlatBuffers& b, const std::vector<CollectionOut<I>>& collections, u32 t)
{
    const auto [lo, hi] = ThreadPool::slice(p.graphs, t, p.members);
    const detail::GraphOut<I> out{p.graphs,
                                  static_cast<I*>(b.num_objects),
                                  static_cast<I*>(b.relation_counts),
                                  static_cast<I*>(b.relation_offsets),
                                  static_cast<I*>(b.relation_arg_offsets),
                                  static_cast<I*>(b.relation_args),
                                  b.entity_role,
                                  static_cast<I*>(b.entity_ref),
                                  b.goal_complete,
                                  static_cast<I*>(b.target_offsets),
                                  static_cast<I*>(b.target_entity),
                                  b.target_group,
                                  static_cast<I*>(b.history_offsets),
                                  static_cast<I*>(b.history_entity),
                                  b.history_dt,
                                  nullptr,
                                  nullptr,
                                  0};
    I* entity_offsets = static_cast<I*>(b.entity_offsets);
    Member& m = p.s.members[t];
    u64 entity = m.entity_start, tuple = m.tuple_start, arg = m.arg_start, target = m.target_start,
        history = m.history_start;
    m.collection_run = m.collection_start;
    m.collection_base.resize(p.call.num_collections);
    u32* virtual_scratch = m.virtual_scratch.empty() ? nullptr : m.virtual_scratch.data();
    InstanceViews views(p.view);
    // fills graph g from its native and custom cell counts; `custom`: the graph has a custom part (CustomTotals::present;
    // the counts may be null when no graph of the call has a cell)
    const u32 R = p.R;
    // a lean schema's graph: its objects, collections and custom cells, the empty segments between them
    const auto fill_lean = [&](u64 g, const u32* custom_counts, bool custom)
    {
        const u32 instance = p.instance_of(g);
        const detail::InstanceView& v = views.of(instance);
        const detail::GraphTotals& totals = m.totals[g - lo];
        const detail::CustomTotals& sizes = m.custom_totals[g - lo];
        const detail::RowInput row{p.in.states.row(g), p.derived_of(g, v)};
        entity_offsets[g] = static_cast<I>(entity);
        b.task_ids[g] = p.in.task_ids ? p.in.task_ids[g] : 0;
        detail::fill_entities<I>(v, row, false, g, entity, target, out);
        I* counts = out.relation_counts ? out.relation_counts + g * R : nullptr;
        I* offsets = out.relation_offsets + g * R;
        I* arg_offsets = out.relation_arg_offsets + g * R;
        u32 r = 0;
        u64 tuples = tuple, args = arg;  // graph-major: the next cell's first tuple and argument
        // the segments from r up to `relation` are empty
        const auto gap = [&](u32 relation)
        {
            for (; r < relation; ++r)
            {
                if (!p.relation_major)
                {
                    offsets[r] = static_cast<I>(tuples);
                    arg_offsets[r] = static_cast<I>(args);
                }
                if (counts)
                    counts[r] = static_cast<I>(0);
            }
        };
        if (!custom)
        {
            for (u32 k = 0; k < p.call.num_collections; ++k)
                collections[k].offsets[g] = static_cast<I>(m.collection_run[k]);
        }
        else
        {
            (void)detail::fill_collections<I>(p.call, g, g, entity + totals.entities, 0, collections.data(),
                                              m.collection_run.data(), m.collection_base.data(), out);
            const detail::CustomCells cells = detail::custom_cells(p.call.custom, instance);
            for (u32 i = 0; i < cells.count; ++i)
            {
                if (custom_counts[i] == 0u)
                    continue;
                const detail::CustomCell& c = cells.cells[i];
                gap(c.relation);
                I* dst;
                if (p.relation_major)
                    dst = out.relation_args +
                          static_cast<u64>(out.relation_arg_offsets[static_cast<u64>(c.relation) * p.graphs + g]);
                else
                {
                    offsets[c.relation] = static_cast<I>(tuples);
                    arg_offsets[c.relation] = static_cast<I>(args);
                    dst = out.relation_args + args;
                }
                const u32 n = detail::fill_custom_cell<I>(c, p.call.custom.slots + c.projection, v, row, p.call.inputs, g,
                                                          entity, m.collection_base.data(), dst);
                if (counts)
                    counts[c.relation] = static_cast<I>(n);
                tuples += n;
                args += static_cast<u64>(n) * c.arity;
                r = c.relation + 1u;
            }
        }
        gap(R);
        entity += totals.entities + sizes.entities;
        tuple += totals.tuples + sizes.tuples;
        arg += totals.args + sizes.args;
        target += totals.targets + sizes.targets;
    };
    auto fill_one = [&](u64 g, const u32* native_counts, const u32* custom_counts, bool custom)
    {
        if constexpr (Lean)
        {
            (void)native_counts;
            fill_lean(g, custom_counts, custom);
            return;
        }
        const u32 instance = p.instance_of(g);
        const detail::InstanceView& v = views.of(instance);
        const detail::GraphTotals& totals = m.totals[g - lo];
        const detail::CustomTotals& sizes = m.custom_totals[g - lo];
        detail::RowLayers layers;
        const detail::RowInput row = p.row_input<Layered, Lanes>(
            g, v, p.starts_stride ? m.action_starts.data() + (g - lo) * p.starts_stride : nullptr,
            m.action_cursors.data(), layers, m.mapped_state);
        if (Layered && row.layers)
            p.bind_levels(v, row, layers, m.effective);
        entity_offsets[g] = static_cast<I>(entity);
        b.task_ids[g] = p.in.task_ids ? p.in.task_ids[g] : 0;
        if (!custom)
        {
            // no custom tuple and no collection entity: the native cells alone, and the collections' offsets
            if (p.relation_major)
                detail::fill_graph_relation_major<I, Layered>(v, row, g, entity, totals, out, target, virtual_scratch,
                                                              native_counts, history);
            else
                detail::fill_graph<I, Layered>(v, row, g, tuple, arg, entity, totals, out, target, virtual_scratch,
                                               native_counts, history);
            for (u32 k = 0; k < p.call.num_collections; ++k)
                collections[k].offsets[g] = static_cast<I>(m.collection_run[k]);
        }
        else if (p.relation_major)
            detail::fill_graph_custom<I, Layered, true>(v, row, p.call, instance, g, g, tuple, arg, entity, totals, out,
                                                        collections.data(), m.collection_run.data(),
                                                        m.collection_base.data(), target, virtual_scratch,
                                                        native_counts, custom_counts, history,
                                                        detail::ArrayArgPositions<I>{out});
        else
            detail::fill_graph_custom<I, Layered, false>(v, row, p.call, instance, g, g, tuple, arg, entity, totals, out,
                                                         collections.data(), m.collection_run.data(),
                                                         m.collection_base.data(), target, virtual_scratch,
                                                         native_counts, custom_counts, history,
                                                         detail::ArrayArgPositions<I>{out});
        entity += totals.entities + sizes.entities;
        tuple += totals.tuples + sizes.tuples;
        arg += totals.args + sizes.args;
        target += totals.targets + sizes.targets;
        if constexpr (Layered)
            history += totals.history_steps;
    };
    // the cells of graph g: its native cell list and its custom cells, none when the graph's custom part is empty (the
    // count pass stores no custom counts for it); the custom cells' counts follow the native ones
    InstanceViews list_views(p.view);
    const auto native_cells = [&](u64 g) { return p.cells_of<Layered>(list_views.of(p.instance_of(g)), g); };
    const auto custom_cells = [&](u64 g)
    {
        return m.custom_totals[g - lo].present ? detail::custom_cells(p.call.custom, p.instance_of(g))
                                               : detail::CustomCells{nullptr, 0u, 0u};
    };
    // fills graph g and moves past its counts
    const u32* counts = m.cell_counts.data();
    const auto fill_next = [&](u64 g)
    {
        const u32 native = native_cells(g).count;
        fill_one(g, counts, counts + native, m.custom_totals[g - lo].present != 0u);
        counts += native + custom_cells(g).count;
    };
    if (!p.relation_major)
    {
        for (u64 g = lo; g < hi; ++g)
            fill_next(g);
        return;
    }
    I* relation_offsets = out.relation_offsets;
    I* relation_arg_offsets = out.relation_arg_offsets;
    m.run_tuples = m.start_tuples;
    m.run_args = m.start_args;
    m.tile_counts.resize(R * detail::k_scan_tile);
    for (u64 first = lo; first < hi; first += detail::k_scan_tile)
    {
        const u64 width = std::min(detail::k_scan_tile, hi - first);
        // the tile's counts, relation by relation (a relation without a cell in a graph has count 0)
        std::fill(m.tile_counts.begin(), m.tile_counts.end(), 0u);
        const u32* next = counts;
        for (u64 j = 0; j < width; ++j)
        {
            const detail::CellList native = native_cells(first + j);
            for (u32 i = 0; i < native.count; ++i)
                m.tile_counts[native.cells[i].relation * detail::k_scan_tile + j] = next[i];
            next += native.count;
            const detail::CustomCells custom = custom_cells(first + j);
            for (u32 i = 0; i < custom.count; ++i)
                m.tile_counts[custom.cells[i].relation * detail::k_scan_tile + j] = next[i];
            next += custom.count;
        }
        // the exclusive scan in segment order r * G + g, written in runs of `width` per relation
        for (u32 r = 0; r < R; ++r)
        {
            I* offsets = relation_offsets + r * p.graphs + first;
            I* arg_offsets = relation_arg_offsets + r * p.graphs + first;
            const u32* counts = m.tile_counts.data() + r * detail::k_scan_tile;
            const u64 arity = p.s.arity[r];
            u64 tuples = m.run_tuples[r];
            u64 args = m.run_args[r];
            for (u64 j = 0; j < width; ++j)
            {
                offsets[j] = static_cast<I>(tuples);
                arg_offsets[j] = static_cast<I>(args);
                tuples += counts[j];
                args += counts[j] * arity;
            }
            m.run_tuples[r] = tuples;
            m.run_args[r] = args;
        }
        for (u64 j = 0; j < width; ++j)
            fill_next(first + j);
    }
}
}  // namespace

namespace
{
/// The sequence `history` of a declared history (EncodingSpec::preset_history) over the call's history: its steps are
/// the items, all of them valid without counts, with the fields dt, observed (the masks) and taken (the actions).
void bind_history(const SpecProgram& program, const EncodeInput& in, EncodeScratch::Impl& s)
{
    const HistoryInput& h = in.history;
    const SpecProgram::Input& input = program.inputs.front();
    detail::InputView& v = s.inputs.front();
    v.kind = detail::k_input_sequence;
    v.keep_last = input.keep_last;
    v.num_fields = static_cast<u32>(input.fields.size());
    v.extent = h.masks.layers;
    v.count = h.count;
    v.all_items = h.count ? 0u : 1u;
    s.history_fields.assign(input.fields.size(), nullptr);
    for (usize f = 0; f < input.fields.size(); ++f)
        if (input.fields[f].name == "dt")
            s.history_fields[f] = h.dt;
    v.fields = s.history_fields.data();
    v.masks = h.masks;
    v.schema = h.action_schema;
    v.binding = h.action_binding;
    v.binding_width = h.action_width;
}
}  // namespace

void bind_input_views(const SpecProgram& program, const EncodeInput& in, std::vector<detail::InputView>& views)
{
    const u32 n = static_cast<u32>(program.inputs.size());
    if (in.num_inputs != n || (n != 0 && !in.inputs))
        invalid("the definition has " + std::to_string(n) + " inputs, the call gives " + std::to_string(in.num_inputs) +
                (n != 0 && !in.inputs ? " and no array of them" : ""));
    views.assign(n, detail::InputView{});
    for (u32 k = 0; k < n; ++k)
    {
        const SpecProgram::Input& input = program.inputs[k];
        const InputArrays& a = in.inputs[k];
        detail::InputView& v = views[k];
        const std::string name = "the input '" + input.name + "'";
        v.kind = static_cast<u32>(input.kind);
        const bool present = input.kind == InputKind::StateWords ? a.words != nullptr : a.count != nullptr;
        if (!present && !input.optional)
            invalid(name + " is required: the call does not give it");
        switch (input.kind)
        {
        case InputKind::StateWords:
            if (a.count || a.objects || a.head || a.fields)
                invalid(name + " is state words: it takes words, not counts, objects, heads or fields");
            if (present && a.stride < a.width)
                invalid("the row stride of " + name + " is smaller than its width");
            v.words = a.words;
            v.stride = a.stride;
            v.extent = a.width;
            break;
        case InputKind::ObjectRows:
            if (a.words || a.head || a.fields)
                invalid(name + " is object rows: it takes a count and objects");
            if (!present && a.objects)
                invalid(name + " has objects but no count");
            if (present && a.rows != 0 && !a.objects)
                invalid(name + " has " + std::to_string(a.rows) + " rows but no objects");
            v.arity = input.arity;
            v.count = a.count;
            v.objects = a.objects;
            v.extent = a.rows;
            break;
        case InputKind::Sequence:
            if (a.words || a.objects)
                invalid(name + " is a sequence: it takes a count, its fields and optionally ring heads");
            if (!present && (a.head || a.fields))
                invalid(name + " has fields or heads but no count");
            if (present && a.items != 0 && !input.fields.empty())
            {
                const auto i32_field = [](const SpecProgram::Field& f) { return f.type == FieldType::I32; };
                if (!a.fields && std::ranges::any_of(input.fields, i32_field))
                    invalid(name + " has " + std::to_string(a.items) + " items but no fields");
                for (usize f = 0; f < input.fields.size(); ++f)
                {
                    const std::string field = "the field '" + input.fields[f].name + "' of " + name;
                    switch (input.fields[f].type)
                    {
                    case FieldType::I32:
                        if (!a.fields[f])
                            invalid(field + " is null");
                        break;
                    case FieldType::SignedMasks:
                        if (!a.masks.pos || !a.masks.neg)
                            invalid(field + " needs its positive and negative masks");
                        if ((a.masks.derived_pos == nullptr) != (a.masks.derived_neg == nullptr))
                            invalid(field + " needs both derived masks or neither");
                        if (a.masks.stride < a.items * a.masks.words ||
                            (a.masks.derived_pos && a.masks.derived_stride < a.items * a.masks.derived_words))
                            invalid("the row stride of " + field + " is smaller than its items' words");
                        break;
                    case FieldType::TaggedBinding:
                        if (!a.schema || (!a.binding && a.binding_width != 0))
                            invalid(field + " needs its schemas and bindings");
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
    if (context.declares_history())
    {
        if (in.inputs || in.num_inputs)
            invalid("inputs are given, but the schema binds no relation definition with inputs");
        s.inputs.assign(n, detail::InputView{});
        bind_history(program, in, s);
    }
    else
        bind_input_views(program, in, s.inputs);
    const u32 c = static_cast<u32>(program.collections.size());
    s.collections.assign(c, detail::CollectionView{});
    s.collection_fields.clear();
    for (const SpecProgram::Collection& collection : program.collections)
        for (const SpecProgram::CollectionField& field : collection.fields)
            s.collection_fields.push_back(field.field);
    u32 at = 0;
    for (u32 k = 0; k < c; ++k)
    {
        const SpecProgram::Collection& collection = program.collections[k];
        s.collections[k] = {collection.input, context.custom_collections()[k].entity_role,
                            static_cast<u32>(collection.fields.size()), s.collection_fields.data() + at,
                            collection.history ? 1u : 0u};
        at += static_cast<u32>(collection.fields.size());
    }
    const auto input_driven = [&program](const SpecProgram::Relation& relation)
    {
        const SpecOp op = program.operators[relation.producer].op;
        return op == SpecOp::Rows || op == SpecOp::Items || op == SpecOp::Pairs || op == SpecOp::ItemLiterals ||
               op == SpecOp::ItemActions;
    };
    s.call = {context.custom_view(), s.inputs.data(), n, s.collections.data(), c,
              std::ranges::all_of(program.relations, input_driven) ? 1u : 0u};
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

bool FlatPass::lean_custom(const FlatPass& p)
{
    const EncodingSchema& schema = p.context.schema();
    if (p.declared || p.layered || p.lanes || p.simple || p.evaluate || p.view.num_virtual != 0 || p.starts_stride ||
        p.in.actions || p.in.goal_pos || p.in.goal_derived_pos || p.in.slot_map || p.in.slot_maps ||
        schema.has_goal_complete() || schema.has_targets() || schema.has_history())
        return false;
    for (u32 k = 0; k < p.call.num_collections; ++k)
        if (p.call.collections[k].history)
            return false;
    for (u32 instance = 0; instance < p.view.num_instances; ++instance)
    {
        const detail::InstanceView v = detail::instance_view(p.view, instance);
        if (detail::cell_list(v, false, false).count != 0)
            return false;
        const detail::CustomCells cells = detail::custom_cells(p.call.custom, instance);
        const detail::CustomCellInfo* infos = p.call.custom.info + (cells.cells - p.call.custom.cells);
        for (u32 i = 0; i < cells.count; ++i)
            if (detail::is_item_op(cells.cells[i].op) || infos[i].target_group != detail::k_no_target_group ||
                (infos[i].flags & detail::k_cell_auxiliary) != 0u)
                return false;
    }
    return true;
}

void count_lean_range(const FlatPass& p, u32 t)
{
    const auto [lo, hi] = ThreadPool::slice(p.graphs, t, p.members);
    Member& m = p.s.members[t];
    m.totals.assign(hi - lo, detail::GraphTotals{});
    m.entities = m.tuples = m.args = m.targets = m.history = m.numeric = 0;
    m.bad_id = m.narrow = m.bad_bits = m.narrow_goal = m.bad_goal_bits = m.bad_constants = k_none;
    m.narrow_subgoals = m.bad_subgoal_bits = m.narrow_history = m.bad_history_bits = m.bad_history_count = k_none;
    m.bad_history_action = k_none;
    m.bad_slice = m.bad_action_order = m.bad_action_label = m.omitted = k_none;
    m.custom_totals.assign(hi - lo, detail::CustomTotals{0, 0, 0, 0, 0});
    m.collection_totals.assign(p.call.num_collections, 0);
    m.bad_input = k_none;
    if (p.relation_major)
        m.tally.assign(p.R, 0);
    // room for the custom counts of every graph, cut to the used entries at the end
    u32 most = 0;
    for (u32 instance = 0; instance < p.view.num_instances; ++instance)
        most = std::max(most, detail::custom_cells(p.call.custom, instance).count);
    m.cell_counts.resize((hi - lo) * most);
    u64 used = 0;
    InstanceViews views(p.view);
    for (u64 g = lo; g < hi; ++g)
    {
        const i32 id = p.in.task_ids ? p.in.task_ids[g] : 0;
        if (id < 0 || static_cast<u32>(id) >= p.view.num_instances)
        {
            m.bad_id = std::min(m.bad_id, g);
            continue;
        }
        const u32 instance = static_cast<u32>(id);
        const detail::InstanceView& v = views.of(instance);
        if (detail::row_validity(v, p.in.states.words, false, 0, false, 0) != detail::RowValidity::Valid)
        {
            m.narrow = std::min(m.narrow, g);
            continue;
        }
        if (refuse_inputs(p.call, v, g))
        {
            m.bad_input = std::min(m.bad_input, g);
            continue;
        }
        const detail::RowInput input{p.in.states.row(g), p.derived_of(g, v)};
        detail::GraphTotals& totals = m.totals[g - lo];
        totals = detail::empty_totals();
        detail::finish_totals<false>(totals, v, input);
        const bool custom_empty = detail::custom_graph_empty(p.call, g);
        const detail::CustomCells custom =
            custom_empty ? detail::CustomCells{nullptr, 0u, 0u} : detail::custom_cells(p.call.custom, instance);
        u32* counts = m.cell_counts.data() + used;
        if (!custom_empty)
        {
            detail::BoundItems bound;
            bound.input = detail::k_unbound;
            m.custom_totals[g - lo] =
                detail::count_custom_graph<false>(totals, p.call, instance, v, input, g, counts, nullptr, bound);
            used += custom.count;
        }
        if (totals.flags & (detail::k_graph_bad_row | detail::k_graph_omitted_literal))
        {
            if (totals.flags & detail::k_graph_bad_row)
                m.bad_bits = std::min(m.bad_bits, g);
            else if (g < m.omitted)
            {
                m.omitted = g;
                m.omitted_fault = detail::omitted_input_fault(p.context, instance, input, "row " + std::to_string(g));
            }
            continue;
        }
        m.entities += totals.entities;
        if (custom_empty)
            continue;
        const detail::CustomTotals& sizes = m.custom_totals[g - lo];
        m.entities = detail::add_saturated(m.entities, sizes.entities);
        m.tuples = detail::add_saturated(m.tuples, sizes.tuples);
        m.args = detail::add_saturated(m.args, sizes.args);
        m.targets += sizes.targets;
        for (u32 k = 0; k < p.call.num_collections; ++k)
            m.collection_totals[k] += detail::sequence_window(p.call.inputs[p.call.collections[k].input], g).used;
        if (p.relation_major)
            for (u32 i = 0; i < custom.count; ++i)
                m.tally[custom.cells[i].relation] += counts[i];
    }
    m.cell_counts.resize(used);
}

void count_custom_range(const FlatPass& p, u32 t)
{
    if (p.lean)
        count_lean_range(p, t);
    else if (p.lanes)
        p.layered ? count_range<true, true, true>(p, t) : count_range<false, true, true>(p, t);
    else
        p.layered ? count_range<true, false, true>(p, t) : count_range<false, false, true>(p, t);
}

void fill_custom(const FlatPass& p, const FlatBuffers& work, const FlatBuffers& out, IndexType index, ThreadPool& pool)
{
    const auto fill = [&]<class I>(I)
    {
        // a preset's history steps write the history arrays, the definition's collections their own
        std::vector<CollectionOut<I>> collections(p.call.num_collections);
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
            [&p, &work, &collections](u32 t)
            {
                if (p.lean)
                    fill_custom_range<I, false, false, true>(p, work, collections, t);
                else if (p.lanes)
                    p.layered ? fill_custom_range<I, true, true>(p, work, collections, t)
                              : fill_custom_range<I, false, true>(p, work, collections, t);
                else
                    p.layered ? fill_custom_range<I, true, false>(p, work, collections, t)
                              : fill_custom_range<I, false, false>(p, work, collections, t);
            });
    };
    if (index == IndexType::I64)
        fill(i64{});
    else
        fill(i32{});
}
}  // namespace mymyr::encoding::detail
