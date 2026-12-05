// The lean passes of a custom schema on the CPU (lean.hpp): the graphs have no native part beyond their objects, and
// each custom cell runs the routines the lean program resolved for it when the context was built.

#include "encode_range.hpp"

#include <algorithm>
#include <limits>
#include <memory>
#include <type_traits>
#include <vector>

namespace mymyr::encoding::detail
{
namespace
{
// ------------------------------------------------------------------------------------------------ the routines

/// The mask operators: the bits of the first source, those the second does not have, those both have.
enum class MaskOp : u32
{
    Facts,
    Difference,
    Intersection,
};

template<MaskOp Op>
inline u64 mask_word(const u64* a, const u64* b, u32 w)
{
    if constexpr (Op == MaskOp::Facts)
        return a[w];
    else if constexpr (Op == MaskOp::Difference)
        return a[w] & ~b[w];
    else
        return a[w] & b[w];
}

template<MaskOp Op>
u32 count_mask(const LeanCell& c, const LeanGraph& x)
{
    const u64* a = x.sources[c.source];
    const u64* b = x.sources[c.source2];
    u32 n = popcount64(mask_word<Op>(a, b, c.w0) & c.m0);
    if (c.w1 == c.w0)
        return n;
    for (u32 w = c.w0 + 1u; w < c.w1; ++w)
        n += popcount64(mask_word<Op>(a, b, w));
    return n + popcount64(mask_word<Op>(a, b, c.w1) & c.m1);
}

u32 count_static(const LeanCell& c, const LeanGraph&) { return c.b - c.a; }

/// Rows and Items: the input's live rows or retained items.
u32 count_items(const LeanCell& c, const LeanGraph& x) { return x.items[c.operand]; }

u32 count_pairs(const LeanCell& c, const LeanGraph& x) { return pair_count(x.items[c.operand], c.a, c.b); }

u32 count_general(const LeanCell& c, const LeanGraph& x)
{
    const RowInput row{x.atoms, x.derived};
    return custom_cell_count(x.call->custom.cells[c.cell], row, x.call->inputs, x.g);
}

/// The layouts of an object cell's tuples: K = 1 ... 4 the first K objects of the row in column order, k_columns + N
/// the N <= k_lean_columns columns c.columns, 0 the column slots[k].column of each of the cell's slots.
inline constexpr u32 k_columns = 16;

/// The layout K of a cell's tuples as the routines read it once per cell and graph: the slot columns of layout
/// k_columns + N, the slots of layout 0. Held in locals, the columns stay in registers while the tuples are written.
template<u32 K>
struct Layout
{
    u32 columns[K > k_columns ? K - k_columns : 1];
    u32 arity;
    const CustomSlot* slots;

    Layout(const LeanCell& c, const CustomSlot* cell_slots) : columns{}, arity(c.arity), slots(cell_slots)
    {
        if constexpr (K > k_columns)
            for (u32 k = 0; k < K - k_columns; ++k)
                columns[k] = c.columns[k];
    }
};

/// Writes one tuple of the objects `row` (instance-local ids) in layout K and returns the position after it. The
/// objects are read before the first write: the destination may alias the rows.
template<class I, u32 K>
inline I* put_objects(I* dst, const i32* row, u64 base, const Layout<K>& l)
{
    if constexpr (K > k_columns)
    {
        I tuple[K - k_columns];
        for (u32 k = 0; k < K - k_columns; ++k)
            tuple[k] = static_cast<I>(base + static_cast<u64>(row[l.columns[k]]));
        for (u32 k = 0; k < K - k_columns; ++k)
            dst[k] = tuple[k];
        return dst + (K - k_columns);
    }
    else if constexpr (K != 0)
    {
        I tuple[K];
        for (u32 k = 0; k < K; ++k)
            tuple[k] = static_cast<I>(base + static_cast<u64>(row[k]));
        for (u32 k = 0; k < K; ++k)
            dst[k] = tuple[k];
        return dst + K;
    }
    else
    {
        for (u32 k = 0; k < l.arity; ++k)
            dst[k] = static_cast<I>(base + static_cast<u64>(row[l.slots[k].column]));
        return dst + l.arity;
    }
}

template<class I, u32 K, MaskOp Op>
void fill_mask(const LeanCell& c, const LeanGraph& x, u32, I* dst)
{
    const InstanceView& v = *x.v;
    const u64 A = v.max_arity, base = x.entity_base;
    const i32* table = c.source == k_words_derived ? v.derived_args : v.slot_args;
    const Layout<K> layout(c, x.call->custom.slots + c.projection);
    const u64* a = x.sources[c.source];
    const u64* b = x.sources[c.source2];
    const auto emit = [&](u64 bits, u32 w)
    {
        const i32* rows = table + static_cast<u64>(w) * 64u * A;
        for (; bits; bits &= bits - 1u)
            dst = put_objects<I, K>(dst, rows + lowest_bit64(bits) * A, base, layout);
    };
    emit(mask_word<Op>(a, b, c.w0) & c.m0, c.w0);
    if (c.w1 == c.w0)
        return;
    for (u32 w = c.w0 + 1u; w < c.w1; ++w)
        emit(mask_word<Op>(a, b, w), w);
    emit(mask_word<Op>(a, b, c.w1) & c.m1, c.w1);
}

template<class I, u32 K>
void fill_static(const LeanCell& c, const LeanGraph& x, u32 n, I* dst)
{
    const u64 A = x.v->max_arity;
    const Layout<K> layout(c, x.call->custom.slots + c.projection);
    const i32* rows = x.v->static_args + static_cast<u64>(c.a) * A;
    for (u32 s = 0; s < n; ++s, rows += A)
        dst = put_objects<I, K>(dst, rows, x.entity_base, layout);
}

template<class I, u32 K>
void fill_rows(const LeanCell& c, const LeanGraph& x, u32 n, I* dst)
{
    const InputView& in = x.call->inputs[c.operand];
    const Layout<K> layout(c, x.call->custom.slots + c.projection);
    const i32* objects = in.objects + x.g * in.extent * in.arity;
    for (u32 r = 0; r < n; ++r, objects += in.arity)
        dst = put_objects<I, K>(dst, objects, x.entity_base, layout);
}

template<class I>
void fill_items(const LeanCell& c, const LeanGraph& x, u32 n, I* dst)
{
    const u64 first = x.collection_base[c.collection];
    for (u32 j = 0; j < n; ++j)
        dst[j] = static_cast<I>(first + j);
}

template<class I>
void fill_pairs(const LeanCell& c, const LeanGraph& x, u32 n, I* dst)
{
    const u64 left = x.collection_base[c.collection] + c.a, right = x.collection_base[c.collection] + c.b;
    for (u32 j = 0; j < n; ++j, dst += 2)
    {
        dst[0] = static_cast<I>(left + j);
        dst[1] = static_cast<I>(right + j);
    }
}

template<class I>
void fill_general(const LeanCell& c, const LeanGraph& x, u32, I* dst)
{
    const RowInput row{x.atoms, x.derived};
    (void)fill_custom_cell<I>(x.call->custom.cells[c.cell], x.call->custom.slots + c.projection, *x.v, row,
                              x.call->inputs, x.g, x.entity_base, x.collection_base, dst);
}

/// The fill of an object cell (facts, rows) with operator `op` and layout K (put_objects).
template<class I, u32 K>
LeanFill<I> object_fill(CustomOp op)
{
    switch (op)
    {
    case CustomOp::FluentFacts:
    case CustomOp::DerivedFacts:
    case CustomOp::InputFacts: return &fill_mask<I, K, MaskOp::Facts>;
    case CustomOp::Difference: return &fill_mask<I, K, MaskOp::Difference>;
    case CustomOp::Intersection: return &fill_mask<I, K, MaskOp::Intersection>;
    case CustomOp::StaticFacts: return &fill_static<I, K>;
    case CustomOp::Rows: return &fill_rows<I, K>;
    default: return &fill_general<I>;
    }
}

template<class I>
LeanFill<I> object_fill(CustomOp op, u32 K)
{
    switch (K)
    {
    case 1: return object_fill<I, 1>(op);
    case 2: return object_fill<I, 2>(op);
    case 3: return object_fill<I, 3>(op);
    case 4: return object_fill<I, 4>(op);
    case k_columns + 1: return object_fill<I, k_columns + 1>(op);
    case k_columns + 2: return object_fill<I, k_columns + 2>(op);
    case k_columns + 3: return object_fill<I, k_columns + 3>(op);
    case k_columns + 4: return object_fill<I, k_columns + 4>(op);
    case k_columns + 5: return object_fill<I, k_columns + 5>(op);
    case k_columns + 6: return object_fill<I, k_columns + 6>(op);
    case k_columns + 7: return object_fill<I, k_columns + 7>(op);
    case k_columns + 8: return object_fill<I, k_columns + 8>(op);
    default: return object_fill<I, 0>(op);
    }
}

/// The lean cell of custom cell `c` (index `index` of the view's cells) with the slots `slots`.
LeanCell lean_cell(const CustomCell& c, const CustomSlot* slots, u32 index)
{
    LeanCell l{};
    l.count = &count_general;
    l.fill32 = &fill_general<i32>;
    l.fill64 = &fill_general<i64>;
    l.relation = c.relation;
    l.arity = c.arity;
    l.cell = index;
    l.projection = c.projection;
    l.source = l.source2 = k_words_fluent;
    l.a = c.a;
    l.b = c.b;
    l.operand = c.operand;
    const CustomKernel kernel = custom_kernel(c.op, slots, c.arity);
    u32 objects = kernel <= CustomKernel::Objects4 ? static_cast<u32>(kernel) + 1u : 0u;
    if (kernel == CustomKernel::Projection && c.arity <= k_lean_columns &&
        std::all_of(slots, slots + c.arity, [](const CustomSlot& slot) { return slot.kind == k_slot_object && slot.column < 256u; }))
    {
        objects = k_columns + c.arity;
        for (u32 k = 0; k < c.arity; ++k)
            l.columns[k] = static_cast<u8>(slots[k].column);
    }
    const bool written = kernel != CustomKernel::Empty;
    const CustomOp op = static_cast<CustomOp>(c.op);
    const auto object_cell = [&](LeanCount count)
    {
        l.count = count;
        l.fill32 = object_fill<i32>(op, objects);
        l.fill64 = object_fill<i64>(op, objects);
    };
    switch (op)
    {
    case CustomOp::FluentFacts:
    case CustomOp::DerivedFacts:
    case CustomOp::InputFacts:
    case CustomOp::Difference:
    case CustomOp::Intersection:
        if (!written || c.a >= c.b)
            break;
        l.source = op == CustomOp::FluentFacts ? k_words_fluent : op == CustomOp::DerivedFacts ? k_words_derived
                                                                                                : c.operand;
        l.source2 = op == CustomOp::Difference || op == CustomOp::Intersection ? c.operand2 : l.source;
        l.w0 = c.a >> 6;
        l.w1 = (c.b - 1u) >> 6;
        l.m0 = ~u64{0} << (c.a & 63u);
        l.m1 = ~u64{0} >> (63u - ((c.b - 1u) & 63u));
        if (l.w0 == l.w1)
            l.m0 = l.m1 = l.m0 & l.m1;
        object_cell(op == CustomOp::Difference     ? &count_mask<MaskOp::Difference>
                    : op == CustomOp::Intersection ? &count_mask<MaskOp::Intersection>
                                                   : &count_mask<MaskOp::Facts>);
        break;
    case CustomOp::StaticFacts:
        if (written)
            object_cell(&count_static);
        break;
    case CustomOp::Rows:
        if (written)
            object_cell(&count_items);
        break;
    case CustomOp::Items:
        if (kernel == CustomKernel::Item)
        {
            l.collection = slots[0].collection;
            l.count = &count_items;
            l.fill32 = &fill_items<i32>;
            l.fill64 = &fill_items<i64>;
        }
        break;
    case CustomOp::Pairs:
        if (kernel == CustomKernel::LeftRight)
        {
            l.collection = slots[0].collection;
            l.count = &count_pairs;
            l.fill32 = &fill_pairs<i32>;
            l.fill64 = &fill_pairs<i64>;
        }
        break;
    default: break;
    }
    return l;
}

// ------------------------------------------------------------------------------------------------ the inputs

/// Binds the call's inputs for member `m`'s graphs: the word sources of a missing state-words input and the items of an
/// input without counts (the same in every graph), and the inputs whose rows change with the graph (lean_words,
/// lean_counted). Returns whether an input without counts has items (then no graph is empty).
bool bind_lean_call(const FlatPass& p, Member& m)
{
    const SpecCall& call = p.call;
    m.lean_sources.assign(k_words_input + call.num_inputs, p.lean->zeros.data());
    m.lean_items.assign(call.num_inputs, 0u);
    m.lean_words.clear();
    m.lean_counted.clear();
    bool live = false;
    for (u32 k = 0; k < call.num_inputs; ++k)
    {
        const InputView& in = call.inputs[k];
        if (in.kind == k_input_words)
        {
            if (in.words)
                m.lean_words.push_back(k);
        }
        else if (in.count)
            m.lean_counted.push_back(k);
        else
        {
            const u32 n = input_items(in, 0);
            live = live || n != 0u;
            m.lean_items[k] = in.kind == k_input_rows ? n : std::min(n, in.keep_last);
        }
    }
    return live;
}

/// Whether the inputs of graph g can be read for its instance `v`: input_fault finds none of them invalid. The state
/// words and object rows are checked inline, the objects of the live rows as one run.
bool lean_inputs_valid(const SpecCall& call, const Member& m, const InstanceView& v, u64 g)
{
    for (const u32 k : m.lean_words)
    {
        const InputView& in = call.inputs[k];
        if (in.extent < v.words || any_bit_from(in.words + g * in.stride, v.words, v.fluent_slots))
            return false;
    }
    for (const u32 k : m.lean_counted)
    {
        const InputView& in = call.inputs[k];
        if (in.kind != k_input_rows)
        {
            u64 row = 0;
            u32 column = 0;
            if (input_fault(in, v, g, row, column) != InputFault::Valid)
                return false;
            continue;
        }
        const i32 count = in.count[g];
        if (count < 0 || static_cast<u64>(count) > in.extent)
            return false;
        const i32* objects = in.objects + g * in.extent * in.arity;
        const u64 n = static_cast<u64>(count) * in.arity;
        u32 largest = 0;  // a negative id reads as a large one
        for (u64 j = 0; j < n; ++j)
            largest = std::max(largest, static_cast<u32>(objects[j]));
        if (n != 0u && largest >= v.num_objects)
            return false;
    }
    return true;
}

/// The word sources of graph g: its fluent and derived words and the rows of the state-words inputs given.
inline void bind_lean_sources(const SpecCall& call, Member& m, const u64* atoms, const u64* derived,
                              const u64* zeros, u64 g)
{
    const u64** sources = m.lean_sources.data();
    sources[k_words_fluent] = atoms;
    sources[k_words_derived] = derived ? derived : zeros;
    for (const u32 k : m.lean_words)
    {
        const InputView& in = call.inputs[k];
        sources[k_words_input + k] = in.words + g * in.stride;
    }
}

/// The items of graph g of the inputs with counts (valid); returns whether one of them has a live row or item.
inline bool bind_lean_items(const SpecCall& call, Member& m, u64 g)
{
    bool live = false;
    for (const u32 k : m.lean_counted)
    {
        const InputView& in = call.inputs[k];
        const u32 count = static_cast<u32>(in.count[g]);
        live = live || count != 0u;
        m.lean_items[k] = in.kind == k_input_rows ? count : std::min(count, in.keep_last);
    }
    return live;
}

/// Writes the entities of graph g's collections (their items bound: bind_lean_items) from entity `base` on, like
/// fill_collections: per collection its offsets, entities and fields, each field copied as the one or two runs of
/// slots its retained items occupy.
template<class I>
void fill_lean_collections(const SpecCall& call, Member& m, u64 g, u64 base,
                           const CollectionOut<I>* collections, const GraphOut<I>& out)
{
    const i32* const* fields_in = m.lean_fields_in.data();
    i32* const* fields_out = m.lean_fields_out.data();
    for (u32 k = 0; k < call.num_collections; ++k)
    {
        const CollectionView& collection = call.collections[k];
        const InputView& in = call.inputs[collection.input];
        const CollectionOut<I>& c = collections[k];
        const u64 position = m.collection_run[k];
        const u32 used = m.lean_items[collection.input];
        const SequenceWindow w{used, input_items(in, g) - used};
        m.collection_base[k] = base;
        c.offsets[g] = static_cast<I>(position);
        if (out.entity_role)
        {
            std::fill_n(out.entity_role + base, used, static_cast<u8>(collection.role));
            for (u32 j = 0; j < used; ++j)
                out.entity_ref[base + j] = static_cast<I>(w.start + j);
        }
        for (u32 j = 0; j < used; ++j)
            c.entity[position + j] = static_cast<I>(base + j);
        const ItemRun run = item_run(in, g, w);
        for (u32 f = 0; f < collection.num_fields; ++f)
        {
            const i32* items = fields_in[f] + g * in.extent;
            i32* dst = fields_out[f] + position;
            std::copy_n(items + run.first, run.wrap, dst);
            std::copy_n(items, used - run.wrap, dst + run.wrap);
        }
        fields_in += collection.num_fields;
        fields_out += collection.num_fields;
        m.collection_run[k] = position + used;
        base += used;
    }
}
}  // namespace

// ------------------------------------------------------------------------------------------------ the program

bool FlatPass::lean_custom(const FlatPass& p)
{
    return p.context.lean_program() && !p.layered && !p.lanes && !p.simple && !p.evaluate && !p.starts_stride &&
           !p.in.actions && !p.in.goal_pos && !p.in.goal_derived_pos && !p.in.slot_map && !p.in.slot_maps;
}

std::shared_ptr<const LeanProgram> build_lean_program(const EncodingContext& context)
{
    const EncodingSchema& schema = context.schema();
    if (schema.has_goal_complete() || schema.has_targets() || schema.has_history())
        return nullptr;
    for (const SpecProgram::Collection& collection : context.program()->collections)
        if (collection.history)
            return nullptr;
    const ContextView view = context.view();
    if (view.num_virtual != 0)
        return nullptr;
    const CustomView custom = context.custom_view();
    auto lean = std::make_shared<LeanProgram>();
    lean->first.reserve(view.num_instances + 1u);
    lean->first.push_back(0);
    lean->derived.reserve(view.num_instances);
    u32 widest = 1;
    for (u32 instance = 0; instance < view.num_instances; ++instance)
    {
        const InstanceView v = instance_view(view, instance);
        if (cell_list(v, false, false).count != 0)
            return nullptr;
        widest = std::max({widest, v.words, v.derived_words});
        const CustomCells cells = custom_cells(custom, instance);
        for (u32 i = 0; i < cells.count; ++i)
        {
            const CustomCell& c = cells.cells[i];
            const CustomCellInfo& info = cell_info(custom, c);
            if (is_item_op(c.op) || info.target_group != k_no_target_group || (info.flags & k_cell_auxiliary) != 0u)
                return nullptr;
            lean->cells.push_back(lean_cell(c, custom.slots + c.projection, static_cast<u32>(&c - custom.cells)));
        }
        lean->first.push_back(static_cast<u32>(lean->cells.size()));
        lean->derived.push_back(reads_derived(v, false, false) ? 1u : 0u);
        lean->most_cells = std::max(lean->most_cells, cells.count);
    }
    lean->zeros.assign(widest, 0);
    return lean;
}

// ------------------------------------------------------------------------------------------------ the passes

void count_lean_range(const FlatPass& p, u32 t)
{
    const auto [lo, hi] = ThreadPool::slice(p.graphs, t, p.members);
    Member& m = p.s.members[t];
    const LeanProgram& lean = *p.lean;
    m.entities = m.tuples = m.args = m.targets = m.history = m.numeric = 0;
    m.bad_id = m.narrow = m.bad_bits = m.narrow_goal = m.bad_goal_bits = m.bad_constants = k_none;
    m.narrow_subgoals = m.bad_subgoal_bits = m.narrow_history = m.bad_history_bits = m.bad_history_count = k_none;
    m.bad_history_action = k_none;
    m.bad_slice = m.bad_action_order = m.bad_action_label = m.omitted = k_none;
    m.custom_totals.assign(hi - lo, CustomTotals{0, 0, 0, 0, 0});
    m.collection_totals.assign(p.call.num_collections, 0);
    m.bad_input = k_none;
    if (p.relation_major)
        m.tally.assign(p.R, 0);
    // a graph is empty when the definition is input driven and none of its inputs has a row or item in it
    const bool always = bind_lean_call(p, m) || !p.call.input_driven;
    // room for the custom counts of every graph, cut to the used entries at the end
    m.cell_counts.resize((hi - lo) * lean.most_cells);
    u64 used = 0;
    LeanGraph x{m.lean_sources.data(), m.lean_items.data(), nullptr, &p.call, 0, nullptr, nullptr, 0, nullptr};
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
        const InstanceView& v = views.of(instance);
        if (p.in.states.words < v.words)
        {
            m.narrow = std::min(m.narrow, g);
            continue;
        }
        if (!lean_inputs_valid(p.call, m, v, g))
        {
            m.bad_input = std::min(m.bad_input, g);
            continue;
        }
        const u64* atoms = p.in.states.row(g);
        const u64* derived = lean.derived[instance] ? p.derived_of(g, v) : nullptr;
        if (any_bit_from(atoms, v.words, v.fluent_slots) ||
            (derived && any_bit_from(derived, v.derived_words, v.derived_slots)))
        {
            m.bad_bits = std::min(m.bad_bits, g);
            continue;
        }
        m.entities += v.num_objects;
        if (!bind_lean_items(p.call, m, g) && !always)
            continue;
        bind_lean_sources(p.call, m, atoms, derived, lean.zeros.data(), g);
        x.v = &v;
        x.g = g;
        x.atoms = atoms;
        x.derived = derived;
        const LeanCell* cells = lean.cells.data() + lean.first[instance];
        const u32 count = lean.first[instance + 1] - lean.first[instance];
        u32* counts = m.cell_counts.data() + used;
        used += count;
        u64 tuples = 0, args = 0;
        for (u32 i = 0; i < count; ++i)
        {
            const u32 n = cells[i].count(cells[i], x);
            counts[i] = n;
            tuples += n;
            args += static_cast<u64>(n) * cells[i].arity;
        }
        u64 entities = 0;
        for (u32 k = 0; k < p.call.num_collections; ++k)
        {
            const u32 n = m.lean_items[p.call.collections[k].input];
            entities += n;
            m.collection_totals[k] += n;
        }
        m.custom_totals[g - lo] = CustomTotals{tuples, args, entities, 0, 1u};
        m.entities = add_saturated(m.entities, entities);
        m.tuples = add_saturated(m.tuples, tuples);
        m.args = add_saturated(m.args, args);
        if (p.relation_major)
            for (u32 i = 0; i < count; ++i)
                m.tally[cells[i].relation] += counts[i];
    }
    m.cell_counts.resize(used);
}

template<class I>
void fill_lean_range(const FlatPass& p, const FlatBuffers& b, const CollectionOut<I>* collections, u32 t)
{
    const auto [lo, hi] = ThreadPool::slice(p.graphs, t, p.members);
    const LeanProgram& lean = *p.lean;
    const GraphOut<I> out{p.graphs,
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
    u64 entity = m.entity_start, tuple = m.tuple_start, arg = m.arg_start;
    const u64 target = m.target_start;  // a lean graph has no target
    m.collection_run = m.collection_start;
    m.collection_base.resize(p.call.num_collections);
    // the count pass of this call bound the member's sources and items; a graph rebinds only what it changes
    if (m.lean_sources.size() != k_words_input + p.call.num_inputs)
        (void)bind_lean_call(p, m);
    m.lean_fields_in.clear();
    m.lean_fields_out.clear();
    for (u32 k = 0; k < p.call.num_collections; ++k)
    {
        const CollectionView& collection = p.call.collections[k];
        for (u32 f = 0; f < collection.num_fields; ++f)
        {
            m.lean_fields_in.push_back(p.call.inputs[collection.input].fields[collection.fields[f]]);
            m.lean_fields_out.push_back(collections[k].fields[f]);
        }
    }
    LeanGraph x{m.lean_sources.data(), m.lean_items.data(), nullptr, &p.call, 0, nullptr, nullptr, 0,
                m.collection_base.data()};
    InstanceViews views(p.view);
    const u32 R = p.R;
    const u32* counts = m.cell_counts.data();
    // fills graph g and moves past its counts
    const auto fill = [&]<bool RelationMajor>(u64 g)
    {
        const u32 instance = p.instance_of(g);
        const InstanceView& v = views.of(instance);
        const CustomTotals& sizes = m.custom_totals[g - lo];
        const u64* atoms = p.in.states.row(g);
        const u64* derived = lean.derived[instance] ? p.derived_of(g, v) : nullptr;
        entity_offsets[g] = static_cast<I>(entity);
        b.task_ids[g] = p.in.task_ids ? p.in.task_ids[g] : 0;
        out.num_objects[g] = static_cast<I>(v.num_objects);
        if (out.goal_complete)
            out.goal_complete[g] = static_cast<u8>(goal_is_complete(v, RowInput{atoms, derived}));
        if (out.target_offsets)
            out.target_offsets[g] = static_cast<I>(target);
        fill_objects<I>(0, v.num_objects, entity, out);
        I* relation_counts = out.relation_counts ? out.relation_counts + g * R : nullptr;
        I* offsets = out.relation_offsets + g * R;
        I* arg_offsets = out.relation_arg_offsets + g * R;
        u32 r = 0;
        u64 tuples = tuple, args = arg;  // graph-major: the next cell's first tuple and argument
        // the segments from r up to `relation` are empty
        const auto gap = [&](u32 relation)
        {
            for (; r < relation; ++r)
            {
                if constexpr (!RelationMajor)
                {
                    offsets[r] = static_cast<I>(tuples);
                    arg_offsets[r] = static_cast<I>(args);
                }
                if (relation_counts)
                    relation_counts[r] = static_cast<I>(0);
            }
        };
        if (!sizes.present)
            for (u32 k = 0; k < p.call.num_collections; ++k)
                collections[k].offsets[g] = static_cast<I>(m.collection_run[k]);
        else
        {
            if (p.call.num_collections)
            {
                (void)bind_lean_items(p.call, m, g);
                fill_lean_collections<I>(p.call, m, g, entity + v.num_objects, collections, out);
            }
            bind_lean_sources(p.call, m, atoms, derived, lean.zeros.data(), g);
            x.v = &v;
            x.g = g;
            x.atoms = atoms;
            x.derived = derived;
            x.entity_base = entity;
            const LeanCell* cells = lean.cells.data() + lean.first[instance];
            const u32 count = lean.first[instance + 1] - lean.first[instance];
            for (u32 i = 0; i < count; ++i)
            {
                const u32 n = counts[i];
                if (n == 0u)
                    continue;
                const LeanCell& c = cells[i];
                gap(c.relation);
                I* dst;
                if constexpr (RelationMajor)
                    dst = out.relation_args +
                          static_cast<u64>(out.relation_arg_offsets[static_cast<u64>(c.relation) * p.graphs + g]);
                else
                {
                    offsets[c.relation] = static_cast<I>(tuples);
                    arg_offsets[c.relation] = static_cast<I>(args);
                    dst = out.relation_args + args;
                }
                if constexpr (std::is_same_v<I, i32>)
                    c.fill32(c, x, n, dst);
                else
                    c.fill64(c, x, n, dst);
                if (relation_counts)
                    relation_counts[c.relation] = static_cast<I>(n);
                tuples += n;
                args += static_cast<u64>(n) * c.arity;
                r = c.relation + 1u;
            }
            counts += count;
        }
        gap(R);
        entity += v.num_objects + sizes.entities;
        tuple += sizes.tuples;
        arg += sizes.args;
    };
    if (!p.relation_major)
    {
        for (u64 g = lo; g < hi; ++g)
            fill.template operator()<false>(g);
        return;
    }
    m.run_tuples = m.start_tuples;
    m.run_args = m.start_args;
    m.tile_counts.resize(R * k_scan_tile);
    for (u64 first = lo; first < hi; first += k_scan_tile)
    {
        const u64 width = std::min(k_scan_tile, hi - first);
        // the tile's counts, relation by relation (a relation without a cell in a graph has count 0): the first
        // `width` of each relation's run
        for (u32 r = 0; r < R; ++r)
            std::fill_n(m.tile_counts.data() + r * k_scan_tile, width, 0u);
        const u32* next = counts;
        for (u64 j = 0; j < width; ++j)
        {
            if (!m.custom_totals[first + j - lo].present)
                continue;
            const u32 instance = p.instance_of(first + j);
            const LeanCell* cells = lean.cells.data() + lean.first[instance];
            const u32 count = lean.first[instance + 1] - lean.first[instance];
            for (u32 i = 0; i < count; ++i)
                m.tile_counts[cells[i].relation * k_scan_tile + j] = next[i];
            next += count;
        }
        // the exclusive scan in segment order r * G + g, written in runs of `width` per relation
        for (u32 r = 0; r < R; ++r)
        {
            I* offsets = out.relation_offsets + r * p.graphs + first;
            I* arg_offsets = out.relation_arg_offsets + r * p.graphs + first;
            const u32* tile = m.tile_counts.data() + r * k_scan_tile;
            const u64 arity = p.s.arity[r];
            u64 tuples = m.run_tuples[r];
            u64 args = m.run_args[r];
            for (u64 j = 0; j < width; ++j)
            {
                offsets[j] = static_cast<I>(tuples);
                arg_offsets[j] = static_cast<I>(args);
                tuples += tile[j];
                args += tile[j] * arity;
            }
            m.run_tuples[r] = tuples;
            m.run_args[r] = args;
        }
        for (u64 j = 0; j < width; ++j)
            fill.template operator()<true>(first + j);
    }
}

template void fill_lean_range<i32>(const FlatPass&, const FlatBuffers&, const CollectionOut<i32>*, u32);
template void fill_lean_range<i64>(const FlatPass&, const FlatBuffers&, const CollectionOut<i64>*, u32);

// ------------------------------------------------------------------------------------------------ one graph

bool LeanSingle::applies(const EncodingContext& context, const EncodeInput& in) noexcept
{
    const rl::StateBatchView& states = in.states;
    const LeanProgram* lean = context.lean_program();
    if (!lean || states.rows != 1 || !states.data || states.numeric_words != 0 || context.table().numeric_words() != 0 ||
        (states.stride != 0 && states.stride < states.words))
        return false;
    if (in.derived ? in.derived_stride < context.max_derived_words() : context.max_derived_words() != 0)
        return false;
    if (in.goal_pos || in.goal_neg || in.goal_derived_pos || in.goal_derived_neg || in.goal_constants.rows ||
        in.subgoal_constants.rows || in.subgoals.layers != 0 || in.history.masks.layers != 0 || in.history.count ||
        in.history.action_schema || in.actions || in.slot_map || in.slot_maps || in.horizon.graphs != 0 ||
        in.horizon.node_offsets || in.horizon.nodes.rows != 0)
        return false;
    const EncodingSchema& schema = context.schema();
    if (context.history_blocks() || schema.has_horizon() || schema.emits_simple() || !schema.emits_relations())
        return false;
    const SpecProgram& program = *context.program();
    return program.inputs.size() <= k_inputs && program.collections.size() <= k_collections;
}

LeanSingle::LeanSingle(const EncodingContext& context, const EncodeInput& in, EncodeScratch::Impl& s)
    : m_context(context), m_in(in), m_s(s), m_lean(*context.lean_program())
{
    s.counted = false;
    bind_inputs(context, in, s);
    const SpecCall& call = s.call;
    u64 items[k_inputs];
    for (u32 k = 0; k < call.num_inputs; ++k)
        items[k] = std::min<u64>(call.inputs[k].extent, call.inputs[k].keep_last);
    context.check_counters(0, 0, 0, {items, call.num_inputs});
    m_num_collections = call.num_collections;
}

bool LeanSingle::count()
{
    const SpecCall& call = m_s.call;
    const ContextView& view = m_context.view();
    const i32 id = m_in.task_ids ? m_in.task_ids[0] : 0;
    if (id < 0 || static_cast<u32>(id) >= view.num_instances)
        return false;
    m_instance = static_cast<u32>(id);
    m_v = instance_view(view, m_instance);
    const InstanceView& v = m_v;
    if (m_in.states.words < v.words)
        return false;
    m_atoms = m_in.states.data;
    m_derived = m_lean.derived[m_instance] ? m_in.derived : nullptr;
    if (any_bit_from(m_atoms, v.words, v.fluent_slots) ||
        (m_derived && any_bit_from(m_derived, v.derived_words, v.derived_slots)))
        return false;
    // the inputs: their word sources and items, each checked as input_fault does
    const u64* zeros = m_lean.zeros.data();
    m_sources[k_words_fluent] = m_atoms;
    m_sources[k_words_derived] = m_derived ? m_derived : zeros;
    bool live = false;
    for (u32 k = 0; k < call.num_inputs; ++k)
    {
        const InputView& in = call.inputs[k];
        m_sources[k_words_input + k] = zeros;
        m_items[k] = 0;
        if (in.kind == k_input_words)
        {
            if (!in.words)
                continue;
            if (in.extent < v.words || any_bit_from(in.words, v.words, v.fluent_slots))
                return false;
            m_sources[k_words_input + k] = in.words;
            continue;
        }
        if (!in.count)
        {
            const u32 n = input_items(in, 0);
            m_items[k] = in.kind == k_input_rows ? n : std::min(n, in.keep_last);
            live = live || n != 0u;
            continue;
        }
        const i32 count = in.count[0];
        if (count < 0 || static_cast<u64>(count) > in.extent)
            return false;
        if (in.kind == k_input_rows)
        {
            const u64 n = static_cast<u64>(count) * in.arity;
            u32 largest = 0;  // a negative id reads as a large one
            for (u64 j = 0; j < n; ++j)
                largest = std::max(largest, static_cast<u32>(in.objects[j]));
            if (n != 0u && largest >= v.num_objects)
                return false;
            m_items[k] = static_cast<u32>(count);
        }
        else
        {
            u64 row = 0;
            u32 column = 0;
            if (input_fault(in, v, 0, row, column) != InputFault::Valid)
                return false;
            m_items[k] = std::min(static_cast<u32>(count), in.keep_last);
        }
        live = live || count != 0;
    }
    // the cells, the collections and the sizes
    const u32 first = m_lean.first[m_instance], cells = m_lean.first[m_instance + 1] - first;
    m_present = live || !call.input_driven;
    u64 tuples = 0, args = 0, entities = 0;
    for (u32 k = 0; k < m_num_collections; ++k)
        m_collection_sizes[k] = 0;
    if (m_present)
    {
        if (cells <= k_counts)
            m_counts = m_local;
        else
        {
            m_s.single_counts.resize(cells);
            m_counts = m_s.single_counts.data();
        }
        const LeanGraph x{m_sources, m_items, &v, &call, 0, m_atoms, m_derived, 0, nullptr};
        const LeanCell* c = m_lean.cells.data() + first;
        for (u32 i = 0; i < cells; ++i)
        {
            const u32 n = c[i].count(c[i], x);
            m_counts[i] = n;
            tuples += n;
            args += static_cast<u64>(n) * c[i].arity;
        }
        for (u32 k = 0; k < m_num_collections; ++k)
        {
            m_collection_sizes[k] = m_items[call.collections[k].input];
            entities += m_collection_sizes[k];
        }
    }
    m_sizes = FlatSizes{};
    m_sizes.entities = v.num_objects + entities;
    m_sizes.tuples = tuples;
    m_sizes.args = args;
    const u64 limit = m_context.schema().options().index == IndexType::I64
                          ? static_cast<u64>(std::numeric_limits<i64>::max())
                          : static_cast<u64>(std::numeric_limits<i32>::max());
    if (m_sizes.entities > limit || tuples > limit || args > limit || u64{view.num_relations} + 1 > limit)
        m_sizes.overflow |= k_overflow_index;
    return true;
}

template<class I>
void LeanSingle::fill(const FlatBuffers& b) const
{
    const SpecCall& call = m_s.call;
    const InstanceView& v = m_v;
    const u32 R = static_cast<u32>(m_context.schema().num_relations());
    I* relation_counts = static_cast<I*>(b.relation_counts);
    I* offsets = static_cast<I*>(b.relation_offsets);
    I* arg_offsets = static_cast<I*>(b.relation_arg_offsets);
    I* relation_args = static_cast<I*>(b.relation_args);
    I* entity_ref = static_cast<I*>(b.entity_ref);
    static_cast<I*>(b.entity_offsets)[0] = static_cast<I>(0);
    static_cast<I*>(b.entity_offsets)[1] = static_cast<I>(m_sizes.entities);
    b.task_ids[0] = m_in.task_ids ? m_in.task_ids[0] : 0;
    static_cast<I*>(b.num_objects)[0] = static_cast<I>(v.num_objects);
    if (b.entity_role)
    {
        std::fill_n(b.entity_role, v.num_objects, static_cast<u8>(k_role_object));
        for (u32 o = 0; o < v.num_objects; ++o)
            entity_ref[o] = static_cast<I>(o);
    }
    // the collections: per collection its offsets, entities and fields, after the objects
    u64 collection_base[k_collections];
    u64 base = v.num_objects;
    for (u32 k = 0; k < m_num_collections; ++k)
    {
        const CollectionView& collection = call.collections[k];
        const CollectionBuffers& c = b.collections[k];
        const u32 used = static_cast<u32>(m_collection_sizes[k]);
        collection_base[k] = base;
        static_cast<I*>(c.offsets)[0] = static_cast<I>(0);
        static_cast<I*>(c.offsets)[1] = static_cast<I>(used);
        if (used == 0)
            continue;
        const InputView& in = call.inputs[collection.input];
        const SequenceWindow w{used, input_items(in, 0) - used};
        if (b.entity_role)
        {
            std::fill_n(b.entity_role + base, used, static_cast<u8>(collection.role));
            for (u32 j = 0; j < used; ++j)
                entity_ref[base + j] = static_cast<I>(w.start + j);
        }
        I* entity = static_cast<I*>(c.entity);
        for (u32 j = 0; j < used; ++j)
            entity[j] = static_cast<I>(base + j);
        const ItemRun run = item_run(in, 0, w);
        for (u32 field = 0; field < collection.num_fields; ++field)
        {
            const i32* items = in.fields[collection.fields[field]];
            i32* dst = c.fields[field];
            std::copy_n(items + run.first, run.wrap, dst);
            std::copy_n(items, used - run.wrap, dst + run.wrap);
        }
        base += used;
    }
    // the cells in relation order, the segments between them empty
    u32 r = 0;
    u64 tuples = 0, args = 0;
    const auto gap = [&](u32 relation)
    {
        for (; r < relation; ++r)
        {
            offsets[r] = static_cast<I>(tuples);
            arg_offsets[r] = static_cast<I>(args);
            if (relation_counts)
                relation_counts[r] = static_cast<I>(0);
        }
    };
    if (m_present)
    {
        const LeanGraph x{m_sources, m_items, &v, &call, 0, m_atoms, m_derived, 0, collection_base};
        const u32 first = m_lean.first[m_instance], cells = m_lean.first[m_instance + 1] - first;
        const LeanCell* c = m_lean.cells.data() + first;
        for (u32 i = 0; i < cells; ++i)
        {
            const u32 n = m_counts[i];
            if (n == 0u)
                continue;
            gap(c[i].relation);
            offsets[r] = static_cast<I>(tuples);
            arg_offsets[r] = static_cast<I>(args);
            if (relation_counts)
                relation_counts[r] = static_cast<I>(n);
            if constexpr (std::is_same_v<I, i32>)
                c[i].fill32(c[i], x, n, relation_args + args);
            else
                c[i].fill64(c[i], x, n, relation_args + args);
            tuples += n;
            args += static_cast<u64>(n) * c[i].arity;
            r = c[i].relation + 1u;
        }
    }
    gap(R);
    offsets[R] = static_cast<I>(tuples);
    arg_offsets[R] = static_cast<I>(args);
}

template void LeanSingle::fill<i32>(const FlatBuffers&) const;
template void LeanSingle::fill<i64>(const FlatBuffers&) const;
}  // namespace mymyr::encoding::detail
