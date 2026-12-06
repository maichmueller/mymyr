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

/// The bits of a range of more than one word (count_mask).
template<MaskOp Op>
[[gnu::noinline]] u32 count_mask_words(const LeanCell& c, const u64* a, const u64* b)
{
    u32 n = popcount64(mask_word<Op>(a, b, c.w0) & c.m0);
    for (u32 w = c.w0 + 1u; w < c.w1; ++w)
        n += popcount64(mask_word<Op>(a, b, w));
    return n + popcount64(mask_word<Op>(a, b, c.w1) & c.m1);
}

template<MaskOp Op>
[[gnu::always_inline]] inline u32 count_mask(const LeanCell& c, const u64* const* sources)
{
    const u64* a = sources[c.source];
    const u64* b = sources[c.source2];
    if (c.w1 != c.w0)
        return count_mask_words<Op>(c, a, b);
    return popcount64(mask_word<Op>(a, b, c.w0) & c.m0);
}

[[gnu::noinline]] u32 count_general(const LeanCell& c, const LeanGraph& x)
{
    const RowInput row{x.atoms, x.derived};
    return custom_cell_count(x.call->custom.cells[c.cell], row, x.call->inputs, x.g);
}

/// The tuples of lean cell `c` in graph `x`.
[[gnu::always_inline]] inline u32 count_cell(const LeanCell& c, const LeanGraph& x)
{
    switch (c.kind)
    {
    case LeanKind::Facts: return count_mask<MaskOp::Facts>(c, x.sources);
    case LeanKind::Difference: return count_mask<MaskOp::Difference>(c, x.sources);
    case LeanKind::Intersection: return count_mask<MaskOp::Intersection>(c, x.sources);
    case LeanKind::Static: return c.b - c.a;
    case LeanKind::Rows:
    case LeanKind::Items: return x.items[c.operand];
    case LeanKind::Pairs: return pair_count(x.items[c.operand], c.a, c.b);
    default: return count_general(c, x);
    }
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
    const Layout<K> layout(c, x.call->custom.slots + c.projection);
    const u32 stride = c.stride;
    const i32* objects = x.rows[c.operand];
    for (u32 r = 0; r < n; ++r, objects += stride)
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

/// The lean cell of custom cell `c` (index `index` of the view's cells) with the slots `slots`; `stride`: the objects
/// of a row of its input (object rows).
LeanCell lean_cell(const CustomCell& c, const CustomSlot* slots, u32 index, u32 stride)
{
    LeanCell l{};
    l.kind = LeanKind::General;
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
    l.stride = stride;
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
    const auto object_cell = [&](LeanKind kind)
    {
        l.kind = kind;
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
        object_cell(op == CustomOp::Difference     ? LeanKind::Difference
                    : op == CustomOp::Intersection ? LeanKind::Intersection
                                                   : LeanKind::Facts);
        break;
    case CustomOp::StaticFacts:
        if (written)
            object_cell(LeanKind::Static);
        break;
    case CustomOp::Rows:
        if (written)
            object_cell(LeanKind::Rows);
        break;
    case CustomOp::Items:
        if (kernel == CustomKernel::Item)
        {
            l.collection = slots[0].collection;
            l.kind = LeanKind::Items;
            l.fill32 = &fill_items<i32>;
            l.fill64 = &fill_items<i64>;
        }
        break;
    case CustomOp::Pairs:
        if (kernel == CustomKernel::LeftRight)
        {
            l.collection = slots[0].collection;
            l.kind = LeanKind::Pairs;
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
/// input without counts (the same in every graph), the inputs whose rows change with the graph (lean_words,
/// lean_counted), and the program without the cells that have no tuple in the call (lean_cells). Returns whether an
/// input without counts has items (then no graph is empty).
bool bind_lean_call(const FlatPass& p, Member& m)
{
    const SpecCall& call = p.call;
    m.lean_sources.assign(k_words_input + call.num_inputs, p.lean->zeros.data());
    m.lean_items.assign(call.num_inputs, 0u);
    m.lean_rows.assign(call.num_inputs, nullptr);
    m.lean_words.clear();
    m.lean_counted.clear();
    bool live = false;
    for (u32 k = 0; k < call.num_inputs; ++k)
    {
        const InputView& in = call.inputs[k];
        if (in.kind == k_input_words)
        {
            if (in.words)
                m.lean_words.push_back(LeanWords{in.words, in.stride, in.extent, k});
        }
        else if (in.count)
        {
            const bool rows = in.kind == k_input_rows;
            const bool checked = !rows && (in.masks.pos || in.masks.neg || in.masks.derived_pos ||
                                           in.masks.derived_neg || in.schema);
            m.lean_counted.push_back(LeanCounted{&in, in.count, rows ? in.objects : nullptr, rows ? nullptr : in.head,
                                                 in.extent, in.extent * in.arity, in.arity,
                                                 rows ? ~u32{0} : in.keep_last, k, checked ? 1u : 0u});
        }
        else
        {
            // object rows without counts have no live row (input_items): their rows are never read
            const u32 n = input_items(in, 0);
            live = live || n != 0u;
            m.lean_items[k] = in.kind == k_input_rows ? n : std::min(n, in.keep_last);
        }
    }
    // the cells over an input without counts and without items have no tuple in any graph of the call: when there are
    // some (an optional input not given), the member's passes run the program without them
    const LeanProgram& lean = *p.lean;
    const auto dead = [&](const LeanCell& c)
    {
        return (c.kind == LeanKind::Rows || c.kind == LeanKind::Items || c.kind == LeanKind::Pairs) &&
               !call.inputs[c.operand].count && m.lean_items[c.operand] == 0u;
    };
    m.lean_cells.clear();
    m.lean_first.clear();
    if (std::any_of(lean.cells.begin(), lean.cells.end(), dead))
    {
        m.lean_first.reserve(lean.first.size());
        for (usize instance = 0; instance + 1 < lean.first.size(); ++instance)
        {
            m.lean_first.push_back(static_cast<u32>(m.lean_cells.size()));
            for (u32 i = lean.first[instance]; i < lean.first[instance + 1]; ++i)
                if (!dead(lean.cells[i]))
                    m.lean_cells.push_back(lean.cells[i]);
        }
        m.lean_first.push_back(static_cast<u32>(m.lean_cells.size()));
    }
    return live;
}

/// Whether the `n` objects `objects` are ids below `num_objects`: none has the sign bit in it or in its distance to
/// the last id (an id past it), the bits of all of them gathered in one word.
inline bool objects_valid(const i32* objects, u64 n, u32 num_objects)
{
    if (num_objects == 0u)
        return n == 0u;
    const u32 last = std::min(num_objects - 1u, 0x7fffffffu);
    u32 bits = 0;
    for (u64 j = 0; j < n; ++j)
    {
        const u32 o = static_cast<u32>(objects[j]);
        bits |= o | (last - o);
    }
    return (bits & 0x80000000u) == 0u;
}

/// The inputs of a member's call that change with the graph, held in locals by the passes.
struct LeanBound
{
    const LeanWords* words;
    const LeanCounted* counted;
    u32 num_words;
    u32 num_counted;
    u32* items;
    const i32** rows;
    const u64** sources;

    explicit LeanBound(Member& m) noexcept
        : words(m.lean_words.data()), counted(m.lean_counted.data()),
          num_words(static_cast<u32>(m.lean_words.size())), num_counted(static_cast<u32>(m.lean_counted.size())),
          items(m.lean_items.data()), rows(m.lean_rows.data()), sources(m.lean_sources.data())
    {
    }

    /// Checks the inputs of graph g for its instance `v` as input_fault does, the state words and object rows inline
    /// (the objects of the live rows as one run), and binds their items and rows: false for an input input_fault
    /// refuses. `live`: whether one with counts has a live row or item in the graph.
    bool check(const InstanceView& v, u64 g, bool& live) const
    {
        for (u32 i = 0; i < num_words; ++i)
        {
            const LeanWords& in = words[i];
            if (in.extent < v.words || any_bit_from(in.words + g * in.stride, v.words, v.fluent_slots))
                return false;
        }
        bool any = false;
        for (u32 i = 0; i < num_counted; ++i)
        {
            const LeanCounted& in = counted[i];
            const i32 count = in.count[g];
            if (count < 0 || static_cast<u64>(count) > in.extent)
                return false;
            if (in.objects)
            {
                const i32* objects = in.objects + g * in.row;
                if (!objects_valid(objects, static_cast<u64>(count) * in.arity, v.num_objects))
                    return false;
                rows[in.input] = objects;
            }
            else if (in.checked)
            {
                u64 row = 0;
                u32 column = 0;
                if (input_fault(*in.in, v, g, row, column) != InputFault::Valid)
                    return false;
            }
            else if (in.head && in.extent > 0 && (in.head[g] < 0 || static_cast<u64>(in.head[g]) >= in.extent))
                return false;
            any = any || count != 0;
            items[in.input] = std::min(static_cast<u32>(count), in.keep);
        }
        live = any;
        return true;
    }

    /// Binds the items and rows of graph g, whose inputs check found valid.
    void bind(u64 g) const
    {
        for (u32 i = 0; i < num_counted; ++i)
        {
            const LeanCounted& in = counted[i];
            if (in.objects)
                rows[in.input] = in.objects + g * in.row;
            items[in.input] = std::min(static_cast<u32>(in.count[g]), in.keep);
        }
    }

    /// Binds the word sources of graph g: its fluent and derived words and the rows of the state-words inputs given.
    void bind_sources(const u64* atoms, const u64* derived, const u64* zeros, u64 g) const
    {
        sources[k_words_fluent] = atoms;
        sources[k_words_derived] = derived ? derived : zeros;
        for (u32 i = 0; i < num_words; ++i)
            sources[k_words_input + words[i].input] = words[i].words + g * words[i].stride;
    }
};

/// Writes the entities of graph g's collections (their items bound) from entity `base` on, like fill_collections: per
/// collection its offsets, entities and fields, each field copied as the one or two runs of slots its retained items
/// occupy. `position` holds the running position of each collection, `first` receives the first entity of each.
template<class I>
inline u64 fill_lean_collections(const SpecCall& call, const u32* items, u64* position, u64* first,
                                  const i32* const* fields_in, i32* const* fields_out, u64 g, u64 base,
                                  const CollectionOut<I>* collections, u8* entity_role, I* entity_ref)
{
    for (u32 k = 0; k < call.num_collections; ++k)
    {
        const CollectionView& collection = call.collections[k];
        const InputView& in = call.inputs[collection.input];
        const CollectionOut<I>& c = collections[k];
        const u64 at = position[k];
        const u32 used = items[collection.input];
        const SequenceWindow w{used, input_items(in, g) - used};
        first[k] = base;
        c.offsets[g] = static_cast<I>(at);
        if (entity_role)
        {
            std::fill_n(entity_role + base, used, static_cast<u8>(collection.role));
            for (u32 j = 0; j < used; ++j)
                entity_ref[base + j] = static_cast<I>(w.start + j);
        }
        for (u32 j = 0; j < used; ++j)
            c.entity[at + j] = static_cast<I>(base + j);
        if (used != 0u)  // the field arrays are read only for items (null for a sequence without any)
        {
            const ItemRun run = item_run(in, g, w);
            for (u32 f = 0; f < collection.num_fields; ++f)
            {
                const i32* source = fields_in[f] + g * in.extent;
                i32* dst = fields_out[f] + at;
                std::copy_n(source + run.first, run.wrap, dst);
                std::copy_n(source, used - run.wrap, dst + run.wrap);
            }
        }
        fields_in += collection.num_fields;
        fields_out += collection.num_fields;
        position[k] = at + used;
        base += used;
    }
    return base;
}

/// The layouts of the fill pass: graph-major, and relation-major with the offsets of a tile of graphs scanned before
/// they are filled or written by the running position of each relation as each graph is filled (at most
/// k_cursor_relations relations: the graph's segments are as many writes into the offsets).
inline constexpr u32 k_graph_major = 0, k_tiles = 1, k_cursors = 2;
inline constexpr u32 k_cursor_relations = 16;

/// Keeps g as the first graph of the slice with the fault `kind`, unless an earlier one has it.
[[gnu::cold, gnu::noinline]] void refuse_graph(u64& kind, u64 g) { kind = std::min(kind, g); }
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
    const std::vector<SpecProgram::Input>& inputs = context.program()->inputs;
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
            const u32 stride = static_cast<CustomOp>(c.op) == CustomOp::Rows ? inputs[c.operand].arity : 0u;
            const LeanCell& cell = lean->cells.emplace_back(
                lean_cell(c, custom.slots + c.projection, static_cast<u32>(&c - custom.cells), stride));
            const LeanKind kind = cell.kind;
            lean->reads_sources = lean->reads_sources || kind == LeanKind::General || kind == LeanKind::Facts ||
                                  kind == LeanKind::Difference || kind == LeanKind::Intersection;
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
    m.bad_id = m.narrow = m.bad_bits = m.bad_input = k_none;
    m.narrow_goal = m.bad_goal_bits = m.bad_constants = k_none;
    m.narrow_subgoals = m.bad_subgoal_bits = m.narrow_history = m.bad_history_bits = m.bad_history_count = k_none;
    m.bad_history_action = k_none;
    m.bad_slice = m.bad_action_order = m.bad_action_label = m.omitted = k_none;
    m.lean_present.resize(hi - lo);
    m.collection_totals.assign(p.call.num_collections, 0);
    if (p.relation_major)
        m.tally.assign(p.R, 0);
    // a graph is empty when the definition is input driven and none of its inputs has a row or item in it
    const bool always = bind_lean_call(p, m) || !p.call.input_driven;
    // room for the custom counts of every graph, cut to the used entries at the end
    m.cell_counts.resize((hi - lo) * lean.most_cells);
    const LeanBound bound(m);
    const bool live_cells = !m.lean_first.empty();  // the program without the cells of no tuple in the call
    const LeanCell* program = live_cells ? m.lean_cells.data() : lean.cells.data();
    const u32* first = live_cells ? m.lean_first.data() : lean.first.data();
    const u8* reads_derived = lean.derived.data();
    const u64* zeros = lean.zeros.data();
    u8* present = m.lean_present.data();
    u64* collection_totals = m.collection_totals.data();
    u64* tally = p.relation_major ? m.tally.data() : nullptr;
    u32* counts = m.cell_counts.data();
    const i32* task_ids = p.in.task_ids;
    const rl::StateBatchView states = p.in.states;
    const u32 instances = p.view.num_instances, width = states.words;
    const SpecCall& call = p.call;
    u64 entities = 0, tuples = 0, args = 0;
    bool saturated = false;  // a sum passed 64 bits: every sum saturates
    LeanGraph x{bound.sources, bound.items, bound.rows, nullptr, &call, 0, nullptr, nullptr, 0, nullptr};
    InstanceViews views(p.view);
    for (u64 g = lo; g < hi; ++g)
    {
        present[g - lo] = 0;
        const i32 id = task_ids ? task_ids[g] : 0;
        if (id < 0 || static_cast<u32>(id) >= instances) [[unlikely]]
        {
            refuse_graph(m.bad_id, g);
            continue;
        }
        const u32 instance = static_cast<u32>(id);
        const InstanceView& v = views.of(instance);
        if (width < v.words) [[unlikely]]
        {
            refuse_graph(m.narrow, g);
            continue;
        }
        bool live = false;
        if (!bound.check(v, g, live)) [[unlikely]]
        {
            refuse_graph(m.bad_input, g);
            continue;
        }
        const u64* atoms = states.row(g);
        const u64* derived = reads_derived[instance] ? p.derived_of(g, v) : nullptr;
        if (any_bit_from(atoms, v.words, v.fluent_slots) ||
            (derived && any_bit_from(derived, v.derived_words, v.derived_slots))) [[unlikely]]
        {
            refuse_graph(m.bad_bits, g);
            continue;
        }
        entities += v.num_objects;
        if (!live && !always)
            continue;
        present[g - lo] = 1;
        if (lean.reads_sources)
            bound.bind_sources(atoms, derived, zeros, g);
        x.v = &v;
        x.g = g;
        x.atoms = atoms;
        x.derived = derived;
        const LeanCell* cells = program + first[instance];
        const u32 count = first[instance + 1] - first[instance];
        u64 graph_tuples = 0, graph_args = 0;
        for (u32 i = 0; i < count; ++i)
        {
            const u32 n = count_cell(cells[i], x);
            counts[i] = n;
            graph_tuples += n;
            graph_args += static_cast<u64>(n) * cells[i].arity;
        }
        for (u32 k = 0; k < call.num_collections; ++k)
        {
            const u32 n = bound.items[call.collections[k].input];
            entities += n;  // each item is a row of an input in memory: the sum stays far below 64 bits
            collection_totals[k] += n;
        }
        saturated |= __builtin_add_overflow(tuples, graph_tuples, &tuples);
        saturated |= __builtin_add_overflow(args, graph_args, &args);
        if (tally)
            for (u32 i = 0; i < count; ++i)
                tally[cells[i].relation] += counts[i];
        counts += count;
    }
    m.entities = entities;
    m.tuples = saturated ? ~u64{0} : tuples;
    m.args = saturated ? ~u64{0} : args;
    m.cell_counts.resize(static_cast<u64>(counts - m.cell_counts.data()));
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
    Member& m = p.s.members[t];
    u64 entity = m.entity_start, tuple = m.tuple_start, arg = m.arg_start;
    m.collection_run = m.collection_start;
    m.collection_base.resize(p.call.num_collections);
    // the count pass of this call bound the member's inputs; a graph rebinds only what it changes
    if (m.lean_sources.size() != k_words_input + p.call.num_inputs)
        (void)bind_lean_call(p, m);
    m.lean_fields_in.clear();
    m.lean_fields_out.clear();
    for (u32 k = 0; k < p.call.num_collections; ++k)
    {
        const CollectionView& collection = p.call.collections[k];
        // a sequence left out, or given without items, has no field arrays: its collection has no entity to read them
        const i32* const* fields = p.call.inputs[collection.input].fields;
        for (u32 f = 0; f < collection.num_fields; ++f)
        {
            m.lean_fields_in.push_back(fields ? fields[collection.fields[f]] : nullptr);
            m.lean_fields_out.push_back(collections[k].fields[f]);
        }
    }
    // what the graphs read and write, held in locals
    const LeanBound bound(m);
    const bool live_cells = !m.lean_first.empty();  // the program without the cells of no tuple in the call
    const LeanCell* program = live_cells ? m.lean_cells.data() : lean.cells.data();
    const u32* first = live_cells ? m.lean_first.data() : lean.first.data();
    const u8* reads_derived = lean.derived.data();
    const u64* zeros = lean.zeros.data();
    const u8* present = m.lean_present.data();
    u64* collection_run = m.collection_run.data();
    u64* collection_base = m.collection_base.data();
    const i32* const* fields_in = m.lean_fields_in.data();
    i32* const* fields_out = m.lean_fields_out.data();
    const SpecCall& call = p.call;
    const u32 num_collections = call.num_collections;
    const i32* task_ids = p.in.task_ids;
    const rl::StateBatchView states = p.in.states;
    I* entity_offsets = static_cast<I*>(b.entity_offsets);
    I* relation_counts = out.relation_counts;
    I* relation_args = out.relation_args;
    const u64 graphs = p.graphs;
    LeanGraph x{bound.sources, bound.items, bound.rows, nullptr, &call, 0, nullptr, nullptr, 0, collection_base};
    InstanceViews views(p.view);
    const u32 R = p.R;
    const u32* counts = m.cell_counts.data();
    // fills graph g and moves past its counts
    // the relation-major layout with few relations: the running position of each relation (cursors) gives the offsets
    // of each graph's segments as it is filled; with more, a tile of graphs is scanned relation by relation first
    m.run_tuples = m.start_tuples;
    m.run_args = m.start_args;
    u64* run_tuples = m.run_tuples.data();
    u64* run_args = m.run_args.data();
    // fills graph g in layout L (k_graph_major, k_tiles, k_cursors) and moves past its counts
    const auto fill = [&]<u32 L> [[gnu::always_inline]] (u64 g)
    {
        const u32 instance = task_ids ? static_cast<u32>(task_ids[g]) : 0u;
        const InstanceView& v = views.of(instance);
        entity_offsets[g] = static_cast<I>(entity);
        b.task_ids[g] = task_ids ? task_ids[g] : 0;
        out.num_objects[g] = static_cast<I>(v.num_objects);
        fill_objects<I>(0, v.num_objects, entity, out);
        I* graph_counts = relation_counts ? relation_counts + g * R : nullptr;
        // the offsets of segment (r, g) at offsets[r * step]
        const u64 step = L == k_cursors ? graphs : 1u;
        I* offsets = out.relation_offsets + (L == k_cursors ? g : g * R);
        I* arg_offsets = out.relation_arg_offsets + (L == k_cursors ? g : g * R);
        u32 r = 0;
        u64 tuples = tuple, args = arg;  // graph-major: the next cell's first tuple and argument
        // the segments from r up to `relation` are empty
        const auto gap = [&](u32 relation)
        {
            for (; r < relation; ++r)
            {
                if constexpr (L == k_graph_major)
                {
                    offsets[r] = static_cast<I>(tuples);
                    arg_offsets[r] = static_cast<I>(args);
                }
                else if constexpr (L == k_cursors)
                {
                    offsets[r * step] = static_cast<I>(run_tuples[r]);
                    arg_offsets[r * step] = static_cast<I>(run_args[r]);
                }
                if (graph_counts)
                    graph_counts[r] = static_cast<I>(0);
            }
        };
        u64 next = entity + v.num_objects;  // the graph's collections follow its objects
        if (!present[g - lo])
            for (u32 k = 0; k < num_collections; ++k)
                collections[k].offsets[g] = static_cast<I>(collection_run[k]);
        else
        {
            bound.bind(g);
            if (num_collections)
                next = fill_lean_collections<I>(call, bound.items, collection_run, collection_base, fields_in,
                                                fields_out, g, next, collections, out.entity_role, out.entity_ref);
            if (lean.reads_sources)
            {
                x.atoms = states.row(g);
                x.derived = reads_derived[instance] ? p.derived_of(g, v) : nullptr;
                bound.bind_sources(x.atoms, x.derived, zeros, g);
            }
            x.v = &v;
            x.g = g;
            x.entity_base = entity;
            const LeanCell* cells = program + first[instance];
            const u32 count = first[instance + 1] - first[instance];
            for (u32 i = 0; i < count; ++i)
            {
                const u32 n = counts[i];
                if (n == 0u)
                    continue;
                const LeanCell& c = cells[i];
                gap(c.relation);
                I* dst;
                if constexpr (L == k_tiles)
                    dst = relation_args +
                          static_cast<u64>(out.relation_arg_offsets[static_cast<u64>(c.relation) * graphs + g]);
                else if constexpr (L == k_cursors)
                {
                    const u32 rc = c.relation;
                    offsets[rc * step] = static_cast<I>(run_tuples[rc]);
                    arg_offsets[rc * step] = static_cast<I>(run_args[rc]);
                    dst = relation_args + run_args[rc];
                    run_tuples[rc] += n;
                    run_args[rc] += static_cast<u64>(n) * c.arity;
                }
                else
                {
                    offsets[c.relation] = static_cast<I>(tuples);
                    arg_offsets[c.relation] = static_cast<I>(args);
                    dst = relation_args + args;
                }
                if constexpr (std::is_same_v<I, i32>)
                    c.fill32(c, x, n, dst);
                else
                    c.fill64(c, x, n, dst);
                if (graph_counts)
                    graph_counts[c.relation] = static_cast<I>(n);
                tuples += n;
                args += static_cast<u64>(n) * c.arity;
                r = c.relation + 1u;
            }
            counts += count;
        }
        gap(R);
        entity = next;
        tuple = tuples;
        arg = args;
    };
    if (!p.relation_major)
    {
        for (u64 g = lo; g < hi; ++g)
            fill.template operator()<k_graph_major>(g);
        return;
    }
    if (R <= k_cursor_relations)
    {
        for (u64 g = lo; g < hi; ++g)
            fill.template operator()<k_cursors>(g);
        return;
    }
    m.tile_counts.resize(R * k_scan_tile);
    for (u64 tile = lo; tile < hi; tile += k_scan_tile)
    {
        const u64 tile_width = std::min(k_scan_tile, hi - tile);
        // the tile's counts, relation by relation (a relation without a cell in a graph has count 0): the first
        // `tile_width` of each relation's run
        for (u32 r = 0; r < R; ++r)
            std::fill_n(m.tile_counts.data() + r * k_scan_tile, tile_width, 0u);
        const u32* next = counts;
        for (u64 j = 0; j < tile_width; ++j)
        {
            if (!present[tile + j - lo])
                continue;
            const u32 instance = p.instance_of(tile + j);
            const LeanCell* cells = program + first[instance];
            const u32 count = first[instance + 1] - first[instance];
            for (u32 i = 0; i < count; ++i)
                m.tile_counts[cells[i].relation * k_scan_tile + j] = next[i];
            next += count;
        }
        // the exclusive scan in segment order r * G + g, written in runs of `tile_width` per relation
        for (u32 r = 0; r < R; ++r)
        {
            I* offsets = out.relation_offsets + r * graphs + tile;
            I* arg_offsets = out.relation_arg_offsets + r * graphs + tile;
            const u32* run = m.tile_counts.data() + r * k_scan_tile;
            const u64 arity = p.s.arity[r];
            u64 tuples = run_tuples[r];
            u64 args = run_args[r];
            for (u64 j = 0; j < tile_width; ++j)
            {
                offsets[j] = static_cast<I>(tuples);
                arg_offsets[j] = static_cast<I>(args);
                tuples += run[j];
                args += run[j] * arity;
            }
            run_tuples[r] = tuples;
            run_args[r] = args;
        }
        for (u64 j = 0; j < tile_width; ++j)
            fill.template operator()<k_tiles>(tile + j);
    }
}

template void fill_lean_range<i32>(const FlatPass&, const FlatBuffers&, const CollectionOut<i32>*, u32);
template void fill_lean_range<i64>(const FlatPass&, const FlatBuffers&, const CollectionOut<i64>*, u32);

// ------------------------------------------------------------------------------------------------ one graph

bool LeanSingle::applies(const EncodingContext& context, const EncodeInput& in) noexcept
{
    const rl::StateBatchView& states = in.states;
    const LeanProgram* lean = context.lean_program();
    if (!lean || states.rows != 1 || !states.data || states.numeric_words != 0 ||
        context.table().numeric_words() != 0 || (states.stride != 0 && states.stride < states.words))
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
        m_rows[k] = in.kind == k_input_rows ? in.objects : nullptr;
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
        const LeanGraph x{m_sources, m_items, m_rows, &v, &call, 0, m_atoms, m_derived, 0, nullptr};
        const LeanCell* c = m_lean.cells.data() + first;
        for (u32 i = 0; i < cells; ++i)
        {
            const u32 n = count_cell(c[i], x);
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
        const LeanGraph x{m_sources, m_items, m_rows, &v, &call, 0, m_atoms, m_derived, 0, collection_base};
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
