// The lean passes of a custom schema on the CPU (lean.hpp): the graphs have no native part beyond their objects, and
// each custom cell runs the routines the lean program resolved for it when the context was built.

#include "encode_range.hpp"

#include <algorithm>
#include <array>
#include <limits>
#include <memory>
#include <type_traits>
#include <vector>

namespace mymyr::encoding::detail
{
namespace
{
// ------------------------------------------------------------------------------------------------ the counts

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

/// The words of mask `mask` (k_item_mask_*) of the items of sequence `in` in graph g: the item in slot p has its words
/// at base + p * stride (base null without the mask).
struct ItemWords
{
    const u64* base;
    u64 stride;
};

inline ItemWords item_words(const InputView& in, u32 mask, u64 g)
{
    const LayerInput& m = in.masks;
    const bool derived = (mask & k_item_mask_derived) != 0u, negative = (mask & k_item_mask_negative) != 0u;
    const u64* words = derived ? (negative ? m.derived_neg : m.derived_pos) : (negative ? m.neg : m.pos);
    if (!words)
        return {nullptr, 0u};
    return {words + g * (derived ? m.derived_stride : m.stride), derived ? m.derived_words : m.words};
}

/// The literals of ItemLiterals cell `c` in graph `x`: the bits of its range in its mask of each retained item.
[[gnu::noinline]] u32 count_item_literals(const LeanCell& c, const LeanGraph& x)
{
    const InputView& in = x.call->inputs[c.operand];
    const ItemWords words = item_words(in, c.mask, x.g);
    if (!words.base || c.a >= c.b)
        return 0u;
    const ItemRun run = item_run(in, x.g);
    u32 n = 0, j = 0;
    for (u32 part = 0; part < 2u; ++part)
    {
        const u64* item = words.base + run_part_slot(run, part) * words.stride;
        const u32 end = run_part_end(run, part);
        if (c.w0 == c.w1)
            for (; j < end; ++j, item += words.stride)
                n += popcount64(item[c.w0] & c.m0);
        else
            for (; j < end; ++j, item += words.stride)
            {
                n += popcount64(item[c.w0] & c.m0);
                for (u32 w = c.w0 + 1u; w < c.w1; ++w)
                    n += popcount64(item[w]);
                n += popcount64(item[c.w1] & c.m1);
            }
    }
    return n;
}

/// The retained items of ItemActions cell `c` in graph `x` with an action of one of its schemas.
[[gnu::noinline]] u32 count_item_actions(const LeanCell& c, const LeanGraph& x)
{
    const InputView& in = x.call->inputs[c.operand];
    if (!in.schema)
        return 0u;
    const ItemRun run = item_run(in, x.g);
    const i32* schema = in.schema + x.g * in.extent;
    const u32* schemas = x.call->custom.schemas + c.a;
    const u32 count = c.b - c.a;
    u32 n = 0, j = 0;
    for (u32 part = 0; part < 2u; ++part)
        for (u64 slot = run_part_slot(run, part); j < run_part_end(run, part); ++j, ++slot)
            n += schema_in(schemas, count, schema[slot]) ? 1u : 0u;
    return n;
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
    case LeanKind::ItemLiterals: return count_item_literals(c, x);
    case LeanKind::ItemActions: return count_item_actions(c, x);
    default: return count_general(c, x);
    }
}

// ------------------------------------------------------------------------------------------------ the shapes

/// The objects of a shape given at run time: the generic routine of a source reads the cell's (LeanCell::objects).
inline constexpr u32 k_any = ~u32{0};

/// The shape of a relation's tuples, the parameters of the one routine that writes them (write_tuples): the source S
/// they come from, the P anchor entities each tuple starts with (an item's for Items, a pair's two for Pairs, an
/// item's or a per-tuple target and an item's for ItemLiterals and ItemActions, none for the objects of facts, static
/// rows and object rows), and the K objects after them, at the columns of layout L of the row read. K = k_any is the
/// generic routine of a source: its loops run over the cell's objects instead of K.
template<LeanKind S, u32 P, u32 K, LeanObjects L = LeanObjects::Identity>
struct Shape
{
    static constexpr LeanKind source = S;
    static constexpr u32 anchors = P;
    static constexpr u32 objects = K;
    static constexpr LeanObjects layout = L;
};

template<class... S>
struct ShapeList
{
};

/// The shapes with routines of their own, from which the routine of a cell (LeanSingle) and of a relation (the batch
/// passes) is picked when the context is built (find_shape): the shape of its kind, anchors, objects and layout if it
/// is listed here, otherwise the generic routine of its kind and anchors (K = k_any; of the same layout for Auxiliary),
/// otherwise the shared rules (General). Adding a shape is adding its entry to this list, nothing else: each costs four
/// routines (the cell's and the relation's, for int32 and int64 batches), and two more for rows and items (whose counts
/// are their input's items).
using LeanShapes = ShapeList<
    // facts of a mask, static rows, rows of an object-rows input: the objects alone, in order (1 to 4), or by column
    Shape<LeanKind::Facts, 0, 1>, Shape<LeanKind::Facts, 0, 2>, Shape<LeanKind::Facts, 0, 3>,
    Shape<LeanKind::Facts, 0, 4>, Shape<LeanKind::Facts, 0, k_any, LeanObjects::Slots>,
    Shape<LeanKind::Difference, 0, 1>, Shape<LeanKind::Difference, 0, 2>, Shape<LeanKind::Difference, 0, 3>,
    Shape<LeanKind::Difference, 0, 4>, Shape<LeanKind::Difference, 0, k_any, LeanObjects::Slots>,
    Shape<LeanKind::Intersection, 0, 1>, Shape<LeanKind::Intersection, 0, 2>, Shape<LeanKind::Intersection, 0, 3>,
    Shape<LeanKind::Intersection, 0, 4>, Shape<LeanKind::Intersection, 0, k_any, LeanObjects::Slots>,
    Shape<LeanKind::Static, 0, 1>, Shape<LeanKind::Static, 0, 2>, Shape<LeanKind::Static, 0, 3>,
    Shape<LeanKind::Static, 0, 4>, Shape<LeanKind::Static, 0, k_any, LeanObjects::Slots>,
    Shape<LeanKind::Rows, 0, 1>, Shape<LeanKind::Rows, 0, 2>, Shape<LeanKind::Rows, 0, 3>, Shape<LeanKind::Rows, 0, 4>,
    Shape<LeanKind::Rows, 0, 2, LeanObjects::Columns>, Shape<LeanKind::Rows, 0, 3, LeanObjects::Columns>,
    Shape<LeanKind::Rows, 0, 4, LeanObjects::Columns>, Shape<LeanKind::Rows, 0, k_any, LeanObjects::Slots>,
    // the entities of a sequence's items and of their pairs
    Shape<LeanKind::Items, 1, 0>, Shape<LeanKind::Pairs, 2, 0>,
    // literals and actions of a sequence's items: the item (and a per-tuple target before it), then 1 to 4 objects
    Shape<LeanKind::ItemLiterals, 1, 1>, Shape<LeanKind::ItemLiterals, 1, 2>, Shape<LeanKind::ItemLiterals, 1, 3>,
    Shape<LeanKind::ItemLiterals, 1, 4>, Shape<LeanKind::ItemLiterals, 1, k_any>,
    Shape<LeanKind::ItemLiterals, 2, 1>, Shape<LeanKind::ItemLiterals, 2, 2>, Shape<LeanKind::ItemLiterals, 2, 3>,
    Shape<LeanKind::ItemLiterals, 2, 4>, Shape<LeanKind::ItemLiterals, 2, k_any>,
    Shape<LeanKind::ItemActions, 1, 1>, Shape<LeanKind::ItemActions, 1, 2>, Shape<LeanKind::ItemActions, 1, 3>,
    Shape<LeanKind::ItemActions, 1, 4>, Shape<LeanKind::ItemActions, 1, k_any>,
    Shape<LeanKind::ItemActions, 2, 1>, Shape<LeanKind::ItemActions, 2, 2>, Shape<LeanKind::ItemActions, 2, 3>,
    Shape<LeanKind::ItemActions, 2, 4>, Shape<LeanKind::ItemActions, 2, k_any>,
    // the literals and actions of nullary predicates and actions: the item (and a target), the auxiliary entity
    Shape<LeanKind::ItemLiterals, 1, k_any, LeanObjects::Auxiliary>,
    Shape<LeanKind::ItemLiterals, 2, k_any, LeanObjects::Auxiliary>,
    Shape<LeanKind::ItemActions, 1, k_any, LeanObjects::Auxiliary>,
    Shape<LeanKind::ItemActions, 2, k_any, LeanObjects::Auxiliary>,
    // any other cell
    Shape<LeanKind::General, 0, k_any, LeanObjects::Slots>>;

/// The columns of a tuple's objects in the row it reads, of layout L, as the routines hold them once per cell or
/// relation: K of them, or the cell's (k_any).
template<u32 K, LeanObjects L>
struct ObjectColumns
{
    static constexpr bool fixed = K != k_any && K != 0u;
    static constexpr u32 fixed_size = K;
    static constexpr bool auxiliary = L == LeanObjects::Auxiliary;
    u32 n;
    u32 columns[L == LeanObjects::Columns ? (K == k_any ? k_lean_columns : K) : 1];
    const CustomSlot* slots;

    ObjectColumns(const LeanCell& c, const CustomSlot* cell_slots) : n(c.objects), columns{}, slots(cell_slots)
    {
        if constexpr (L == LeanObjects::Columns)
            for (u32 k = 0; k < size(); ++k)
                columns[k] = c.columns[k];
    }
    [[nodiscard]] u32 size() const
    {
        if constexpr (K == k_any)
            return n;
        else
            return K;
    }
    [[nodiscard]] u32 column(u32 k) const
    {
        if constexpr (L == LeanObjects::Identity || L == LeanObjects::Auxiliary)
            return k;
        else if constexpr (L == LeanObjects::Columns)
            return columns[k];
        else
            return slots[k].column;
    }
};

/// Writes one tuple, the anchors and then the objects of `row` (instance-local ids, at the columns `o`) after the
/// graph's first entity `base` (and the auxiliary entity `auxiliary` last, layout Auxiliary), and returns the position
/// after it. A listed shape's loops have constant bounds.
template<class I, u32 P, class O>
[[gnu::always_inline]] inline I* put_tuple(I* dst, const std::array<u64, P>& anchors, const i32* row, u64 base,
                                           const O& o, u64 auxiliary = 0u)
{
    for (u32 p = 0; p < P; ++p)
        dst[p] = static_cast<I>(anchors[p]);
    const u32 n = o.size();
    if constexpr (O::fixed)
    {
        // the objects read before the first write: the stores do not make the compiler read the row again
        I tuple[O::fixed ? O::fixed_size : 1];
        for (u32 k = 0; k < n; ++k)
            tuple[k] = static_cast<I>(base + static_cast<u64>(row[o.column(k)]));
        for (u32 k = 0; k < n; ++k)
            dst[P + k] = tuple[k];
    }
    else
    {
        MYMYR_NOVECTOR
        for (u32 k = 0; k < n; ++k)
            dst[P + k] = static_cast<I>(base + static_cast<u64>(row[o.column(k)]));
    }
    if constexpr (O::auxiliary)
    {
        dst[P + n] = static_cast<I>(auxiliary);
        return dst + P + n + 1u;
    }
    return dst + P + n;
}

template<LeanKind S>
inline constexpr bool k_mask_source = S == LeanKind::Facts || S == LeanKind::Difference || S == LeanKind::Intersection;

template<LeanKind S>
inline constexpr MaskOp k_mask_op = S == LeanKind::Difference     ? MaskOp::Difference
                                    : S == LeanKind::Intersection ? MaskOp::Intersection
                                                                  : MaskOp::Facts;

template<LeanKind S>
inline constexpr bool k_item_source = S == LeanKind::ItemLiterals || S == LeanKind::ItemActions;

/// Writes the `n` tuples of cell `c` of shape S in graph `x` to `dst`, its objects at the columns `o`, in the order of
/// the shared rules. The graph G gives what a source reads of it (SingleGraph, SweepGraph): its instance's view, its
/// first entity, the word rows of a mask cell's sources, the rows of an object-rows input, the first entity of a
/// collection, the entity of the cell's first per-tuple target.
template<class I, class S, class O, class G>
[[gnu::always_inline]] inline void write_tuples(const LeanCell& c, const O& o, const G& x, u32 n, I* dst)
{
    constexpr LeanKind source = S::source;
    constexpr u32 P = S::anchors;
    if constexpr (k_mask_source<source>)
    {
        constexpr MaskOp op = k_mask_op<source>;
        const InstanceView& v = x.view();
        const u64 A = v.max_arity, base = x.entity_base();
        const i32* table = c.source == k_words_derived ? v.derived_args : v.slot_args;
        const u64* a = x.first_words(c);
        const u64* b = x.second_words(c);
        const auto emit = [&](u64 bits, u32 w)
        {
            const i32* rows = table + static_cast<u64>(w) * 64u * A;
            for (; bits; bits &= bits - 1u)
                dst = put_tuple<I, 0>(dst, {}, rows + lowest_bit64(bits) * A, base, o);
        };
        emit(mask_word<op>(a, b, c.w0) & c.m0, c.w0);
        if (c.w1 == c.w0)
            return;
        for (u32 w = c.w0 + 1u; w < c.w1; ++w)
            emit(mask_word<op>(a, b, w), w);
        emit(mask_word<op>(a, b, c.w1) & c.m1, c.w1);
    }
    else if constexpr (source == LeanKind::Static)
    {
        const u64 A = x.view().max_arity, base = x.entity_base();
        const i32* rows = x.view().static_args + static_cast<u64>(c.a) * A;
        for (u32 k = 0; k < n; ++k, rows += A)
            dst = put_tuple<I, 0>(dst, {}, rows, base, o);
    }
    else if constexpr (source == LeanKind::Rows)
    {
        const u64 base = x.entity_base();
        const u32 stride = c.stride;
        const i32* rows = x.rows(c);
        for (u32 k = 0; k < n; ++k, rows += stride)
            dst = put_tuple<I, 0>(dst, {}, rows, base, o);
    }
    else if constexpr (source == LeanKind::Items)
    {
        const u64 first = x.collection_base(c.collection);
        MYMYR_NOVECTOR
        for (u32 j = 0; j < n; ++j)
            dst = put_tuple<I, 1>(dst, {first + j}, nullptr, 0u, o);
    }
    else if constexpr (source == LeanKind::Pairs)
    {
        const u64 first = x.collection_base(c.collection);
        const u64 left = first + c.a, right = first + c.b;
        MYMYR_NOVECTOR
        for (u32 j = 0; j < n; ++j)
            dst = put_tuple<I, 2>(dst, {left + j, right + j}, nullptr, 0u, o);
    }
    else if constexpr (k_item_source<source>)
    {
        // per retained item j, oldest first: the literals of its mask in the cell's range (ascending), or its action
        const InputView& in = x.call().inputs[c.operand];
        const u64 g = x.graph();
        const ItemRun run = item_run(in, g);
        const u64 base = x.entity_base(), step = x.collection_base(c.collection);
        const u64 auxiliary = O::auxiliary && x.view().nullary_auxiliary ? base + x.view().num_objects : k_no_entity;
        u64 target = x.first_target();
        const auto put = [&](u32 j, const i32* row)
        {
            if constexpr (P == 2)
                dst = put_tuple<I, 2>(dst, {target++, step + j}, row, base, o, auxiliary);
            else
                dst = put_tuple<I, 1>(dst, {step + j}, row, base, o, auxiliary);
        };
        u32 j = 0;
        if constexpr (source == LeanKind::ItemActions)
        {
            const u64 width = in.binding_width;
            const i32* schema = in.schema + g * in.extent;
            const i32* binding = in.binding + g * in.extent * width;
            const u32* schemas = x.call().custom.schemas + c.a;
            const u32 count = c.b - c.a;
            for (u32 part = 0; part < 2u; ++part)
                for (u64 slot = run_part_slot(run, part); j < run_part_end(run, part); ++j, ++slot)
                    if (schema_in(schemas, count, schema[slot]))
                        put(j, binding + slot * width);
        }
        else
        {
            const InstanceView& v = x.view();
            const ItemWords words = item_words(in, c.mask, g);
            const u64 A = v.max_arity;
            const i32* table = (c.mask & k_item_mask_derived) != 0u ? v.derived_args : v.slot_args;
            const auto emit = [&](u32 item, u64 bits, u32 w)
            {
                const i32* rows = table + static_cast<u64>(w) * 64u * A;
                for (; bits; bits &= bits - 1u)
                    put(item, rows + lowest_bit64(bits) * A);
            };
            for (u32 part = 0; part < 2u; ++part)
            {
                const u64* item = words.base + run_part_slot(run, part) * words.stride;
                for (const u32 end = run_part_end(run, part); j < end; ++j, item += words.stride)
                {
                    emit(j, item[c.w0] & c.m0, c.w0);
                    if (c.w1 == c.w0)
                        continue;
                    for (u32 w = c.w0 + 1u; w < c.w1; ++w)
                        emit(j, item[w], w);
                    emit(j, item[c.w1] & c.m1, c.w1);
                }
            }
        }
    }
    else
        x.general(c, dst);
}

/// What the routine of a cell reads of the one graph of a call (LeanSingle): the graph's LeanGraph.
struct SingleGraph
{
    const LeanGraph& x;

    [[nodiscard]] const InstanceView& view() const { return *x.v; }
    [[nodiscard]] const SpecCall& call() const { return *x.call; }
    [[nodiscard]] u64 graph() const { return x.g; }
    [[nodiscard]] u64 entity_base() const { return x.entity_base; }
    [[nodiscard]] const u64* first_words(const LeanCell& c) const { return x.sources[c.source]; }
    [[nodiscard]] const u64* second_words(const LeanCell& c) const { return x.sources[c.source2]; }
    [[nodiscard]] const i32* rows(const LeanCell& c) const { return x.rows[c.operand]; }
    [[nodiscard]] u64 collection_base(u32 k) const { return x.collection_base[k]; }
    [[nodiscard]] u64 first_target() const { return 0u; }  // a call of one graph runs no cell with targets
    template<class I>
    void general(const LeanCell& c, I* dst) const
    {
        const RowInput row{x.atoms, x.derived};
        (void)fill_custom_cell<I>(x.call->custom.cells[c.cell], x.call->custom.slots + c.projection, *x.v, row,
                                  x.call->inputs, x.g, x.entity_base, x.collection_base, dst);
    }
};

/// The routine of a cell of shape S for a call of one graph.
template<class I, class S>
void fill_shape(const LeanCell& c, const LeanGraph& x, u32 n, I* dst)
{
    const ObjectColumns<S::objects, S::layout> o(c, x.call->custom.slots + c.projection);
    write_tuples<I, S>(c, o, SingleGraph{x}, n, dst);
}
}  // namespace

// ------------------------------------------------------------------------------------------------ the relations

/// What the routine of a relation reads and writes over the graphs [lo, hi) of a pool member in the fill pass: segment
/// (g, r) has its offsets at r * relation_stride + g * graph_stride (graph-major: g * R + r, relation-major: r * G +
/// g) and its count at g * R + r; its first tuple and argument are the running positions `next_tuple` and `next_arg`
/// of the graph (graph-major, position_stride 1) or of the relation (relation-major, run_tuples[r] and run_args[r],
/// position_stride 0). A relation with per-tuple targets finds the graph's tuples and targets before its own at its
/// row of `ordinals` and `target_ordinals`.
struct LeanSweep
{
    const FlatPass* p;
    const LeanProgram* lean;
    const SpecCall* call;
    u64 lo, hi, graphs;
    u32 R, instances;
    const i32* task_ids;
    rl::StateBatchView states;
    const u64* zeros;
    void* offsets;
    void* arg_offsets;
    void* counts;  // null: not stored
    void* args;
    u64 graph_stride, relation_stride, position_stride;
    u64* next_tuple;
    u64* next_arg;
    u64* run_tuples;
    u64* run_args;
    const u64* entity;           // [slice] the first entity of each graph
    const u64* collection_base;  // [slice, num_collections] the first entity of each collection in each graph
    u32 num_collections;
    const u32* kept;             // [num_kept, slice] the kept counts
    const u32* items;            // per input: the items of an input without counts (the same in every graph)
    const u64* ordinals;         // [num_targets, slice]
    const u64* target_ordinals;  // [num_targets, slice]
    const u64* target_entity;    // [slice] the entity of each graph's first target
    const u64* target_at;        // [slice] the position of each graph's first target in the target arrays
    u8* entity_role;             // the entity arrays (null: not stored)
    void* entity_ref;
    void* targets;               // the target arrays (null: not stored)
    u8* target_group;
};

namespace
{
/// The items of input `k` (an object-rows or sequence input) in graph g: its live rows or its retained items.
struct ItemsOf
{
    const i32* count = nullptr;  // null: `fixed` in every graph
    u32 keep = 0;
    u32 fixed = 0;

    ItemsOf() = default;
    ItemsOf(const LeanSweep& s, u32 k)
        : count(s.call->inputs[k].count),
          keep(s.call->inputs[k].kind == k_input_rows ? ~u32{0} : s.call->inputs[k].keep_last), fixed(s.items[k])
    {
    }
    [[nodiscard]] u32 operator()(u64 g) const
    {
        return count ? std::min(static_cast<u32>(count[g]), keep) : fixed;
    }
};

/// The cell of a relation in the instance of graph g, its instance's view kept across graphs of one instance.
struct CellCursor
{
    const LeanSweep& s;
    const u32* cells;  // [instances]
    u32 instance = ~u32{0};
    u32 cell = k_no_lean_cell;
    InstanceView v{};

    CellCursor(const LeanSweep& sweep, u32 relation)
        : s(sweep), cells(sweep.lean->cell_of.data() + u64{relation} * sweep.instances)
    {
    }
    /// The cell of graph g (null: none), with `v` its instance's view.
    const LeanCell* at(u64 g)
    {
        const u32 i = s.task_ids ? static_cast<u32>(s.task_ids[g]) : 0u;
        if (i != instance)
        {
            instance = i;
            cell = cells[i];
            if (cell != k_no_lean_cell)
                v = instance_view(s.p->view, i);
        }
        return cell == k_no_lean_cell ? nullptr : &s.lean->cells[cell];
    }
};

/// The words of a word source (k_words_*) in each graph: row g at base + g * stride (stride 0: a row without set bits).
struct SourceRows
{
    const u64* base = nullptr;
    u64 stride = 0;

    SourceRows() = default;
    SourceRows(const LeanSweep& s, u32 source)
    {
        if (source == k_words_fluent)
        {
            base = s.states.data;
            stride = s.states.stride ? s.states.stride : s.states.words + s.states.numeric_words;
        }
        else if (source == k_words_derived)
        {
            base = s.p->in.derived ? s.p->in.derived : s.zeros;
            stride = s.p->in.derived ? s.p->s.derived_stride : 0u;
        }
        else
        {
            const InputView& in = s.call->inputs[source - k_words_input];
            base = in.words ? in.words : s.zeros;
            stride = in.words ? in.stride : 0u;
        }
    }
    [[nodiscard]] const u64* operator()(u64 g) const { return base + g * stride; }
};

/// What the routine of a relation reads of graph g (the j-th of the sweep).
struct SweepGraph
{
    const LeanSweep& s;
    const InstanceView* v;
    u64 g, j;
    const u64* a = nullptr;  // a mask cell: the word rows of its sources
    const u64* b = nullptr;
    const i32* objects = nullptr;  // an object-rows cell: the graph's rows
    u64 target = 0;                // the entity of the first per-tuple target

    [[nodiscard]] const InstanceView& view() const { return *v; }
    [[nodiscard]] const SpecCall& call() const { return *s.call; }
    [[nodiscard]] u64 graph() const { return g; }
    [[nodiscard]] u64 entity_base() const { return s.entity[j]; }
    [[nodiscard]] const u64* first_words(const LeanCell&) const { return a; }
    [[nodiscard]] const u64* second_words(const LeanCell&) const { return b; }
    [[nodiscard]] const i32* rows(const LeanCell&) const { return objects; }
    [[nodiscard]] u64 collection_base(u32 k) const { return s.collection_base[j * s.num_collections + k]; }
    [[nodiscard]] u64 first_target() const { return target; }
    template<class I>
    void general(const LeanCell& c, I* dst) const
    {
        const RowInput row{s.states.row(g), s.p->derived_of(g, *v)};
        (void)fill_custom_cell<I>(s.call->custom.cells[c.cell], s.call->custom.slots + c.projection, *v, row,
                                  s.call->inputs, g, s.entity[j], s.collection_base + j * s.num_collections, dst);
    }
};

/// Writes relation `rel`, its cells of shape S, in every graph of the sweep: per graph its count (the kept one, or with
/// Derived the items of its input), its offsets, from its first argument on its tuples, and the entities and entries of
/// its per-tuple targets.
template<class I, class S, bool Derived = false>
void sweep_relation(const LeanSweep& s, const LeanRelation& rel)
{
    constexpr LeanKind source = S::source;
    // the cells of rows, items and pairs have the same constants in every instance; the others are read per instance
    constexpr bool by_instance = source != LeanKind::Rows && source != LeanKind::Items && source != LeanKind::Pairs;
    const u32 r = rel.relation;
    I* offsets = static_cast<I*>(s.offsets) + r * s.relation_stride;
    I* arg_offsets = static_cast<I*>(s.arg_offsets) + r * s.relation_stride;
    I* counts = s.counts ? static_cast<I*>(s.counts) + r : nullptr;
    I* args = static_cast<I*>(s.args);
    const u64 os = s.graph_stride, ps = s.position_stride, R = s.R, arity = rel.arity, slice = s.hi - s.lo;
    u64* next_tuple = ps ? s.next_tuple : s.run_tuples + r;
    u64* next_arg = ps ? s.next_arg : s.run_args + r;
    const LeanCell& cell = s.lean->cells[rel.cell];
    const ObjectColumns<S::objects, S::layout> o(cell, s.call->custom.slots + cell.projection);
    CellCursor cells(s, r);
    // the counts: the items of the relation's input, or the kept ones
    const u32* kept = Derived ? nullptr : s.kept + u64{rel.stored} * slice;
    ItemsOf items;
    if constexpr (Derived)
        items = ItemsOf(s, rel.operand);
    SourceRows first, second;
    if constexpr (k_mask_source<source>)
    {
        first = SourceRows(s, cell.source);
        second = SourceRows(s, cell.source2);
    }
    const i32* objects = nullptr;
    u64 row = 0;
    if constexpr (source == LeanKind::Rows)
    {
        const InputView& in = s.call->inputs[rel.operand];
        objects = in.objects;
        row = in.extent * in.arity;
    }
    const bool targets = k_item_source<source> && rel.target != k_no_lean_target;
    const u64* ordinals = targets ? s.ordinals + u64{rel.target} * slice : nullptr;
    const u64* target_ordinals = targets ? s.target_ordinals + u64{rel.target} * slice : nullptr;
    for (u64 g = s.lo, j = 0; g < s.hi; ++g, ++j)
    {
        const u32 n = Derived ? items(g) : kept[j];
        const u64 t = next_tuple[j * ps], a = next_arg[j * ps];
        offsets[g * os] = static_cast<I>(t);
        arg_offsets[g * os] = static_cast<I>(a);
        if (counts)
            counts[g * R] = static_cast<I>(n);
        next_tuple[j * ps] = t + n;
        next_arg[j * ps] = a + static_cast<u64>(n) * arity;
        if (n == 0u)
            continue;
        // a graph with tuples has the relation's cell in its instance
        const LeanCell* c = by_instance ? cells.at(g) : &cell;
        SweepGraph x{s, &cells.v, g, j};
        if constexpr (k_mask_source<source>)
        {
            x.a = first(g);
            x.b = second(g);
        }
        if constexpr (source == LeanKind::Rows)
            x.objects = objects + g * row;
        if (targets)
        {
            const u64 before = target_ordinals[j], at = s.target_at[j] + before, ordinal = ordinals[j];
            x.target = s.target_entity[j] + before;
            if (s.entity_role)
            {
                u8* role = s.entity_role + x.target;
                I* ref = static_cast<I*>(s.entity_ref) + x.target;
                for (u32 k = 0; k < n; ++k)
                {
                    role[k] = static_cast<u8>(c->role);
                    ref[k] = static_cast<I>(ordinal + k);
                }
            }
            if (s.targets)
            {
                I* entity = static_cast<I*>(s.targets) + at;
                u8* group = s.target_group + at;
                for (u32 k = 0; k < n; ++k)
                {
                    entity[k] = static_cast<I>(x.target + k);
                    group[k] = static_cast<u8>(c->group);
                }
            }
        }
        write_tuples<I, S>(*c, o, x, n, args + a);
    }
}

/// Writes a relation without a tuple in any graph of the sweep: per graph its count and offsets.
template<class I>
void sweep_empty(const LeanSweep& s, const LeanRelation& rel)
{
    const u32 r = rel.relation;
    I* offsets = static_cast<I*>(s.offsets) + r * s.relation_stride;
    I* arg_offsets = static_cast<I*>(s.arg_offsets) + r * s.relation_stride;
    I* counts = s.counts ? static_cast<I*>(s.counts) + r : nullptr;
    const u64 os = s.graph_stride, ps = s.position_stride, R = s.R;
    const u64* next_tuple = ps ? s.next_tuple : s.run_tuples + r;
    const u64* next_arg = ps ? s.next_arg : s.run_args + r;
    for (u64 g = s.lo, j = 0; g < s.hi; ++g, ++j)
    {
        offsets[g * os] = static_cast<I>(next_tuple[j * ps]);
        arg_offsets[g * os] = static_cast<I>(next_arg[j * ps]);
        if (counts)
            counts[g * R] = static_cast<I>(0);
    }
}

// ------------------------------------------------------------------------------------------------ the routines

/// The routines of one shape (an entry of LeanShapes).
struct ShapeRoutines
{
    LeanKind source;
    u32 anchors;
    u32 objects;
    LeanObjects layout;
    LeanFill<i32> fill32;
    LeanFill<i64> fill64;
    LeanSweepFill<i32> sweep32;
    LeanSweepFill<i64> sweep64;
    LeanSweepFill<i32> derived32;  // the relation's counts are the items of its input (rows, items; null: never)
    LeanSweepFill<i64> derived64;
};

template<class S>
constexpr ShapeRoutines shape_routines()
{
    constexpr bool derivable = S::source == LeanKind::Rows || S::source == LeanKind::Items;
    if constexpr (derivable)
        return {S::source,
                S::anchors,
                S::objects,
                S::layout,
                &fill_shape<i32, S>,
                &fill_shape<i64, S>,
                &sweep_relation<i32, S>,
                &sweep_relation<i64, S>,
                &sweep_relation<i32, S, true>,
                &sweep_relation<i64, S, true>};
    else
        return {S::source,
                S::anchors,
                S::objects,
                S::layout,
                &fill_shape<i32, S>,
                &fill_shape<i64, S>,
                &sweep_relation<i32, S>,
                &sweep_relation<i64, S>,
                nullptr,
                nullptr};
}

template<class... S>
constexpr std::array<ShapeRoutines, sizeof...(S)> shape_table(ShapeList<S...>)
{
    return {shape_routines<S>()...};
}

/// The routines of every listed shape.
constexpr auto k_shapes = shape_table(LeanShapes{});

/// The routines of a cell or relation of kind `kind` with `anchors` anchors and `objects` objects in layout `layout`:
/// its listed shape, or the generic routine of its kind and anchors (null: none).
const ShapeRoutines* find_shape(LeanKind kind, u32 anchors, u32 objects, LeanObjects layout)
{
    const ShapeRoutines* generic = nullptr;
    for (const ShapeRoutines& shape : k_shapes)
    {
        if (shape.source != kind || shape.anchors != anchors)
            continue;
        if (shape.objects == objects && shape.layout == layout)
            return &shape;
        if (shape.objects == k_any &&
            (shape.layout == LeanObjects::Auxiliary) == (layout == LeanObjects::Auxiliary))
            generic = &shape;
    }
    return generic;
}

/// The lean cell of custom cell `c` (index `index` of the view's cells, CustomCellInfo `info`) with the slots `slots`;
/// `stride`: the objects of a row of its input (object rows).
LeanCell lean_cell(const CustomCell& c, const CustomCellInfo& info, const CustomSlot* slots, u32 index, u32 stride)
{
    LeanCell l{};
    l.kind = LeanKind::General;
    l.relation = c.relation;
    l.arity = c.arity;
    l.cell = index;
    l.projection = c.projection;
    l.source = l.source2 = k_words_fluent;
    l.a = c.a;
    l.b = c.b;
    l.operand = c.operand;
    l.stride = stride;
    l.group = k_no_target_group;
    l.stored = k_lean_derived;
    l.objects = c.arity;
    l.layout = LeanObjects::Slots;
    // a tuple of objects alone: in order, by up to k_lean_columns columns, or by the slots' columns
    const bool objects_only =
        c.arity != 0u && std::all_of(slots, slots + c.arity, [](const CustomSlot& slot) { return slot.kind == k_slot_object; });
    if (objects_only)
    {
        bool identity = true;
        for (u32 k = 0; k < c.arity; ++k)
            identity = identity && slots[k].column == k;
        const bool columns = !identity && c.arity <= k_lean_columns &&
                             std::all_of(slots, slots + c.arity, [](const CustomSlot& slot) { return slot.column < 256u; });
        l.layout = identity ? LeanObjects::Identity : columns ? LeanObjects::Columns : LeanObjects::Slots;
        if (columns)
            for (u32 k = 0; k < c.arity; ++k)
                l.columns[k] = static_cast<u8>(slots[k].column);
    }
    const auto set_range = [&](u32 a, u32 b)
    {
        l.w0 = a >> 6;
        l.w1 = (b - 1u) >> 6;
        l.m0 = ~u64{0} << (a & 63u);
        l.m1 = ~u64{0} >> (63u - ((b - 1u) & 63u));
        if (l.w0 == l.w1)
            l.m0 = l.m1 = l.m0 & l.m1;
    };
    const CustomKernel kernel = custom_kernel(c.op, slots, c.arity);
    const CustomOp op = static_cast<CustomOp>(c.op);
    switch (op)
    {
    case CustomOp::FluentFacts:
    case CustomOp::DerivedFacts:
    case CustomOp::InputFacts:
    case CustomOp::Difference:
    case CustomOp::Intersection:
        if (!objects_only || c.a >= c.b)
            break;
        l.source = op == CustomOp::FluentFacts ? k_words_fluent : op == CustomOp::DerivedFacts ? k_words_derived
                                                                                                : c.operand;
        l.source2 = op == CustomOp::Difference || op == CustomOp::Intersection ? c.operand2 : l.source;
        set_range(c.a, c.b);
        l.kind = op == CustomOp::Difference     ? LeanKind::Difference
                 : op == CustomOp::Intersection ? LeanKind::Intersection
                                                : LeanKind::Facts;
        break;
    case CustomOp::StaticFacts:
        if (objects_only)
            l.kind = LeanKind::Static;
        break;
    case CustomOp::Rows:
        if (objects_only)
            l.kind = LeanKind::Rows;
        break;
    case CustomOp::Items:
    case CustomOp::Pairs:
        if (kernel == (op == CustomOp::Items ? CustomKernel::Item : CustomKernel::LeftRight))
        {
            l.kind = op == CustomOp::Items ? LeanKind::Items : LeanKind::Pairs;
            l.collection = slots[0].collection;
            l.anchors = op == CustomOp::Items ? 1u : 2u;
            l.objects = 0;
            l.layout = LeanObjects::Identity;
        }
        break;
    case CustomOp::ItemLiterals:
    case CustomOp::ItemActions:
        // the plain layout without the predicate: [per-tuple target]? + the item + its objects in order +
        // [auxiliary]?
        if ((info.flags & (k_cell_plain | k_cell_predicate)) == k_cell_plain &&
            ((info.flags & k_cell_auxiliary) == 0u || (info.flags & k_cell_trailing_auxiliary) != 0u))
        {
            const bool target = (info.flags & k_cell_target) != 0u;
            l.kind = op == CustomOp::ItemLiterals ? LeanKind::ItemLiterals : LeanKind::ItemActions;
            l.collection = info.collection;
            l.anchors = target ? 2u : 1u;
            l.objects = info.objects;
            l.layout = (info.flags & k_cell_trailing_auxiliary) != 0u ? LeanObjects::Auxiliary : LeanObjects::Identity;
            l.group = info.target_group;
            l.role = target ? slots[0].collection : 0u;
            l.mask = c.operand2;
            if (op == CustomOp::ItemLiterals && c.a < c.b)
                set_range(c.a, c.b);
        }
        break;
    default: break;
    }
    if (l.kind == LeanKind::General)
    {
        l.anchors = 0;
        l.objects = c.arity;
        l.layout = LeanObjects::Slots;
    }
    const ShapeRoutines* shape = find_shape(l.kind, l.anchors, l.objects, l.layout);
    l.fill32 = shape->fill32;
    l.fill64 = shape->fill64;
    return l;
}

// ------------------------------------------------------------------------------------------------ the inputs

/// Binds the call's inputs for member `m`'s graphs: the word sources of a missing state-words input and the items of an
/// input without counts (the same in every graph), and the inputs whose rows change with the graph (lean_words,
/// lean_counted). Returns whether an input without counts has items (then no graph is empty).
bool bind_lean_call(const FlatPass& p, Member& m)
{
    const SpecCall& call = p.call;
    const LeanProgram& lean = *p.lean;
    m.lean_sources.assign(k_words_input + call.num_inputs, lean.zeros.data());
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
                                                 rows ? ~u32{0} : in.keep_last, k, checked ? 1u : 0u,
                                                 lean.weight[k], lean.weight_args[k]});
        }
        else
        {
            // object rows without counts have no live row (input_items): their rows are never read
            const u32 n = input_items(in, 0);
            live = live || n != 0u;
            m.lean_items[k] = in.kind == k_input_rows ? n : std::min(n, in.keep_last);
        }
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

/// The inputs of a member's call that change with the graph, held in locals by the count pass.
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

    /// Binds the word sources of graph g: its fluent and derived words and the rows of the state-words inputs given.
    void bind_sources(const u64* atoms, const u64* derived, const u64* zeros, u64 g) const
    {
        sources[k_words_fluent] = atoms;
        sources[k_words_derived] = derived ? derived : zeros;
        for (u32 i = 0; i < num_words; ++i)
            sources[k_words_input + words[i].input] = words[i].words + g * words[i].stride;
    }
};

// ------------------------------------------------------------------------------------------------ the collections

/// A collection of the call as the fill pass writes it: its sequence's counts, heads and the fields it exports.
template<class I>
struct LeanCollection
{
    const i32* count;  // null: `fixed` items in every graph
    const i32* head;
    u64 extent;
    u32 keep;
    u32 fixed;    // the input's items without counts (input_items)
    u8 role;
    u32 fields;   // the exported fields
    const i32* const* in;  // per exported field, the input field's [G, H] array
    i32* const* out;       // per exported field, the batch array
    I* offsets;
    I* entity;
};

/// Writes the retained items [j, end) of a collection's graph, item j in physical slot `slot` + (j - first j): the
/// entities' role and reference, the collection's entity ids from `at` and its F (1 or 2) exported fields. A graph
/// retains a few items: the loops stay scalar (vectorized, their alias checks and remainders cost more).
template<class I, u32 F>
inline void collection_items(const LeanCollection<I>& c, const i32* const* src, u32 j, u32 end, u64 slot, u64 at,
                             u64 base, u32 start, u8* role, I* ref)
{
    const u32 n = end - j;
    const u64 first = base + j;
    if (role)
    {
        u8* r = role + first;
        I* e = ref + first;
        MYMYR_NOVECTOR
        for (u32 k = 0; k < n; ++k)
        {
            r[k] = c.role;
            e[k] = static_cast<I>(start + j + k);
        }
    }
    I* entity = c.entity + at + j;
    i32* out0 = F >= 1 ? c.out[0] + at + j : nullptr;
    i32* out1 = F >= 2 ? c.out[1] + at + j : nullptr;
    const i32* in0 = F >= 1 ? src[0] + slot : nullptr;
    const i32* in1 = F >= 2 ? src[1] + slot : nullptr;
    MYMYR_NOVECTOR
    for (u32 k = 0; k < n; ++k)
    {
        entity[k] = static_cast<I>(first + k);
        if constexpr (F >= 1)
            out0[k] = in0[k];
        if constexpr (F >= 2)
            out1[k] = in1[k];
    }
}

/// Writes the entities of collection `c` in graph g from entity `base` on and its entries from `at` on (one run of
/// slots, or two when the retained items pass the end of a ring); returns the items written.
template<class I, u32 F>
inline u32 collection_graph(const LeanCollection<I>& c, u64 g, u64 at, u64 base, u8* role, I* ref)
{
    const u32 total = c.count ? static_cast<u32>(c.count[g]) : c.fixed;
    const u32 used = std::min(total, c.keep), start = total - used;
    c.offsets[g] = static_cast<I>(at);
    if (used == 0u)
        return 0u;
    u64 first = start;
    if (c.head)
    {
        first += static_cast<u64>(c.head[g]);
        if (first >= c.extent)
            first -= c.extent;
    }
    if constexpr (F > 2)
    {
        // more fields: each item's from their own rows
        for (u32 j = 0; j < used; ++j)
        {
            const u64 slot = first + j < c.extent ? first + j : first + j - c.extent;
            if (role)
            {
                role[base + j] = c.role;
                ref[base + j] = static_cast<I>(start + j);
            }
            c.entity[at + j] = static_cast<I>(base + j);
            for (u32 f = 0; f < c.fields; ++f)
                c.out[f][at + j] = c.in[f][g * c.extent + slot];
        }
        return used;
    }
    else
    {
        const i32* src[F == 0 ? 1 : F] = {};
        for (u32 f = 0; f < F; ++f)
            src[f] = c.in[f] + g * c.extent;
        const u32 wrap = first + used <= c.extent ? used : static_cast<u32>(c.extent - first);
        collection_items<I, F>(c, src, 0u, wrap, first, at, base, start, role, ref);
        if (wrap != used)
            collection_items<I, F>(c, src, wrap, used, 0u, at, base, start, role, ref);
        return used;
    }
}

template<class I>
using CollectionWriter = u32 (*)(const LeanCollection<I>&, u64, u64, u64, u8*, I*);

template<class I>
CollectionWriter<I> collection_writer(u32 fields)
{
    switch (fields)
    {
    case 0: return &collection_graph<I, 0>;
    case 1: return &collection_graph<I, 1>;
    case 2: return &collection_graph<I, 2>;
    default: return &collection_graph<I, 3>;
    }
}

/// Keeps g as the first graph of the slice with the fault `kind`, unless an earlier one has it.
[[gnu::cold, gnu::noinline]] void refuse_graph(u64& kind, u64 g) { kind = std::min(kind, g); }
}  // namespace

// ------------------------------------------------------------------------------------------------ the program

bool FlatPass::lean_custom(const FlatPass& p)
{
    // a call of one graph of a program that LeanSingle does not take costs the passes more than the shared rules
    return p.context.lean_program() && (p.context.lean_program()->single || p.graphs > 1) && !p.layered && !p.lanes &&
           !p.simple && !p.evaluate && !p.starts_stride &&
           !p.in.actions && !p.in.goal_pos && !p.in.goal_derived_pos && !p.in.slot_map && !p.in.slot_maps;
}

std::shared_ptr<const LeanProgram> build_lean_program(const EncodingContext& context)
{
    const EncodingSchema& schema = context.schema();
    // the targets of the definition's own relations are the only ones
    if (schema.has_goal_complete() || !schema.options().targets.empty() || schema.has_horizon() ||
        schema.has_history())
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
    const u32 R = static_cast<u32>(schema.num_relations());
    lean->first.reserve(view.num_instances + 1u);
    lean->first.push_back(0);
    lean->derived.reserve(view.num_instances);
    lean->cell_of.assign(u64{R} * view.num_instances, k_no_lean_cell);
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
            const u32 stride = static_cast<CustomOp>(c.op) == CustomOp::Rows ? inputs[c.operand].arity : 0u;
            lean->cell_of[u64{c.relation} * view.num_instances + instance] = static_cast<u32>(lean->cells.size());
            const LeanCell& cell = lean->cells.emplace_back(
                lean_cell(c, info, custom.slots + c.projection, static_cast<u32>(&c - custom.cells), stride));
            const LeanKind kind = cell.kind;
            // an item cell, per-tuple targets or the auxiliary entity in another layout take the shared rules
            if ((is_item_op(c.op) || info.target_group != k_no_target_group) &&
                kind != LeanKind::ItemLiterals && kind != LeanKind::ItemActions)
                return nullptr;
            if ((info.flags & k_cell_auxiliary) != 0u && cell.layout != LeanObjects::Auxiliary)
                return nullptr;
            lean->auxiliary = lean->auxiliary || cell.layout == LeanObjects::Auxiliary;
            lean->single = lean->single && kind != LeanKind::ItemLiterals && kind != LeanKind::ItemActions;
            lean->reads_sources = lean->reads_sources || kind == LeanKind::General || kind == LeanKind::Facts ||
                                  kind == LeanKind::Difference || kind == LeanKind::Intersection;
        }
        lean->first.push_back(static_cast<u32>(lean->cells.size()));
        lean->derived.push_back(reads_derived(v, false, false) ? 1u : 0u);
        lean->most_cells = std::max(lean->most_cells, cells.count);
    }
    lean->zeros.assign(widest, 0);
    // the relations: the shape their cells share and its routine; a relation of rows or items in every instance counts
    // the items of its input, every other one keeps its counts
    lean->relations.resize(R);
    lean->weight.assign(inputs.size(), 0u);
    lean->weight_args.assign(inputs.size(), 0u);
    // whether two cells of a relation read their objects at the same columns
    const auto same_objects = [&](const LeanCell& a, const LeanCell& b)
    {
        if (a.layout != b.layout || a.objects != b.objects)
            return false;
        for (u32 k = 0; k < a.objects; ++k)
            if (a.layout == LeanObjects::Columns ? a.columns[k] != b.columns[k]
                : a.layout == LeanObjects::Slots
                    ? custom.slots[a.projection + k].column != custom.slots[b.projection + k].column
                    : false)
                return false;
        return true;
    };
    for (u32 r = 0; r < R; ++r)
    {
        LeanRelation& rel = lean->relations[r];
        rel.relation = r;
        rel.arity = schema.relation(r).arity;
        rel.kind = LeanKind::General;
        rel.stored = k_lean_derived;
        rel.cell = k_no_lean_cell;
        rel.target = k_no_lean_target;
        bool same = true, everywhere = true;
        for (u32 instance = 0; instance < view.num_instances; ++instance)
        {
            const u32 at = lean->cell_of[u64{r} * view.num_instances + instance];
            if (at == k_no_lean_cell)
            {
                everywhere = false;
                continue;
            }
            const LeanCell& c = lean->cells[at];
            if (rel.cell == k_no_lean_cell)
            {
                rel.cell = at;
                rel.kind = c.kind;
                rel.operand = c.operand;
                continue;
            }
            const LeanCell& first = lean->cells[rel.cell];
            same = same && c.kind == rel.kind && c.operand == rel.operand && c.anchors == first.anchors &&
                   c.group == first.group && c.role == first.role && same_objects(c, first);
        }
        if (rel.cell == k_no_lean_cell)
        {
            rel.sweep32 = &sweep_empty<i32>;
            rel.sweep64 = &sweep_empty<i64>;
            continue;
        }
        if (!same)
        {
            // the cells of an item relation share their shape: the definition gives it
            if (rel.kind == LeanKind::ItemLiterals || rel.kind == LeanKind::ItemActions)
                return nullptr;
            rel.kind = LeanKind::General;
        }
        if ((rel.kind == LeanKind::Rows || rel.kind == LeanKind::Items) && everywhere)
        {
            lean->weight[rel.operand] += 1u;
            lean->weight_args[rel.operand] += rel.arity;
        }
        else
            rel.stored = lean->num_kept++;
        if (lean->cells[rel.cell].group != k_no_target_group)
            rel.target = lean->num_targets++;
        const LeanCell& first = lean->cells[rel.cell];
        const ShapeRoutines* shape =
            rel.kind == LeanKind::General ? find_shape(LeanKind::General, 0u, rel.arity, LeanObjects::Slots)
                                          : find_shape(rel.kind, first.anchors, first.objects, first.layout);
        const bool derived = rel.stored == k_lean_derived;
        rel.sweep32 = derived ? shape->derived32 : shape->sweep32;
        rel.sweep64 = derived ? shape->derived64 : shape->sweep64;
    }
    // the call of one graph writes no target arrays: none for a schema with targets, even of relations without cells
    lean->single = lean->single && lean->num_targets == 0u && !schema.has_targets();
    // the cells whose counts the count pass keeps, per instance
    lean->kept_first.reserve(view.num_instances + 1u);
    for (u32 instance = 0; instance < view.num_instances; ++instance)
    {
        lean->kept_first.push_back(static_cast<u32>(lean->kept.size()));
        for (u32 i = lean->first[instance]; i < lean->first[instance + 1]; ++i)
        {
            LeanCell& c = lean->cells[i];
            c.stored = lean->relations[c.relation].stored;
            if (c.stored != k_lean_derived)
                lean->kept.push_back(i);
        }
    }
    lean->kept_first.push_back(static_cast<u32>(lean->kept.size()));
    return lean;
}

// ------------------------------------------------------------------------------------------------ the passes

void count_lean_range(const FlatPass& p, u32 t)
{
    const auto [lo, hi] = ThreadPool::slice(p.graphs, t, p.members);
    const u64 slice = hi - lo;
    Member& m = p.s.members[t];
    const LeanProgram& lean = *p.lean;
    m.entities = m.tuples = m.args = m.targets = m.history = m.numeric = 0;
    m.bad_id = m.narrow = m.bad_bits = m.bad_input = k_none;
    m.narrow_goal = m.bad_goal_bits = m.bad_constants = k_none;
    m.narrow_subgoals = m.bad_subgoal_bits = m.narrow_history = m.bad_history_bits = m.bad_history_count = k_none;
    m.bad_history_action = k_none;
    m.bad_slice = m.bad_action_order = m.bad_action_label = m.omitted = k_none;
    m.collection_totals.assign(p.call.num_collections, 0);
    // a graph is empty when the definition is input driven and none of its inputs has a row or item in it
    const bool always = bind_lean_call(p, m) || !p.call.input_driven;
    m.lean_counts.assign(lean.num_kept * slice, 0u);
    m.lean_item_sums.assign(p.call.num_inputs, 0u);
    if (!p.relation_major)
    {
        m.lean_tuples.resize(slice);
        m.lean_args.resize(slice);
    }
    const u32 num_targets = lean.num_targets;
    const bool any_auxiliary = lean.auxiliary;
    m.lean_ordinals.resize(u64{num_targets} * slice);
    m.lean_target_ordinals.resize(u64{num_targets} * slice);
    m.lean_targets.assign(num_targets != 0u ? slice : 0u, 0u);
    m.lean_auxiliary.assign(lean.auxiliary ? slice : 0u, 0u);
    u8* graph_auxiliary = m.lean_auxiliary.data();
    const LeanBound bound(m);
    // the tuples of the relations over the inputs without counts: the same in every graph with a custom part
    u64 fixed_tuples = 0, fixed_args = 0;
    for (u32 k = 0; k < p.call.num_inputs; ++k)
    {
        fixed_tuples += u64{m.lean_items[k]} * lean.weight[k];
        fixed_args += u64{m.lean_items[k]} * lean.weight_args[k];
    }
    const LeanCell* cells = lean.cells.data();
    const u32* kept = lean.kept.data();
    const u32* kept_first = lean.kept_first.data();
    const u8* reads_derived = lean.derived.data();
    const u64* zeros = lean.zeros.data();
    u64* collection_totals = m.collection_totals.data();
    u64* item_sums = m.lean_item_sums.data();
    u32* counts = m.lean_counts.data();
    u64* graph_tuples = p.relation_major ? nullptr : m.lean_tuples.data();
    u64* graph_args = p.relation_major ? nullptr : m.lean_args.data();
    u64* ordinals = m.lean_ordinals.data();
    u64* target_ordinals = m.lean_target_ordinals.data();
    u64* graph_targets = m.lean_targets.data();
    const LeanRelation* relations = lean.relations.data();
    const u32 R = p.R;
    const i32* task_ids = p.in.task_ids;
    const rl::StateBatchView states = p.in.states;
    const u32 instances = p.view.num_instances, width = states.words;
    const SpecCall& call = p.call;
    u64 entities = 0, tuples = 0, args = 0, targets = 0, present = 0;
    bool saturated = false;  // a sum passed 64 bits: every sum saturates
    LeanGraph x{bound.sources, bound.items, bound.rows, nullptr, &call, 0, nullptr, nullptr, 0, nullptr};
    InstanceViews views(p.view);
    for (u64 g = lo; g < hi; ++g)
    {
        const u64 j = g - lo;
        if (graph_tuples)
            graph_tuples[j] = graph_args[j] = 0;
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
        ++present;
        // the relations over the items of an input with counts
        u64 gt = fixed_tuples, ga = fixed_args;
        for (u32 i = 0; i < bound.num_counted; ++i)
        {
            const LeanCounted& in = bound.counted[i];
            const u32 n = bound.items[in.input];
            gt += u64{n} * in.weight;
            ga += u64{n} * in.weight_args;
            item_sums[in.input] += n;
        }
        // the relations whose counts are kept
        const u32 from = kept_first[instance], to = kept_first[instance + 1];
        if (from != to)
        {
            if (lean.reads_sources)
                bound.bind_sources(atoms, derived, zeros, g);
            x.v = &v;
            x.g = g;
            x.atoms = atoms;
            x.derived = derived;
            for (u32 i = from; i < to; ++i)
            {
                const LeanCell& c = cells[kept[i]];
                const u32 n = count_cell(c, x);
                counts[c.stored * slice + j] = n;
                gt += n;
                ga += static_cast<u64>(n) * c.arity;
            }
            // the graph has an auxiliary entity when a tuple refers to it
            if (any_auxiliary) [[unlikely]]
                for (u32 i = from; i < to; ++i)
                {
                    const LeanCell& c = cells[kept[i]];
                    if (c.layout == LeanObjects::Auxiliary && counts[c.stored * slice + j] != 0u)
                    {
                        graph_auxiliary[j] = 1u;
                        ++entities;
                        break;
                    }
                }
        }
        for (u32 k = 0; k < call.num_collections; ++k)
        {
            const u32 n = bound.items[call.collections[k].input];
            entities += n;  // each item is a row of an input in memory: the sum stays far below 64 bits
            collection_totals[k] += n;
        }
        if (num_targets != 0u)
        {
            // the per-tuple targets: per relation with targets, the graph's tuples and targets before its own (in
            // relation order), and the graph's targets, entities after its collections'
            u64 ordinal = 0, before = 0;
            for (u32 r = 0; r < R; ++r)
            {
                const LeanRelation& rel = relations[r];
                const u32 n = rel.cell == k_no_lean_cell        ? 0u
                              : rel.stored != k_lean_derived ? counts[rel.stored * slice + j]
                                                             : bound.items[rel.operand];
                if (rel.target != k_no_lean_target)
                {
                    ordinals[rel.target * slice + j] = ordinal;
                    target_ordinals[rel.target * slice + j] = before;
                    before += n;
                }
                ordinal += n;
            }
            graph_targets[j] = before;
            targets += before;
            entities += before;
        }
        if (graph_tuples)
        {
            graph_tuples[j] = gt;
            graph_args[j] = ga;
        }
        saturated |= __builtin_add_overflow(tuples, gt, &tuples);
        saturated |= __builtin_add_overflow(args, ga, &args);
    }
    m.entities = entities;
    m.targets = targets;
    m.tuples = saturated ? ~u64{0} : tuples;
    m.args = saturated ? ~u64{0} : args;
    if (p.relation_major)
    {
        // the tuples of each relation in the slice: its kept counts summed, or the items of its input
        m.tally.assign(p.R, 0);
        for (u32 k = 0; k < call.num_inputs; ++k)
            if (!call.inputs[k].count)
                item_sums[k] = u64{m.lean_items[k]} * present;
        for (const LeanRelation& rel : lean.relations)
        {
            if (rel.cell == k_no_lean_cell)
                continue;
            if (rel.stored == k_lean_derived)
                m.tally[rel.relation] = item_sums[rel.operand];
            else
            {
                const u32* run = counts + rel.stored * slice;
                u64 sum = 0;
                for (u64 j = 0; j < slice; ++j)
                    sum += run[j];
                m.tally[rel.relation] = sum;
            }
        }
    }
}

template<class I>
void fill_lean_range(const FlatPass& p, const FlatBuffers& b, const CollectionOut<I>* collections, u32 t)
{
    const auto [lo, hi] = ThreadPool::slice(p.graphs, t, p.members);
    const u64 slice = hi - lo;
    const LeanProgram& lean = *p.lean;
    Member& m = p.s.members[t];
    const SpecCall& call = p.call;
    const u32 num_collections = call.num_collections;
    // the collections of the call
    constexpr u32 k_local = 8;
    LeanCollection<I> local[k_local];
    CollectionWriter<I> local_writers[k_local];
    std::vector<LeanCollection<I>> spilled(num_collections > k_local ? num_collections : 0u);
    std::vector<CollectionWriter<I>> spilled_writers(num_collections > k_local ? num_collections : 0u);
    LeanCollection<I>* bound = num_collections > k_local ? spilled.data() : local;
    CollectionWriter<I>* writers = num_collections > k_local ? spilled_writers.data() : local_writers;
    for (u32 k = 0; k < num_collections; ++k)
    {
        const CollectionView& collection = call.collections[k];
        const InputView& in = call.inputs[collection.input];
        // a missing input has no item in any graph: its fields are never read
        bound[k] = LeanCollection<I>{in.count,
                                     in.head,
                                     in.extent,
                                     in.keep_last,
                                     input_items(in, 0),
                                     static_cast<u8>(collection.role),
                                     collection.num_fields,
                                     nullptr,
                                     collections[k].fields,
                                     collections[k].offsets,
                                     collections[k].entity};
        writers[k] = collection_writer<I>(collection.num_fields);
    }
    // the input fields each collection exports, in collection order
    std::vector<const i32*> fields_in;
    for (u32 k = 0; k < num_collections; ++k)
    {
        const CollectionView& collection = call.collections[k];
        const InputView& in = call.inputs[collection.input];
        for (u32 f = 0; f < collection.num_fields; ++f)
            fields_in.push_back(in.fields ? in.fields[collection.fields[f]] : nullptr);
    }
    for (u32 k = 0, at = 0; k < num_collections; ++k)
    {
        bound[k].in = fields_in.data() + at;
        at += call.collections[k].num_fields;
    }
    if (m.lean_sources.size() != k_words_input + call.num_inputs)
        (void)bind_lean_call(p, m);
    // the graphs: their objects and collections, and where each starts
    m.lean_entity.resize(slice);
    m.lean_collection_base.resize(slice * num_collections);
    if (!p.relation_major)
    {
        m.lean_next_tuple.resize(slice);
        m.lean_next_arg.resize(slice);
    }
    const bool targets = lean.num_targets != 0u;
    m.lean_target_entity.resize(targets ? slice : 0u);
    m.lean_target_at.resize(targets ? slice : 0u);
    I* target_offsets = static_cast<I*>(b.target_offsets);
    u64 target = m.target_start;
    const i32* task_ids = p.in.task_ids;
    I* entity_offsets = static_cast<I*>(b.entity_offsets);
    I* num_objects = static_cast<I*>(b.num_objects);
    u8* entity_role = b.entity_role;
    I* entity_ref = static_cast<I*>(b.entity_ref);
    u64* first_entity = m.lean_entity.data();
    u64* collection_base = m.lean_collection_base.data();
    m.collection_run = m.collection_start;
    u64* collection_run = m.collection_run.data();
    u64 entity = m.entity_start, tuple = m.tuple_start, arg = m.arg_start;
    InstanceViews views(p.view);
    // `Events`: the graphs may have an auxiliary entity and per-tuple targets
    const auto fill_graphs = [&]<bool Events>()
    {
        for (u64 g = lo, j = 0; g < hi; ++g, ++j)
        {
            const u32 instance = task_ids ? static_cast<u32>(task_ids[g]) : 0u;
            const u32 objects = views.of(instance).num_objects;
            entity_offsets[g] = static_cast<I>(entity);
            b.task_ids[g] = task_ids ? task_ids[g] : 0;
            num_objects[g] = static_cast<I>(objects);
            if (entity_role)
            {
                std::fill_n(entity_role + entity, objects, static_cast<u8>(k_role_object));
                for (u32 o = 0; o < objects; ++o)
                    entity_ref[entity + o] = static_cast<I>(o);
            }
            first_entity[j] = entity;
            u64 next = entity + objects;  // the graph's collections follow its objects and its auxiliary entity
            if (Events && lean.auxiliary && m.lean_auxiliary[j])
            {
                if (entity_role)
                {
                    entity_role[next] = k_role_auxiliary;
                    entity_ref[next] = static_cast<I>(-1);
                }
                ++next;
            }
            for (u32 k = 0; k < num_collections; ++k)
            {
                collection_base[j * num_collections + k] = next;
                const u32 n = writers[k](bound[k], g, collection_run[k], next, entity_role, entity_ref);
                collection_run[k] += n;
                next += n;
            }
            // the graph's per-tuple targets follow its collections
            if (Events && target_offsets)
                target_offsets[g] = static_cast<I>(target);
            if (Events && targets)
            {
                m.lean_target_entity[j] = next;
                m.lean_target_at[j] = target;
                target += m.lean_targets[j];
                next += m.lean_targets[j];
            }
            if (!p.relation_major)
            {
                m.lean_next_tuple[j] = tuple;
                m.lean_next_arg[j] = arg;
                tuple += m.lean_tuples[j];
                arg += m.lean_args[j];
            }
            entity = next;
        }
    };
    if (lean.auxiliary || targets || target_offsets)
        fill_graphs.template operator()<true>();
    else
        fill_graphs.template operator()<false>();
    // the relations, one at a time over the graphs
    m.run_tuples = m.start_tuples;
    m.run_args = m.start_args;
    const LeanSweep s{&p,
                      &lean,
                      &call,
                      lo,
                      hi,
                      p.graphs,
                      p.R,
                      p.view.num_instances,
                      task_ids,
                      p.in.states,
                      lean.zeros.data(),
                      b.relation_offsets,
                      b.relation_arg_offsets,
                      b.relation_counts,
                      b.relation_args,
                      p.relation_major ? 1u : u64{p.R},
                      p.relation_major ? p.graphs : 1u,
                      p.relation_major ? 0u : 1u,
                      m.lean_next_tuple.data(),
                      m.lean_next_arg.data(),
                      m.run_tuples.data(),
                      m.run_args.data(),
                      first_entity,
                      collection_base,
                      num_collections,
                      m.lean_counts.data(),
                      m.lean_items.data(),
                      m.lean_ordinals.data(),
                      m.lean_target_ordinals.data(),
                      m.lean_target_entity.data(),
                      m.lean_target_at.data(),
                      entity_role,
                      entity_ref,
                      b.target_entity,
                      b.target_group};
    for (const LeanRelation& rel : lean.relations)
    {
        // a relation over the items of an input without any in the call has no tuple
        const bool none = rel.stored == k_lean_derived && rel.cell != k_no_lean_cell &&
                          !call.inputs[rel.operand].count && m.lean_items[rel.operand] == 0u;
        if constexpr (std::is_same_v<I, i32>)
            (none ? &sweep_empty<i32> : rel.sweep32)(s, rel);
        else
            (none ? &sweep_empty<i64> : rel.sweep64)(s, rel);
    }
}

template void fill_lean_range<i32>(const FlatPass&, const FlatBuffers&, const CollectionOut<i32>*, u32);
template void fill_lean_range<i64>(const FlatPass&, const FlatBuffers&, const CollectionOut<i64>*, u32);

// ------------------------------------------------------------------------------------------------ one graph

bool LeanSingle::applies(const EncodingContext& context, const EncodeInput& in) noexcept
{
    const rl::StateBatchView& states = in.states;
    const LeanProgram* lean = context.lean_program();
    if (!lean || !lean->single || states.rows != 1 || !states.data || states.numeric_words != 0 ||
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
