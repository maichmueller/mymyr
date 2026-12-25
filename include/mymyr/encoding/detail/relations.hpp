#pragma once

// The relations of a relation definition (EncodingSpec) in one graph, written once for the host and for device kernels
// beside the native cells of lanes.hpp: the checks of the inputs a call passes beside the states, and per custom cell
// (custom_cells.hpp) the same count rule, upper bound and fill rule, plus the entities and exported fields of the
// definition's collections. Like lanes.hpp this header is part of the device-code subset: core types and lanes.hpp
// only, no standard containers, exceptions, allocation, virtual calls or lambdas, and it compiles as C++23 under nvcc.
//
// The tuples of a custom cell, in this order (a cell's count is the number of tuples its fill writes):
//   - FluentFacts, DerivedFacts, InputFacts: one tuple per set bit of the word source in the cell's slot range, in
//     ascending slot order; StaticFacts: the instance's static rows [a, b);
//   - Difference, Intersection: the bits of `a & ~b` / `a & b` of the two word sources in the slot range, ascending;
//     a missing optional input has no set bit;
//   - Rows: the first count[g] rows of the object-rows input, in input order, duplicates kept;
//   - Items: the retained items of the sequence, oldest first: used = min(count[g], keep_last) of them, the items
//     start = count[g] - used ... count[g] - 1 of the input;
//   - Pairs: (j + a, j + b) for j = 0 ... used - max(a, b) - 1 over the retained positions: max(used - max(a, b), 0)
//     tuples.
// A slot of a tuple is an object of the item (an instance-local object id plus the graph's entity base) or the entity
// of a collection that a position of the item refers to (the collection's first entity in the graph plus the retained
// position). The tuple layouts that most definitions have are specialized: the objects of a fact or row in column
// order (up to four), and the two sides of a pair; every other layout goes through the general projection loop
// (custom_kernel names the one a relation gets).
//
// Inputs. A state-words input is read like the states: row g at words + g * stride, numbered by the row's task. An
// object-rows input has count[g] live rows of [G, K, arity]; a sequence count[g] live items of [G, H] per field, the
// oldest first, or in the ring layout with head[g] the physical slot of the oldest item (logical position p of row g
// at slot (head[g] + p) mod H, no item shifted). Item indices (entity_ref of a collection's entity) are logical
// positions, never physical slots. input_fault checks a graph's inputs before any address is computed from them: the
// width of words and their bits, counts within [0, K] / [0, H], the objects of live rows and the ring heads; padding
// (rows and items past a count) is never read.
//
// Entities. A graph's entities are those of lanes.hpp (objects, auxiliary, goal, subgoal, action, history step,
// history target and virtual entities), followed by one block per collection of the definition in collection order:
// the retained items of its sequence, oldest first, with the collection's entity role and entity_ref the item's
// source index (its logical position in the input). The block of a collection is placed from the counts alone, so a
// relation can refer to entities whatever the order of the relations.

#include "mymyr/encoding/detail/custom_cells.hpp"
#include "mymyr/encoding/detail/kin.hpp"
#include "mymyr/encoding/detail/lanes.hpp"

#include <new>
#include <type_traits>

namespace mymyr::encoding::detail
{
/// One input of a definition in one call: its kind and shape from the definition and the call's arrays. A missing
/// optional input has null `words` (state words) or `count` (rows, sequence).
struct InputView
{
    u32 kind;        // k_input_*
    u32 arity;       // rows: the objects of a row
    u32 keep_last;   // sequence: the newest items retained
    u32 num_fields;  // sequence: the fields (`fields` entries)
    u64 extent;      // words: the words of a row (W); rows: the rows of a graph (K); sequence: its items (H)
    u64 stride;      // words: the words from one row to the next
    const u64* words;
    const i32* count;          // [G]
    const i32* head;           // sequence: [G] the ring heads (null: the oldest item first)
    const i32* objects;        // rows: [G, K, arity]
    const i32* const* fields;  // sequence: per field, [G, H]
    // sequence: its signed masks field (null masks.pos: none), the masks of the item in physical slot p of row g at
    // pos + g * stride + p * words (the derived ones likewise), and its tagged binding field (null schema: none), the
    // action of that item schema[g * H + p] with the objects binding[(g * H + p) * binding_width ...]
    encoding::LayerInput masks;
    const i32* schema;
    const i32* binding;
    u32 binding_width;
    u32 all_items;  // sequence without counts: every row has its `extent` items (a preset's history without counts)
    // The arrays that calls with links read alone (row_links.hpp).
    const i32* offsets;           // [G + 1] ragged rows instead of a count: those of graph g are the rows
                                  // [offsets[g], offsets[g + 1]) of the arrays, which have `extent` rows and no axis G
    const i32* first;             // [G] the serial number of the oldest row (null: 0): references hold serial numbers
    const StateColumn* states;    // per column, the states of a column of them
};

/// What the custom cells of a call read beside the context: the bound definition (custom_view), the inputs and the
/// collections, in the definition's order. `input_driven` is 1 when every relation of the definition takes its tuples
/// from an object-rows or sequence input (Rows, Items, Pairs, ItemLiterals, ItemActions): a graph whose such inputs
/// are all empty has no custom tuple and no collection entity (custom_graph_empty).
struct SpecCall
{
    CustomView custom;
    const InputView* inputs;
    u32 num_inputs;
    const CollectionView* collections;
    u32 num_collections;
    u32 input_driven;
    // The arrays that calls with links read alone (row_links.hpp).
    u32* links;                // the tables of the graph (link_words)
    const i32* action_offsets;  // [G + 1] the expansion rows of each graph, null without actions
    const u64* succ;           // [X, succ_stride] the states they lead to, and their derived words
    const u64* succ_derived;
    u64 succ_stride;
    u64 succ_derived_stride;
};

// ------------------------------------------------------------------------------------------------ the instance

/// The custom cells of one instance, ascending in relation id.
struct CustomCells
{
    const CustomCell* cells;
    u32 count;
    u32 needs;  // bit 0: a cell reads the row's derived words
};

MYMYR_HD CustomCells custom_cells(const CustomView& view, u32 instance)
{
    const u32* row = view.inst + static_cast<u64>(instance) * k_custom_columns;
    return {view.cells + row[k_custom_cell_offset], row[k_custom_cell_count], row[k_custom_needs]};
}

/// The traversal of one native cell list of an instance: the list's cells and the instance's custom cells, merged in
/// ascending relation id. An entry with k_custom_ref set is custom cell (entry & ~k_custom_ref) of the instance, any
/// other the native cell with that index in the list.
struct Traversal
{
    const u32* entries;
    u32 count;
};

MYMYR_HD Traversal custom_traversal(const CustomView& view, u32 instance, u32 list)
{
    const u32* row = view.inst + static_cast<u64>(instance) * k_custom_columns + k_custom_traversal + 2u * list;
    return {view.traversal + row[0], row[1]};
}

MYMYR_HD bool is_custom_entry(u32 entry) { return (entry & k_custom_ref) != 0u; }
MYMYR_HD u32 custom_entry_index(u32 entry) { return entry & ~k_custom_ref; }

/// The index of the native cell list that cell_list<Rows>(v, in) returns, among the k_traversal_lists lists: the
/// four base lists (0: with the instance's goal and actions, 1: with row goals and actions, 2 and 3: the same without
/// actions), then the twelve lists of rows with subgoal layers (4 ...), history steps (8 ...) or both (12 ...), then the
/// sixteen fixed lists (16 + 4 * extension + base) of rows with constant literals.
template<u32 Rows>
MYMYR_HD u32 cell_list_index(const RowInput& in)
{
    const u32 base = (in.goal_pos != nullptr ? 1u : 0u) + (in.actions.count != 0 ? 0u : 2u);
    u32 extension = 0;
    if (has_layers(Rows) && in.layers)
        extension = (in.layers->subgoals.layers != 0 ? 1u : 0u) | (in.layers->history.masks.layers != 0 ? 2u : 0u);
    if (has_row_constants<Rows>(in))
        return 16u + 4u * extension + base;
    return extension != 0 ? 4u + 4u * (extension - 1u) + base : base;
}

// ------------------------------------------------------------------------------------------------ inputs

/// Why a graph's inputs cannot be read, by the first fault of an input in this order: words narrower than the
/// instance's or with a bit it does not have, a count outside [0, K] (rows) or [0, H] (sequence), an object of a live
/// row outside the instance's objects, a ring head outside [0, H) (H > 0).
enum class InputFault : u32
{
    Valid,
    NarrowWords,
    ForeignBits,
    BadCount,
    BadObject,
    BadHead,
    NarrowMasks,  // a sequence's signed masks narrower than the instance's words (fluent or derived)
    BadAction,    // the action of a retained item: a schema the table does not have, or a binding that is not the
                  // instance's objects up to the schema's arity and -1 past it
    // of calls with links (row_links.hpp)
    BadOffsets,    // ragged offsets that decrease or pass the rows of the arrays
    BadFirst,      // a negative serial number
    NarrowStates,  // a column of states narrower than the instance's words (fluent or derived)
    ForeignStates,  // a state with a bit that the instance does not have
    BadRef,        // a value outside the rows or actions that a reference column names
    BadKey,        // a value that is no literal key
};

/// The fault of the signed masks at word `at` and `derived_at` and of the tagged binding of row `slot` of the arrays of
/// `in`.
MYMYR_HD InputFault item_row_fault(const InputView& in, const InstanceView& v, u64 at, u64 derived_at, u64 slot)
{
    const LayerInput& m = in.masks;
    if ((m.pos && any_bit_from(m.pos + at, v.words, v.fluent_slots)) ||
        (m.neg && any_bit_from(m.neg + at, v.words, v.fluent_slots)) ||
        (m.derived_pos && any_bit_from(m.derived_pos + derived_at, v.derived_words, v.derived_slots)) ||
        (m.derived_neg && any_bit_from(m.derived_neg + derived_at, v.derived_words, v.derived_slots)))
        return InputFault::ForeignBits;
    const i32 a = in.schema ? in.schema[slot] : -1;
    if (a == -1)
        return InputFault::Valid;
    if (a < 0 || static_cast<u32>(a) >= v.num_schemas || v.schema_arity[a] > in.binding_width)
        return InputFault::BadAction;
    const i32* binding = in.binding + slot * in.binding_width;
    for (u32 k = 0; k < in.binding_width; ++k)
        if (k < v.schema_arity[a] ? (binding[k] < 0 || static_cast<u32>(binding[k]) >= v.num_objects)
                                  : binding[k] != -1)
            return InputFault::BadAction;
    return InputFault::Valid;
}

/// The first fault of the signed masks and tagged bindings of the retained items of sequence `in` in graph g of
/// instance `v` (`row` the item's logical position); ForeignBits for a mask bit past the instance's slots.
MYMYR_HD InputFault item_fault(const InputView& in, const InstanceView& v, u64 g, u64& row)
{
    const u32 count = static_cast<u32>(in.count[g]);
    const u32 used = count < in.keep_last ? count : in.keep_last;
    if (used == 0)
        return InputFault::Valid;
    const LayerInput& m = in.masks;
    if (((m.pos || m.neg) && m.words < v.words) || ((m.derived_pos || m.derived_neg) && m.derived_words < v.derived_words))
        return InputFault::NarrowMasks;
    for (u32 p = count - used; p < count; ++p)
    {
        row = p;
        const u64 slot = in.head ? (static_cast<u64>(in.head[g]) + p) % in.extent : p;
        if (const InputFault fault =
                item_row_fault(in, v, g * m.stride + slot * m.words, g * m.derived_stride + slot * m.derived_words,
                               g * in.extent + slot);
            fault != InputFault::Valid)
            return fault;
    }
    return InputFault::Valid;
}

/// The first fault of `in` in graph g of instance `v`; for BadObject, `row` and `column` locate the object. Reads the
/// count, then only the live rows of the input and none of its items.
MYMYR_HD InputFault input_fault(const InputView& in, const InstanceView& v, u64 g, u64& row, u32& column)
{
    if (in.kind == k_input_words)
    {
        if (!in.words)
            return InputFault::Valid;
        if (in.extent < v.words)
            return InputFault::NarrowWords;
        return any_bit_from(in.words + g * in.stride, v.words, v.fluent_slots) ? InputFault::ForeignBits
                                                                              : InputFault::Valid;
    }
    if (!in.count)
        return InputFault::Valid;
    const i32 count = in.count[g];
    if (count < 0 || static_cast<u64>(count) > in.extent)
        return InputFault::BadCount;
    if (in.kind == k_input_rows)
    {
        const i32* objects = in.objects + g * in.extent * in.arity;
        for (u64 r = 0; r < static_cast<u64>(count); ++r)
            for (u32 k = 0; k < in.arity; ++k)
            {
                const i32 o = objects[r * in.arity + k];
                if (o < 0 || static_cast<u32>(o) >= v.num_objects)
                {
                    row = r;
                    column = k;
                    return InputFault::BadObject;
                }
            }
        return InputFault::Valid;
    }
    if (in.head && in.extent > 0 && (in.head[g] < 0 || static_cast<u64>(in.head[g]) >= in.extent))
        return InputFault::BadHead;
    if (in.masks.pos || in.masks.neg || in.masks.derived_pos || in.masks.derived_neg || in.schema)
        return item_fault(in, v, g, row);
    return InputFault::Valid;
}

/// The retained window of a sequence in graph g (a valid count): `used` items from source index `start` on.
struct SequenceWindow
{
    u32 used;
    u32 start;
};

/// The live items (rows) of an object-rows or sequence input in graph g: its count, none for a missing optional input.
MYMYR_HD u32 input_items(const InputView& in, u64 g)
{
    return in.count ? static_cast<u32>(in.count[g]) : in.all_items ? static_cast<u32>(in.extent) : 0u;
}

MYMYR_HD SequenceWindow sequence_window(const InputView& in, u64 g)
{
    const u32 count = input_items(in, g);
    const u32 used = count < in.keep_last ? count : in.keep_last;
    return {used, count - used};
}

/// The pairs (j + left, j + right) of `used` retained positions: max(used - max(left, right), 0).
MYMYR_HD u32 pair_count(u32 used, u32 left, u32 right)
{
    const u32 gap = left > right ? left : right;
    return used > gap ? used - gap : 0u;
}

/// The physical slot of the item at logical position `p` of graph g (p below its count): p, or in the ring layout
/// (head[g] + p) mod H.
MYMYR_HD u64 item_slot(const InputView& in, u64 g, u32 p)
{
    if (!in.head)
        return p;
    const u64 slot = static_cast<u64>(in.head[g]) + p;
    return slot >= in.extent ? slot - in.extent : slot;
}

/// The retained items of a sequence in graph g (a valid count) by physical slot, resolved once for the cells that read
/// them: retained position j (oldest first) is the item in slot first + j for j below `wrap`, and in slot j - wrap from
/// there on (a ring window that passes the end of the slots), `used` positions in all.
struct ItemRun
{
    u32 used;
    u32 first;
    u32 wrap;
};

MYMYR_HD ItemRun item_run(const InputView& in, u64 g, const SequenceWindow& w)
{
    if (!in.head || w.used == 0)
        return {w.used, w.start, w.used};
    u64 first = static_cast<u64>(in.head[g]) + w.start;
    if (first >= in.extent)
        first -= in.extent;
    const u64 room = in.extent - first;
    return {w.used, static_cast<u32>(first), w.used < room ? w.used : static_cast<u32>(room)};
}

MYMYR_HD ItemRun item_run(const InputView& in, u64 g) { return item_run(in, g, sequence_window(in, g)); }

/// The physical slot where part `part` (0, then 1) of a run starts, and the retained position it ends before.
MYMYR_HD u64 run_part_slot(const ItemRun& run, u32 part) { return part == 0u ? run.first : 0u; }
MYMYR_HD u32 run_part_end(const ItemRun& run, u32 part) { return part == 0u ? run.wrap : run.used; }

/// Whether graph g has no tuple of a custom cell and no entity of a collection: the definition is input driven
/// (SpecCall::input_driven) and every object-rows and sequence input of the call is empty in g.
MYMYR_HD_HOT bool custom_graph_empty(const SpecCall& call, u64 g)
{
    if (!call.input_driven)
        return false;
    for (u32 k = 0; k < call.num_inputs; ++k)
    {
        const InputView& in = call.inputs[k];
        if (in.kind != k_input_words && input_items(in, g) != 0)
            return false;
    }
    return true;
}

/// The words of word source `source` (k_words_*) in graph g: the row's fluent words, its derived words (null when the
/// graph reads none), or the row of a state-words input (null for a missing optional input).
MYMYR_HD const u64* source_words(u32 source, const RowInput& row, const InputView* inputs, u64 g)
{
    if (source == k_words_fluent)
        return row.atoms;
    if (source == k_words_derived)
        return row.derived;
    const InputView& in = inputs[source - k_words_input];
    return in.words ? in.words + g * in.stride : nullptr;
}

// ------------------------------------------------------------------------------------------------ counts and bounds

/// Word `w` of `a & ~b` (`negate`) or `a & b` over the bit range [lo, hi), the bits outside it cleared; a null `b` has
/// no set bit.
MYMYR_HD u64 pair_range_word(const u64* a, const u64* b, bool negate, u32 w, u32 lo, u32 hi)
{
    const u64 other = b ? b[w] : 0u;
    u64 x = a[w] & (negate ? ~other : other);
    if (w == (lo >> 6))
        x &= ~u64{0} << (lo & 63u);
    if (w == ((hi - 1u) >> 6))
        x &= ~u64{0} >> (63u - ((hi - 1u) & 63u));
    return x;
}

/// The set bits of `a & ~b` / `a & b` in [lo, hi).
MYMYR_HD u32 popcount_pair_range(const u64* a, const u64* b, bool negate, u32 lo, u32 hi)
{
    if (!a || lo >= hi)
        return 0u;
    if (!b && negate)
        return popcount_range(a, lo, hi);
    if (!b)
        return 0u;
    u32 n = 0;
    for (u32 w = lo >> 6; w <= ((hi - 1u) >> 6); ++w)
        n += popcount64(pair_range_word(a, b, negate, w, lo, hi));
    return n;
}

/// The tuples of custom cell `c` in graph g, whose inputs input_fault found valid.
MYMYR_HD u32 custom_cell_count(const CustomCell& c, const RowInput& row, const InputView* inputs, u64 g)
{
    switch (static_cast<CustomOp>(c.op))
    {
    case CustomOp::FluentFacts: return popcount_range(row.atoms, c.a, c.b);
    case CustomOp::DerivedFacts: return row.derived ? popcount_range(row.derived, c.a, c.b) : 0u;
    case CustomOp::StaticFacts: return c.b - c.a;
    case CustomOp::InputFacts:
    {
        const u64* words = source_words(c.operand, row, inputs, g);
        return words ? popcount_range(words, c.a, c.b) : 0u;
    }
    case CustomOp::Difference:
    case CustomOp::Intersection:
        return popcount_pair_range(source_words(c.operand, row, inputs, g), source_words(c.operand2, row, inputs, g),
                                   c.op == static_cast<u32>(CustomOp::Difference), c.a, c.b);
    case CustomOp::Rows:
    {
        const InputView& in = inputs[c.operand];
        return in.count ? static_cast<u32>(in.count[g]) : 0u;
    }
    case CustomOp::Items: return sequence_window(inputs[c.operand], g).used;
    case CustomOp::Pairs: return pair_count(sequence_window(inputs[c.operand], g).used, c.a, c.b);
    case CustomOp::ItemLiterals:
    case CustomOp::ItemActions:  // item_cell_count, which reads the view's schemas
    case CustomOp::Expression:
    case CustomOp::Actions:
    case CustomOp::Distinct:
    case CustomOp::Siblings:
    case CustomOp::Cousins:
    case CustomOp::DistinctActions: return 0u;  // count_general_cell
    }
    return 0u;
}

/// Whether a custom op reads the signed masks or the tagged bindings of a sequence's items.
MYMYR_HD bool is_item_op(u32 op)
{
    return op == static_cast<u32>(CustomOp::ItemLiterals) || op == static_cast<u32>(CustomOp::ItemActions);
}

/// The CustomCellInfo of custom cell `c` (an entry of view.cells).
MYMYR_HD const CustomCellInfo& cell_info(const CustomView& view, const CustomCell& c)
{
    return view.info[&c - view.cells];
}

/// The retained items of a sequence input in one graph and the rows of their masks and actions, bound once for the
/// item cells that read the input: the cells of a graph that read the same sequence reuse it (bound_items).
struct BoundItems
{
    u32 input;             // the input bound (k_unbound: none)
    ItemRun run;
    const u64* masks[4];   // row g of each mask, by k_item_mask_* bits: positive, negative, derived positive and
                           // derived negative; null without it
    u64 strides[2];        // the words of an item's fluent and of its derived masks
    const i32* schema;     // row g of the actions' schemas (null: none)
    const i32* binding;    // row g of their bindings, binding_width per item
    u32 binding_width;
};

inline constexpr u32 k_unbound = ~u32{0};

/// `bound` for sequence input `input` (`in`) in graph g, bound unless it already is.
MYMYR_HD_HOT const BoundItems& bound_items(BoundItems& bound, const InputView& in, u32 input, u64 g)
{
    if (bound.input == input)
        return bound;
    bound.input = input;
    bound.run = item_run(in, g);
    const LayerInput& m = in.masks;
    const u64 at = g * m.stride, derived_at = g * m.derived_stride;
    bound.masks[0] = m.pos ? m.pos + at : nullptr;
    bound.masks[k_item_mask_negative] = m.neg ? m.neg + at : nullptr;
    bound.masks[k_item_mask_derived] = m.derived_pos ? m.derived_pos + derived_at : nullptr;
    bound.masks[k_item_mask_derived | k_item_mask_negative] = m.derived_neg ? m.derived_neg + derived_at : nullptr;
    bound.strides[0] = m.words;
    bound.strides[1] = m.derived_words;
    bound.schema = in.schema ? in.schema + g * in.extent : nullptr;
    bound.binding = in.binding ? in.binding + g * in.extent * in.binding_width : nullptr;
    bound.binding_width = in.binding_width;
    return bound;
}

/// The flags count_graph gives the history steps of a graph, for the items `bound` of a declared history (their masks):
/// k_graph_bad_history if a mask of an item sets a bit outside the instance's slots (has_foreign_layer_bits), and
/// k_graph_omitted_literal if its derived masks set a bit of a predicate the encoding leaves out (has_omitted_bits).
MYMYR_HD u32 item_mask_flags(const InstanceView& v, const BoundItems& bound)
{
    // the bits from slot `slots` on, of the fluent (index 0) and the derived masks: the high bits of word `partial` (if
    // the slots end inside a word), then the words [whole, words)
    const u32 words[2] = {v.words, v.derived_words};
    u32 shift[2], partial[2], whole[2];
    for (u32 d = 0; d < 2u; ++d)
    {
        const u32 slots = d == 0u ? v.fluent_slots : v.derived_slots;
        shift[d] = slots & 63u;
        partial[d] = shift[d] != 0u && (slots >> 6) < words[d] ? slots >> 6 : words[d];
        whole[d] = (slots + 63u) >> 6;
    }
    u64 high[2] = {0u, 0u}, rest = 0;  // the masks' words `partial`, and their words from `whole` on, or-ed
    u32 flags = 0;
    // one loop over the items (in any order), the masks within
    for (u32 j = 0; j < bound.run.used; ++j)
    {
        const u64 slot = j < bound.run.wrap ? bound.run.first + j : j - bound.run.wrap;
        for (u32 k = 0; k < 4u; ++k)
        {
            if (!bound.masks[k])
                continue;
            const u32 d = (k & k_item_mask_derived) != 0u ? 1u : 0u;
            const u64* item = bound.masks[k] + slot * bound.strides[d];
            if (partial[d] < words[d])
                high[d] |= item[partial[d]];
            for (u32 w = whole[d]; w < words[d]; ++w)
                rest |= item[w];
            if (d == 1u && v.omits_derived && omitted_bits_lane(SoloGroup{}, v, item))
                flags |= k_graph_omitted_literal;
        }
    }
    for (u32 d = 0; d < 2u; ++d)
        if (partial[d] < words[d] && (high[d] >> shift[d]) != 0u)
            flags |= k_graph_bad_history;
    if (rest != 0u)
        flags |= k_graph_bad_history;
    return flags;
}

/// The mask words an ItemLiterals cell reads: the item in physical slot p has its words at `base + p * stride`, of
/// which the words first_word to last_word hold the cell's slot range [a, b) (the bits outside it cut by `head` and
/// `tail`). `base` is null without the cell's mask or with an empty range.
struct ItemCellWords
{
    const u64* base;
    u64 stride;
    u32 first_word, last_word;
    u64 head, tail;

    /// Word `w` of the item whose words start at `item`, cut to the range.
    MYMYR_HD_HOT u64 word(const u64* item, u32 w) const
    {
        u64 m = item[w];
        if (w == first_word)
            m &= head;
        if (w == last_word)
            m &= tail;
        return m;
    }
};

MYMYR_HD ItemCellWords item_cell_words(const CustomCell& c, const BoundItems& bound)
{
    const bool empty = c.a >= c.b;
    return {empty ? nullptr : bound.masks[c.operand2 & 3u],
            bound.strides[(c.operand2 & k_item_mask_derived) != 0u ? 1 : 0],
            c.a >> 6,
            (c.b - 1u) >> 6,
            ~u64{0} << (c.a & 63u),
            ~u64{0} >> (63u - ((c.b - 1u) & 63u))};
}

/// The literals of an ItemLiterals cell (its words `words`) over the retained items `run`.
MYMYR_HD u32 item_literal_count(const ItemCellWords& words, const ItemRun& run)
{
    if (!words.base)
        return 0u;
    u32 n = 0;
    u32 j = 0;
    for (u32 part = 0; part < 2u; ++part)
    {
        const u64* item = words.base + run_part_slot(run, part) * words.stride;
        const u32 end = run_part_end(run, part);
        if (words.first_word == words.last_word)
            for (const u64 mask = words.head & words.tail; j < end; ++j, item += words.stride)
                n += popcount64(item[words.first_word] & mask);
        else
            for (; j < end; ++j, item += words.stride)
                for (u32 w = words.first_word; w <= words.last_word; ++w)
                    n += popcount64(words.word(item, w));
    }
    return n;
}

/// Whether `schema` (a table schema id, or -1 for none) is one of the `count` schemas `schemas`.
MYMYR_HD_HOT bool schema_in(const u32* schemas, u32 count, i32 schema)
{
    for (u32 k = 0; k < count; ++k)
        if (static_cast<i32>(schemas[k]) == schema)
            return true;
    return false;
}

/// The retained items of `bound` whose action is of one of the schemas of ItemActions cell `c`.
MYMYR_HD u32 item_action_count(const CustomView& view, const CustomCell& c, const BoundItems& bound)
{
    if (!bound.schema)
        return 0u;
    u32 n = 0;
    u32 j = 0;
    for (u32 part = 0; part < 2u; ++part)
        for (u64 slot = run_part_slot(bound.run, part); j < run_part_end(bound.run, part); ++j, ++slot)
            n += schema_in(view.schemas + c.a, c.b - c.a, bound.schema[slot]) ? 1u : 0u;
    return n;
}

/// The tuples of ItemLiterals or ItemActions cell `c` over the items `bound` of its input, whose inputs input_fault
/// found valid: the literals of the cell's mask and slot range over the retained items, or the retained items with an
/// action of its schemas.
MYMYR_HD u32 item_cell_count(const CustomCell& c, const CustomView& view, const BoundItems& bound)
{
    if (c.op == static_cast<u32>(CustomOp::ItemLiterals))
        return item_literal_count(item_cell_words(c, bound), bound.run);
    return item_action_count(view, c, bound);
}

/// An upper bound of custom_cell_count over every graph whose inputs have the extents of `inputs` (only `extent` and
/// `keep_last` are read): the slots (static rows) of a mask cell, K rows, min(H, keep_last) items and the pairs of that
/// many items, the slots of an item literal cell per retained item, one action or named pair per retained item, and the
/// ordered pairs of them for siblings and cousins.
MYMYR_HD u64 custom_cell_bound(const CustomCell& c, const InputView* inputs)
{
    switch (static_cast<CustomOp>(c.op))
    {
    case CustomOp::Rows: return inputs[c.operand].extent;
    case CustomOp::Items:
    case CustomOp::Pairs:
    case CustomOp::ItemLiterals:
    case CustomOp::ItemActions:
    case CustomOp::Distinct:
    case CustomOp::DistinctActions:
    case CustomOp::Siblings:
    case CustomOp::Cousins:
    {
        const InputView& in = inputs[c.operand];
        const u64 used = in.extent < in.keep_last ? in.extent : in.keep_last;
        if (c.op == static_cast<u32>(CustomOp::Siblings) || c.op == static_cast<u32>(CustomOp::Cousins))
            return used * (used == 0u ? 0u : used - 1u);
        if (c.op != static_cast<u32>(CustomOp::Pairs) && c.op != static_cast<u32>(CustomOp::ItemLiterals))
            return used;
        if (c.op == static_cast<u32>(CustomOp::ItemLiterals))
            return used * static_cast<u64>(c.b - c.a);
        const u64 gap = c.a > c.b ? c.a : c.b;
        return used > gap ? used - gap : 0u;
    }
    default: return static_cast<u64>(c.b - c.a);
    }
}

// ------------------------------------------------------------------------------------------------ kernels

/// How the executor writes the tuples of a custom relation, from its operator and its slots: the layouts with a
/// specialized loop, and the general projection loop for the others.
enum class CustomKernel : u32
{
    Objects1,    // facts or rows whose slots are the item's objects 0 ... K - 1 in order, K = 1 to 4
    Objects2,
    Objects3,
    Objects4,
    Item,        // items with one slot: the entity of the item
    LeftRight,   // pairs with two slots: the entities of the left and the right item of one collection
    Projection,  // any other slots: one projection per slot
    Empty,       // no slot: tuples without arguments
};

/// The kernel of a custom relation with operator `op` (CustomOp) and the `arity` slots `slots`.
MYMYR_HD CustomKernel custom_kernel(u32 op, const CustomSlot* slots, u32 arity)
{
    if (arity == 0)
        return CustomKernel::Empty;
    if (op == static_cast<u32>(CustomOp::Items))
        return arity == 1 && slots[0].position == 0u ? CustomKernel::Item : CustomKernel::Projection;
    if (op == static_cast<u32>(CustomOp::Pairs))
        return arity == 2 && slots[0].position == 1u && slots[1].position == 2u &&
                       slots[0].collection == slots[1].collection
                   ? CustomKernel::LeftRight
                   : CustomKernel::Projection;
    if (arity > 4)
        return CustomKernel::Projection;
    for (u32 k = 0; k < arity; ++k)
        if (slots[k].kind != k_slot_object || slots[k].column != k)
            return CustomKernel::Projection;
    return static_cast<CustomKernel>(arity - 1u);
}

// ------------------------------------------------------------------------------------------------ fills

/// Writes the tuple of an item with the instance-local objects `row` (`arity` slots of `slots`) at `dst` and returns
/// the position after it. K: the identity layout of K objects (0: the general projection).
template<class I, u32 K>
struct ObjectTupleWriter
{
    u64 entity_base;
    const CustomSlot* slots;
    u32 arity;

    MYMYR_HD I* operator()(I* dst, const i32* row) const
    {
        if constexpr (K != 0)
        {
            for (u32 k = 0; k < K; ++k)
                dst[k] = static_cast<I>(entity_base + static_cast<u64>(row[k]));
            return dst + K;
        }
        else
        {
            for (u32 k = 0; k < arity; ++k)
                dst[k] = static_cast<I>(entity_base + static_cast<u64>(row[slots[k].column]));
            return dst + arity;
        }
    }
};

/// Writes the tuples of a mask cell: the set bits of `a & ~b` / `a & b` (`pair`), or of `a` alone, in the slot range
/// [lo, hi), whose objects are the rows of `table` (`stride` entries each). Returns the number of tuples.
template<class I, class Write>
MYMYR_HD u32 emit_mask_tuples(const Write& write, const u64* a, const u64* b, bool pair, bool negate, u32 lo, u32 hi,
                              const i32* table, u64 stride, I* dst)
{
    if (!a || lo >= hi || (pair && !b && !negate))
        return 0u;
    u32 n = 0;
    for (u32 w = lo >> 6; w <= ((hi - 1u) >> 6); ++w)
    {
        u64 bits = pair && b ? pair_range_word(a, b, negate, w, lo, hi) : range_word(a, w, lo, hi);
        while (bits)
        {
            const u64 s = static_cast<u64>(w) * 64u + lowest_bit64(bits);
            bits &= bits - 1u;
            ++n;
            dst = write(dst, table + s * stride);
        }
    }
    return n;
}

/// Writes the tuples of a facts or rows cell with the writer `write`.
template<class I, class Write>
MYMYR_HD u32 fill_object_cell(const Write& write, const CustomCell& c, const InstanceView& v, const RowInput& row,
                              const InputView* inputs, u64 g, I* dst)
{
    const u64 A = v.max_arity;
    switch (static_cast<CustomOp>(c.op))
    {
    case CustomOp::StaticFacts:
    {
        const i32* rows = v.static_args + static_cast<u64>(c.a) * A;
        for (u32 s = c.a; s < c.b; ++s, rows += A)
            dst = write(dst, rows);
        return c.b - c.a;
    }
    case CustomOp::Rows:
    {
        const InputView& in = inputs[c.operand];
        if (!in.count)
            return 0u;
        const u32 n = static_cast<u32>(in.count[g]);
        const i32* objects = in.objects + g * in.extent * in.arity;
        for (u32 r = 0; r < n; ++r, objects += in.arity)
            dst = write(dst, objects);
        return n;
    }
    default:
    {
        const bool pair = c.op == static_cast<u32>(CustomOp::Difference) ||
                          c.op == static_cast<u32>(CustomOp::Intersection);
        const i32* table = c.operand == k_words_derived ? v.derived_args : v.slot_args;
        return emit_mask_tuples<I>(write, source_words(c.operand, row, inputs, g),
                                   pair ? source_words(c.operand2, row, inputs, g) : nullptr, pair,
                                   c.op == static_cast<u32>(CustomOp::Difference), c.a, c.b, table, A, dst);
    }
    }
}

/// The entity that slot `slot` of the tuple at retained position j of an items or pairs cell (offsets `left`,
/// `right`) refers to; `collection_base` holds the graph's first entity of each collection.
MYMYR_HD u64 slot_entity(const CustomSlot& slot, const u64* collection_base, u32 j, u32 left, u32 right)
{
    const u32 position = slot.position == 1u ? j + left : slot.position == 2u ? j + right : j;
    return collection_base[slot.collection] + position;
}

/// Writes the arguments of the tuples of custom cell `c` in graph g to `dst`, in tuple order, and returns the number of
/// tuples (its custom_cell_count). Objects become entity ids by adding `entity_base`; the entity of retained position
/// p of collection k is collection_base[k] + p. Writes count * c.arity entries; the caller places `dst`.
template<class I>
MYMYR_HD u32 fill_custom_cell(const CustomCell& c, const CustomSlot* slots, const InstanceView& v, const RowInput& row,
                              const InputView* inputs, u64 g, u64 entity_base, const u64* collection_base, I* dst)
{
    const CustomKernel kernel = custom_kernel(c.op, slots, c.arity);
    if (c.op == static_cast<u32>(CustomOp::Items) || c.op == static_cast<u32>(CustomOp::Pairs))
    {
        const bool pairs = c.op == static_cast<u32>(CustomOp::Pairs);
        const u32 used = sequence_window(inputs[c.operand], g).used;
        const u32 n = pairs ? pair_count(used, c.a, c.b) : used;
        const u32 left = pairs ? c.a : 0u, right = pairs ? c.b : 0u;
        if (kernel == CustomKernel::LeftRight)
        {
            const u64 base = collection_base[slots[0].collection];
            for (u32 j = 0; j < n; ++j, dst += 2)
            {
                dst[0] = static_cast<I>(base + j + left);
                dst[1] = static_cast<I>(base + j + right);
            }
        }
        else if (kernel == CustomKernel::Item)
        {
            const u64 base = collection_base[slots[0].collection];
            for (u32 j = 0; j < n; ++j)
                dst[j] = static_cast<I>(base + j);
        }
        else if (kernel == CustomKernel::Projection)
            for (u32 j = 0; j < n; ++j)
                for (u32 k = 0; k < c.arity; ++k)
                    *dst++ = static_cast<I>(slot_entity(slots[k], collection_base, j, left, right));
        return n;
    }
    switch (kernel)
    {
    case CustomKernel::Objects1:
        return fill_object_cell<I>(ObjectTupleWriter<I, 1>{entity_base, slots, 1}, c, v, row, inputs, g, dst);
    case CustomKernel::Objects2:
        return fill_object_cell<I>(ObjectTupleWriter<I, 2>{entity_base, slots, 2}, c, v, row, inputs, g, dst);
    case CustomKernel::Objects3:
        return fill_object_cell<I>(ObjectTupleWriter<I, 3>{entity_base, slots, 3}, c, v, row, inputs, g, dst);
    case CustomKernel::Objects4:
        return fill_object_cell<I>(ObjectTupleWriter<I, 4>{entity_base, slots, 4}, c, v, row, inputs, g, dst);
    default:
        return fill_object_cell<I>(ObjectTupleWriter<I, 0>{entity_base, slots, c.arity}, c, v, row, inputs, g, dst);
    }
}

/// The entities the slots of an item cell's tuples refer to beside the item's objects: the graph's first entity (an
/// object is it plus its instance-local id), the auxiliary entity, the virtual entity of the cell's predicate (each
/// k_no_entity if the graph has none), the entity of the cell's first per-tuple target, and the first entity of each
/// collection.
struct ItemEntities
{
    u64 entity_base;
    u64 auxiliary;
    u64 predicate;
    u64 first_target;
    const u64* collection_base;
};

/// Writes the tuple of retained item j whose objects are `objects` (a literal's slot row or an action's binding), the
/// k-th tuple of its cell, with the `arity` slots `slots`, and returns the position after it.
template<class I>
MYMYR_HD I* write_item_tuple(I* dst, const CustomSlot* slots, u32 arity, const i32* objects, u32 j, u32 k,
                             const ItemEntities& e)
{
    for (u32 s = 0; s < arity; ++s)
    {
        const CustomSlot& slot = slots[s];
        u64 entity;
        switch (slot.kind)
        {
        case k_slot_object: entity = e.entity_base + static_cast<u64>(objects[slot.column]); break;
        case k_slot_entity: entity = e.collection_base[slot.collection] + j; break;
        case k_slot_predicate: entity = e.predicate; break;
        case k_slot_auxiliary: entity = e.auxiliary; break;
        default: entity = e.first_target + k; break;
        }
        dst[s] = static_cast<I>(entity);
    }
    return dst + arity;
}

/// The writer of the tuples of an item cell of the plain layout (CustomCellInfo): [per-tuple target]? + the item's
/// entity + [predicate]? + the objects + [auxiliary]?. A loop holds it as a local, so that its fields stay in registers
/// while the loop writes.
template<class I>
struct ItemPlainWriter
{
    u32 flags;    // k_cell_*
    u32 objects;  // the objects of a tuple
    u64 entity_base;
    u64 predicate;
    u64 auxiliary;

    /// Writes the tuple of the item entity `item` with the objects `row` and the per-tuple target `target`; returns the
    /// position after it.
    MYMYR_HD_HOT I* operator()(I* dst, const i32* row, u64 item, u64 target) const
    {
        if ((flags & k_cell_target) != 0u)
            *dst++ = static_cast<I>(target);
        *dst++ = static_cast<I>(item);
        if ((flags & k_cell_predicate) != 0u)
            *dst++ = static_cast<I>(predicate);
        if (objects != 0u)
            dst = emit_tuple<I>(dst, row, objects, entity_base);
        if ((flags & k_cell_trailing_auxiliary) != 0u)
            *dst++ = static_cast<I>(auxiliary);
        return dst;
    }
};

/// The plain writer of an item cell of the plain layout `info` with the entities `e`.
template<class I>
MYMYR_HD ItemPlainWriter<I> item_plain_writer(const CustomCellInfo& info, const ItemEntities& e)
{
    return {info.flags, info.objects, e.entity_base, e.predicate, e.auxiliary};
}

/// Calls `emit(j, objects)` for each tuple of ItemLiterals or ItemActions cell `c` over the items `bound` of its input,
/// in tuple order: per retained item j (oldest first) the literals of its mask in the cell's slot range, ascending,
/// with the objects of the literal's slot row, or its action, if of one of the cell's schemas, with its binding.
template<class Emit>
MYMYR_HD_HOT void for_each_item_tuple(const CustomCell& c, const InstanceView& v, const CustomView& view,
                                      const BoundItems& bound, const Emit& emit)
{
    const u64 first = bound.run.first;
    const u32 wrap = bound.run.wrap, used = bound.run.used;
    u32 j = 0;
    if (c.op == static_cast<u32>(CustomOp::ItemActions))
    {
        const i32* schema = bound.schema;
        if (!schema)
            return;
        const i32* binding = bound.binding;
        const u64 width = bound.binding_width;
        const u32* schemas = view.schemas + c.a;
        const u32 count = c.b - c.a;
        for (u32 part = 0; part < 2u; ++part)
        {
            const u32 end = part == 0u ? wrap : used;
            for (u64 slot = part == 0u ? first : 0u; j < end; ++j, ++slot)
                if (schema_in(schemas, count, schema[slot]))
                    emit(j, binding + slot * width);
        }
        return;
    }
    const bool derived = (c.operand2 & k_item_mask_derived) != 0u;
    const u64* base = bound.masks[c.operand2 & 3u];
    if (!base || c.a >= c.b)
        return;
    const u64 stride = bound.strides[derived ? 1 : 0];
    const u32 first_word = c.a >> 6, last_word = (c.b - 1u) >> 6;
    const u64 head = ~u64{0} << (c.a & 63u), tail = ~u64{0} >> (63u - ((c.b - 1u) & 63u));
    const u64 A = v.max_arity;
    const i32* table = derived ? v.derived_args : v.slot_args;
    const auto emit_word = [&](u32 j, u32 w, u64 bits)
    {
        const i32* rows = table + static_cast<u64>(w) * 64u * A;
        while (bits)
        {
            const u64 s = lowest_bit64(bits);
            bits &= bits - 1u;
            emit(j, rows + s * A);
        }
    };
    for (u32 part = 0; part < 2u; ++part)
    {
        const u32 end = part == 0u ? wrap : used;
        const u64* item = base + (part == 0u ? first : u64{0}) * stride;
        if (first_word == last_word)  // a range within one word, the common case
        {
            const u64 mask = head & tail;
            for (; j < end; ++j, item += stride)
                emit_word(j, first_word, item[first_word] & mask);
            continue;
        }
        for (; j < end; ++j, item += stride)
        {
            emit_word(j, first_word, item[first_word] & head);
            for (u32 w = first_word + 1u; w < last_word; ++w)
                emit_word(j, w, item[w]);
            emit_word(j, last_word, item[last_word] & tail);
        }
    }
}

/// The slot of retained item j of `run` in its input's row (the items run from slot run.first and wrap to slot 0).
MYMYR_HD u64 item_slot(const ItemRun& run, u32 j)
{
    return j < run.wrap ? u64{run.first} + j : u64{j - run.wrap};
}

/// Calls `emit(objects)` for each tuple of retained item j alone of ItemLiterals or ItemActions cell `c` over the items
/// `bound`, in the order of for_each_item_tuple.
template<class Emit>
MYMYR_HD void for_item_tuples(const CustomCell& c, const InstanceView& v, const CustomView& view,
                              const BoundItems& bound, u32 j, const Emit& emit)
{
    const u64 slot = item_slot(bound.run, j);
    if (c.op == static_cast<u32>(CustomOp::ItemActions))
    {
        if (bound.schema && schema_in(view.schemas + c.a, c.b - c.a, bound.schema[slot]))
            emit(bound.binding + slot * bound.binding_width);
        return;
    }
    const bool derived = (c.operand2 & k_item_mask_derived) != 0u;
    const u64* base = bound.masks[c.operand2 & 3u];
    if (!base || c.a >= c.b)
        return;
    const u64* item = base + slot * bound.strides[derived ? 1 : 0];
    const u64 A = v.max_arity;
    const i32* table = derived ? v.derived_args : v.slot_args;
    for (u32 w = c.a >> 6; w <= ((c.b - 1u) >> 6); ++w)
    {
        u64 bits = range_word(item, w, c.a, c.b);
        const i32* rows = table + static_cast<u64>(w) * 64u * A;
        while (bits)
        {
            const u64 s = lowest_bit64(bits);
            bits &= bits - 1u;
            emit(rows + s * A);
        }
    }
}

/// The number of tuples of retained item j of ItemLiterals or ItemActions cell `c` (for_item_tuples's).
MYMYR_HD u32 item_tuple_count(const CustomCell& c, const CustomView& view, const BoundItems& bound, u32 j)
{
    const u64 slot = item_slot(bound.run, j);
    if (c.op == static_cast<u32>(CustomOp::ItemActions))
        return bound.schema && schema_in(view.schemas + c.a, c.b - c.a, bound.schema[slot]) ? 1u : 0u;
    const bool derived = (c.operand2 & k_item_mask_derived) != 0u;
    const u64* base = bound.masks[c.operand2 & 3u];
    if (!base || c.a >= c.b)
        return 0u;
    const u64* item = base + slot * bound.strides[derived ? 1 : 0];
    u32 n = 0;
    for (u32 w = c.a >> 6; w <= ((c.b - 1u) >> 6); ++w)
        n += popcount64(range_word(item, w, c.a, c.b));
    return n;
}

/// Writes the tuples of ItemLiterals or ItemActions cell `c` (its CustomCellInfo `info`, its `c.arity` slots `slots`)
/// over the items `bound` of its input to `dst`, in the order of for_each_item_tuple. Returns the number of tuples
/// (item_cell_count); writes count * c.arity entries.
template<class I>
MYMYR_HD u32 fill_item_cell(const CustomCell& c, const CustomCellInfo& info, const CustomSlot* slots,
                            const InstanceView& v, const CustomView& view, const BoundItems& bound,
                            const ItemEntities& e, I* dst)
{
    u32 n = 0;
    if ((info.flags & k_cell_plain) != 0u)
    {
        const ItemPlainWriter<I> write = item_plain_writer<I>(info, e);
        const u64 item_base = e.collection_base[info.collection];
        const u64 first_target = e.first_target;
        for_each_item_tuple(c, v, view, bound,
                            [&](u32 j, const i32* objects)
                            {
                                dst = write(dst, objects, item_base + j, first_target + n);
                                ++n;
                            });
        return n;
    }
    const u32 arity = c.arity;
    for_each_item_tuple(c, v, view, bound,
                        [&](u32 j, const i32* objects)
                        {
                            dst = write_item_tuple<I>(dst, slots, arity, objects, j, n, e);
                            ++n;
                        });
    return n;
}

/// fill_item_cell for the lanes of a group: the lanes take the retained items in turns, and a scan over their items'
/// tuple counts places each item's tuples; the same tuples at the same places.
template<class I, class Group>
MYMYR_HD void fill_item_cell_group(const Group& grp, const CustomCell& c, const CustomCellInfo& info,
                                   const CustomSlot* slots, const InstanceView& v, const CustomView& view,
                                   const BoundItems& bound, const ItemEntities& e, I* dst)
{
    if constexpr (std::is_same_v<Group, SoloGroup>)
        fill_item_cell<I>(c, info, slots, v, view, bound, e, dst);
    else
    {
        const u32 lane = grp.lane(), lanes = grp.size(), used = bound.run.used, arity = c.arity;
        const bool plain = (info.flags & k_cell_plain) != 0u;
        const ItemPlainWriter<I> write = item_plain_writer<I>(info, e);
        const u64 item_base = e.collection_base[info.collection];
        u64 written = 0;  // the cell's tuples before this round of items
        for (u32 first = 0; first < used; first += lanes)
        {
            const u32 j = first + lane;
            const u32 mine = j < used ? item_tuple_count(c, view, bound, j) : 0u;
            u32 total = 0;
            u64 k = written + grp.exclusive_scan(mine, total);
            if (mine != 0u)
            {
                I* at = dst + k * arity;
                for_item_tuples(c, v, view, bound, j,
                                [&](const i32* objects)
                                {
                                    at = plain ? write(at, objects, item_base + j, e.first_target + k)
                                               : write_item_tuple<I>(at, slots, arity, objects, j,
                                                                     static_cast<u32>(k), e);
                                    ++k;
                                });
            }
            written += total;
        }
    }
}

/// fill_object_cell for the lanes of a group, for a cell of `arity` arguments: the lanes take the rows or the words of
/// the slot range in turns, and a scan over a round's word tuple counts places each word's tuples.
template<class I, class Write, class Group>
MYMYR_HD void fill_object_cell_group(const Group& grp, const Write& write, const CustomCell& c, const InstanceView& v,
                                     const RowInput& row, const InputView* inputs, u64 g, u32 arity, I* dst)
{
    const u32 lane = grp.lane(), lanes = grp.size();
    const u64 A = v.max_arity;
    switch (static_cast<CustomOp>(c.op))
    {
    case CustomOp::StaticFacts:
        for (u32 s = lane; s < c.b - c.a; s += lanes)
            write(dst + static_cast<u64>(s) * arity, v.static_args + static_cast<u64>(c.a + s) * A);
        return;
    case CustomOp::Rows:
    {
        const InputView& in = inputs[c.operand];
        if (!in.count)
            return;
        const u32 n = static_cast<u32>(in.count[g]);
        const i32* objects = in.objects + g * in.extent * in.arity;
        for (u32 r = lane; r < n; r += lanes)
            write(dst + static_cast<u64>(r) * arity, objects + static_cast<u64>(r) * in.arity);
        return;
    }
    default:
    {
        const bool pair = c.op == static_cast<u32>(CustomOp::Difference) ||
                          c.op == static_cast<u32>(CustomOp::Intersection);
        const bool negate = c.op == static_cast<u32>(CustomOp::Difference);
        const u64* a = source_words(c.operand, row, inputs, g);
        const u64* b = pair ? source_words(c.operand2, row, inputs, g) : nullptr;
        if (!a || c.a >= c.b || (pair && !b && !negate))
            return;
        const i32* table = c.operand == k_words_derived ? v.derived_args : v.slot_args;
        const u32 last = (c.b - 1u) >> 6;
        u64 written = 0;  // the cell's tuples before this round of words
        for (u32 first = c.a >> 6; first <= last; first += lanes)
        {
            const u32 w = first + lane;
            u64 bits = w > last                ? u64{0}
                       : pair && b ? pair_range_word(a, b, negate, w, c.a, c.b)
                                   : range_word(a, w, c.a, c.b);
            u32 total = 0;
            I* at = dst + (written + grp.exclusive_scan(popcount64(bits), total)) * arity;
            while (bits)
            {
                const u64 s = static_cast<u64>(w) * 64u + lowest_bit64(bits);
                bits &= bits - 1u;
                at = write(at, table + s * A);
            }
            written += total;
        }
    }
    }
}

/// fill_custom_cell for the lanes of a group, for a cell with its tuples: the same tuples at the same places, the items
/// and pairs of a sequence taken by the lanes in turns, the rows and facts by fill_object_cell_group.
template<class I, class Group>
MYMYR_HD void fill_custom_cell_group(const Group& grp, const CustomCell& c, const CustomSlot* slots,
                                     const InstanceView& v, const RowInput& row, const InputView* inputs, u64 g,
                                     u64 entity_base, const u64* collection_base, I* dst)
{
    if constexpr (std::is_same_v<Group, SoloGroup>)
        fill_custom_cell<I>(c, slots, v, row, inputs, g, entity_base, collection_base, dst);
    else
    {
        const CustomKernel kernel = custom_kernel(c.op, slots, c.arity);
        const u32 lane = grp.lane(), lanes = grp.size(), arity = c.arity;
        if (c.op == static_cast<u32>(CustomOp::Items) || c.op == static_cast<u32>(CustomOp::Pairs))
        {
            const bool pairs = c.op == static_cast<u32>(CustomOp::Pairs);
            const u32 used = sequence_window(inputs[c.operand], g).used;
            const u32 n = pairs ? pair_count(used, c.a, c.b) : used;
            const u32 left = pairs ? c.a : 0u, right = pairs ? c.b : 0u;
            for (u32 j = lane; j < n; j += lanes)
            {
                I* at = dst + static_cast<u64>(j) * arity;
                if (kernel == CustomKernel::LeftRight)
                {
                    const u64 base = collection_base[slots[0].collection];
                    at[0] = static_cast<I>(base + j + left);
                    at[1] = static_cast<I>(base + j + right);
                }
                else if (kernel == CustomKernel::Item)
                    at[0] = static_cast<I>(collection_base[slots[0].collection] + j);
                else if (kernel == CustomKernel::Projection)
                    for (u32 k = 0; k < arity; ++k)
                        at[k] = static_cast<I>(slot_entity(slots[k], collection_base, j, left, right));
            }
            return;
        }
        switch (kernel)
        {
        case CustomKernel::Objects1:
            return fill_object_cell_group<I>(grp, ObjectTupleWriter<I, 1>{entity_base, slots, 1}, c, v, row, inputs, g,
                                             arity, dst);
        case CustomKernel::Objects2:
            return fill_object_cell_group<I>(grp, ObjectTupleWriter<I, 2>{entity_base, slots, 2}, c, v, row, inputs, g,
                                             arity, dst);
        case CustomKernel::Objects3:
            return fill_object_cell_group<I>(grp, ObjectTupleWriter<I, 3>{entity_base, slots, 3}, c, v, row, inputs, g,
                                             arity, dst);
        case CustomKernel::Objects4:
            return fill_object_cell_group<I>(grp, ObjectTupleWriter<I, 4>{entity_base, slots, 4}, c, v, row, inputs, g,
                                             arity, dst);
        default:
            return fill_object_cell_group<I>(grp, ObjectTupleWriter<I, 0>{entity_base, slots, arity}, c, v, row,
                                             inputs, g, arity, dst);
        }
    }
}

/// Writes the entities of collection `k` in graph g: for each retained item j (oldest first), entity base + j with the
/// collection's role and its source index as entity_ref (unless the entity arrays are not stored: `entity_role`
/// null), its id at `position` + j of `entity_out`, and each exported field's value at `position` + j of its array
/// (`field_out`, in the collection's field order). Returns the entities written. The lanes of `grp` take the items in
/// turns.
template<class I, class Group>
MYMYR_HD u32 fill_collection(const Group& grp, const SpecCall& call, u32 k, u64 g, u64 base, u64 position,
                             u8* entity_role, I* entity_ref, I* entity_out, i32* const* field_out)
{
    const CollectionView& collection = call.collections[k];
    const InputView& in = call.inputs[collection.input];
    const SequenceWindow w = sequence_window(in, g);
    const ItemRun run = item_run(in, g, w);
    const u8 role = static_cast<u8>(collection.role);
    const u64 row = g * in.extent;
    // one loop over the few items of a sequence, which writes all of an item's outputs
    for (u32 j = grp.lane(); j < w.used; j += grp.size())
    {
        if (entity_role)
        {
            entity_role[base + j] = role;
            entity_ref[base + j] = static_cast<I>(w.start + j);
        }
        entity_out[position + j] = static_cast<I>(base + j);
        const u64 slot = row + (j < run.wrap ? run.first + j : j - run.wrap);
        for (u32 f = 0; f < collection.num_fields; ++f)
            field_out[f][position + j] = in.fields[collection.fields[f]][slot];
    }
    return w.used;
}

}  // namespace mymyr::encoding::detail

#include "mymyr/encoding/detail/node_sets.hpp"
#include "mymyr/encoding/detail/row_links.hpp"

namespace mymyr::encoding::detail
{
// ------------------------------------------------------------------------------------------------ graphs

/// The sizes of the custom part of a graph: its custom cells' tuples and arguments and its collections' entities. They
/// are 64-bit and kept apart from the GraphTotals of its native cells (count_graph), whose entity counters are 32-bit.
struct CustomTotals
{
    u64 tuples;
    u64 args;
    u64 entities;  // the node sets' entities (but a preset's history steps) and the per-tuple targets
    u64 targets;   // the targets of the definition's own target groups, which follow the native targets: those of the
                   // node sets, then the per-tuple ones
    u32 present;   // 1 unless custom_graph_empty: the graph has custom counts and a custom part to write
};

/// Counts the custom cells of graph g of `instance` (its inputs valid) into `counts` (the count of each custom cell of
/// the instance, in the order of custom_cells) and its collections' entities, and adds what they give the native blocks
/// of its entities to its native totals `t` (count_graph's): a preset's history steps, the history targets (also
/// entries of the target arrays), the auxiliary entity when a cell with a tuple refers to it, and the predicates with a
/// tuple (with predicate virtual nodes: `virtual_scratch` holds count_graph's flags), then the entity count. The item
/// cells bind their sequences in `bound` (bound_items), which the caller may read on. `g` is the graph's row of the
/// call's inputs (the source row of a circular row view). `Sets`: the definition may have node cells and general cells
/// (CustomView::nodes); the nodes and targets of each node cell follow the custom cells' counts, two words per cell.
template<u32 Rows, bool Sets = false>
MYMYR_HD CustomTotals count_custom_graph(GraphTotals& t, const SpecCall& call, u32 instance, const InstanceView& v,
                                         const RowInput& in, u64 g, u32* counts, u32* virtual_scratch,
                                         BoundItems& bound)
{
    const CustomCells cells = custom_cells(call.custom, instance);
    const CustomCellInfo* infos = call.custom.info + (cells.cells - call.custom.cells);
    const bool virtual_nodes = has_virtual_nodes(v) && virtual_scratch;
    if constexpr (has_links(Rows))
    {
        // rows out of order are refused, and have no tables
        if ((t.flags & (k_graph_bad_action_order | k_graph_bad_action_label)) != 0u)
            return {};
        link_tables<Rows>(node_call(call, v, in, g, bound));
    }
    // accumulated in locals, without branches on the counts, which follow the input
    u64 tuples = 0, args = 0, own_targets = 0;
    u32 history_targets = 0, flags = 0, virtuals = 0;
    for (u32 i = 0; i < cells.count; ++i)
    {
        const CustomCell& c = cells.cells[i];
        bool general = Sets && (infos[i].flags & k_cell_general) != 0u;
        u32 n = 0;
        if constexpr (has_links(Rows))
        {
            general = is_link_cell(c, infos[i]);
            if (general)
            {
                const u64 found = count_link_cell<Rows>(node_call(call, v, in, g, bound), c,
                                                        call.custom.slots + c.projection);
                n = static_cast<u32>(found);
                flags |= found != n ? k_graph_too_many_pairs : 0u;
            }
        }
        else if constexpr (Sets)
            if (general)
                n = count_general_cell<Rows>(node_call(call, v, in, g, bound), c);
        if (!general)
            n = is_item_op(c.op) ? item_cell_count(c, call.custom,
                                                   bound_items(bound, call.inputs[c.operand], c.operand, g))
                                 : custom_cell_count(c, in, call.inputs, g);
        counts[i] = n;
        tuples += n;
        args += static_cast<u64>(n) * c.arity;
        const CustomCellInfo& info = infos[i];
        if (info.target_group == k_target_group_history)
            history_targets += n;
        else if (info.target_group != k_no_target_group)
            own_targets += n;
        if ((info.flags & k_cell_auxiliary) != 0u && n != 0u)
            flags |= k_graph_auxiliary;
        if (virtual_nodes && n != 0u)
        {
            const u32 p = v.relation_virtual[c.relation];
            if (p != k_no_virtual && !virtual_scratch[p])
            {
                virtual_scratch[p] = 1u;
                ++virtuals;
            }
        }
    }
    t.history_targets += history_targets;
    t.targets += history_targets;
    t.flags |= flags;
    t.virtuals += virtuals;
    CustomTotals own{tuples, args, 0u, own_targets, 1u};
    own.entities = own.targets;
    if constexpr (Sets)
        if (call.custom.num_node_cells != 0)
        {
            const NodeCall n = node_call(call, v, in, g, bound);
            for (u32 k = 0; k < call.custom.num_node_cells; ++k)
            {
                const NodeCell& c = n.tables.cells[k];
                const NodeCounts sizes = [&]
                {
                    if constexpr (has_links(Rows))
                        return count_link_node_cell<Rows>(n, k);
                    else
                        return count_node_cell<Rows>(n, c);
                }();
                counts[cells.count + 2u * k] = sizes.nodes;
                counts[cells.count + 2u * k + 1u] = sizes.targets;
                own.entities += c.block == static_cast<u32>(NodeBlock::Own) ? sizes.nodes : 0u;
                own.targets += sizes.targets;
            }
        }
    for (u32 k = 0; k < call.num_collections; ++k)
    {
        if (Sets && call.collections[k].input == k_no_node_input)
            continue;
        const u32 used = collection_rows<Rows>(call, k, g);
        if (call.collections[k].history)
            t.history_steps += used;
        else
            own.entities += used;
    }
    t.entities = entity_count<Rows>(t, v);
    return own;
}

/// What count_custom_graph gives graph g of `instance` from its custom cells' counts `counts`, without counting them
/// again: the history steps, history targets and auxiliary flag it adds to the native totals `t` (of totals_from_counts,
/// whose entities and virtuals stay unset), and the graph's custom part. `g` is the graph's row of the call's inputs,
/// `Sets` as in count_custom_graph.
template<bool Sets = false>
MYMYR_HD CustomTotals custom_totals_from_counts(GraphTotals& t, const SpecCall& call, u32 instance, u64 g,
                                                const u32* counts)
{
    const CustomCells cells = custom_cells(call.custom, instance);
    const CustomCellInfo* infos = call.custom.info + (cells.cells - call.custom.cells);
    CustomTotals own{0u, 0u, 0u, 0u, 1u};
    for (u32 i = 0; i < cells.count; ++i)
    {
        const u32 n = counts[i];
        own.tuples += n;
        own.args += static_cast<u64>(n) * cells.cells[i].arity;
        if (infos[i].target_group == k_target_group_history)
        {
            t.history_targets += n;
            t.targets += n;
        }
        else if (infos[i].target_group != k_no_target_group)
            own.targets += n;
        if ((infos[i].flags & k_cell_auxiliary) != 0u && n != 0u)
            t.flags |= k_graph_auxiliary;
    }
    own.entities = own.targets;
    if constexpr (Sets)
    {
        const NodeTables tables = node_tables(call.custom);
        const u32* nodes = counts + cells.count;
        for (u32 k = 0; k < tables.num_cells; ++k)
        {
            own.entities += tables.cells[k].block == static_cast<u32>(NodeBlock::Own) ? nodes[2u * k] : 0u;
            own.targets += nodes[2u * k + 1u];
        }
    }
    for (u32 k = 0; k < call.num_collections; ++k)
    {
        if (Sets && call.collections[k].input == k_no_node_input)
            continue;
        const u32 used = sequence_window(call.inputs[call.collections[k].input], g).used;
        if (call.collections[k].history)
            t.history_steps += used;
        else
            own.entities += used;
    }
    return own;
}

/// Calls sink(k, n) for each collection k of a call with the entities n that graph g has in it, from the counts of the
/// graph's custom cells and node cells `counts` (count_custom_graph with `Sets`); `g` is the graph's row of the call's
/// inputs.
template<class Sink>
MYMYR_HD void for_each_collection_size(const SpecCall& call, u32 instance, u64 g, const u32* counts, const Sink& sink)
{
    const NodeTables tables = node_tables(call.custom);
    const u32* nodes = counts + custom_cells(call.custom, instance).count;
    u32 cell = 0;
    while (cell < tables.num_cells && tables.cells[cell].collection == k_no_node_input)
        ++cell;
    for (u32 k = 0; k < call.num_collections; ++k)
    {
        const u32 input = call.collections[k].input;
        u32 n = input != k_no_node_input ? sequence_window(call.inputs[input], g).used : 0u;
        for (; cell < tables.num_cells && tables.cells[cell].collection == k; ++cell)
            n += tables.cells[cell].block == static_cast<u32>(NodeBlock::Own) ? nodes[2u * cell] : 0u;
        sink(k, n);
    }
}

/// virtual_ranks over the native cells of graph g (their counts `native_counts`, in list order) and its custom cells
/// (`custom_counts`): `rank[p]` the number of used predicates below p if p has a tuple in either, else k_no_virtual.
template<u32 Rows>
MYMYR_HD void custom_virtual_ranks(const InstanceView& v, const RowInput& in, const SpecCall& call, u32 instance,
                                   const u32* native_counts, const u32* custom_counts, u32* rank)
{
    for (u32 p = 0; p < v.num_virtual; ++p)
        rank[p] = 0;
    const CellList list = cell_list<Rows>(v, in);
    for (u32 i = 0; i < list.count; ++i)
    {
        const u32 p = v.relation_virtual[list.cells[i].relation];
        if (p != k_no_virtual && cell_present(list.cells[i], native_counts[i]))
            rank[p] = 1;
    }
    const CustomCells cells = custom_cells(call.custom, instance);
    for (u32 i = 0; i < cells.count; ++i)
    {
        const u32 p = v.relation_virtual[cells.cells[i].relation];
        if (p != k_no_virtual && custom_counts[i] != 0u)
            rank[p] = 1;
    }
    u32 used = 0;
    for (u32 p = 0; p < v.num_virtual; ++p)
    {
        const u32 flag = rank[p];
        rank[p] = flag ? used : k_no_virtual;
        used += flag;
    }
}

/// Where the collections of a call write: per collection its offsets [G + 1], entity ids [C] and the exported fields
/// (one [C] array per field, in the collection's field order).
template<class I>
struct CollectionOut
{
    I* offsets;
    I* entity;
    i32* const* fields;
};

/// Writes the entities of graph g's collections and their outputs: the block of collection k starts at entity
/// `custom_base` plus the blocks before it (a preset's history steps at `history_step`, the native block of history
/// steps) (written to collection_base[k], which the custom cells read) and at entry positions[k] of the collection's
/// arrays (written to its offsets[g]; positions[k] advances past the graph's entries). The items are those of the
/// call's inputs at row `source`. Returns the entity after the blocks from `custom_base` on. The lanes of `grp` share
/// the items; each lane gets the positions and bases.
template<class I, class Group>
MYMYR_HD u64 fill_collections(const Group& grp, const SpecCall& call, u64 g, u64 source, u64 custom_base,
                              u64 history_step,
                              const CollectionOut<I>* collections, u64* positions, u64* collection_base,
                              const GraphOut<I>& out)
{
    u64 base = custom_base;
    for (u32 k = 0; k < call.num_collections; ++k)
    {
        const bool history = call.collections[k].history != 0u;
        const u64 first = history ? history_step : base;
        collection_base[k] = first;
        const CollectionOut<I>& c = collections[k];
        if (grp.lane() == 0)
            c.offsets[g] = static_cast<I>(positions[k]);
        const u32 n = fill_collection<I>(grp, call, k, source, first, positions[k], out.entity_role, out.entity_ref,
                                         c.entity, c.fields);
        positions[k] += n;
        if (!history)
            base += n;
    }
    return base;
}

/// Writes the per-tuple target entities of the `n` tuples of a custom cell (target group `group`, entity role `role`)
/// from entity `first` on, with the graph-major ordinal of each tuple (`graph_tuple` the first's) as entity_ref, and
/// their entries of the target arrays from `at` on. The lanes of `grp` take the tuples in turns.
template<class I, class Group>
MYMYR_HD void fill_tuple_targets(const Group& grp, u32 n, u64 first, u64 at, u32 group, u32 role, u64 graph_tuple,
                                 const GraphOut<I>& out)
{
    for (u32 k = grp.lane(); k < n; k += grp.size())
    {
        if (out.entity_role)
        {
            out.entity_role[first + k] = static_cast<u8>(role);
            out.entity_ref[first + k] = static_cast<I>(graph_tuple + k);
        }
        if (out.target_entity)
        {
            out.target_entity[at + k] = static_cast<I>(first + k);
            out.target_group[at + k] = static_cast<u8>(group);
        }
    }
}

/// The first entity of each node cell of graph g (`node_first`) from the counts of the graph's node cells `counts` (the
/// two words per cell of count_custom_graph), the native blocks and the entity `custom_base` after them, and the
/// entities and outputs of its node sets like fill_collections, whose arguments these are: the block of a set over
/// other sources than one sequence is that of its node cells. Writes the targets of the node cells from `target_at` on.
/// Returns the entity after the blocks. The lanes of `grp` take the node cells in turns; `node_first` is theirs
/// together, each lane gets the positions and bases.
template<class I, u32 Rows, class Group>
MYMYR_HD u64 fill_node_sets(const Group& grp, const NodeCall& n, u64 g, const EntityBlocks& blocks, u64 custom_base,
                            const u32* counts, const CollectionOut<I>* collections, u64* positions,
                            u64* collection_base, u64* node_first, u64 target_at, const GraphOut<I>& out)
{
    const u32 cells = n.tables.num_cells;
    const auto fill = [&](u32 k, u64 first, I* entity, u64 position)
    {
        const bool mine = k % grp.size() == grp.lane();
        if (mine)
            node_first[k] = first;
        const NodeCell& c = n.tables.cells[k];
        if (mine && counts[2u * k] != 0u && (c.block == static_cast<u32>(NodeBlock::Own) || counts[2u * k + 1u] != 0u))
        {
            if constexpr (has_links(Rows))
                fill_link_node_cell<I, Rows>(n, k, first, entity, position, target_at, out);
            else
                fill_node_cell<I, Rows>(n, c, first, entity, position, target_at, out);
        }
        target_at += counts[2u * k + 1u];
    };
    u32 k = 0;
    u64 native[3] = {blocks.goal, blocks.subgoal, blocks.action};
    for (; k < cells && n.tables.cells[k].collection == k_no_node_input; ++k)
    {
        u64& at = native[n.tables.cells[k].block - static_cast<u32>(NodeBlock::Goal)];
        fill(k, at, nullptr, 0);
        at += counts[2u * k];
    }
    u64 base = custom_base;
    for (u32 s = 0; s < n.call.num_collections; ++s)
    {
        const CollectionOut<I>& c = collections[s];
        const bool history = n.call.collections[s].history != 0u;
        const u64 first = history ? blocks.history_step : base;
        collection_base[s] = first;
        if (grp.lane() == 0)
            c.offsets[g] = static_cast<I>(positions[s]);
        u32 size = 0;
        if constexpr (has_links(Rows))
        {
            if (n.call.collections[s].input != k_no_node_input)
                size = fill_link_collection<I>(n.call, s, n.g, first, positions[s], out.entity_role, out.entity_ref,
                                               c.entity, c.fields);
        }
        else if (n.call.collections[s].input != k_no_node_input)
            size = fill_collection<I>(grp, n.call, s, n.g, first, positions[s], out.entity_role, out.entity_ref,
                                      c.entity, c.fields);
        for (; k < cells && n.tables.cells[k].collection == s; ++k)
        {
            const bool own = n.tables.cells[k].block == static_cast<u32>(NodeBlock::Own);
            fill(k, first + (own ? size : 0u), c.entity, positions[s] + size);
            size += own ? counts[2u * k] : 0u;
        }
        positions[s] += size;
        if (!history)
            base += size;
    }
    return base;
}

/// Writes graph g of a custom schema: its native entities (begin_graph), its collections (fill_collections, from
/// entity entity_base + totals.entities on), and the tuples of its cells in the one traversal of its native cell list
/// and its custom cells, in relation order, so that a native cell's graph-major tuple ordinal (the entity_ref of its
/// targets) counts the custom tuples before it. Graph-major (RelationMajor false), the segments g * R + r get their
/// counts, offsets from `tuple_base` and `arg_base` and the gaps between cells, as fill_graph writes them;
/// relation-major, each cell's arguments go to relation_arg_offsets of its segment, scanned beforehand, as
/// fill_graph_positioned does, at `cell_positions.args(segment, relation)` (ArrayArgPositions reads them from
/// relation_arg_offsets). `native_counts` and `custom_counts` are the graph's counts from count_graph and
/// count_custom_graph; `source` the graph's row of the call's inputs (g, or the source row of a circular row view);
/// `positions` the graph's first entry in each collection's arrays (advanced past its entries);
/// `collection_base` is scratch of one word per collection.
///
/// The lanes of `grp` write the graph together (SoloGroup: one lane): they share the entities, the collections' items,
/// the tuples of the fluent, derived and static native cells, of the item cells (their items in turns) and of the
/// other custom cells, the per-tuple targets, and the goal cells with nodes (fill_goal_runs); lane 0 writes the other
/// goal cells and the action cells. `virtual_scratch` is shared by the lanes. A graph with expansion rows is written by
/// one lane.
///
/// `Sets` as in count_custom_graph; `node_first` is scratch of one word per node cell, which the lanes share.
template<class I, u32 Rows, bool RelationMajor, bool Nodes = true, bool Sets = false, class Positions, class Group>
MYMYR_HD void fill_graph_custom(const Group& grp, const InstanceView& v, const RowInput& in, const SpecCall& call,
                                u32 instance, u64 g, u64 source, u64 tuple_base, u64 arg_base, u64 entity_base,
                                const GraphTotals& totals, const GraphOut<I>& out, const CollectionOut<I>* collections,
                                u64* positions, u64* collection_base, u64 target_base, u32* virtual_scratch,
                                const u32* native_counts, const u32* custom_counts, u64 history_base,
                                const Positions& cell_positions, [[maybe_unused]] u64* node_first = nullptr)
{
    constexpr bool solo = std::is_same_v<Group, SoloGroup>;
    const u32 lane = grp.lane(), lanes = grp.size();
    // the virtual entities follow the ranks of the predicates over both kinds of cells
    FillCursor cursor = [&]
    {
        if constexpr (solo)
            return begin_graph<I, Rows>(v, in, g, entity_base, totals, out, target_base, native_counts, nullptr,
                                        history_base);
        else
            return begin_graph_group<I, Rows>(grp, v, in, g, entity_base, totals, out, target_base, native_counts,
                                              nullptr, history_base);
    }();
    if (has_virtual_nodes(v) && virtual_scratch)
    {
        grp.sync();
        if (lane == 0)
            custom_virtual_ranks<Rows>(v, in, call, instance, native_counts, custom_counts, virtual_scratch);
        grp.sync();
        cursor.rank = virtual_scratch;
        if constexpr (solo)
            fill_virtual_entities<I>(v, cursor.blocks, virtual_scratch, out);
        else
            for (u32 q = lane; q < v.num_virtual; q += lanes)
                fill_virtual_entity<I>(v, cursor.blocks, virtual_scratch, q, out);
    }
    const CustomCells cells = custom_cells(call.custom, instance);
    // the per-tuple targets of the definition's own groups follow its node sets' entities and targets
    u64 own_at = target_base + totals.targets;
    u64 own_targets;
    if constexpr (Sets)
    {
        BoundItems items;
        items.input = k_unbound;
        const u32* node_counts = custom_counts + cells.count;
        if constexpr (has_links(Rows))
            link_tables<Rows>(node_call(call, v, in, source, items));
        if (has_links(Rows) || call.custom.num_node_cells != 0)
        {
            own_targets = fill_node_sets<I, Rows>(grp, node_call(call, v, in, source, items), g, cursor.blocks,
                                                  entity_base + totals.entities, node_counts, collections, positions,
                                                  collection_base, node_first, own_at, out);
            grp.sync();
        }
        else
            own_targets = fill_collections<I>(grp, call, g, source, entity_base + totals.entities,
                                              cursor.blocks.history_step, collections, positions, collection_base, out);
        for (u32 k = 0; k < call.custom.num_node_cells; ++k)
            own_at += node_counts[2u * k + 1u];
    }
    else
        own_targets = fill_collections<I>(grp, call, g, source, entity_base + totals.entities,
                                          cursor.blocks.history_step, collections, positions, collection_base, out);
    u64 own_written = 0;
    // the preset's nullary tuples follow its policy, the slots of a definition name the entity itself
    const u64 auxiliary = auxiliary_entity(v, entity_base), own_auxiliary = entity_base + v.num_objects;
    const u32 R = v.num_relations;
    const CellList list = cell_list<Rows>(v, in);
    const Traversal traversal = custom_traversal(call.custom, instance, cell_list_index<Rows>(in));
    const CustomCellInfo* infos = call.custom.info + (cells.cells - call.custom.cells);
    I* counts = out.relation_counts ? out.relation_counts + g * R : nullptr;
    I* offsets = out.relation_offsets + g * R;
    I* arg_offsets = out.relation_arg_offsets + g * R;
    u64 tuples = tuple_base, args = arg_base;
    BoundItems bound;     // the items of the sequence the item cells read
    bound.input = k_unbound;
    GoalRunCells runs;
    [[maybe_unused]] u32 column = 0;  // the columns of the general cells so far
    u32 r = 0;
    // the segments from r up to `to` are empty
    const auto gaps = [&](u32 to)
    {
        for (u32 q = r + lane; q < to; q += lanes)
        {
            if constexpr (!RelationMajor)
            {
                offsets[q] = static_cast<I>(tuples);
                arg_offsets[q] = static_cast<I>(args);
            }
            if (counts)
                counts[q] = static_cast<I>(0);
        }
        r = to > r ? to : r;
    };
    // the segments before the cell's relation are empty; returns where the cell's arguments go
    const auto open = [&](u32 relation) -> I*
    {
        gaps(relation);
        if constexpr (RelationMajor)
            return out.relation_args + cell_positions.args(cell_segment(true, g, relation, out.graphs, R), relation);
        if (lane == 0)
        {
            offsets[relation] = static_cast<I>(tuples);
            arg_offsets[relation] = static_cast<I>(args);
        }
        return out.relation_args + args;
    };
    const auto close = [&](u32 relation, u32 n, u32 arity)
    {
        if (counts && lane == 0)
            counts[relation] = static_cast<I>(n);
        tuples += n;
        args += static_cast<u64>(n) * arity;
        r = relation + 1u;
    };
    // a cell without tuples in this graph (but an action cell, which writes its entities) is left to the gaps: a
    // relation has one cell
    for (u32 e = 0; e < traversal.count; ++e)
    {
        const u32 entry = traversal.entries[e];
        const u64 graph_tuple = tuples - tuple_base;  // the graph's tuples before the cell, in relation order
        if (!is_custom_entry(entry))
        {
            const Cell& c = list.cells[entry];
            const bool action = is_action_op(c.op);
            const u32 n = native_counts[entry];
            const bool noded = Nodes && carries_goal_node(c);
            if (noded)
                runs.add(e, args);
            if (!action && n == 0u)
                continue;
            I* dst = open(c.relation);
            if (noded)
            {
                close(c.relation, n, c.arity);
                continue;
            }
            if constexpr (solo)
            {
                if (action)
                    fill_action_cell<I>(v, c, in, entity_base, cursor, out, dst);
                else
                    fill_cell_at<I, Rows>(v, c, in, entity_base, auxiliary, graph_tuple, cursor, out, dst);
            }
            else if (action)
            {
                if (lane == 0)
                {
                    FillCursor mine = cursor;
                    fill_action_cell<I>(v, c, in, entity_base, mine, out, dst);
                }
                advance_cursor(cursor, c, n);
            }
            else
                fill_cell_group<I, Rows>(grp, v, c, in, entity_base, auxiliary, graph_tuple, cursor, out, dst, n);
            close(c.relation, n, c.arity);
            continue;
        }
        const u32 i = custom_entry_index(entry);
        const u32 n = custom_counts[i];
        if (n == 0u)
            continue;
        const CustomCell& c = cells.cells[i];
        I* dst = open(c.relation);
        const CustomSlot* slots = call.custom.slots + c.projection;
        const auto tuple_entities = [&](u64 first)
        {
            return ItemEntities{entity_base, own_auxiliary, predicate_entity(v, cursor, c.relation), first,
                                collection_base};
        };
        if (has_links(Rows) && is_link_cell(c, infos[i]))
        {
            if constexpr (has_links(Rows))
            {
                const u32 group = infos[i].target_group;
                const bool history = group == k_target_group_history;
                const u64 first =
                    history ? cursor.blocks.history_target + cursor.history_written : own_targets + own_written;
                fill_link_cell<I, Rows>(node_call(call, v, in, source, bound), c, slots, tuple_entities(first),
                                        node_first, n, dst);
                if (group != k_no_target_group)
                {
                    const u64 at = history ? cursor.history_target_at + cursor.history_written : own_at + own_written;
                    fill_tuple_targets<I>(grp, n, first, at, group, slots[0].collection, graph_tuple, out);
                    (history ? cursor.history_written : own_written) += n;
                }
            }
        }
        else if (Sets && (infos[i].flags & k_cell_general) != 0u)
        {
            if constexpr (Sets)
                fill_general_cell<I, Rows>(grp, column, node_call(call, v, in, source, bound), c, slots,
                                           tuple_entities(k_no_entity), node_first, dst);
        }
        else if (!is_item_op(c.op))
            fill_custom_cell_group<I>(grp, c, slots, v, in, call.inputs, source, entity_base, collection_base, dst);
        else
        {
            const CustomCellInfo& info = infos[i];
            const u32 group = info.target_group;
            const bool history = group == k_target_group_history;
            const u64 first = history ? cursor.blocks.history_target + cursor.history_written : own_targets + own_written;
            const ItemEntities ie = tuple_entities(first);
            fill_item_cell_group<I>(grp, c, info, slots, v, call.custom,
                                    bound_items(bound, call.inputs[c.operand], c.operand, source), ie, dst);
            if (group != k_no_target_group)
            {
                const u64 at = history ? cursor.history_target_at + cursor.history_written
                                       : own_at + own_written;
                fill_tuple_targets<I>(grp, n, first, at, group, slots[0].collection, graph_tuple, out);
                (history ? cursor.history_written : own_written) += n;
            }
        }
        close(c.relation, n, c.arity);
    }
    if constexpr (Nodes)
    {
        u64 at = runs.args;
        const auto cell_at = [&](u32 e, u32& n, I*& dst) -> const Cell*
        {
            const u32 entry = traversal.entries[e];
            if (is_custom_entry(entry))
            {
                const u32 i = custom_entry_index(entry);
                at += static_cast<u64>(custom_counts[i]) * cells.cells[i].arity;
                return nullptr;
            }
            const Cell& c = list.cells[entry];
            n = native_counts[entry];
            if constexpr (RelationMajor)
                dst = out.relation_args +
                      cell_positions.args(cell_segment(true, g, c.relation, out.graphs, R), c.relation);
            else
                dst = out.relation_args + at;
            at += static_cast<u64>(n) * c.arity;
            return &c;
        };
        fill_goal_runs<I, Rows>(grp, v, list, in, runs, cell_at, entity_base, auxiliary, cursor, out);
    }
    gaps(R);
}
}  // namespace mymyr::encoding::detail
