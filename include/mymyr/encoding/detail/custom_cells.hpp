#pragma once

// The bound form of a definition's relations in an encoding context (EncodingContext::custom_view): plain records that
// host and device code read, beside the native cells of detail/lanes.hpp. The native Cell keeps its 32 bytes and its
// packed op ranges; a custom relation has a CustomCell of its own in each instance where it can hold a tuple, with
// explicit operand and projection indices.
//
// Per instance the context stores the instance's custom cells (ascending relation id) and, for each of the 32 native
// cell lists a graph can use (the four base lists, the twelve extended and the sixteen fixed ones of detail::cell_list,
// in that order), one traversal: the native cells of that list and the custom cells merged in ascending public relation
// id. Count, fill, target numbering and the gap writes of empty segments walk that one traversal, so the segments of
// native and custom relations interleave in catalog order. Equal traversals of an instance share their entries.

#include "mymyr/core/types.hpp"

namespace mymyr::encoding::detail
{
/// What a custom cell extracts.
enum class CustomOp : u32
{
    FluentFacts = 0,   // the set bits of the row's fluent words in slots [a, b), ascending
    DerivedFacts = 1,  // the set bits of the row's derived words in derived slots [a, b), ascending
    StaticFacts = 2,   // the instance's static rows [a, b) (rows of ContextView::static_args), ascending
    InputFacts = 3,    // the set bits of state-words input `operand - k_words_input` in fluent slots [a, b)
    Difference = 4,    // the bits of source `operand` that source `operand2` does not have, in slots [a, b)
    Intersection = 5,  // the bits both sources have, in slots [a, b)
    Rows = 6,          // the first count[g] rows of object-rows input `operand`, in input order
    Items = 7,         // the retained items of sequence input `operand`, oldest first
    Pairs = 8,         // the pairs (j + a, j + b) of the retained positions of sequence input `operand`
    ItemLiterals = 9,  // per retained item of sequence input `operand`, oldest first, the set bits of its signed masks
                       // (mask `operand2`, k_item_mask_*) in slots [a, b), ascending
    ItemActions = 10,  // the retained items of sequence input `operand` whose action schema is one of the entries
                       // [a, b) of CustomView::schemas, oldest first
};

/// The mask of an item that an ItemLiterals cell reads: bit 0 the negative literals, bit 1 the derived slots.
inline constexpr u32 k_item_mask_negative = 1;
inline constexpr u32 k_item_mask_derived = 2;

/// The word sources of the mask operators: the row's fluent words (the states), its derived words, and the state-words
/// input k as k_words_input + k (SpecProgram::inputs index).
inline constexpr u32 k_words_fluent = 0;
inline constexpr u32 k_words_derived = 1;
inline constexpr u32 k_words_input = 2;

/// One custom relation in one instance.
struct CustomCell
{
    u32 relation;    // public relation id
    u32 op;          // CustomOp
    u32 operand;     // masks: the word source of the (first) operand; Rows, Items, Pairs: the input
    u32 operand2;    // Difference, Intersection: the word source of the second operand; otherwise 0
    u32 a, b;        // masks: the instance's slot range; StaticFacts: its static rows; Pairs: the two offsets
    u32 projection;  // the relation's first row of the slot table (CustomSlot)
    u32 arity;       // the relation's encoded arity: its rows of the slot table
};
static_assert(sizeof(CustomCell) == 32);

/// One slot of a custom relation's tuples (a row of the slot table).
struct CustomSlot
{
    u32 kind;        // 0: an object of the item (column `column`), 1: an entity of collection `collection`
    u32 column;
    u32 collection;  // SpecProgram::collections index
    u32 position;    // the item the entity refers to: 0 the item, 1 the left and 2 the right side of a pair
};
static_assert(sizeof(CustomSlot) == 16);

inline constexpr u32 k_slot_object = 0;
inline constexpr u32 k_slot_entity = 1;
/// The slots of literals and actions (ItemLiterals, ItemActions) and of per-tuple targets: the virtual entity of the
/// relation's predicate, the auxiliary entity, and the tuple's own target entity (first slot; `column` its target group
/// code, `collection` its entity role code). An object slot of an item cell is column `column` of the literal's slot
/// row or of the action's binding.
inline constexpr u32 k_slot_predicate = 2;
inline constexpr u32 k_slot_auxiliary = 3;
inline constexpr u32 k_slot_target = 4;

/// What the executor reads of a custom cell's slots, resolved when the context is built (one per CustomCell, at the
/// same index): the target group of its per-tuple targets and the layout of its tuples. An item cell (ItemLiterals,
/// ItemActions) of the plain layout writes its tuples without a projection per slot: [per-tuple target]? + the entity
/// of the item in collection `collection` + [predicate]? + the objects 0 ... objects - 1 in order + [auxiliary]?.
struct CustomCellInfo
{
    u32 target_group;  // the group code of the tuples' own targets (a first slot k_slot_target), or k_no_target_group
    u32 flags;         // k_cell_*
    u32 collection;    // the plain layout: the collection of the item's entity
    u32 objects;       // the plain layout: the objects
};
static_assert(sizeof(CustomCellInfo) == 16);

inline constexpr u32 k_no_target_group = ~u32{0};
inline constexpr u32 k_cell_auxiliary = 1;  // a slot is the auxiliary entity
inline constexpr u32 k_cell_plain = 2;      // the tuples have the plain layout of an item cell
inline constexpr u32 k_cell_target = 4;     // the plain layout: the per-tuple target first
inline constexpr u32 k_cell_predicate = 8;  // the plain layout: the predicate after the item
inline constexpr u32 k_cell_trailing_auxiliary = 16;  // the plain layout: the auxiliary entity last

/// The CustomCellInfo of a cell with the `arity` slots `slots`.
MYMYR_HD CustomCellInfo custom_cell_info(const CustomSlot* slots, u32 arity)
{
    CustomCellInfo info{k_no_target_group, 0u, 0u, 0u};
    for (u32 k = 0; k < arity; ++k)
        if (slots[k].kind == k_slot_auxiliary)
            info.flags |= k_cell_auxiliary;
    u32 s = 0;
    u32 layout = 0;
    if (s < arity && slots[s].kind == k_slot_target)
    {
        info.target_group = slots[s].column;
        layout |= k_cell_target;
        ++s;
    }
    if (s >= arity || slots[s].kind != k_slot_entity || slots[s].position != 0u)
        return info;
    info.collection = slots[s++].collection;
    if (s < arity && slots[s].kind == k_slot_predicate)
    {
        layout |= k_cell_predicate;
        ++s;
    }
    while (s < arity && slots[s].kind == k_slot_object && slots[s].column == info.objects)
    {
        ++info.objects;
        ++s;
    }
    if (s < arity && slots[s].kind == k_slot_auxiliary)
    {
        layout |= k_cell_trailing_auxiliary;
        ++s;
    }
    if (s == arity)
        info.flags |= k_cell_plain | layout;
    return info;
}

/// A traversal entry with this bit set is a custom cell (the rest: its index among the instance's custom cells);
/// without it, the index of a native cell in the list the traversal belongs to.
inline constexpr u32 k_custom_ref = 0x80000000u;

/// The native cell lists a traversal can merge with.
inline constexpr u32 k_traversal_lists = 32;

/// The columns of one row of the per-instance table (u32 [instances, k_custom_columns]).
enum CustomInstanceColumn : u32
{
    k_custom_cell_offset,  // the instance's first custom cell
    k_custom_cell_count,
    k_custom_needs,        // bit 0: a custom cell of the instance reads the row's derived words
    k_custom_traversal,    // then (offset, count) of the traversal of each native list, k_traversal_lists of them
    k_custom_columns = k_custom_traversal + 2 * k_traversal_lists,
};

/// The columns of one row of the input table (u32 [inputs, k_input_columns]): the definition's inputs
/// (SpecProgram::inputs order) as a device executor reads them, without the extents and arrays of a call.
enum CustomInputColumn : u32
{
    k_input_kind,       // encoding::InputKind
    k_input_arity,      // object rows: the objects of a row
    k_input_keep_last,  // sequence: the newest items retained
    k_input_fields,     // sequence: its fields
    k_input_masks,      // sequence: its signed masks field, k_no_field for none
    k_input_binding,    // sequence: its tagged binding field, k_no_field for none
    k_input_columns,
};

inline constexpr u32 k_no_field = ~u32{0};

/// The columns of one row of the collection table (u32 [collections, k_collection_columns]), SpecProgram::collections
/// order; the exported fields of collection k are the entries [first, first + fields) of the field table (u32: the
/// input field of each).
enum CustomCollectionColumn : u32
{
    k_collection_input,
    k_collection_role,    // the entity role of its entities
    k_collection_fields,  // its exported fields
    k_collection_first,   // its first entry of the field table
    k_collection_history,  // 1: the history steps of a preset (CollectionView::history)
    k_collection_columns,
};

/// One collection of a definition: the sequence it is over, the entity role of its entities, and the input field of
/// each exported field (`fields`: num_fields entries, in the collection's field order).
struct CollectionView
{
    u32 input;
    u32 role;
    u32 num_fields;
    const u32* fields;
    u32 history;  // 1: the history steps of a preset, the block of a graph's history steps (EntityBlocks::history_step)
};

/// The bound definition of a context, as plain pointers into one block (host or device copy).
struct CustomView
{
    const u32* inst = nullptr;            // [instances, k_custom_columns]
    const CustomCell* cells = nullptr;    // all instances' custom cells
    const CustomSlot* slots = nullptr;    // the slot table
    const u32* traversal = nullptr;       // the traversal entries
    const u32* inputs = nullptr;          // [num_inputs, k_input_columns]
    const u32* collections = nullptr;     // [num_collections, k_collection_columns]
    const u32* fields = nullptr;          // the exported fields of the collections
    u64 num_instances = 0;
    u32 num_inputs = 0;
    u32 num_collections = 0;
    const u32* schemas = nullptr;          // the action schemas of the ItemActions cells, ascending per cell
    const CustomCellInfo* info = nullptr;  // per entry of `cells`, its CustomCellInfo
};
}
