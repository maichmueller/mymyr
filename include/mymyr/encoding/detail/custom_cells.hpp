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
};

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
    k_input_columns,
};

/// The columns of one row of the collection table (u32 [collections, k_collection_columns]), SpecProgram::collections
/// order; the exported fields of collection k are the entries [first, first + fields) of the field table (u32: the
/// input field of each).
enum CustomCollectionColumn : u32
{
    k_collection_input,
    k_collection_role,    // the entity role of its entities
    k_collection_fields,  // its exported fields
    k_collection_first,   // its first entry of the field table
    k_collection_columns,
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
};
}
