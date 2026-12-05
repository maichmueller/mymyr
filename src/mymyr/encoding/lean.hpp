#pragma once

// The lean program of a definition on the CPU: when the graphs of a custom schema have no native part beyond their
// objects, each custom cell of each instance is resolved once, when the context is built, into how it counts its tuples
// (LeanKind) and the routine that writes them, instantiated for the cell's shape (its operator, the identity layout of
// its objects) with its constants (word range and edge masks, rows, offsets) at hand. The lean passes (encode_lean.cpp)
// count and write each cell of each graph so, and so does a call of one graph without the passes (LeanSingle,
// encode_range.hpp); a cell of any other shape runs the shared rules of detail/relations.hpp. Not part of the
// interface.

#include "mymyr/encoding/detail/relations.hpp"

#include <memory>
#include <vector>

namespace mymyr::encoding
{
class EncodingContext;
}

namespace mymyr::encoding::detail
{
/// What the routines of a lean cell read of the graph being counted or written.
struct LeanGraph
{
    const u64* const* sources;   // the word sources (k_words_*), a word row without set bits for a missing one
    const u32* items;            // per input: the live rows of object rows, the retained items of a sequence
    const i32* const* rows;      // per input: the objects of the graph's rows (object rows with counts)
    const InstanceView* v;
    const SpecCall* call;
    u64 g;
    const u64* atoms;            // the row's fluent words and its derived words (null when not read)
    const u64* derived;
    u64 entity_base;             // the graph's first entity
    const u64* collection_base;  // the first entity of each collection in the graph
};

struct LeanCell;
template<class I>
using LeanFill = void (*)(const LeanCell&, const LeanGraph&, u32, I*);

/// The most slots of an object cell whose columns a lean cell lists (LeanCell::columns).
inline constexpr u32 k_lean_columns = 8;

/// How a lean cell counts its tuples in a graph: the bits of a word range of one source (Facts), of the first source
/// without the second (Difference) or of both (Intersection), its static rows, the live rows of its object-rows input
/// (Rows), the retained items of its sequence (Items) or their pairs (Pairs), or by the shared rules (General).
enum class LeanKind : u32
{
    General,
    Facts,
    Difference,
    Intersection,
    Static,
    Rows,
    Items,
    Pairs,
};

/// One custom cell of one instance, resolved for the lean passes.
struct LeanCell
{
    LeanKind kind;         // how its tuples in the graph are counted
    LeanFill<i32> fill32;  // writes its `n` tuples (count) at the destination, in int32 and in int64 batches
    LeanFill<i64> fill64;
    u32 relation;
    u32 arity;
    u32 cell;        // the cell's index in CustomView::cells
    u32 projection;  // the relation's first row of the slot table
    u32 source;      // masks: the word sources (k_words_*)
    u32 source2;
    u32 w0, w1;      // masks: the first and the last word of the slot range
    u64 m0, m1;      // masks: the bits of the range in word w0 and in word w1 (w0 == w1: both hold the range)
    u32 a, b;        // StaticFacts: the rows; Pairs: the two offsets
    u32 operand;     // Rows, Items, Pairs: the input
    u32 stride;      // Rows: the objects of one row of the input
    u32 collection;  // Items, Pairs: the collection of the entities
    u8 columns[k_lean_columns];  // an object cell of another layout: the column of the row each slot takes
};

/// A state-words input given to a call, as the lean passes read it per graph.
struct LeanWords
{
    const u64* words;
    u64 stride;
    u64 extent;
    u32 input;
};

/// An object-rows or sequence input with counts, as the lean passes read it per graph.
struct LeanCounted
{
    const InputView* in;
    const i32* count;
    const i32* objects;  // object rows: [G, extent, arity] (null: a sequence)
    const i32* head;     // sequence: the ring heads (null: none)
    u64 extent;
    u64 row;             // object rows: the objects of one graph's rows (extent * arity)
    u32 arity;
    u32 keep;            // the items retained of a count: keep_last of a sequence, all rows of object rows
    u32 input;
    u32 checked;         // a sequence whose items input_fault checks (masks or actions)
};

/// The lean cells of every instance of a context.
struct LeanProgram
{
    std::vector<LeanCell> cells;
    std::vector<u32> first;   // [instances + 1] the first cell of each instance
    std::vector<u8> derived;  // [instances] whether the instance's graphs read the row's derived words
    std::vector<u64> zeros;   // the words of a missing source: as many as the widest instance reads
    u32 most_cells = 0;       // the most cells an instance has
    bool reads_sources = false;  // a cell reads the word sources or the row (a mask or a general cell)
};

/// The lean program of `context`, null unless its schema binds a definition whose graphs have no native part beyond
/// their objects: no native cell in any instance, no preset history, goal or targets, no virtual nodes, and no item
/// cell, per-tuple target or auxiliary slot.
[[nodiscard]] std::shared_ptr<const LeanProgram> build_lean_program(const EncodingContext& context);
}  // namespace mymyr::encoding::detail
