#pragma once

// The lean program of a definition on the CPU: when the graphs of a custom schema have no native part beyond their
// objects, each custom cell of each instance is resolved once, when the context is built, into the routines that count
// and write its tuples, instantiated for the cell's shape (its operator, the identity layout of its objects) with its
// constants (word range and edge masks, rows, offsets) at hand. The lean passes (encode_lean.cpp) call them once per
// cell and graph, and so does a call of one graph without the passes (LeanSingle, encode_range.hpp); a cell of any
// other shape runs the shared rules of detail/relations.hpp. Not part of the interface.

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
    const InstanceView* v;
    const SpecCall* call;
    u64 g;
    const u64* atoms;            // the row's fluent words and its derived words (null when not read)
    const u64* derived;
    u64 entity_base;             // the graph's first entity
    const u64* collection_base;  // the first entity of each collection in the graph
};

struct LeanCell;
using LeanCount = u32 (*)(const LeanCell&, const LeanGraph&);
template<class I>
using LeanFill = void (*)(const LeanCell&, const LeanGraph&, u32, I*);

/// The most slots of an object cell whose columns a lean cell lists (LeanCell::columns).
inline constexpr u32 k_lean_columns = 8;

/// One custom cell of one instance, resolved for the lean passes.
struct LeanCell
{
    LeanCount count;       // the cell's tuples in the graph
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
    u32 collection;  // Items, Pairs: the collection of the entities
    u8 columns[k_lean_columns];  // an object cell of another layout: the column of the row each slot takes
};

/// The lean cells of every instance of a context.
struct LeanProgram
{
    std::vector<LeanCell> cells;
    std::vector<u32> first;   // [instances + 1] the first cell of each instance
    std::vector<u8> derived;  // [instances] whether the instance's graphs read the row's derived words
    std::vector<u64> zeros;   // the words of a missing source: as many as the widest instance reads
    u32 most_cells = 0;       // the most cells an instance has
};

/// The lean program of `context`, null unless its schema binds a definition whose graphs have no native part beyond
/// their objects: no native cell in any instance, no preset history, goal or targets, no virtual nodes, and no item
/// cell, per-tuple target or auxiliary slot.
[[nodiscard]] std::shared_ptr<const LeanProgram> build_lean_program(const EncodingContext& context);
}  // namespace mymyr::encoding::detail
