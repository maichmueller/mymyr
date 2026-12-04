#pragma once

// The logical call signature of a schema: the ordered operands an encode call reads and the ordered results it writes,
// with their names, dtypes, symbolic extents and row axis. Every executor and framework entry point derives its operand
// and result order from this one generator.
//
// Operands: the core arrays in a fixed order (states, task_ids, derived; the row goals with goal relations; the subgoal
// layers with subgoal relations; the history steps with history; the expansion rows with action relations), then the
// definition's inputs sorted by name: state words as one array, object rows as their count and objects, a sequence as
// its count, its ring head and then its fields by name. The head is optional: without it a row's items are oldest
// first; with it, the field arrays are a ring of width H[name] whose oldest live item of row g is at slot head[g] and
// logical item j at (head[g] + j) % H[name]. The expansion rows are an rl::Expansion's arrays (EncodeInput::actions):
// action_offsets delimit the rows of each graph, action_schema and action_binding are their labels, action_parent and
// action_index the optional parent and canonical index of each row, and action_status the expansion's status word (bit
// 0: more successors than rows, bit 1: an invalid row), which the size words' status reports. Without them a graph
// has no action entities.
// Results: the schema's base arrays in the order of the flat batch (task_ids, num_objects, the entity arrays, the
// relation arrays, goal_complete, the target and history arrays, the Simple, numeric and static block arrays), then per
// collection of the definition by name its offsets, entities and fields by name, then with shared statics the three
// size words of the static blocks (encoding::StaticSizes: instances, tuples, args), then the size words: entities,
// tuples, args, targets, history, status, and one live count per collection.
//
// Extents are symbols: G (graphs), W (the widest row's fluent words), D (derived words), L (subgoal layers), H (history
// steps), B (the history binding width), X (expansion rows), Bx (their binding width), R (relations), E (entities), A
// (arguments), T (targets), S (history steps of the batch), N (numeric values), I (instances of the static blocks), Rs
// (static relations), As (static block arguments), K[name] and H[name] (the rows of an object-rows input, the items of
// a sequence) and C[name] (a collection's entities), products and sums of them (`G*R+1`), and decimal constants (an
// arity).

#include "mymyr/encoding/schema.hpp"

#include <string>
#include <string_view>
#include <vector>

namespace mymyr::encoding
{
struct SignatureArray
{
    std::string name;
    std::string dtype;                 // "uint64", "int32", "int64", "uint8", "float32", "float64"
    std::vector<std::string> extents;  // one symbolic extent per axis
    u32 row_axis = 0;                  // the axis of the graphs (rows) the array is split by
    bool optional = false;             // an operand a call may leave out; a result the schema may omit is not listed
};

struct LogicalSignature
{
    std::vector<SignatureArray> operands;
    std::vector<SignatureArray> results;
    std::vector<std::string> size_words;  // the words of the `sizes` result, in order
};

/// The signature of `schema` (a flat schema: horizons have no signature). Index arrays have the schema's index dtype.
[[nodiscard]] LogicalSignature logical_signature(const EncodingSchema& schema);

/// Whether `name` names a core operand of a signature (the states, task ids, derived words, goal, subgoal, history and
/// expansion arrays): an input of a definition does not take it, so that every operand name is unique.
[[nodiscard]] bool is_core_operand(std::string_view name) noexcept;
}
