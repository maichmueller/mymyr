#pragma once

// The logical call signature of a schema: the ordered operands an encode call reads and the ordered results it writes,
// with their names, dtypes, symbolic extents and row axis. Every executor and framework entry point derives its operand
// and result order from this one generator.
//
// Operands: the core arrays in a fixed order (states, task_ids, derived; the row goals with goal relations; the subgoal
// layers with subgoal relations; the history steps with history; the expansion rows with action relations), then the
// definition's inputs sorted by name: state words as one array, object rows as their count and objects, a sequence as
// its count, its ring head and then its fields by name, each as the arrays of its type (FieldType): an int32 field as
// `name.field` [G, H[name]], signed masks as `name.field.pos` and `name.field.neg` [G, H[name], W] and the optional
// `name.field.derived_pos` and `name.field.derived_neg` [G, H[name], D], a tagged binding as `name.field.schema`
// [G, H[name]] and `name.field.binding` [G, H[name], B[name.field]]. The arrays of an input are given together, but for
// the ring head and the derived masks. The head is optional: without it a row's items are oldest first; with it, the
// field arrays are a ring of width H[name] whose oldest live item of row g is at slot head[g] and logical item j at
// (head[g] + j) % H[name]. The expansion rows are an rl::Expansion's arrays (EncodeInput::actions):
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
// a sequence), B[name.field] (the binding width of a tagged binding) and C[name] (a collection's entities), products
// and sums of them (`G*R+1`), and decimal constants (an arity). The masks of a pair have the same extents.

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

/// A collection of a definition among the results of a signature: its offsets at result `first_result`, its entity ids
/// after them, then one result per exported field (`fields`, the exported names, in the collection's field order).
struct SignatureCollection
{
    std::string name;
    u32 first_result = 0;
    std::vector<std::string> fields;
};

struct LogicalSignature
{
    std::vector<SignatureArray> operands;
    std::vector<SignatureArray> results;
    std::vector<std::string> size_words;  // the words of the `sizes` result, in order
    /// The collections of a custom schema's definition, in its order (their live counts are the size words after the
    /// first six): a consumer finds a collection's results at these positions, never by parsing result names.
    std::vector<SignatureCollection> collections;
};

/// The signature of `schema` (a flat schema: horizons have no signature). Index arrays have the schema's index dtype.
[[nodiscard]] LogicalSignature logical_signature(const EncodingSchema& schema);

/// Whether `name` names a core operand of a signature (the states, task ids, derived words, goal, subgoal, history and
/// expansion arrays): an input of a definition does not take it, so that every operand name is unique.
[[nodiscard]] bool is_core_operand(std::string_view name) noexcept;

/// The operands of `input` in a signature: one for state words, two for object rows, and for a sequence its count, its
/// head and the arrays of its fields.
[[nodiscard]] usize input_operand_count(const SpecProgram::Input& input) noexcept;

/// Whether `name` names the derived masks of a signed-masks field: optional within a given input.
[[nodiscard]] bool is_derived_mask_operand(std::string_view name) noexcept;

/// The negative mask of the positive mask operand `name` (`goal_pos`, `history_derived_pos`, `trace.observed.pos`):
/// the pair is given together, with the same extents. Empty for an operand that is no positive mask.
[[nodiscard]] std::string negative_mask_operand(std::string_view name);
}
