#pragma once

// The logical call signature of a schema: the ordered operands an encode call reads and the ordered results it writes,
// with their names, dtypes, symbolic extents and row axis. Every executor and framework entry point derives its operand
// and result order from this one generator.
//
// Operands: the core arrays in a fixed order (states, task_ids, derived; the row goals with goal relations; the subgoal
// layers with subgoal relations; the history steps with history; the expansion rows with action relations), then the
// definition's inputs sorted by name: state words as one array, rows as their count,
// their ring head (a list of objects has none), for rows that columns refer to the serial numbers `name.first` [G] of
// the oldest ones, and then their columns by name, each as the arrays of its type (FieldType): an int32 field as
// `name.field` [G, H[name]], signed masks as `name.field.pos` and `name.field.neg` [G, H[name], W] and the optional
// `name.field.derived_pos` and `name.field.derived_neg` [G, H[name], D], a tagged binding as `name.field.schema`
// [G, H[name]] and `name.field.binding` [G, H[name], B[name.field]]. The arrays of an input are given together, but for
// the ring head and the derived masks. The head is optional: without it a row's items are oldest first; with it, the
// field arrays are a ring of width H[name] whose oldest live item of row g is at slot head[g] and logical item j at
// (head[g] + j) % H[name]. The expansion rows are an rl::Expansion's arrays (EncodeInput::actions):
// action_offsets delimit the rows of each graph, action_schema and action_binding are their labels, action_parent and
// action_index the optional parent and canonical index of each row, and action_status the expansion's status word (bit
// 0: more successors than rows, bit 1: an invalid row), which the size words' status reports. Without them a graph
// has no action entities. A schema with added or kept parts of the goals has the core operands `previous` (required)
// and `previous_derived` after these (EncodeInput::previous), one that reads the states after the actions `action_succ`
// [X, W], required with the expansion rows, and `action_succ_derived` [X, D]. The constant literals of the rows are the
// last core
// operands: `goal_constants` [G, Cg, Mg] with goal relations and `subgoal_constants` [G, Cs, Ms] with subgoal relations
// (ConstantInput: at most Cg or Cs literals per row, each a row of Mg or Ms entries), each given only with its masks.
// Results: the schema's base arrays in the order of the flat batch (task_ids, num_objects, the entity arrays, the
// relation arrays, goal_complete, the target and history arrays, the Simple, numeric and static block arrays), then per
// collection of the definition by name its offsets, entities and fields by name, then with shared statics the three
// size words of the static blocks (encoding::StaticSizes: instances, tuples, args), then the size words: entities,
// tuples, args, targets, history, status, and one live count per collection.
//
// Extents are symbols: G (graphs), W (the widest row's fluent words), D (derived words), L (subgoal layers), H (history
// steps), Cg, Mg, Cs and Ms (the constant literals per row and their width, of the goals and of the subgoal layers), B
// (the history binding width), X (expansion rows), Bx (their binding width), R (relations), E (entities), A
// (arguments), T (targets), S (history steps of the batch), N (numeric values), I (instances of the static blocks), Rs
// (static relations), As (static block arguments), K[name] and H[name] (the rows of a plain list of objects and of any
// other rows input), B[name.field] (the binding width of a tagged binding) and C[name] (a collection's entities),
// products and sums of them (`G*R+1`), and decimal constants (an arity). The masks of a pair have the same extents.

#include "mymyr/encoding/schema.hpp"

#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace mymyr::encoding
{
/// What an operand of a signature is: a core array (the states, task ids, derived words, the goal, subgoal and history
/// arrays, the expansion rows, the previous states and the constant literals), a part of a definition's input, or the
/// live rows of a call. Executors bind operands by their roles, never by their names.
enum class OperandRole : u8
{
    States,
    TaskIds,
    Derived,
    GoalPos,
    GoalNeg,
    GoalDerivedPos,
    GoalDerivedNeg,
    SubgoalPos,
    SubgoalNeg,
    SubgoalDerivedPos,
    SubgoalDerivedNeg,
    HistoryPos,
    HistoryNeg,
    HistoryDt,
    HistoryCount,
    HistoryDerivedPos,
    HistoryDerivedNeg,
    HistoryActionSchema,
    HistoryActionBinding,
    ActionOffsets,
    ActionSchema,
    ActionBinding,
    ActionParent,
    ActionIndex,
    ActionStatus,
    Previous,             // the previous states, of a schema with added or kept parts of the goals
    PreviousDerived,
    ActionSucc,           // the states that the expansion rows lead to, of a definition that reads them
    ActionSuccDerived,
    GoalConstants,        // the constant literals of the row goals (EncodeInput::goal_constants)
    SubgoalConstants,     // those of the subgoal layers
    InputWords,           // the words of a state-words input
    InputCount,           // the count of a rows input
    InputHead,            // its ring head
    InputFirst,           // the serial number of its oldest row, of an input that reference columns name rows of
    InputObjects,         // the objects of a column of them
    InputField,           // an int32 column: a field or a reference
    InputStates,          // the states of a column of them
    InputStatesDerived,   // their derived words
    InputMaskPos,         // the masks of a signed-masks column
    InputMaskNeg,
    InputMaskDerivedPos,  // its derived masks
    InputMaskDerivedNeg,
    InputSchema,          // the schemas of a tagged-binding column
    InputBinding,         // its bindings
    Live,                 // the live rows of a call (CallForm::live)
    Result,               // a result
};

struct SignatureArray
{
    static constexpr u32 k_none = ~u32{0};

    std::string name;
    std::string dtype;                 // "uint64", "int32", "int64", "uint8", "float32", "float64"
    std::vector<std::string> extents;  // one symbolic extent per axis
    u32 row_axis = 0;                  // the axis of the graphs (rows) the array is split by
    bool optional = false;             // an operand a call may leave out; a result the schema may omit is not listed
    OperandRole role = OperandRole::Result;
    u32 input = k_none;  // an input's operand: its input (SpecProgram::inputs order)
    u32 field = k_none;  // a field's operand: its field (Input::fields order)
    u32 pair = k_none;   // a mask of a pair: the other mask's operand (logical order), given with it and alike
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

/// Whether `name` is a control name of rows (their count, their ring head and the serial number of their oldest row): a
/// column does not take it, so that every operand name is unique.
[[nodiscard]] bool is_rows_control_name(std::string_view name) noexcept;

/// Whether the input `k` has the operand `first` (OperandRole::InputFirst): a reference column names rows of it.
[[nodiscard]] bool has_first_operand(const SpecProgram& program, u32 k) noexcept;

/// The operands of the input `k` in a signature: one for state words; for rows their count, their head (but for a plain
/// list of objects), their oldest serial number (has_first_operand) and the arrays of their columns.
[[nodiscard]] usize input_operand_count(const SpecProgram& program, u32 k) noexcept;

/// Checks which operands of `signature` (the logical signature of `schema`) a call gives (`present`, one entry per
/// operand): every required operand; the masks of a pair together; the expansion rows with their offsets, schemas and
/// bindings together, their parents, indices and status only with them; history steps (masks, dt, actions) with
/// their dt, the derived masks with the masks, the action schemas and bindings together, and the dt only with masks
/// or actions; constant literals only with the goal or subgoal masks; the states after the actions with the expansion
/// rows; the operands of an input together, but for the ring head and the oldest serial number of rows (only with their
/// count) and the derived words of a column. Throws std::invalid_argument naming the first violation.
void check_presence(const EncodingSchema& schema, const LogicalSignature& signature, std::span<const u8> present);
}
