#pragma once

// The per-graph semantics of the relational encoding, written once for the host and for device kernels: which tuples a
// graph has, in which order, over which entities, and whether it has an auxiliary entity. A graph is one state row of
// one instance; the host encoder (encoder.hpp) only loops over graphs, scans their sizes, allocates and checks, and a
// device kernel calls the same functions, so the encodings of the two agree bit for bit.
//
// The functions work on POD views of an EncodingContext (context.hpp): typed pointers into one block of fixed-width
// arrays, which is either the host block or its uploaded copy. This header is part of the device-code subset: it
// includes only core/types.hpp and <bit>, uses no standard containers, exceptions, allocation, virtual calls or lambdas, and
// compiles as C++23 under nvcc.
//
// The tuples of a graph, relation after relation (a relation without a tuple has count 0):
//   - Fluent cell: one tuple per set bit of the state words in the cell's slot range, in ascending slot order, which
//     is the lexicographic order of the atoms' objects;
//   - Derived cell: the same over the derived words;
//   - Static cell: the instance's static tuples of the predicate, sorted and without duplicates;
//   - Shared static cell (statics shared): a Static cell without rows in a graph (a == b) that keeps the rows of the
//     same tuples in [c, d): it counts 0 tuples in every graph, and the tuples are written once per instance by
//     fill_static_block. The cell still decides which entities the graph has (the auxiliary entity of a nullary static
//     atom, the virtual node of the predicate);
//   - a nullary predicate's atom is the unary tuple [auxiliary entity], or the tuple without arguments when the context
//     gives nullary tuples no auxiliary slot (ContextView::nullary_auxiliary false);
//   - Goal cell, plain: one tuple per goal literal of the cell's predicate and sign, which is each set bit of the goal's
//     positive (negative) mask in the cell's slot range, merged in lexicographic order with the cell's constant part,
//     the literals no state can change (see below);
//   - Goal cell, satisfied / unsatisfied: the tuples of the plain cell that hold / do not hold in the row: with the
//     state words x (the derived words d for a derived predicate), a positive literal holds iff its bit is set in x and a
//     negative one iff it is clear, so the tuples are `gpos & x` and `gneg & ~x` (satisfied), `gpos & ~x` and `gneg & x`
//     (unsatisfied), plus the constant literals that hold / do not hold.
//   - Goal cell of an added or a kept part: the tuples of the satisfied (unsatisfied) cell whose literal held before,
//     in the row's previous state (RowInput::previous), not as it does now (added) or as it does now (kept). The truth
//     of a constant literal never changes.
//     The tuples of a goal cell of any variant start with the nodes of their literals when every literal it can list
//     has one (see the goal entities below);
// The goal of a graph is its instance's goal (masks over the instance's fluent and derived slots, and the constant
// part: the literals of static predicates and of atoms without a slot, whose truth is fixed) or, when the row brings its
// own masks (RowInput::goal_pos), those masks and the row's own constant literals (RowInput::goal_constants, none by
// default). A constant part is a sorted list of constant literals (ConstantRows); a goal cell takes the run of the
// literals of its predicate and sign (the cell's `c` is its predicate), and its truth, which no state changes, comes from
// the instance's static tuples (literal_holds). An instance has two lists of cells for the two cases (cell_list): the
// goal cells of the instance's goal are only those that can hold a tuple, each narrowed to the slots between the first
// and the last literal of its mask, and the goal cells of row goals are those of every predicate that has slots, over
// the predicate's whole slot range. A row with constant literals takes the same lists with the goal cells of the
// predicates without slots added (the fixed lists).
//   - Subgoal cells (goal relations of a level above 0) have the cells of the goal's three variants, with the layer's
//     masks in place of the goal's: layer l of the row's subgoals (RowInput::layers) fills level l + 1, with
//     repeated_literals deciding the placement of literals listed at several levels. Their constant part is the row's
//     constant subgoal literals of layer l (RowLayers::constants); placement compares them with the constant literals
//     of the other levels, the goal's included;
//   - History cell `[+]p[hist]` / `[-]p[hist]`: for each used step of the row's history in order (the newest steps,
//     oldest first), the step's positive (negative) literals of the cell's predicate in ascending slot order; a tuple
//     is [history target]? + [history step] + [predicate]? + objects. With history targets each tuple has its own
//     target entity.
//   - History action cell `drive[hist]`: for each used step in order whose action (HistoryRows::action_schema) is of
//     one of the cell's schemas, the tuple [history target]? + [history step] + the action's objects (the auxiliary
//     entity for a schema without parameters, unless nullary tuples have no auxiliary slot);
//   - History order cell `_hist_next_`: the tuple [step j] + [step j + 1] for each pair of consecutive used steps.
//   - Numeric cell: one tuple per numeric slot [a, b) of the instance, in slot order (the slots of one function are
//     consecutive and ascend in the objects of their function terms): the objects of the function term (the auxiliary
//     entity for a nullary function, or no argument without the auxiliary slot). The cell has the same tuples in every
//     graph of the instance, so its count is a constant; the value of each tuple is read from the numeric words of the
//     row (RowInput::numeric);
//   - Action cell: one tuple (action entity, objects...), or (objects...) when actions have no nodes, per distinct
//     ground action of the cell's action relation in the graph's expansion rows (RowInput::actions), in lexicographic
//     order of the objects. A relation is the one of several action schemas when the front end split an action over a
//     disjunction: their rows are merged, and a ground action that more than one schema produces is a single tuple. A
//     graph without expansion rows has no action tuple.
// Every predicate relation (state, goal, goal derivation) of a context with predicate virtual nodes has one more slot,
// after its leading slots and before its arguments: the virtual entity of the relation's predicate.
// Entities of a graph, in this order (local index; ids written to the arrays are batch-global: the graph's entity base
// plus the local index). Every `entity_ref` is graph-local or intrinsic to the catalog, so it is the same in both
// layouts and in every slice of a batch:
//   - the instance's objects (local index = object id); `entity_ref` is the object id;
//   - one auxiliary entity (local index num_objects) iff some nullary tuple exists and nullary tuples have the auxiliary
//     slot; `entity_ref` is -1;
//   - one goal entity per goal literal of the classes that have nodes (all, or those of the parts with nodes), in
//     the order of the plain goal relations' names and then of the literals' objects. Node cells list them, one per
//     predicate and sign, whether or not the encoding has the plain relations. `entity_ref` is the literal's key
//     (literal_key), and for a constant literal -2 minus its row among the constant literals of its graph and level.
//     The role, and the group of a target, can depend on whether the literal holds and, with a previous state, on
//     whether it held there;
//   - one subgoal entity per literal of the subgoal levels, made like the goal entities;
//   - in the form GoalMode::PlainNode the goal and subgoal entities come from the tuples of the plain cells instead:
//     one per tuple, in relation order; `entity_ref` is the index of the tuple among the graph's tuples in graph-major
//     order (the tuples of the graph's cells in relation order, the cell's first tuple at the sum of the counts of the
//     cells before it);
//   - one action entity per tuple of an action cell, in fill order (relation, then tuple); its `entity_ref` is the
//     canonical successor index of the graph's first expansion row that has the ground action: the row's
//     ActionRows::index entry when the rows carry one, else the row counted from the graph's first row;
//   - one history entity per used step, in step order; its `entity_ref` is the step's index among the row's valid
//     steps (so the input step of the entity is history[g][entity_ref]);
//   - one history-target entity per tuple of a history cell (of literals or of actions) with history nodes, in relation
//     and tuple order, referring to its tuple as the entities of PlainNode cells do;
//   - one virtual entity per predicate that has a tuple in the graph, in the order of the predicates' names; its
//     `entity_ref` is the predicate's key (the id of its plain state relation, else of its first relation). Predicates
//     without a tuple have no entity, so the entities of a graph depend on its own tuples only.
//
// The rules exist once, in per-cell and per-entity functions: cell_count and accumulate_cell / finish_totals (sizes),
// fill_entities and fill_cell (contents). count_graph and fill_graph are loops over them, and a kernel that spreads a
// graph over several threads calls the same functions. A cell's count is per cell: an instance's cells are sorted by
// relation id, at most one per relation, and per-cell counts are indexed by the cell, not by the relation.
//
// Goal nodes. The goal cells whose tuples start with the nodes of one node cell are a run: the plain relation and
// those of the parts of one predicate, sign and level, as far as the encoding has them. The numbers of the nodes
// and of the targets among them follow from the counts of the run's cells (goal_targets; a part that has targets and no
// relation is counted for itself, part_cell). A fill writes a run at once, in one pass over its literals: each node
// with its reference and target entry, and its tuple in the plain relation and in those of its parts. The runs are
// written after the graph's other cells (fill_goal_runs).
//
// The functions take what the rows of a batch bring as the template argument `Rows`, bits of RowParts, so that the
// handling of what they do not bring is compiled out. Without k_row_layers the rows have neither subgoal layers nor
// history steps (RowInput::layers null); the results are those with it. Without k_row_previous the context has no added
// or kept part of the goals (ContextView::previous false) and the rows no previous state; its functions with it need
// the goal nodes too (Nodes). The template argument `Nodes` (default true) false is in the same way for a context
// without node cells (ContextView::goal_nodes false).
//
// Layouts. The cell (g, r) of G graphs and R relations is segment g * R + r in the graph-major layout and r * G + g in
// the relation-major one (cell_segment). Graph-major positions are a prefix over the graph's own cells and need nothing
// but the graph's base (fill_graph). Relation-major positions come from an exclusive scan over all G * R segments in
// segment order (the cells' counts, as count_graph reports them), written to relation_offsets and relation_arg_offsets
// before the fill; fill_graph_relation_major reads its cells' positions from the two arrays. A kernel that does not
// keep those arrays gives fill_graph_positioned a position policy instead (args(segment, relation) and count(segment)).
//
// Lane groups. A graph can be served by a group of lanes (threads of one warp, or a single thread) that split its cells
// and its entities between them: the group forms (count_graph_group_into, fill_graph_group,
// fill_graph_positioned_group) take an object with the lane's rank and size, a sum, a bit-or and an exclusive scan over
// the group, and a barrier. They compute the same sizes and write the same bytes as the plain forms, for any group
// size; SoloGroup is the group of one lane.

#include <bit>
#include <cassert>

#include "mymyr/core/types.hpp"
#include "mymyr/encoding/layers.hpp"
#include "mymyr/encoding/literal_key.hpp"
#include "mymyr/encoding/repeated_literals.hpp"

#if defined(__CUDACC__)
#define MYMYR_NOINLINE __host__ __device__ __noinline__
#define MYMYR_HD_COLD MYMYR_HD
#else
#define MYMYR_NOINLINE __attribute__((noinline))
// the rarely taken paths of the host loops stay out of line so that the loops stay small; the device inlines them
#define MYMYR_HD_COLD __attribute__((noinline))
#endif

namespace mymyr::encoding::detail
{
/// The role bytes of the entities a graph has (EntityRole in schema.hpp).
inline constexpr u8 k_role_object = 0;
inline constexpr u8 k_role_predicate_virtual = 1;
inline constexpr u8 k_role_subgoal = 3;
inline constexpr u8 k_role_action = 4;
inline constexpr u8 k_role_history = 5;
inline constexpr u8 k_role_history_target = 6;
inline constexpr u8 k_role_auxiliary = 8;

/// The virtual rank of a predicate the graph does not use.
inline constexpr u32 k_no_virtual = 0xFFFFFFFFu;

/// What the rows of a batch bring, besides a state and a goal, for the functions that are compiled for it.
enum RowParts : u32
{
    k_row_layers = 1,    // subgoal layers or history steps
    k_row_previous = 2,  // a previous state each, for the added and kept parts of the goals
    k_row_links = 4,     // a relation definition whose rows refer to each other (row_links.hpp)
};
MYMYR_HD constexpr bool has_layers(u32 rows) { return (rows & k_row_layers) != 0; }
MYMYR_HD constexpr bool has_previous(u32 rows) { return (rows & k_row_previous) != 0; }
MYMYR_HD constexpr bool has_links(u32 rows) { return (rows & k_row_links) != 0; }

/// What a cell's tuples come from. The values are stable within a build: the device copy of a context uses them.
enum class CellOp : u32
{
    Fluent = 0,
    Derived = 1,
    Static = 2,
    Action = 3,         // the ground actions of the schemas a..b of ContextView::action_schemas
    Numeric = 5,        // the numeric slots a..b of the instance
    HistoryAction = 6,  // the actions of the history steps of the schemas a..b of ContextView::action_schemas
    HistoryOrder = 7,   // the pairs of consecutive history steps
};

/// The variants of a goal cell: the plain goal literals (for PlainNode each tuple makes a goal entity, its first entry)
/// and the literals that hold / do not hold in the row.
enum class GoalMode : u32
{
    Plain = 0,
    PlainNode = 1,
    Satisfied = 2,
    Unsatisfied = 3,
};

/// Sets of goal literals by whether they hold and whether that is as in the previous state, a bit per class (the
/// GoalClasses of options.hpp): bit 2 * holds + changed.
inline constexpr u32 k_all_classes = 15;
inline constexpr u32 k_holding_classes = 12;
MYMYR_HD constexpr u32 goal_class(bool holds, bool changed) { return (holds ? 2u : 0u) + (changed ? 1u : 0u); }

/// Goal cells have an op of at least k_goal_op_base: the base, plus 16 per goal level (0: the goal, 1 to 3: the subgoal
/// layers), plus 8 for a derived predicate (else a fluent or static one), plus 4 for the negative literals, plus the
/// GoalMode. The bits from k_goal_class_shift on hold the classes of a cell (or node cell) that lists others than the
/// literals its mode takes (zero for all other cells): it lists those of its mode that are in one of the classes.
inline constexpr u32 k_goal_op_base = 16;

MYMYR_HD constexpr u32 goal_op(bool derived, bool negative, GoalMode mode, u32 level = 0)
{
    return k_goal_op_base + (level << 4) + (derived ? 8u : 0u) + (negative ? 4u : 0u) + static_cast<u32>(mode);
}
MYMYR_HD constexpr bool is_goal_op(u32 op) { return op >= k_goal_op_base; }
MYMYR_HD constexpr bool goal_op_derived(u32 op) { return ((op - k_goal_op_base) & 8u) != 0; }
MYMYR_HD constexpr bool goal_op_negative(u32 op) { return ((op - k_goal_op_base) & 4u) != 0; }
MYMYR_HD constexpr GoalMode goal_op_mode(u32 op) { return static_cast<GoalMode>((op - k_goal_op_base) & 3u); }
MYMYR_HD constexpr u32 goal_op_level(u32 op) { return ((op - k_goal_op_base) >> 4) & 3u; }

/// Where the class bits of a goal op start.
inline constexpr u32 k_goal_class_shift = 16;
MYMYR_HD constexpr u32 goal_op_classes(u32 op) { return (op >> k_goal_class_shift) & 15u; }

/// The goal op of the literals of `classes` (a nonempty set) in a context with added or kept parts.
MYMYR_HD constexpr u32 goal_op_of(bool derived, bool negative, u32 classes, u32 level)
{
    const GoalMode mode = (classes & ~k_holding_classes) == 0  ? GoalMode::Satisfied
                          : (classes & k_holding_classes) == 0 ? GoalMode::Unsatisfied
                                                               : GoalMode::Plain;
    const bool whole = classes == k_all_classes || classes == k_holding_classes ||
                       classes == (k_all_classes & ~k_holding_classes);
    return goal_op(derived, negative, mode, level) | (whole ? 0u : classes << k_goal_class_shift);
}

/// The classes of the literals that a goal cell or node cell lists.
MYMYR_HD constexpr u32 listed_classes(u32 op)
{
    const GoalMode mode = goal_op_mode(op);
    return goal_op_classes(op) != 0        ? goal_op_classes(op)
           : mode == GoalMode::Satisfied   ? k_holding_classes
           : mode == GoalMode::Unsatisfied ? k_all_classes & ~k_holding_classes
                                           : k_all_classes;
}

/// History cells have an op in [k_history_op_base, k_goal_op_base): the base, plus 1 for a derived predicate, plus 2
/// for the negative literals.
inline constexpr u32 k_history_op_base = 8;

MYMYR_HD constexpr u32 history_op(bool derived, bool negative)
{
    return k_history_op_base + (derived ? 1u : 0u) + (negative ? 2u : 0u);
}
MYMYR_HD constexpr bool is_history_op(u32 op) { return op >= k_history_op_base && op < k_goal_op_base; }
MYMYR_HD constexpr bool history_op_derived(u32 op) { return ((op - k_history_op_base) & 1u) != 0; }
MYMYR_HD constexpr bool history_op_negative(u32 op) { return ((op - k_history_op_base) & 2u) != 0; }
MYMYR_HD constexpr bool is_action_op(u32 op) { return op == static_cast<u32>(CellOp::Action); }
MYMYR_HD constexpr bool is_numeric_op(u32 op) { return op == static_cast<u32>(CellOp::Numeric); }
MYMYR_HD constexpr bool is_history_action_op(u32 op) { return op == static_cast<u32>(CellOp::HistoryAction); }
MYMYR_HD constexpr bool is_history_order_op(u32 op) { return op == static_cast<u32>(CellOp::HistoryOrder); }
/// Whether the cell is one of the history steps: of literals, of actions or of their order.
MYMYR_HD constexpr bool is_history_cell_op(u32 op)
{
    return is_history_op(op) || is_history_action_op(op) || is_history_order_op(op);
}

/// Cell::node of an action cell, a history cell (of literals or of actions) or a GoalMode::PlainNode cell: each tuple
/// makes a node of its own, its first entry, and the node is also a target.
inline constexpr u32 k_own_node = 1;
inline constexpr u32 k_own_target = 2;

/// One relation of one instance that can have tuples, or the goal nodes of one predicate and sign (a node cell). An
/// instance's cells are sorted by relation id.
struct Cell
{
    u32 relation;       // relation id; a node cell: node_codes
    u32 op;             // CellOp
    u32 a, b;           // Fluent / Derived: the slot range [a, b); Static: the rows [a, b) of the instance's static tuples;
                        // a goal cell: the slots of its predicate's atoms that the goal masks can set (empty for a
                        // static predicate);
                        // an action cell or a history action cell: the entries [a, b) of the context's action schema
                        // list;
                        // a numeric cell: the instance's numeric slots [a, b)
    u16 arity;          // encoded arity: the logical arity, or 1 for a nullary predicate, plus the slots of the other
                        // roles
    u16 logical_arity;  // the predicate's arity
    u32 node = 0;       // what the tuples start with. An action cell, a history cell, a PlainNode cell: 0, k_own_node
                        // or k_own_target. Any other goal cell: 0, or the node cell that lists its literals (NodeLink);
                        // a node cell: 1 + its index among those of its list
    u32 c = 0, d = 0;   // a goal cell of level 0 in a list of the instance's goal: rows [c, d) of the instance's
                        // goal_constants, those that it lists; a node cell: those of its predicate and sign in the
                        // constant part of the goal (InstanceView::goal_constants); any other goal cell: c is the table
                        // domain predicate of its literals (the key of the row's constant literals), d is 0; a shared
                        // static cell: the rows [c, d) of the instance's static tuples
};
static_assert(sizeof(Cell) == 32);

/// The most slots of a relation: Cell::arity.
inline constexpr u32 k_max_cell_arity = 0xFFFFu;

/// Whether each tuple of a history cell (of literals or of actions) starts with a history node of its own.
MYMYR_HD constexpr bool history_cell_nodes(const Cell& c)
{
    return (is_history_op(c.op) || is_history_action_op(c.op)) && c.node != 0;
}

/// Whether `c` is a goal cell whose tuples start with the nodes a node cell lists.
MYMYR_HD constexpr bool carries_goal_node(const Cell& c)
{
    return is_goal_op(c.op) && c.node != 0 && goal_op_mode(c.op) != GoalMode::PlainNode;
}

/// Cell::node of a goal cell that carries_goal_node: 1 + the index of the node cell among those of its list, and flags
/// that say what the cell's count adds to the graph's nodes and to the targets among them, so that each node and each
/// target counts once whichever of the run's cells list it.
enum NodeLink : u32
{
    k_node_index = (1u << 24) - 1u,
    k_node_counts = 1u << 24,                // each tuple is a node of the graph
    k_node_targets = 1u << 25,               // each tuple is a target
    k_node_targets_less = 1u << 26,          // each tuple is a target that a cell with k_node_targets counts too many
    k_node_targets_satisfied = 1u << 27,     // the tuples whose literals hold are targets, and no cell lists them alone
    k_node_targets_unsatisfied = 1u << 28,   // the same for those that do not hold
                                             // (either flag, in a context with previous states: the targets of the run
                                             // are the literals of the node cell's target classes, which its cells do
                                             // not add up to)
    k_node_last = 1u << 29,                  // the last cell of the list with this node cell: it ends the run
};

/// Cell::relation of a node cell: the entity role of its unsatisfied and of its satisfied literals and their target
/// groups, one byte each, k_no_code for a class without nodes or targets.
inline constexpr u32 k_no_code = 0xFFu;
MYMYR_HD constexpr u32 node_codes(u32 role_unsatisfied, u32 role_satisfied, u32 group_unsatisfied, u32 group_satisfied)
{
    return role_unsatisfied | (role_satisfied << 8) | (group_unsatisfied << 16) | (group_satisfied << 24);
}
MYMYR_HD constexpr u32 node_role(u32 codes, bool satisfied) { return (codes >> (satisfied ? 8 : 0)) & 0xFFu; }
MYMYR_HD constexpr u32 node_group(u32 codes, bool satisfied) { return (codes >> (satisfied ? 24 : 16)) & 0xFFu; }

/// Cell::relation of a node cell in a context with added or kept parts: per class of the literals four bits for the
/// role of their nodes and, from bit 16 on, four for the group of the targets among them: 0 the undivided goal, k the
/// part with GoalDerivation k, k_no_part for a class without nodes or targets.
inline constexpr u32 k_no_part = 15;
MYMYR_HD constexpr u32 class_role_part(u32 codes, u32 cls) { return (codes >> (4u * cls)) & 15u; }
MYMYR_HD constexpr u32 class_group_part(u32 codes, u32 cls) { return (codes >> (16u + 4u * cls)) & 15u; }
MYMYR_HD constexpr u32 target_classes(u32 codes)
{
    u32 out = 0;
    for (u32 cls = 0; cls < 4u; ++cls)
        out |= class_group_part(codes, cls) != k_no_part ? 1u << cls : 0u;
    return out;
}

/// Whether `c` is a shared static cell: a Static cell whose tuples are in the batch's static block, not in a graph.
MYMYR_HD bool is_shared_static(const Cell& c) { return c.op == static_cast<u32>(CellOp::Static) && c.c != c.d; }

/// What decides the truth of a ground atom in an instance's states (literals.hpp). The values are stable within a build.
enum class LiteralKind : u8
{
    Fluent = 0,
    Derived = 1,
    StaticTrue = 2,
    StaticFalse = 3,
    Unreachable = 4,
    Invalid = 5,
};

/// Columns of one row of ContextView::literal_ranges (u32 [instances, predicates, k_literal_columns]). The slot ranges
/// are the instance's slots, the static rows count from the instance's first row of ContextView::static_args.
enum LiteralColumn : u32
{
    k_literal_fluent_begin,
    k_literal_fluent_end,
    k_literal_derived_begin,
    k_literal_derived_end,
    k_literal_static_begin,
    k_literal_static_end,
    k_literal_arity,
    k_literal_predicate_kind,  // k_literal_fluent_predicate, ...
    k_literal_omitted,         // 1: the encoding has no relation for the predicate, a helper that normalization
                               // introduced and include_derived='domain' leaves out (ContextView::omits_derived)
    k_literal_columns,
};

/// The kind of a predicate in an instance (column k_literal_predicate_kind); `absent` for a domain predicate that the
/// instance does not have.
inline constexpr u32 k_literal_fluent_predicate = 0;
inline constexpr u32 k_literal_derived_predicate = 1;
inline constexpr u32 k_literal_static_predicate = 2;
inline constexpr u32 k_literal_absent_predicate = 3;

/// A resolved literal: its kind and, for Fluent and Derived, its slot (0 otherwise).
struct LiteralSlot
{
    LiteralKind kind;
    u32 slot;
};

/// The first row among the rows [begin, end) of `rows` (`stride` entries each, the first `arity` compared) that is not
/// lexicographically less than `objects`, and whether it equals `objects`.
template<class Objects>
MYMYR_HD bool find_literal_row(const i32* rows, u32 stride, u32 begin, u32 end, const Objects& objects, u32 arity, u32& at)
{
    u32 lo = begin, hi = end;
    while (lo < hi)
    {
        const u32 mid = lo + (hi - lo) / 2;
        const i32* row = rows + static_cast<u64>(mid) * stride;
        bool less = false;
        for (u32 k = 0; k < arity; ++k)
            if (row[k] != objects[k])
            {
                less = row[k] < objects[k];
                break;
            }
        // a row equal in its first `arity` objects is not less
        if (less)
            lo = mid + 1;
        else
            hi = mid;
    }
    at = lo;
    if (lo == end)
        return false;
    const i32* row = rows + static_cast<u64>(lo) * stride;
    for (u32 k = 0; k < arity; ++k)
        if (row[k] != objects[k])
            return false;
    return true;
}

/// Resolves the atom `objects` of the predicate whose row of the literal section is `r`, in an instance of
/// `num_objects` objects whose static tuples, fluent slot rows and derived slot rows start at `static_rows`, `slot_rows`
/// and `derived_rows` (`stride` entries each). `objects` has `width` entries: the predicate's arity in objects, then -1
/// up to `width` (Invalid if the arity exceeds `width`).
template<class Objects>
MYMYR_HD LiteralSlot resolve_literal_row(const u32* r, u64 num_objects, const i32* static_rows, const i32* slot_rows,
                                         const i32* derived_rows, u32 stride, const Objects& objects, u32 width)
{
    const LiteralSlot invalid{LiteralKind::Invalid, 0};
    const u32 arity = r[k_literal_arity], kind = r[k_literal_predicate_kind];
    if (kind == k_literal_absent_predicate || arity > width)
        return invalid;
    for (u32 k = 0; k < width; ++k)
        if (k < arity ? (objects[k] < 0 || static_cast<u64>(objects[k]) >= num_objects) : objects[k] != -1)
            return invalid;
    u32 at = 0;
    if (kind == k_literal_static_predicate)
    {
        const bool found =
            find_literal_row(static_rows, stride, r[k_literal_static_begin], r[k_literal_static_end], objects, arity, at);
        return {found ? LiteralKind::StaticTrue : LiteralKind::StaticFalse, 0};
    }
    const bool derived = kind == k_literal_derived_predicate;
    const u32 begin = r[derived ? k_literal_derived_begin : k_literal_fluent_begin];
    const u32 end = r[derived ? k_literal_derived_end : k_literal_fluent_end];
    if (!find_literal_row(derived ? derived_rows : slot_rows, stride, begin, end, objects, arity, at))
        return {LiteralKind::Unreachable, 0};
    return {derived ? LiteralKind::Derived : LiteralKind::Fluent, at};
}

/// Whether a literal of fixed truth (StaticTrue, StaticFalse, Unreachable) holds with sign `positive`.
MYMYR_HD bool fixed_literal_holds(LiteralKind kind, bool positive)
{
    return (kind == LiteralKind::StaticTrue) == positive;
}

/// The columns of a constant literal, a row of i32: its layer (0 in a goal; in subgoal layers the layer, which fills
/// level layer + 1), its table domain predicate, 1 for a negative literal (else 0), and the instance-local ids of the
/// predicate's objects, -1 padded to the row's width.
inline constexpr u32 k_constant_layer = 0;
inline constexpr u32 k_constant_predicate = 1;
inline constexpr u32 k_constant_negative = 2;
inline constexpr u32 k_constant_objects = 3;

/// A sorted list of constant literals: `count` rows of `width` i32 (at least k_constant_objects), strictly ascending
/// in lexicographic order, so that the literals of one layer, predicate and sign form a run in the order of their
/// objects.
struct ConstantRows
{
    const i32* rows = nullptr;
    u32 count = 0;
    u32 width = 0;

    [[nodiscard]] MYMYR_HD const i32* row(u32 k) const { return rows + static_cast<u64>(k) * width; }
};

/// Columns of the context's per-instance table `inst` (u64 [instances, k_instance_columns]). A column with the number
/// of cells of a list holds it in its low 32 bits, and in its high 32 bits the number of the list's node cells, which
/// follow the cells in `cells`.
enum InstanceColumn : u32
{
    k_num_objects,
    k_words,                // atom words of the instance's states
    k_fluent_slots,         // atom slots: the state bits at or beyond it must be clear
    k_derived_words,
    k_derived_slots,
    k_num_cells,            // the cells of a graph with the instance's goal
    k_cell_offset,          // first row of those cells in `cells`
    k_num_row_cells,        // the cells of a graph with goals of its own
    k_row_cell_offset,      // first row of those cells in `cells`
    k_num_plain_cells,      // the same two lists without the action cells (for a graph without expansion rows)
    k_plain_cell_offset,
    k_num_plain_row_cells,
    k_plain_row_cell_offset,
    k_slot_args_offset,     // first row of the instance's fluent slots in `slot_args`
    k_derived_args_offset,  // the same for derived slots in `derived_args`
    k_static_args_offset,   // the same for static tuples in `static_args`
    k_encoding_fingerprint, // Task::encoding_fingerprint(): states of equal tasks and equal fingerprints decode alike
    k_goal_offset,          // first word of the instance's goal masks in `goal_words`
    k_goal_constants_offset,  // first row of the instance's rows in `goal_constants`
    k_goal_constant_count,    // the instance's constant goal literals (its first rows there)
    k_goal_complete,        // 1 iff the instance's goal masks and constant part hold its whole goal
    k_needs_derived,        // which derived words its graphs read (k_needs_* bits)
    k_ext_lists,            // 12 pairs (cells, first row in `cells`): the lists of a graph with subgoal layers, history
                            // steps, or both, for each of the four lists above (see cell_list)
    k_fixed_lists = k_ext_lists + 24,  // 16 pairs: the fixed lists, the 16 lists above with the goal cells of the
                                       // predicates without slots, for rows with constant literals (see cell_list)
    k_numeric_args_offset = k_fixed_lists + 32,  // first row of the instance's numeric slots in `numeric_args`
    k_numeric_tuples,                          // the numeric slots of the instance: the tuples of its numeric cells
    k_instance_columns,
};

/// The bits of the column k_needs_derived: the instance's state cells list derived atoms, the literals of the instance's
/// own goal include derived ones that a satisfied or unsatisfied relation lists, and a goal of the row over derived
/// slots (RowInput::goal_derived_pos) is listed by those relations. The last bit: a relation, node set or target group
/// of a definition reads the derived atoms of the previous state.
inline constexpr u32 k_needs_state_derived = 1u;
inline constexpr u32 k_needs_goal_derived = 2u;
inline constexpr u32 k_needs_row_goal_derived = 4u;
inline constexpr u32 k_needs_previous_derived = 8u;

/// The arrays of an EncodingContext (the host block or a copy of it).
struct ContextView
{
    const u64* inst;  // [num_instances, k_instance_columns]
    u32 num_instances;
    const Cell* cells;
    const i32* slot_args;     // [fluent slots of all instances, max_arity]: instance-local object ids, -1 padding
    const i32* derived_args;  // [derived slots of all instances, max_arity]
    const i32* static_args;   // [static tuples of all instances, max_arity]
    u32 max_arity;            // at least 1
    u32 num_relations;
    const u64* goal_words = nullptr;  // per instance: positive and negative goal masks over the fluent slots (`words` words
                                      // each), then over the derived slots (`derived_words` words each)
    const i32* goal_constants = nullptr;  // [constant goal literals of all instances, k_constant_objects + max_arity]:
                                          // each instance's constant part, a ConstantRows of layer 0, followed by
                                          // the rows its goal cells list (InstanceView::goal_constants)
    const u32* action_schemas = nullptr;  // the schemas of every action relation, then of every history action relation,
                                          // ascending per relation: the entries of an action or history action cell
    const u32* schema_arity = nullptr;    // [num_schemas] the objects of each action schema's ground actions
    u32 num_schemas = 0;
    // Predicate virtual nodes (null: the context has none): the virtual index of each relation's predicate, or
    // k_no_virtual for a relation without a predicate, and the key relation of each virtual index. Virtual indices
    // ascend with the names of their predicates.
    const u32* relation_virtual = nullptr;  // [num_relations]
    const u32* virtual_relation = nullptr;  // [num_virtual]
    u32 num_virtual = 0;
    const u32* relation_arity = nullptr;  // [num_relations] the encoded arity of each relation
    const u32* static_relations = nullptr;  // [num_static] the relations of the static lane, ascending
    u32 num_static = 0;
    const i32* numeric_args = nullptr;  // [numeric slots of all instances, max_arity]: the objects of each numeric slot's
                                        // function term, -1 padded
    RepeatedLiterals repeated_literals = k_default_repeated_literals;
    // Whether the tuples of nullary predicates and functions are over the graph's auxiliary entity; without it they have
    // no argument and no graph has an auxiliary entity.
    bool nullary_auxiliary = true;
    u32 numeric_storage = 0;            // how the rows store numeric values: k_numeric_storage_f64 or _i32
    // Literal resolution (literals.hpp): per instance and table domain predicate, its arity, its kind and the ranges
    // of its fluent slots, derived slots and static tuples (null: a view without the section).
    const u32* literal_ranges = nullptr;  // [num_instances, num_predicates, k_literal_columns]
    u32 num_predicates = 0;               // the table's domain predicates
    // Whether a predicate has k_literal_omitted set: the masks of a row's goal, subgoal layers and history steps must
    // then leave the derived slots of those predicates clear (has_omitted_bits).
    bool omits_derived = false;
    // Whether the lists have node cells: goal and subgoal literals have nodes that the goal relations carry.
    bool goal_nodes = false;
    // The kinds of nodes that are no targets: bit 1u << k for the target group code k of a kind.
    u32 untargeted = 0;
    // Whether goal cells or node cells list an added or a kept part: every row brings its previous state.
    bool previous = false;
};

/// One instance of a context, resolved to pointers and counts.
struct InstanceView
{
    u32 num_objects, words, fluent_slots, derived_words, derived_slots;
    // The cells of a graph, sorted by relation: with the instance's goal or with goals of its own (row_cells), and with
    // the action cells (a graph that has expansion rows) or without (plain_cells, plain_row_cells).
    u32 num_cells, num_row_cells, num_plain_cells, num_plain_row_cells;
    const Cell *cells, *row_cells, *plain_cells, *plain_row_cells;
    const Cell* cell_base;   // the context's cells: the rows of the extended lists are relative to it
    const u64* lazy_columns;  // the instance's columns from k_ext_lists on (the extended lists, the numeric slots):
                              // not resolved here, read through lazy_column where needed
    const i32* slot_args;
    const i32* derived_args;
    const i32* static_args;
    u32 max_arity, num_relations;
    const u64* goal_pos;          // the instance's goal: masks over the fluent slots
    const u64* goal_neg;
    const u64* goal_derived_pos;  // and over the derived slots
    const u64* goal_derived_neg;
    ConstantRows goal_constants;  // the constant part of the instance's goal; past its `count` rows follow, for each
                                  // goal cell of level 0 of the instance's lists, the literals its variant lists
                                  // (in the order of their objects; the cell's rows [c, d))
    u32 goal_complete;
    u32 needs_derived;
    const u32* action_schemas;
    const u32* schema_arity;
    u32 num_schemas;
    const u32* relation_virtual;
    const u32* virtual_relation;
    u32 num_virtual;
    const i32* numeric_args;  // the context's numeric slot rows, max_arity entries each; the instance's start at
                              // numeric_arg_row(*this)
    u32 numeric_storage;
    RepeatedLiterals repeated_literals = k_default_repeated_literals;
    bool nullary_auxiliary = true;  // ContextView::nullary_auxiliary
    const u32* literal_ranges = nullptr;  // the instance's rows of ContextView::literal_ranges (null: none)
    u32 num_predicates = 0;
    bool omits_derived = false;  // ContextView::omits_derived
    u32 untargeted = 0;          // ContextView::untargeted
};

/// Column `k` of the instance, one of the columns from k_ext_lists to k_instance_columns.
MYMYR_HD u64 lazy_column(const InstanceView& v, u32 k) { return v.lazy_columns[k - k_ext_lists]; }

/// The first row of the instance's numeric slots in InstanceView::numeric_args. Read from the instance's columns when
/// needed: the graphs of an instance without numeric cells never use it.
MYMYR_HD u64 numeric_arg_row(const InstanceView& v) { return lazy_column(v, k_numeric_args_offset); }

/// The numeric slots of the instance: the tuples of its numeric cells.
MYMYR_HD u32 numeric_slot_count(const InstanceView& v) { return static_cast<u32>(lazy_column(v, k_numeric_tuples)); }

MYMYR_HD InstanceView instance_view(const ContextView& c, u32 instance)
{
    const u64* row = c.inst + static_cast<u64>(instance) * k_instance_columns;
    InstanceView v;
    v.num_objects = static_cast<u32>(row[k_num_objects]);
    v.words = static_cast<u32>(row[k_words]);
    v.fluent_slots = static_cast<u32>(row[k_fluent_slots]);
    v.derived_words = static_cast<u32>(row[k_derived_words]);
    v.derived_slots = static_cast<u32>(row[k_derived_slots]);
    v.num_cells = static_cast<u32>(row[k_num_cells]);
    v.num_row_cells = static_cast<u32>(row[k_num_row_cells]);
    v.num_plain_cells = static_cast<u32>(row[k_num_plain_cells]);
    v.num_plain_row_cells = static_cast<u32>(row[k_num_plain_row_cells]);
    v.cells = c.cells + row[k_cell_offset];
    v.row_cells = c.cells + row[k_row_cell_offset];
    v.plain_cells = c.cells + row[k_plain_cell_offset];
    v.plain_row_cells = c.cells + row[k_plain_row_cell_offset];
    v.cell_base = c.cells;
    v.lazy_columns = row + k_ext_lists;
    v.slot_args = c.slot_args + row[k_slot_args_offset] * c.max_arity;
    v.derived_args = c.derived_args + row[k_derived_args_offset] * c.max_arity;
    v.static_args = c.static_args + row[k_static_args_offset] * c.max_arity;
    v.max_arity = c.max_arity;
    v.num_relations = c.num_relations;
    const u64* goals = c.goal_words + row[k_goal_offset];
    v.goal_pos = goals;
    v.goal_neg = goals + v.words;
    v.goal_derived_pos = goals + 2u * v.words;
    v.goal_derived_neg = goals + 2u * v.words + v.derived_words;
    v.goal_constants = {c.goal_constants + row[k_goal_constants_offset] * (k_constant_objects + c.max_arity),
                        static_cast<u32>(row[k_goal_constant_count]), k_constant_objects + c.max_arity};
    v.goal_complete = static_cast<u32>(row[k_goal_complete]);
    v.needs_derived = static_cast<u32>(row[k_needs_derived]);
    v.action_schemas = c.action_schemas;
    v.schema_arity = c.schema_arity;
    v.num_schemas = c.num_schemas;
    v.relation_virtual = c.relation_virtual;
    v.virtual_relation = c.virtual_relation;
    v.num_virtual = c.num_virtual;
    v.numeric_args = c.numeric_args;
    v.numeric_storage = c.numeric_storage;
    v.repeated_literals = c.repeated_literals;
    v.nullary_auxiliary = c.nullary_auxiliary;
    if (c.literal_ranges)
        v.literal_ranges = c.literal_ranges + static_cast<u64>(instance) * c.num_predicates * k_literal_columns;
    v.num_predicates = c.num_predicates;
    v.omits_derived = c.omits_derived && c.literal_ranges;
    v.untargeted = c.untargeted;
    return v;
}

/// Whether the graphs of the instance read the derived atoms of the state: it has a derived state cell, or a derived
/// literal in its own goal that a satisfied or unsatisfied goal relation lists. With the goals of the rows (`row_goals`)
/// the instance's own goal does not count, and only a goal over derived slots (`row_derived_goals`) reads them, in the
/// satisfied and unsatisfied relations of the instance's derived predicates. Subgoal layers over derived slots
/// (`layer_derived_goals`) read them in the same relations of the subgoal levels.
MYMYR_HD bool reads_derived(const InstanceView& v, bool row_goals, bool row_derived_goals,
                            bool layer_derived_goals = false)
{
    const u32 flags = v.needs_derived;
    return (flags & k_needs_state_derived) != 0 ||
           (row_goals ? (row_derived_goals && (flags & k_needs_row_goal_derived) != 0)
                      : (flags & k_needs_goal_derived) != 0) ||
           (layer_derived_goals && (flags & k_needs_row_goal_derived) != 0);
}

/// Whether the graphs of an instance of a context with previous states read the derived atoms of those: they classify
/// derived literals of the goals, or a definition reads them.
MYMYR_HD bool reads_previous_derived(const InstanceView& v, bool row_goals, bool row_derived_goals,
                                     bool layer_derived_goals)
{
    const u32 flags = v.needs_derived;
    return (flags & k_needs_previous_derived) != 0 ||
           (row_goals ? (row_derived_goals && (flags & k_needs_row_goal_derived) != 0)
                      : (flags & k_needs_goal_derived) != 0) ||
           (layer_derived_goals && (flags & k_needs_row_goal_derived) != 0);
}

/// Whether a row can be read for its instance. Width checks happen before any state or goal word is read.
enum class RowValidity : u8 { Valid, BadTask, NarrowState, NarrowGoal };

MYMYR_HD RowValidity row_validity(const InstanceView& v, u32 state_words, bool row_goals, u32 goal_words,
                                  bool derived_goals, u32 goal_derived_words)
{
    if (state_words < v.words)
        return RowValidity::NarrowState;
    if ((row_goals && goal_words < v.words) || (derived_goals && goal_derived_words < v.derived_words))
        return RowValidity::NarrowGoal;
    return RowValidity::Valid;
}

MYMYR_HD RowValidity row_validity(const ContextView& context, i32 instance, u32 state_words, bool row_goals,
                                  u32 goal_words, bool derived_goals, u32 goal_derived_words)
{
    if (instance < 0 || static_cast<u32>(instance) >= context.num_instances)
        return RowValidity::BadTask;
    return row_validity(instance_view(context, static_cast<u32>(instance)), state_words, row_goals, goal_words,
                        derived_goals, goal_derived_words);
}

/// Conservative work of one instance without expansion rows, including either instance or row goals: its words, its
/// cells, a bound of the arguments of its cells other than goal cells (whose tuples one lane writes), and the arguments
/// of its static cells that every graph writes.
struct GraphWidth
{
    u64 words = 0, cells = 0, args = 0, static_args = 0;
};
MYMYR_HD GraphWidth graph_width(const InstanceView& v)
{
    GraphWidth out;
    out.words = v.words > v.derived_words ? v.words : v.derived_words;
    out.cells = v.num_plain_cells > v.num_plain_row_cells ? v.num_plain_cells : v.num_plain_row_cells;
    for (u32 own = 0; own < 2; ++own)
    {
        const Cell* cells = own ? v.plain_row_cells : v.plain_cells;
        const u32 count = own ? v.num_plain_row_cells : v.num_plain_cells;
        u64 args = 0;
        for (u32 i = 0; i < count; ++i)
        {
            const Cell& c = cells[i];
            if (!is_goal_op(c.op))
                args += u64{c.b - c.a} * c.arity;
            if (own == 0 && c.op == static_cast<u32>(CellOp::Static) && !is_shared_static(c))
                out.static_args += u64{c.b - c.a} * c.arity;
        }
        out.args = args > out.args ? args : out.args;
    }
    return out;
}

/// The expansion rows of one graph's state: the labels of its successors, in canonical order (by schema, then
/// lexicographically by binding). `schema`, `binding` (rows of `label_width` objects, -1 past the schema's arity) and
/// `parent` (the batch index of the expanded state; null: not checked) point at the state's first row, and `state` is
/// the graph's index in the batch. `index` (null: none) is the position of each row in the state's full canonical
/// successor order, for rows that are a subsequence of it (a no-op-dropping expansion's): strictly ascending from 0 or
/// more. A graph with rows (count > 0) also has two scratch arrays of the caller's: `starts` (v.num_schemas + 1 words),
/// which count_graph fills with the first row of each schema and fill_graph reads, so it must survive between the two
/// for the graph; and `cursors` (v.num_schemas words), the cursors of the merge of the runs of an action relation, which
/// only the call that uses them needs.
struct ActionRows
{
    const i32* schema = nullptr;
    const i32* binding = nullptr;
    const i32* parent = nullptr;
    u32 label_width = 0;
    u32 count = 0;
    u64 state = 0;
    u32* starts = nullptr;
    u32* cursors = nullptr;
    const i32* index = nullptr;
};

/// Masks in layers, for one row: `layers` masks of `words` words each, one after the other (layer l starts at
/// `pos + l * words`), and the same over the derived slots (`derived_words` each; null: none). The subgoals of a row
/// are layers, and its history steps are, oldest first.
struct MaskLayers
{
    const u64* pos = nullptr;
    const u64* neg = nullptr;
    const u64* derived_pos = nullptr;
    const u64* derived_neg = nullptr;
    u32 layers = 0;
    u32 words = 0;
    u32 derived_words = 0;
};

/// The history steps a row uses: `masks.layers` of them, the newest of its valid steps (`first` is the index of the
/// first used one among the valid steps, so that the masks of used step j are those of step first + j), the `dt` of
/// each, and the action of each (`action_schema[j]`, -1 for none, and its objects at `action_binding + j *
/// action_width`; null: no step has an action). The masks are null for steps of actions only.
struct HistoryRows
{
    MaskLayers masks{};
    const i32* dt = nullptr;
    const i32* action_schema = nullptr;
    const i32* action_binding = nullptr;
    u32 first = 0;
    u32 action_width = 0;
};

/// The most subgoal levels of a row (FlatOptions::max_goal_level): the kind of a goal cell of a level holds it in two bits.
inline constexpr u32 k_max_subgoal_levels = 3;
static_assert(goal_op(true, true, GoalMode::Unsatisfied, k_max_subgoal_levels) - k_goal_op_base < 64u,
              "LevelPlanes::present has a bit per goal cell kind");

/// The masks of the subgoal levels of a row (effective_layers): the plain mask of the positive or negative literals over
/// the fluent or derived slots of each level, in `storage` as level_plane_offset lays them out from `fluent` (the words of
/// the masks over the fluent slots), `words` and `derived_words`. A satisfied or unsatisfied cell of a level takes the
/// part of the plain mask that the state satisfies or does not (goal_cell_words). Bit k of `present` is set iff the cell
/// of goal cell kind k (op - k_goal_op_base, a cell of a subgoal level) takes a literal.
struct LevelPlanes
{
    const u64* storage = nullptr;
    u64 present = 0;
    u32 fluent = 0;  // at most eight planes of ceil(fluent_slots / 64) words; fits u32
    u32 words = 0, derived_words = 0;
    u32 goal_plane = 0;  // nonzero: the filtered goal follows this many subgoal planes per sign

    /// The plain mask of the level, sign and slot kind of goal cell kind `kind` (0 to 63), null if the cell takes no
    /// literal.
    [[nodiscard]] MYMYR_HD const u64* plane(u32 kind) const
    {
        if (((present >> kind) & 1u) == 0)
            return nullptr;
        const bool derived_slots = (kind & 8u) != 0;
        const u32 plane = kind < 16u ? goal_plane : (kind >> 4) - 1u;
        const u64 level_sign = u64{plane} * 2u + ((kind >> 2) & 1u);
        return storage + (derived_slots ? fluent : 0u) + level_sign * (derived_slots ? derived_words : words);
    }
};

/// The subgoal layers and history steps of a row; a row without either has no RowLayers. `levels` are the subgoal
/// levels (effective_layers); `subgoals` are the layers as given, which only the checks of the row read; `constants`
/// are the row's constant subgoal literals (none: count 0). A RowLayers is always initialised: one that no row is bound
/// to has no layers and no history steps.
struct RowLayers
{
    MaskLayers subgoals{};
    HistoryRows history{};
    LevelPlanes levels{};
    ConstantRows constants{};
};

/// The constant literals of row g of `in`: its rows before the first one with a negative predicate, the end of its
/// literals, from which on its rows must be all -1. A row with any other entry there keeps all of its rows, so that
/// constant_fault refuses it (ConstantFault::PastEnd).
MYMYR_HD ConstantRows constant_rows(const encoding::ConstantInput& in, u64 g)
{
    if (!in.rows)
        return {nullptr, 0, in.width};
    ConstantRows out{in.rows + g * in.stride, 0, in.width};
    while (out.count < in.capacity && out.row(out.count)[k_constant_predicate] >= 0)
        ++out.count;
    for (u32 k = out.count; k < in.capacity; ++k)
        for (u32 j = 0; j < in.width; ++j)
            if (out.row(k)[j] != -1)
                return {out.rows, in.capacity, in.width};
    return out;
}

/// The subgoal layers and history a call gives its rows, their constant subgoal literals, and how many of a row's newest
/// history steps are encoded (`history_max_steps`; 0: all of them). A call is layered iff it has subgoal layers, history
/// masks or history counts; the rows of a call that is not layered have no RowLayers.
struct LayerSource
{
    encoding::LayerInput subgoals;
    encoding::HistoryInput history;
    u32 history_max_steps = 0;
    encoding::ConstantInput constants{};

    [[nodiscard]] MYMYR_HD bool layered() const
    {
        return subgoals.layers != 0 || history.masks.layers != 0 || history.count != nullptr;
    }
};

/// The valid history steps of row g, and how many of the newest of them are encoded.
MYMYR_HD u32 history_valid(const LayerSource& s, u64 g)
{
    return s.history.count ? static_cast<u32>(s.history.count[g]) : s.history.masks.layers;
}
MYMYR_HD u32 history_used(const LayerSource& s, u64 g)
{
    if (s.history.masks.layers == 0)
        return 0;
    const u32 valid = history_valid(s, g);
    return s.history_max_steps != 0 && valid > s.history_max_steps ? s.history_max_steps : valid;
}

/// Whether the actions of row g's history steps can be encoded for instance `v`: the action of each used step has a
/// schema of the table and, in its binding, objects of the instance up to the schema's arity and -1 past it, and no
/// padding step (past the row's valid steps) has an action. The valid steps that history_max_steps leaves out are not
/// read. The row's history count must lie in [0, H].
MYMYR_HD bool history_actions_valid(const InstanceView& v, const LayerSource& s, u64 g)
{
    const encoding::HistoryInput& h = s.history;
    if (!h.action_schema)
        return true;
    const u32 steps = h.masks.layers, valid = history_valid(s, g), used = history_used(s, g);
    const i32* schema = h.action_schema + g * steps;
    for (u32 k = valid; k < steps; ++k)
        if (schema[k] != -1)
            return false;
    for (u32 k = valid - used; k < valid; ++k)
    {
        const i32 a = schema[k];
        if (a == -1)
            continue;
        if (a < 0 || static_cast<u32>(a) >= v.num_schemas || v.schema_arity[a] > h.action_width)
            return false;
        const u32 arity = v.schema_arity[a];
        const i32* binding = h.action_binding + (g * steps + k) * h.action_width;
        for (u32 j = 0; j < h.action_width; ++j)
            if (j < arity ? (binding[j] < 0 || static_cast<u32>(binding[j]) >= v.num_objects) : binding[j] != -1)
                return false;
    }
    return true;
}

/// Whether the subgoal layers and history steps of row g can be encoded for its instance `v`: its history count lies in
/// [0, H], its layers and steps are at least as wide as the instance (words and derived words), and the actions of its
/// steps are valid (history_actions_valid). The first fault in this order is reported; nothing of the row's layers is
/// read before it is Valid.
enum class LayerValidity : u8 { Valid, BadHistoryCount, NarrowSubgoals, NarrowHistory, BadHistoryAction };

MYMYR_HD LayerValidity layer_validity(const InstanceView& v, const LayerSource& s, u64 g)
{
    const encoding::LayerInput& sub = s.subgoals;
    const encoding::LayerInput& hist = s.history.masks;
    if (s.history.count && (s.history.count[g] < 0 || static_cast<u32>(s.history.count[g]) > hist.layers))
        return LayerValidity::BadHistoryCount;
    if (sub.layers != 0 && (sub.words < v.words || (sub.derived_pos && sub.derived_words < v.derived_words)))
        return LayerValidity::NarrowSubgoals;
    if (history_used(s, g) != 0 && hist.pos &&
        (hist.words < v.words || (hist.derived_pos && hist.derived_words < v.derived_words)))
        return LayerValidity::NarrowHistory;
    if (!history_actions_valid(v, s, g))
        return LayerValidity::BadHistoryAction;
    return LayerValidity::Valid;
}

/// The layers and steps of row g in `layers` (its levels are not computed: bind_levels): the subgoal layers as given and
/// the newest history steps of the row, oldest first, with their dt. Returns false, leaving `layers` untouched, if the
/// row has neither. The row must be Valid (layer_validity).
MYMYR_HD bool bind_layers(const LayerSource& s, u64 g, RowLayers& layers)
{
    const u32 used = history_used(s, g);
    if (s.subgoals.layers == 0 && used == 0)
        return false;
    layers = {};
    if (const encoding::LayerInput& l = s.subgoals; l.layers != 0)
    {
        const u64 at = g * l.stride;
        const u64 derived_at = g * l.derived_stride;
        layers.subgoals = {l.pos + at,
                           l.neg + at,
                           l.derived_pos ? l.derived_pos + derived_at : nullptr,
                           l.derived_neg ? l.derived_neg + derived_at : nullptr,
                           l.layers,
                           l.words,
                           l.derived_words};
        layers.constants = constant_rows(s.constants, g);
    }
    if (used != 0)
    {
        const encoding::LayerInput& l = s.history.masks;
        const u32 first = history_valid(s, g) - used;
        const u64 at = g * l.stride + u64{first} * l.words;
        const u64 derived_at = g * l.derived_stride + u64{first} * l.derived_words;
        layers.history.masks = {l.pos ? l.pos + at : nullptr,
                                l.neg ? l.neg + at : nullptr,
                                l.derived_pos ? l.derived_pos + derived_at : nullptr,
                                l.derived_neg ? l.derived_neg + derived_at : nullptr,
                                used,
                                l.words,
                                l.derived_words};
        layers.history.dt = s.history.dt + g * l.layers + first;
        layers.history.first = first;
        if (s.history.action_schema)
        {
            const u64 step = g * l.layers + first;
            layers.history.action_schema = s.history.action_schema + step;
            layers.history.action_binding = s.history.action_binding + step * s.history.action_width;
            layers.history.action_width = s.history.action_width;
        }
    }
    return true;
}

/// The words a graph's tuples come from. `derived` may be null for an instance without derived cells. `goal_pos` and
/// `goal_neg` (null: the instance's goal) are the row's own goal, masks over the fluent slots that replace the
/// instance's goal and its constant part; `goal_derived_pos` and `goal_derived_neg` are the same over the derived slots
/// (null: no derived goal literal). The goal masks are at least as wide as the instance's words (derived words).
/// `actions` are the graph's expansion rows (none: no action tuples). `layers` (null: none) are the row's subgoal
/// layers and history steps. `goal_constants` are the constant literals of the row's own goal (read only with
/// goal_pos).
struct RowInput
{
    const u64* atoms;
    const u64* derived;
    const u64* goal_pos = nullptr;
    const u64* goal_neg = nullptr;
    const u64* goal_derived_pos = nullptr;
    const u64* goal_derived_neg = nullptr;
    ActionRows actions{};
    const RowLayers* layers = nullptr;
    const u64* numeric = nullptr;  // the row's numeric words (null: none; the values of its numeric tuples are NaN)
    ConstantRows goal_constants{};
    // the row's previous state, as wide as `atoms`, and its derived words (null: not read), in a context with added or
    // kept parts (ContextView::previous)
    const u64* previous = nullptr;
    const u64* previous_derived = nullptr;
};

/// The cells of a graph: those of the instance's goal, or, when the row has goals of its own, those of row goals; the
/// action cells only for a graph that has expansion rows.
struct CellList
{
    const Cell* cells;
    u32 count;
};

MYMYR_HD CellList cell_list(const InstanceView& v, bool row_goals, bool actions)
{
    if (actions)
        return row_goals ? CellList{v.row_cells, v.num_row_cells} : CellList{v.cells, v.num_cells};
    return row_goals ? CellList{v.plain_row_cells, v.num_plain_row_cells}
                     : CellList{v.plain_cells, v.num_plain_cells};
}

/// The same for a graph with subgoal layers and / or history steps: the list also holds their cells. `fixed`: the list
/// for a row with constant literals, which also has the goal cells (of the row goal, of the subgoal levels) of the
/// predicates without slots, where those literals go; it lists the same tuples as the list without them for a row
/// without constant literals.
MYMYR_HD CellList cell_list(const InstanceView& v, bool row_goals, bool actions, bool subgoals, bool history,
                            bool fixed = false)
{
    if (!subgoals && !history && !fixed)
        return cell_list(v, row_goals, actions);
    const u32 extension = (subgoals ? 1u : 0u) | (history ? 2u : 0u);  // 0 to 3
    const u32 base = (row_goals ? 1u : 0u) + (actions ? 0u : 2u);  // the index of the list without layers
    const u64* entry = fixed ? v.lazy_columns + (k_fixed_lists - k_ext_lists) + 2u * (extension * 4u + base)
                             : v.lazy_columns + 2u * ((extension - 1u) * 4u + base);  // its pair of the columns
    return CellList{v.cell_base + entry[1], static_cast<u32>(entry[0])};
}

/// Whether the row has constant literals that its cells must list: of its own goal, or of its subgoal layers.
template<u32 Rows>
MYMYR_HD bool has_row_constants(const RowInput& in)
{
    return (in.goal_pos && in.goal_constants.count != 0) ||
           (has_layers(Rows) && in.layers && in.layers->subgoals.layers != 0 && in.layers->constants.count != 0);
}

template<u32 Rows>
MYMYR_HD CellList cell_list(const InstanceView& v, const RowInput& in)
{
    const bool fixed = has_row_constants<Rows>(in);
    if (has_layers(Rows) && in.layers)
        return cell_list(v, in.goal_pos != nullptr, in.actions.count != 0, in.layers->subgoals.layers != 0,
                         in.layers->history.masks.layers != 0, fixed);
    if (fixed)
        return cell_list(v, in.goal_pos != nullptr, in.actions.count != 0, false, false, true);
    return cell_list(v, in.goal_pos != nullptr, in.actions.count != 0);
}

/// The node cells of the list cell_list(v, row_goals, actions, subgoals, history, fixed): the cells of the goal's
/// literals that have nodes, then those of the subgoal levels' ones, each in the order of the literals' plain relation
/// names.
MYMYR_HD CellList node_cells(const InstanceView& v, bool row_goals, bool actions, bool subgoals, bool history,
                             bool fixed)
{
    const CellList list = cell_list(v, row_goals, actions, subgoals, history, fixed);
    const u32 base = (row_goals ? 1u : 0u) + (actions ? 0u : 2u);
    const u32 extension = (subgoals ? 1u : 0u) | (history ? 2u : 0u);
    const u64* columns = v.lazy_columns - k_ext_lists;  // all columns of the instance
    const u64 count = fixed            ? columns[k_fixed_lists + 2u * (extension * 4u + base)]
                      : extension != 0 ? columns[k_ext_lists + 2u * ((extension - 1u) * 4u + base)]
                                       : columns[k_num_cells + 2u * base];
    return CellList{list.cells + list.count, static_cast<u32>(count >> 32)};
}

/// The node cell of goal cell `c` (carries_goal_node) of `list`: the node cells of a list follow its cells.
MYMYR_HD const Cell& node_cell_of(const CellList& list, const Cell& c)
{
    return list.cells[list.count + (c.node & k_node_index) - 1u];
}

/// The goal a graph encodes: the row's masks and constant literals, or the instance's goal with its constant part.
struct GoalWords
{
    const u64* pos;
    const u64* neg;
    const u64* derived_pos;
    const u64* derived_neg;
    ConstantRows constants;  // the goal's constant literals (level 0)
    bool instance;           // the instance's goal: its goal cells of level 0 hold their rows of `constants` (Cell)
};

MYMYR_HD GoalWords goal_words(const InstanceView& v, const RowInput& in)
{
    if (in.goal_pos)
        return {in.goal_pos, in.goal_neg, in.goal_derived_pos, in.goal_derived_neg, in.goal_constants, false};
    return {v.goal_pos, v.goal_neg, v.goal_derived_pos, v.goal_derived_neg, v.goal_constants, true};
}

/// Whether the graph's goal is its whole goal: always for a row's own masks, else the instance's flag.
MYMYR_HD u32 goal_is_complete(const InstanceView& v, const RowInput& in)
{
    return in.goal_pos ? 1u : v.goal_complete;
}

/// What a graph needs: its tuple, argument and entity counts, and flags.
struct GraphTotals
{
    u64 tuples;
    u64 args;
    u32 entities;
    u32 flags;
    u32 targets;        // the entries of the graph's target arrays: its entities that are targets
    u32 goal_entities;  // the literals of the goal that have nodes
    u32 actions;        // the tuples of the action cells, if actions have nodes
    u32 virtuals;       // the predicates that have a tuple (with predicate virtual nodes)
    u32 subgoal_entities;  // the literals of the subgoal levels that have nodes
    u32 history_steps;     // the history steps the row uses: one entity each
    u32 history_targets;   // the tuples of the history cells whose tuples have history nodes
    u32 goal_targets;      // the targets among the nodes of the goal's literals
};
inline constexpr u32 k_graph_auxiliary = 1u;  // the graph has an auxiliary entity
inline constexpr u32 k_graph_bad_row = 2u;    // a bit is set at or beyond the instance's fluent (or derived) slots
inline constexpr u32 k_graph_bad_goal = 4u;   // the same in the row's own goal masks
inline constexpr u32 k_graph_bad_action_order = 8u;   // the expansion rows are not strictly ascending in
                                                      // (schema, binding), or their `index` (if given) is not
                                                      // strictly ascending from 0
inline constexpr u32 k_graph_bad_action_label = 16u;  // a row has a schema or object the instance does not have, or
                                                      // belongs to another state
inline constexpr u32 k_graph_bad_layers = 32u;   // a subgoal layer sets a bit at or beyond the instance's slots
inline constexpr u32 k_graph_bad_history = 64u;  // the same in a history step
inline constexpr u32 k_graph_bad_constants = 128u;  // the row's constant literals cannot be encoded (constant_fault)
inline constexpr u32 k_graph_omitted_literal = 256u;  // the derived part of the row's goal, subgoal layers or history
                                                      // steps lists a predicate the encoding leaves out
                                                      // (has_omitted_bits)
inline constexpr u32 k_graph_too_many_pairs = 1024u;  // a relation of siblings or cousins has more tuples than 32
                                                      // bits count
inline constexpr u32 k_graph_part_targets = 512u;  // the targets of part_cells are not in the totals yet

MYMYR_HD u32 popcount64(u64 x)
{
#if defined(__CUDA_ARCH__)
    return static_cast<u32>(__popcll(x));
#elif defined(__POPCNT__)
    return static_cast<u32>(__builtin_popcountll(x));
#else
    // without a popcount instruction the builtin is a library call; the bit-parallel sum is inline
    x -= (x >> 1) & 0x5555555555555555ull;
    x = (x & 0x3333333333333333ull) + ((x >> 2) & 0x3333333333333333ull);
    x = (x + (x >> 4)) & 0x0f0f0f0f0f0f0f0full;
    return static_cast<u32>((x * 0x0101010101010101ull) >> 56);
#endif
}

/// The number of bits of x (0 for 0).
MYMYR_HD u32 bit_length(u32 x)
{
    if (x == 0)
        return 0;
#if defined(__CUDA_ARCH__)
    return 32u - static_cast<u32>(__clz(static_cast<int>(x)));
#else
    return 32u - static_cast<u32>(__builtin_clz(x));
#endif
}

/// Index of the lowest set bit of x (x != 0).
MYMYR_HD u32 lowest_bit64(u64 x)
{
#if defined(__CUDA_ARCH__)
    return static_cast<u32>(__ffsll(static_cast<long long>(x))) - 1u;
#else
    return static_cast<u32>(__builtin_ctzll(x));
#endif
}

/// Sets a word that several lanes may set to the same value at the same time: a relaxed atomic store, which in PTX is a
/// volatile one.
MYMYR_HD void store_shared(u32& word, u32 value)
{
#if defined(__CUDA_ARCH__)
    *static_cast<volatile u32*>(&word) = value;
#else
    __atomic_store_n(&word, value, __ATOMIC_RELAXED);
#endif
}

/// Word `w` of the bit range [lo, hi) (lo < hi) of `words`, with the bits outside the range cleared.
MYMYR_HD u64 range_word(const u64* words, u32 w, u32 lo, u32 hi)
{
    u64 x = words[w];
    if (w == (lo >> 6))
        x &= ~u64{0} << (lo & 63u);
    if (w == ((hi - 1u) >> 6))
        x &= ~u64{0} >> (63u - ((hi - 1u) & 63u));
    return x;
}

/// The number of set bits of `words` in [lo, hi). Reads only the words that hold the range.
MYMYR_HD u32 popcount_range(const u64* words, u32 lo, u32 hi)
{
    if (lo >= hi)
        return 0;
    const u32 first = lo >> 6, last = (hi - 1u) >> 6;
    const u64 start = words[first] & (~u64{0} << (lo & 63u));
    const u64 end_mask = ~u64{0} >> (63u - ((hi - 1u) & 63u));
    if (first == last)
        return popcount64(start & end_mask);
    // Only the boundary words need masks; the full-word reduction can use the host's vector instructions.
    u64 n = popcount64(start) + popcount64(words[last] & end_mask);
    for (u32 w = first + 1u; w < last; ++w)
        n += popcount64(words[w]);
    return static_cast<u32>(n);
}

/// Whether any bit at or beyond `first` is set in the first `count` words.
MYMYR_HD bool any_bit_from(const u64* words, u32 count, u32 first)
{
    u32 w = first >> 6;
    if (w >= count)
        return false;
    if ((first & 63u) != 0)
    {
        if ((words[w] >> (first & 63u)) != 0)
            return true;
        ++w;
    }
    for (; w < count; ++w)
        if (words[w] != 0)
            return true;
    return false;
}

/// A group of lanes that work on one graph together: a warp, or a part of one, on a device. Its lanes execute the same
/// control flow on the same graph. The members are the operations the group functions below need:
///   lane(), size()        the lane's index in [0, size()) and the lanes in the group;
///   sync()                a barrier of the lanes, with the memory ordering of the writes before it;
///   sum(x)                the sum of x over the lanes, for u32 and u64, returned to every lane;
///   bit_or(x)             the bitwise or of the u32 x over the lanes, returned to every lane;
///   exclusive_scan(x, total)  the sum of x over the lanes before this one; `total` is the sum over all lanes.
/// SoloGroup is the group of one lane, which makes the group functions plain sequential code.
struct SoloGroup
{
    MYMYR_HD u32 lane() const { return 0; }
    MYMYR_HD u32 size() const { return 1; }
    MYMYR_HD void sync() const {}
    MYMYR_HD u32 sum(u32 x) const { return x; }
    MYMYR_HD u64 sum(u64 x) const { return x; }
    MYMYR_HD u32 bit_or(u32 x) const { return x; }
    MYMYR_HD u32 exclusive_scan(u32 x, u32& total) const
    {
        total = x;
        return 0;
    }
};

/// any_bit_from over the lanes of a group: each lane reads its share of the words (any_bit_from_lane, nonzero iff its
/// share has a bit) and the result is the same on every lane.
template<class Group>
MYMYR_HD u32 any_bit_from_lane(const Group& grp, const u64* words, u32 count, u32 first)
{
    u32 found = 0;
    u32 w = first >> 6;
    if (w < count && (first & 63u) != 0)
    {
        found = static_cast<u32>(grp.lane() == 0 && (words[w] >> (first & 63u)) != 0);
        ++w;
    }
    for (w += grp.lane(); w < count; w += grp.size())
        found |= static_cast<u32>(words[w] != 0);
    return found;
}
template<class Group>
MYMYR_HD bool any_bit_from_group(const Group& grp, const u64* words, u32 count, u32 first)
{
    return grp.bit_or(any_bit_from_lane(grp, words, count, first)) != 0;
}

/// Whether a state row sets a bit the instance does not have: at or beyond its fluent slots (within its words).
MYMYR_HD bool has_foreign_atom_bits(const InstanceView& v, const u64* atoms)
{
    return any_bit_from(atoms, v.words, v.fluent_slots);
}

/// The same for the derived words of a row (at or beyond the instance's derived slots).
MYMYR_HD bool has_foreign_derived_bits(const InstanceView& v, const u64* derived)
{
    return any_bit_from(derived, v.derived_words, v.derived_slots);
}

/// Whether the masks of the row's own goal set a bit the instance does not have (at or beyond its fluent or derived
/// slots, within its words).
MYMYR_HD bool has_foreign_goal_bits(const InstanceView& v, const RowInput& in)
{
    if (!in.goal_pos)
        return false;
    if (any_bit_from(in.goal_pos, v.words, v.fluent_slots) || any_bit_from(in.goal_neg, v.words, v.fluent_slots))
        return true;
    return (in.goal_derived_pos && any_bit_from(in.goal_derived_pos, v.derived_words, v.derived_slots)) ||
           (in.goal_derived_neg && any_bit_from(in.goal_derived_neg, v.derived_words, v.derived_slots));
}

/// Whether a mask of `layers` sets a bit the instance does not have, in any layer.
MYMYR_HD bool has_foreign_layer_bits(const InstanceView& v, const MaskLayers& layers)
{
    for (u32 l = 0; l < layers.layers; ++l)
    {
        const u64 at = static_cast<u64>(l) * layers.words;
        if (layers.pos && any_bit_from(layers.pos + at, v.words, v.fluent_slots))
            return true;
        if (layers.neg && any_bit_from(layers.neg + at, v.words, v.fluent_slots))
            return true;
        const u64 derived_at = static_cast<u64>(l) * layers.derived_words;
        if (layers.derived_pos && any_bit_from(layers.derived_pos + derived_at, v.derived_words, v.derived_slots))
            return true;
        if (layers.derived_neg && any_bit_from(layers.derived_neg + derived_at, v.derived_words, v.derived_slots))
            return true;
    }
    return false;
}

/// has_foreign_layer_bits over the lanes of a group.
template<class Group>
MYMYR_HD bool has_foreign_layer_bits_group(const Group& grp, const InstanceView& v, const MaskLayers& layers)
{
    u32 found = 0;
    for (u32 l = 0; l < layers.layers; ++l)
    {
        const u64 at = static_cast<u64>(l) * layers.words;
        if (layers.pos)
            found |= any_bit_from_lane(grp, layers.pos + at, v.words, v.fluent_slots);
        if (layers.neg)
            found |= any_bit_from_lane(grp, layers.neg + at, v.words, v.fluent_slots);
        const u64 derived_at = static_cast<u64>(l) * layers.derived_words;
        if (layers.derived_pos)
            found |= any_bit_from_lane(grp, layers.derived_pos + derived_at, v.derived_words, v.derived_slots);
        if (layers.derived_neg)
            found |= any_bit_from_lane(grp, layers.derived_neg + derived_at, v.derived_words, v.derived_slots);
    }
    return grp.bit_or(found) != 0;
}

/// has_foreign_goal_bits over the lanes of a group.
template<class Group>
MYMYR_HD bool has_foreign_goal_bits_group(const Group& grp, const InstanceView& v, const RowInput& in)
{
    if (!in.goal_pos)
        return false;
    u32 found = static_cast<u32>(any_bit_from_group(grp, in.goal_pos, v.words, v.fluent_slots));
    found |= static_cast<u32>(any_bit_from_group(grp, in.goal_neg, v.words, v.fluent_slots));
    if (in.goal_derived_pos)
        found |= static_cast<u32>(any_bit_from_group(grp, in.goal_derived_pos, v.derived_words, v.derived_slots));
    if (in.goal_derived_neg)
        found |= static_cast<u32>(any_bit_from_group(grp, in.goal_derived_neg, v.derived_words, v.derived_slots));
    return found != 0;
}

/// Whether `words` set a bit in [begin, end).
MYMYR_HD bool any_bit_between(const u64* words, u32 begin, u32 end)
{
    for (u64 base = u64{begin} & ~u64{63}; base < end; base += 64)
    {
        u64 m = words[base >> 6];
        if (base < begin)
            m &= ~u64{0} << (begin - base);
        if (end - base < 64)
            m &= (u64{1} << (end - base)) - 1;
        if (m != 0)
            return true;
    }
    return false;
}

/// The derived slots [begin, end) of the instance's `predicate`-th domain predicate if the encoding leaves it out
/// (k_literal_omitted), else an empty range.
MYMYR_HD void omitted_range(const InstanceView& v, u32 predicate, u32& begin, u32& end)
{
    const u32* r = v.literal_ranges + static_cast<u64>(predicate) * k_literal_columns;
    begin = r[k_literal_derived_begin];
    end = r[k_literal_omitted] != 0 ? r[k_literal_derived_end] : begin;
}

/// Whether the derived masks `derived` of one row (goal, subgoal layer or history step; null: none) set a bit of a
/// predicate that the encoding leaves out: a literal the graph would have no relation for. The predicates are those of
/// the lane in a group.
template<class Group>
MYMYR_HD u32 omitted_bits_lane(const Group& grp, const InstanceView& v, const u64* derived)
{
    u32 found = 0;
    if (derived)
        for (u32 p = grp.lane(); p < v.num_predicates; p += grp.size())
        {
            u32 begin = 0, end = 0;
            omitted_range(v, p, begin, end);
            found |= static_cast<u32>(begin < end && any_bit_between(derived, begin, end));
        }
    return found;
}

/// Whether the derived parts of the row's own goal, of its subgoal layers or of its history steps set a bit of a
/// predicate that the encoding leaves out (ContextView::omits_derived), over the lanes of a group.
template<class Group>
MYMYR_HD bool has_omitted_bits_group(const Group& grp, const InstanceView& v, const RowInput& in,
                                     const MaskLayers* subgoals, const MaskLayers* history)
{
    if (!v.omits_derived)
        return false;
    u32 found = 0;
    if (in.goal_pos)
        found |= omitted_bits_lane(grp, v, in.goal_derived_pos) | omitted_bits_lane(grp, v, in.goal_derived_neg);
    const MaskLayers* const lists[2] = {subgoals, history};
    for (const MaskLayers* layers : lists)
        if (layers)
            for (u32 l = 0; l < layers->layers; ++l)
            {
                const u64 at = static_cast<u64>(l) * layers->derived_words;
                if (layers->derived_pos)
                    found |= omitted_bits_lane(grp, v, layers->derived_pos + at);
                if (layers->derived_neg)
                    found |= omitted_bits_lane(grp, v, layers->derived_neg + at);
            }
    return grp.bit_or(found) != 0;
}

/// has_omitted_bits_group for one thread.
MYMYR_HD bool has_omitted_bits(const InstanceView& v, const RowInput& in, const MaskLayers* subgoals,
                               const MaskLayers* history)
{
    return has_omitted_bits_group(SoloGroup{}, v, in, subgoals, history);
}

/// Whether the tuple `a` is lexicographically before `b` (`arity` object ids each).
MYMYR_HD bool tuple_before(const i32* a, const i32* b, u32 arity)
{
    for (u32 k = 0; k < arity; ++k)
        if (a[k] != b[k])
            return a[k] < b[k];
    return false;
}

/// The rows of one schema (`n` rows of `label_width` entries from `row`, each starting with `K` objects): sets
/// `outside` if an object is not below `objects` and `unordered` if the rows are not strictly ascending. The rows are
/// compared as keys of `bits` bits per object.
template<u32 K>
MYMYR_HD void check_run_packed(const i32* row, u32 label_width, u32 n, u32 objects, u32 bits, u32& outside,
                               u32& unordered)
{
    u32 largest = 0;
    u64 previous = 0;
    for (u32 i = 0; i < n; ++i, row += label_width)
    {
        u64 key = 0;
        for (u32 k = 0; k < K; ++k)
        {
            const u32 x = static_cast<u32>(row[k]);
            largest = x > largest ? x : largest;
            key = (key << bits) | x;
        }
        unordered |= static_cast<u32>(key <= previous) & static_cast<u32>(i > 0);
        previous = key;
    }
    outside |= static_cast<u32>(K > 0 && largest >= objects);
}

/// The same for rows of `arity` objects too wide for a key.
MYMYR_HD void check_run_wide(const i32* row, u32 label_width, u32 n, u32 arity, u32 objects, u32& outside,
                             u32& unordered)
{
    const i32* previous = nullptr;
    for (u32 i = 0; i < n; ++i, row += label_width)
    {
        for (u32 k = 0; k < arity; ++k)
            outside |= static_cast<u32>(static_cast<u32>(row[k]) >= objects);
        if (i > 0 && !tuple_before(previous, row, arity))
            unordered = 1;
        previous = row;
    }
}

/// Why the rows are not valid: the label flag for a schema out of range or a parent that is not the graph's state, else
/// the order flag (the schemas descend). The slow path of check_actions.
MYMYR_HD u32 action_row_fault(const InstanceView& v, const ActionRows& a)
{
    for (u32 i = 0; i < a.count; ++i)
        if (static_cast<u32>(a.schema[i]) >= v.num_schemas ||
            (a.parent && static_cast<u64>(static_cast<i64>(a.parent[i])) != a.state))
            return k_graph_bad_action_label;
    return k_graph_bad_action_order;
}

/// Whether the expansion rows of a graph are valid labels of the instance and strictly ascending in (schema, binding),
/// and their `index` (if given) strictly ascending from 0 or more: the flags k_graph_bad_action_label and
/// k_graph_bad_action_order, else 0. A row is a valid label if its schema is one
/// of the context's, its parent (if given) is the graph's state, and the first `arity` entries of its binding are
/// objects of the instance. It writes a.starts (the first row of each schema, in v.num_schemas + 1 words): one pass
/// over the rows finds the run of each schema in turn, which consumes every row exactly if the schemas ascend and are
/// in range and the parents are right, and the bindings of each run are then checked with its arity. After a violation
/// the starts are all 0, so that the counts of the action cells are 0.
MYMYR_HD u32 check_actions(const InstanceView& v, const ActionRows& a)
{
    const u32 S = v.num_schemas;
    const u32 count = a.count;
    u32* starts = a.starts;
    const i32* schema = a.schema;
    const i32* parent = a.parent;
    const bool state_fits = a.state <= 0x7FFFFFFFu;
    const i32 state = static_cast<i32>(a.state);
    const u32 L = a.label_width;
    const u32 objects = v.num_objects;
    const u32 bits = bit_length(objects ? objects - 1u : 0u);
    u32 outside = 0, unordered = 0;
    // the runs of the rows, one per schema that has rows: `next` is the first schema whose start is not set yet
    u32 row = 0, next = 0;
    while (row < count)
    {
        const u32 s = static_cast<u32>(schema[row]);
        if (!state_fits || s < next || s >= S || (parent && parent[row] != state))
        {
            for (u32 t = 0; t <= S; ++t)
                starts[t] = 0;
            return !state_fits ? k_graph_bad_action_label : action_row_fault(v, a);
        }
        for (; next <= s; ++next)
            starts[next] = row;
        const u32 begin = row;
        if (parent)
        {
            do
                ++row;
            while (row < count && static_cast<u32>(schema[row]) == s && parent[row] == state);
        }
        else
        {
            do
                ++row;
            while (row < count && static_cast<u32>(schema[row]) == s);
        }
        const u32 n = row - begin;
        const u32 arity = v.schema_arity[s];
        const i32* rows = a.binding + static_cast<u64>(begin) * L;
        if (arity > L)
        {
            outside = 1;
            continue;
        }
        if (u64{arity} * bits > 64u)
        {
            check_run_wide(rows, L, n, arity, objects, outside, unordered);
            continue;
        }
        switch (arity)
        {
        case 0: check_run_packed<0>(rows, L, n, objects, bits, outside, unordered); break;
        case 1: check_run_packed<1>(rows, L, n, objects, bits, outside, unordered); break;
        case 2: check_run_packed<2>(rows, L, n, objects, bits, outside, unordered); break;
        case 3: check_run_packed<3>(rows, L, n, objects, bits, outside, unordered); break;
        case 4: check_run_packed<4>(rows, L, n, objects, bits, outside, unordered); break;
        default: check_run_wide(rows, L, n, arity, objects, outside, unordered);
        }
    }
    for (; next <= S; ++next)
        starts[next] = count;
    if (const i32* index = a.index)
    {
        i32 previous = -1;
        for (u32 i = 0; i < count; ++i)
        {
            unordered |= index[i] <= previous ? 1u : 0u;
            previous = index[i];
        }
    }
    return outside ? k_graph_bad_action_label : unordered ? k_graph_bad_action_order : 0u;
}

/// The cursors of the merge of one action relation's runs: the rows of the graph with each schema of the relation form
/// one run (the rows are sorted by schema, so a run is the rows between the schema's start and the next schema's), and
/// each run is ascending in the binding. next() yields the distinct ground actions in ascending order of the binding,
/// each as the row of the first run (the lowest schema) that has it.
struct ActionRuns
{
    const ActionRows* rows;
    const u32* schemas;  // the relation's schemas, ascending
    u32* pos;            // the next row of each run: the rows' `cursors`
    u32 arity;
    u32 runs;
};

/// The runs of the action cell `c` in the rows `a` (of rows sorted by schema, with their starts).
MYMYR_HD void action_runs_begin(ActionRuns& r, const Cell& c, const u32* action_schemas, const ActionRows& a)
{
    r.rows = &a;
    r.schemas = action_schemas + c.a;
    r.pos = a.cursors;
    r.arity = c.logical_arity;
    r.runs = c.b - c.a;
    for (u32 j = 0; j < r.runs; ++j)
        r.pos[j] = a.starts[r.schemas[j]];
}

/// The next distinct ground action: sets `row` to its row in the graph's rows (the first run's, if several runs have it)
/// and advances every run past it. False once every run is exhausted.
MYMYR_HD bool action_runs_next(ActionRuns& r, u32& row)
{
    const ActionRows& a = *r.rows;
    const u32* starts = a.starts;
    u32 best = r.runs;
    for (u32 j = 0; j < r.runs; ++j)
    {
        if (r.pos[j] == starts[r.schemas[j] + 1u])
            continue;
        if (best == r.runs ||
            tuple_before(a.binding + static_cast<u64>(r.pos[j]) * a.label_width,
                         a.binding + static_cast<u64>(r.pos[best]) * a.label_width, r.arity))
            best = j;
    }
    if (best == r.runs)
        return false;
    row = r.pos[best];
    const i32* chosen = a.binding + static_cast<u64>(row) * a.label_width;
    for (u32 j = best; j < r.runs; ++j)
    {
        if (r.pos[j] == starts[r.schemas[j] + 1u])
            continue;
        const i32* head = a.binding + static_cast<u64>(r.pos[j]) * a.label_width;
        if (j == best || (!tuple_before(chosen, head, r.arity) && !tuple_before(head, chosen, r.arity)))
            ++r.pos[j];
    }
    return true;
}

/// The distinct ground actions of an action cell in the graph.
MYMYR_HD u32 action_cell_count(const InstanceView& v, const Cell& c, const ActionRows& a)
{
    if (a.count == 0)
        return 0;
    if (c.b - c.a == 1u)
    {
        const u32 schema = v.action_schemas[c.a];
        return a.starts[schema + 1u] - a.starts[schema];
    }
    ActionRuns runs;
    action_runs_begin(runs, c, v.action_schemas, a);
    u32 n = 0, row = 0;
    while (action_runs_next(runs, row))
        ++n;
    return n;
}

/// The levels effective_layers computes for the subgoal layers `raw`: their layers, at most k_max_subgoal_levels (a
/// count beyond that, which no valid call gives, cannot make it read or write past the storage of that many).
MYMYR_HD u32 level_count(const MaskLayers& raw)
{
    return raw.layers < k_max_subgoal_levels ? raw.layers : k_max_subgoal_levels;
}

/// The 64-bit words `effective_layers` needs for the subgoal layers `raw` of an instance.
MYMYR_HD u64 effective_layer_words(const InstanceView& v, const MaskLayers& raw)
{
    const u32 goal = v.repeated_literals == RepeatedLiterals::Highest && raw.layers != 0 ? 1u : 0u;
    return u64{level_count(raw) + goal} *
           (2u * v.words + (raw.derived_pos || goal ? 2u * v.derived_words : 0u));
}

/// Where the plain mask of level l (0-based: layer l) and one sign over the fluent or the derived slots begins in the
/// storage of effective_layer_words: the slots' words, the masks over the fluent slots of all levels and signs first.
MYMYR_HD u64 level_plane_offset(const InstanceView& v, const MaskLayers& raw, bool derived_slots, u32 l, u32 negative)
{
    const u32 goal = v.repeated_literals == RepeatedLiterals::Highest && raw.layers != 0 ? 1u : 0u;
    const u64 fluent = u64{level_count(raw) + goal} * 2u * v.words;
    return (derived_slots ? fluent : 0u) + (u64{l} * 2u + negative) * (derived_slots ? v.derived_words : v.words);
}

/// Word w of a listing level after placement: level 0 is the goal, level l + 1 is layer l. Subtraction only
/// compares literals of the same sign and slot kind. A missing layer plane contains no literals.
MYMYR_HD u64 placed_level_word(RepeatedLiterals policy, const u64* layer, u32 stride, u32 levels, u32 level,
                               const u64* goal, u32 w)
{
    u64 m = level == 0 ? (goal ? goal[w] : u64{0})
                      : (layer ? layer[u64{level - 1u} * stride + w] : u64{0});
    if (policy == RepeatedLiterals::Lowest && level != 0)
    {
        m &= ~(goal ? goal[w] : u64{0});
        if (layer)
            for (u32 l = 0; l + 1u < level; ++l)
                m &= ~layer[u64{l} * stride + w];
    }
    else if (policy == RepeatedLiterals::Highest && layer)
        for (u32 l = level; l < levels; ++l)
            m &= ~layer[u64{l} * stride + w];
    return m;
}

/// Writes the words first, first + step, ... of one placed level and sign to `plain`. Returns bits 1, 2 and 4:
/// the plane has a literal, a satisfied literal, an unsatisfied literal (a null state has all bits clear).
MYMYR_HD u32 level_plane_words(RepeatedLiterals policy, const u64* layer, u32 layer_words, u32 levels, u32 level,
                               const u64* goal, const u64* state, bool negative, u32 words, u64* plain,
                               u32 first, u32 step)
{
    u64 any = 0, any_satisfied = 0, any_unsatisfied = 0;
    for (u32 w = first; w < words; w += step)
    {
        const u64 m = placed_level_word(policy, layer, layer_words, levels, level, goal, w);
        const u64 x = state ? state[w] : u64{0};
        plain[w] = m;
        any |= m;
        any_satisfied |= m & (negative ? ~x : x);
        any_unsatisfied |= m & (negative ? x : ~x);
    }
    return (any ? 1u : 0u) | (any_satisfied ? 2u : 0u) | (any_unsatisfied ? 4u : 0u);
}

/// The placed levels of a row's subgoal layers, over the instance's words (derived words). Highest also writes a
/// filtered level-0 plane after the subgoal planes of each slot kind. The goal is the row's own or
/// the instance's (goal_words). For each level and sign the plain mask is written to `storage` (effective_layer_words,
/// laid out by level_plane_offset); whether it, the part of it whose literals the state (`atoms`, `derived`: null is all
/// clear) satisfies and the part it does not have a literal goes to LevelPlanes::present.
/// The lanes of the group split the words of every plane and all call this together; `storage` is shared by them and is
/// complete for every lane when the call returns.
template<class Group>
MYMYR_HD LevelPlanes effective_layers_group(const Group& grp, const InstanceView& v, const GoalWords& goal,
                                            const MaskLayers& raw, const u64* atoms, const u64* derived, u64* storage)
{
    LevelPlanes out{};
    out.storage = storage;
    out.fluent = static_cast<u32>(level_plane_offset(v, raw, true, 0, 0));
    out.words = v.words;
    out.derived_words = v.derived_words;
    out.goal_plane = v.repeated_literals == RepeatedLiterals::Highest ? level_count(raw) : 0u;
    const auto fill = [&](bool derived_slots, const u64* layer_pos, const u64* layer_neg, u32 layer_words, u32 words,
                          const u64* goal_pos, const u64* goal_neg, const u64* state)
    {
        const u32 levels = level_count(raw);
        for (u32 l = 0; l < levels + (out.goal_plane ? 1u : 0u); ++l)
            for (u32 sign = 0; sign < 2; ++sign)
            {
                u64* plain = storage + level_plane_offset(v, raw, derived_slots, l, sign);
                const u32 level = l == levels ? 0u : l + 1u;
                const u32 flags = grp.bit_or(level_plane_words(v.repeated_literals, sign ? layer_neg : layer_pos,
                                                               layer_words, levels, level, sign ? goal_neg : goal_pos,
                                                               state, sign != 0, words, plain, grp.lane(), grp.size()));
                const u32 kind = (level << 4) | (derived_slots ? 8u : 0u) | (sign ? 4u : 0u);
                const u64 modes = ((flags & 1u) ? (u64{1} << static_cast<u32>(GoalMode::Plain)) |
                                                      (u64{1} << static_cast<u32>(GoalMode::PlainNode))
                                                : u64{0}) |
                                  ((flags & 2u) ? u64{1} << static_cast<u32>(GoalMode::Satisfied) : u64{0}) |
                                  ((flags & 4u) ? u64{1} << static_cast<u32>(GoalMode::Unsatisfied) : u64{0});
                out.present |= modes << kind;
            }
    };
    if (raw.pos && raw.neg)
        fill(false, raw.pos, raw.neg, raw.words, v.words, goal.pos, goal.neg, atoms);
    if ((raw.derived_pos && raw.derived_neg) || out.goal_plane)
        fill(true, raw.derived_pos, raw.derived_neg, raw.derived_words, v.derived_words, goal.derived_pos,
             goal.derived_neg, derived);
    grp.sync();
    return out;
}

/// effective_layers_group on one lane.
MYMYR_HD LevelPlanes effective_layers(const InstanceView& v, const GoalWords& goal, const MaskLayers& raw,
                                      const u64* atoms, const u64* derived, u64* storage)
{
    return effective_layers_group(SoloGroup{}, v, goal, raw, atoms, derived, storage);
}

/// Computes the levels of a bound row's subgoal layers (`layers.subgoals`) into `layers.levels`, in `storage`
/// (effective_layer_words of them), for the row's state words and goal. The lanes of the group share the work. The
/// state words (and the derived words) of the row are final. `layers` is read only if the row is bound to it
/// (`row.layers == &layers`, which bind_layers returning true gives); a row without layers leaves it untouched.
template<class Group>
MYMYR_HD void bind_levels(const Group& grp, const InstanceView& v, const RowInput& row, RowLayers& layers, u64* storage)
{
    if (row.layers != &layers || layers.subgoals.layers == 0)
        return;
    layers.levels = effective_layers_group(grp, v, goal_words(v, row), layers.subgoals, row.atoms, row.derived, storage);
}

/// bind_levels of levels that a bind_levels of the same row computed into `storage` before, from their
/// LevelPlanes::present: the planes are not recomputed.
MYMYR_HD void bind_stored_levels(const InstanceView& v, const RowInput& row, RowLayers& layers, const u64* storage,
                                 u64 present)
{
    if (row.layers != &layers || layers.subgoals.layers == 0)
        return;
    layers.levels = LevelPlanes{storage, present,
                                static_cast<u32>(level_plane_offset(v, layers.subgoals, true, 0, 0)), v.words,
                                v.derived_words,
                                v.repeated_literals == RepeatedLiterals::Highest ? level_count(layers.subgoals) : 0u};
}

/// The mask a goal cell takes its literals from: the positive or negative literals over the fluent or derived slots of
/// the goal, or, for a cell of a subgoal level (1 to 3), of that level of the row's subgoal layers (effective_layers);
/// null if there is none (no tuples).
template<u32 Rows>
MYMYR_HD_HOT const u64* goal_cell_mask(const Cell& c, const GoalWords& g, const RowInput& in)
{
    const u32 kind = (c.op - k_goal_op_base) & (has_previous(Rows) ? 63u : ~0u);
    if (has_layers(Rows) && in.layers && (kind >= 16u || in.layers->levels.goal_plane))
        return in.layers->levels.plane(kind & 63u);
    if (has_layers(Rows) && kind >= 16u)
        return nullptr;
    return (kind & 8u) ? ((kind & 4u) ? g.derived_neg : g.derived_pos) : ((kind & 4u) ? g.neg : g.pos);
}

/// The words of the goal tuples a goal cell takes from its slot range, resolved once per cell: its mask
/// (goal_cell_mask; null: no tuples), which the satisfied and unsatisfied variants cut down by the state words: a
/// positive literal holds iff its bit is set, a negative one iff it is clear.
template<u32 Rows>
struct GoalCellWords
{
    const u64* mask;
    const u64* state;  // the state words of a satisfied or unsatisfied variant (null: all clear)
    u64 first;         // the bits of the first word that are in the range, and of the last word
    u64 last;
    u64 flip;          // the satisfied and unsatisfied variants take the state word xor `flip`; the others all ones
    u64 keep;          // all ones for a satisfied or unsatisfied variant, else zero
    u32 first_word, last_word;
    // an added or a kept part: its classes (zero for any other cell), the words of the previous state (null: all
    // clear), and all ones for negative literals
    u32 classes = 0;
    const u64* previous = nullptr;
    u64 negated = 0;

    /// Word `w` of the range, w from first_word to last_word.
    MYMYR_HD_HOT u64 word(u32 w) const
    {
        u64 m = mask[w];
        if (w == first_word)
            m &= first;
        if (w == last_word)
            m &= last;
        if (keep)
            m &= (state ? state[w] : u64{0}) ^ flip;
        if constexpr (has_previous(Rows))
            if (classes)
                m &= of_classes(w, classes);
        return m;
    }

    /// The literals over the slots of word w that are of one of the classes.
    MYMYR_HD u64 of_classes(u32 w, u32 classes) const
    {
        const u64 now = (state ? state[w] : u64{0}) ^ negated;
        const u64 changed = (state ? state[w] : u64{0}) ^ (previous ? previous[w] : u64{0});
        return ((classes & 1u) ? ~now & ~changed : u64{0}) | ((classes & 2u) ? ~now & changed : u64{0}) |
               ((classes & 4u) ? now & ~changed : u64{0}) | ((classes & 8u) ? now & changed : u64{0});
    }
};

template<u32 Rows>
MYMYR_HD_HOT GoalCellWords<Rows> goal_cell_words(const Cell& c, const GoalWords& g, const RowInput& in)
{
    const u32 kind = c.op - k_goal_op_base;
    const bool plain = (kind & 3u) < 2u;
    const bool wants_set = ((kind & 3u) == static_cast<u32>(GoalMode::Satisfied)) != ((kind & 4u) != 0);
    GoalCellWords<Rows> out{c.a < c.b ? goal_cell_mask<Rows>(c, g, in) : nullptr,
                      (kind & 8u) ? in.derived : in.atoms,
                      ~u64{0} << (c.a & 63u),
                      ~u64{0} >> (63u - ((c.b - 1u) & 63u)),
                      wants_set ? u64{0} : ~u64{0},
                      plain ? u64{0} : ~u64{0},
                      c.a >> 6,
                      (c.b - 1u) >> 6};
    if constexpr (has_previous(Rows))
    {
        out.classes = goal_op_classes(c.op);
        out.previous = (kind & 8u) ? in.previous_derived : in.previous;
        out.negated = (kind & 4u) ? ~u64{0} : u64{0};
    }
    return out;
}

/// Compares the constant literal `row` with `key` over the key columns (layer, predicate, negative) and `arity`
/// objects: negative, zero or positive as `row` is lexicographically less, equal or greater.
MYMYR_HD i32 compare_constant(const i32* row, const i32* key, u32 arity)
{
    for (u32 k = 0; k < k_constant_objects + arity; ++k)
        if (row[k] != key[k])
            return row[k] < key[k] ? -1 : 1;
    return 0;
}

/// The first literal of `rows` whose first `columns` columns are not less than those of `key`.
MYMYR_HD u32 constant_lower_bound(const ConstantRows& rows, const i32* key, u32 columns)
{
    u32 lo = 0, hi = rows.count;
    while (lo < hi)
    {
        const u32 mid = lo + (hi - lo) / 2;
        const i32* row = rows.row(mid);
        bool less = false;
        for (u32 k = 0; k < columns; ++k)
            if (row[k] != key[k])
            {
                less = row[k] < key[k];
                break;
            }
        if (less)
            lo = mid + 1;
        else
            hi = mid;
    }
    return lo;
}

/// Whether `rows` has the literal of layer `layer` with the predicate, the sign and the `arity` objects of `literal`.
MYMYR_HD bool has_constant(const ConstantRows& rows, i32 layer, const i32* literal, u32 arity)
{
    u32 lo = 0, hi = rows.count;
    while (lo < hi)
    {
        const u32 mid = lo + (hi - lo) / 2;
        const i32* row = rows.row(mid);
        i32 order = row[k_constant_layer] < layer ? -1 : row[k_constant_layer] > layer ? 1 : 0;
        for (u32 k = 1; order == 0 && k < k_constant_objects + arity; ++k)
            order = row[k] < literal[k] ? -1 : row[k] > literal[k] ? 1 : 0;
        if (order == 0)
            return true;
        if (order < 0)
            lo = mid + 1;
        else
            hi = mid;
    }
    return false;
}

/// Whether the constant literal `row` (the objects of a predicate of `arity`) holds in every state of the instance: an
/// atom of a static predicate holds iff it is one of the instance's static tuples, any other constant literal's atom
/// holds in no state; a negative literal holds iff its atom does not.
MYMYR_HD bool constant_holds(const InstanceView& v, const i32* row, u32 arity)
{
    const bool negative = row[k_constant_negative] != 0;
    bool atom = false;
    if (v.literal_ranges)
    {
        const u32* r = v.literal_ranges + static_cast<u64>(row[k_constant_predicate]) * k_literal_columns;
        u32 at = 0;
        atom = r[k_literal_predicate_kind] == k_literal_static_predicate &&
               find_literal_row(v.static_args, v.max_arity, r[k_literal_static_begin], r[k_literal_static_end],
                                row + k_constant_objects, arity, at);
    }
    return atom != negative;
}

/// The constant literals of the goal (level 0) or of the subgoal layer of the level of goal cell `c`, and that layer
/// (0 for the goal).
template<u32 Rows>
MYMYR_HD ConstantRows cell_constant_rows(const Cell& c, const GoalWords& g, const RowInput& in, i32& layer)
{
    const u32 level = has_layers(Rows) ? goal_op_level(c.op) : 0u;
    layer = level == 0 ? 0 : static_cast<i32>(level - 1u);
    if (level == 0)
        return g.constants;
    if (has_layers(Rows) && in.layers && in.layers->subgoals.layers != 0)
        return in.layers->constants;
    return {};
}

/// The run of the constant literals of goal cell `c` (its layer, predicate and sign) in `rows`: [first, last).
MYMYR_HD void constant_run(const Cell& c, const ConstantRows& rows, i32 layer, u32& first, u32& last)
{
    first = last = 0;
    if (rows.count == 0)
        return;
    const i32 key[k_constant_objects] = {layer, static_cast<i32>(c.c), goal_op_negative(c.op) ? 1 : 0};
    first = constant_lower_bound(rows, key, k_constant_objects);
    last = first;
    while (last < rows.count && compare_constant(rows.row(last), key, 0) == 0)
        ++last;
}

/// Whether the placement of repeated literals can drop a constant literal of this graph: the row has subgoal layers
/// and the policy is not Every.
template<u32 Rows>
MYMYR_HD bool placement_applies(const InstanceView& v, const RowInput& in)
{
    return has_layers(Rows) && in.layers && in.layers->subgoals.layers != 0 &&
           v.repeated_literals != RepeatedLiterals::Every;
}

/// Whether the placement of repeated literals puts the constant literal `row` of goal cell `c` at the cell's level,
/// comparing it with the constant literals of the goal (`g`: the instance's or the row's) and of the row's subgoal
/// layers.
template<u32 Rows>
MYMYR_HD bool constant_placed(const InstanceView& v, const Cell& c, const GoalWords& g, const RowInput& in,
                              const i32* row)
{
    if (!placement_applies<Rows>(v, in))
        return true;
    const ConstantRows& sub = in.layers->constants;
    const u32 level = goal_op_level(c.op), levels = level_count(in.layers->subgoals);
    if (v.repeated_literals == RepeatedLiterals::Lowest)
    {
        if (level != 0 && has_constant(g.constants, 0, row, c.logical_arity))
            return false;
        for (u32 l = 1; l < level; ++l)
            if (has_constant(sub, static_cast<i32>(l - 1u), row, c.logical_arity))
                return false;
        return true;
    }
    for (u32 l = level + 1u; l <= levels; ++l)
        if (has_constant(sub, static_cast<i32>(l - 1u), row, c.logical_arity))
            return false;
    return true;
}

/// Whether goal cell `c` lists its constant literal `row`: the variant takes it (plain: all, satisfied: those that
/// hold, unsatisfied: the others), and the placement of repeated literals puts it at the cell's level
/// (constant_placed).
template<u32 Rows>
MYMYR_HD bool constant_listed(const InstanceView& v, const Cell& c, const GoalWords& g, const RowInput& in,
                              const i32* row)
{
    const GoalMode mode = goal_op_mode(c.op);
    if (mode == GoalMode::Satisfied || mode == GoalMode::Unsatisfied)
        if (constant_holds(v, row, c.logical_arity) != (mode == GoalMode::Satisfied))
            return false;
    // the truth of a constant literal never changes
    if (const u32 classes = has_previous(Rows) ? goal_op_classes(c.op) : 0u; classes != 0)
        if (((classes >> goal_class(constant_holds(v, row, c.logical_arity), false)) & 1u) == 0)
            return false;
    return constant_placed<Rows>(v, c, g, in, row);
}

/// The constant literals goal cell `c` takes in this graph: the rows [first, last) of `rows`, of which those that
/// constant_listed accepts. A cell of level 0 of the instance's goal takes its rows [c.c, c.d) of the instance's
/// goal_constants, which its variant lists (`listed`), so that only the placement can drop one; any other goal cell
/// takes the run of its layer, predicate and sign among the row's constant literals. The rows of a node cell (Nodes)
/// are those of both truths.
struct ConstantRange
{
    ConstantRows rows;
    u32 first, last;
    bool listed;  // the variant lists every row of the range
};

template<u32 Rows, bool Nodes = false>
MYMYR_HD_HOT ConstantRange constant_range(const Cell& c, const GoalWords& g, const RowInput& in)
{
    if (g.instance && (!has_layers(Rows) || goal_op_level(c.op) == 0))
        return {g.constants, c.c, c.d,
                !Nodes || (goal_op_mode(c.op) == GoalMode::Plain &&
                           (!has_previous(Rows) || goal_op_classes(c.op) == 0))};
    i32 layer = 0;
    ConstantRange r{cell_constant_rows<Rows>(c, g, in, layer), 0, 0, false};
    constant_run(c, r.rows, layer, r.first, r.last);
    return r;
}

/// Whether goal cell `c` lists row k of its range `r` (constant_range) in this graph.
template<u32 Rows>
MYMYR_HD bool range_listed(const InstanceView& v, const Cell& c, const GoalWords& g, const RowInput& in,
                           const ConstantRange& r, u32 k)
{
    return r.listed ? constant_placed<Rows>(v, c, g, in, r.rows.row(k))
                    : constant_listed<Rows>(v, c, g, in, r.rows.row(k));
}

/// The constant literals goal cell `c` (Nodes: node cell `c`) lists in this graph.
template<u32 Rows, bool Nodes = false>
MYMYR_HD_HOT u32 constant_count(const InstanceView& v, const Cell& c, const GoalWords& g, const RowInput& in)
{
    const ConstantRange r = constant_range<Rows, Nodes>(c, g, in);
    if (r.listed && !placement_applies<Rows>(v, in))
        return r.last - r.first;
    u32 n = 0;
    for (u32 k = r.first; k < r.last; ++k)
        n += range_listed<Rows>(v, c, g, in, r, k) ? 1u : 0u;
    return n;
}

/// Why the constant literals of a row cannot be encoded for its instance (constant_fault).
enum class ConstantFault : u8
{
    None,
    Unordered,  // not strictly ascending (a literal given twice included)
    Layer,      // a layer outside the row's goal (0) or its subgoal layers
    Sign,       // a sign column other than 0 and 1
    Invalid,    // the predicate, an object or the padding is out of range (LiteralKind::Invalid)
    Slotted,    // the atom has a fluent or derived slot: the masks hold such a literal
    PastEnd,    // a row past the end of the literals (from the first negative predicate on) is not all -1
};

/// The first fault of the constant literals `rows` of instance `v`, whose layers must lie in [0, layers); `at` is the
/// literal at fault.
MYMYR_HD ConstantFault constant_fault(const InstanceView& v, const ConstantRows& rows, u32 layers, u32& at)
{
    for (at = 0; at < rows.count; ++at)
    {
        const i32* row = rows.row(at);
        if (row[k_constant_predicate] < 0)
            return ConstantFault::PastEnd;
        if (at != 0)
        {
            const i32* before = rows.row(at - 1u);
            i32 order = 0;
            for (u32 k = 0; order == 0 && k < rows.width; ++k)
                order = before[k] < row[k] ? -1 : before[k] > row[k] ? 1 : 0;
            if (order >= 0)
                return ConstantFault::Unordered;
        }
        if (row[k_constant_layer] < 0 || static_cast<u32>(row[k_constant_layer]) >= layers)
            return ConstantFault::Layer;
        if (row[k_constant_negative] != 0 && row[k_constant_negative] != 1)
            return ConstantFault::Sign;
        const i32 p = row[k_constant_predicate];
        if (!v.literal_ranges || static_cast<u32>(p) >= v.num_predicates)
            return ConstantFault::Invalid;
        const LiteralKind kind = resolve_literal_row(v.literal_ranges + static_cast<u64>(p) * k_literal_columns,
                                                     v.num_objects, v.static_args, v.slot_args, v.derived_args,
                                                     v.max_arity, row + k_constant_objects,
                                                     rows.width - k_constant_objects)
                                     .kind;
        if (kind == LiteralKind::Invalid)
            return ConstantFault::Invalid;
        if (kind == LiteralKind::Fluent || kind == LiteralKind::Derived)
            return ConstantFault::Slotted;
    }
    return ConstantFault::None;
}

/// Whether the row's constant literals (of its own goal, of its subgoal layers) cannot be encoded (constant_fault).
template<u32 Rows>
MYMYR_HD bool has_bad_constants(const InstanceView& v, const RowInput& in)
{
    u32 at = 0;
    if (in.goal_pos && in.goal_constants.count != 0 && constant_fault(v, in.goal_constants, 1, at) != ConstantFault::None)
        return true;
    return has_layers(Rows) && in.layers && in.layers->constants.count != 0 &&
           constant_fault(v, in.layers->constants, level_count(in.layers->subgoals), at) != ConstantFault::None;
}

/// The tuples of a goal cell (Nodes: the literals of a node cell or part_cell) in this graph: those its masks give plus
/// the constant literals it lists.
template<u32 Rows, bool Nodes = false>
MYMYR_HD_HOT u32 goal_cell_count(const InstanceView& v, const Cell& c, const GoalWords& g, const RowInput& in)
{
    u32 n = constant_count<Rows, Nodes>(v, c, g, in);
    const GoalCellWords<Rows> words = goal_cell_words<Rows>(c, g, in);
    if (words.mask)
        for (u32 w = c.a >> 6, last = (c.b - 1u) >> 6; w <= last; ++w)
            if (const u64 m = words.word(w))
                n += popcount64(m);
    return n;
}

/// The goal cell of the literals of `c` that hold (Satisfied) or do not hold (Unsatisfied), or of all of them (Plain).
MYMYR_HD Cell with_goal_mode(const Cell& c, GoalMode mode)
{
    Cell out = c;
    out.op = goal_op(goal_op_derived(c.op), goal_op_negative(c.op), mode, goal_op_level(c.op));
    return out;
}

/// Whether a goal cell of variant `mode` lists a literal that holds (`satisfied`) or does not.
MYMYR_HD constexpr bool goal_mode_takes(GoalMode mode, bool satisfied)
{
    return mode != (satisfied ? GoalMode::Unsatisfied : GoalMode::Satisfied);
}

/// The targets that the `n` tuples of goal cell `c` (carries_goal_node) add to those of its graph. The sums over the
/// cells of a run are the targets among the run's nodes; a single cell's share may be negative (modulo 2^32). A part
/// that has targets and no relation of its own is not among them: its targets are the literals of part_cell.
MYMYR_HD_HOT u32 goal_targets(const Cell& c, u32 n)
{
    return ((c.node & k_node_targets) ? n : 0u) - ((c.node & k_node_targets_less) ? n : 0u);
}

/// Whether goal cell `c` has a part_cell.
MYMYR_HD_HOT constexpr bool has_part_cell(const Cell& c)
{
    return (c.node & (k_node_targets_satisfied | k_node_targets_unsatisfied)) != 0;
}

/// The goal cell of the part of the literals of plain cell `c` (has_part_cell) that are targets. Its constant literals
/// are among those of `c`, as with a node cell: goal_cell_count counts it with Nodes.
/// With previous states it is the node cell of `c` in `list`, cut down to its target classes.
template<u32 Rows>
MYMYR_HD Cell part_cell(const Cell& c, [[maybe_unused]] const CellList& list)
{
    if constexpr (has_previous(Rows))
    {
        Cell out = node_cell_of(list, c);
        out.op = goal_op_of(goal_op_derived(c.op), goal_op_negative(c.op), target_classes(out.relation),
                            goal_op_level(c.op));
        return out;
    }
    else
        return with_goal_mode(c, (c.node & k_node_targets_satisfied) ? GoalMode::Satisfied : GoalMode::Unsatisfied);
}

/// The masks a history cell takes literals from, resolved once per cell: for each used step j of the row, the positive
/// or negative literals over the fluent or derived slots in the cell's slot range [a, b), the words first_word to
/// last_word of `base + j * stride` cut to the range. `base` is null if the row has no such masks, or the range is
/// empty.
struct HistoryCellWords
{
    const u64* base;
    u32 stride;
    u32 steps;
    u32 first_word, last_word;
    u64 head, tail;

    /// Word `w` of step `j`.
    MYMYR_HD_HOT u64 word(u32 j, u32 w) const
    {
        u64 m = base[static_cast<u64>(j) * stride + w];
        if (w == first_word)
            m &= head;
        if (w == last_word)
            m &= tail;
        return m;
    }
};

MYMYR_HD_HOT HistoryCellWords history_cell_words(const Cell& c, const RowInput& in)
{
    HistoryCellWords out{nullptr, 0, 0, c.a >> 6, (c.b - 1u) >> 6, ~u64{0} << (c.a & 63u),
                         ~u64{0} >> (63u - ((c.b - 1u) & 63u))};
    if (!in.layers || c.a >= c.b)
        return out;
    const MaskLayers& m = in.layers->history.masks;
    const bool derived = history_op_derived(c.op);
    const bool negative = history_op_negative(c.op);
    out.base = derived ? (negative ? m.derived_neg : m.derived_pos) : (negative ? m.neg : m.pos);
    out.stride = derived ? m.derived_words : m.words;
    out.steps = m.layers;
    return out;
}

/// The tuples of a history cell in this graph: the literals of its predicate and sign in the slots [a, b) of the row's
/// used steps, summed over the steps.
MYMYR_HD u32 history_cell_count(const Cell& c, const RowInput& in)
{
    const HistoryCellWords words = history_cell_words(c, in);
    if (!words.base)
        return 0;
    u32 n = 0;
    for (u32 j = 0; j < words.steps; ++j)
        for (u32 w = words.first_word; w <= words.last_word; ++w)
            n += popcount64(words.word(j, w));
    return n;
}

/// Whether `schema` (a table schema id, or -1 for none) is one of the schemas of history action cell `c`.
MYMYR_HD bool history_action_in_cell(const InstanceView& v, const Cell& c, i32 schema)
{
    for (u32 k = c.a; k < c.b; ++k)
        if (static_cast<i32>(v.action_schemas[k]) == schema)
            return true;
    return false;
}

/// The tuples of a history action cell in this graph: the used steps whose action is of one of the cell's schemas.
MYMYR_HD u32 history_action_cell_count(const InstanceView& v, const Cell& c, const RowInput& in)
{
    if (!in.layers || !in.layers->history.action_schema)
        return 0;
    const HistoryRows& h = in.layers->history;
    u32 n = 0;
    for (u32 j = 0; j < h.masks.layers; ++j)
        n += history_action_in_cell(v, c, h.action_schema[j]) ? 1u : 0u;
    return n;
}

/// The tuples of the history order cell in this graph: one per pair of consecutive used steps.
MYMYR_HD u32 history_order_cell_count(const RowInput& in)
{
    const u32 steps = in.layers ? in.layers->history.masks.layers : 0u;
    return steps > 1u ? steps - 1u : 0u;
}

/// The words of a fluent or derived cell from which on the lanes of a group count the cell together.
inline constexpr u32 k_shared_count_words = 4;

/// Whether the lanes of a group count the cell together (a fluent or derived cell over many words) and not the one lane
/// that owns the cell.
MYMYR_HD bool counted_by_group(const Cell& c, const RowInput& in)
{
    const bool words = c.op == static_cast<u32>(CellOp::Fluent) || (c.op == static_cast<u32>(CellOp::Derived) && in.derived);
    return words && c.a < c.b && ((c.b - 1u) >> 6) - (c.a >> 6) + 1u >= k_shared_count_words;
}

/// The tuples of a goal, history, action or numeric cell in this graph (Parts: `c` may be a part_cell). Kept out of
/// line: the state cells are the hot ones.
template<u32 Rows, bool Parts = false>
MYMYR_HD_COLD u32 special_cell_count(const InstanceView& v, const Cell& c, const RowInput& in)
{
    if (is_numeric_op(c.op))
        return c.b - c.a;
    if (is_goal_op(c.op))
        return goal_cell_count<Rows, Parts>(v, c, goal_words(v, in), in);
    if (has_layers(Rows) && is_history_op(c.op))
        return history_cell_count(c, in);
    if (is_history_action_op(c.op))
        return has_layers(Rows) ? history_action_cell_count(v, c, in) : 0u;
    if (is_history_order_op(c.op))
        return has_layers(Rows) ? history_order_cell_count(in) : 0u;
    return action_cell_count(v, c, in.actions);
}

/// The tuples of one cell in this graph. `Rows` without k_row_layers: the row has no subgoal layers or history steps.
/// `Parts`: `c` may be a part_cell.
template<u32 Rows, bool Parts = false>
MYMYR_HD_HOT u32 cell_count(const InstanceView& v, const Cell& c, const RowInput& in)
{
    if (c.op == static_cast<u32>(CellOp::Fluent))
        return popcount_range(in.atoms, c.a, c.b);
    if (c.op == static_cast<u32>(CellOp::Derived))
        return in.derived ? popcount_range(in.derived, c.a, c.b) : 0u;
    if (c.op == static_cast<u32>(CellOp::Static))
        return c.b - c.a;
    return special_cell_count<Rows, Parts>(v, c, in);
}

/// Whether a cell whose count in this graph is `n` gives the graph its entities (the auxiliary entity of a nullary
/// predicate, the virtual node of a predicate): it has a tuple, or it is a shared static cell, whose tuples live in the
/// static block of the instance and belong to every graph of it.
MYMYR_HD bool cell_present(const Cell& c, u32 n)
{
    return n != 0 || is_shared_static(c);
}

/// Adds a cell of instance `v` with `n` tuples to the totals of its graph: tuples, arguments, the nodes that the tuples
/// make (Cell::node: goal, subgoal, action and history nodes) and those of them that are targets, and the auxiliary
/// flag (a nullary cell that cell_present counts, goal cells, history action cells of schemas without parameters and
/// shared static cells included, when nullary tuples are over the auxiliary entity; an action relation with nodes has
/// no auxiliary slot, its action entity is its only entity, and the history order relation holds two step entities).
/// The entity count, the used predicates and the bad-row flags are set by count_graph and finish_totals.
template<u32 Rows, bool Nodes = true>
MYMYR_HD void accumulate_cell(GraphTotals& t, const InstanceView& v, const Cell& c, u32 n)
{
    t.tuples += n;
    t.args += static_cast<u64>(n) * c.arity;
    const bool nullary = c.logical_arity == 0 && v.nullary_auxiliary;
    if (c.op <= static_cast<u32>(CellOp::Static))
    {
        if (nullary && cell_present(c, n))
            t.flags |= k_graph_auxiliary;
        return;
    }
    if (is_numeric_op(c.op))
    {
        if (nullary && n > 0)
            t.flags |= k_graph_auxiliary;
        return;
    }
    if (is_action_op(c.op))
    {
        if (c.node != 0)
            t.actions += n;
        else if (nullary && n > 0)
            t.flags |= k_graph_auxiliary;
        if (c.node == k_own_target)
            t.targets += n;
        return;
    }
    if (is_history_order_op(c.op))
        return;
    if (nullary && cell_present(c, n))
        t.flags |= k_graph_auxiliary;
    if (is_goal_op(c.op))
    {
        if (goal_op_mode(c.op) == GoalMode::PlainNode)
        {
            const bool subgoal = has_layers(Rows) && goal_op_level(c.op) != 0;
            (subgoal ? t.subgoal_entities : t.goal_entities) += n;
            if (c.node == k_own_target)
            {
                t.targets += n;
                t.goal_targets += subgoal ? 0u : n;
            }
        }
        else if (Nodes && c.node != 0)
        {
            const bool subgoal = has_layers(Rows) && goal_op_level(c.op) != 0;
            const u32 targets = goal_targets(c, n);
            (subgoal ? t.subgoal_entities : t.goal_entities) += (c.node & k_node_counts) ? n : 0u;
            t.targets += targets;
            t.goal_targets += subgoal ? 0u : targets;
            t.flags |= has_part_cell(c) ? k_graph_part_targets : 0u;
        }
    }
    else if (has_layers(Rows) && history_cell_nodes(c))
    {
        t.history_targets += n;
        if (c.node == k_own_target)
            t.targets += n;
    }
}

/// Adds the `n` literals of the part_cell of goal cell `c` to the targets.
template<u32 Rows>
MYMYR_HD void accumulate_part(GraphTotals& t, const Cell& c, u32 n)
{
    t.targets += n;
    t.goal_targets += has_layers(Rows) && goal_op_level(c.op) != 0 ? 0u : n;
}

/// Adds the literals of the part_cells of `list`, which accumulate_cell has left out (k_graph_part_targets).
template<u32 Rows>
MYMYR_HD_COLD void accumulate_parts(GraphTotals& t, const InstanceView& v, const RowInput& in, const CellList& list)
{
    t.flags &= ~k_graph_part_targets;
    for (u32 i = 0; i < list.count; ++i)
        if (const Cell& c = list.cells[i]; carries_goal_node(c) && has_part_cell(c))
            accumulate_part<Rows>(t, c,
                                  goal_cell_count<Rows, true>(v, part_cell<Rows>(c, list), goal_words(v, in), in));
}

/// The totals of a graph with no cell accumulated yet.
MYMYR_HD GraphTotals empty_totals()
{
    GraphTotals t;
    t.tuples = 0;
    t.args = 0;
    t.entities = 0;
    t.flags = 0;
    t.targets = 0;
    t.goal_entities = 0;
    t.actions = 0;
    t.virtuals = 0;
    t.subgoal_entities = 0;
    t.history_steps = 0;
    t.history_targets = 0;
    t.goal_targets = 0;
    return t;
}

/// The entities of a graph: the objects, the auxiliary entity if there is one, the goal, subgoal, action, history
/// step, history target and virtual entities. `Rows` without k_row_layers: the graph has no subgoal layers or history
/// steps.
template<u32 Rows>
MYMYR_HD u32 entity_count(const GraphTotals& t, const InstanceView& v)
{
    u32 n = v.num_objects + ((t.flags & k_graph_auxiliary) ? 1u : 0u) + t.goal_entities + t.actions + t.virtuals;
    if (has_layers(Rows))
        n += t.subgoal_entities + t.history_steps + t.history_targets;
    return n;
}

/// Completes the totals once every cell of the graph is accumulated: the entities and the bad-row flags. The lanes of a
/// group share the words of the checks and all call this together with the same totals.
template<u32 Rows, class Group = SoloGroup>
MYMYR_HD_HOT void finish_totals(GraphTotals& t, const InstanceView& v, const RowInput& in, const Group& grp = {})
{
    t.entities = entity_count<Rows>(t, v);
    if (any_bit_from_group(grp, in.atoms, v.words, v.fluent_slots) ||
        (in.derived && any_bit_from_group(grp, in.derived, v.derived_words, v.derived_slots)))
        t.flags |= k_graph_bad_row;
    if constexpr (has_previous(Rows))
        if ((in.previous && any_bit_from_group(grp, in.previous, v.words, v.fluent_slots)) ||
            (in.previous_derived && any_bit_from_group(grp, in.previous_derived, v.derived_words, v.derived_slots)))
            t.flags |= k_graph_bad_row;
    if (has_foreign_goal_bits_group(grp, v, in))
        t.flags |= k_graph_bad_goal;
    if (has_row_constants<Rows>(in) && has_bad_constants<Rows>(v, in))
        t.flags |= k_graph_bad_constants;
    if (has_layers(Rows) && in.layers)
    {
        if (has_foreign_layer_bits_group(grp, v, in.layers->subgoals))
            t.flags |= k_graph_bad_layers;
        if (has_foreign_layer_bits_group(grp, v, in.layers->history.masks))
            t.flags |= k_graph_bad_history;
    }
    if (has_omitted_bits_group(grp, v, in, has_layers(Rows) && in.layers ? &in.layers->subgoals : nullptr,
                               has_layers(Rows) && in.layers ? &in.layers->history.masks : nullptr))
        t.flags |= k_graph_omitted_literal;
}

/// Whether the context has predicate virtual nodes.
MYMYR_HD bool has_virtual_nodes(const InstanceView& v) { return v.relation_virtual != nullptr; }

/// The sizes of one graph. With `cell_counts` non-null it also writes the counts of the instance's cells: one entry
/// per cell, in the order of cell_list(v, given) (one entry per cell, not one per relation; the relation of entry i is
/// the relation of the list's cell i).
/// Atom words past the instance's `words` are never read. With predicate virtual nodes `virtual_scratch` must hold
/// v.num_virtual words (it is overwritten); the totals then count the predicates that have a tuple. The expansion rows
/// of the graph are checked (check_actions, which writes the rows' `starts`): a violation sets k_graph_bad_action_order
/// or k_graph_bad_action_label, and the counts of the action cells are then meaningless.
template<u32 Rows, bool Nodes = true>
MYMYR_HD_HOT GraphTotals count_graph(const InstanceView& v, const RowInput& in, u32* cell_counts,
                                 u32* virtual_scratch = nullptr)
{
    GraphTotals t = empty_totals();
    if (has_layers(Rows) && in.layers)
        t.history_steps = in.layers->history.masks.layers;
    const bool virtual_nodes = has_virtual_nodes(v) && virtual_scratch;
    if (virtual_nodes)
        for (u32 p = 0; p < v.num_virtual; ++p)
            virtual_scratch[p] = 0;
    t.flags |= in.actions.count ? check_actions(v, in.actions) : 0u;
    const CellList list = cell_list<Rows>(v, in);
    const u32 num_cells = list.count;
    const Cell* cells = list.cells;
    for (u32 i = 0; i < num_cells; ++i)
    {
        const Cell& c = cells[i];
        const u32 n = cell_count<Rows>(v, c, in);
        if (cell_counts)
            cell_counts[i] = n;
        accumulate_cell<Rows, Nodes>(t, v, c, n);
        if (virtual_nodes && cell_present(c, n))
        {
            const u32 p = v.relation_virtual[c.relation];
            if (p != k_no_virtual)
                virtual_scratch[p] = 1;
        }
    }
    if (Nodes && (t.flags & k_graph_part_targets))
        accumulate_parts<Rows>(t, v, in, list);
    if (virtual_nodes)
        for (u32 p = 0; p < v.num_virtual; ++p)
            t.virtuals += virtual_scratch[p];
    finish_totals<Rows>(t, v, in);
    return t;
}

/// count_graph with the cells shared among the lanes of a group: lane l counts the cells l, l + size(), ... and the
/// partial totals are summed, so every lane returns the totals count_graph returns. The count of cell i is reported to
/// `sink(i, cell, n)` by the lane that counted it. The graph's expansion rows are not read (a graph with expansion
/// rows is counted by count_graph). With predicate virtual nodes `virtual_scratch` (v.num_virtual words, shared by the
/// lanes) is overwritten. The group may be a part of a warp; all of its lanes call this function together. The levels
/// of a row with subgoal layers are bound (bind_levels, by the same group) before the call.
template<u32 Rows, bool Nodes = true, class Group, class Sink>
MYMYR_HD GraphTotals count_graph_group_into(const Group& grp, const InstanceView& v, const RowInput& in,
                                            const Sink& sink, u32* virtual_scratch)
{
    const u32 lane = grp.lane(), lanes = grp.size();
    GraphTotals t = empty_totals();
    if (has_layers(Rows) && in.layers)
        t.history_steps = in.layers->history.masks.layers;
    const bool virtual_nodes = has_virtual_nodes(v) && virtual_scratch;
    if (virtual_nodes)
    {
        grp.sync();
        for (u32 p = lane; p < v.num_virtual; p += lanes)
            virtual_scratch[p] = 0;
        grp.sync();
    }
    const CellList list = cell_list<Rows>(v, in);
    // a second round over the cells counts their part_cells, in the same code
    Cell part;
    bool parts = false;
    for (u32 i = 0;; ++i)
    {
        if (i == list.count)
        {
            if (!Nodes || !(t.flags & k_graph_part_targets))
                break;
            t.flags &= ~k_graph_part_targets;
            parts = true;
            i = 0;
        }
        const Cell* cell = list.cells + i;
        if (Nodes && parts)
        {
            if (i % lanes != lane || !carries_goal_node(*cell) || !has_part_cell(*cell))
                continue;
            part = part_cell<Rows>(*cell, list);
            cell = &part;
        }
        const Cell& c = *cell;
        u32 n = 0;
        bool mine = i % lanes == lane;
        if (counted_by_group(c, in))
        {
            // the lanes share the cell's words; lane 0 reports it
            const u64* words = c.op == static_cast<u32>(CellOp::Fluent) ? in.atoms : in.derived;
            u32 own = 0;
            for (u32 w = (c.a >> 6) + lane; w <= ((c.b - 1u) >> 6); w += lanes)
                own += popcount64(range_word(words, w, c.a, c.b));
            n = grp.sum(own);
            mine = lane == 0;
        }
        else if (mine)
            n = cell_count<Rows, Nodes>(v, c, in);
        if (!mine)
            continue;
        if (Nodes && parts)
        {
            accumulate_part<Rows>(t, c, n);
            continue;
        }
        sink(i, c, n);
        accumulate_cell<Rows, Nodes>(t, v, c, n);
        if (virtual_nodes && cell_present(c, n))
        {
            const u32 p = v.relation_virtual[c.relation];
            if (p != k_no_virtual)
                store_shared(virtual_scratch[p], 1);  // the relations of a predicate may be other lanes' cells
        }
    }
    if (virtual_nodes)
    {
        grp.sync();
        for (u32 p = lane; p < v.num_virtual; p += lanes)
            t.virtuals += virtual_scratch[p];
    }
    t.tuples = grp.sum(t.tuples);
    t.args = grp.sum(t.args);
    t.targets = grp.sum(t.targets);
    t.goal_targets = grp.sum(t.goal_targets);
    t.goal_entities = grp.sum(t.goal_entities);
    t.actions = grp.sum(t.actions);
    t.virtuals = grp.sum(t.virtuals);
    if constexpr (has_layers(Rows))
    {
        t.subgoal_entities = grp.sum(t.subgoal_entities);
        t.history_targets = grp.sum(t.history_targets);
    }
    t.flags = grp.bit_or(t.flags);
    finish_totals<Rows>(t, v, in, grp);
    return t;
}

/// count_graph_group writing the count of cell i to cell_counts[i] (not null).
template<u32 Rows, bool Nodes = true, class Group>
MYMYR_HD GraphTotals count_graph_group(const Group& grp, const InstanceView& v, const RowInput& in, u32* cell_counts,
                                       u32* virtual_scratch = nullptr)
{
    return count_graph_group_into<Rows, Nodes>(
        grp, v, in, [cell_counts](u32 i, const Cell&, u32 n) { cell_counts[i] = n; }, virtual_scratch);
}

/// The totals of a graph from the counts of its cells, `count(i, cell)` for the cell i of cell_list(v, in), without
/// counting the cells again. The goal, subgoal, action and history targets and entities, the history steps and the
/// auxiliary flag are set; `entities` and `virtuals` are not (a fill needs neither).
template<u32 Rows, bool Nodes = true, class CountOf>
MYMYR_HD GraphTotals totals_from_counts(const InstanceView& v, const RowInput& in, const CountOf& count)
{
    GraphTotals t = empty_totals();
    if (has_layers(Rows) && in.layers)
        t.history_steps = in.layers->history.masks.layers;
    const CellList list = cell_list<Rows>(v, in);
    for (u32 i = 0; i < list.count; ++i)
        accumulate_cell<Rows, Nodes>(t, v, list.cells[i], count(i, list.cells[i]));
    if (Nodes && (t.flags & k_graph_part_targets))
        accumulate_parts<Rows>(t, v, in, list);
    return t;
}

/// The virtual rank of every predicate in this graph: `rank[p]` for virtual index p is the number of used predicates
/// below it if p has a tuple in the graph, else k_no_virtual. `cell_counts` are the counts of count_graph (null: they are
/// recounted). Returns the number of used predicates. `rank` holds v.num_virtual words.
template<u32 Rows>
MYMYR_HD u32 virtual_ranks(const InstanceView& v, const RowInput& in, const u32* cell_counts, u32* rank)
{
    const u32 P = v.num_virtual;
    for (u32 p = 0; p < P; ++p)
        rank[p] = 0;
    const CellList list = cell_list<Rows>(v, in);
    for (u32 i = 0; i < list.count; ++i)
    {
        const u32 p = v.relation_virtual[list.cells[i].relation];
        if (p == k_no_virtual || rank[p])
            continue;
        if (cell_present(list.cells[i], cell_counts ? cell_counts[i] : cell_count<Rows>(v, list.cells[i], in)))
            rank[p] = 1;
    }
    u32 used = 0;
    for (u32 p = 0; p < P; ++p)
    {
        const u32 flag = rank[p];
        rank[p] = flag ? used : k_no_virtual;
        used += flag;
    }
    return used;
}

/// Where graphs write: pointers to the batch arrays.
template<class I>
struct GraphOut
{
    u64 graphs;                // G
    I* num_objects;            // [G]
    I* relation_counts;        // [G, R] indexed (g, r) in both layouts; null: not stored
    I* relation_offsets;       // [G * R + 1] in segment order
    I* relation_arg_offsets;   // [G * R + 1] in segment order
    I* relation_args;
    u8* entity_role;           // [E]; null: not stored (together with entity_ref)
    I* entity_ref;             // [E]
    u8* goal_complete = nullptr;  // [G]; null: not stored
    I* target_offsets = nullptr;  // [G + 1]; null: no target arrays (they are stored together)
    I* target_entity = nullptr;   // [T] the graphs' target entities (goal, subgoal, action, history), in entity order
    u8* target_group = nullptr;   // [T] the group code of each target
    I* history_offsets = nullptr;  // [G + 1]; null: no history arrays (they are stored together)
    I* history_entity = nullptr;   // [S] the history step entities of the graphs, in step order
    i32* history_dt = nullptr;     // [S] the dt of each step
    // The values of the numeric tuples, one array of the two (null: not stored): the k-th numeric tuple of the batch, taking
    // the tuples of the numeric cells in segment order, has its value at index k. `numeric_block` is the number of
    // tuples before the first numeric relation in the relation-major layout (the numeric segments follow all others).
    f32* numeric_f32 = nullptr;
    f64* numeric_f64 = nullptr;
    u64 numeric_block = 0;
};

/// The segment of cell (g, r) among the G * R cells of a batch with R relations: g * R + r graph-major, r * G + g
/// relation-major.
MYMYR_HD u64 cell_segment(bool relation_major, u64 g, u32 r, u64 G, u32 R)
{
    return relation_major ? static_cast<u64>(r) * G + g : g * R + r;
}

/// The group codes of targets (TargetGroup in schema.hpp) and the role of goal entities (EntityRole::Goal).
inline constexpr u8 k_target_group_goal = 0;
inline constexpr u8 k_target_group_subgoal = 1;
inline constexpr u8 k_target_group_action = 2;
inline constexpr u8 k_target_group_history = 3;
inline constexpr u8 k_role_goal = 2;
/// The codes of the first part of the goals and of the subgoals in the two tables (EntityRole, TargetGroup).
inline constexpr u8 k_role_goal_parts = 9;
inline constexpr u8 k_role_subgoal_parts = 15;
inline constexpr u8 k_target_group_goal_parts = 5;
inline constexpr u8 k_target_group_subgoal_parts = 11;

/// The first entity of each block of a graph past its objects and auxiliary entity (batch-global ids): the goal
/// entities, the subgoal entities, the action entities, the history step entities, the history target entities and the
/// virtual entities, in this order.
struct EntityBlocks
{
    u64 goal;
    u64 subgoal;
    u64 action;
    u64 history_step;
    u64 history_target;
    u64 virtual_nodes;
};

template<u32 Rows>
MYMYR_HD EntityBlocks entity_blocks(const InstanceView& v, const GraphTotals& totals, u64 entity_base)
{
    EntityBlocks blocks;
    blocks.goal = entity_base + v.num_objects + ((totals.flags & k_graph_auxiliary) ? 1u : 0u);
    blocks.subgoal = blocks.goal + totals.goal_entities;
    blocks.action = blocks.subgoal + (has_layers(Rows) ? totals.subgoal_entities : 0u);
    blocks.history_step = blocks.action + totals.actions;
    blocks.history_target = blocks.history_step + (has_layers(Rows) ? totals.history_steps : 0u);
    blocks.virtual_nodes = blocks.history_target + (has_layers(Rows) ? totals.history_targets : 0u);
    return blocks;
}

/// Writes num_objects[g], goal_complete[g] and target_offsets[g] (when stored; `target_base` is the batch position of
/// the graph's first target).
template<class I>
MYMYR_HD void fill_graph_header(const InstanceView& v, const RowInput& in, u64 g, u64 target_base,
                                const GraphOut<I>& out)
{
    out.num_objects[g] = static_cast<I>(v.num_objects);
    if (out.goal_complete)
        out.goal_complete[g] = static_cast<u8>(goal_is_complete(v, in));
    if (out.target_offsets)
        out.target_offsets[g] = static_cast<I>(target_base);
}

/// Writes the entities [begin, end) of the graph's objects (role and reference) from `entity_base` on, unless the entity
/// arrays are not stored.
template<class I>
MYMYR_HD void fill_objects(u32 begin, u32 end, u64 entity_base, const GraphOut<I>& out)
{
    if (!out.entity_role)
        return;
    u8* role = out.entity_role + entity_base;
    I* ref = out.entity_ref + entity_base;
    for (u32 o = begin; o < end; ++o)
    {
        role[o] = k_role_object;
        ref[o] = static_cast<I>(o);
    }
}

/// Writes the auxiliary entity, which follows the `num_objects` objects of the graph from `entity_base` on.
template<class I>
MYMYR_HD void fill_auxiliary_entity(u32 num_objects, u64 entity_base, const GraphOut<I>& out)
{
    if (!out.entity_role)
        return;
    out.entity_role[entity_base + num_objects] = k_role_auxiliary;
    out.entity_ref[entity_base + num_objects] = static_cast<I>(-1);
}

/// The graph's header (fill_graph_header), its objects, then the auxiliary entity if `auxiliary`
/// (totals.flags & k_graph_auxiliary). The goal and action entities that follow are written with their tuples
/// (fill_cell_at), the virtual entities by fill_virtual_entities.
template<class I>
MYMYR_HD_HOT void fill_entities(const InstanceView& v, const RowInput& in, bool auxiliary, u64 g, u64 entity_base,
                                u64 target_base, const GraphOut<I>& out)
{
    fill_graph_header<I>(v, in, g, target_base, out);
    fill_objects<I>(0, v.num_objects, entity_base, out);
    if (auxiliary)
        fill_auxiliary_entity<I>(v.num_objects, entity_base, out);
}

/// Writes history_offsets[g] (`history_base` is the batch position of the graph's first history step) and, for each
/// used step j of the graph, its entity at `blocks.history_step` + j (role and reference unless the entity arrays are
/// not stored) and its entry of history_entity and history_dt. Does nothing without history arrays.
template<class Group, class I>
MYMYR_HD void fill_history_entities_group(const Group& grp, const RowInput& in, const EntityBlocks& blocks, u64 g,
                                          u64 history_base, const GraphOut<I>& out)
{
    if (!out.history_offsets)
        return;
    if (grp.lane() == 0)
        out.history_offsets[g] = static_cast<I>(history_base);
    if (!in.layers)
        return;
    const HistoryRows& h = in.layers->history;
    for (u32 j = grp.lane(); j < h.masks.layers; j += grp.size())
    {
        const u64 entity = blocks.history_step + j;
        out.history_entity[history_base + j] = static_cast<I>(entity);
        out.history_dt[history_base + j] = h.dt[j];
        if (out.entity_role)
        {
            out.entity_role[entity] = k_role_history;
            out.entity_ref[entity] = static_cast<I>(h.first + j);
        }
    }
}

template<class I>
MYMYR_HD void fill_history_entities(const RowInput& in, const EntityBlocks& blocks, u64 g, u64 history_base,
                                    const GraphOut<I>& out)
{
    fill_history_entities_group(SoloGroup{}, in, blocks, g, history_base, out);
}

/// Writes the virtual entity of predicate `p` if it has a rank: at `blocks.virtual_nodes` + its rank, with the
/// predicate's key relation as reference. `rank` is the result of virtual_ranks.
template<class I>
MYMYR_HD void fill_virtual_entity(const InstanceView& v, const EntityBlocks& blocks, const u32* rank, u32 p,
                                  const GraphOut<I>& out)
{
    if (!out.entity_role || rank[p] == k_no_virtual)
        return;
    const u64 entity = blocks.virtual_nodes + rank[p];
    out.entity_role[entity] = k_role_predicate_virtual;
    out.entity_ref[entity] = static_cast<I>(v.virtual_relation[p]);
}

/// Writes the virtual entities of a graph: one per predicate with a rank (fill_virtual_entity).
template<class I>
MYMYR_HD void fill_virtual_entities(const InstanceView& v, const EntityBlocks& blocks, const u32* rank,
                                    const GraphOut<I>& out)
{
    for (u32 p = 0; p < v.num_virtual; ++p)
        fill_virtual_entity<I>(v, blocks, rank, p, out);
}

/// The "no predicate slot" value of the `pred` argument of the tuple writers, and the "no auxiliary slot" value of their
/// `auxiliary` argument.
inline constexpr u64 k_no_entity = ~u64{0};

/// The entity of the nullary tuples of a graph whose entities start at `entity_base`: the auxiliary entity, which
/// follows the graph's objects, or k_no_entity when nullary tuples have no argument.
MYMYR_HD u64 auxiliary_entity(const InstanceView& v, u64 entity_base)
{
    return v.nullary_auxiliary ? entity_base + v.num_objects : k_no_entity;
}

/// Writes the entity ids of the `n` objects with the instance-local ids `row` to `dst`.
template<class I>
MYMYR_HD void emit_entities(I* dst, const i32* row, u64 n, u64 entity_base)
{
    // On the host a round of this loop is one vector and one cycle, but two cycles where its code crosses a cache line.
    // With two vectors in a round its speed does not depend on where the code lies.
#if !defined(__CUDACC__)
#pragma GCC unroll 8
#endif
    for (u64 i = 0; i < n; ++i)
        dst[i] = static_cast<I>(entity_base + static_cast<u64>(row[i]));
}

/// Writes the entity ids of one tuple of `arity` >= 1 objects, `row` holding their instance-local ids, to `dst` and
/// returns the position after it.
template<class I>
MYMYR_HD I* emit_tuple(I* dst, const i32* row, u32 arity, u64 entity_base)
{
    switch (arity)
    {
        case 1:
            dst[0] = static_cast<I>(entity_base + static_cast<u64>(row[0]));
            return dst + 1;
        case 2:
            dst[0] = static_cast<I>(entity_base + static_cast<u64>(row[0]));
            dst[1] = static_cast<I>(entity_base + static_cast<u64>(row[1]));
            return dst + 2;
        case 3:
            dst[0] = static_cast<I>(entity_base + static_cast<u64>(row[0]));
            dst[1] = static_cast<I>(entity_base + static_cast<u64>(row[1]));
            dst[2] = static_cast<I>(entity_base + static_cast<u64>(row[2]));
            return dst + 3;
        default:
            for (u32 k = 0; k < arity; ++k)
                *dst++ = static_cast<I>(entity_base + static_cast<u64>(row[k]));
            return dst;
    }
}

/// Writes one tuple of a state cell to `dst`: the predicate entity `pred` (unless k_no_entity), then the objects (the
/// entity `auxiliary` for a nullary predicate, unless k_no_entity); returns the position after it.
template<class I>
MYMYR_HD I* emit_state_tuple(I* dst, const i32* row, u32 arity, u64 entity_base, u64 auxiliary, u64 pred)
{
    if (pred != k_no_entity)
        *dst++ = static_cast<I>(pred);
    if (arity == 0)
    {
        if (auxiliary != k_no_entity)
            *dst++ = static_cast<I>(auxiliary);
        return dst;
    }
    return emit_tuple<I>(dst, row, arity, entity_base);
}

/// The arity of a state cell that fill_cell_of instantiates for: 0 to 4 objects, or any other (k_any_arity, the arity
/// read from the cell).
inline constexpr u32 k_any_arity = ~u32{0};

/// Writes the tuples of a state cell of K objects (K == k_any_arity: `arity` objects): the tuple of a row of instance-local
/// object ids is, optionally behind the predicate entity `pred`, the entity ids of its objects (the entity `auxiliary`
/// for a nullary predicate, nothing if it is k_no_entity). The arity is a template argument so that the loops over the
/// tuples have no per-tuple dispatch.
template<class I, u32 K, bool Pred>
struct StateTupleWriter
{
    u64 entity_base;
    u64 auxiliary;
    u64 pred;
    u32 arity;  // the cell's objects, read when K == k_any_arity

    /// Writes one tuple at `dst` and returns the position after it.
    MYMYR_HD I* operator()(I* dst, const i32* row) const
    {
        if constexpr (Pred)
            *dst++ = static_cast<I>(pred);
        if constexpr (K == 0)
        {
            if (auxiliary != k_no_entity)
                *dst++ = static_cast<I>(auxiliary);
        }
        else if constexpr (K == k_any_arity)
        {
            if (arity == 0)
            {
                if (auxiliary != k_no_entity)
                    *dst++ = static_cast<I>(auxiliary);
            }
            else
                for (u32 k = 0; k < arity; ++k)
                    *dst++ = static_cast<I>(entity_base + static_cast<u64>(row[k]));
        }
        else
            for (u32 k = 0; k < K; ++k)
                dst[k] = static_cast<I>(entity_base + static_cast<u64>(row[k]));
        if constexpr (K != 0 && K != k_any_arity)
            dst += K;
        return dst;
    }
};

/// Writes the tuples of the bits `bits` of word `w` of a fluent or derived cell, in ascending slot order, from `dst` on;
/// `table` holds the objects of each slot (rows of `stride` entries). Returns the position after them.
template<class I, u32 K, bool Pred>
MYMYR_HD I* emit_word_tuples(const StateTupleWriter<I, K, Pred>& write, const i32* table, u64 stride, u32 w, u64 bits,
                             I* dst)
{
    while (bits)
    {
        const u64 s = static_cast<u64>(w) * 64u + lowest_bit64(bits);
        bits &= bits - 1u;
        dst = write(dst, table + s * stride);
    }
    return dst;
}

/// Writes the arguments of the tuples of cell `c` in this graph to `dst` for a state cell of K objects (K ==
/// k_any_arity: of c.logical_arity objects); with Pred each tuple starts with the entity `pred`. Returns the number of
/// tuples.
template<class I, u32 K, bool Pred>
MYMYR_HD u32 fill_cell_of(const InstanceView& v, const Cell& c, const RowInput& in, u64 entity_base, u64 auxiliary,
                          u64 pred, I* dst)
{
    const u64 A = v.max_arity;
    const StateTupleWriter<I, K, Pred> write{entity_base, auxiliary, pred, K == k_any_arity ? c.logical_arity : K};
    u32 n = 0;
    if (c.op == static_cast<u32>(CellOp::Static))
    {
        n = c.b - c.a;
        const i32* row = v.static_args + static_cast<u64>(c.a) * A;
        if constexpr (!Pred && K != 0 && K != k_any_arity)
        {
            if (A == K)
            {
                emit_entities(dst, row, static_cast<u64>(n) * K, entity_base);
                return n;
            }
        }
        for (u32 s = 0; s < n; ++s, row += A)
            dst = write(dst, row);
        return n;
    }
    const bool fluent = c.op == static_cast<u32>(CellOp::Fluent);
    const u64* words = fluent ? in.atoms : in.derived;
    const i32* table = fluent ? v.slot_args : v.derived_args;
    if (!words || c.a >= c.b)
        return 0;
    for (u32 w = c.a >> 6; w <= ((c.b - 1u) >> 6); ++w)
    {
        u64 bits = range_word(words, w, c.a, c.b);
        while (bits)
        {
            const u64 s = static_cast<u64>(w) * 64u + lowest_bit64(bits);
            bits &= bits - 1u;
            ++n;
            dst = write(dst, table + s * A);
        }
    }
    return n;
}

template<class I, bool Pred>
MYMYR_HD u32 fill_cell_dispatch(const InstanceView& v, const Cell& c, const RowInput& in, u64 entity_base,
                                u64 auxiliary, u64 pred, I* dst)
{
    switch (c.logical_arity)
    {
    case 0: return fill_cell_of<I, 0, Pred>(v, c, in, entity_base, auxiliary, pred, dst);
    case 1: return fill_cell_of<I, 1, Pred>(v, c, in, entity_base, auxiliary, pred, dst);
    case 2: return fill_cell_of<I, 2, Pred>(v, c, in, entity_base, auxiliary, pred, dst);
    case 3: return fill_cell_of<I, 3, Pred>(v, c, in, entity_base, auxiliary, pred, dst);
    case 4: return fill_cell_of<I, 4, Pred>(v, c, in, entity_base, auxiliary, pred, dst);
    default: return fill_cell_of<I, k_any_arity, Pred>(v, c, in, entity_base, auxiliary, pred, dst);
    }
}

/// Writes the arguments of the tuples of cell `c` in this graph to `dst`, in tuple order, and returns the number of
/// tuples (the cell's count). Object ids become entity ids by adding `entity_base`; the tuple of a nullary cell is
/// the entity `auxiliary`; each tuple starts with the entity `pred` unless it is k_no_entity. Writes count * c.arity
/// entries; the caller places `dst`.
template<class I>
MYMYR_HD u32 fill_cell(const InstanceView& v, const Cell& c, const RowInput& in, u64 entity_base, u64 auxiliary,
                       u64 pred, I* dst)
{
    if (pred == k_no_entity)
        return fill_cell_dispatch<I, false>(v, c, in, entity_base, auxiliary, pred, dst);
    return fill_cell_dispatch<I, true>(v, c, in, entity_base, auxiliary, pred, dst);
}

// ------------------------------------------------------------------------------------------------ numeric lane

/// How a row stores its numeric values (ContextView::numeric_storage): one IEEE double per word, or two int32 per word
/// (slot 2k in the low half of word k).
inline constexpr u32 k_numeric_storage_f64 = 0;
inline constexpr u32 k_numeric_storage_i32 = 1;

MYMYR_HD f64 f64_from_bits(u64 bits)
{
#if defined(__CUDA_ARCH__)
    return __longlong_as_double(static_cast<long long>(bits));
#else
    return std::bit_cast<f64>(bits);
#endif
}

/// The value of numeric slot `slot` in the numeric words of a row; NaN (the undefined value) without words.
MYMYR_HD f64 numeric_slot_value(const u64* words, u32 storage, u32 slot)
{
    if (!words)
        return f64_from_bits(0x7FF8000000000000ULL);
    if (storage == k_numeric_storage_i32)
        return static_cast<f64>(static_cast<i32>(static_cast<u32>(words[slot >> 1] >> ((slot & 1u) * 32u))));
    return f64_from_bits(words[slot]);
}

/// A value rounded to the nearest float (ties to even), the same on the host and the device.
MYMYR_HD f32 numeric_to_f32(f64 value)
{
#if defined(__CUDA_ARCH__)
    return __double2float_rn(value);
#else
    return static_cast<f32>(value);
#endif
}

/// Writes the arguments of the tuples of numeric cell `c` to `dst` (the objects of each slot's function term as entity
/// ids; the entity `auxiliary` for a nullary function) and, if the batch stores numeric values, the values of the
/// tuples from index `first_value` of the numeric values on. Returns the number of tuples (the cell's count).
template<class I>
MYMYR_HD u32 fill_numeric_cell(const InstanceView& v, const Cell& c, const RowInput& in, u64 entity_base, u64 auxiliary,
                               const GraphOut<I>& out, u64 first_value, I* dst)
{
    const u32 n = c.b - c.a;
    const u64 A = v.max_arity;
    const i32* const slot_args = v.numeric_args + numeric_arg_row(v) * A;
    for (u32 k = 0; k < n; ++k)
        dst = emit_state_tuple<I>(dst, slot_args + static_cast<u64>(c.a + k) * A, c.logical_arity, entity_base,
                                  auxiliary, k_no_entity);
    if (out.numeric_f64)
        for (u32 k = 0; k < n; ++k)
            out.numeric_f64[first_value + k] = numeric_slot_value(in.numeric, v.numeric_storage, c.a + k);
    else if (out.numeric_f32)
        for (u32 k = 0; k < n; ++k)
            out.numeric_f32[first_value + k] = numeric_to_f32(numeric_slot_value(in.numeric, v.numeric_storage, c.a + k));
    return n;
}

/// Writes what follows the node of a tuple of a goal cell of K objects (K == k_any_arity: of `arity` objects) to `dst`:
/// the predicate entity `pred` (unless k_no_entity), then the entity ids of the objects `row`, for a nullary predicate
/// the entity `auxiliary` (unless k_no_entity). Returns the position after it.
template<class I, u32 K>
MYMYR_HD_HOT I* emit_goal_tuple(I* dst, const i32* row, u32 arity, u64 entity_base, u64 auxiliary, u64 pred)
{
    if (pred != k_no_entity)
        *dst++ = static_cast<I>(pred);
    if constexpr (K == 0)
    {
        if (auxiliary != k_no_entity)
            *dst++ = static_cast<I>(auxiliary);
    }
    else if constexpr (K == k_any_arity)
    {
        if (arity == 0)
        {
            if (auxiliary != k_no_entity)
                *dst++ = static_cast<I>(auxiliary);
        }
        else
            for (u32 k = 0; k < arity; ++k)
                *dst++ = static_cast<I>(entity_base + static_cast<u64>(row[k]));
    }
    else
    {
        for (u32 k = 0; k < K; ++k)
            dst[k] = static_cast<I>(entity_base + static_cast<u64>(row[k]));
        dst += K;
    }
    return dst;
}

/// Writes the tuples of a goal cell of K objects (K == k_any_arity: of `arity` objects) to `dst`, one per call with
/// the objects of the tuple; `n` counts them. With goal nodes (Node) each tuple starts with its goal entity, the ids
/// `first_node`, `first_node + 1`, ... in tuple order; emit_goal_tuple writes the rest.
template<class I, u32 K, bool Node>
struct GoalTupleWriter
{
    I* dst;
    u32 n;
    u32 arity;
    u64 entity_base, auxiliary, first_node, pred;

    MYMYR_HD_HOT void operator()(const i32* row)
    {
        if constexpr (Node)
            *dst++ = static_cast<I>(first_node + n);
        ++n;
        dst = emit_goal_tuple<I, K>(dst, row, arity, entity_base, auxiliary, pred);
    }
};

/// fill_goal_cell_of for a cell with constant literals to merge (`r`, its constant_range, is not empty). Kept out of
/// line: the goal cells without constant literals are the common ones.
template<class I, u32 K, bool Node, u32 Rows>
MYMYR_HD_COLD u32 fill_goal_cell_merged(const InstanceView& v, const Cell& c, const RowInput& in, const GoalWords& g,
                                        const ConstantRange& r, GoalTupleWriter<I, K, Node> emit)
{
    const u64 A = v.max_arity;
    const i32* table = goal_op_derived(c.op) ? v.derived_args : v.slot_args;
    const ConstantRows& constants = r.rows;
    u32 k = r.first;
    const u32 last = r.last;
    const bool check = !r.listed || placement_applies<Rows>(v, in);
    // the next constant literal the cell lists (k == last: none is left)
    auto next_constant = [&]
    {
        if (check)
            while (k < last && !range_listed<Rows>(v, c, g, in, r, k))
                ++k;
    };
    next_constant();
    if (const GoalCellWords<Rows> words = goal_cell_words<Rows>(c, g, in); words.mask)
        for (u32 w = c.a >> 6; w <= ((c.b - 1u) >> 6); ++w)
        {
            u64 bits = words.word(w);
            while (bits)
            {
                const u64 s = static_cast<u64>(w) * 64u + lowest_bit64(bits);
                bits &= bits - 1u;
                const i32* row = table + s * A;
                while (k < last && tuple_before(constants.row(k) + k_constant_objects, row, emit.arity))
                {
                    emit(constants.row(k++) + k_constant_objects);
                    next_constant();
                }
                emit(row);
            }
        }
    for (; k < last; next_constant())
        emit(constants.row(k++) + k_constant_objects);
    return emit.n;
}

/// Writes the arguments of the tuples of goal cell `c` in this graph to `dst` for a goal cell of K objects (K ==
/// k_any_arity: of c.logical_arity objects), with goal nodes when Node, and returns the number of tuples: the
/// cell's mask tuples (ascending slots) merged with the constant literals it lists, in lexicographic order of their
/// objects. With goal nodes each tuple starts with its goal entity, the ids `first_node`,
/// `first_node + 1`, ... in tuple order. A predicate entity `pred` (unless k_no_entity) follows it; the tuple of a
/// nullary predicate ends with the entity `auxiliary` (unless k_no_entity). Writes count * c.arity entries.
template<class I, u32 K, bool Node, u32 Rows>
MYMYR_HD u32 fill_goal_cell_of(const InstanceView& v, const Cell& c, const RowInput& in, u64 entity_base,
                               u64 auxiliary, u64 first_node, u64 pred, I* dst)
{
    const GoalWords g = goal_words(v, in);
    GoalTupleWriter<I, K, Node> emit{dst, 0, K == k_any_arity ? c.logical_arity : K, entity_base, auxiliary,
                                     first_node, pred};
    if (const ConstantRange r = constant_range<Rows>(c, g, in); r.first != r.last)
        return fill_goal_cell_merged<I, K, Node, Rows>(v, c, in, g, r, emit);
    // the cell's mask tuples alone
    const u64 A = v.max_arity;
    const i32* table = goal_op_derived(c.op) ? v.derived_args : v.slot_args;
    if (const GoalCellWords<Rows> words = goal_cell_words<Rows>(c, g, in); words.mask)
        for (u32 w = c.a >> 6; w <= ((c.b - 1u) >> 6); ++w)
            for (u64 bits = words.word(w); bits; bits &= bits - 1u)
                emit(table + (static_cast<u64>(w) * 64u + lowest_bit64(bits)) * A);
    return emit.n;
}

template<class I, bool Node, u32 Rows>
MYMYR_HD u32 fill_goal_cell_dispatch(const InstanceView& v, const Cell& c, const RowInput& in, u64 entity_base,
                                     u64 auxiliary, u64 first_node, u64 pred, I* dst)
{
    switch (c.logical_arity)
    {
    case 0: return fill_goal_cell_of<I, 0, Node, Rows>(v, c, in, entity_base, auxiliary, first_node, pred, dst);
    case 1: return fill_goal_cell_of<I, 1, Node, Rows>(v, c, in, entity_base, auxiliary, first_node, pred, dst);
    case 2: return fill_goal_cell_of<I, 2, Node, Rows>(v, c, in, entity_base, auxiliary, first_node, pred, dst);
    case 3: return fill_goal_cell_of<I, 3, Node, Rows>(v, c, in, entity_base, auxiliary, first_node, pred, dst);
    case 4: return fill_goal_cell_of<I, 4, Node, Rows>(v, c, in, entity_base, auxiliary, first_node, pred, dst);
    default:
        return fill_goal_cell_of<I, k_any_arity, Node, Rows>(v, c, in, entity_base, auxiliary, first_node, pred,
                                                             dst);
    }
}

/// Writes the arguments of the tuples of goal cell `c` in this graph to `dst`, in lexicographic order of their objects,
/// and returns the number of tuples: the cell's mask tuples (ascending slots) merged with its constant rows (the
/// instance's goal only). For a GoalMode::PlainNode cell each tuple starts with its goal entity, the ids
/// `first_node`, `first_node + 1`, ... in tuple order. A predicate entity `pred` (unless k_no_entity) follows it.
/// Writes count * c.arity entries. `AnyArity` leaves out the code for the single arities.
template<class I, u32 Rows, bool AnyArity = false>
MYMYR_HD u32 fill_goal_cell(const InstanceView& v, const Cell& c, const RowInput& in, u64 entity_base, u64 auxiliary,
                            u64 first_node, u64 pred, I* dst)
{
    const bool node = goal_op_mode(c.op) == GoalMode::PlainNode;
    if constexpr (AnyArity)
        return node ? fill_goal_cell_of<I, k_any_arity, true, Rows>(v, c, in, entity_base, auxiliary, first_node,
                                                                    pred, dst)
                    : fill_goal_cell_of<I, k_any_arity, false, Rows>(v, c, in, entity_base, auxiliary, first_node,
                                                                     pred, dst);
    if (node)
        return fill_goal_cell_dispatch<I, true, Rows>(v, c, in, entity_base, auxiliary, first_node, pred, dst);
    return fill_goal_cell_dispatch<I, false, Rows>(v, c, in, entity_base, auxiliary, first_node, pred, dst);
}

/// The nodes of the literals of node cell `c` in this graph, one after the other: `step` writes the next literal's
/// objects, reference and truth. The slot literals ascend with their objects, and the constant literals are merged into
/// them. `Words`: where the slot literals are read (GoalCellWords, or HorizonGoalWords of horizon.hpp).
template<u32 Rows, class Words = GoalCellWords<Rows>>
struct GoalNodeWalk
{
    const InstanceView& v;
    const Cell& c;
    const RowInput& in;
    GoalWords goal;
    Words words;
    ConstantRange constants;
    const i32* table;
    const u64* state;
    const u64* previous;  // read with previous states only
    u64 bits = 0;
    u32 w = 0, words_end = 0;
    u32 k = 0;          // the next constant literal
    u32 layer_row = 0;  // the first constant literal of the cell's level
    // the literal of the last step
    const i32* objects = nullptr;
    i32 ref = 0;
    bool satisfied = false;
    bool changed = false;  // since the previous state

    MYMYR_HD GoalNodeWalk(const InstanceView& view, const Cell& cell, const RowInput& input)
        : GoalNodeWalk(view, cell, input, goal_cell_words<Rows>(cell, goal_words(view, input), input))
    {
    }
    MYMYR_HD GoalNodeWalk(const InstanceView& view, const Cell& cell, const RowInput& input, const Words& cell_words)
        : v(view), c(cell), in(input), goal(goal_words(view, input)), words(cell_words),
          constants(constant_range<Rows, true>(cell, goal, input)),
          table(goal_op_derived(cell.op) ? view.derived_args : view.slot_args),
          state(goal_op_derived(cell.op) ? input.derived : input.atoms),
          previous(goal_op_derived(cell.op) ? input.previous_derived : input.previous)
    {
        if (words.mask)
        {
            w = words.first_word;
            words_end = words.last_word + 1u;
            bits = words.word(w);
        }
        k = constants.first;
        if (constants.first != constants.last && goal_op_level(cell.op) > 1u)
        {
            const i32 layer = static_cast<i32>(goal_op_level(cell.op) - 1u);
            layer_row = constant_lower_bound(constants.rows, &layer, 1);
        }
        skip_constants();
    }

    MYMYR_HD void skip_constants()
    {
        while (k < constants.last && !constant_listed<Rows>(v, c, goal, in, constants.rows.row(k)))
            ++k;
    }

    MYMYR_HD bool step()
    {
        while (bits == 0 && w + 1u < words_end)
            bits = words.word(++w);
        const i32* row = nullptr;
        u32 slot = 0;
        if (bits != 0)
        {
            slot = w * 64u + lowest_bit64(bits);
            row = table + static_cast<u64>(slot) * v.max_arity;
        }
        const i32* constant = k < constants.last ? constants.rows.row(k) : nullptr;
        if (constant && (!row || tuple_before(constant + k_constant_objects, row, c.logical_arity)))
        {
            objects = constant + k_constant_objects;
            ref = -2 - static_cast<i32>(k - layer_row);
            satisfied = constant_holds(v, constant, c.logical_arity);
            changed = false;
            ++k;
            skip_constants();
            return true;
        }
        if (!row)
            return false;
        bits &= bits - 1u;
        const bool negative = goal_op_negative(c.op);
        objects = row;
        ref = literal_key(slot, goal_op_level(c.op), goal_op_derived(c.op), negative);
        satisfied = (state && ((state[slot >> 6] >> (slot & 63u)) & 1u) != 0) != negative;
        if constexpr (has_previous(Rows))
            changed = (previous && ((previous[slot >> 6] >> (slot & 63u)) & 1u) != 0) != (satisfied != negative);
        return true;
    }
};

/// Where the goal, subgoal, action and history nodes of a graph go: the blocks, the number of nodes that the tuples of
/// the cells have made so far (the cells are filled in relation order, so the running count is the position among the
/// graph's entities of that kind), the positions of the next targets in the target arrays (of the actions and the
/// history, of the first ones), and the virtual rank of each predicate (null without virtual nodes).
///
/// A fill that writes the cells of one graph on several lanes gives each lane a cursor that passes all cells, whoever
/// writes them, with their counts from count_graph (advance_cursor): the positions are exclusive prefix sums over the
/// graph's cells in cell order, so the lanes need no communication. The goal cells with nodes are not among them:
/// fill_goal_runs has positions of its own.
struct FillCursor
{
    EntityBlocks blocks;
    u64 goal_target_at = 0;     // the next target among the goal's nodes: they are the graph's first targets
    u64 subgoal_target_at = 0;  // the next one among the nodes of the subgoal levels
    u64 action_targets = 0;
    u64 history_target_at = 0;
    const u32* rank = nullptr;
    u64 goals_written = 0;
    u64 subgoals_written = 0;
    u64 actions_written = 0;
    u64 history_written = 0;
    u64 numeric_at = 0;  // the index of the next numeric value in the batch's numeric values
    u32 dealt = 0;       // the goal literals that a lane of a group passes before its next one (fill_goal_cell_group)
};

/// The targets among the `nodes` nodes that the cells of a kind (the target group code `group`) make.
MYMYR_HD u32 targets_among(const InstanceView& v, u32 group, u32 nodes)
{
    return ((v.untargeted >> group) & 1u) != 0 ? 0u : nodes;
}

/// The cursor at the start of a graph with the sizes `totals` whose targets start at `target_base`. The targets follow
/// the order of the entities: the last ones are those of the history, before them those of the actions.
template<u32 Rows>
MYMYR_HD FillCursor fill_cursor(const InstanceView& v, const GraphTotals& totals, u64 entity_base, u64 target_base,
                                u64 numeric_base)
{
    FillCursor cursor;
    cursor.blocks = entity_blocks<Rows>(v, totals, entity_base);
    cursor.goal_target_at = target_base;
    cursor.subgoal_target_at = target_base + totals.goal_targets;
    cursor.history_target_at =
        target_base + totals.targets -
        (has_layers(Rows) ? targets_among(v, k_target_group_history, totals.history_targets) : 0u);
    cursor.action_targets = cursor.history_target_at - targets_among(v, k_target_group_action, totals.actions);
    cursor.numeric_at = numeric_base;
    return cursor;
}

/// The predicate entity of the tuples of relation `relation` in this graph: k_no_entity if the relation has no predicate
/// slot.
MYMYR_HD u64 predicate_entity(const InstanceView& v, const FillCursor& cursor, u32 relation)
{
    if (!cursor.rank)
        return k_no_entity;
    const u32 p = v.relation_virtual[relation];
    if (p == k_no_virtual || cursor.rank[p] == k_no_virtual)
        return k_no_entity;
    return cursor.blocks.virtual_nodes + cursor.rank[p];
}

/// Writes the rows [begin, begin + n) of one action schema as the tuples of an action cell with nodes: for each row,
/// its action entity (`first` + the row's position) and the first K objects of its binding (rows of `label_width`
/// entries) as entity ids, the entity's role and reference (its canonical index: index[k], or the row without `index`),
/// and with Targets its target entry.
template<class I, u32 K, bool Targets>
MYMYR_HD void emit_action_rows(I* dst, const i32* binding, u32 label_width, u32 n, u32 begin, const i32* index,
                               u64 first, u64 entity_base, u8* role, I* ref, I* target_entity, u8* target_group)
{
    for (u32 k = 0; k < n; ++k, binding += label_width, dst += 1 + K)
    {
        dst[0] = static_cast<I>(first + k);
        for (u32 j = 0; j < K; ++j)
            dst[1 + j] = static_cast<I>(entity_base + static_cast<u64>(binding[j]));
        role[k] = k_role_action;
        ref[k] = index ? static_cast<I>(index[k]) : static_cast<I>(begin + k);
        if constexpr (Targets)
        {
            target_entity[k] = static_cast<I>(first + k);
            target_group[k] = k_target_group_action;
        }
    }
}

template<class I, bool Targets>
MYMYR_HD void emit_action_rows_of(u32 arity, I* dst, const i32* binding, u32 label_width, u32 n, u32 begin,
                                  const i32* index, u64 first, u64 entity_base, u8* role, I* ref, I* target_entity,
                                  u8* target_group)
{
    switch (arity)
    {
    case 0:
        emit_action_rows<I, 0, Targets>(dst, binding, label_width, n, begin, index, first, entity_base, role,
                                      ref, target_entity, target_group);
        break;
    case 1:
        emit_action_rows<I, 1, Targets>(dst, binding, label_width, n, begin, index, first, entity_base, role,
                                      ref, target_entity, target_group);
        break;
    case 2:
        emit_action_rows<I, 2, Targets>(dst, binding, label_width, n, begin, index, first, entity_base, role,
                                      ref, target_entity, target_group);
        break;
    case 3:
        emit_action_rows<I, 3, Targets>(dst, binding, label_width, n, begin, index, first, entity_base, role,
                                      ref, target_entity, target_group);
        break;
    case 4:
        emit_action_rows<I, 4, Targets>(dst, binding, label_width, n, begin, index, first, entity_base, role,
                                      ref, target_entity, target_group);
        break;
    default:
        for (u32 k = 0; k < n; ++k, binding += label_width)
        {
            *dst++ = static_cast<I>(first + k);
            dst = emit_tuple<I>(dst, binding, arity, entity_base);
            role[k] = k_role_action;
            ref[k] = index ? static_cast<I>(index[k]) : static_cast<I>(begin + k);
            if constexpr (Targets)
            {
                target_entity[k] = static_cast<I>(first + k);
                target_group[k] = k_target_group_action;
            }
        }
    }
}

/// Writes the tuples of an action cell without nodes to `dst`: for each distinct ground action, in ascending order of
/// the binding, its objects, or for a schema without parameters the graph's auxiliary entity (no entry if nullary
/// tuples have no auxiliary slot). Returns the number of tuples.
template<class I>
MYMYR_HD_COLD u32 fill_bare_action_cell(const InstanceView& v, const Cell& c, const ActionRows& a, u64 entity_base,
                                        I* dst)
{
    const u64 auxiliary = auxiliary_entity(v, entity_base);
    ActionRuns runs;
    action_runs_begin(runs, c, v.action_schemas, a);
    u32 n = 0;
    for (u32 row = 0; action_runs_next(runs, row); ++n)
    {
        if (c.logical_arity != 0)
            dst = emit_tuple<I>(dst, a.binding + static_cast<u64>(row) * a.label_width, c.logical_arity, entity_base);
        else if (auxiliary != k_no_entity)
            *dst++ = static_cast<I>(auxiliary);
    }
    return n;
}

/// Writes the tuples of action cell `c` in this graph to `dst`: for each distinct ground action, in ascending order of
/// the binding, its entity (the next action entity of the graph; without nodes none, fill_bare_action_cell) and its
/// objects; writes the action entities (role and reference) and their target entries too. Returns the number of tuples.
/// Writes count * c.arity entries.
template<class I>
MYMYR_HD u32 fill_action_cell(const InstanceView& v, const Cell& c, const RowInput& in, u64 entity_base,
                              FillCursor& cursor, const GraphOut<I>& out, I* dst)
{
    const ActionRows& a = in.actions;
    if (a.count == 0)
        return 0;
    if (c.node == 0)
        return fill_bare_action_cell<I>(v, c, a, entity_base, dst);
    const u32 arity = c.logical_arity;
    const bool target = c.node == k_own_target;
    const u64 first = cursor.blocks.action + cursor.actions_written;
    u32 n = 0;
    if (c.b - c.a == 1u && out.entity_role && (!target || out.target_entity))
    {
        // the cell's rows are the rows of its one schema: consecutive, in the order of the entities
        const u32 schema = v.action_schemas[c.a];
        const u32 begin = a.starts[schema];
        n = a.starts[schema + 1u] - begin;
        const i32* binding = a.binding + static_cast<u64>(begin) * a.label_width;
        u8* role = out.entity_role + first;
        I* ref = out.entity_ref + first;
        const i32* index = a.index ? a.index + begin : nullptr;
        if (target)
        {
            const u64 at = cursor.action_targets + cursor.actions_written;
            emit_action_rows_of<I, true>(arity, dst, binding, a.label_width, n, begin, index, first, entity_base,
                                         role, ref, out.target_entity + at, out.target_group + at);
        }
        else
            emit_action_rows_of<I, false>(arity, dst, binding, a.label_width, n, begin, index, first, entity_base,
                                          role, ref, nullptr, nullptr);
    }
    else
    {
        ActionRuns runs;
        action_runs_begin(runs, c, v.action_schemas, a);
        u32 row = 0;
        while (action_runs_next(runs, row))
        {
            const u64 entity = first + n;
            *dst++ = static_cast<I>(entity);
            if (arity)
                dst = emit_tuple<I>(dst, a.binding + static_cast<u64>(row) * a.label_width, arity, entity_base);
            if (out.entity_role)
            {
                out.entity_role[entity] = k_role_action;
                out.entity_ref[entity] = a.index ? static_cast<I>(a.index[row]) : static_cast<I>(row);
            }
            if (target && out.target_entity)
            {
                const u64 at = cursor.action_targets + cursor.actions_written + n;
                out.target_entity[at] = static_cast<I>(entity);
                out.target_group[at] = k_target_group_action;
            }
            ++n;
        }
    }
    cursor.actions_written += n;
    return n;
}

/// Writes the tuples of history cell `c` in this graph to `dst`: for each used step in order, the literals of the
/// cell's predicate and sign in the step's mask, in ascending slot order, as [history node]? + [history step] +
/// [predicate]? + objects (the entity `auxiliary` for a nullary predicate, unless k_no_entity). With history nodes
/// the tuples start with the entities `first_node`, `first_node + 1`, ...; step j is the entity `first_step + j`.
/// Returns the number of tuples. Writes count * c.arity entries.
template<class I>
MYMYR_HD u32 fill_history_cell(const InstanceView& v, const Cell& c, const RowInput& in, u64 entity_base, u64 auxiliary,
                               u64 first_node, u64 first_step, u64 pred, I* dst)
{
    const HistoryCellWords words = history_cell_words(c, in);
    if (!words.base)
        return 0;
    const bool node = history_cell_nodes(c);
    const u64 A = v.max_arity;
    const u32 arity = c.logical_arity;
    const i32* table = history_op_derived(c.op) ? v.derived_args : v.slot_args;
    u32 n = 0;
    for (u32 j = 0; j < words.steps; ++j)
        for (u32 w = words.first_word; w <= words.last_word; ++w)
        {
            u64 bits = words.word(j, w);
            while (bits)
            {
                const u64 slot = static_cast<u64>(w) * 64u + lowest_bit64(bits);
                bits &= bits - 1u;
                if (node)
                    *dst++ = static_cast<I>(first_node + n);
                *dst++ = static_cast<I>(first_step + j);
                if (pred != k_no_entity)
                    *dst++ = static_cast<I>(pred);
                if (arity != 0)
                    dst = emit_tuple<I>(dst, table + slot * A, arity, entity_base);
                else if (auxiliary != k_no_entity)
                    *dst++ = static_cast<I>(auxiliary);
                ++n;
            }
        }
    return n;
}

/// Writes the tuples of history action cell `c` in this graph to `dst`: for each used step in order whose action is of
/// one of the cell's schemas, [history node]? + [history step] + the action's objects (the entity `auxiliary` for a
/// schema without parameters, unless k_no_entity). Nodes and steps are numbered as in fill_history_cell. Returns the
/// number of tuples. Writes count * c.arity entries.
template<class I>
MYMYR_HD u32 fill_history_action_cell(const InstanceView& v, const Cell& c, const RowInput& in, u64 entity_base,
                                      u64 auxiliary, u64 first_node, u64 first_step, I* dst)
{
    if (!in.layers || !in.layers->history.action_schema)
        return 0;
    const HistoryRows& h = in.layers->history;
    const bool node = history_cell_nodes(c);
    const u32 arity = c.logical_arity;
    u32 n = 0;
    for (u32 j = 0; j < h.masks.layers; ++j)
    {
        if (!history_action_in_cell(v, c, h.action_schema[j]))
            continue;
        if (node)
            *dst++ = static_cast<I>(first_node + n);
        *dst++ = static_cast<I>(first_step + j);
        if (arity != 0)
            dst = emit_tuple<I>(dst, h.action_binding + static_cast<u64>(j) * h.action_width, arity, entity_base);
        else if (auxiliary != k_no_entity)
            *dst++ = static_cast<I>(auxiliary);
        ++n;
    }
    return n;
}

/// Writes the tuples of the history order cell in this graph to `dst`: (step j, step j + 1) for each pair of
/// consecutive used steps, step j being the entity `first_step + j`. Returns the number of tuples.
template<class I>
MYMYR_HD u32 fill_history_order_cell(const RowInput& in, u64 first_step, I* dst)
{
    const u32 n = history_order_cell_count(in);
    for (u32 j = 0; j < n; ++j)
    {
        *dst++ = static_cast<I>(first_step + j);
        *dst++ = static_cast<I>(first_step + j + 1u);
    }
    return n;
}

/// Writes a history cell (of literals, of actions or of the steps' order) of a graph and, with history nodes, the
/// entities of its tuples and their target entries (see fill_cell_at). Kept out of line: the cells of the other lanes
/// are the hot ones.
template<class I>
MYMYR_NOINLINE u32 fill_history_cell_at(const InstanceView& v, const Cell& c, const RowInput& in, u64 entity_base,
                                        u64 auxiliary, u64 graph_tuple, u64 pred, FillCursor& cursor,
                                        const GraphOut<I>& out, I* dst)
{
    const u64 first = cursor.blocks.history_target + cursor.history_written;
    const u64 step = cursor.blocks.history_step;
    const u32 n = is_history_action_op(c.op)
                      ? fill_history_action_cell<I>(v, c, in, entity_base, auxiliary, first, step, dst)
                  : is_history_order_op(c.op) ? fill_history_order_cell<I>(in, step, dst)
                                              : fill_history_cell<I>(v, c, in, entity_base, auxiliary, first, step, pred, dst);
    if (history_cell_nodes(c))
    {
        for (u32 k = 0; k < n; ++k)
        {
            const u64 entity = first + k;
            if (out.entity_role)
            {
                out.entity_role[entity] = k_role_history_target;
                out.entity_ref[entity] = static_cast<I>(graph_tuple + k);
            }
            if (c.node == k_own_target && out.target_entity)
            {
                out.target_entity[cursor.history_target_at + cursor.history_written + k] = static_cast<I>(entity);
                out.target_group[cursor.history_target_at + cursor.history_written + k] = k_target_group_history;
            }
        }
        cursor.history_written += n;
    }
    return n;
}

/// The cells of a run in one graph (the goal cells with the nodes of one node cell): where the tuples of its plain, its
/// satisfied and its unsatisfied cell go (null: the encoding has no such relation, or the cell has no tuple), and where
/// its nodes and its targets start.
template<class I>
struct GoalRun
{
    const Cell* nodes = nullptr;
    I* plain = nullptr;
    I* satisfied = nullptr;
    I* unsatisfied = nullptr;
    u64 entity = 0;
    u64 target = 0;
    u64 pred = k_no_entity;  // the predicate entity of the tuples
    u32 literals = 0;        // the nodes of the run
    u32 arity = 0;           // the encoded arity of the run's relations
};

/// Writes the literals of a run (K: the objects of its predicate, or k_any_arity): the node of each with its role, its
/// reference and its target entry, and its tuple in the plain relation and in the relation of its truth.
template<class I, u32 K>
struct GoalRunWriter
{
    const GraphOut<I>& out;
    GoalRun<I> run;
    u32 codes;          // node_codes
    u32 logical_arity;
    u64 entity_base, auxiliary;

    MYMYR_HD_HOT I* tuple(I* dst, u64 entity, const i32* objects) const
    {
        *dst++ = static_cast<I>(entity);
        return emit_goal_tuple<I, K>(dst, objects, logical_arity, entity_base, auxiliary, run.pred);
    }

    MYMYR_HD_HOT void node(u64 entity, bool satisfied, i32 ref) const
    {
        if (!out.entity_role)
            return;
        out.entity_role[entity] = static_cast<u8>(node_role(codes, satisfied));
        out.entity_ref[entity] = static_cast<I>(ref);
    }

    MYMYR_HD_HOT void target(u64 at, u64 entity, u32 group) const
    {
        if (!out.target_entity)
            return;
        out.target_entity[at] = static_cast<I>(entity);
        out.target_group[at] = static_cast<u8>(group);
    }

    /// The targets among the nodes of `holding` literals that hold and `failing` ones that do not.
    MYMYR_HD_HOT u32 targets(u32 holding, u32 failing) const
    {
        return (node_group(codes, true) != k_no_code ? holding : 0u) +
               (node_group(codes, false) != k_no_code ? failing : 0u);
    }

    /// The next literal: it holds or not, its reference, its objects.
    MYMYR_HD_HOT void operator()(bool satisfied, i32 ref, const i32* objects)
    {
        node(run.entity, satisfied, ref);
        if (const u32 group = node_group(codes, satisfied); group != k_no_code)
            target(run.target++, run.entity, group);
        if (run.plain)
            run.plain = tuple(run.plain, run.entity, objects);
        if (I* const part = satisfied ? run.satisfied : run.unsatisfied)
        {
            I* const end = tuple(part, run.entity, objects);
            if (satisfied)
                run.satisfied = end;
            else
                run.unsatisfied = end;
        }
        ++run.entity;
    }

    /// The literal with the number `at` in the run, of which `holding` before it hold.
    MYMYR_HD_HOT void literal(u32 at, u32 holding, bool satisfied, i32 ref, const i32* objects) const
    {
        const u64 entity = run.entity + at;
        const u32 failing = at - holding, group = node_group(codes, satisfied);
        node(entity, satisfied, ref);
        if (group != k_no_code)
            target(run.target + targets(holding, failing), entity, group);
        if (run.plain)
            tuple(run.plain + static_cast<u64>(at) * run.arity, entity, objects);
        if (I* const part = satisfied ? run.satisfied : run.unsatisfied)
            tuple(part + static_cast<u64>(satisfied ? holding : failing) * run.arity, entity, objects);
    }

    /// Writes the literals over the slots of word `w` of the node cell with the op `op`: the bits `bits`, of which
    /// those of `holding` hold; `table` has the objects of each slot (rows of `stride` entries).
    MYMYR_HD_HOT void word(u32 op, u32 w, u64 bits, u64 holding, const i32* table, u64 stride)
    {
        const i32 key = word_key(op, w);
        const i32* const rows = table + static_cast<u64>(w) * 64u * stride;
        for (; bits; bits &= bits - 1u)
        {
            const u32 bit = lowest_bit64(bits);
            (*this)(((holding >> bit) & 1u) != 0, key + literal_key(bit, 0, false, false), rows + bit * stride);
        }
    }

    /// The reference of the literal over the first slot of word `w` of the node cell with the op `op`.
    MYMYR_HD_HOT static i32 word_key(u32 op, u32 w)
    {
        return literal_key(w * 64u, goal_op_level(op), goal_op_derived(op), goal_op_negative(op));
    }
};

/// The words of a run: the slots of its literals (GoalCellWords of its node cell), and the state words that hold them.
template<u32 Rows>
struct GoalRunWords
{
    GoalCellWords<Rows> all;
    const i32* table;  // the objects of each slot
    const u64* state;
    u64 flip;          // all ones for negative literals: they hold iff their bit is clear

    MYMYR_HD GoalRunWords(const InstanceView& v, const Cell& nodes, const RowInput& in)
        : all(goal_cell_words<Rows>(nodes, goal_words(v, in), in)),
          table(goal_op_derived(nodes.op) ? v.derived_args : v.slot_args),
          state(goal_op_derived(nodes.op) ? in.derived : in.atoms), flip(goal_op_negative(nodes.op) ? ~u64{0} : u64{0})
    {
    }
    MYMYR_HD_HOT u64 holding(u32 w) const { return (state ? state[w] : u64{0}) ^ flip; }
};

/// fill_goal_run for a run with constant literals to merge. Kept out of line: they are rare.
template<class I, u32 Rows>
MYMYR_HD_COLD u64 fill_goal_run_merged(const InstanceView& v, const RowInput& in, const GoalRun<I>& run,
                                       u64 entity_base, u64 auxiliary, const GraphOut<I>& out)
{
    const Cell& nodes = *run.nodes;
    GoalRunWriter<I, k_any_arity> write{out, run, nodes.relation, nodes.logical_arity, entity_base, auxiliary};
    for (GoalNodeWalk<Rows> node(v, nodes, in); node.step();)
        write(node.satisfied, node.ref, node.objects);
    return write.run.target;
}

/// Whether the run may have constant literals to merge with its slots: the graph lists some at the run's level.
template<u32 Rows>
MYMYR_HD_HOT bool run_may_have_constants(const RowInput& in, const Cell& nodes)
{
    if (has_layers(Rows) && goal_op_level(nodes.op) != 0)
        return in.layers && in.layers->constants.count != 0;
    return in.goal_pos ? in.goal_constants.count != 0 : nodes.c != nodes.d;
}

/// Whether the run has constant literals to merge with its slots.
template<u32 Rows>
MYMYR_HD bool run_has_constants(const InstanceView& v, const RowInput& in, const Cell& nodes)
{
    if (!run_may_have_constants<Rows>(in, nodes))
        return false;
    const ConstantRange r = constant_range<Rows, true>(nodes, goal_words(v, in), in);
    return r.first != r.last;
}

template<class I, u32 K, u32 Rows>
MYMYR_HD_HOT u64 fill_goal_run_of(const InstanceView& v, const RowInput& in, const GoalRun<I>& run, u64 entity_base,
                                  u64 auxiliary, const GraphOut<I>& out)
{
    const Cell& nodes = *run.nodes;
    const GoalRunWords<Rows> words(v, nodes, in);
    if (!words.all.mask)
        return run.target;
    GoalRunWriter<I, K> write{out, run, nodes.relation, nodes.logical_arity, entity_base, auxiliary};
    for (u32 w = words.all.first_word; w <= words.all.last_word; ++w)
        if (const u64 bits = words.all.word(w))
            write.word(nodes.op, w, bits, words.holding(w), words.table, v.max_arity);
    return write.run.target;
}

/// Writes a run of a graph: the nodes of its literals, in lexicographic order of their objects, with their target
/// entries, and the tuples of its cells. Returns where the targets after those of the run start.
template<class I, u32 Rows>
MYMYR_HD_COLD u64 fill_goal_run(const InstanceView& v, const RowInput& in, const GoalRun<I>& run, u64 entity_base,
                                u64 auxiliary, const GraphOut<I>& out)
{
    if (run_has_constants<Rows>(v, in, *run.nodes))
        return fill_goal_run_merged<I, Rows>(v, in, run, entity_base, auxiliary, out);
    switch (run.nodes->logical_arity)
    {
    case 0: return fill_goal_run_of<I, 0, Rows>(v, in, run, entity_base, auxiliary, out);
    case 1: return fill_goal_run_of<I, 1, Rows>(v, in, run, entity_base, auxiliary, out);
    case 2: return fill_goal_run_of<I, 2, Rows>(v, in, run, entity_base, auxiliary, out);
    case 3: return fill_goal_run_of<I, 3, Rows>(v, in, run, entity_base, auxiliary, out);
    case 4: return fill_goal_run_of<I, 4, Rows>(v, in, run, entity_base, auxiliary, out);
    default: return fill_goal_run_of<I, k_any_arity, Rows>(v, in, run, entity_base, auxiliary, out);
    }
}

/// How the lanes of a group write `literals` goal literals over `words` mask words together. They share the words, each
/// lane one word per round, and a scan places its literals (true), or they deal the literals: every lane passes all
/// words and writes each `lanes`-th literal (false). The steps of the busiest lane decide, a word or a literal each:
/// with shared words about twice the mean of the lanes that have a word, dealt all the words and the mean of the lanes.
MYMYR_HD bool shares_goal_words(u32 literals, u32 words, u32 lanes)
{
    const u64 workers = words < lanes ? words : lanes;
    return 2u * u64{literals} < workers * words + literals * workers / lanes;
}

/// The lanes of a group write a run over many words together: they share the words, and a scan over the lanes' literals
/// (and those that hold among them) places each lane's nodes and tuples. Returns what fill_goal_run returns.
template<class I, u32 Rows, class Group>
MYMYR_HD u64 fill_goal_run_shared(const Group& grp, const InstanceView& v, const RowInput& in, const GoalRun<I>& run,
                                  const GoalRunWords<Rows>& words, u64 entity_base, u64 auxiliary,
                                  const GraphOut<I>& out)
{
    const Cell& nodes = *run.nodes;
    const u32 lane = grp.lane(), lanes = grp.size(), last = words.all.last_word;
    const GoalRunWriter<I, k_any_arity> start{out, run, nodes.relation, nodes.logical_arity, entity_base, auxiliary};
    u32 literals = 0, holding = 0;  // of the words before this round
    for (u32 first = words.all.first_word; first <= last; first += lanes)
    {
        const u32 w = first + lane;
        const u64 bits = w <= last ? words.all.word(w) : u64{0};
        const u64 holds = bits != 0 ? bits & words.holding(w) : u64{0};
        // at most 32 words of 64 literals: both counts fit in a half of the scanned word
        u32 total = 0;
        const u32 before = grp.exclusive_scan(popcount64(bits) | (popcount64(holds) << 16), total);
        const u32 all = literals + (before & 0xFFFFu), sat = holding + (before >> 16);
        literals += total & 0xFFFFu;
        holding += total >> 16;
        if (bits == 0)
            continue;
        GoalRunWriter<I, k_any_arity> write = start;
        write.run.entity += all;
        write.run.target += start.targets(sat, all - sat);
        if (run.plain)
            write.run.plain += static_cast<u64>(all) * run.arity;
        if (run.satisfied)
            write.run.satisfied += static_cast<u64>(sat) * run.arity;
        if (run.unsatisfied)
            write.run.unsatisfied += static_cast<u64>(all - sat) * run.arity;
        write.word(nodes.op, w, bits, holds, words.table, v.max_arity);
    }
    return run.target + start.targets(holding, literals - holding);
}

/// The lanes of a group write a run over few words together: every lane passes all of its literals and writes each
/// `lanes`-th one of the graph. `skip` is the number of literals before the lane's next one; it counts on over the
/// runs of the graph. Returns what fill_goal_run returns.
template<class I, u32 Rows, class Group>
MYMYR_HD u64 fill_goal_run_dealt(const Group& grp, const InstanceView& v, const GoalRun<I>& run,
                                 const GoalRunWords<Rows>& words, u64 entity_base, u64 auxiliary,
                                 const GraphOut<I>& out, u32& skip)
{
    const Cell& nodes = *run.nodes;
    const GoalRunWriter<I, k_any_arity> write{out, run, nodes.relation, nodes.logical_arity, entity_base, auxiliary};
    const u32 lanes = grp.size();
    u32 literals = 0, holding = 0;  // of the words before
    for (u32 w = words.all.first_word; w <= words.all.last_word; ++w)
    {
        u64 bits = words.all.word(w);
        if (bits == 0)
            continue;
        const u64 holds = bits & words.holding(w);
        const u32 n = popcount64(bits);
        u32 passed = 0;
        for (; skip < n; skip += lanes)
        {
            for (; passed < skip; ++passed)
                bits &= bits - 1u;
            const u32 bit = lowest_bit64(bits);
            const u64 below = (u64{1} << bit) - 1u;
            write.literal(literals + passed, holding + popcount64(holds & below), ((holds >> bit) & 1u) != 0,
                          write.word_key(nodes.op, w) + literal_key(bit, 0, false, false),
                          words.table + (static_cast<u64>(w) * 64u + bit) * v.max_arity);
        }
        skip -= n;
        literals += n;
        holding += popcount64(holds);
    }
    return run.target + write.targets(holding, literals - holding);
}

/// GoalRun in a context with previous states: also where the tuples of the relations of the added and the kept parts
/// go, by the class of their literals.
template<class I>
struct PartedRun : GoalRun<I>
{
    I* part[4] = {nullptr, nullptr, nullptr, nullptr};
};

/// How many literals of each class precede one.
struct ClassCounts
{
    u32 of[4] = {0, 0, 0, 0};

    [[nodiscard]] MYMYR_HD u32 sum(u32 classes) const
    {
        u32 n = 0;
        for (u32 cls = 0; cls < 4u; ++cls)
            n += ((classes >> cls) & 1u) != 0 ? of[cls] : 0u;
        return n;
    }
};

/// Writes one literal of a run in a context with previous states: its node with its role, its reference and its target
/// entry, and its tuples in the plain relation, in that of its truth and in that of its class. The places follow from
/// the literals before it, so the literals can be written in any order.
template<class I>
struct PartedRunWriter
{
    const GraphOut<I>& out;
    PartedRun<I> run;
    u64 entity_base, auxiliary;
    u32 codes, targets, logical_arity;
    bool subgoal;

    MYMYR_HD PartedRunWriter(const GraphOut<I>& arrays, const PartedRun<I>& cells, u64 base, u64 auxiliary_entity)
        : out(arrays), run(cells), entity_base(base), auxiliary(auxiliary_entity), codes(cells.nodes->relation),
          targets(target_classes(codes)), logical_arity(cells.nodes->logical_arity),
          subgoal(goal_op_level(cells.nodes->op) != 0)
    {
    }

    /// The code of part `part` of the goals among codes that have the undivided goal at `whole` and the parts from
    /// `first` on.
    MYMYR_HD static u8 part_code(u32 part, u32 whole, u32 first)
    {
        return static_cast<u8>(part == 0 ? whole : first + part - 1u);
    }

    MYMYR_HD void tuple(I* cell, u32 at, u64 entity, const i32* objects) const
    {
        if (!cell)
            return;
        I* dst = cell + static_cast<u64>(at) * run.arity;
        *dst++ = static_cast<I>(entity);
        emit_goal_tuple<I, k_any_arity>(dst, objects, logical_arity, entity_base, auxiliary, run.pred);
    }

    MYMYR_HD void operator()(u32 cls, const ClassCounts& before, i32 ref, const i32* objects) const
    {
        const u32 at = before.sum(k_all_classes);
        const u64 entity = run.entity + at;
        if (out.entity_role)
        {
            out.entity_role[entity] = part_code(class_role_part(codes, cls), subgoal ? k_role_subgoal : k_role_goal,
                                                subgoal ? k_role_subgoal_parts : k_role_goal_parts);
            out.entity_ref[entity] = static_cast<I>(ref);
        }
        if (out.target_entity && ((targets >> cls) & 1u) != 0)
        {
            const u64 slot = run.target + before.sum(targets);
            out.target_entity[slot] = static_cast<I>(entity);
            out.target_group[slot] =
                part_code(class_group_part(codes, cls), subgoal ? k_target_group_subgoal : k_target_group_goal,
                          subgoal ? k_target_group_subgoal_parts : k_target_group_goal_parts);
        }
        tuple(run.plain, at, entity, objects);
        const bool holds = ((k_holding_classes >> cls) & 1u) != 0;
        tuple(holds ? run.satisfied : run.unsatisfied, before.sum(holds ? k_holding_classes : 3u), entity, objects);
        tuple(run.part[cls], before.of[cls], entity, objects);
    }
};

/// fill_goal_run in a context with previous states, by the lanes of a group: every lane passes all literals of the run
/// and writes each `lanes`-th one of the graph (`skip`: fill_goal_run_dealt), but lane 0 alone those of a run with
/// constant literals to merge.
template<class I, u32 Rows, class Group>
MYMYR_HD u64 fill_parted_run(const Group& grp, const InstanceView& v, const RowInput& in, const PartedRun<I>& run,
                             u64 entity_base, u64 auxiliary, const GraphOut<I>& out, u32& skip)
{
    const Cell& nodes = *run.nodes;
    const PartedRunWriter<I> write(out, run, entity_base, auxiliary);
    ClassCounts before;
    if (run_has_constants<Rows>(v, in, nodes))
    {
        if (grp.lane() == 0)
            for (GoalNodeWalk<Rows> node(v, nodes, in); node.step();)
            {
                const u32 cls = goal_class(node.satisfied, node.changed);
                write(cls, before, node.ref, node.objects);
                ++before.of[cls];
            }
        return run.target + grp.sum(before.sum(write.targets));
    }
    const GoalCellWords<Rows> words = goal_cell_words<Rows>(nodes, goal_words(v, in), in);
    if (!words.mask)
        return run.target;
    const i32* const table = goal_op_derived(nodes.op) ? v.derived_args : v.slot_args;
    const u32 lanes = grp.size();
    for (u32 w = words.first_word; w <= words.last_word; ++w)
    {
        u64 bits = words.word(w);
        if (bits == 0)
            continue;
        u64 of[4];
        for (u32 cls = 0; cls < 4u; ++cls)
            of[cls] = bits & words.of_classes(w, 1u << cls);
        const u32 n = popcount64(bits);
        for (u32 passed = 0; skip < n; skip += lanes)
        {
            for (; passed < skip; ++passed)
                bits &= bits - 1u;
            const u32 bit = lowest_bit64(bits);
            const u64 below = (u64{1} << bit) - 1u;
            ClassCounts at = before;
            u32 mine = 0;
            for (u32 cls = 0; cls < 4u; ++cls)
            {
                at.of[cls] += popcount64(of[cls] & below);
                mine = ((of[cls] >> bit) & 1u) != 0 ? cls : mine;
            }
            const u32 slot = w * 64u + bit;
            write(mine, at, literal_key(slot, goal_op_level(nodes.op), goal_op_derived(nodes.op),
                                        goal_op_negative(nodes.op)),
                  table + static_cast<u64>(slot) * v.max_arity);
        }
        skip -= n;
        for (u32 cls = 0; cls < 4u; ++cls)
            before.of[cls] += popcount64(of[cls]);
    }
    return run.target + before.sum(write.targets);
}

/// The goal cells with nodes that a fill has passed: they lie in the cells [first, last) of its order, and the
/// arguments of the first one start at `args`.
struct GoalRunCells
{
    u32 first = 0, last = 0;
    u64 args = 0;

    /// Passes cell `i`, whose arguments start at `at`.
    MYMYR_HD void add(u32 i, u64 at)
    {
        if (last == 0)
        {
            first = i;
            args = at;
        }
        last = i + 1;
    }
};

/// The run of a fill: GoalRun, or PartedRun with previous states.
template<class I, bool Previous>
struct GoalRunOf
{
    using type = GoalRun<I>;
};
template<class I>
struct GoalRunOf<I, true>
{
    using type = PartedRun<I>;
};

/// Writes the runs of a graph, whose cells are among `cells`: `cell_at(i, n, dst)`, called for each of them in turn,
/// returns cell i of the fill's order (null: a cell that is none of `list`) with the number `n` of its tuples and the
/// place `dst` of their arguments. `cursor` is the fill's, whose goal and subgoal positions are those of the graph's
/// first nodes and targets. The lanes of the group write a run together (shares_goal_words), but lane 0 alone one with
/// constant literals.
template<class I, u32 Rows, class Group, class CellAt>
MYMYR_HD void fill_goal_runs(const Group& grp, const InstanceView& v, const CellList& list, const RowInput& in,
                             const GoalRunCells& cells, CellAt&& cell_at, u64 entity_base, u64 auxiliary,
                             const FillCursor& cursor, const GraphOut<I>& out)
{
    using Run = typename GoalRunOf<I, has_previous(Rows)>::type;
    Run run;
    u64 written[2] = {cursor.blocks.goal + cursor.goals_written, cursor.blocks.subgoal + cursor.subgoals_written};
    u64 target[2] = {cursor.goal_target_at, cursor.subgoal_target_at};
    u32 skip = grp.lane();
    for (u32 i = cells.first; i < cells.last; ++i)
    {
        I* dst = nullptr;
        u32 n = 0;
        const Cell* const cell = cell_at(i, n, dst);
        if (!cell || !carries_goal_node(*cell))
            continue;
        const Cell& c = *cell;
        const u32 level = has_layers(Rows) && goal_op_level(c.op) != 0 ? 1u : 0u;
        if (!run.nodes)
        {
            run.nodes = &node_cell_of(list, c);
            run.entity = written[level];
            run.target = target[level];
            run.pred = predicate_entity(v, cursor, c.relation);
            run.arity = c.arity;
        }
        const u32 nodes = (c.node & k_node_counts) ? n : 0u;
        run.literals += nodes;
        written[level] += nodes;
        if (n != 0)
        {
            const GoalMode mode = goal_op_mode(c.op);
            I** place = mode == GoalMode::Satisfied     ? &run.satisfied
                        : mode == GoalMode::Unsatisfied ? &run.unsatisfied
                                                        : &run.plain;
            if constexpr (has_previous(Rows))
                if (const u32 classes = goal_op_classes(c.op); classes != 0)
                    place = &run.part[lowest_bit64(classes)];  // an added or a kept part has a single class
            *place = dst;
        }
        if ((c.node & k_node_last) == 0)
            continue;
        if (run.literals != 0)
        {
            if constexpr (has_previous(Rows))
                target[level] = fill_parted_run<I, Rows>(grp, v, in, run, entity_base, auxiliary, out, skip);
            else if (grp.size() == 1)
                target[level] = fill_goal_run<I, Rows>(v, in, run, entity_base, auxiliary, out);
            else if (run_has_constants<Rows>(v, in, *run.nodes))
            {
                u32 targets = 0;
                if (grp.lane() == 0)
                    targets = static_cast<u32>(
                        fill_goal_run_merged<I, Rows>(v, in, run, entity_base, auxiliary, out) - run.target);
                target[level] += grp.sum(targets);
            }
            else
            {
                const GoalRunWords<Rows> words(v, *run.nodes, in);
                if (shares_goal_words(run.literals, words.all.last_word - words.all.first_word + 1u, grp.size()))
                    target[level] =
                        fill_goal_run_shared<I, Rows>(grp, v, in, run, words, entity_base, auxiliary, out);
                else
                    target[level] =
                        fill_goal_run_dealt<I, Rows>(grp, v, run, words, entity_base, auxiliary, out, skip);
            }
        }
        run = Run{};
    }
}

/// Writes a goal or subgoal cell of a graph and, for a PlainNode cell, the entities of its tuples and their target
/// entries (see fill_cell_at; AnyArity: fill_goal_cell). Kept out of line: the state cells are the hot ones.
template<class I, u32 Rows, bool AnyArity = false>
MYMYR_HD_COLD u32 fill_goal_cell_at(const InstanceView& v, const Cell& c, const RowInput& in, u64 entity_base,
                                     u64 auxiliary, u64 graph_tuple, u64 pred, FillCursor& cursor,
                                     const GraphOut<I>& out, I* dst)
{
    const bool subgoal = has_layers(Rows) && goal_op_level(c.op) != 0;
    const u64 first =
        subgoal ? cursor.blocks.subgoal + cursor.subgoals_written : cursor.blocks.goal + cursor.goals_written;
    const u32 n = fill_goal_cell<I, Rows, AnyArity>(v, c, in, entity_base, auxiliary, first, pred, dst);
    if (goal_op_mode(c.op) == GoalMode::PlainNode)
    {
        u64& at = subgoal ? cursor.subgoal_target_at : cursor.goal_target_at;
        for (u32 k = 0; k < n; ++k)
        {
            const u64 entity = first + k;
            if (out.entity_role)
            {
                out.entity_role[entity] = subgoal ? k_role_subgoal : k_role_goal;
                out.entity_ref[entity] = static_cast<I>(graph_tuple + k);
            }
            if (c.node == k_own_target && out.target_entity)
            {
                out.target_entity[at + k] = static_cast<I>(entity);
                out.target_group[at + k] = subgoal ? k_target_group_subgoal : k_target_group_goal;
            }
        }
        (subgoal ? cursor.subgoals_written : cursor.goals_written) += n;
        at += c.node == k_own_target ? n : 0u;
    }
    return n;
}

/// Writes an action, numeric, history or goal cell (Goals false: `c` is no goal cell) of a graph (see fill_cell_at).
/// Kept out of line: the fluent, derived and static cells are the hot ones.
template<class I, u32 Rows, bool Goals = true>
MYMYR_HD_COLD u32 fill_special_cell_at(const InstanceView& v, const Cell& c, const RowInput& in, u64 entity_base,
                                       u64 auxiliary, u64 graph_tuple, FillCursor& cursor, const GraphOut<I>& out,
                                       I* dst)
{
    if (is_action_op(c.op))
        return fill_action_cell<I>(v, c, in, entity_base, cursor, out, dst);
    if (is_numeric_op(c.op))
    {
        const u32 n = fill_numeric_cell<I>(v, c, in, entity_base, auxiliary, out, cursor.numeric_at, dst);
        cursor.numeric_at += n;
        return n;
    }
    [[maybe_unused]] const u64 pred = predicate_entity(v, cursor, c.relation);
    if constexpr (has_layers(Rows))
        if (!Goals || !is_goal_op(c.op))
            return fill_history_cell_at<I>(v, c, in, entity_base, auxiliary, graph_tuple, pred, cursor, out, dst);
    if constexpr (Goals)
        return fill_goal_cell_at<I, Rows>(v, c, in, entity_base, auxiliary, graph_tuple, pred, cursor, out, dst);
    return 0;
}

/// Writes one cell of a graph: its tuples' arguments to `dst` (like fill_cell, fill_goal_cell for a goal cell,
/// fill_history_cell for a history cell, fill_action_cell for an action cell and fill_numeric_cell for a numeric cell)
/// and, for a cell whose tuples make nodes (Cell::node), the entities of its tuples and their target entries.
/// `graph_tuple` is the index of the cell's first tuple among the graph's tuples in graph-major order, the sum of the
/// counts of the graph's cells before it (the `entity_ref` of its first target entity), whatever the layout. Returns
/// the number of tuples. A goal cell that carries_goal_node is written by fill_goal_runs instead.
template<class I, u32 Rows>
MYMYR_HD u32 fill_cell_at(const InstanceView& v, const Cell& c, const RowInput& in, u64 entity_base, u64 auxiliary,
                          u64 graph_tuple, FillCursor& cursor, const GraphOut<I>& out, I* dst)
{
    if (c.op > static_cast<u32>(CellOp::Static))
        return fill_special_cell_at<I, Rows>(v, c, in, entity_base, auxiliary, graph_tuple, cursor, out, dst);
    return fill_cell<I>(v, c, in, entity_base, auxiliary, predicate_entity(v, cursor, c.relation), dst);
}

/// The start of a graph's fill: its entities (the objects, the auxiliary entity, and the virtual entities, which need
/// the ranks of the predicates, computed into `scratch` from `cell_counts` (null: recounted)) and the cursor of the
/// entities that are written with its tuples. `scratch` must hold v.num_virtual words with predicate virtual nodes and
/// may be null otherwise.
template<class I, u32 Rows>
MYMYR_HD_HOT FillCursor begin_graph(const InstanceView& v, const RowInput& in, u64 g, u64 entity_base,
                                    const GraphTotals& totals, const GraphOut<I>& out, u64 target_base,
                                    const u32* cell_counts, u32* scratch, u64 history_base = 0, u64 numeric_base = 0)
{
    const bool auxiliary = (totals.flags & k_graph_auxiliary) != 0;
    fill_entities<I>(v, in, auxiliary, g, entity_base, target_base, out);
    FillCursor cursor = fill_cursor<Rows>(v, totals, entity_base, target_base, numeric_base);
    if constexpr (has_layers(Rows))
    {
        fill_history_entities<I>(in, cursor.blocks, g, history_base, out);
    }
    else if (out.history_offsets)
        out.history_offsets[g] = static_cast<I>(history_base);
    if (has_virtual_nodes(v) && scratch)
    {
        virtual_ranks<Rows>(v, in, cell_counts, scratch);
        cursor.rank = scratch;
        fill_virtual_entities<I>(v, cursor.blocks, scratch, out);
    }
    return cursor;
}

/// Writes graph `g` of a graph-major batch: num_objects[g]; its entities from `entity_base` on (the objects, then the
/// auxiliary entity if totals say the graph has one, the goal and action entities with their tuples, the virtual
/// entities); and, for its segments g*R .. g*R+R-1, the counts (unless out.relation_counts is null) and the offsets,
/// which start at `tuple_base` and `arg_base`, and the tuples' arguments. `totals` is count_graph's result for the same
/// graph; `target_base` is where the graph's targets start in the target arrays; `virtual_scratch` is as in count_graph.
/// The end entries of the offset arrays are the caller's. A loop over begin_graph and fill_cell_at: the cells of an
/// instance are sorted by relation, and the relations between them are empty. `CellArrays` false leaves the counts and
/// offsets of the segments to the caller (they follow from the cell counts alone).
template<class I, u32 Rows, bool CellArrays = true, bool Nodes = true>
MYMYR_HD void fill_graph(const InstanceView& v, const RowInput& given, u64 g, u64 tuple_base, u64 arg_base,
                         u64 entity_base, const GraphTotals& totals, const GraphOut<I>& out, u64 target_base = 0,
                         u32* virtual_scratch = nullptr, const u32* cell_counts = nullptr, u64 history_base = 0,
                         u64 numeric_base = 0)
{
    const RowInput& in = given;
    FillCursor cursor = begin_graph<I, Rows>(v, in, g, entity_base, totals, out, target_base, cell_counts,
                                             virtual_scratch, history_base, numeric_base);
    const u64 auxiliary = auxiliary_entity(v, entity_base);
    const u32 R = v.num_relations;
    const CellList list = cell_list<Rows>(v, in);
    const u32 num_cells = list.count;
    const Cell* cells = list.cells;
    I* counts = out.relation_counts ? out.relation_counts + g * R : nullptr;
    I* offsets = out.relation_offsets + g * R;
    I* arg_offsets = out.relation_arg_offsets + g * R;
    I* args_out = out.relation_args;
    u64 tuples = tuple_base;
    u64 args = arg_base;
    u32 r = 0;
    GoalRunCells runs;
    for (u32 i = 0; i < num_cells; ++i)
    {
        const Cell& c = cells[i];
        if constexpr (CellArrays)
        {
            for (; r < c.relation; ++r)
            {
                offsets[r] = static_cast<I>(tuples);
                arg_offsets[r] = static_cast<I>(args);
                if (counts)
                    counts[r] = static_cast<I>(0);
            }
            offsets[r] = static_cast<I>(tuples);
            arg_offsets[r] = static_cast<I>(args);
        }
        u32 n = 0;
        if (Nodes && carries_goal_node(c))
        {
            n = cell_counts ? cell_counts[i] : goal_cell_count<Rows>(v, c, goal_words(v, in), in);
            runs.add(i, args);
        }
        else
            n = is_action_op(c.op)
                    ? fill_action_cell<I>(v, c, in, entity_base, cursor, out, args_out + args)
                : has_layers(Rows) && cell_counts && cell_counts[i] == 0
                    ? 0u
                    : fill_cell_at<I, Rows>(v, c, in, entity_base, auxiliary, tuples - tuple_base, cursor, out,
                                            args_out + args);
        if constexpr (CellArrays)
            if (counts)
                counts[r] = static_cast<I>(n);
        tuples += n;
        args += static_cast<u64>(n) * c.arity;
        r = c.relation + 1;
    }
    if constexpr (Nodes)
    {
        u64 at = runs.args;
        const auto cell_at = [&](u32 i, u32& n, I*& dst)
        {
            n = cell_counts ? cell_counts[i] : cell_count<Rows>(v, cells[i], in);
            dst = args_out + at;
            at += static_cast<u64>(n) * cells[i].arity;
            return cells + i;
        };
        fill_goal_runs<I, Rows>(SoloGroup{}, v, list, in, runs, cell_at, entity_base, auxiliary, cursor, out);
    }
    if constexpr (CellArrays)
        for (; r < R; ++r)
        {
            offsets[r] = static_cast<I>(tuples);
            arg_offsets[r] = static_cast<I>(args);
            if (counts)
                counts[r] = static_cast<I>(0);
        }
}

/// Where the arguments of a relation-major cell go, read from the batch's scanned segment arrays: the segment's entry of
/// out.relation_arg_offsets.
template<class I>
struct ArrayArgPositions
{
    const GraphOut<I>& out;

    MYMYR_HD u64 args(u64 segment, u32 /*relation*/) const { return static_cast<u64>(out.relation_arg_offsets[segment]); }
    MYMYR_HD u64 numeric_before(u64 segment, u64 block) const
    {
        return static_cast<u64>(out.relation_offsets[segment]) - block;
    }
};

/// Writes graph `g` of a relation-major batch: like fill_graph, except that a cell's position is not computed from a
/// local prefix but given by `positions.args(segment, relation)`, the first argument of the cell's segment (see
/// ArrayArgPositions). The `entity_ref` of a goal entity is the same as in fill_graph. The counts, if stored, are [G, R]
/// indexed (g, r). `cell_counts` are the graph's cell counts from count_graph (null: they are recounted when virtual
/// nodes need them).
template<class I, class Positions, u32 Rows, bool Nodes = true>
MYMYR_HD void fill_graph_positioned(const InstanceView& v, const RowInput& in, u64 g, u64 entity_base,
                                    const GraphTotals& totals, const GraphOut<I>& out, const Positions& positions,
                                    u64 target_base, u32* virtual_scratch, const u32* cell_counts,
                                    u64 history_base = 0)
{
    FillCursor cursor = begin_graph<I, Rows>(v, in, g, entity_base, totals, out, target_base, cell_counts,
                                             virtual_scratch, history_base);
    const u64 auxiliary = auxiliary_entity(v, entity_base);
    const u32 R = v.num_relations;
    const CellList list = cell_list<Rows>(v, in);
    const u32 num_cells = list.count;
    const Cell* cells = list.cells;
    I* counts = out.relation_counts ? out.relation_counts + g * R : nullptr;
    u64 graph_tuple = 0;  // the tuples of the graph's cells before this one: the cells are filled in cell order
    u32 r = 0;
    GoalRunCells runs;
    // the tuples of goal cell i
    const auto goal_count = [&](u32 i, [[maybe_unused]] u64 segment)
    {
        if constexpr (requires { positions.count(segment); })
            return positions.count(segment);
        else
            return cell_counts ? cell_counts[i] : goal_cell_count<Rows>(v, cells[i], goal_words(v, in), in);
    };
    for (u32 i = 0; i < num_cells; ++i)
    {
        const Cell& c = cells[i];
        if (counts)
            for (; r < c.relation; ++r)
                counts[r] = static_cast<I>(0);
        const u64 segment = cell_segment(true, g, c.relation, out.graphs, R);
        I* dst = out.relation_args + positions.args(segment, c.relation);
        if (is_numeric_op(c.op))  // the numeric segments follow all others: their tuples are the numeric values in order
            cursor.numeric_at = positions.numeric_before(segment, out.numeric_block);
        u32 n = 0;
        if (Nodes && carries_goal_node(c))
        {
            n = goal_count(i, segment);
            runs.add(i, 0);
        }
        else
            n = is_action_op(c.op)
                    ? fill_action_cell<I>(v, c, in, entity_base, cursor, out, dst)
                : has_layers(Rows) && cell_counts && cell_counts[i] == 0
                    ? 0u
                    : fill_cell_at<I, Rows>(v, c, in, entity_base, auxiliary, graph_tuple, cursor, out, dst);
        graph_tuple += n;
        if (counts)
        {
            counts[c.relation] = static_cast<I>(n);
            r = c.relation + 1;
        }
    }
    if constexpr (Nodes)
    {
        const auto cell_at = [&](u32 i, u32& n, I*& dst) -> const Cell*
        {
            if (!carries_goal_node(cells[i]))
                return nullptr;
            const u64 segment = cell_segment(true, g, cells[i].relation, out.graphs, R);
            n = goal_count(i, segment);
            dst = out.relation_args + positions.args(segment, cells[i].relation);
            return cells + i;
        };
        fill_goal_runs<I, Rows>(SoloGroup{}, v, list, in, runs, cell_at, entity_base, auxiliary, cursor, out);
    }
    if (counts)
        for (; r < R; ++r)
            counts[r] = static_cast<I>(0);
}

/// Writes graph `g` of a relation-major batch with the cells' positions read from the scanned segment arrays
/// (out.relation_offsets and out.relation_arg_offsets at the cell's segment, scanned beforehand).
template<class I, u32 Rows, bool Nodes = true>
MYMYR_HD void fill_graph_relation_major(const InstanceView& v, const RowInput& given, u64 g, u64 entity_base,
                                        const GraphTotals& totals, const GraphOut<I>& out, u64 target_base = 0,
                                        u32* virtual_scratch = nullptr, const u32* cell_counts = nullptr,
                                        u64 history_base = 0)
{
    fill_graph_positioned<I, ArrayArgPositions<I>, Rows, Nodes>(v, given, g, entity_base, totals, out,
                                                                ArrayArgPositions<I>{out}, target_base,
                                                                virtual_scratch, cell_counts, history_base);
}

// ------------------------------------------------------------------------------------------------ lanes of a group

/// The cursor of a fill past a cell of `n` tuples: the entities the cell's tuples made. A fill that writes a cell on
/// one lane only advances every lane's cursor with this.
MYMYR_HD void advance_cursor(FillCursor& cursor, const Cell& c, u32 n)
{
    if (is_action_op(c.op))
        cursor.actions_written += c.node != 0 ? n : 0u;
    else if (is_numeric_op(c.op))
        cursor.numeric_at += n;
    else if (is_goal_op(c.op))
    {
        if (goal_op_mode(c.op) != GoalMode::PlainNode)
            return;
        const bool subgoal = goal_op_level(c.op) != 0;
        (subgoal ? cursor.subgoals_written : cursor.goals_written) += n;
        if (c.node == k_own_target)
            (subgoal ? cursor.subgoal_target_at : cursor.goal_target_at) += n;
    }
    else if (history_cell_nodes(c))
        cursor.history_written += n;
}

/// begin_graph for the lanes of a group: the lanes share the header, the objects and the virtual entities, and the
/// ranks of the virtual predicates (virtual_ranks into `scratch`, which the lanes share) are computed by lane 0, and
/// the history steps are split over the lanes (`history_base` is the position of the graph's first step).
template<class I, u32 Rows, class Group>
MYMYR_HD FillCursor begin_graph_group(const Group& grp, const InstanceView& v, const RowInput& in, u64 g,
                                      u64 entity_base, const GraphTotals& totals, const GraphOut<I>& out,
                                      u64 target_base, const u32* cell_counts, u32* scratch, u64 history_base = 0,
                                      u64 numeric_base = 0)
{
    const u32 lane = grp.lane(), lanes = grp.size();
    if (lane == 0)
        fill_graph_header<I>(v, in, g, target_base, out);
    for (u32 o = lane; o < v.num_objects; o += lanes)
        fill_objects<I>(o, o + 1, entity_base, out);
    if (lane == 0 && (totals.flags & k_graph_auxiliary))
        fill_auxiliary_entity<I>(v.num_objects, entity_base, out);
    FillCursor cursor = fill_cursor<Rows>(v, totals, entity_base, target_base, numeric_base);
    cursor.dealt = lane;
    if constexpr (has_layers(Rows))
    {
        fill_history_entities_group(grp, in, cursor.blocks, g, history_base, out);
    }
    else if (lane == 0 && out.history_offsets)
        out.history_offsets[g] = static_cast<I>(history_base);
    if (has_virtual_nodes(v) && scratch)
    {
        grp.sync();
        if (lane == 0)
            virtual_ranks<Rows>(v, in, cell_counts, scratch);
        grp.sync();
        cursor.rank = scratch;
        for (u32 p = lane; p < v.num_virtual; p += lanes)
            fill_virtual_entity<I>(v, cursor.blocks, scratch, p, out);
    }
    return cursor;
}

/// The tuples of a fluent, derived or static cell of K objects (K == k_any_arity: c.logical_arity) written by the lanes of
/// a group: the same tuples at the same places as fill_cell_of writes them, from `dst` on. The lanes share the words of
/// the cell's slot range (or its static rows), and a scan over the lanes' tuple counts places each lane's tuples.
template<class I, u32 K, bool Pred, class Group>
MYMYR_HD void fill_state_cell_group_of(const Group& grp, const InstanceView& v, const Cell& c, const RowInput& in,
                                       u64 entity_base, u64 auxiliary, u64 pred, I* dst)
{
    const u64 A = v.max_arity;
    const u32 lane = grp.lane(), lanes = grp.size();
    const StateTupleWriter<I, K, Pred> write{entity_base, auxiliary, pred, K == k_any_arity ? c.logical_arity : K};
    if (c.op == static_cast<u32>(CellOp::Static))
    {
        const i32* rows = v.static_args + static_cast<u64>(c.a) * A;
        for (u32 s = lane; s < c.b - c.a; s += lanes)
            write(dst + static_cast<u64>(s) * c.arity, rows + static_cast<u64>(s) * A);
        return;
    }
    const bool fluent = c.op == static_cast<u32>(CellOp::Fluent);
    const u64* words = fluent ? in.atoms : in.derived;
    const i32* table = fluent ? v.slot_args : v.derived_args;
    if (!words || c.a >= c.b)
        return;
    const u32 last = (c.b - 1u) >> 6;
    u64 written = 0;  // the cell's tuples before this round of words
    for (u32 first = c.a >> 6; first <= last; first += lanes)
    {
        const u32 w = first + lane;
        const u64 bits = w <= last ? range_word(words, w, c.a, c.b) : u64{0};
        u32 total = 0;
        const u32 before = grp.exclusive_scan(popcount64(bits), total);
        emit_word_tuples<I, K, Pred>(write, table, A, w, bits, dst + (written + before) * c.arity);
        written += total;
    }
}

template<class I, bool Pred, class Group>
MYMYR_HD void fill_state_cell_group_dispatch(const Group& grp, const InstanceView& v, const Cell& c, const RowInput& in,
                                             u64 entity_base, u64 auxiliary, u64 pred, I* dst)
{
    switch (c.logical_arity)
    {
    case 0: fill_state_cell_group_of<I, 0, Pred>(grp, v, c, in, entity_base, auxiliary, pred, dst); break;
    case 1: fill_state_cell_group_of<I, 1, Pred>(grp, v, c, in, entity_base, auxiliary, pred, dst); break;
    case 2: fill_state_cell_group_of<I, 2, Pred>(grp, v, c, in, entity_base, auxiliary, pred, dst); break;
    case 3: fill_state_cell_group_of<I, 3, Pred>(grp, v, c, in, entity_base, auxiliary, pred, dst); break;
    case 4: fill_state_cell_group_of<I, 4, Pred>(grp, v, c, in, entity_base, auxiliary, pred, dst); break;
    default: fill_state_cell_group_of<I, k_any_arity, Pred>(grp, v, c, in, entity_base, auxiliary, pred, dst);
    }
}

/// fill_goal_cell_at for the lanes of a group, for a cell of `n` tuples: the lanes write them together
/// (shares_goal_words), but lane 0 alone those of a cell with constant literals to merge. Where the lanes deal the
/// literals, they go on from one cell of the graph to the next (FillCursor::dealt).
template<class I, u32 Rows, class Group>
MYMYR_HD void fill_goal_cell_group(const Group& grp, const InstanceView& v, const Cell& c, const RowInput& in,
                                   u64 entity_base, u64 auxiliary, u64 graph_tuple, FillCursor& cursor,
                                   const GraphOut<I>& out, I* dst, u32 n)
{
    const u64 pred = predicate_entity(v, cursor, c.relation);
    const GoalWords goal = goal_words(v, in);
    if (const ConstantRange r = constant_range<Rows>(c, goal, in); r.first != r.last)
    {
        if (grp.lane() == 0)
        {
            FillCursor mine = cursor;
            fill_goal_cell_at<I, Rows, true>(v, c, in, entity_base, auxiliary, graph_tuple, pred, mine, out, dst);
        }
        return;
    }
    const GoalCellWords<Rows> words = goal_cell_words<Rows>(c, goal, in);
    if (!words.mask)
        return;
    const bool node = goal_op_mode(c.op) == GoalMode::PlainNode, subgoal = has_layers(Rows) && goal_op_level(c.op) != 0;
    const bool target = node && c.node == k_own_target && out.target_entity;
    const u64 first =
        subgoal ? cursor.blocks.subgoal + cursor.subgoals_written : cursor.blocks.goal + cursor.goals_written;
    const u64 targets = subgoal ? cursor.subgoal_target_at : cursor.goal_target_at;
    const i32* const table = goal_op_derived(c.op) ? v.derived_args : v.slot_args;
    // tuple `at` of the cell, over the atom of `slot`
    const auto write = [&](u32 at, u32 slot)
    {
        I* tuple = dst + static_cast<u64>(at) * c.arity;
        if (node)
        {
            const u64 entity = first + at;
            *tuple++ = static_cast<I>(entity);
            if (out.entity_role)
            {
                out.entity_role[entity] = subgoal ? k_role_subgoal : k_role_goal;
                out.entity_ref[entity] = static_cast<I>(graph_tuple + at);
            }
            if (target)
            {
                out.target_entity[targets + at] = static_cast<I>(entity);
                out.target_group[targets + at] = subgoal ? k_target_group_subgoal : k_target_group_goal;
            }
        }
        emit_goal_tuple<I, k_any_arity>(tuple, table + static_cast<u64>(slot) * v.max_arity, c.logical_arity,
                                        entity_base, auxiliary, pred);
    };
    const u32 lane = grp.lane(), lanes = grp.size();
    u32 written = 0;  // the cell's tuples before this round of words, or before this word
    if (shares_goal_words(n, words.last_word - words.first_word + 1u, lanes))
    {
        for (u32 round = words.first_word; round <= words.last_word; round += lanes)
        {
            const u32 w = round + lane;
            u64 bits = w <= words.last_word ? words.word(w) : u64{0};
            u32 total = 0;
            u32 at = written + grp.exclusive_scan(popcount64(bits), total);
            for (; bits; bits &= bits - 1u)
                write(at++, w * 64u + lowest_bit64(bits));
            written += total;
        }
        return;
    }
    u32 skip = cursor.dealt;
    for (u32 w = words.first_word; w <= words.last_word; ++w)
    {
        u64 bits = words.word(w);
        const u32 count = popcount64(bits);
        for (u32 passed = 0; skip < count; skip += lanes)
        {
            for (; passed < skip; ++passed)
                bits &= bits - 1u;
            write(written + skip, w * 64u + lowest_bit64(bits));
        }
        skip -= count;
        written += count;
    }
    cursor.dealt = skip;
}

/// fill_cell_at for the lanes of a group, for a cell of `n` tuples (its count): a fluent, derived, static or goal cell
/// is shared among the lanes; any other cell (an action or history cell, whose tuples depend on one another) is written
/// by lane 0 alone. Every lane's cursor advances past the cell.
template<class I, u32 Rows, class Group>
MYMYR_HD void fill_cell_group(const Group& grp, const InstanceView& v, const Cell& c, const RowInput& in,
                              u64 entity_base, u64 auxiliary, u64 graph_tuple, FillCursor& cursor,
                              const GraphOut<I>& out, I* dst, u32 n)
{
    if (c.op == static_cast<u32>(CellOp::Fluent) || c.op == static_cast<u32>(CellOp::Derived) ||
        c.op == static_cast<u32>(CellOp::Static))
    {
        const u64 pred = predicate_entity(v, cursor, c.relation);
        if (pred == k_no_entity)
            fill_state_cell_group_dispatch<I, false>(grp, v, c, in, entity_base, auxiliary, pred, dst);
        else
            fill_state_cell_group_dispatch<I, true>(grp, v, c, in, entity_base, auxiliary, pred, dst);
        return;
    }
    if (n == 0)
        return;
    if (is_goal_op(c.op))
        fill_goal_cell_group<I, Rows>(grp, v, c, in, entity_base, auxiliary, graph_tuple, cursor, out, dst, n);
    else if (grp.lane() == 0)
    {
        FillCursor mine = cursor;
        fill_special_cell_at<I, Rows, false>(v, c, in, entity_base, auxiliary, graph_tuple, mine, out, dst);
    }
    advance_cursor(cursor, c, n);
}

/// Writes the offsets (and counts, when `counts` is not null) of the relations [from, to), which have no cell and so no
/// tuple, at the position `tuples` / `args`; the lanes share the relations.
template<class I, class Group>
MYMYR_HD void fill_empty_relations(const Group& grp, I* offsets, I* arg_offsets, I* counts, u32 from, u32 to, u64 tuples,
                                   u64 args)
{
    for (u32 r = from + grp.lane(); r < to; r += grp.size())
    {
        offsets[r] = static_cast<I>(tuples);
        arg_offsets[r] = static_cast<I>(args);
        if (counts)
            counts[r] = static_cast<I>(0);
    }
}

/// fill_graph for the lanes of a group: the same arrays with the same values. `cell_counts` are the graph's counts, as
/// count_graph or count_graph_group wrote them, and are required: the cells are written one after the other, each by
/// the whole group, from the positions the counts give. `virtual_scratch` is shared by the lanes (v.num_virtual
/// words, or null without predicate virtual nodes). A graph with expansion rows is filled by fill_graph.
template<class I, u32 Rows, bool Nodes = true, class Group>
MYMYR_HD void fill_graph_group(const Group& grp, const InstanceView& v, const RowInput& in, u64 g, u64 tuple_base,
                               u64 arg_base, u64 entity_base, const GraphTotals& totals, const GraphOut<I>& out,
                               u64 target_base, u32* virtual_scratch, const u32* cell_counts, u64 history_base = 0,
                               u64 numeric_base = 0)
{
    FillCursor cursor = begin_graph_group<I, Rows>(grp, v, in, g, entity_base, totals, out, target_base, cell_counts,
                                                   virtual_scratch, history_base, numeric_base);
    const u64 auxiliary = auxiliary_entity(v, entity_base);
    const u32 R = v.num_relations;
    const CellList list = cell_list<Rows>(v, in);
    I* counts = out.relation_counts ? out.relation_counts + g * R : nullptr;
    I* offsets = out.relation_offsets + g * R;
    I* arg_offsets = out.relation_arg_offsets + g * R;
    u64 tuples = tuple_base;
    u64 args = arg_base;
    u32 r = 0;
    GoalRunCells runs;
    for (u32 i = 0; i < list.count; ++i)
    {
        const Cell& c = list.cells[i];
        const u32 n = cell_counts[i];
        fill_empty_relations<I>(grp, offsets, arg_offsets, counts, r, c.relation, tuples, args);
        if (grp.lane() == 0)
        {
            offsets[c.relation] = static_cast<I>(tuples);
            arg_offsets[c.relation] = static_cast<I>(args);
            if (counts)
                counts[c.relation] = static_cast<I>(n);
        }
        if (Nodes && carries_goal_node(c))
            runs.add(i, args);
        else
            fill_cell_group<I, Rows>(grp, v, c, in, entity_base, auxiliary, tuples - tuple_base, cursor, out,
                                     out.relation_args + args, n);
        tuples += n;
        args += static_cast<u64>(n) * c.arity;
        r = c.relation + 1;
    }
    if constexpr (Nodes)
    {
        u64 at = runs.args;
        const auto cell_at = [&](u32 i, u32& n, I*& dst)
        {
            n = cell_counts[i];
            dst = out.relation_args + at;
            at += static_cast<u64>(n) * list.cells[i].arity;
            return list.cells + i;
        };
        fill_goal_runs<I, Rows>(grp, v, list, in, runs, cell_at, entity_base, auxiliary, cursor, out);
    }
    fill_empty_relations<I>(grp, offsets, arg_offsets, counts, r, R, tuples, args);
}

/// fill_graph_positioned for the lanes of a group, with the counts of the graph's cells from `positions.count(segment)`
/// (a cell with its tuples is written by the whole group, one cell after the other).
template<class I, class Positions, u32 Rows, bool Nodes = true, class Group>
MYMYR_HD void fill_graph_positioned_group(const Group& grp, const InstanceView& v, const RowInput& in, u64 g,
                                          u64 entity_base, const GraphTotals& totals, const GraphOut<I>& out,
                                          const Positions& positions, u64 target_base, u32* virtual_scratch,
                                          const u32* cell_counts, u64 history_base = 0)
{
    FillCursor cursor = begin_graph_group<I, Rows>(grp, v, in, g, entity_base, totals, out, target_base, cell_counts,
                                                   virtual_scratch, history_base);
    const u64 auxiliary = auxiliary_entity(v, entity_base);
    const u32 R = v.num_relations;
    const CellList list = cell_list<Rows>(v, in);
    I* counts = out.relation_counts ? out.relation_counts + g * R : nullptr;
    u64 graph_tuple = 0;
    u32 r = 0;
    GoalRunCells runs;
    for (u32 i = 0; i < list.count; ++i)
    {
        const Cell& c = list.cells[i];
        const u64 segment = cell_segment(true, g, c.relation, out.graphs, R);
        const u32 n = positions.count(segment);
        if (is_numeric_op(c.op))
            cursor.numeric_at = positions.numeric_before(segment, out.numeric_block);
        if (counts)
        {
            for (u32 q = r + grp.lane(); q < c.relation; q += grp.size())
                counts[q] = static_cast<I>(0);
            if (grp.lane() == 0)
                counts[c.relation] = static_cast<I>(n);
        }
        I* const dst = out.relation_args + positions.args(segment, c.relation);
        if (Nodes && carries_goal_node(c))
            runs.add(i, 0);
        else
            fill_cell_group<I, Rows>(grp, v, c, in, entity_base, auxiliary, graph_tuple, cursor, out, dst, n);
        graph_tuple += n;
        r = c.relation + 1;
    }
    if constexpr (Nodes)
    {
        const auto cell_at = [&](u32 i, u32& n, I*& dst)
        {
            const Cell& c = list.cells[i];
            const u64 segment = cell_segment(true, g, c.relation, out.graphs, R);
            n = positions.count(segment);
            dst = out.relation_args + positions.args(segment, c.relation);
            return list.cells + i;
        };
        fill_goal_runs<I, Rows>(grp, v, list, in, runs, cell_at, entity_base, auxiliary, cursor, out);
    }
    if (counts)
        for (u32 q = r + grp.lane(); q < R; q += grp.size())
            counts[q] = static_cast<I>(0);
}

// ------------------------------------------------------------------------------------------------------ Simple
//
// The homogeneous atom-object incidence graph of a graph's tuples. Its nodes are the graph's entities, in entity order,
// then one node per tuple (an atom), in the order of the graph's tuples in the graph-major layout (the cells' tuples in
// relation order, whatever the layout of the relation arrays). Node j of graph g is the batch-global node
// node_offsets[g] + j, where node_offsets[g] is the graph's entity base plus the tuples of the graphs before it, so the
// node of the batch-global entity e of graph g is e + (the tuples before g).
//
// The label of an entity node is its role (below N, the roles the schema lists: SimpleParams::roles), or, for an object
// that is one of the first `constants` objects (the domain's constants), N + R + its id; the label of an atom node is N
// + the id of its relation. For every tuple t (atom node a) and every position k of its relation, the entity e at that
// position gives two edges: e -> a with label k and a -> e with label K + k, K the largest encoded arity of a relation.
// A graph's edges are all its forward edges in (tuple, position) order, then all its reverse edges in the same order:
// the edges of graph g start at 2 * (the arguments before g), and the argument i of the graph (counted in graph-major
// tuple order) has the forward edge 2 * (the arguments before g) + i and the reverse edge 2 * (the arguments before g)
// + (the graph's arguments) + i.
//
// The emitters read the arguments that the relation fill has written, so they follow it graph by graph with the cells'
// counts of the graph.

/// The vocabulary of the Simple graph.
struct SimpleParams
{
    u32 relations;  // R: the relations of the schema
    u32 max_arity;  // K: the largest encoded arity of a relation
    u32 constants;  // the objects that get a label of their own (constant_labels), else 0
    u32 roles;      // N: the entity roles that label nodes (EncodingSchema::simple_roles); atom labels follow them
};

/// Where the Simple graph is written: pointers to the batch arrays.
template<class I>
struct SimpleOut
{
    I* node_offsets;  // [G + 1]
    I* edge_offsets;  // [G + 1]
    i32* node_label;  // [V]
    I* edge_source;   // [E]: row 0 of edge_index
    I* edge_target;   // [E]: row 1 of edge_index
    i32* edge_label;  // [E]
    f32* node_value = nullptr;  // [V]: the value of each numeric atom node, 0 for the other nodes; null: not stored
};

/// The place and the size of one graph in the batch.
struct SimpleGraph
{
    u64 entity_base;  // the graph's first entity (batch-global)
    u64 entities;
    u64 tuple_base;   // the tuples of the graphs before it
    u64 tuples;
    u64 arg_base;     // the tuple arguments of the graphs before it
    u64 args;
    const u64* numeric = nullptr;  // the graph's row's numeric words, from which node_value is read (null: NaN values)
    u32 numeric_storage = 0;       // how the row stores them (k_numeric_storage_f64 or _i32)
};

/// Writes the node labels of the graph's entities. `entity_role` is the batch's entity_role.
template<class I, class Group>
MYMYR_HD void simple_fill_entities_group(const Group& grp, const SimpleParams& params, const SimpleOut<I>& out,
                                         const u8* entity_role, const SimpleGraph& graph)
{
    i32* label = out.node_label + graph.entity_base + graph.tuple_base;
    const u8* role = entity_role + graph.entity_base;
    const i32 constants_at = static_cast<i32>(params.roles + params.relations);
    for (u64 j = grp.lane(); j < graph.entities; j += grp.size())
        label[j] = role[j] == k_role_object && j < params.constants ? constants_at + static_cast<i32>(j)
                                                                    : static_cast<i32>(role[j]);
}

template<class I>
MYMYR_HD void simple_fill_entities(const SimpleParams& params, const SimpleOut<I>& out, const u8* entity_role,
                                   const SimpleGraph& graph)
{
    simple_fill_entities_group<I>(SoloGroup{}, params, out, entity_role, graph);
}

/// Writes a cell of K arguments per tuple in separate argument-copy and generated-column passes.
template<class I, u32 K>
MYMYR_HD void simple_emit_cell_bulk(const SimpleParams& params, const SimpleOut<I>& out, const SimpleGraph& graph,
                                    u32 relation, u32 n, const I* args, u64 graph_tuple, u64 graph_arg)
{
    const u64 first_atom = graph.entity_base + graph.tuple_base + graph.entities + graph_tuple;
    const u64 shift = graph.tuple_base, reverse = graph.args;
    const i32 back = static_cast<i32>(params.max_arity);
    for (u32 k = 0; k < n; ++k)
        out.node_label[first_atom + k] = static_cast<i32>(params.roles + relation);
    I* const source = out.edge_source + 2 * graph.arg_base + graph_arg;
    I* const target = out.edge_target + 2 * graph.arg_base + graph_arg;
    i32* const label = out.edge_label + 2 * graph.arg_base + graph_arg;
    // Copy the arguments separately so that generating the remaining columns has no input-load dependencies.
    const u64 entries = static_cast<u64>(n) * K;
    for (u64 i = 0; i < entries; ++i)
    {
        const I entity = static_cast<I>(static_cast<u64>(args[i]) + shift);
        source[i] = entity;
        target[reverse + i] = entity;
    }
    for (u64 i = 0; i < entries; ++i)
    {
        const I atom = static_cast<I>(first_atom + i / K);
        const i32 slot = static_cast<i32>(i % K);
        target[i] = atom;
        source[reverse + i] = atom;
        label[i] = slot;
        label[reverse + i] = back + slot;
    }
}

/// The arity dispatch of the bulk emitter, kept outside the short-cell loop on the host.
template<class I>
MYMYR_HD_COLD void simple_emit_large_cell(const SimpleParams& params, const SimpleOut<I>& out,
                                          const SimpleGraph& graph, u32 relation, u32 arity, u32 n, const I* args,
                                          u64 graph_tuple, u64 graph_arg)
{
    switch (arity)
    {
    case 1: return simple_emit_cell_bulk<I, 1>(params, out, graph, relation, n, args, graph_tuple, graph_arg);
    case 2: return simple_emit_cell_bulk<I, 2>(params, out, graph, relation, n, args, graph_tuple, graph_arg);
    case 3: return simple_emit_cell_bulk<I, 3>(params, out, graph, relation, n, args, graph_tuple, graph_arg);
    case 4: return simple_emit_cell_bulk<I, 4>(params, out, graph, relation, n, args, graph_tuple, graph_arg);
    default: return;
    }
}

/// Writes the atom nodes and the edges of the `n` tuples of one cell: `args` are the cell's arguments (batch-global
/// entity ids, `arity` per tuple), `graph_tuple` is the index of the cell's first tuple among the graph's tuples and
/// `graph_arg` the index of its first argument among the graph's arguments (both in graph-major order).
template<class I, class Group>
MYMYR_HD void simple_emit_cell_group(const Group& grp, const SimpleParams& params, const SimpleOut<I>& out,
                                     const SimpleGraph& graph, u32 relation, u32 arity, u32 n, const I* args,
                                     u64 graph_tuple, u64 graph_arg)
{
    const i32 atom_label = static_cast<i32>(params.roles + relation);
    const i32 back = static_cast<i32>(params.max_arity);
    const u64 shift = graph.tuple_base;
    I* const forward_source = out.edge_source + 2 * graph.arg_base + graph_arg;
    I* const forward_target = out.edge_target + 2 * graph.arg_base + graph_arg;
    i32* const forward_label = out.edge_label + 2 * graph.arg_base + graph_arg;
    I* const back_source = forward_source + graph.args;
    I* const back_target = forward_target + graph.args;
    i32* const back_label = forward_label + graph.args;
    const u64 first_atom = graph.entity_base + graph.tuple_base + graph.entities + graph_tuple;
    const auto emit = [&](u64 at, u32 slot, I atom)
    {
        const I entity = static_cast<I>(static_cast<u64>(args[at]) + shift);
        forward_source[at] = entity;
        forward_target[at] = atom;
        forward_label[at] = static_cast<i32>(slot);
        back_source[at] = atom;
        back_target[at] = entity;
        back_label[at] = back + static_cast<i32>(slot);
    };
    for (u64 k = grp.lane(); k < n; k += grp.size())
    {
        const I atom = static_cast<I>(first_atom + k);
        out.node_label[first_atom + k] = atom_label;
        if (grp.size() == 1)
            for (u32 slot = 0; slot < arity; ++slot)
                emit(k * arity + slot, slot, atom);
    }
    // a tuple without arguments is an atom node without edges
    if (grp.size() == 1 || arity == 0)
        return;
    // Adjacent lanes write adjacent arguments. Advancing the tuple and slot together avoids a division per argument.
    const u64 arguments = static_cast<u64>(n) * arity;
    const u32 tuple_step = grp.size() / arity, slot_step = grp.size() % arity;
    u64 tuple = grp.lane() / arity;
    u32 slot = grp.lane() % arity;
    for (u64 at = grp.lane(); at < arguments; at += grp.size())
    {
        emit(at, slot, static_cast<I>(first_atom + tuple));
        tuple += tuple_step;
        slot += slot_step;
        if (slot >= arity)
        {
            slot -= arity;
            ++tuple;
        }
    }
}

template<class I>
MYMYR_HD void simple_emit_cell(const SimpleParams& params, const SimpleOut<I>& out, const SimpleGraph& graph,
                               u32 relation, u32 arity, u32 n, const I* args, u64 graph_tuple, u64 graph_arg)
{
    // One thread writes the whole cell, so a long cell takes the column passes; a group of lanes strides its writes.
    if (n >= 16 && arity >= 1 && arity <= 4)
        return simple_emit_large_cell(params, out, graph, relation, arity, n, args, graph_tuple, graph_arg);
    simple_emit_cell_group<I>(SoloGroup{}, params, out, graph, relation, arity, n, args, graph_tuple, graph_arg);
}

/// Writes graph `g` of the Simple graph after its relation tuples are written: its entry of node_offsets and
/// edge_offsets, the labels of its entities and its atoms, and its edges. `cells` are the graph's cells and
/// `cell_counts` their tuple counts (the counts of count_graph, one per cell); `out` is the destination of the relation
/// arrays (entity_role, relation_args and, relation-major, relation_arg_offsets). With node_value, the node of a numeric
/// tuple gets the value of the tuple, rounded to a float, and every other node gets 0. The end entries of the two offset
/// arrays are the caller's.
template<class I>
MYMYR_HD void simple_fill_graph(const SimpleParams& params, const SimpleOut<I>& simple, const GraphOut<I>& out,
                                const CellList& cells, const u32* cell_counts, bool relation_major, u64 g,
                                const SimpleGraph& graph)
{
    simple.node_offsets[g] = static_cast<I>(graph.entity_base + graph.tuple_base);
    simple.edge_offsets[g] = static_cast<I>(2 * graph.arg_base);
    simple_fill_entities<I>(params, simple, out.entity_role, graph);
    f32* const value = simple.node_value ? simple.node_value + graph.entity_base + graph.tuple_base : nullptr;
    if (value)
        for (u64 j = 0; j < graph.entities + graph.tuples; ++j)
            value[j] = 0;
    u64 graph_tuple = 0, graph_arg = 0;
    for (u32 i = 0; i < cells.count; ++i)
    {
        const u32 n = cell_counts[i];
        if (n == 0)
            continue;
        const Cell& c = cells.cells[i];
        if (value && is_numeric_op(c.op))
            for (u32 k = 0; k < n; ++k)
                value[graph.entities + graph_tuple + k] =
                    numeric_to_f32(numeric_slot_value(graph.numeric, graph.numeric_storage, c.a + k));
        const u64 at = relation_major
                           ? static_cast<u64>(out.relation_arg_offsets[cell_segment(true, g, c.relation, out.graphs,
                                                                                    params.relations)])
                           : graph.arg_base + graph_arg;
        simple_emit_cell<I>(params, simple, graph, c.relation, c.arity, n, out.relation_args + at, graph_tuple,
                            graph_arg);
        graph_tuple += n;
        graph_arg += static_cast<u64>(n) * c.arity;
    }
}

// ------------------------------------------------------------------------------------------------ static blocks

/// The static block of an instance holds the tuples of its shared static cells, one segment per static relation of the
/// context (`relations`, ContextView::static_relations, ascending; a relation the instance has no cell for is an empty
/// segment), in
/// the lexicographic order of the objects. Its entity ids are graph-local: an object is its instance-local id and the
/// auxiliary entity of a nullary tuple is `num_objects`; with predicate virtual nodes the predicate slot of a tuple holds
/// the predicate's key, the `entity_ref` of its virtual node, because which entity is the node depends on the graph. The
/// block depends on the instance alone, so any graph of it, whatever the row, adds its entity base to the ids.
struct StaticTotals
{
    u64 tuples;
    u64 args;
};

/// The tuples and the arguments of the instance's static block.
MYMYR_HD StaticTotals static_block_totals(const InstanceView& v)
{
    StaticTotals t{0, 0};
    for (u32 i = 0; i < v.num_plain_cells; ++i)
    {
        const Cell& c = v.plain_cells[i];
        if (is_shared_static(c))
        {
            t.tuples += c.d - c.c;
            t.args += static_cast<u64>(c.d - c.c) * c.arity;
        }
    }
    return t;
}

/// Writes the instance's static block: the segments [segment, segment + num_relations) of `tuple_offsets` and
/// `arg_offsets` (the positions at which each segment starts, counted from `tuple_base` and `arg_base`) and the
/// arguments of its tuples from `args + arg_base` on. The ends of the offset arrays are the caller's.
template<class I>
MYMYR_HD void fill_static_block(const InstanceView& v, const u32* relations, u32 num_relations, u64 segment,
                                u64 tuple_base, u64 arg_base, I* tuple_offsets, I* arg_offsets, I* args)
{
    const RowInput none{nullptr, nullptr};
    u64 tuples = tuple_base, positions = arg_base;
    u32 i = 0;
    for (u32 s = 0; s < num_relations; ++s)
    {
        const u32 relation = relations[s];
        while (i < v.num_plain_cells && v.plain_cells[i].relation < relation)
            ++i;
        tuple_offsets[segment + s] = static_cast<I>(tuples);
        arg_offsets[segment + s] = static_cast<I>(positions);
        if (i == v.num_plain_cells || v.plain_cells[i].relation != relation || !is_shared_static(v.plain_cells[i]))
            continue;
        Cell cell = v.plain_cells[i];
        cell.a = cell.c;
        cell.b = cell.d;
        cell.c = cell.d = 0;
        const u64 key = has_virtual_nodes(v) ? v.virtual_relation[v.relation_virtual[relation]] : k_no_entity;
        const u32 n = fill_cell<I>(v, cell, none, 0, auxiliary_entity(v, 0), key, args + positions);
        tuples += n;
        positions += static_cast<u64>(n) * cell.arity;
    }
}
}  // namespace mymyr::encoding::detail
