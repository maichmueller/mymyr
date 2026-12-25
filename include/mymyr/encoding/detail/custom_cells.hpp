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
    Rows = 6,          // the first count[g] rows of the plain list of objects `operand`, in input order
    Items = 7,         // the retained items of rows input `operand`, oldest first
    Pairs = 8,         // the pairs (j + a, j + b) of the retained positions of rows input `operand`
    ItemLiterals = 9,  // per retained item of rows input `operand`, oldest first, the set bits of its signed masks
                       // (mask `operand2`, k_item_mask_*) in slots [a, b), ascending
    ItemActions = 10,  // the retained items of rows input `operand` whose action schema is one of the entries
                       // [a, b) of CustomView::schemas, oldest first
    Expression = 11,   // the atoms or literals of expression `operand` (MaskExpression), in the order of their objects,
                       // those over the signed masks of a sequence item by item; [a, b): the slots (static rows) of the
                       // predicate in the instance
    Actions = 12,      // the distinct ground actions among the graph's expansion rows of the schemas [a, b) of
                       // CustomView::schemas, by their bindings
    // The items of definitions with links (row_links.hpp). `operand2` of Items, Pairs, ItemActions and these: the first
    // retained rows left out in its low 16 bits, and for DistinctActions the reference column above them.
    Distinct = 13,         // the distinct pairs of rows that the reference columns a and b of input `operand` name
    Siblings = 14,         // the pairs of siblings in the graph whose parent edges are these pairs
    Cousins = 15,          // its pairs of cousins
    DistinctActions = 16,  // the distinct pairs of a named row and an action of the schemas [a, b) of
                           // CustomView::schemas
};
inline constexpr u32 k_view_start_bits = 16;
inline constexpr u32 k_view_start_mask = (1u << k_view_start_bits) - 1u;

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
    u32 kind;        // k_slot_*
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
/// The slots of a cell with node cells (k_cell_general): the node that the item itself has in node cell `column`
/// (NodeCell), and the node of the row that `position` refers to in node cell `column`, a cell over rows.
inline constexpr u32 k_slot_node = 5;
inline constexpr u32 k_slot_row_node = 6;
/// The slots of definitions with links: object `column` of the objects column `collection` of the item's row, which has
/// `position` objects, and the node that entry `column` of the names (NodeName) names, if there is one.
inline constexpr u32 k_slot_row_object = 7;
inline constexpr u32 k_slot_named = 8;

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
inline constexpr u32 k_cell_general = 32;  // an expression, actions, or a slot that is a named node: the cell
                                           // is counted and written by the rules of detail/node_sets.hpp

/// The CustomCellInfo of a cell of operator `op` (CustomOp) with the `arity` slots `slots`.
MYMYR_HD CustomCellInfo custom_cell_info(const CustomSlot* slots, u32 arity, u32 op)
{
    CustomCellInfo info{k_no_target_group, 0u, 0u, 0u};
    if (op >= static_cast<u32>(CustomOp::Expression))
        info.flags |= k_cell_general;
    for (u32 k = 0; k < arity; ++k)
        if (slots[k].kind == k_slot_auxiliary)
            info.flags |= k_cell_auxiliary;
        else if (slots[k].kind >= k_slot_node)
            info.flags |= k_cell_general;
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

// ------------------------------------------------------------------------------------------------ node sets

/// The source of a mask in a term of a MaskExpression, bits 0 to 2 of the term's code (encoding::TermSource).
enum class MaskSource : u32
{
    State,
    Previous,
    Words,
    Goal,
    Items,
    States,  // a column of states: of the item's row, or of the row that a reference column of its row names
    After,   // the state that the item's action leads to
};
/// Bit 3 of a term's code: the items are in the mask (else they are not). The bits from k_term_index_shift on hold the
/// input (Words), the goal level (Goal), or for States the input of the column, the column and 1 + the reference column
/// (0: the item's own row), k_term_column_bits each.
inline constexpr u32 k_term_holds = 8;
inline constexpr u32 k_term_index_shift = 4;
inline constexpr u32 k_max_terms_of_expression = 4;
inline constexpr u32 k_term_column_bits = 7;

/// A conjunction of masks over the atoms or literals of one predicate. A table of the definition, the same for every
/// instance: the slots of the predicate are those of the instance's literal section.
struct MaskExpression
{
    u32 predicate;  // domain predicate
    u32 flags;      // k_mask_*, and from k_mask_from_shift on the first retained rows without facts
    u32 input;      // the input whose rows the facts are of, k_action_input for the actions of the call,
                    // k_no_node_input for facts of a graph
    u32 num_terms;
    u32 terms[k_max_terms_of_expression];  // sorted by source and index
};
static_assert(sizeof(MaskExpression) == 32);

inline constexpr u32 k_mask_derived = 1;   // the predicate is derived
inline constexpr u32 k_mask_static = 2;    // the predicate is static: its atoms are rows, not slots
inline constexpr u32 k_mask_negative = 4;  // the literals are negative
inline constexpr u32 k_mask_from_shift = 8;

/// What the nodes of a node cell are of.
enum class NodeCellKind : u32
{
    Facts,        // the atoms or literals of its parts, which are disjoint expressions with one home
    Actions,      // the distinct ground actions of the schemas [a, b) of NodeTables::schemas
    Rows,         // the rows of an object-rows input, or the retained items of a sequence
    ItemActions,  // the retained items of a sequence with an action of the schemas [a, b)
};

/// Where the nodes of a node cell are: in the block of its own set, or in one that other cells write, where the node
/// cell only tells which node an item has and which nodes are targets.
enum class NodeBlock : u32
{
    Own,
    Goal,
    Subgoal,
    Action,
    Collection,  // the nodes of a collection over a sequence
};

/// The nodes of one set for one predicate, sign and level, action family or input: consecutive entities of a graph. The
/// cells of a set follow each other in the order of its nodes, and the cells of the preset's sets come before those of
/// the declared ones.
struct NodeCell
{
    u32 kind;        // NodeCellKind
    u32 block;       // NodeBlock
    u32 collection;  // the set, k_no_node_input for a preset's
    u32 input;       // the input whose rows the nodes are of, k_no_node_input for nodes of a graph
    u32 a, b;        // the schemas
    u32 arity;       // the parameters of the schemas
    u32 first_part, parts;      // the entries of NodeTables::parts: the expression and the entity role of its nodes. A
                                // cell of another kind than Facts has one part, without an expression.
    u32 first_target, targets;  // the entries of NodeTables::targets: the expression (k_no_node_input: every node of
                                // the cell; of rows and their actions: the first retained rows that are no targets)
                                // and the target group
    u32 from;  // the first retained rows without nodes
};
static_assert(sizeof(NodeCell) == 48);

struct NodePart
{
    u32 expression;
    u32 code;
};
static_assert(sizeof(NodePart) == 8);

inline constexpr u32 k_no_node_input = ~u32{0};
inline constexpr u32 k_action_input = ~u32{1};
/// The most parts, and the most targets, of one node cell.
inline constexpr u32 k_max_node_parts = 8;

/// A column of a rows input, as the references are read (LinkTables::columns).
struct LinkColumn
{
    u32 type;     // encoding::FieldType
    u32 flags;    // the target (encoding::RefTarget), k_ref_optional
    u32 to;       // a reference to rows: the input; to nodes: the first node cell of the set
    u32 of;       // to rows: the first retained rows that are none of them; to nodes: the node cells of the set
    u32 literals;  // to nodes: 1 for goal literals, 0 for atoms
    u32 arity;    // Objects
};
static_assert(sizeof(LinkColumn) == 24);
inline constexpr u32 k_column_masks = 1;  // encoding::FieldType: SignedMasks, TaggedBinding, Objects, Ref and States
inline constexpr u32 k_column_binding = 2;
inline constexpr u32 k_column_objects = 3;
inline constexpr u32 k_column_ref = 4;
inline constexpr u32 k_column_states = 5;
inline constexpr u32 k_ref_target_mask = 3;  // encoding::RefTarget: 0 rows, 1 actions, 2 nodes
inline constexpr u32 k_ref_nodes = 2;
inline constexpr u32 k_ref_optional = 4;

/// The node that a slot names (k_slot_named).
struct NodeName
{
    u32 what;        // k_name_*
    u32 where;       // k_at_*: the row it is of
    u32 collection;  // a set over all retained rows of one input: the set; k_no_node_input otherwise
    u32 cell;        // k_name_row: the node cell over the rows, k_no_node_input for the nodes of their actions;
                     // k_name_fact: the node cell of the fact
    u32 first_cell;  // the node cells of the set
    u32 cells;
    u32 input;       // the input of the row, k_action_input for an action
    u32 field;       // k_at_ref: the reference column of the item's row
    u32 from;        // k_at_first: the first retained rows left out
    u32 reserved;
};
static_assert(sizeof(NodeName) == 40);
inline constexpr u32 k_name_row = 0;   // the node of the row, or of its action
inline constexpr u32 k_name_key = 1;   // the node of the literal whose key the reference column has
inline constexpr u32 k_name_fact = 2;  // the node of the item, a fact, in the row
inline constexpr u32 k_at_item = 0;
inline constexpr u32 k_at_left = 1;
inline constexpr u32 k_at_right = 2;
inline constexpr u32 k_at_first = 3;
inline constexpr u32 k_at_last = 4;
inline constexpr u32 k_at_ref = 5;

/// The tables of a definition's expressions and node cells in one array of words: a header of k_node_header entries,
/// then each table at its offset.
enum NodeHeader : u32
{
    k_node_num_expressions,
    k_node_num_cells,
    k_node_cells_at,
    k_node_parts_at,
    k_node_targets_at,
    k_node_schemas_at,
    k_node_families_at,  // per action schema of the table its family: the first schema of the same name and arity
    k_node_links_at,     // 0 without links: the names, then per input where its columns are
    k_node_header = 8,   // the expressions follow
};

/// The typed tables of a CustomView::nodes array.
struct NodeTables
{
    const MaskExpression* expressions;
    const NodeCell* cells;
    const NodePart* parts;
    const NodePart* targets;
    const u32* schemas;
    u32 num_expressions;
    u32 num_cells;
    const u32* families;
    const u32* links;

    [[nodiscard]] MYMYR_HD const NodeName& name(u32 k) const
    {
        return reinterpret_cast<const NodeName*>(links + links[0])[k];
    }
    [[nodiscard]] MYMYR_HD const LinkColumn* columns(u32 input) const
    {
        return reinterpret_cast<const LinkColumn*>(links + links[1u + input]);
    }
};

// ------------------------------------------------------------------------------------------------ views

/// The kinds of inputs, as executors tell them apart: state words, a plain list of objects
/// (SpecProgram::Input::list_arity), and any other rows.
inline constexpr u32 k_input_words = 0;
inline constexpr u32 k_input_rows = 1;
inline constexpr u32 k_input_sequence = 2;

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
    k_input_kind,       // k_input_words, k_input_rows or k_input_sequence
    k_input_arity,      // a plain list of objects: the objects of a row
    k_input_keep_last,  // the newest rows retained
    k_input_fields,     // the columns
    k_input_masks,      // its signed masks, k_no_field for none
    k_input_binding,    // its tagged binding, k_no_field for none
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

/// One node set of a definition: the sequence it is over, the entity role of its entities, and the input field of
/// each exported field (`fields`: num_fields entries, in the collection's field order).
struct CollectionView
{
    u32 input;  // k_no_node_input for a set over other sources than one sequence: its nodes are those of its node cells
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
    const u32* nodes = nullptr;  // the expressions and node cells (node_tables), null for a definition without them
    u32 num_node_cells = 0;
};

MYMYR_HD NodeTables node_tables(const CustomView& view)
{
    const u32* n = view.nodes;
    return {reinterpret_cast<const MaskExpression*>(n + k_node_header),
            reinterpret_cast<const NodeCell*>(n + n[k_node_cells_at]),
            reinterpret_cast<const NodePart*>(n + n[k_node_parts_at]),
            reinterpret_cast<const NodePart*>(n + n[k_node_targets_at]),
            n + n[k_node_schemas_at],
            n[k_node_num_expressions],
            n[k_node_num_cells],
            n + n[k_node_families_at],
            n + n[k_node_links_at]};
}
}
