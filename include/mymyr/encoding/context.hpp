#pragma once

// The table-wide arrays an encoder reads: for every instance of a task table, which relations of an EncodingSchema
// have tuples in its states and where those tuples come from (a slot range of the state words, a slot range of the
// derived words, the instance's static tuples, or its goal), plus the objects of every atom slot and static tuple. The
// goal of an instance is stored as masks over its fluent and derived slots plus a constant part: the goal literals over
// static predicates and over atoms without a slot, whose truth no state changes. They are fixed
// width arrays in one rl::ArrayBundle with per-instance offsets, so a copy of the block (for example on a device) is
// read through the same POD view, detail::ContextView (detail/lanes.hpp).

#include "mymyr/encoding/detail/custom_cells.hpp"
#include "mymyr/encoding/literal_index.hpp"
#include "mymyr/encoding/schema.hpp"
#include "mymyr/rl/task_table.hpp"

#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <vector>

namespace mymyr::encoding
{
namespace detail
{
struct LeanProgram;

/// What bounds the 32-bit counters of a graph that a call's inputs size: its entity count (GraphTotals::entities) and
/// the tuples of each of its cells. A graph has at most `entities` entities (its objects, the auxiliary entity, the
/// nodes of its goal and subgoal literals, its predicate virtual nodes) plus one per expansion row, `constant_entities`
/// per constant literal of its row and `step_entities` per history step it uses (the step and its history nodes).
/// One cell has at most `step_cell` tuples per history step (a history cell, built in or declared), `item_cell[k]` per
/// retained item of input k of the context's program() (an item cell), and otherwise a bound of the context's own
/// (the slots of a mask, an int32 count of rows or items). The node sets of a definition add `row_entities` per
/// expansion row and `item_entities[k]` per item of input k that a graph uses, and a relation over the states after the
/// actions has at most `row_cell` tuples per expansion row. The pairs of siblings and cousins are counted by the passes
/// (k_graph_too_many_pairs).
struct CounterBounds
{
    u64 entities = 0;
    u64 constant_entities = 0;
    u64 step_entities = 0;
    u64 step_cell = 0;
    u64 row_entities = 0;
    u64 row_cell = 0;
    std::vector<u64> item_cell;
    std::vector<u64> item_entities;
};
}

static_assert(detail::k_role_object == static_cast<u8>(EntityRole::Object));
static_assert(detail::k_role_auxiliary == static_cast<u8>(EntityRole::Auxiliary));
// a node cell holds roles and target groups in a byte each, and k_no_code for none
static_assert(k_entity_role_names.size() < detail::k_no_code && k_target_group_names.size() < detail::k_no_code);

class EncodingContext
{
public:
    /// Builds the arrays of every instance of `table` for `schema`. Deterministic: equal inputs give equal bytes. The
    /// schema must be the schema of the table's domain (EncodingSchema::create(table, options)); throws
    /// std::invalid_argument otherwise, and std::logic_error if an instance's atom slots are not one ascending range per
    /// predicate.
    ///
    /// An instance has a cell for each domain predicate that has a state relation in the schema (the options can leave
    /// out statics, derived predicates, `=` and nullary predicates) and, in that instance, at least one atom slot or
    /// static tuple.
    ///
    /// A custom schema (EncodingSchema::custom) binds its definition to the table: the schema rebound to the table's
    /// domain (EncodingSchema::rebind) must have its fingerprint, which a domain with the same predicates in another
    /// declaration order does. The native cells are those of the preset's built-in schema (none without a preset), with
    /// the custom schema's relation ids. Four more arrays hold the definition's own relations (custom_view,
    /// detail/custom_cells.hpp): custom_inst (u32 [instances, detail::k_custom_columns]: per instance its custom cells
    /// and, for each native cell list, the traversal of that list merged with them in relation order), custom_cells (u32
    /// [cells, 8], detail::CustomCell), custom_slots (u32 [rows, 4], detail::CustomSlot: the slots of each custom
    /// relation) and custom_traversal (u32); three more describe its inputs and collections for a device executor:
    /// custom_inputs (u32 [inputs, detail::k_input_columns]), custom_collections (u32 [collections,
    /// detail::k_collection_columns]) and custom_fields (u32: the input field of each exported field). An instance has
    /// a custom cell for each custom relation over the facts of a predicate it has slots (or static rows) of, and one
    /// for each custom relation over an input. A custom cell that reads the derived words of the row adds the
    /// instance's need for them (needs_derived), so the derived evaluator runs once for every consumer.
    [[nodiscard]] static std::shared_ptr<const EncodingContext> create(rl::TaskTablePtr table,
                                                                       std::shared_ptr<const EncodingSchema> schema);

    /// One block: inst (u64 [instances, detail::k_instance_columns]), cell (u32 [cells, 8]), slot_args, derived_args
    /// and static_args (i32 [rows, max_arity]; the objects of each fluent slot, derived slot and sorted, deduplicated
    /// static tuple of an instance, -1 padded), goal_words (u64: per instance the positive and negative goal masks over
    /// its fluent words, then over its derived words) and goal_constants (i32 [rows, detail::k_constant_objects +
    /// max_arity]: per instance the constant literals of its goal, its literals of fixed truth, as
    /// encoding::ConstantInput lays them out: sorted, without duplicates, -1 padded), action_schemas (u32: the schemas of each action
    /// relation, ascending), schema_arity (u32 [schemas]: the objects of each action schema's ground actions),
    /// relation_virtual (u32 [relations]: the virtual index of each relation's predicate, k_no_virtual for none) and
    /// virtual_relation (u32: the key relation of each virtual index), both empty without predicate virtual nodes, and
    /// relation_arity (u32 [relations]: the encoded arity of each relation), numeric_args (i32 [rows, max_arity]: the
    /// objects of each numeric slot's function term, in slot order, -1 padded) and literal_ranges (u32 [instances,
    /// domain predicates, detail::k_literal_columns]: the literal section that detail::resolve_literal reads, see
    /// detail/literals.hpp). The static tuples of every static domain predicate are in static_args, and the rows are
    /// max_arity wide, the arity of the widest domain predicate or numeric function, whatever the options leave out of
    /// the cells. Thus excluding static predicates does not save their tuple storage, and excluding a wide predicate
    /// does not narrow these rows; this memory cost applies to both the host context and its device upload.
    /// An instance has two lists of cells, each
    /// sorted by relation id with at most one cell per relation: the cells of a graph with the instance's goal, and the
    /// cells of a graph whose row has goal masks of its own (the two lists share their state and action cells).
    /// Per-graph cell counts (detail::count_graph) are per cell, in the order of the list the graph uses, not per
    /// relation. With history or subgoal levels in the schema, an instance has twelve more lists (columns k_ext_lists
    /// of inst): the four lists plus the cells of the subgoal layers (the relations of the levels above 0 over each
    /// predicate's slots), of the history steps (the history relations), or of both, which a graph with such rows uses
    /// (detail::cell_list). With goal or subgoal nodes that the goal relations share (EncodingSchema::has_goal_nodes)
    /// the node cells of a list follow its cells: one per predicate, sign and goal level whose literals have nodes
    /// (detail::Cell::node). Every instance has a cell for each action relation of the schema, whose tuples come from
    /// the expansion rows of a graph and not from its state, and a cell for each numeric relation whose function has
    /// numeric slots in the instance (one tuple per slot: the same tuples in every graph of the instance).
    ///
    /// An instance's goal is its encoding goal (Task::encoding_goal()): a literal whose predicate has no goal relation
    /// in the schema (the equality and nullary predicates can be left out) is dropped, the others become mask bits or
    /// constant tuples. The goal is complete (the `goal_complete` column) unless a literal was dropped whose truth is
    /// not fixed (one over a fluent or derived predicate). With the instance's goal a goal cell exists for each goal
    /// relation of a predicate that has a goal literal over atom slots or a constant literal, over the slots from the
    /// first to the last of those literals; with goals of the row, for each goal relation of a predicate that has atom
    /// slots, over all of its slots. Each list has a fixed variant for rows with constant literals of their own (of
    /// their goal or their subgoal layers), which also has the goal cells of the predicates without atom slots.
    [[nodiscard]] const rl::ArrayBundle& arrays() const noexcept { return m_arrays; }
    /// The arrays as a POD view on the copy of the block that starts at `block` (the host block by default; a device
    /// copy of the same bytes gives a device view).
    [[nodiscard]] detail::ContextView view(const std::byte* block = nullptr) const noexcept
    {
        return block ? make_view(block) : m_view;
    }
    /// The bound definition of a custom schema, or of a preset's history run as declarations (program()), as a POD view
    /// on the copy of the block at `block` (empty for any other schema). Its fifth array, custom_schemas (u32), lists
    /// the action schemas of each ItemActions cell; its sixth, custom_cell_info (u32 [cells, 4]), holds the
    /// detail::CustomCellInfo of each custom cell; the last, custom_nodes (u32), the expressions and node cells
    /// (detail::node_tables), for a definition that has them.
    [[nodiscard]] detail::CustomView custom_view(const std::byte* block = nullptr) const noexcept
    {
        return block ? make_custom_view(block) : m_custom_view;
    }
    /// custom_view() of the host block for the calls that the executor of row links encodes (detail/row_links.hpp): its
    /// `nodes` also have the named nodes and the columns of the rows inputs, which only a definition with links has in
    /// its own arrays.
    [[nodiscard]] const detail::CustomView& link_view() const noexcept { return m_link_view; }
    /// The words that CustomView::nodes of link_view() reads, where they are not those of custom_view(): beside the
    /// arrays of the block, for a device that encodes ragged rows of the definition.
    [[nodiscard]] std::span<const u32> link_words() const noexcept { return m_link_words; }
    /// The definition this context executes: a custom schema's, or for a context that declares the history
    /// (declares_history) EncodingSpec::preset_history of its options; null for neither.
    [[nodiscard]] const std::shared_ptr<const SpecProgram>& program() const noexcept { return m_program; }
    /// The codes of program()'s collections, one per collection.
    [[nodiscard]] std::span<const CustomCollection> custom_collections() const noexcept { return m_collections; }
    /// program()'s collections as the CPU passes read them (detail::SpecCall::collections), in its order.
    [[nodiscard]] std::span<const detail::CollectionView> collection_views() const noexcept
    {
        return m_collection_views;
    }
    /// Whether every relation of program() takes its tuples from the call's inputs (detail::SpecCall::input_driven).
    [[nodiscard]] bool input_driven() const noexcept { return m_input_driven; }
    /// Whether the history relations of the schema's preset run as declarations (a context of for_device): the
    /// history inputs of a call are the sequence `history` of program(), its steps the collection `history`.
    [[nodiscard]] bool declares_history() const noexcept { return m_declares_history; }
    /// The context of `context`'s table and schema that the device encoders execute. The history of a preset with
    /// the relation arrays as its only output, repeated statics, no numeric relation and history nodes for its targets
    /// alone runs there as declarations: a context made once, on the first call, with EncodingSpec::preset_history as
    /// its program() and the built-in history cells beside it (declares_history). For any other schema it is `context`.
    /// The host passes encode the built-in history cells of `context`; both give the same bytes.
    [[nodiscard]] static std::shared_ptr<const EncodingContext> for_device(
        const std::shared_ptr<const EncodingContext>& context);
    /// Whether a custom schema's program() uses the native blocks of history steps or history targets (a graph's
    /// entity layout with history).
    [[nodiscard]] bool history_blocks() const noexcept { return m_history_blocks; }
    /// The bounds of a graph's 32-bit counters per unit of a call's inputs (check_counters reads them).
    [[nodiscard]] const detail::CounterBounds& counter_bounds() const noexcept { return m_counter_bounds; }
    /// Refuses (std::invalid_argument) the inputs of a call whose graphs could count past a 32-bit counter
    /// (detail::CounterBounds), before anything is counted: `steps` history steps a graph uses, `literals` constant
    /// literals of a row (of its goal and its subgoal layers), `actions` expansion rows of a graph and `items[k]`
    /// retained items of input k of program() (min(extent, keep_last); empty without program() or for none).
    void check_counters(u64 steps, u64 literals, u64 actions, std::span<const u64> items) const;
    /// The definition's cells resolved for the CPU passes of graphs with no native part beyond their objects, null for
    /// a schema whose graphs have one (internal: src/mymyr/encoding/lean.hpp).
    [[nodiscard]] const detail::LeanProgram* lean_program() const noexcept { return m_lean.get(); }

    [[nodiscard]] const rl::TaskTable& table() const noexcept { return *m_table; }
    [[nodiscard]] const rl::TaskTablePtr& table_ptr() const noexcept { return m_table; }
    [[nodiscard]] const EncodingSchema& schema() const noexcept { return *m_schema; }
    [[nodiscard]] u32 max_arity() const noexcept { return m_max_arity; }
    /// The most derived words any instance that needs them has (0 if none does).
    [[nodiscard]] u32 max_derived_words() const noexcept { return m_max_derived_words; }
    /// Whether an axiom of an instance reads a numeric value, so that derived words cannot be evaluated from atom words
    /// alone.
    [[nodiscard]] bool numeric_axioms() const noexcept { return m_numeric_axioms; }
    /// Whether the graphs of the instance read the derived atoms of the state (detail::reads_derived).
    [[nodiscard]] bool needs_derived(u32 instance, bool row_goals = false, bool row_derived_goals = false,
                                     bool layer_derived_goals = false) const noexcept
    {
        return detail::reads_derived(detail::instance_view(view(), instance), row_goals, row_derived_goals,
                                     layer_derived_goals);
    }

private:
    EncodingContext() = default;
    /// create, with the preset's history as declarations when `declare` and the schema allows it (for_device).
    [[nodiscard]] static std::shared_ptr<const EncodingContext> build(rl::TaskTablePtr table,
                                                                      std::shared_ptr<const EncodingSchema> schema,
                                                                      bool declare);
    [[nodiscard]] static detail::CounterBounds counter_bounds_of(const EncodingContext& context);
    [[nodiscard]] detail::ContextView make_view(const std::byte* block) const noexcept;
    [[nodiscard]] detail::CustomView make_custom_view(const std::byte* block) const noexcept;

    rl::TaskTablePtr m_table;
    std::shared_ptr<const EncodingSchema> m_schema;
    rl::ArrayBundle m_arrays;
    u32 m_max_arity = 1;
    u32 m_max_derived_words = 0;
    bool m_numeric_axioms = false;
    u32 m_num_virtual = 0;
    bool m_omits_derived = false;  // detail::ContextView::omits_derived
    std::shared_ptr<const SpecProgram> m_program;
    std::vector<CustomCollection> m_collections;
    std::vector<u32> m_collection_fields;  // the exported fields of every collection, which m_collection_views list
    std::vector<detail::CollectionView> m_collection_views;
    bool m_input_driven = false;
    bool m_declares_history = false;
    bool m_declarable = false;  // the device runs the preset's history as declarations (for_device)
    bool m_history_blocks = false;
    mutable std::once_flag m_device_once;  // for_device: the context that declares the history, made once
    mutable std::shared_ptr<const EncodingContext> m_device;
    std::shared_ptr<const detail::LeanProgram> m_lean;
    detail::CounterBounds m_counter_bounds;
    detail::ContextView m_view{};      // view() and custom_view() of the host block, made once
    detail::CustomView m_custom_view{};
    std::vector<u32> m_link_words;     // the tables of link_view(), if they are not those of custom_view()
    detail::CustomView m_link_view{};
};
}
