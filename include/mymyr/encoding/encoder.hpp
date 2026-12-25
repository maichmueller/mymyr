#pragma once

// The relational encoder: state rows of a task table to one array bundle of graphs, one graph per row. A graph has the
// instance's objects as entities, one auxiliary entity iff some nullary tuple exists, one history entity per history
// step, and one entity for each item of a kind that FlatOptions::nodes names: the literals of the goal and of the
// subgoal layers (all of them, or those that hold or do not hold in the row), the ground actions and the history
// literals. For every relation of the schema it has the tuples of the row's atoms: fluent atoms from the state, derived
// atoms, the instance's static atoms, the goal literals of the instance (or of the row), those that hold in the row
// apart from those that do not and all of them in the plain relation (whichever FlatOptions::goal_derivations names),
// the literals of the row's subgoal layers likewise, and the literals of the row's history steps. Every per-graph
// decision lives in detail/lanes.hpp; this file only loops, scans, allocates and checks.
//
// The bundle holds (G graphs, R = schema().num_relations(), I the index type of the options: int32 or int64; every
// entity id is batch-global, the graph's first entity is entity_offsets[g]):
//   task_ids             i32 [G]       the instance of each row
//   num_objects          I   [G]       the instance's objects (the auxiliary entity is not counted)
//   entity_offsets       I   [G + 1]   graph g's entities are [entity_offsets[g], entity_offsets[g + 1])
//   entity_role          u8  [E]       the EntityRole: 0 object, 1 predicate virtual node, 2 goal, 3 subgoal, 4 action,
//                                      5 history step, 6 history target, 7 horizon state, 8 auxiliary; where the nodes
//                                      or targets are divided by whether the literals hold, 9 a goal that holds, 10 one
//                                      that does not, 15 and 16 the subgoals likewise (omitted: see below)
//   entity_ref           I   [E]       object: its instance-local id; goal and subgoal: the key of its literal
//                                      (literal_key), the same in every state, or -2 - k for the literal in row k of
//                                      the constant literals of its graph and level; history target: the index of its
//                                      tuple among the graph's tuples in graph-major order (the tuples of the graph's
//                                      cells in relation order), as of goals and subgoals with GoalNodeIn::Plain;
//                                      action: the canonical successor index of its ground action (the expansion's
//                                      `index` of its row, else the row counted from the graph's first row: the same
//                                      for an expansion that dropped no row); history step: its index among the row's
//                                      valid history steps; predicate virtual node: the id of the predicate's key
//                                      relation; auxiliary: -1 (omitted: see below)
//   relation_counts      I   [G, R]    the tuples of cell (g, r), indexed (g, r) in both layouts (omitted: see below)
//   relation_offsets     I   [G * R + 1]      cell (g, r) is segment s: its tuples are [offsets[s], offsets[s + 1])
//   relation_arg_offsets I   [G * R + 1]      the same for the argument array
//   relation_args        I   [A]       the entities of the tuples, tuple after tuple, Relation::arity per tuple
//   goal_complete        u8  [G]       1 iff the graph's goal literals are its whole goal (present iff the schema has goal
//                                      relations)
//   target_offsets       I   [G + 1]   graph g's targets are [target_offsets[g], target_offsets[g + 1]) (present iff the
//                                      schema has targets: EncodingSchema::has_targets)
//   target_entity        I   [T]       the entity of each target, in entity order
//   target_group         u8  [T]       the group of each target (TargetGroup: 0 goal, 1 subgoal, 2 action, 3 history,
//                                      4 horizon state; of divided goals 5 for one that holds and 6 for one that does
//                                      not, of divided subgoals 11 and 12)
//   history_offsets      I   [G + 1]   graph g's history steps are [history_offsets[g], history_offsets[g + 1])
//                                      (present iff the options have history)
//   history_entity       I   [S]       the entity of each history step, graph after graph in step order
//   history_dt           i32 [S]       the dt of each history step
//   numeric_values       f32 or f64 [N]  the value of each numeric tuple (present iff the schema has numeric relations and
//                                      stores the relation arrays), see below
// and the scalars version, num_graphs, num_relations, layout (0: graph-major, 1: relation-major), index_dtype (0:
// int32, 1: int64), schema_fingerprint (the schema's fingerprint as an i64 bit pattern), table_fingerprint (the
// table's, rl::TaskTable::fingerprint, as an i64 bit pattern: the task ids of batches with equal ones name the same
// instances), statics (0: the static tuples are repeated in every graph; 1: they are shared, see below) and, with
// numeric values, numeric_dtype (0: float32, 1: float64) and numeric_relations (the number of numeric relations: the
// last ones of the catalog).
//
// The Simple graph. With FlatOptions::outputs holding Simple, a batch also has the atom-object incidence graph of its
// tuples (it needs the entity arrays), and without Relations in the outputs it has no relation arrays (relation_*) and
// no relation_counts:
//   node_offsets         I   [G + 1]   graph g's nodes are [node_offsets[g], node_offsets[g + 1])
//   node_label           i32 [V]       the label of each node
//   edge_offsets         I   [G + 1]   graph g's edges are [edge_offsets[g], edge_offsets[g + 1])
//   edge_index           I   [2, E]    row 0 the source, row 1 the target node of each edge (batch-global ids)
//   edge_label           i32 [E]       the label of each edge
//   node_value           f32 [V]       the value of a numeric atom node, 0 for every other node (present iff the schema
//                                      has numeric relations)
// and the scalars simple_node_labels and simple_edge_labels (the sizes of the label vocabularies). Graph g has one node
// per entity (the node ids of its entities are the entity ids plus the tuples of the graphs before it) followed by one
// node per tuple, in graph-major tuple order: V is the entities plus the tuples. Every tuple position gives two edges,
// entity -> atom with the label k (the position) and atom -> entity with the label K + k, K the largest arity of a
// relation (EncodingSchema::simple_max_arity): the graph's edges are all its forward edges in (tuple, position) order,
// then all its reverse edges in the same order, so there are twice as many edges as tuple arguments. A node's label is
// the role of its entity, or n + R + c for an object that is constant c of the domain when FlatOptions::constant_labels
// is set, and n + r for an atom of relation r, where n is the number of entity roles that the schema lists (the size of
// EncodingSchema::entity_role_names: 9, or 24 where the nodes or targets are parts of the goals). The graph is the same
// in both layouts and in every call form: the tuples are the ones above.
//
// Numeric tuples. A numeric function of the domain that states give values to (a fluent function, not total-cost) is a
// relation `[num]f`, with one tuple per ground term of f in the instance: the instance's numeric slots of f, in the
// lexicographic order of their objects (the tuple of a nullary function is [auxiliary entity]). The numeric relations
// follow all others in the catalog, so their tuples are the last ones of a graph, and a graph of an instance has the same
// number of them whatever its state. The rows of a numeric table are [atom words | numeric words] (rl::StateBatchView
// numeric_words equal to the table's) and the value of a tuple is the value of its slot in the row, undefined (NaN) until
// an assign effect gives it one. numeric_values lists the values of the numeric tuples in the order in which the tuples
// appear in relation_args (the numeric tuples of the segments in segment order), rounded to FlatOptions::numeric_dtype:
// in the relation-major layout the values of one relation are consecutive, and
// numeric_values[relation_offsets[s] - relation_offsets[first_numeric_relation() * G]] is the value of the first tuple of
// numeric segment s; in the graph-major layout graph g's values follow those of the graphs before it. A schema that
// stores only the Simple graph has no numeric_values; node_value gives every numeric atom node its value as a float.
//
// Shared statics. With FlatOptions::statics = Shared the cells of the static relations (EncodingSchema::
// static_relations, R_s of them) are empty in every graph: relation_counts is 0 there, the segments have no tuple, and
// the static tuples of an instance are stored once for the batch, in its static block. The batch holds the blocks of the
// distinct instances of its graphs, in ascending instance order (so that the blocks of a slice of the graphs are those of
// the batch the slice needs, in the same order), and these arrays (I_b blocks):
//   static_task_ids      i32 [I_b]            the instance of each block, ascending
//   static_offsets       I   [I_b * R_s + 1]  the tuples of static relation s in block b: segment b * R_s + s, the tuples
//                                             [static_offsets[b * R_s + s], static_offsets[b * R_s + s + 1])
//   static_arg_offsets   I   [I_b * R_s + 1]  the same offsets into static_args
//   static_args          I   [A_s]            the tuples' entities, tuple after tuple, Relation::arity per tuple, in the
//                                             lexicographic order of the objects
//   static_relations     I   [R_s]            the relation ids of the static relations, ascending
// A static tuple's entity ids are graph-local, 0-based: an object is its instance-local id and the auxiliary entity is
// num_objects. A model adds entity_offsets[g] to the ids of every graph g it applies the block of its instance
// task_ids[g] to (the block is found by searching task_ids[g] in static_task_ids). With predicate virtual nodes the
// predicate slot of a static tuple is not an entity id but the predicate's key, the entity_ref of its virtual node: the
// node is the entity of the graph with role predicate_virtual and that entity_ref. The graph's entities, and with them
// every other array, are those of the repeated form (the auxiliary entity and the virtual nodes of the static tuples
// are there), except that the tuples of a graph do not include the static ones: an entity_ref that is a tuple index
// counts the graph's tuples of this batch. A horizon schema has no shared form (FlatOptions::statics must be Repeat),
// and neither has the Simple graph; the numeric relations are never static relations.
//
// Layouts. The segment of cell (g, r) is s = g * R + r in the graph-major layout and s = r * G + g in the
// relation-major one: the relation-major layout holds the tuples of a relation contiguously across the graphs. The two
// layouts are a permutation of each other: task_ids, num_objects, entity_offsets, entity_role, entity_ref,
// relation_counts, the target arrays, goal_complete and every cell's tuples (their order and their entity ids) are
// equal; relation_offsets and relation_arg_offsets are the exclusive prefix sums of the cells' tuple and argument
// counts in segment order, and relation_args is the concatenation of the cells' arguments in segment order. So the cell
// at relation-major segment r * G + g is the cell at graph-major segment g * R + r.
//
// Entity references. Every entity_ref is graph-local or intrinsic to the instance or the catalog, so it does not depend
// on the layout or on the graph's place in the batch. The tuple of a history target entity (and with GoalNodeIn::Plain
// of a goal or subgoal entity) with reference k in graph g is, in the graph-major layout, tuple relation_offsets[g * R]
// + k; in the relation-major layout subtract the counts of the graph's cells (relation_counts[g, 0], relation_counts[g,
// 1], ...) from k until the rest j falls into a cell (g, r), and the tuple is relation_offsets[r * G + g] + j. An
// action entity with reference k stands for the k-th successor of graph g's state in canonical order: row offsets[g] +
// k of an expansion given as `actions` that dropped no row, else the row of graph g whose `index` is k. The history
// step with reference k of graph g is the k-th valid step of the row's history input (counted before
// FlatOptions::history_max_steps drops the oldest steps): its dt is history.dt[g * history.masks.layers + k] and its
// masks are at index k of the row's history masks.
//
// Omitted arrays. With FlatOptions::emit_counts = false a batch has no relation_counts: the tuples of segment s are
// relation_offsets[s + 1] - relation_offsets[s]. When EncodingSchema::implicit_entity_arrays() holds, a batch has no
// entity_role and entity_ref; the implicit values are documented there. Everything else is unchanged.
//
// The tuples of a cell are the atoms of its predicate in the order of the instance's atom slots, which is the
// lexicographic order of their objects; a nullary atom is the unary tuple [auxiliary entity]. The tuples of a goal cell
// are the goal literals of its predicate and sign (plain), or those that hold or do not hold in the row, in the same
// order. A tuple of a goal (subgoal) relation starts with the entity of its literal if every literal the relation can
// hold is a node; with GoalNodeIn::Plain the tuples of the plain relation alone do. The goal entities follow the
// objects and the auxiliary entity, the subgoal entities follow the goal entities, and either are in the order of the
// names of their literals' plain relations, then of the literals' objects, whichever relations and parts the schema
// has. A graph contains nothing that its row and instance do not have. Encoding a slice of a batch gives the slice of
// the batch's encoding, with the offsets rebased (in the graph-major layout; the cells of a relation-major slice are
// the same cells, in the order of their own segments); no entity_ref needs a rebase.
//
// Relation definitions. A custom schema (EncodingSchema::custom: the binding of an EncodingSpec) has the relations of
// its preset, encoded as above, and the relations of its definition, sorted together in one catalog. The tuples of a
// definition's relation come from the row's state words (its fluent, derived and static facts, and differences and
// intersections of them with state-words inputs) or from the call's inputs (EncodeInput::inputs: rows with columns, and
// pairs of them); detail/relations.hpp has the rules. Graph g's cells of both kinds are
// written in relation order, so an entity_ref that is a tuple index counts the tuples of a definition's relations
// before it. After the entities above, a graph has one block per collection of the definition, in collection order: one
// entity per retained row of the collection's input, oldest first, with the collection's entity role and the row's
// index as entity_ref. Such a batch has the arrays of logical_signature(schema) in its result order: the arrays
// above, then per collection (in name order)
//   <name>_offsets       I   [G + 1]   graph g's entities of the collection are entries [offsets[g], offsets[g + 1])
//   <name>_entity        I   [C]       the batch-global id of each
//   <name>_<field>       i32 [C]       per exported field (in name order), the value of the entity's item
// and `sizes` (u64 [6 + collections], write_size_words), with the scalar `version` 2.
//
// Threads. The calls that take a ThreadPool split the graphs into one contiguous slice per member (ThreadPool::slice)
// and run two parallel passes, count and fill, between which the members' sizes are scanned serially. Every position is
// a sum over the graphs before it in batch order, so the output does not depend on the pool size.

#include "mymyr/core/thread_pool.hpp"
#include "mymyr/encoding/buffers.hpp"
#include "mymyr/encoding/context.hpp"
#include "mymyr/encoding/layers.hpp"
#include "mymyr/encoding/options.hpp"
#include "mymyr/rl/expand.hpp"
#include "mymyr/task/slot_map.hpp"

#include <memory>
#include <span>
#include <vector>

namespace mymyr::encoding
{
/// The graphs of a horizon batch: G graphs, each a root state and the nodes below it, as rows of one state batch, and
/// the edges between the nodes. The rows of graph g are [node_offsets[g], node_offsets[g + 1]) of `nodes`; the first of
/// them is the graph's root, so every graph has at least one node, and node k of graph g is row node_offsets[g] + k.
/// The edges of graph g are the entries [edge_offsets[g], edge_offsets[g + 1]) of the edge arrays: edge e leads from
/// node edge_src[e] to node edge_dst[e] (graph-local node indices) by the ground action of schema edge_schema[e] with
/// the objects edge_binding[e * label_width ...] (the first arity-of-the-schema entries; the others are not read). The
/// edges are given as they are: a node may have several incoming edges, or none. rl::expand's rows have this form
/// (schema, binding, label_width).
/// `node_offsets` and `edge_offsets` start at 0. `edge_schema` and `edge_binding` are needed only for a schema with
/// action relations (`label_width` at least the table's), `edge_src` and `edge_dst` only for one with action or parent
/// relations; the other edge arrays may be null then. A schema without either does not read the edges at all.
struct HorizonInput
{
    rl::StateBatchView nodes;           // M node rows (numeric_words must be 0: horizons have no numeric part); the stride is
                                        // honoured
    u64 graphs = 0;                     // G
    const i32* node_offsets = nullptr;  // [G + 1] strictly ascending from 0, the last at most nodes.rows
    const i32* edge_offsets = nullptr;  // [G + 1] ascending from 0
    const i32* edge_src = nullptr;      // [E]
    const i32* edge_dst = nullptr;      // [E]
    const i32* edge_schema = nullptr;   // [E]
    const i32* edge_binding = nullptr;  // [E, label_width]
    u32 label_width = 0;
    /// Optional canonical parent pairs: parent_edges[parent_offsets[g] ... parent_offsets[g + 1]) contains one
    /// graph-local edge index per distinct (source, destination), sorted by that pair. Both arrays must be given
    /// together and describe the same unchanged edges. Builders provide them to avoid sorting pairs during encoding.
    const i32* parent_offsets = nullptr;  // [G + 1], ascending from 0
    const i32* parent_edges = nullptr;    // [parent_pairs]
    u64 parent_pairs = 0;
};

/// The inputs of one batch. With a horizon schema (EncodingSchema::has_horizon) the graphs are those of `horizon` and
/// `states` is empty; `task_ids` and the goals and subgoal layers are then per graph and `derived` per node row (M
/// rows). Without one, `horizon` is empty.
struct EncodeInput
{
    rl::StateBatchView states;      // N rows (numeric_words must be the table's); the stride is honoured
    const i32* task_ids = nullptr;  // [N] the instance of each row; null: instance 0
    const u64* derived = nullptr;   // [N, derived_stride] the derived words of each row; null: evaluated here
    u64 derived_stride = 0;         // words from one row of `derived` to the next (at least max_derived_words())
    // The previous state of each row, for a schema with added or kept parts of the goals (EncodingSchema::
    // reads_previous), which needs it, and for no other one: N rows as wide as those of `states`, whose slots they have
    // (the slot maps map them too). At the first state of an episode it is the state itself: then no goal is newly
    // satisfied or unsatisfied. The history steps are not read for it. `previous_derived` are the derived words of the
    // rows [N, previous_derived_stride]; null: evaluated here.
    rl::StateBatchView previous{};
    const u64* previous_derived = nullptr;
    u64 previous_derived_stride = 0;
    // The goal of each row, replacing its instance's goal (and its constant part): masks over the fluent slots, as the
    // goal masks of rl (rl::goal_masks) and, optionally, over the derived slots, `goal_pos` and `goal_neg` both or
    // neither, likewise the derived pair. A row of a mask array is `*_words` wide, at least as wide as the words (derived
    // words) of every instance in the batch; `*_stride` is the distance between consecutive rows, 0 for one row that
    // every graph shares. Bits of slots an instance does not have are an error. The goal of such a row is complete.
    // `goal_constants` are its constant literals (of layer 0), the literals of fixed truth that the masks cannot hold;
    // they need the masks.
    const u64* goal_pos = nullptr;
    const u64* goal_neg = nullptr;
    u64 goal_stride = 0;
    u32 goal_words = 0;
    const u64* goal_derived_pos = nullptr;
    const u64* goal_derived_neg = nullptr;
    u64 goal_derived_stride = 0;
    u32 goal_derived_words = 0;
    ConstantInput goal_constants{};
    // The successors of each row, as rl::expand returns them (null: no action tuples). The graph of row g has one action
    // entity per distinct ground action among the expansion rows [offsets[g], offsets[g + 1]), which must be the rows of
    // the same state g: canonical order (by schema, then lexicographically by binding), the labels of the row's instance,
    // and `parent` (when written) naming g. With `index` (rl::expand's drop_noops) the rows may be a subsequence of the
    // canonical order: `index` is each row's position in it (strictly ascending per state), and it is the action
    // entity's `entity_ref`. The expansion must not have overflowed, and needs `offsets`, `schema` and `binding`;
    // `label_width` at least the table's. The schema must have action relations. The graph only reads the labels and
    // `index`: the successor states, goal flags, digests and derived words of the expansion are not used.
    const rl::Expansion* actions = nullptr;
    // The subgoal layers of each row: layer l fills the subgoal relations of level l + 1 (at most max_goal_level
    // layers). repeated_literals places literals listed at several levels; each cell contains unique tuples.
    // Needs subgoal relations in the schema. `subgoal_constants` are the constant literals of the layers (layer l of
    // a literal: layer l of the masks); they need the masks.
    LayerInput subgoals{};
    ConstantInput subgoal_constants{};
    // The history steps of each row. Needs the history lane in the options.
    HistoryInput history{};
    // The graphs of a horizon schema.
    HorizonInput horizon{};
    /// Host-only source fluent slots -> instance fluent slots. With a map, states.words is the source width;
    /// derived, goal, subgoal and history masks still use the destination slots. Numeric words retain their order.
    const u32* slot_map = nullptr;
    u32 slot_map_size = 0;
    /// Optional per-row maps [N], taking precedence over slot_map. A null data pointer means an unmapped row.
    const SlotMapView* slot_maps = nullptr;
    /// The inputs of a custom schema's definition (EncodingSchema::spec): one InputArrays per SpecProgram::inputs entry,
    /// in that order (`num_inputs` of them; a definition without inputs takes none). A required input must be given,
    /// an optional one may be missing (an entry with null arrays).
    const InputArrays* inputs = nullptr;
    u32 num_inputs = 0;
};

/// The graphs a pool member should have at least: waking a member costs about as much as encoding several hundred
/// graphs, so a batch is split over members only as far as each gets this many, and a batch of at most this many
/// graphs is encoded on the calling thread whatever the size of the pool.
inline constexpr u64 k_graphs_per_member = 1024;

/// Working memory of encoder calls: per-member graph sizes, derived words and tallies. It is reused across calls (grown
/// as needed). One scratch serves one call at a time, and fill() needs the scratch of the count() just before it: any
/// other call on the scratch in between (an encode in any form included) drops that count.
class EncodeScratch
{
public:
    EncodeScratch();
    ~EncodeScratch();
    EncodeScratch(const EncodeScratch&) = delete;
    EncodeScratch& operator=(const EncodeScratch&) = delete;

    /// The scratch of the calling thread, kept for the life of the thread: the one for calls that do not own a scratch
    /// (it is warm once the thread has encoded). It serves one call at a time, like any scratch.
    [[nodiscard]] static EncodeScratch& of_this_thread();

    struct Impl;
    [[nodiscard]] Impl& impl() noexcept { return *m_impl; }

private:
    std::unique_ptr<Impl> m_impl;
};

class FlatEncoder
{
public:
    /// Throws std::invalid_argument ("mymyr: encoding: ...") for invalid options.
    [[nodiscard]] static std::shared_ptr<const FlatEncoder> create(rl::TaskTablePtr table, const FlatOptions& options);
    [[nodiscard]] static std::shared_ptr<const FlatEncoder> create(TaskPtr task, const FlatOptions& options);
    /// The encoder of the relation definition `spec` (frozen by the call) bound to `table`'s domain, with the physical
    /// options `physical`. An unchanged preset gives the encoder create(table, preset options with `physical`) gives;
    /// any other definition a custom schema (EncodingSchema::create(table, spec, physical)) and its context
    /// (EncodingContext::create). Throws std::invalid_argument for a definition that does not bind.
    [[nodiscard]] static std::shared_ptr<const FlatEncoder> create(rl::TaskTablePtr table, const EncodingSpec& spec,
                                                                   const PhysicalOptions& physical = {});
    [[nodiscard]] static std::shared_ptr<const FlatEncoder> create(TaskPtr task, const EncodingSpec& spec,
                                                                   const PhysicalOptions& physical = {});

    [[nodiscard]] const rl::TaskTable& table() const noexcept { return m_context->table(); }
    [[nodiscard]] const rl::TaskTablePtr& table_ptr() const noexcept { return m_context->table_ptr(); }
    [[nodiscard]] const EncodingSchema& schema() const noexcept { return *m_schema; }
    [[nodiscard]] const std::shared_ptr<const EncodingSchema>& schema_ptr() const noexcept { return m_schema; }
    [[nodiscard]] const EncodingContext& context() const noexcept { return *m_context; }
    [[nodiscard]] const std::shared_ptr<const EncodingContext>& context_ptr() const noexcept { return m_context; }
    /// rl::TaskTable::fingerprint of the table, the batches' table_fingerprint.
    [[nodiscard]] u64 table_fingerprint() const noexcept { return m_table_fingerprint; }

    /// Encodes the rows on the calling thread into a new bundle. Const and reentrant. Throws std::invalid_argument for
    /// invalid input (a task id out of range, a row narrower than its instance, a state or goal bit its instance does
    /// not have, a goal mask narrower than its instance, goal masks without their pair, subgoal layers or history steps
    /// that the schema has no relations for, that are narrower than their instance or set a bit it does not have,
    /// constant literals without their masks or that detail::constant_fault refuses, a
    /// history count beyond its row's steps, a number of numeric words other than the table's, expansion rows that are not the canonical rows of their
    /// state) and
    /// std::overflow_error when a count exceeds the index type.
    [[nodiscard]] std::shared_ptr<const rl::ArrayBundle> encode(const EncodeInput& in) const;
    /// The same on the members of `pool` (graphs are split over at most ceil(graphs / k_graphs_per_member) of them, on
    /// the calling thread alone for a small batch). The bundle is bitwise equal for every pool size. `scratch` is not
    /// shared with a concurrent call.
    [[nodiscard]] std::shared_ptr<const rl::ArrayBundle> encode(const EncodeInput& in, ThreadPool& pool,
                                                                EncodeScratch& scratch) const;

    /// The capacity form into a new bundle whose variable-size arrays (the entity arrays, relation_args, the target
    /// entity and group arrays and the history entity and dt arrays) have the capacities' sizes. The arrays hold the
    /// batch in their first `sizes.entities` / `sizes.args` / ... entries and are zero beyond; if `sizes.overflow` is
    /// set, every array is zero (no valid encoding). `sizes` is set to the true sizes, and `extra` (if not null) to the
    /// true numeric count and static block sizes; a numeric count past capacities.numeric sets k_overflow_capacity.
    /// With shared statics the static blocks have capacities too (`static_capacities`: the arrays static_task_ids and
    /// static_args, and static_offsets and static_arg_offsets for that many blocks, have these sizes; the entries past
    /// the batch's blocks are zero, the offsets past them repeat their last entry), and a static size past its capacity
    /// sets k_overflow_capacity. `static_capacities` and `extra` are required with shared statics, and
    /// `static_capacities` must be null otherwise.
    /// A custom schema with collections takes the capacity of each collection's arrays in `collection_capacities`
    /// (SpecProgram::collections order); a collection past its capacity sets k_overflow_capacity.
    [[nodiscard]] std::shared_ptr<const rl::ArrayBundle> encode_capacity(
        const EncodeInput& in, const BatchShape& capacities, ThreadPool& pool, EncodeScratch& scratch,
        FlatSizes& sizes, const StaticShape* static_capacities = nullptr, ExtraSizes* extra = nullptr,
        std::span<const u64> collection_capacities = {}) const;

    /// Throws std::invalid_argument for the subgoal layers and history steps of `in` that the input alone shows
    /// invalid: given for a schema without subgoal or history relations, more layers than levels, a missing pair of
    /// masks or dt, a row stride below the layers. The rows' words, bits and history counts are checked by count().
    void check_layer_inputs(const EncodeInput& in) const;

    /// The capacity form, step one: checks the input (the exceptions of encode, except std::overflow_error), counts and
    /// scans the batch, and returns its true sizes; `overflow` has k_overflow_index set when a size or count does not
    /// fit the index type. `scratch` keeps the counts for fill(). `extra` (if not null) receives the numeric count,
    /// with shared statics the sizes of the static blocks, which also count for the index type, and of a custom schema
    /// the entities of each collection. A custom schema's inputs are checked like the states: std::invalid_argument
    /// names the row and the input for missing required inputs, arrays whose shapes do not fit the definition, and per
    /// row a count outside [0, rows] or [0, items], an object of a live row outside its instance, a ring head outside
    /// [0, items), state words narrower than the row's instance or with a bit it does not have.
    [[nodiscard]] FlatSizes count(const EncodeInput& in, ThreadPool& pool, EncodeScratch& scratch,
                                  ExtraSizes* extra = nullptr) const;
    /// Step two: writes the batch counted by the count() of this encoder just before it on `scratch` (`in` and `sizes`
    /// must be that call's) into `out`, the static blocks included. Requires sizes.overflow == 0 and the buffers as
    /// described at FlatBuffers; throws std::invalid_argument otherwise, and when `scratch` does not hold this
    /// encoder's count of `in`: the count of another encoder (also of the same definition and table) is not one, and
    /// another call on `scratch` since that count, an encode, encode_into or encode_capacity of any input included,
    /// drops it.
    void fill(const EncodeInput& in, const FlatSizes& sizes, const FlatBuffers& out, ThreadPool& pool,
              EncodeScratch& scratch) const;
    /// Both steps against capacities: counts, and fills `out` iff the sizes fit the index type and `capacities`. The
    /// returned sizes are true; if they overflow, no array of `out` is written. Entries of `out` past the sizes are
    /// left as they were. Reuses the buffers of `scratch`. `static_capacities` and `extra` are as at encode_capacity.
    FlatSizes encode_into(const EncodeInput& in, const BatchShape& capacities, const FlatBuffers& out,
                          ThreadPool& pool, EncodeScratch& scratch, const StaticShape* static_capacities = nullptr,
                          ExtraSizes* extra = nullptr, std::span<const u64> collection_capacities = {}) const;
    /// The capacity form's tails: zeroes the entries of `out` (arrays with the sizes that encode_capacity gives for
    /// `graphs` rows, `capacities` and `static_capacities`, edge_index with an edge_stride of 2 * capacities.args) past
    /// the sizes of a batch that fits them (`sizes`, `extra`: an encode_into's), and sets the offsets of the static
    /// blocks past the batch's to their last entry, so that the arrays equal those of an encode_capacity of the same
    /// input.
    /// `static_capacities` is ignored unless the schema shares its statics.
    void clear_capacity_tails(const FlatBuffers& out, const FlatSizes& sizes, const ExtraSizes& extra, u64 graphs,
                              const BatchShape& capacities, const StaticShape& static_capacities,
                              std::span<const u64> collection_capacities = {}) const;

private:
    FlatEncoder();
    /// An uninitialized bundle with the pointers to its arrays (null for an array the schema omits).
    struct Allocation
    {
        std::shared_ptr<rl::ArrayBundle> bundle;
        FlatBuffers buffers;
        std::vector<CollectionBuffers> collections;  // what buffers.collections points at
        std::vector<i32*> fields;                    // what the collections' fields point at
        u64* size_words = nullptr;                   // a custom schema's `sizes` array
    };
    /// An uninitialized bundle of `graphs` graphs with room for `entities` entities, `args` tuple arguments, `targets`
    /// targets, `history` history steps, `numeric` numeric values, with the Simple graph `nodes` nodes and `edges` edges
    /// and, with shared statics, the static blocks of `statics`.
    /// A custom schema's batch also has the arrays of its collections, `collections[k]` entities each, and its size
    /// words (FlatBuffers::collections points at buffers the allocation owns).
    [[nodiscard]] Allocation allocate(u64 graphs, u64 entities, u64 args, u64 targets, u64 history, u64 numeric,
                                      u64 nodes, u64 edges, const StaticShape& statics,
                                      std::span<const u64> collections = {}) const;
    /// Throws std::invalid_argument unless `out` has every array of the schema that a batch of `sizes` (with `numeric`
    /// numeric tuples, the static blocks `statics` and `collection_sizes` entities of each collection of a custom
    /// schema) writes, and no other.
    void check_buffers(const FlatBuffers& out, const FlatSizes& sizes, u64 numeric, const StaticSizes& statics,
                       std::span<const u64> collection_sizes) const;
    /// Throws std::overflow_error for the first size of a batch of `graphs` graphs (`sizes`, `extra`) that does not fit
    /// the index type.
    void throw_index_overflow(u64 graphs, const FlatSizes& sizes, const StaticSizes& statics,
                              std::span<const u64> collections) const;
    /// count() and fill() for a horizon schema (horizon.cpp).
    [[nodiscard]] FlatSizes count_horizon(const EncodeInput& in, ThreadPool& pool, EncodeScratch& scratch) const;
    void fill_horizon(const EncodeInput& in, const FlatSizes& sizes, const FlatBuffers& out, ThreadPool& pool,
                      EncodeScratch& scratch) const;
    /// The number of graphs of a batch: the rows of `in.states`, or the graphs of `in.horizon`.
    [[nodiscard]] u64 graphs_of(const EncodeInput& in) const noexcept;

    std::shared_ptr<const EncodingSchema> m_schema;
    std::shared_ptr<const EncodingContext> m_context;
    u64 m_table_fingerprint = 0;  // rl::TaskTable::fingerprint of the table
    u64 m_id = 0;                 // unique in the process: the encoder of a scratch's count
};

/// The size words of a batch (the `sizes` result of logical_signature): its entities, tuples, args, targets and history
/// steps, its overflow flags (the status: k_overflow_* bits), then the entities of each collection of a custom schema
/// (ExtraSizes::collections): 6 + extra.collections.size() words.
void write_size_words(u64* out, const FlatSizes& sizes, const ExtraSizes& extra);

namespace detail
{
/// Throws std::overflow_error unless `value` fits the index type; `what` names the counted thing.
void check_index_range(u64 value, IndexType index, const char* what);
struct InputView;
/// The views of the inputs `in` gives a custom schema's definition `program` (`views`, one per SpecProgram::inputs
/// entry). Throws std::invalid_argument for an input list that is not the definition's, a missing required input and
/// arrays that do not fit their input's kind. Reads no array.
void bind_input_views(const SpecProgram& program, const EncodeInput& in, std::vector<InputView>& views);
}
}
