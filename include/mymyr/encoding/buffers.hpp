#pragma once

// The sizes and destination arrays of the capacity form of the relational encoder (encoder.hpp, cuda/encoding.hpp):
// plain structs, so that device code can use them.

#include "mymyr/core/types.hpp"
#include "mymyr/encoding/layers.hpp"

#include <vector>

namespace mymyr::encoding
{
/// Capacities of the arrays of a batch: graphs bound the per-graph and per-cell arrays, entities the entity arrays,
/// args the entries of relation_args, targets the target_entity and target_group arrays, history the history_entity
/// and history_dt arrays, and numeric the entries of numeric_values (only a schema that stores numeric values has a
/// numeric capacity; the true count is FlatEncoder::numeric_tuples). Tuple counts have no separate capacity: the only
/// arrays indexed by tuple are the Simple node arrays, which simple_node_capacity bounds.
struct BatchShape
{
    u64 graphs = 0;
    u64 entities = 0;
    u64 args = 0;
    u64 targets = 0;
    u64 history = 0;
    u64 numeric = 0;
    [[nodiscard]] friend bool operator==(const BatchShape&, const BatchShape&) noexcept = default;
};

/// The graphs a live count gives a batch of `graphs` rows: the count clamped to [0, graphs], so that a negative count
/// gives none and a count past the rows all of them. Every call that takes a live count (the host call, the device
/// encodes, the framework calls) reads it so.
[[nodiscard]] MYMYR_HD constexpr u64 live_graphs(i64 count, u64 graphs)
{
    return count <= 0 ? 0 : static_cast<u64>(count) < graphs ? static_cast<u64>(count) : graphs;
}

/// The Simple nodes (entities and tuples) of a batch of `graphs` graphs within `capacities`, at most: a tuple with
/// arguments takes at least one of the args, and a cell of a relation without argument slots holds at most one tuple,
/// the empty one. `graphs` are those the per-graph arrays are laid out for (the rows of a host call, the graph capacity
/// of a device output); `argumentless_relations` is the schema's number of such relations
/// (EncodingSchema::argumentless_relations).
MYMYR_HD u64 simple_node_capacity(u64 graphs, const BatchShape& capacities, u64 argumentless_relations)
{
    return capacities.entities + capacities.args + graphs * argumentless_relations;
}

/// Capacities of the static blocks of a batch with shared statics: the instances that have a block and the entries of
/// static_args. Tuples have no separate capacity because no static array is indexed by tuple. Kept apart from
/// BatchShape because only encoders that store the static tuples once per instance have these arrays.
struct StaticShape
{
    u64 instances = 0;
    u64 args = 0;
    [[nodiscard]] friend bool operator==(const StaticShape&, const StaticShape&) noexcept = default;
};

/// The true sizes of the static blocks: the distinct instances of the batch's graphs, and the tuples and arguments of
/// their blocks.
struct StaticSizes
{
    u64 instances = 0;
    u64 tuples = 0;
    u64 args = 0;
};

/// The true sizes of a batch that its FlatSizes do not hold (the FlatSizes keep the six words of the device's sizes):
/// its numeric values and its static blocks.
struct ExtraSizes
{
    u64 numeric = 0;        // the numeric tuples, the length of numeric_values (0 if the schema stores none)
    StaticSizes statics{};  // the static blocks (all 0 unless the schema shares its statics)
    /// A custom schema: the entities of each collection of its definition (SpecProgram::collections order), the length
    /// of the collection's arrays; empty for any other schema.
    std::vector<u64> collections;
};

/// Flags of FlatSizes::overflow.
inline constexpr u32 k_overflow_capacity = 1;  // some size exceeds its capacity
inline constexpr u32 k_overflow_index = 2;     // some size or count does not fit the index type
inline constexpr u32 k_overflow_input = 4;     // a row is invalid: a task id outside the table, a state row or goal mask
                                               // narrower than its instance, or a bit its instance does not have.
                                               // Device calls report it here, host calls throw

/// The true sizes of a batch (not clipped to any capacity) and whether the batch can be written. A POD, so that a
/// device call can return it in the same form; its six 64-bit words are entities, tuples, args, targets, history
/// and the overflow flags, and no byte of it is padding.
struct FlatSizes
{
    u64 entities = 0;
    u64 tuples = 0;
    u64 args = 0;
    u64 targets = 0;
    u64 history = 0;
    u32 overflow = 0;  // k_overflow_* flags; 0: the batch fits
    u32 reserved = 0;  // always 0: the flags fill a 64-bit word
    [[nodiscard]] bool overflowed() const noexcept { return overflow != 0; }
};
static_assert(sizeof(FlatSizes) == 6 * sizeof(u64));

/// The destination arrays of one collection of a custom schema's definition: `offsets` [G + 1] and `entity` [C] in the
/// index type, and one int32 [C] array per exported field of the collection (`fields`, in the collection's field
/// order). Graph g's entities of the collection are the entries [offsets[g], offsets[g + 1]): entity[k] is the
/// batch-global entity id and fields[f][k] the value of field f of its item. `entity` and the fields hold at least the
/// collection's entities (ExtraSizes::collections).
struct CollectionBuffers
{
    void* offsets = nullptr;
    void* entity = nullptr;
    i32* const* fields = nullptr;
};

/// The arrays of one input of a custom schema's definition (SpecProgram::Input) for a call of G rows; the caller owns
/// them. State words: `words` [G, stride] (u64), the first `width` words of a row being its fluent words, numbered by
/// the row's task like the states.
///
/// Rows: `count` [G] (int32) and per column an array [G, items, ...]: the first count[g] rows of graph g, count[g] in
/// [0, items], oldest first. With `head` [G] (the ring form) row p of graph g (0 the oldest) is at physical slot
/// (head[g] + p) mod items, head[g] in [0, items) when items > 0. With `offsets` [G + 1] (int32) in place of `count`
/// (the ragged form) the arrays are [items, ...] and graph g has the rows [offsets[g], offsets[g + 1]). A row's index
/// (a collection's entity_ref, and what references to it hold) is its place p; with `first` [G] references hold
/// first[g] + p, the serial numbers of a log whose oldest row left has the number first[g], and one below first[g]
/// names no row. Rows past a count are padding and never read. A missing optional input has null `words`, or neither
/// `count` nor `offsets`: no bit, no row.
///
/// `fields` has one array per column, in the input's order. An I32 or Ref column is [G, items] (int32), an Objects
/// column [G, items, arity] (int32, instance-local object ids). The entries of the columns of other types are null: a
/// SignedMasks column is `masks`, whose `pos`/`neg` [G, items, words] (u64, the row's literals over the fluent slots of
/// the graph's task, `stride` the words of a graph, `words` of a row) and optional `derived_pos`/`derived_neg`
/// [G, items, derived_words] (`layers` unused); a TaggedBinding column is `schema` [G, items] (int32: a table schema
/// id, or -1 for a row without an action) and `binding` [G, items, binding_width] (int32: the action's instance-local
/// objects up to its schema's arity, -1 past it); and the States columns are in `states`, an array with an entry per
/// column of the input (those of other types unused): `words` [G, items, stride], the first `width` of a row its fluent
/// words, and `derived` [G, items, derived_stride], its derived words; without them they are evaluated here.
///
/// A plain list of objects (SpecProgram::Input::list_arity) has its one column in `objects` [G, rows, arity] and `rows`
/// in place of `items`.
struct InputArrays
{
    const u64* words = nullptr;
    u64 stride = 0;
    u32 width = 0;
    const i32* count = nullptr;
    const i32* objects = nullptr;
    u64 rows = 0;
    const i32* head = nullptr;
    const i32* const* fields = nullptr;
    u64 items = 0;
    LayerInput masks{};
    const i32* schema = nullptr;
    const i32* binding = nullptr;
    u32 binding_width = 0;
    const i32* offsets = nullptr;
    const i32* first = nullptr;
    const StateColumn* states = nullptr;

    /// The call gives the input: its words, or its rows in one of their forms.
    [[nodiscard]] bool present() const noexcept { return words || count || offsets; }
    /// Rows in a form that the executor of row links alone reads (detail/row_links.hpp).
    [[nodiscard]] bool linked() const noexcept { return offsets || first; }
};

/// The destination arrays of a batch of G graphs and R relations, typed by the index type of the options (int32 or
/// int64). The caller owns them. Arrays of size G, G + 1, G * R or G * R + 1 must have that size; relation_args,
/// entity_role, entity_ref, target_entity, target_group, history_entity and history_dt must hold at least the sizes of
/// the batch (FlatSizes). entity_role and entity_ref must be null iff the schema has implicit entity arrays,
/// relation_counts iff it does not store counts, goal_complete iff it has no goal relations, the three target arrays
/// iff it has no targets, the three history arrays iff it has no history. The relation arrays (relation_counts,
/// relation_offsets, relation_arg_offsets, relation_args) are null iff the schema does not store them
/// (EncodingSchema::emits_relations), the Simple arrays (node_offsets, node_label, edge_offsets, edge_index,
/// edge_label) are null iff it does not store the Simple graph. numeric_values is null iff the schema does not store
/// numeric values (EncodingSchema::stores_numeric_values) and node_value iff it does not store node values
/// (stores_node_value); numeric_values holds at least the batch's numeric tuples, node_value at least its nodes.
/// Nothing is written past the sizes: the entries of the variable-size arrays beyond them keep their old values.
///
/// The Simple arrays hold the nodes (entities + tuples of the batch, at most simple_node_capacity) and edges (twice the
/// args): node_label holds at least the nodes and edge_label at least the edges, and edge_index is two rows of
/// `edge_stride` entries each (at least the edges), row 0 the sources and row 1 the targets.
struct FlatBuffers
{
    i32* task_ids = nullptr;
    void* num_objects = nullptr;
    void* entity_offsets = nullptr;
    u8* entity_role = nullptr;
    void* entity_ref = nullptr;
    void* relation_counts = nullptr;
    void* relation_offsets = nullptr;
    void* relation_arg_offsets = nullptr;
    void* relation_args = nullptr;
    u8* goal_complete = nullptr;
    void* target_offsets = nullptr;
    void* target_entity = nullptr;
    u8* target_group = nullptr;
    // The static blocks, present iff the schema shares its statics (EncodingSchema::shared_statics): the arrays
    // static_task_ids [I_b], static_offsets and static_arg_offsets [I_b * R_s + 1], static_args [A_s] and
    // static_relations [R_s]. static_offsets and static_arg_offsets must hold I_b * R_s + 1 entries (the entries of the
    // blocks), static_task_ids I_b and static_args the arguments of the blocks (ExtraSizes::statics); static_relations is always
    // R_s entries. The destination arrays of a capacity form may be longer; the encoder writes only the blocks' entries.
    i32* static_task_ids = nullptr;
    void* static_offsets = nullptr;
    void* static_arg_offsets = nullptr;
    void* static_args = nullptr;
    void* static_relations = nullptr;
    void* history_offsets = nullptr;
    void* history_entity = nullptr;
    i32* history_dt = nullptr;
    void* node_offsets = nullptr;   // [G + 1]
    i32* node_label = nullptr;
    void* edge_offsets = nullptr;   // [G + 1]
    void* edge_index = nullptr;     // [2, edge_stride]
    u64 edge_stride = 0;
    i32* edge_label = nullptr;
    void* numeric_values = nullptr;  // [T_num] float or double (FlatOptions::numeric_dtype)
    f32* node_value = nullptr;       // [V]
    // A custom schema with collections: one entry per collection of its definition (SpecProgram::collections order),
    // null for any other schema.
    const CollectionBuffers* collections = nullptr;
};
}
