#pragma once
// Pointer-and-size views shared by the host API and device kernels.
#include "mymyr/encoding/buffers.hpp"
#include "mymyr/encoding/layers.hpp"
#include "mymyr/encoding/options.hpp"

namespace mymyr::encoding
{
struct SpecProgram;
}

namespace mymyr::cuda
{
/// Contiguous device arrays of N atoms: table domain predicate ids and instance-local objects, padded with -1.
struct DeviceLiteralInput
{
    u64 count = 0;
    u32 width = 0;
    const i32* predicates = nullptr;
    const i32* objects = nullptr;
    const i32* task_ids = nullptr;
};

/// Each literal's sign, row and optional layer; task_ids in DeviceLiteralInput is per row for mask building.
struct DeviceLiteralPlacement
{
    const u8* positive = nullptr;
    const i32* rows = nullptr;
    const i32* layers = nullptr;
    u32 num_rows = 0, num_layers = 1;
};

/// Zero-initialized device destinations. Masks are [rows, layers, words], unsatisfiable is u32 [rows, layers].
/// Status is one u64: bit 2 (value 4) reports an invalid literal, task id, row or layer; invalid entries are skipped.
struct DeviceLiteralMasks
{
    u64* pos = nullptr;
    u64* neg = nullptr;
    u64* derived_pos = nullptr;
    u64* derived_neg = nullptr;
    u32* unsatisfiable = nullptr;
    u64* status = nullptr;
    u32 words = 0, derived_words = 0;
};

/// Which arrays a batch stores (see encoding/encoder.hpp). entity_role and entity_ref come together, as do the three
/// target arrays.
struct OutputArrays
{
    bool entity_arrays = true;
    bool counts = true;
    bool goal_complete = false;
    bool targets = false;
    bool history = false;  // history_offsets, history_entity and history_dt
    bool numeric = false;
    encoding::NumericDtype numeric_dtype = encoding::NumericDtype::F32;
    bool relations = true;
    bool simple = false;
    bool shared_statics = false;
    u32 static_relations = 0;
    u32 argumentless_relations = 0;  // EncodingSchema::argumentless_relations: they bound the Simple nodes
    [[nodiscard]] friend bool operator==(const OutputArrays&, const OutputArrays&) noexcept = default;
};
/// Where an encoding writes: the arrays of a batch (the pointers of arrays it does not store are null), the capacities
/// of the variable-size arrays, and the device address of the FlatSizes that receives the true sizes. The arrays hold at
/// least the capacities' entries, the others the entries their sizes follow from (encoding::FlatBuffers).
struct DeviceOutput
{
    encoding::FlatBuffers arrays;
    encoding::BatchShape capacities;
    encoding::FlatSizes* sizes = nullptr;
    /// Temporary relation storage for Simple-only filling: [graphs * relations + 1] offsets and argument offsets,
    /// and [capacities.args] arguments, all of the schema's index type. Null when relation arrays are stored.
    void* scratch_relation_offsets = nullptr;
    void* scratch_relation_arg_offsets = nullptr;
    void* scratch_relation_args = nullptr;
    /// Zero the variable arrays' unused tails, and all output arrays on overflow, in the fill kernel.
    bool zero_unused = false;
    /// Optional device scalar receiving the number of graphs (the live ones of a dynamically sized input). The per-graph
    /// and per-cell arrays past the live graphs of such an input are zero up to the graph capacity.
    u64* graphs = nullptr;
    /// Optional device scalar receiving the number of numeric values, including on count-only calls.
    u64* numeric_size = nullptr;
    /// Shared-static output capacities and device counts. Required exactly for shared-static schemas; the counts
    /// remain on the device. FlatSizes::overflow also reports a static capacity or index overflow.
    encoding::StaticShape static_capacities{};
    encoding::StaticSizes* static_sizes = nullptr;
    /// A custom schema with collections (EncodingSchema::custom): `arrays.collections` (a host array of one
    /// CollectionBuffers per collection of its definition, with device arrays) and the capacity of each collection's
    /// entity and field arrays (`collection_capacities`, host, one per collection). `sizes` then points at the
    /// 6 + collections size words of encoding::write_size_words: the FlatSizes, then each collection's entities. A
    /// collection past its capacity sets k_overflow_capacity.
    const u64* collection_capacities = nullptr;
};
/// Device expansion labels. The offsets delimit one canonical (schema, binding) run per parent row; capacity bounds
/// every label array, including unused capacity tails. `status` (optional) is the expansion's device uint32 status word
/// (DeviceExpander::expand_async): bit 0 reports expansion capacity overflow, bit 1 reports invalid input. `index`
/// (optional) is each row's position in its parent's full canonical successor order (a no-op-dropping expansion's
/// rows), the `entity_ref` of its action entity. Of a circular row view the offsets are in the order of the live rows,
/// from the ring's head on, and start at 0 like any.
struct DeviceActionInput
{
    const i32* offsets = nullptr;  // [graphs + 1]
    const i32* schema = nullptr;   // [capacity]
    const i32* binding = nullptr;  // [capacity, label_width]
    const i32* parent = nullptr;   // optional [capacity]
    u64 capacity = 0;
    u32 label_width = 0;
    const u32* status = nullptr;
    const i32* index = nullptr;  // optional [capacity], strictly ascending within each parent's rows
};

/// A horizon in device memory. Edge endpoints are graph-local node indices. Node and edge offsets start at zero
/// and delimit disjoint graph slices. Scratch holds horizon_scratch_words() uint32 words,
/// remains alive and unchanged between count and fill, and belongs to this call (including captured replays).
struct DeviceHorizonInput
{
    const i32* node_offsets = nullptr;  // [graphs + 1], strictly ascending
    const i32* edge_offsets = nullptr;  // [graphs + 1], nondecreasing
    const i32* src = nullptr;
    const i32* dst = nullptr;
    const i32* schema = nullptr;
    const i32* binding = nullptr;
    u64 nodes = 0, edges = 0;           // capacities of the node rows and edge arrays
    u32 label_width = 0;
    u32* scratch = nullptr;
    u64 scratch_words = 0;
    /// Optional device status of the expansion that produced the horizon (DeviceExpander::expand_async): bit 0 says
    /// its successors exceed its capacity, and the batch reports k_overflow_capacity instead of the invalid node
    /// offsets that follow from it; bit 1 says a parent row is invalid, and the batch reports k_overflow_input.
    const u32* expansion_status = nullptr;
};

/// Canonical edges and kinship storage. Cousin rows are gathered on demand so scratch is linear in the input size.
MYMYR_HD constexpr u64 horizon_scratch_words(u64 graphs, u64 nodes, u64 edges)
{
    return 6 * graphs + 8 * nodes + 5 * edges;
}

/// Recorded transitions of a deduplicated state space. The CSR and labels are immutable device arrays.
struct DeviceHorizonSpace
{
    const u64* rows = nullptr;
    const u64* offsets = nullptr;
    const u32* targets = nullptr;
    const u32* schemas = nullptr;
    const u32* bindings = nullptr;
    u32 states = 0, words = 0, label_width = 0;
    u64 edges = 0;
};

/// Output of a breadth-first traversal of recorded state ids, with compact graph slices and graph-local endpoints.
/// Storage holds graphs * min(limit or states, states) node rows and graphs * edges edge rows.
/// Scratch holds space_horizon_scratch_bytes(states, edges, graphs) bytes at a 256-byte aligned address.
/// The builder reads roots[graphs], writes offsets[graphs + 1], and keeps at most limit nodes per graph (0: states).
/// A limit reached with truncate=false or an invalid root writes negative offsets; truncated[graphs] records limits.
struct DeviceSpaceHorizonBuild
{
    const i32* roots = nullptr;
    u32 graphs = 0, depth = 1, limit = 0;
    bool truncate = false;
    u64* nodes = nullptr;
    i32* node_offsets = nullptr;
    i32* edge_offsets = nullptr;
    i32* src = nullptr;
    i32* dst = nullptr;
    i32* schema = nullptr;
    i32* binding = nullptr;
    void* scratch = nullptr;
    u64 scratch_bytes = 0;
    u8* truncated = nullptr;
};

/// The states that the expansion rows of a call lead to (DeviceExpansion::succ), in device memory. Without `derived`
/// the encoder evaluates the axioms of the states itself, where the definition reads derived atoms of them.
struct DeviceAfterInput
{
    const u64* succ = nullptr;     // [capacity, stride] the fluent words of each state
    u64 stride = 0;                // words from one state to the next
    u32 words = 0;                 // of a state, at least those of every instance with expansion rows
    const u64* derived = nullptr;  // optional [capacity, derived_stride]
    u64 derived_stride = 0;
};

/// What a call of a definition whose rows refer to each other, or of any definition over ragged rows, needs of the
/// scratch beside its batch shape: it follows from the extents of the call's inputs and expansion rows
/// (DeviceEncoder::link_scratch), and is zero for any other call. Scratch for the maximum of several (max) holds each.
struct LinkScratch
{
    u64 words = 0;    // u32 words of the tables of its graphs
    u64 rows = 0;     // the most rows whose derived words one evaluation takes
    u64 derived = 0;  // u64 words of derived words of rows and of states after actions
    [[nodiscard]] friend bool operator==(const LinkScratch&, const LinkScratch&) noexcept = default;
    [[nodiscard]] static constexpr LinkScratch max(const LinkScratch& a, const LinkScratch& b) noexcept
    {
        return {a.words > b.words ? a.words : b.words, a.rows > b.rows ? a.rows : b.rows,
                a.derived > b.derived ? a.derived : b.derived};
    }
};

/// The rows of a batch, in device memory, as encoding::EncodeInput gives them to the host encoder.
struct DeviceEncodeInput
{
    u64 graphs = 0;
    const u64* states = nullptr;    // [graphs, state_stride] the atom words of each row
    u64 state_stride = 0;           // words from one row to the next (at least state_words)
    u32 state_words = 0;            // the words of a row, at least those of every instance in the batch
    const i32* task_ids = nullptr;  // [graphs] the instance of each row; null: instance 0
    // The derived words of each row. Null: evaluate the instances' axioms on this call's stream into scratch.
    // Supplied words take precedence over evaluation.
    const u64* derived = nullptr;
    u64 derived_stride = 0;
    // The previous state of each row, for a schema with added or kept parts of the goals, with the rules of
    // encoding::EncodeInput: [graphs, previous_stride] rows as wide as the states (their numeric words included), in
    // the row order of the states, and their derived words. Null `previous_derived`: evaluated like those of the
    // states.
    const u64* previous = nullptr;
    u64 previous_stride = 0;
    const u64* previous_derived = nullptr;
    u64 previous_derived_stride = 0;
    // The goal of each row, replacing its instance's goal, with the layout and rules of encoding::EncodeInput.
    const u64* goal_pos = nullptr;
    const u64* goal_neg = nullptr;
    u64 goal_stride = 0;
    u32 goal_words = 0;
    const u64* goal_derived_pos = nullptr;
    const u64* goal_derived_neg = nullptr;
    u64 goal_derived_stride = 0;
    u32 goal_derived_words = 0;
    // The constant literals of each row's goal (device memory), with the layout and rules of encoding::EncodeInput. A
    // row whose constant literals cannot be encoded for its instance (encoding::detail::constant_fault) is invalid.
    encoding::ConstantInput goal_constants{};
    // The subgoal layers and the history steps of each row, with the layouts and rules of encoding::EncodeInput (device
    // pointers). The schema needs subgoal levels (at least as many as layers) or history; `history.dt` [graphs, layers]
    // is required with the masks. A row whose history count lies outside [0, layers], or whose layers or steps are
    // narrower than its instance or set a bit it does not have, is invalid. `subgoal_constants` are the constant
    // literals of the layers, as `goal_constants`.
    encoding::LayerInput subgoals{};
    encoding::ConstantInput subgoal_constants{};
    encoding::HistoryInput history{};
    DeviceActionInput actions{};
    DeviceAfterInput after{};  // for a definition that reads the states after the actions
    DeviceHorizonInput horizon{};
    /// Optional device count of the live rows, clamped to [0, graphs] (encoding::live_graphs: a negative count gives
    /// none). A circular row view starts at *row_start modulo row_capacity.
    /// Counts and starts are read on the encoder's stream; derived inputs and goal masks use the same row order.
    /// An encode with any of them (or with DeviceOutput::graphs) is sized for `graphs` rows but costs what the live rows
    /// cost; it takes no launch order. Both views carry subgoal layers, history steps and expansion rows.
    const i64* graphs_device = nullptr;
    const u64* row_start = nullptr;
    u64 row_capacity = 0;
    /// Optional device flag: nonzero says rows were dropped before this encode (an append to a full ring), and the batch
    /// reports k_overflow_capacity.
    const u64* dropped = nullptr;
    /// Numeric words following the atom words in each state row, at the table-wide atom width.
    u32 numeric_words = 0;
    /// The inputs of a custom schema's definition, with the layouts and rules of encoding::EncodeInput::inputs: a host
    /// array of one encoding::InputArrays per input (SpecProgram::inputs order) whose arrays are device memory. A
    /// count outside [0, rows] or [0, items], an object outside its instance, a ring head outside [0, items) or words
    /// narrower than the instance's or with a bit it does not have make the row invalid (k_overflow_input); the
    /// device checks them on the stream before it computes an address from them. A circular row view reads each row's
    /// inputs at its slot of the ring.
    const encoding::InputArrays* inputs = nullptr;
    u32 num_inputs = 0;
};

/// One valid batch to concatenate (cuda::collation_batch fills it from its encoder). Pointers name arrays in device
/// memory and remain live through all uses of a collator, including graph replays. Capacity tails are ignored; sizes,
/// when supplied, reports input overflow. table_fingerprint is rl::TaskTable::fingerprint of the encoder's table: the
/// task ids of batches with different ones name different instances. max_goal_level and history are the schema's
/// options. A custom schema whose definition has collections names its definition (`program`, host, read while a
/// collator is constructed) and their arrays (`arrays.collections`, a host array of device arrays).
struct DeviceCollationBatch
{
    encoding::FlatBuffers arrays;
    const encoding::FlatSizes* sizes = nullptr;
    u64 graphs = 0, relations = 0, schema_fingerprint = 0, table_fingerprint = 0;
    encoding::Layout layout = encoding::Layout::Graph;
    encoding::IndexType index = encoding::IndexType::I32;
    bool shared_statics = false;
    u32 static_relations = 0, instances = 0;
    encoding::StaticShape static_capacities{};
    const encoding::StaticSizes* static_sizes = nullptr;
    OutputArrays stored;
    u32 max_goal_level = 0;
    bool history = false;
    u32 numeric_relations = 0;
    const encoding::SpecProgram* program = nullptr;
};

}

namespace mymyr::cuda
{
/// Caller-owned output of a depth-one builder. Nodes hold graphs + action capacity rows, node_offsets graphs + 1,
/// and source/destination/schema action capacity entries, binding capacity * label_width entries. Edges are ordered
/// by destination and then by their canonical expansion label; edge offsets remain those of the expansion. Scratch
/// holds depth_one_horizon_scratch_bytes(capacity, merge) bytes, 256-byte aligned, and belongs to the call until its
/// work on the stream is done.
struct DeviceHorizonBuild
{
    u64* nodes = nullptr;
    i32* node_offsets = nullptr;
    i32* src = nullptr;
    i32* dst = nullptr;
    bool merge = true;
    i32* schema = nullptr;
    i32* binding = nullptr;
    void* scratch = nullptr;
    u64 scratch_bytes = 0;
};
}
