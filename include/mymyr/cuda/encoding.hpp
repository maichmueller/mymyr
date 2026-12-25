#pragma once
// Relational encoding contexts are immutable device generations. An acquisition holds its generation while work
// is enqueued; releasing it records completion on its stream. Buffers allocate and free on the context's compute
// stream, so a caller stream may be destroyed after its acquisitions have been released.
//
// Acquisitions and CUDA graph capture:
//   - acquire and release outside a capture. Acquiring on a capturing stream throws std::invalid_argument before the
//     stream is touched; a release inside a capture could not order the free after the captured work.
//   - hold the acquisition through the last replay of every graph that captured work with it.
//   - the work and its replays run on the acquisition's stream. Work on another stream is ordered into the
//     acquisition's stream (an event wait there) before the release.
// A held acquisition only exposes pointers, sizes and offsets: using it enqueues no stream waits and records no
// events, so kernels can be launched with it inside a capture.

#include "mymyr/cuda/runtime.hpp"
#include "mymyr/cuda/encoding_types.hpp"
#include "mymyr/encoding/buffers.hpp"
#include "mymyr/encoding/encoder.hpp"
#include "mymyr/encoding/signature.hpp"

#include <array>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <span>
#include <unordered_map>
#include <vector>

namespace mymyr::cuda
{
namespace detail { struct EncodingExecution; struct EncodingFacts; struct EncodingWorkspaceState; struct PreparedState; }
class DeviceEncodingContext;
/// A device view and its owning generation, acquired together. Keep the stream alive until this object is released.
/// Acquisitions on the same stream may overlap; callers order work on that stream. Move-only.
class EncodingAcquisition
{
public:
    EncodingAcquisition(encoding::detail::ContextView view, std::shared_ptr<const DeviceBuffer> generation,
                        u64 number, std::shared_ptr<LastUse> last, cudaStream_t stream);
    ~EncodingAcquisition();
    EncodingAcquisition(EncodingAcquisition&& other) noexcept;
    EncodingAcquisition& operator=(EncodingAcquisition&&) = delete;
    EncodingAcquisition(const EncodingAcquisition&) = delete;
    EncodingAcquisition& operator=(const EncodingAcquisition&) = delete;

    /// The stream the acquisition was made on and records its release on.
    [[nodiscard]] cudaStream_t stream() const noexcept { return m_stream; }

    encoding::detail::ContextView view;
    std::shared_ptr<const DeviceBuffer> generation;
    u64 number;

private:
    friend class DeviceEncodingContext;
    friend class DeviceEncoder;
    std::shared_ptr<const detail::EncodingFacts> m_facts;
    const DeviceEncodingContext* m_owner = nullptr;
    std::shared_ptr<LastUse> m_last;
    cudaStream_t m_stream;
};

/// The host encoding context copied byte for byte onto the device. Refresh and all accessors are thread-safe.
class DeviceEncodingContext
{
public:
    /// Copies on `stream` (nullptr: the compute stream), after allocation on the compute stream.
    /// Returns before the copy completes. The caller may destroy its stream after this call.
    static std::shared_ptr<DeviceEncodingContext> upload(ContextPtr ctx,
        std::shared_ptr<const encoding::EncodingContext> host, cudaStream_t stream = nullptr);
    DeviceEncodingContext(const DeviceEncodingContext&) = delete;
    DeviceEncodingContext& operator=(const DeviceEncodingContext&) = delete;
    ~DeviceEncodingContext();

    /// Uploads an extension as a new generation, without waiting. Every old array must be a prefix of its new array.
    /// Existing acquisitions and captured graphs keep their old generation. False if no instances were added.
    bool refresh(std::shared_ptr<const encoding::EncodingContext> grown, cudaStream_t stream = nullptr);
    [[nodiscard]] const ContextPtr& context() const noexcept { return m_ctx; }
    [[nodiscard]] std::shared_ptr<const encoding::EncodingContext> host() const;
    [[nodiscard]] u32 num_instances() const;
    [[nodiscard]] u64 bytes() const;
    /// The number of uploads so far: 1 after upload, one more per refresh that copied.
    [[nodiscard]] u64 generation() const;
    /// Atomically obtains the view and generation, waits for the upload, and tracks completion when released.
    /// `use` is the LastUse of the stream that the release records on (nullptr: one shared by the context's
    /// acquisitions on this stream). Throws std::invalid_argument on a capturing stream.
    [[nodiscard]] EncodingAcquisition acquire(cudaStream_t stream = nullptr, std::shared_ptr<LastUse> use = nullptr) const;
    /// Drops the bookkeeping of `stream`, which may be destroyed once its acquisitions are released. The generations'
    /// frees still wait for the work of those acquisitions.
    void release(cudaStream_t stream = nullptr) const;
    [[nodiscard]] std::vector<std::byte> download(cudaStream_t stream = nullptr) const;

private:
    friend class DeviceEncoder;
    DeviceEncodingContext(ContextPtr ctx, std::shared_ptr<const encoding::EncodingContext> host);
    /// An upload that also builds the encoder's facts of every generation (bounds, widths and the axiom evaluation).
    static std::shared_ptr<DeviceEncodingContext> create(ContextPtr ctx, std::shared_ptr<const encoding::EncodingContext> host,
                                                         bool facts, cudaStream_t stream);
    void copy(const std::shared_ptr<const encoding::EncodingContext>& host, cudaStream_t stream, bool facts);
    [[nodiscard]] std::shared_ptr<const detail::EncodingFacts> facts() const
    {
        std::lock_guard lock(m_mutex);
        return m_facts;
    }

    ContextPtr m_ctx;
    std::shared_ptr<const encoding::EncodingContext> m_host;
    std::shared_ptr<const detail::EncodingFacts> m_facts;
    std::shared_ptr<DeviceBuffer> m_block;
    encoding::detail::ContextView m_view;
    /// The pinned source of an upload, held until its event.
    struct Staging
    {
        Event ready;
        PinnedLease memory;
    };
    Staging m_staging;               // of the last upload
    std::vector<Staging> m_retired;  // of the uploads before, those that had not finished at the last refresh
    u64 m_generation = 0;
    mutable std::unordered_map<cudaStream_t, std::shared_ptr<LastUse>> m_uses;
    mutable std::mutex m_mutex;
};

using encoding::BatchShape;

/// Resolves literals on the acquisition's stream, without allocation or synchronization. task_ids is per literal
/// (null: instance 0). Writes u8 kinds and i32 slots [N] (-1 without a slot); ORs value 4 into a zeroed u64 status
/// for invalid literals. Hold the acquisition and all buffers through the last CUDA graph replay.
void literal_slots(const EncodingAcquisition& context, const DeviceLiteralInput& input, u8* kinds, i32* slots,
                   u64* status);
/// The same on `stream`, after the upload that the acquisition waits for has completed.
void literal_slots(const EncodingAcquisition& context, cudaStream_t stream, const DeviceLiteralInput& input, u8* kinds,
                   i32* slots, u64* status);
/// Atomically ORs slot bits into zeroed masks on the acquisition's stream. Fixed literals that fail set
/// unsatisfiable to 1. task_ids is per output row (null: instance 0); invalid entries set status and are skipped.
/// All output widths equal the table's fluent and derived word counts. No allocation or synchronization.
void literal_masks(const EncodingAcquisition& context, const DeviceLiteralInput& input,
                   const DeviceLiteralPlacement& placement, const DeviceLiteralMasks& output);

/// How the derived words of an encode's rows come, for the size of its scratch: evaluated on the device when a graph
/// reads derived atoms and DeviceEncodeInput::derived is null, or always supplied (no room for an evaluation, which
/// such an encode then refuses).
enum class DerivedWords : u8
{
    Evaluated,
    Supplied,
};

/// Conservative maxima per graph over the instances of the context for rows without expansion labels or horizon
/// nodes. External expansion rows and horizon nodes require their own output capacities. These bounds cover the state,
/// static and derived cells, the nullary (auxiliary) entity, the goal cells of the instance's goal and of a row's own
/// goal, the subgoal levels, the goal and subgoal nodes, the targets among them and one entity per predicate virtual
/// node. A goal literal holds or does not, so it counts with the tuples of the relations of one of the two. `words` is
/// the widest row of an instance (state or derived words), `cells` the longest cell list of a graph (with its subgoal
/// and history cells). The history steps of a row add per step: one entity, the tuples of the history cells and their
/// arguments, and one entity per history node and one target per history target (the `step_` bounds, which are zero
/// without history). The constant literals of a row's goal and subgoal layers add per literal at most
/// `constant_entities` nodes, `constant_targets` targets, and `constant_tuples` tuples with `constant_args` arguments,
/// and a row with any of them may have the auxiliary entity (`constant_auxiliary`).
/// `state_words` and `derived_words` are the widest state and derived rows, `levels` the subgoal levels of the schema.
struct GraphBounds
{
    u64 entities = 0, tuples = 0, args = 0, cells = 0, targets = 0, words = 0;
    u64 state_words = 0, derived_words = 0, numeric = 0;
    u32 numeric_words = 0;
    u64 step_entities = 0, step_tuples = 0, step_args = 0, step_targets = 0;
    u64 constant_entities = 0, constant_tuples = 0, constant_args = 0, constant_targets = 0;
    bool constant_auxiliary = false;
    u32 levels = 0;
    bool history = false;
    bool variable_inputs = false;  // expansion rows and horizon nodes have no per-graph schema bound
    u32 schemas = 0;
    /// A custom schema (EncodingSchema::custom): the most custom cells of an instance, the most tuples and arguments of
    /// its cells over the facts of an instance (their slot ranges and static rows), and the collections of its
    /// definition. Its cells over inputs and its collections (`custom_inputs`) are bounded by the extents of a call's
    /// inputs, not by the table. `node_cells`: the node cells of its sets; `custom_nodes`, `custom_targets`: the most
    /// nodes of an instance's graph in its sets and the targets among all node cells, but those of actions and items;
    /// `constant_custom`: what a constant literal of a row adds to the totals of its graph.
    bool custom = false;
    u64 custom_cells = 0, custom_tuples = 0, custom_args = 0;
    u64 node_cells = 0, custom_nodes = 0, custom_targets = 0, constant_custom = 0;
    u32 collections = 0;
    bool custom_inputs = false;
};

[[nodiscard]] OutputArrays output_arrays(const encoding::EncodingSchema& schema);
/// The collation view of a device batch of `graphs` graphs that `encoder` (or a device encoder over it) wrote. Throws
/// std::invalid_argument for an encoder whose batches the device does not encode (DeviceEncoder::check_schema).
[[nodiscard]] DeviceCollationBatch collation_batch(const encoding::FlatEncoder& encoder,
                                                   const encoding::FlatBuffers& arrays,
                                                   const encoding::FlatSizes* sizes, u64 graphs,
                                                   const encoding::StaticSizes* static_sizes = nullptr,
                                                   const encoding::StaticShape& statics = {});

/// Byte offsets in a caller-owned output block; each array begins at a multiple of 64 bytes. An array that the batch
/// does not store has no bytes. The last array is the FlatSizes the encoding writes.
struct OutputLayout
{
    u64 task_ids = 0, num_objects = 0, entity_offsets = 0, entity_role = 0, entity_ref = 0, relation_counts = 0,
        relation_offsets = 0, relation_arg_offsets = 0, relation_args = 0, goal_complete = 0, target_offsets = 0,
        target_entity = 0, target_group = 0, history_offsets = 0, history_entity = 0, history_dt = 0,
        numeric_values = 0, numeric_size = 0, sizes = 0;
    u64 node_offsets = 0, node_label = 0, edge_offsets = 0, edge_index = 0, edge_label = 0;
    u64 static_task_ids = 0, static_offsets = 0, static_arg_offsets = 0, static_args = 0,
        static_relations = 0, static_sizes = 0;
    encoding::StaticShape static_capacities{};
    u64 bytes = 0;
    OutputArrays arrays;
};
/// Throws std::overflow_error if a size product, sum or alignment exceeds u64.
[[nodiscard]] OutputLayout output_layout(const BatchShape& shape, encoding::IndexType index, u64 relations,
                                         const OutputArrays& arrays = {}, const encoding::StaticShape& statics = {});

/// The destinations in the device block `block` of output_layout(shape, ...), with the capacities of `shape`
/// (the graph capacity bounds every per-graph and per-cell array).
[[nodiscard]] DeviceOutput output_of(const OutputLayout& layout, const BatchShape& shape, void* block);

/// Append all rows or set status[2] without writing when they do not fit. Status is device uint64
/// [head, live rows, overflow]; a grid copies the rows, then one thread advances the tail. One stream orders all uses.
/// The ring's columns have table-wide widths, fixed presence, and room for ring.graphs rows. Its status is zeroed
/// before first use. The input's widths equal the columns' widths; row strides may differ or broadcast goals.
/// Neither view carries horizon nodes. A ring that holds history steps (with H steps
/// per row, its `history.count` the valid steps of each row) takes rows with at most H steps, as wide as its masks and
/// action bindings, and rows without history (no steps); the steps of a row are copied first and the rest are padding
/// (no action). A row whose count lies outside [0, its steps] is copied with count -1, which the encode reports as
/// an invalid row as it would the row's own count. A ring that holds subgoal layers takes rows with at most as many
/// layers, as wide as its masks (stride 0: shared by the rows), and at most as many constant literals; the layers past
/// a row's own are empty. A ring that holds previous states (`ring.previous`, for a schema that reads them) takes those
/// of every append, and their derived words if it holds them.
///
/// A ring that holds expansion rows (`ring.actions`: offsets [ring.graphs + 1] with offsets[0] = 0, schema, binding and
/// index of `capacity` rows for all live rows together) takes the expansion of every append: its rows go behind those
/// of the live rows, the offsets follow the order of the live rows, and `index` is written where the expansion has none
/// (the position among the state's rows). An append whose expansion rows do not fit, or whose expansion reports that it
/// overflowed (status bit 0), sets status[2] without writing. The rows of an expansion that reports an invalid row, or
/// whose offsets are not ranges of its rows, are copied with task id -1, which the encode reports as an invalid row.
/// With `ring.after` (a schema that reads the states after the actions: rows for `actions.capacity` of them) the ring
/// holds the states that its expansion rows lead to, which every append then gives, with their derived words if it
/// holds those.
void append_rows(const DeviceEncodeInput& input, const DeviceEncodeInput& ring, u64* status, cudaStream_t stream);
/// Advances the head by the live rows modulo capacity, empties the ring, and clears the overflow flag.
void clear_rows(u64* status, u64 capacity, cudaStream_t stream);
/// Empties the ring while preserving its sticky overflow flag.
void finish_rows(u64* status, u64 capacity, cudaStream_t stream);
/// Throws std::invalid_argument for a schema whose rows a device ring does not carry: horizon graphs.
void check_stream_schema(const encoding::EncodingSchema& schema);

/// Builds depth-one horizons from parent and successor rows on the stream. Output storage follows DeviceHorizonBuild;
/// children hold actions.capacity rows of child_stride words. No host wait; a bad expansion writes invalid offsets.
/// Graphs and successors run in parallel: merging finds each successor's first equal row of its graph (or its root)
/// in a hash table over (graph, row), and new nodes take their places from a scan, so the work grows with the
/// successors and their words, not with the square of a graph's fanout. The result is the host builder's: nodes in
/// first-seen order, edges stably ordered by destination.
void build_depth_one_horizon(const DeviceEncodeInput& parents, const u64* children, u64 child_stride,
                             const DeviceHorizonBuild& output, cudaStream_t stream);
/// The scratch bytes of build_depth_one_horizon over an expansion of `capacity` rows.
[[nodiscard]] u64 depth_one_horizon_scratch_bytes(u64 capacity, bool merge);

/// The scratch bytes for traversing recorded state ids independently for each root.
[[nodiscard]] u64 space_horizon_scratch_bytes(u32 states, u64 edges, u32 graphs);

/// Builds horizons of any depth by traversing a labelled state space's recorded ids, without comparing state words.
/// Uses the caller's stream and storage, with no allocation or host wait. Input CSR and labels must be valid.
void build_space_horizons(const DeviceHorizonSpace& space, const DeviceSpaceHorizonBuild& output, cudaStream_t stream);

/// The lanes that fill one graph.
enum class FillMode : u8
{
    Auto,    // per-instance work selects a thread, a group of eight lanes or a warp; shared-memory limits may require more lanes
    Thread,  // one lane
    Group,   // eight lanes of a warp, four graphs per warp
    Warp,    // the 32 lanes of a warp
};

/// How a batch is launched. None of it changes the output: the launch order only decides which thread or warp takes
/// which graph, every position being a prefix sum in batch order.
struct LaunchConfig
{
    u32 count_lanes = 0;  // lanes per graph of the count kernel: 4, 8 or 32; 0: four lanes, then eight or 32 if needed for shared memory
    FillMode fill = FillMode::Auto;
    const u32* order = nullptr;  // device [graphs]: a permutation; every graph must occur exactly once (caller contract).
                                 // An entry >= graphs sets the input flag without reading that graph.
};

/// A held acquisition: the context generation and the scratch of one stream; outputs belong to the caller. It is the
/// object a capture-time encode takes: encode() on it enqueues kernels on stream() and nothing else. It waits on no
/// stream and records no event.
class EncodingWorkspace
{
public:
    EncodingWorkspace(EncodingWorkspace&&) noexcept = default;
    EncodingWorkspace& operator=(EncodingWorkspace&&) = delete;
    EncodingWorkspace(const EncodingWorkspace&) = delete;
    EncodingWorkspace& operator=(const EncodingWorkspace&) = delete;

    [[nodiscard]] cudaStream_t stream() const noexcept;
    [[nodiscard]] const encoding::detail::ContextView& view() const noexcept;
    [[nodiscard]] BatchShape shape() const noexcept;
    [[nodiscard]] u64 generation() const noexcept;
    [[nodiscard]] u64 scratch_bytes() const noexcept;

private:
    friend class DeviceEncoder;
    explicit EncodingWorkspace(std::shared_ptr<const detail::EncodingWorkspaceState> state) : m_state(std::move(state)) {}
    std::shared_ptr<const detail::EncodingWorkspaceState> m_state;
};

/// One operand of a prepared encode: whether the call gives it, and its extent along each axis of its signature entry
/// (encoding::logical_signature: G, W, K[name], ... resolved). A present operand may have extent 0 along an axis.
struct OperandShape
{
    bool present = false;
    std::vector<u64> extents;
};

/// What a prepared encode is specialized on beside its encoder and context generation: the graphs of its operands and
/// results, the presence and extents of every operand (logical_signature(schema).operands order), and the capacities
/// of the outputs (`capacities.graphs` is the graph capacity of the per-graph results, at least `graphs`;
/// `collections` the capacity of each collection's entity and field arrays, SpecProgram::collections order;
/// `statics` the capacities of the static blocks of a schema with shared statics, zero for any other).
/// Rows without columns have no extent H among the operands: they take any count in [0, 2^31). The expansion rows
/// (action_offsets, action_schema and action_binding) are given together or not at all; their row count X is the
/// capacity of the expansion, of which the offsets delimit the rows of each graph.
struct PreparedShape
{
    u64 graphs = 0;
    std::vector<OperandShape> operands;
    BatchShape capacities;
    std::vector<u64> collections;
    encoding::StaticShape statics{};
    /// As DeviceOutput::zero_unused: the variable arrays past their sizes are zero (an overflow zeroes every result);
    /// without it they are not written.
    bool zero_unused = false;
};

class DeviceEncoder;

/// An encode prepared for one PreparedShape on one context generation (DeviceEncoder::prepare): the operands and
/// results of each call are the device addresses of the arrays of the schema's logical signature, in its order, with
/// the extents and capacities of the shape (row-major and contiguous). The shape's checks, its scratch layout (with the
/// narrow 32-bit totals where every intermediate of the scan fits them) and the launch feasibility are settled when it
/// is prepared; a call checks the addresses only and enqueues the launches of DeviceEncoder::encode, with the inputs'
/// and collections' addresses passed by value with each launch (no device-side table, upload or size read). A call
/// may be captured in a CUDA graph; keep the acquisition, scratch, operands and results alive through its last replay.
/// The size words (result `sizes`) are written on the device.
class PreparedEncode
{
public:
    [[nodiscard]] const encoding::LogicalSignature& signature() const noexcept { return *m_signature; }
    [[nodiscard]] const PreparedShape& shape() const noexcept { return m_shape; }
    /// The context generation it was prepared on (DeviceEncodingContext::generation): a call takes an acquisition of it.
    [[nodiscard]] u64 generation() const noexcept { return m_generation; }
    /// The bytes of scratch a call needs (aligned to 256 bytes); `wide`: whether its scan's totals are 64-bit.
    [[nodiscard]] u64 scratch_bytes() const noexcept { return m_scratch_bytes; }
    [[nodiscard]] bool wide() const noexcept;
    /// The arrays of the definition's inputs and collections, which each launch passes by value (at most
    /// DeviceEncoder::address_limit()).
    [[nodiscard]] u32 addresses() const noexcept { return m_addresses; }
    /// Enqueues the encode on `stream` (operands and results in signature order; null for an absent operand).
    /// `live` (optional) is a device int64, the live rows: only the first encoding::live_graphs(*live, graphs) rows
    /// (the count clamped to [0, graphs]) are graphs, the
    /// per-graph and per-cell results are zero past them, and the variable results past their sizes follow the shape's
    /// zero_unused, as an eager encode with DeviceEncodeInput::graphs_device does.
    /// Throws std::invalid_argument for an acquisition of another generation or encoder, too little or misaligned
    /// scratch, a null address of a present operand or of a result with entries, or a misaligned address.
    void encode(const EncodingAcquisition& context, cudaStream_t stream, void* scratch, u64 bytes,
                std::span<const void* const> operands, std::span<void* const> results,
                const i64* live = nullptr) const;

private:
    friend class DeviceEncoder;
    PreparedEncode() = default;
    const DeviceEncoder* m_encoder = nullptr;
    std::shared_ptr<const encoding::LogicalSignature> m_signature;
    std::shared_ptr<const detail::PreparedState> m_state;  // the generation's facts, the layout and the bindings
    PreparedShape m_shape;
    u64 m_generation = 0;
    u64 m_scratch_bytes = 0;
    u32 m_addresses = 0;
};

class DeviceEncoder
{
public:
    /// Throws std::invalid_argument for a schema the device does not encode: the Simple graph with numeric relations
    /// and the Simple graph of a horizon.
    static void check_schema(const encoding::EncodingSchema& schema);
    /// Throws std::invalid_argument for an encoder the device cannot encode: a schema it does not encode, or one whose
    /// predicate virtual nodes or relations need more shared memory than a block has for the default launch. Computed
    /// on the host, without uploading a context (without a CUDA device the shared memory is not checked).
    static void check_encoder(const encoding::FlatEncoder& encoder);
    /// The most arrays of a definition's inputs and collections that one encode of a custom schema passes (L): an
    /// encode passes their addresses by value with each launch, beside its fixed parameters, within a portable 4 KiB
    /// parameter budget, so it needs no device-side table of them. A state-words input has one array, a list of objects
    /// two (count, objects), other rows two plus those of their columns (count, ring head, columns), a collection two
    /// plus its exported fields (offsets, entity ids, fields). A definition with more is refused before any device
    /// work. A definition whose rows refer to each other, and any over ragged rows, passes the extents of its arrays
    /// with them and has a limit of its own, above 190 words: a column takes one (states five, signed masks seven,
    /// a tagged binding three), rows six more, state words three.
    [[nodiscard]] static u32 address_limit() noexcept;

    /// Each stream has its own scratch.
    DeviceEncoder(ContextPtr ctx, std::shared_ptr<const encoding::FlatEncoder> encoder);
    DeviceEncoder(const DeviceEncoder&) = delete;
    DeviceEncoder& operator=(const DeviceEncoder&) = delete;

    [[nodiscard]] std::shared_ptr<const encoding::FlatEncoder> encoder() const;
    [[nodiscard]] const encoding::EncodingSchema& schema() const noexcept { return *m_schema; }
    [[nodiscard]] const encoding::FlatOptions& options() const noexcept { return m_schema->options(); }
    [[nodiscard]] const DeviceEncodingContext& context() const noexcept { return *m_context; }
    [[nodiscard]] GraphBounds bounds() const;
    /// The capacities that hold any batch of `graphs` rows. With history, `history_steps` is the most steps one row's
    /// history has (the width of the history input); at most history_max_steps are encoded, which is also the number of
    /// steps when `history_steps` is 0. A schema that encodes every step needs `history_steps`
    /// (std::invalid_argument without it). `constant_literals` is the most constant literals one row carries, those of
    /// its goal and of its subgoal layers together.
    [[nodiscard]] BatchShape worst_case(u64 graphs, u64 history_steps = 0, u64 constant_literals = 0) const;
    /// The arrays a batch of this schema stores, and their layout in a block.
    /// The shared-static capacities cover the whole table; the free output_layout accepts explicit static capacities.
    [[nodiscard]] OutputLayout output_layout(const BatchShape& shape) const;
    /// Scratch plus caller-owned output bytes. Conservative bounds can be large; reserve by measured capacities.
    [[nodiscard]] u64 bytes_needed(const BatchShape& shape) const;
    [[nodiscard]] u64 bytes_needed(u64 graphs, u64 history_steps = 0, u64 constant_literals = 0) const;
    /// Bytes of device scratch, independent of the output capacities. The address must be aligned to 256 bytes. With
    /// DerivedWords::Supplied, the scratch of encodes that pass their derived words (and those of their previous
    /// states, if the schema compares with them): smaller where a graph reads derived atoms (no room for their
    /// evaluation), equal otherwise.
    /// `links`: of a call of a definition whose rows refer to each other, or over ragged rows (link_scratch).
    [[nodiscard]] u64 scratch_bytes(const BatchShape& shape, DerivedWords derived = DerivedWords::Evaluated,
                                    const LinkScratch& links = {}) const;
    /// What the call `in` needs of the scratch beside its batch shape, from the extents of its inputs and expansion
    /// rows and from which of their derived words it gives (no array is read): zero but for a definition whose rows refer to
    /// each other and for ragged rows.
    [[nodiscard]] LinkScratch link_scratch(const DeviceEncodeInput& in) const;
    [[nodiscard]] static LinkScratch link_scratch(const encoding::FlatEncoder& encoder, const DeviceEncodeInput& in);
    /// Sizes scratch without uploading a context or exporting a task. Uses the current CUDA device for the scan storage
    /// query.
    [[nodiscard]] static u64 scratch_bytes(const encoding::FlatEncoder& encoder, const BatchShape& shape,
                                           DerivedWords derived = DerivedWords::Evaluated,
                                           const LinkScratch& links = {});
    /// The exact byte count for a held generation, including one held across refresh().
    [[nodiscard]] u64 scratch_bytes(const EncodingAcquisition& context, const BatchShape& shape,
                                    DerivedWords derived = DerivedWords::Evaluated,
                                    const LinkScratch& links = {}) const;
    /// Whether the rows of some instance of `encoder` need their derived words supplied (DeviceEncodeInput::derived):
    /// their graphs read derived atoms (for rows without goal masks, with goal masks over the fluent slots, or with
    /// derived goal masks too; and with subgoal layers that have derived masks, or without) and the device cannot
    /// evaluate the axioms (they exceed the matcher limits or the object-bitset widths), so that such rows without
    /// supplied words are flagged invalid (a batch without task ids is refused). Computed on the host, without
    /// uploading a context.
    [[nodiscard]] static bool needs_derived(const encoding::FlatEncoder& encoder, bool goal_masks,
                                            bool derived_goal_masks, bool derived_layer_masks);

    /// Allocates only this stream's scratch, on the compute stream, and makes the stream wait for allocation.
    /// Smaller reservations retain the allocation. Refresh resizes existing workspaces when their cell bounds grow.
    /// A failed first reservation leaves the stream unreserved. The batch shape's graphs size the scratch; the other
    /// fields size the output block of output_layout(). `links`: what the stream's calls need beside it (link_scratch).
    void reserve(const BatchShape& shape, cudaStream_t stream = nullptr, const LinkScratch& links = {});
    void reserve(u64 max_graphs, cudaStream_t stream = nullptr);
    [[nodiscard]] BatchShape reserved(cudaStream_t stream = nullptr) const;
    /// Scratch bytes owned on this stream (outputs are owned by the caller).
    [[nodiscard]] u64 reserved_bytes(cudaStream_t stream = nullptr) const;
    [[nodiscard]] OutputLayout reserved_layout(cudaStream_t stream = nullptr) const;
    /// Leases context and scratch together; throws unless reserve was called for this stream, and on a capturing
    /// stream. The generation and the scratch both free after the work of the acquisition's stream, which one
    /// recorded event per release marks.
    [[nodiscard]] EncodingWorkspace acquire(cudaStream_t stream = nullptr) const;
    /// Drops the scratch and the bookkeeping of `stream`, which may be destroyed once its acquisitions are released.
    /// The scratch frees after their work. The stream reserves again before its next acquire.
    void release(cudaStream_t stream = nullptr);
    bool refresh(std::shared_ptr<const encoding::FlatEncoder> grown, cudaStream_t stream = nullptr);

    /// Encodes the rows into `out` on the workspace's stream: a clear, a count and fill kernel per active width class,
    /// and a shared scan (two kernels), with no allocation, synchronization or stream or event operation. It may be
    /// captured in a CUDA graph (acquire the workspace before capture and hold it through the last replay). The batch
    /// writes `out.sizes` with its true sizes; if they exceed the capacities or the index type, or a row is invalid (a
    /// task id outside the table, a row or goal mask narrower than its instance, a bit its instance does not have),
    /// nothing of the batch is written and sizes.overflow says why. With `out.zero_unused`, the unused tails are zero
    /// and overflow zeros all output arrays. The rows, outputs and `launch.order` are device memory the
    /// stream may read and write. Throws std::invalid_argument for input that can be checked without reading device
    /// memory (more graphs than the workspace or output shape, arrays that do not match the schema, rows without task
    /// ids and without supplied derived words whose instance 0 has axioms beyond the device limits, a launch that needs
    /// more shared memory than a block has). Rows of another instance beyond those limits, without supplied derived
    /// words, set the input flag of the batch.
    void encode(const EncodingWorkspace& workspace, const DeviceEncodeInput& in, const DeviceOutput& out,
                const LaunchConfig& launch = {}) const;
    /// The same on `stream` with a workspace acquired for this one call: requires a reservation for the stream.
    void encode(const DeviceEncodeInput& in, const DeviceOutput& out, cudaStream_t stream = nullptr,
                const LaunchConfig& launch = {}) const;

    /// encode() in two steps, for a caller that sizes its outputs by the batch: count() enqueues the clear, the count
    /// kernel, the scan and a kernel that writes the true sizes of the rows to `out.sizes` (device memory; the capacity flag
    /// is never set, the index and input flags are), and nothing else. fill() then enqueues the fill kernel with the
    /// capacities of `out`, which writes `out.sizes` again and writes the batch unless a flag is set, as encode() does.
    /// fill() reads the counts that count() left in the workspace's scratch: it must follow a count() of the same
    /// workspace, rows and launch configuration on the same stream with no other count() or encode() of that workspace in
    /// between. Both have the checks of encode(); neither synchronizes.
    void count(const EncodingWorkspace& workspace, const DeviceEncodeInput& in, const DeviceOutput& out,
               const LaunchConfig& launch = {}) const;
    void fill(const EncodingWorkspace& workspace, const DeviceEncodeInput& in, const DeviceOutput& out,
              const LaunchConfig& launch = {}) const;

    /// The caller-owned scratch forms. `shape.graphs` bounds the batch, and `bytes` is at least scratch_bytes(shape), or
    /// scratch_bytes(shape, DerivedWords::Supplied) for rows with supplied derived words (an encode that would evaluate
    /// them in less than scratch_bytes(shape) throws std::invalid_argument).
    /// Obtain the acquisition from context().acquire(stream) before capture. It holds the context generation; keep it,
    /// the scratch, inputs and outputs alive through the last replay. These forms allocate and synchronize nothing.
    /// count() and fill() use the same acquisition, scratch address, shape, rows and launch configuration on one stream,
    /// with no other use of that scratch between them. Refresh preserves the held generation's scratch requirements.
    void encode(const EncodingAcquisition& context, void* scratch, u64 bytes, const BatchShape& shape,
                const DeviceEncodeInput& in, const DeviceOutput& out, const LaunchConfig& launch = {}) const;
    /// encode() on `stream` instead of the acquisition's stream, for a caller that holds one acquisition for every
    /// stream it encodes on (an XLA custom call, which cannot acquire under capture). The caller orders the upload that
    /// preceded the acquisition before the first launch on `stream` and every launch before the acquisition's release.
    void encode(const EncodingAcquisition& context, cudaStream_t stream, void* scratch, u64 bytes, const BatchShape& shape,
                const DeviceEncodeInput& in, const DeviceOutput& out, const LaunchConfig& launch = {}) const;
    void count(const EncodingAcquisition& context, void* scratch, u64 bytes, const BatchShape& shape,
               const DeviceEncodeInput& in, const DeviceOutput& out, const LaunchConfig& launch = {}) const;
    void fill(const EncodingAcquisition& context, void* scratch, u64 bytes, const BatchShape& shape,
              const DeviceEncodeInput& in, const DeviceOutput& out, const LaunchConfig& launch = {}) const;

    /// Prepares an encode of `shape` on the current context generation (PreparedEncode), with its checks done now:
    /// the operands' presence and extents against the signature, the outputs' capacities, the scratch layout and
    /// whether the launches fit. Throws std::invalid_argument for a shape it cannot encode: a horizon schema (its
    /// graphs are not operands of a signature), a missing required operand, an extent that differs from the table's or
    /// the shape's, expansion rows given in part, with output other than the relations, of a numeric table or with
    /// bindings narrower than the table's labels, static block capacities of a schema that repeats its statics, or
    /// more input and collection arrays than address_limit().
    [[nodiscard]] PreparedEncode prepare(const PreparedShape& shape) const;

private:
    friend class PreparedEncode;
    enum class Phase : u8
    {
        Whole,
        Count,
        Fill,
    };
    void run(Phase phase, const detail::EncodingExecution& execution, const DeviceEncodeInput& in,
             const DeviceOutput& out, const LaunchConfig& launch) const;
    struct Workspace;
    [[nodiscard]] std::shared_ptr<Workspace> workspace(cudaStream_t stream) const;
    void reserve_workspace(Workspace& workspace, const BatchShape& shape, const LinkScratch& links);
    void reserve_locked(const BatchShape& shape, cudaStream_t stream, const LinkScratch& links);

    ContextPtr m_ctx;
    std::shared_ptr<const encoding::FlatEncoder> m_encoder;
    std::shared_ptr<const encoding::EncodingSchema> m_schema;
    std::shared_ptr<DeviceEncodingContext> m_context;
    GraphBounds m_bounds;
    mutable std::shared_mutex m_state_mutex;
    mutable std::mutex m_workspace_mutex;
    mutable std::unordered_map<cudaStream_t, std::shared_ptr<Workspace>> m_workspaces;
};
/// The history steps that each row of a device ring holds (DeviceRowStream): up to `steps` of them (0: none), with
/// their literal masks over the fluent slots (`literals`; false: steps of actions alone) and over the derived slots
/// (`derived`), their dt, the row's valid steps and, for a schema with history_actions, their actions.
struct RingHistory
{
    u32 steps = 0;
    bool literals = true;
    bool derived = false;
};

/// The subgoal layers that each row of a device ring holds (DeviceRowStream): `layers` of them (0: none; at most the
/// schema's max_goal_level) over the fluent slots, over the derived slots too with `derived`, and up to
/// `constant_literals` constant literals of the layers.
struct RingSubgoals
{
    u32 layers = 0;
    bool derived = false;
    u32 constant_literals = 0;
};

/// A device ring bound to one stream. Append copies device rows and inputs; flush encodes every live row once,
/// advances the head and empties the ring on that stream. The overflow flag is sticky until clear(), and every flush
/// while it is set reports k_overflow_capacity (nothing of the batch is written): a batch never silently lacks the rows
/// of an append that did not fit.
/// With `constant_literals`, each row of the ring holds up to that many constant literals of its goal
/// (DeviceEncodeInput::goal_constants), which the appended rows may give (as wide as the encoder's: at most that many).
/// With `history.steps` (a schema with history), each row holds up to that many history steps (RingHistory), which the
/// appended rows may give (DeviceEncodeInput::history, as append_rows takes them); a row appended without them has
/// none. With `subgoals.layers`, each row holds that many subgoal layers (RingSubgoals), which appended rows may give
/// (DeviceEncodeInput::subgoals, at most as many; the others are empty). With `action_rows`, the ring holds up to that
/// many expansion rows of all its live rows together, and every append gives the expansion of its rows
/// (DeviceEncodeInput::actions), with the overflow and invalid rows of append_rows. With a schema that compares the
/// goals with a previous state (EncodingSchema::reads_previous) the ring holds it for each row and every append gives
/// DeviceEncodeInput::previous, and with `derived` also `previous_derived`; without, a flush evaluates the derived
/// words. With a schema that reads the states after the actions (EncodingSchema::reads_after) the ring holds those of
/// its expansion rows, and every append gives DeviceEncodeInput::after, and with `derived` also its derived words.
/// Construct outside capture and keep the ring, encoder and stream alive through the final replay. All
/// operations on one ring are ordered on its stream; independent rings may run concurrently. The mutable stream is
/// host-only.
class DeviceRowStream
{
public:
    /// `input_extents`: for a custom schema whose definition has inputs, per input (SpecProgram::inputs order) the most
    /// rows of the input that the ring holds per row (state words: 0, the ring holds the table's words). The ring keeps
    /// each row's inputs: an append gives them in DeviceEncodeInput::inputs (at most as many rows, the table's words, a
    /// missing optional input empty), the rows of a ring in logical order, and a count or ring head the encode refuses
    /// is kept as such a count. Rows given by their offsets are stored padded, more of them in a graph than the ring
    /// holds as a refused count. The serial numbers of rows that others refer to are kept (`first`, 0 where an append
    /// gives none), and with `derived` the derived words of columns of states, which every append then gives.
    DeviceRowStream(ContextPtr context, std::shared_ptr<const encoding::FlatEncoder> encoder, u64 capacity,
                    cudaStream_t stream = nullptr, bool goals = false, bool derived = false, bool derived_goals = false,
                    u32 constant_literals = 0, const RingHistory& history = {},
                    const std::vector<u64>& input_extents = {}, const RingSubgoals& subgoals = {}, u64 action_rows = 0);
    ~DeviceRowStream();
    DeviceRowStream(const DeviceRowStream&) = delete;
    DeviceRowStream& operator=(const DeviceRowStream&) = delete;
    [[nodiscard]] u64 capacity() const noexcept;
    [[nodiscard]] cudaStream_t stream() const noexcept;
    /// Device uint64 [head, live rows, overflow]. Reading it on the host requires synchronization.
    [[nodiscard]] const u64* status() const noexcept;
    void append(const DeviceEncodeInput& input);
    /// Capacity form. out.graphs, when nonnull, receives the number of encoded rows on the device. Per-graph arrays
    /// hold capacity() graphs, zero past the live ones; the variable arrays past the sizes are zero with
    /// out.zero_unused and left unwritten without it, so that the work of a flush follows its live rows. Capturable.
    void flush(const DeviceOutput& out);
    void clear();
private:
    struct Impl;
    std::unique_ptr<Impl> m_impl;
};

/// An uploaded list of batch views, bound to one stream. Construction validates common schema, table, layout, index
/// type, statics and stored arrays; empty slices are accepted. The history arrays of a schema with history are
/// concatenated like the target arrays (DeviceOutput::capacities.history bounds the steps), and so are the collections
/// of a custom schema's definition: their offsets rebuilt, entity ids shifted and fields copied into
/// DeviceOutput::arrays.collections, each bounded by its DeviceOutput::collection_capacities entry, with the size
/// words of each collection after the FlatSizes (count: after `sizes`, before `numeric_size`). Construct outside
/// capture. encode/count/fill only launch count, scan and fill kernels, with caller-owned 256-byte-aligned scratch, and
/// may be captured. Keep the collator, source arrays, scratch, output and stream alive through the final replay. No
/// host loop visits individual graphs.
class DeviceCollator
{
public:
    DeviceCollator(ContextPtr context, std::vector<DeviceCollationBatch> batches, cudaStream_t stream = nullptr);
    ~DeviceCollator();
    DeviceCollator(const DeviceCollator&) = delete;
    DeviceCollator& operator=(const DeviceCollator&) = delete;
    [[nodiscard]] u64 graphs() const noexcept;
    [[nodiscard]] u64 scratch_bytes() const noexcept;
    void encode(void* scratch, u64 bytes, const DeviceOutput& out) const;
    /// count writes sizes with capacity unbounded; fill reuses its scratch and unchanged source arrays,
    /// with no intervening use of that scratch.
    void count(void* scratch, u64 bytes, encoding::FlatSizes* sizes, u64* numeric_size = nullptr,
               encoding::StaticSizes* statics = nullptr) const;
    void fill(void* scratch, u64 bytes, const DeviceOutput& out) const;
private:
    struct Impl;
    std::unique_ptr<Impl> m_impl;
};
}  // namespace mymyr::cuda
