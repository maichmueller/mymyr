#pragma once
// The launches of the relational encoder on the device (include/mymyr/cuda/encoding.hpp builds the parameters). The
// active width classes count and fill around one shared scan, with no allocation or synchronization, so a CUDA graph
// can capture the launches:
//   count  one group of 4, 8 or 32 lanes per graph counts its cells (encoding::detail::count_graph_group), writes the
//          graph's totals and cell counts into the scratch, and flags invalid rows. The levels of a row's subgoal
//          layers are computed by the group first, into the scratch;
//   scan   one inclusive scan over the scratch's totals, two kernels (cub::DeviceScan): the entities, the targets and,
//          graph-major, the tuples and arguments of every graph, relation-major the tuples of every (relation, graph)
//          cell, and with history the history steps of every graph, in this order, each row opened by a zero so that
//          its entries are the exclusive prefix sums plus the sums of the rows before it;
//   fill   a thread per graph (narrow rows) or a warp per graph checks the sizes against the capacities and the index
//          type, and then writes the graph from the positions of the scan (encoding::detail::fill_graph and its group
//          and relation-major forms).
// The launch order of the graphs only decides which thread or warp takes which graph: every position is a prefix sum
// in batch order.

#include "kernel_library.hpp"
#include "mymyr/core/types.hpp"
#include "mymyr/encoding/buffers.hpp"
#include "mymyr/cuda/encoding_types.hpp"
#include "mymyr/encoding/detail/custom_cells.hpp"
#include "mymyr/encoding/detail/lanes.hpp"

#include <cuda_runtime_api.h>

namespace mymyr::cuda::detail
{
cudaError_t launch_literal_slots(const encoding::detail::ContextView& context, const DeviceLiteralInput& input,
                                u8* kinds, i32* slots, u64* status, cudaStream_t stream);
cudaError_t launch_literal_masks(const encoding::detail::ContextView& context, const DeviceLiteralInput& input,
                                const DeviceLiteralPlacement& placement, const DeviceLiteralMasks& output,
                                cudaStream_t stream);

u64 space_horizon_builder_scratch_bytes(u32 states, u64 edges, u32 graphs);
cudaError_t launch_space_horizons(const DeviceHorizonSpace& space, const DeviceSpaceHorizonBuild& output,
                                cudaStream_t stream);

/// The sets the count and fill kernels are compiled in, by the contexts they encode, so that none has code that its
/// contexts do not need. The files named here have the launches and the count kernels; encoding_units.cmake generates
/// those of the fill kernels.
enum class KernelFamily : u32
{
    Cells = 0,     // no goal nodes that relations share (encoding.cu)
    Nodes = 1,     // with them (ContextView::goal_nodes; encoding_goal_nodes.cu)
    Previous = 2,  // rows that bring a previous state (ContextView::previous; encoding_previous.cu)
    // the launches of definitions with node sets over literals, atoms and actions, and of their relations
    // (CustomView::nodes), without and with a previous state (encoding_sets.cu, encoding_previous_sets.cu): custom
    // kernels only
    Sets = 3,
    PreviousSets = 4,
    // the launches of definitions whose rows refer to each other, and of any definition over ragged rows
    // (encoding/detail/row_links.hpp), with or without a previous state (encoding_links.cu): custom kernels only
    Links = 5,
    // horizons whose goal relations have goal nodes (encoding_horizon_nodes.cu): the structured kernels of presets only
    HorizonNodes = 6,
};
/// Whether a family has the kernels of definitions, and whether it has those of the lanes (count_kernel, fill_kernel).
__host__ __device__ constexpr bool has_custom_kernels(KernelFamily family) { return family != KernelFamily::HorizonNodes; }
__host__ __device__ constexpr bool has_lane_kernels(KernelFamily family) { return family <= KernelFamily::Previous; }
/// Whether the kernels of a family write node sets (encoding::detail::fill_graph_custom with `Sets`).
__host__ __device__ constexpr bool writes_node_sets(KernelFamily family)
{
    return family == KernelFamily::Sets || family == KernelFamily::PreviousSets || family == KernelFamily::Links;
}
/// The kernels of a context, or of a launch of the definition `custom` in it (`links`: with a LinkBlock).
inline KernelFamily kernel_family(const encoding::detail::ContextView& context,
                                  const encoding::detail::CustomView* custom = nullptr, bool links = false)
{
    if (custom && links)
        return KernelFamily::Links;
    if (custom && custom->nodes)
        return context.previous ? KernelFamily::PreviousSets : KernelFamily::Sets;
    return context.previous     ? KernelFamily::Previous
           : context.goal_nodes ? KernelFamily::Nodes
                                : KernelFamily::Cells;
}

/// Everything the kernels read: device pointers and sizes.
struct EncodeParams
{
    encoding::detail::ContextView context;
    u64 graphs = 0;
    // the rows (device memory)
    const u64* states = nullptr;
    u64 state_stride = 0;  // words from one row to the next
    u32 state_words = 0;
    u32 numeric_words = 0;
    const i32* task_ids = nullptr;
    const u64* derived = nullptr;
    u64 derived_stride = 0;
    // the previous states of the rows, of a context with added or kept parts of the goals (ContextView::previous): as
    // wide as the states and of the same source rows, and their derived words like `derived`
    const u64* previous = nullptr;
    u64 previous_stride = 0;
    const u64* previous_derived = nullptr;
    u64 previous_derived_stride = 0;
    const u64* goal_pos = nullptr;
    const u64* goal_neg = nullptr;
    u64 goal_stride = 0;
    u32 goal_words = 0;
    const u64* goal_derived_pos = nullptr;
    const u64* goal_derived_neg = nullptr;
    u64 goal_derived_stride = 0;
    u32 goal_derived_words = 0;
    encoding::ConstantInput goal_constants{};  // the constant literals of the row goals (rows null: none)
    // the subgoal layers and history of the rows (with the constant literals of the layers), and the scratch their
    // levels are computed into
    encoding::detail::LayerSource layers;
    // a preset's history run as declarations: the call's history, checked like the built-in history's (`layers` has no
    // history steps then: they are the sequence `history` of the definition)
    encoding::HistoryInput declared_history{};
    u64* level_storage = nullptr;  // [graphs, level_stride] words
    u64 level_stride = 0;
    DeviceActionInput actions;
    DeviceHorizonInput horizon;
    const i32* schema_relations = nullptr;
    u32* action_storage = nullptr;
    u64 action_stride = 0;
    bool horizon_mode = false, horizon_actions = false, horizon_parents = false, horizon_kin = false;
    bool horizon_cousins = false, horizon_exclude = false, horizon_root_target = false;
    bool horizon_state_targets = false;
    bool layered = false;          // some row may have subgoal layers or history steps (LayerSource::layered)
    bool classify = false, first_class = true;
    u32 fill_class = 1;  // with `classify`: the lanes per graph (fill_lanes_for) of the graphs this launch takes
    u32 fill_floor = 1;  // the fewest lanes per graph of a fill class (fill_lanes_for)
    const u32* order = nullptr;  // [graphs] the graph each thread or warp takes (null: in batch order)
    // the graph-major thread fill: the dynamic shared memory holds a table of R words per warp after the virtual-node
    // scratch (fill_shared_bytes)
    bool relation_table = false;
    u32 structured_lanes = 32;  // the action and horizon kernels: one graph per this many lanes (structured_lanes_for)
    // the batch
    encoding::FlatBuffers out;
    encoding::FlatBuffers core;  // relation arrays may be temporary storage for a Simple-only output
    encoding::detail::SimpleParams simple_params{};
    bool simple = false;
    encoding::FlatSizes* sizes = nullptr;
    encoding::BatchShape capacities;
    u64 node_capacity = 0;  // the Simple nodes within the capacities (encoding::simple_node_capacity)
    encoding::StaticShape static_capacities{};
    encoding::StaticSizes* static_sizes = nullptr;
    encoding::StaticSizes* static_totals = nullptr;
    bool shared_statics = false;
    u32 static_overflow = 0;  // the k_overflow_ flags that follow from the shape alone
    bool index64 = false;
    bool zero_unused = false;
    bool relation_major = false;
    // the scratch
    void* totals = nullptr;  // the scanned array: u32, u64 when wide
    bool wide = false;
    u64 segments = 0;        // relation-major: the index of the first entry of the cell row in `totals`
    u64 numeric_at = 0;  // the optional prefix row of numeric counts
    u32 first_numeric = 0;
    bool numeric_f64 = false;
    u64* numeric_size = nullptr;
    u64 history_at = 0;      // the index of the first entry of the history row in `totals` (0: the schema has no history)
    u32* flags = nullptr;    // flags[0]: a row is invalid
    u32* cell_counts = nullptr;  // graph-major: [graphs, cell_stride] the counts of each graph's cells
    u64 cell_stride = 0;
    // The live launches (LaunchShape::live): the batch is the first encoding::live_graphs(*graphs_device, graphs) rows,
    // read on the device, of a circular row view (logical row g is source row (*row_start + g) mod row_capacity).
    const i64* graphs_device = nullptr;
    const u64* row_start = nullptr;
    u64 row_capacity = 0;
    bool derived_logical = false;      // `derived` is indexed by the logical row (evaluated words), not the source row
    bool previous_derived_logical = false;  // the same for `previous_derived`
    const u64* rows_overflow = nullptr;  // nonzero: rows were dropped before the encode; the batch reports k_overflow_capacity
    u64* output_graphs = nullptr;      // receives the live graph count
    void* scan_state = nullptr;        // the tile states of the scan over the live totals (live_scan::State, one site)
    u64 scan_tiles = 0;
};

/// The rows of the scanned array of a batch of `graphs` graphs, each opened by a zero: graph-major the entity, target,
/// tuple and argument rows (G + 1 each), relation-major the entity and target rows and the cell row (G * R + 1); then
/// with history the history row, with numeric relations the numeric row, and one row per collection of a definition
/// (G + 1 each, its zero the collection's sentinel). The same rule sizes the scratch for the graph capacity on the host
/// and places the rows of a live launch's live graphs on the device.
struct ScanRows
{
    u64 history_at = 0;     // the first entry of the history row (0: none)
    u64 numeric_at = 0;     // the first entry of the numeric row (0: none)
    u64 collection_at = 0;  // the first entry of the first collection row (0: none)
    u64 length = 0;         // the entries of the array
};
__host__ __device__ inline ScanRows scan_rows(u64 graphs, bool relation_major, u64 relations, bool history,
                                              bool numeric, u64 collections)
{
    ScanRows rows;
    u64 at = relation_major ? 2 * (graphs + 1) + graphs * relations + 1 : 4 * (graphs + 1);
    if (history)
    {
        rows.history_at = at;
        at += graphs + 1;
    }
    if (numeric)
    {
        rows.numeric_at = at;
        at += graphs + 1;
    }
    if (collections)
    {
        rows.collection_at = at;
        at += collections * (graphs + 1);
    }
    rows.length = at;
    return rows;
}

/// The most inputs and collections a launch of a definition describes in its fixed parameters (every input has at
/// least one array, every collection two).
inline constexpr u32 k_custom_inputs = 64;
inline constexpr u32 k_custom_collections = k_custom_inputs / 2;
/// The most sequences with signed masks or a tagged binding a launch describes (CustomFixed::items).
inline constexpr u32 k_custom_item_inputs = 8;

/// What a launch knows of the signed masks and tagged binding of one sequence beside their addresses: the words of an
/// item's fluent and derived masks, the row stride of the derived masks and the width of a binding.
struct CustomItemInput
{
    u64 derived_stride = 0;
    u32 words = 0;
    u32 derived_words = 0;
    u32 binding_width = 0;
};

/// The fixed parameters of a launch of a custom schema (EncodingSchema::custom), beside EncodeParams: the bound
/// definition on the device generation, the physical extents of the call's inputs, the capacities of its collections
/// and where its arrays are in the address block (CustomBlock::address). The definition's inputs and collections are
/// described by the generation (CustomView::inputs, ::collections); the block of each launch carries only the
/// addresses, in this order: per input (definition order) a state-words input's words, an object-rows input's count
/// and objects, a sequence's count, ring head and fields (in its field order); then per collection its offsets, entity
/// ids and exported fields (in its field order). A missing optional input has null addresses.
struct CustomFixed
{
    encoding::detail::CustomView custom;
    u64 extent[k_custom_inputs]{};    // per input: its words W, rows K or items H
    u64 stride[k_custom_inputs]{};    // per state-words input: the words from one row to the next; per sequence with
                                      // signed masks: the words of their rows
    CustomItemInput items[k_custom_item_inputs]{};  // per sequence with signed masks or a tagged binding, in input order
    u64 capacity[k_custom_collections]{};  // per collection: the entries of its entity and field arrays
    u64 shared_bytes = 0;             // the dynamic shared memory of the views a block builds (custom_shared_bytes)
    u64* node_first = nullptr;        // [graphs, CustomView::num_node_cells] the first entity of each node cell
    u32 custom_counts = 0;            // the first entry of a graph's custom cell counts in the cell count scratch
    u32 addresses = 0;                // the entries of CustomBlock::address in use
    u32 declared = 0;                 // a preset's history run as declarations: its steps are the sequence `history`,
                                      // checked like the built-in steps (the rows' layers have none)
};

/// The extra addresses one launch passes by value: L = min(64, floor((4096 - align_up(sizeof fixed, alignof(void*))) /
/// sizeof(void*))), the fixed part being the largest fixed parameters of a custom kernel (EncodeParams and
/// CustomFixed). A definition with more input and collection arrays than L is refused (DeviceEncoder::check_schema).
inline constexpr u64 k_parameter_budget = 4096;
inline constexpr u64 k_custom_fixed_bytes =
    (sizeof(EncodeParams) + sizeof(CustomFixed) + alignof(void*) - 1) / alignof(void*) * alignof(void*);
inline constexpr u64 k_custom_address_room = (k_parameter_budget - k_custom_fixed_bytes) / sizeof(void*);
inline constexpr u32 k_custom_addresses = static_cast<u32>(k_custom_address_room < 64 ? k_custom_address_room : 64);

/// The address block of a custom launch, passed by value with its fixed parameters.
struct CustomBlock
{
    CustomFixed fixed;
    const void* address[k_custom_addresses]{};
};
static_assert(sizeof(EncodeParams) + sizeof(CustomBlock) <= k_parameter_budget,
              "the parameters of a custom launch must fit the portable 4 KiB parameter budget");

/// The fixed parameters of a launch of a definition with links (LinkBlock), beside EncodeParams: the definition on the
/// device generation with the tables of its links (EncodingContext::link_view), the scratch of the graphs' tables, the
/// states after the actions, and what CustomFixed has of the same names.
struct LinkFixed
{
    encoding::detail::CustomView custom;
    u64 capacity[k_custom_collections]{};
    u64 shared_bytes = 0;
    u64* node_first = nullptr;
    u32* links = nullptr;  // the tables of all graphs (encoding::detail::link_words of each)
    const u64* succ = nullptr;  // the states that the expansion rows lead to, and their derived words
    const u64* succ_derived = nullptr;
    u64 succ_stride = 0;
    u64 succ_derived_stride = 0;
    u32 succ_words = 0;
    u32 custom_counts = 0;
    u32 graph_words = 0;   // the words of `links` that a graph has whatever its rows are,
    u32 action_words = 0;  // and for each of its expansion rows (a row of an input has its number in LinkBlock::word)
    static constexpr u32 declared = 0;
};

/// The parameters of a launch of a definition with links, passed by value. `word` describes the call's inputs in their
/// order and then its collections: per state-words input its address, extent and stride (k_link_words_input entries);
/// per rows input the addresses of its count, head, first and offsets, its extent, and the words of LinkFixed::links
/// for each of its rows (k_link_rows entries), then per column the entries of link_column_words: the address of an
/// int32 column; the addresses of the positive, negative, derived positive and derived negative masks, their strides
/// and the words of a row's; the addresses of schemas and bindings and their width; the addresses, strides and widths
/// of states and derived words. Per collection the addresses of its offsets, entity ids and exported fields. The
/// widths of a pair of arrays share an entry, those of the derived words in its high half.
inline constexpr u32 k_link_words_input = 3;
inline constexpr u32 k_link_rows = 6;
__host__ __device__ constexpr u32 link_column_words(u32 type)
{
    switch (type)
    {
    case encoding::detail::k_column_masks: return 7;
    case encoding::detail::k_column_binding: return 3;
    case encoding::detail::k_column_states: return 5;
    default: return 1;
    }
}
struct LinkBlock
{
    LinkFixed fixed;
    static constexpr u32 k_words =
        static_cast<u32>((k_parameter_budget - sizeof(EncodeParams) - sizeof(LinkFixed)) / sizeof(u64));
    u64 word[k_words]{};
};
static_assert(sizeof(EncodeParams) + sizeof(LinkBlock) <= k_parameter_budget && LinkBlock::k_words >= 192,
              "the parameters of a launch with links must fit the portable 4 KiB parameter budget");

/// The definition of a launch, none for one without: a CustomBlock, or a LinkBlock.
struct Definition
{
    const CustomBlock* plain = nullptr;
    const LinkBlock* links = nullptr;

    [[nodiscard]] explicit operator bool() const noexcept { return plain || links; }
    [[nodiscard]] const encoding::detail::CustomView* custom() const noexcept
    {
        return plain ? &plain->fixed.custom : links ? &links->fixed.custom : nullptr;
    }
    [[nodiscard]] u64 shared_bytes() const noexcept
    {
        return plain ? plain->fixed.shared_bytes : links ? links->fixed.shared_bytes : 0;
    }
};

/// The dynamic shared memory of the views of a definition with `inputs` inputs (their `input_fields` fields) and
/// `collections` collections (their `collection_fields` exported fields), which every block of a custom launch builds
/// from its fixed parameters and addresses. `links`: of a LinkBlock, whose inputs can have columns of states.
[[nodiscard]] u64 custom_shared_bytes(u32 inputs, u32 input_fields, u32 collections, u32 collection_fields,
                                      bool links = false);

/// Whether the kernels of a custom launch fit a block's shared memory (k_shared_limit) with the views of its inputs and
/// collections (`views`: custom_shared_bytes) and a warp per graph; `family` as in EncodeKernels.
[[nodiscard]] bool custom_launch_fits(u32 virtual_nodes, u32 relations, bool relation_major, bool index64, u64 views,
                                      KernelFamily family);
/// The queries of the kernel library behind count_shared_required, fill_shared_required and custom_launch_fits (1: fits).
KernelBytes query_count_shared_required(u32 virtual_nodes, u32 lanes, KernelFamily family) noexcept;
KernelBytes query_fill_shared_required(u32 virtual_nodes, u32 relations, u32 lanes, bool relation_major, bool index64,
                                       KernelFamily family) noexcept;
KernelBytes query_custom_launch_fits(u32 virtual_nodes, u32 relations, bool relation_major, bool index64, u64 views,
                                     KernelFamily family) noexcept;

/// How a batch is launched.
struct LaunchShape
{
    u32 lanes = 4;            // lanes per graph of the count kernel: 4, 8 or 32
    u32 fill_mask = 1;         // the fill classes: bit 0 a thread per graph, bit 1 eight lanes, bit 2 a warp
    u32 custom_lanes = 1;      // the lanes that write a graph of a custom launch: 1 or k_custom_lanes (custom_fill_lanes)
    u64 scan_length = 0;      // entries of the scanned array
    void* scan_temp = nullptr;
    u64 scan_temp_bytes = 0;
    void* zero_begin = nullptr;  // cleared before the count: the flags and scanned totals
    u64 zero_bytes = 0;
    /// The live launches: the graph count and the rows are read on the device (EncodeParams::graphs_device). Only the
    /// flags are cleared; the count kernel writes every entry of the live totals and clears the scan's tile states, the
    /// scan is a single-pass scan over the live entries, and the fill kernel's blocks past the live graphs exit at once
    /// beyond a fixed number that zero the unused tails. Their cost follows the live rows, not the capacity.
    bool live = false;
    bool cleared = false;  // launch_clear ran already on the stream
};

/// The lanes of a group that writes a graph of a custom launch together, and when a launch uses them: graphs of at
/// least k_custom_group_tuples custom tuples (a bound from the extents of the call's inputs), or of at least
/// k_custom_small_tuples in a batch of at most k_custom_group_graphs graphs, whose graphs alone keep too few threads
/// busy. Any other custom graph is written by one thread: a small graph costs a group more in synchronization than its
/// lanes save, and one thread per graph keeps more graphs in flight.
inline constexpr u32 k_custom_lanes = 8;
inline constexpr u64 k_custom_group_graphs = 2048;
inline constexpr u64 k_custom_group_tuples = 2048;
inline constexpr u64 k_custom_small_tuples = 128;

/// The lanes that write a graph of a custom launch of `graphs` graphs with at most `graph_tuples` custom tuples each.
inline u32 custom_fill_lanes(u64 graphs, u64 graph_tuples)
{
    const bool group = graph_tuples >= k_custom_group_tuples ||
                       (graphs <= k_custom_group_graphs && graph_tuples >= k_custom_small_tuples);
    return group ? k_custom_lanes : 1u;
}

/// The threads of the launches' blocks.
inline constexpr u32 k_encode_block = 128;
/// The dynamic shared memory a launch may use without opting in.
inline constexpr u64 k_shared_limit = 48 * 1024;

/// The fill classes: the lanes that fill one graph of an instance. One lane while the graph's words, cells and arguments
/// are few; a warp when every graph writes many static arguments, whose rows the lanes share; else eight lanes, four
/// graphs per warp, which keeps the lanes of sparse fluent words and small cells busy. A layered call (subgoal layers or
/// history steps) takes at most eight lanes: the first lane of a group writes the cells of its levels and steps alone.
/// No class takes fewer lanes than `floor`, the fewest whose scratch fits a block's shared memory.
inline constexpr u32 k_fill_classes[3] = {1, 8, 32};
__host__ __device__ inline u32 fill_lanes_for(const encoding::detail::GraphWidth& width, bool layered, u32 floor = 1)
{
    u32 lanes = 8;
    if (width.words <= 8u && width.cells <= 128u && width.args <= 128u)
        lanes = 1;
    else if (width.static_args >= 512u && !layered)
        lanes = 32;
    return lanes > floor ? lanes : floor;
}
/// The fill class lanes of the graphs of instance `v` in the launch of `p`.
__host__ __device__ inline u32 fill_lanes_for(const EncodeParams& p, const encoding::detail::InstanceView& v)
{
    return fill_lanes_for(encoding::detail::graph_width(v), p.layered, p.fill_floor);
}
/// The fill class (an index into k_fill_classes) of a fill with `lanes` lanes per graph.
__host__ __device__ inline u32 fill_class_of(u32 lanes) { return lanes == 1 ? 0u : lanes == 8 ? 1u : 2u; }

/// The temporary storage of the scan of `length` entries, u64 entries when `wide`: CUB's storage, or the tile states of
/// the live scan if they are larger.
[[nodiscard]] u64 totals_scan_temp_bytes(u64 length, bool wide);
/// The tiles of the live scan over `length` entries.
[[nodiscard]] u64 live_scan_tiles(u64 length);

/// The dynamic shared memory of the count and fill kernels: the virtual-node scratch of every graph in flight, and, for
/// the relation-major fill, the argument position of every relation.
[[nodiscard]] u64 count_shared_bytes(u32 virtual_nodes, u32 lanes);
[[nodiscard]] u64 fill_shared_bytes(u32 virtual_nodes, u32 relations, u32 lanes, bool relation_major);
/// The whole shared memory of a block of the kernels, with their static part; `family` as in EncodeKernels.
[[nodiscard]] u64 count_shared_required(u32 virtual_nodes, u32 lanes, KernelFamily family);
[[nodiscard]] u64 fill_shared_required(u32 virtual_nodes, u32 relations, u32 lanes, bool relation_major, bool index64,
                                       KernelFamily family);

/// The block of the launches of a definition by the kernels of `Family`.
template<KernelFamily Family>
using BlockOf = std::conditional_t<Family == KernelFamily::Links, LinkBlock, CustomBlock>;

/// The fill kernels of a family for one index type of the outputs: those of the lanes (`lanes` per graph: 1, 8 or 32),
/// the structured one and those of definitions (`lanes`: 1, k_custom_lanes or 32), each with the static shared memory
/// of its kernels. The generated translation units of encoding_units.cmake instantiate them; a family has the ones that
/// has_lane_kernels, writes_node_sets and has_custom_kernels say.
template<KernelFamily Family, class I>
struct LaneFills
{
    static cudaError_t launch(const EncodeParams& params, u32 lanes, bool live, cudaStream_t stream);
    static u64 static_bytes(u32 lanes, bool relation_major);
};
template<KernelFamily Family, class I>
struct StructuredFill
{
    static cudaError_t launch(const EncodeParams& params, u32 blocks, u64 shared, cudaStream_t stream);
    static u64 static_bytes();
};
template<KernelFamily Family, class I>
struct CustomFill
{
    static cudaError_t launch(const EncodeParams& params, const BlockOf<Family>& block, u32 lanes, u32 blocks, u64 shared,
                              cudaStream_t stream);
    static u64 static_bytes();
};

/// The count and fill kernels of a family of contexts. A family with node sets has the custom ones only.
template<KernelFamily Family>
struct EncodeKernels
{
    /// The clear, the count kernel and the scan. A custom launch (`custom` given) runs the structured kernels, whose
    /// blocks build the views of its inputs first.
    static cudaError_t counts(const EncodeParams& params, const LaunchShape& shape, cudaStream_t stream,
                              const Definition& custom);
    /// The fill kernels of the launch's classes, or the structured one.
    static cudaError_t fills(const EncodeParams& params, const LaunchShape& shape, cudaStream_t stream,
                             const Definition& custom);
    /// The static shared memory of the kernels.
    static u64 count_static(u32 lanes);
    static u64 fill_static(u32 lanes, bool relation_major, bool index64);
    static u64 custom_count_static();
    static u64 custom_fill_static(bool index64);
};

/// The depth-one horizon builder (encoding_horizon.cu); its scratch holds horizon_builder_scratch_bytes() bytes.
cudaError_t launch_horizon_builder(const DeviceEncodeInput& parents, const u64* children, u64 child_stride,
                                   const DeviceHorizonBuild& output, cudaStream_t stream);
[[nodiscard]] u64 horizon_builder_scratch_bytes(u64 capacity, bool merge);

/// The instance of each row whose derived words an encode evaluates, from the rows of a batch (EncodeParams): `ids`
/// [rows] gets the task id of the graph that row r of the arrays belongs to, -1 for one of no graph (padding, a row of
/// a graph whose count or offsets are not valid). The rows are those of a rows input, by its count and head or its
/// offsets, with `extent` rows of a graph (of the arrays when ragged), or the expansion rows.
struct RowInstances
{
    const i32* count = nullptr;
    const i32* head = nullptr;
    const i32* offsets = nullptr;
    u64 extent = 0;
    bool expansion = false;
};
cudaError_t launch_row_instances(const EncodeParams& params, const RowInstances& rows, u64 total, i32* ids,
                                 cudaStream_t stream);
/// Sets the input flag of a batch whose expansion offsets or the offsets of one of its ragged inputs are not those of
/// consecutive slices of the arrays, before the tables of its graphs are placed by them: the count of such a batch
/// reads no row.
cudaError_t launch_check_offsets(const EncodeParams& params, const LinkBlock& links, cudaStream_t stream);

/// Maps valid horizon node slices to graph task ids before evaluating the nodes' derived words.
cudaError_t launch_horizon_instances(const EncodeParams& params, i32* instances, cudaStream_t stream);

/// The clear the counting starts with: the flags, and the scanned totals unless the launch is live. A caller that sets
/// the input flag before the count (the axiom evaluation) enqueues it first and sets LaunchShape::cleared.
cudaError_t launch_clear(const LaunchShape& shape, cudaStream_t stream);
/// Enqueues the encoding on `stream`: a clear of the flags (and cell row), the count kernel, the scan and the fill kernel.
/// `custom` (a custom schema's launch, else none) runs the structured kernels with the definition's cells and
/// collections.
cudaError_t launch_encode(const EncodeParams& params, const LaunchShape& shape, cudaStream_t stream,
                          const Definition& custom = {});
/// The first half of the encoding: the clear, the count kernel and the scan, then a one-block kernel that writes the true
/// sizes of the batch to `params.sizes` (the capacity flag against `params.capacities`).
cudaError_t launch_count_sizes(const EncodeParams& params, const LaunchShape& shape, cudaStream_t stream,
                               const Definition& custom = {});
/// The second half: the fill kernel, over the scratch that launch_count_sizes left for the same rows.
cudaError_t launch_fill(const EncodeParams& params, const LaunchShape& shape, cudaStream_t stream,
                        const Definition& custom = {});
}  // namespace mymyr::cuda::detail
