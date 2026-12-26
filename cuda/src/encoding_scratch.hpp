#pragma once
#include "mymyr/cuda/encoding.hpp"
#include "mymyr/cuda/device_task.hpp"
#include "mymyr/encoding/detail/relations.hpp"

#include <span>
#include <string>
#include <utility>
#include <vector>

namespace mymyr::cuda::detail
{
/// The scratch of a batch in one block: the flags and totals, the cell counts, the subgoal levels of the graphs and the
/// temporary storage of one inclusive scan over the totals. The totals are four rows of G + 1 entries (the entities,
/// targets, tuples and arguments of the graphs, each row opened by a zero) for the graph-major layout, and for the
/// relation-major layout the entity and target rows and a row of G * R + 1 entries, the tuples of the cells in segment
/// order; with history, a last row of G + 1 entries holds the history steps of the graphs. The entries are u32 when the
/// conservative sum of the bounds fits u32, u64 otherwise (always with history, whose steps per row the bounds do not
/// limit). Cell counts are [G, cells] u32 (graph-major only). The subgoal levels of a graph (the plain mask of every level,
/// sign and slot kind, and a word with their LevelPlanes::present) take `level_stride` u64 words each. The scan is two
/// kernels.
/// Offsets are bytes into the scratch. Scratch bytes: 16 per graph and 4 per cell (graph-major, narrow), plus the
/// levels, the scan's storage and 8 per node cell of a definition.
struct ScratchLayout
{
    u64 flags = 0, totals = 0, cell_counts = 0, level_storage = 0, scan_temp = 0;
    u64 node_first = 0;   // [G, node cells] u64: the first entity of each node cell of a definition in each graph
    u64 cell_stride = 0;  // entries from the counts of one graph to the next
    u64 level_stride = 0;  // words from the levels of one graph to the next
    u64 cell_entries = 0, scan_length = 0;
    u64 scan_temp_bytes = 0, bytes = 0;
    u64 derived = 0, axiom_views = 0;
    u64 previous_derived = 0;  // the derived rows of the previous states (0: no graph reads them)
    // a call with links (LinkScratch): the tables of its graphs, and for the derived words of its rows that the encoder
    // evaluates the instance of each row, the words and the views of the evaluation
    u64 links = 0, link_ids = 0, link_derived = 0, link_views = 0;
    u64 action_storage = 0, action_stride = 0;
    u64 relations = 0;
    u64 collections = 0;  // the collection rows of a custom schema's definition
    /// The largest sum of one graph's totals over every segment of the scanned array (the native rows and the custom
    /// part): the narrow totals hold the batch's sum, graphs * graph_scan, and what a call adds to it.
    u64 graph_scan = 0;
    bool wide = false;
    bool relation_major = false;
    bool history = false;  // the totals have the history row
    bool numeric = false;
    [[nodiscard]] u64 numeric_at(u64 graphs) const;
    /// The index of the first entry of the first collection row (0: none).
    [[nodiscard]] u64 collection_at(u64 graphs) const;
    [[nodiscard]] friend bool operator==(const ScratchLayout&, const ScratchLayout&) noexcept = default;
    /// The entries of the scanned array for a batch of `graphs` graphs.
    [[nodiscard]] u64 scanned(u64 graphs) const;
    /// The index of the first entry of the history row in the scanned array (0: the totals have none).
    [[nodiscard]] u64 history_at(u64 graphs) const;
};
/// The most custom tuples, arguments and collection entities of one graph of a custom schema (its cells over the facts
/// of an instance and over the inputs, and its collections) for the extents of a call's inputs (custom_graph_bound).
struct CustomGraphBound
{
    u64 tuples = 0, args = 0, entities = 0;
    u64 targets = 0;  // the targets among the nodes of the definition's sets and of the preset's
};

/// Uses the current CUDA device for the CUB query; throws CudaError or std::overflow_error. The width of the totals
/// follows the bounds only, never the capacities of the outputs: the totals are u32 only when the largest value of the
/// scan, the sum over every row of the scanned array, fits u32. A custom schema whose cells or collections read rows or
/// items of its inputs is bounded by the extents of the call's inputs (`custom`); without them its totals are u64.
[[nodiscard]] ScratchLayout scratch_layout(const BatchShape& shape, const GraphBounds& bounds, encoding::Layout layout,
                                           u64 relations = 0, const CustomGraphBound* custom = nullptr);

/// The scratch of a held workspace as device pointers.
struct ScratchView
{
    u32* flags = nullptr;
    void* totals = nullptr;      // u32 (u64 when wide)
    u32* cell_counts = nullptr;  // [G, cell_stride] counts
    u64 cell_stride = 0;
    u64* level_storage = nullptr;  // [G, level_stride] words
    u64 level_stride = 0;
    u64* node_first = nullptr;  // [G, node cells]
    u32* action_storage = nullptr;
    u64 action_stride = 0;
    void* scan_temp = nullptr;
    u64 scan_temp_bytes = 0;
    bool wide = false;
};


[[nodiscard]] ScratchView scratch_view(const ScratchLayout& layout, void* block) noexcept;

/// The evaluation modes of the derived atoms of a batch: its goal mode (0: the instance's goal, 1: row goals over the
/// fluent slots, 2: also over the derived slots), plus 3 when its subgoal layers have derived masks.
inline constexpr u32 k_evaluation_modes = 7;
/// And one of the states of rows and after actions whose derived atoms a definition reads.
inline constexpr u32 k_link_evaluation_mode = 6;

/// What the device needs to know about a context: the bounds and widths of its graphs, whether they read derived atoms
/// under each goal mode and through subgoal layers over derived slots, and the axiom evaluation of the instances that
/// do. Immutable once built; one per context generation.
struct EncodingFacts
{
    /// One instance's axiom evaluation (none for an instance whose graphs read no derived atoms).
    struct Axioms
    {
        u32 modes = 0;          // bit m: its graphs read derived atoms under evaluation mode m
        std::string refusal;    // nonempty: the device cannot evaluate its axioms
        u32 ow = 0;             // its object-bitset words
        u64 view_words = 0;     // the words of its per-row view
        bool fc = false;        // some axiom body forward checks on the device
        std::vector<u64> reads; // lifted::Derived::reads
        DeviceTaskPtr task;     // uploaded with the generation
    };
    GraphBounds bounds;
    std::vector<encoding::detail::GraphWidth> widths;
    std::array<bool, 3> reads_derived{};
    bool reads_derived_layers = false;  // some instance reads derived words for subgoal layers over derived slots
    // the same for the derived words of the previous states
    std::array<bool, 3> reads_previous_derived{};
    bool reads_previous_derived_layers = false;
    u32 derived_words = 0;
    u32 label_width = 0;
    bool numeric_table = false;
    bool numeric_axioms = false;  // EncodingContext::numeric_axioms
    u64 axiom_view_words = 0;  // the widest view of an evaluated instance
    std::vector<Axioms> axioms;  // [instances], or empty when no graph reads derived atoms
    /// Uploaded with the generation: the instances' lifted::EncodingAxiomInstance records and their reads, and per goal
    /// evaluation mode the evaluator launches (object-bitset width classes, with forward checking where a class has it).
    std::shared_ptr<DeviceBuffer> axiom_block;
    std::array<std::vector<u32>, k_evaluation_modes> class_ow;
    std::array<std::vector<u8>, k_evaluation_modes> class_fc;
    const i32* schema_relations = nullptr;
    /// A custom schema: its bound definition on the generation, the cells over object rows and the items of sequences
    /// (every instance has the same), per input the most tuples, arguments and per-tuple targets of the item cells
    /// (ItemLiterals, ItemActions) of an instance per retained item, the inputs (kind, arity and keep_last) and
    /// collections (their inputs) of its definition.
    encoding::detail::CustomView custom{};
    bool declared = false;  // the definition is a preset's history run as declarations (EncodingContext::declares_history)
    std::vector<encoding::detail::CustomCell> input_cells;
    std::vector<u64> item_tuples, item_args, item_targets;
    std::vector<u64> item_nodes, item_node_targets;  // the same for the nodes of an item's facts and their targets
    std::vector<encoding::detail::InputView> inputs;
    std::vector<u32> collection_inputs;
    /// The definition with the tables of its links (EncodingContext::link_view), which a call with links reads: every
    /// call of one whose rows refer to each other, and of any definition over ragged rows. The words of a graph's
    /// tables are at most `link_graph_words`, `link_action_words` for each expansion row and link_row_words[k] for each row of
    /// input k. `kin_nodes`: bit k, the rows of input k are nodes that siblings or cousins are found among.
    encoding::detail::CustomView linked{};
    u32 link_graph_words = 0, link_action_words = 0;
    std::vector<u32> link_row_words;
    u64 kin_nodes = 0;
    /// The columns of states (input, column) whose derived atoms the definition reads, and whether it reads those of
    /// the states after the actions.
    std::vector<std::pair<u32, u32>> state_columns;
    bool after_derived = false;
};

/// Whether a call of `program` is one with links: the definition's rows refer to each other, or the call's are ragged
/// or have serial numbers.
[[nodiscard]] bool linked_call(const encoding::SpecProgram& program, const DeviceEncodeInput& in);
/// What a call needs of the scratch beside its batch shape (zero for a call without links).
[[nodiscard]] LinkScratch link_scratch(const encoding::SpecProgram& program, const EncodingFacts& facts,
                                       const DeviceEncodeInput& in);
/// The entries of LinkBlock::word that the launches of a definition with links take.
[[nodiscard]] u32 link_block_words(const encoding::SpecProgram& program);

/// The bound of one graph's custom part for a call whose inputs have the extents `extents` (one per input of the
/// definition: the words W, rows K or items H), in checked 64-bit arithmetic (std::overflow_error past u64).
[[nodiscard]] CustomGraphBound custom_graph_bound(const EncodingFacts& facts, const u64* extents);
/// The addresses of a call's inputs and collections that one launch of a custom schema passes (CustomBlock).
[[nodiscard]] u32 custom_addresses(const encoding::SpecProgram& program);
/// The addresses of a sequence's field of type `type`: an int32 field's array, the four arrays of signed masks
/// (positive, negative, derived positive, derived negative), the schemas and bindings of a tagged binding.
[[nodiscard]] constexpr u32 field_addresses(encoding::FieldType type)
{
    return type == encoding::FieldType::I32 ? 1u : type == encoding::FieldType::SignedMasks ? 4u : 2u;
}
/// The sequences of a definition with signed masks or a tagged binding (CustomFixed::items).
[[nodiscard]] u32 item_inputs(const encoding::SpecProgram& program);
/// Refuses a call whose graphs could count past a 32-bit counter (EncodingContext::check_counters of `host`, the
/// context the device executes): the history steps, constant literals and expansion rows of `in`, and the items that
/// the inputs of host.program() retain with the extents `extents` (one per input; empty without a program).
void check_counters(const encoding::EncodingContext& host, const EncodingFacts& facts,
                    const encoding::FlatOptions& options, const DeviceEncodeInput& in, std::span<const u64> extents);

/// Whether `literals` constant literals per row of a batch of `graphs` graphs keep the totals of `layout` within 32
/// bits: per graph its sum over every segment of the scan (ScratchLayout::graph_scan) and the targets, tuples and
/// arguments of the literals (always for wide totals). Throws std::overflow_error past 64 bits.
[[nodiscard]] bool constants_fit(const GraphBounds& bounds, const ScratchLayout& layout, u64 graphs, u64 literals);

/// The scratch of a batch: scratch_layout(shape, facts.bounds, ...), followed, when an instance's graphs read derived
/// atoms, by the derived rows and views of an evaluation of its axioms (ScratchLayout::derived, ::axiom_views) and the
/// derived rows of the previous states, whose evaluation follows in the same views. An encode that passes its derived
/// words needs only the part before ScratchLayout::derived. `links`: what a call with links adds to it.
[[nodiscard]] ScratchLayout encoding_scratch_layout(const BatchShape& shape, const EncodingFacts& facts,
                                                    encoding::Layout layout, u64 relations,
                                                    const CustomGraphBound* custom = nullptr,
                                                    const LinkScratch& links = {});
/// The bytes an encode needs: the whole layout, or with supplied derived words only the part before the derived rows.
[[nodiscard]] u64 required_bytes(const ScratchLayout& layout, bool evaluate) noexcept;

struct EncodingExecution
{
    const EncodingAcquisition& context;
    void* block;
    u64 bytes;
    const BatchShape& shape;
    const ScratchLayout& layout;
    cudaStream_t stream;
    bool prepared = false;  // `layout` is laid out for the extents of the call's inputs (a prepared encode)
};

struct EncodingWorkspaceState
{
    // Completion is recorded before releasing the last scratch owner.
    std::shared_ptr<const DeviceBuffer> scratch;
    EncodingAcquisition context;
    BatchShape shape;
    ScratchLayout layout;
};
}
