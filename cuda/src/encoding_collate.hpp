#pragma once

#include "mymyr/cuda/encoding_types.hpp"
#include <cuda_runtime_api.h>

namespace mymyr::cuda::detail
{
struct CollationSlice
{
    DeviceCollationBatch batch;
    u64 first = 0;
};
/// Scanned in place to the entities, targets, numeric values, Simple nodes and edges and history steps before each graph
/// (entry 0 stays zero).
struct GraphCounts
{
    u64 entities = 0, targets = 0, numeric = 0, nodes = 0, edges = 0, history = 0;
};
/// Scanned in place to the tuples and arguments before each cell (entry 0 stays zero).
struct CellCounts
{
    u64 tuples = 0, args = 0, numeric = 0;
};
/// The most arrays of a definition's collections that a collation passes by value (a collection has at least two: its
/// offsets and entity), and so the most collections.
inline constexpr u32 k_collation_arrays = 64, k_collation_collections = k_collation_arrays / 2;
/// Scratch: graph counts [graphs + 1], cell counts [cells + 1], the source overflow word followed by the shared static
/// totals, the first item of each slice in each collection [collections, batches + 1] (the last entry its total), then
/// the scan's temporary storage, each part 256-byte aligned.
struct CollationParams
{
    const CollationSlice* slices = nullptr;
    u64 batches = 0, graphs = 0, relations = 0, cells = 0;
    bool index64 = false, relation_major = false, numeric_f64 = false, relations_stored = true, simple = false,
         shared_statics = false;
    u32 numeric_relations = 0, static_relations = 0, instances = 0;
    encoding::StaticSizes* static_totals = nullptr;
    u32 grid = 1;  // blocks of the grid-stride count and fill
    GraphCounts* graph_counts = nullptr;
    CellCounts* cell_counts = nullptr;
    u64* bad = nullptr;  // nonzero: a source batch reported overflow
    void* temp = nullptr;
    u64 temp_bytes = 0;
    DeviceOutput output;
    u64 node_capacity = 0;  // the Simple nodes within the output's capacities (encoding::simple_node_capacity)
    /// A custom schema's collections: a group of collection arrays holds per collection its offsets, its entity and
    /// its fields, collection k's from entry collection_first[k] (entry `collections` the group's width). Each slice's
    /// group (device, [batches, width]), the output's group and each collection's capacity.
    u32 collections = 0;
    u32 collection_first[k_collation_collections + 1] = {};
    const void* const* collection_sources = nullptr;
    void* collection_out[k_collation_arrays] = {};
    u64 collection_capacity[k_collation_collections] = {};
    u64* collection_base = nullptr;
};
/// The temporary storage of both scans.
u64 collation_scan_bytes(u64 graphs, u64 cells);
/// phase 0: count, scan and fill; 1: count, scan and the sizes; 2: fill after a phase 1 on the same scratch.
cudaError_t launch_collation(const CollationParams& params, int phase, cudaStream_t stream);
}
