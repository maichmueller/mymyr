#pragma once

// Pass two of a custom schema over the graphs of a pool member, shared by the definitions without node cells and
// general cells (encode_custom.cpp) and those with them (encode_node_sets.cpp). The two are compiled apart, so that the
// passes of the former are compiled without the code of the latter. Not part of the interface.

#include "encode_range.hpp"

#include <type_traits>

namespace mymyr::encoding::detail
{
/// The passes of a member for a definition with node cells or general cells (FlatPass::sets).
void count_node_set_range(const FlatPass& p, u32 t);
template<class I>
void fill_node_set_range(const FlatPass& p, const FlatBuffers& b, const CollectionOut<I>* collections, u32 t);

/// The rows of the calls with links (FlatPass::links): every part a definition can read.
inline constexpr u32 k_link_rows = k_row_layers | k_row_previous | k_row_links;
/// The passes of a member for these calls.
void count_link_range(const FlatPass& p, u32 t);
template<class I>
void fill_link_range(const FlatPass& p, const FlatBuffers& b, const CollectionOut<I>* collections, u32 t);
/// Completes the call of bind_inputs for these calls: the states after the actions, and room for the derived words of
/// columns of states and of these states that the caller does not give.
void bind_links(const EncodingContext& context, const EncodeInput& in, EncodeScratch::Impl& s);

/// Pass two of a member for a custom schema: like fill_range, with each graph's native and custom cells written in one
/// traversal (fill_graph_custom) and its collections' entities and arrays. Relation-major, the offsets of a tile's
/// segments are scanned from the counts of both kinds of cells before the tile's graphs are filled. `Nodes` and
/// `Sets` as in count_range.
template<class I, u32 Rows, bool Lanes, bool Nodes, bool Sets = false>
void fill_custom_range(const FlatPass& p, const FlatBuffers& b, const CollectionOut<I>* collections, u32 t)
{
    const auto [lo, hi] = ThreadPool::slice(p.graphs, t, p.members);
    const detail::GraphOut<I> out{p.graphs,
                                  static_cast<I*>(b.num_objects),
                                  static_cast<I*>(b.relation_counts),
                                  static_cast<I*>(b.relation_offsets),
                                  static_cast<I*>(b.relation_arg_offsets),
                                  static_cast<I*>(b.relation_args),
                                  b.entity_role,
                                  static_cast<I*>(b.entity_ref),
                                  b.goal_complete,
                                  static_cast<I*>(b.target_offsets),
                                  static_cast<I*>(b.target_entity),
                                  b.target_group,
                                  static_cast<I*>(b.history_offsets),
                                  static_cast<I*>(b.history_entity),
                                  b.history_dt,
                                  nullptr,
                                  nullptr,
                                  0};
    I* entity_offsets = static_cast<I*>(b.entity_offsets);
    Member& m = p.s.members[t];
    u64 entity = m.entity_start, tuple = m.tuple_start, arg = m.arg_start, target = m.target_start,
        history = m.history_start;
    m.collection_run = m.collection_start;
    m.collection_base.resize(p.call.num_collections);
    if constexpr (Sets)
        m.node_first.resize(p.call.custom.num_node_cells);
    u32* virtual_scratch = m.virtual_scratch.empty() ? nullptr : m.virtual_scratch.data();
    InstanceViews views(p.view);
    [[maybe_unused]] detail::SpecCall linked = p.call;
    const detail::SpecCall& call = has_links(Rows) ? linked : p.call;
    // fills graph g from its native and custom cell counts; `custom`: the graph has a custom part
    // (CustomTotals::present; the counts may be null when no graph of the call has a cell)
    auto fill_one = [&](u64 g, const u32* native_counts, const u32* custom_counts, bool custom)
    {
        const u32 instance = p.instance_of(g);
        const detail::InstanceView& v = views.of(instance);
        const detail::GraphTotals& totals = m.totals[g - lo];
        const detail::CustomTotals& sizes = m.custom_totals[g - lo];
        detail::RowLayers layers;
        const detail::RowInput row = p.row_input<Rows, Lanes>(
            g, v, p.starts_stride ? m.action_starts.data() + (g - lo) * p.starts_stride : nullptr,
            m.action_cursors.data(), layers, m.mapped_state);
        if (has_layers(Rows) && row.layers)
            p.bind_levels(v, row, layers, m.effective);
        if constexpr (has_links(Rows))
            p.bind_link_tables(linked, g, m);
        entity_offsets[g] = static_cast<I>(entity);
        b.task_ids[g] = p.in.task_ids ? p.in.task_ids[g] : 0;
        if (!custom)
        {
            // no custom tuple and no collection entity: the native cells alone, and the collections' offsets
            if (p.relation_major)
                detail::fill_graph_relation_major<I, Rows, Nodes>(v, row, g, entity, totals, out, target,
                                                                     virtual_scratch, native_counts, history);
            else
                detail::fill_graph<I, Rows, true, Nodes>(v, row, g, tuple, arg, entity, totals, out, target,
                                                            virtual_scratch, native_counts, history);
            for (u32 k = 0; k < p.call.num_collections; ++k)
                collections[k].offsets[g] = static_cast<I>(m.collection_run[k]);
        }
        else
        {
            const auto fill_graph_of = [&](auto relation_major)
            {
                detail::fill_graph_custom<I, Rows, relation_major, Nodes, Sets>(
                    detail::SoloGroup{}, v, row, call, instance, g, g, tuple, arg, entity, totals, out, collections,
                    m.collection_run.data(), m.collection_base.data(), target, virtual_scratch, native_counts,
                    custom_counts, history, detail::ArrayArgPositions<I>{out}, m.node_first.data());
            };
            with_flags(fill_graph_of, p.relation_major);
        }
        entity += totals.entities + sizes.entities;
        tuple += totals.tuples + sizes.tuples;
        arg += totals.args + sizes.args;
        target += totals.targets + sizes.targets;
        if constexpr (has_layers(Rows))
            history += totals.history_steps;
    };
    // the cells of graph g: its native cell list and its custom cells, none when the graph's custom part is empty (the
    // count pass stores no custom counts for it); the custom cells' counts follow the native ones
    InstanceViews list_views(p.view);
    const auto native_cells = [&](u64 g) { return p.cells_of<Rows>(list_views.of(p.instance_of(g)), g); };
    const auto custom_cells = [&](u64 g)
    {
        return m.custom_totals[g - lo].present ? detail::custom_cells(p.call.custom, p.instance_of(g))
                                               : detail::CustomCells{nullptr, 0u, 0u};
    };
    // the counts of the node cells follow those of the custom cells
    const auto set_counts = [&](u64 g) { return Sets && m.custom_totals[g - lo].present ? p.set_counts : 0u; };
    // fills graph g and moves past its counts
    const u32* counts = m.cell_counts.data();
    const auto fill_next = [&](u64 g)
    {
        const u32 native = native_cells(g).count;
        fill_one(g, counts, counts + native, m.custom_totals[g - lo].present != 0u);
        counts += native + custom_cells(g).count + set_counts(g);
    };
    if (!p.relation_major)
    {
        for (u64 g = lo; g < hi; ++g)
            fill_next(g);
        return;
    }
    const u32 R = p.R;
    I* relation_offsets = out.relation_offsets;
    I* relation_arg_offsets = out.relation_arg_offsets;
    m.run_tuples = m.start_tuples;
    m.run_args = m.start_args;
    m.tile_counts.resize(R * detail::k_scan_tile);
    for (u64 first = lo; first < hi; first += detail::k_scan_tile)
    {
        const u64 width = std::min(detail::k_scan_tile, hi - first);
        // the tile's counts, relation by relation (a relation without a cell in a graph has count 0): the first
        // `width` of each relation's run
        for (u32 r = 0; r < R; ++r)
            std::fill_n(m.tile_counts.data() + r * detail::k_scan_tile, width, 0u);
        const u32* next = counts;
        for (u64 j = 0; j < width; ++j)
        {
            const detail::CellList native = native_cells(first + j);
            for (u32 i = 0; i < native.count; ++i)
                m.tile_counts[native.cells[i].relation * detail::k_scan_tile + j] = next[i];
            next += native.count;
            const detail::CustomCells custom = custom_cells(first + j);
            for (u32 i = 0; i < custom.count; ++i)
                m.tile_counts[custom.cells[i].relation * detail::k_scan_tile + j] = next[i];
            next += custom.count + set_counts(first + j);
        }
        // the exclusive scan in segment order r * G + g, written in runs of `width` per relation
        for (u32 r = 0; r < R; ++r)
        {
            I* offsets = relation_offsets + r * p.graphs + first;
            I* arg_offsets = relation_arg_offsets + r * p.graphs + first;
            const u32* counts = m.tile_counts.data() + r * detail::k_scan_tile;
            const u64 arity = p.s.arity[r];
            u64 tuples = m.run_tuples[r];
            u64 args = m.run_args[r];
            for (u64 j = 0; j < width; ++j)
            {
                offsets[j] = static_cast<I>(tuples);
                arg_offsets[j] = static_cast<I>(args);
                tuples += counts[j];
                args += counts[j] * arity;
            }
            m.run_tuples[r] = tuples;
            m.run_args[r] = args;
        }
        for (u64 j = 0; j < width; ++j)
            fill_next(first + j);
    }
}
}  // namespace mymyr::encoding::detail
