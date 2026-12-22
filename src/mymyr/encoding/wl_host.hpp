#pragma once

// What the host loops of the Weisfeiler-Leman refinement share, those of level 1 (wl.cpp) and those of the levels above
// it (wl_tuples.cpp). Not part of the interface.

#include "mymyr/core/types.hpp"
#include "mymyr/encoding/detail/lanes.hpp"
#include "mymyr/encoding/wl.hpp"

#include <algorithm>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace mymyr::encoding::wl::host
{
[[noreturn]] inline void invalid(const std::string& why) { throw std::invalid_argument("mymyr: wl: " + why); }

/// `f(view)` with the batch's view of its index type.
template<class F>
decltype(auto) with_view(const BatchArrays& batch, const F& f)
{
    return batch.index == IndexType::I64 ? f(batch.wide) : f(batch.narrow);
}

/// The scratch of one pool member, grown to the graphs it refines.
template<class I>
class MemberScratch
{
public:
    MemberScratch(const RuleView& rule, const BatchView<I>& batch) : m_cells(rule.relations + batch.static_relations)
    {
        m_scratch.cells = m_cells.data();
    }

    /// The scratch of graph g.
    Scratch<I>& of(const RuleView& rule, const BatchView<I>& batch, u64 g)
    {
        const u64 n = static_cast<u64>(batch.entity_offsets[g + 1] - batch.entity_offsets[g]);
        const u64 args = rule.set ? arguments_of(rule, batch, g) : 0;
        if (args > k_max_set_arguments)
            throw std::length_error("mymyr: wl: a graph has " + std::to_string(args) +
                                    " tuple arguments, more than neighbors='set' counts (2^31)");
        grow(m_color, n);
        grow(m_next, n);
        grow(m_message, args);
        grow(m_slot, slot_extent(rule, n, args));
        m_scratch.color = m_color.data();
        m_scratch.next = m_next.data();
        m_scratch.message = m_message.data();
        m_scratch.slot = m_slot.data();
        m_scratch.slots = m_slot.size();
        return m_scratch;
    }

private:
    /// At least `extent` entries, the new ones 0.
    static void grow(std::vector<u64>& array, u64 extent)
    {
        if (extent > array.size())
            array.resize(std::max(extent, 2 * array.size()));
    }

    std::vector<Cell<I>> m_cells;
    std::vector<u64> m_color, m_next, m_message, m_slot;
    Scratch<I> m_scratch;
};

/// Where the rows of a call go: pointers that may be null, and the extents of a row.
struct Outputs
{
    u64* graph = nullptr;
    u64* entity = nullptr;
    u64* tuple = nullptr;
    i32* round = nullptr;
    u8* settled = nullptr;
    u64 graphs = 0, entities = 0, tuples = 0;  // the extents of a row
};

/// The sink of refine_graph and refine_tuples: the rows of graph g.
struct RowSink
{
    const Outputs& out;
    u64 g;

    void graph(u32 round, u64 color) const
    {
        if (out.graph)
            out.graph[round * out.graphs + g] = color;
    }
    void entity(u32 round, u64 e, u64 color) const
    {
        if (out.entity)
            out.entity[round * out.entities + e] = color;
    }
    void tuple(u32 round, u64 t, u64 color) const { out.tuple[round * out.tuples + t] = color; }
};

/// The sink of stable_graph and stable_tuples for graph g.
struct StableSink
{
    const Outputs& out;
    u64 g;

    void graph(u64 color, i32 round, bool settled) const
    {
        if (out.graph)
            out.graph[g] = color;
        if (out.round)
            out.round[g] = round;
        if (out.settled)
            out.settled[g] = settled ? 1 : 0;
    }
    void entity(u64 e, u64 color) const
    {
        if (out.entity)
            out.entity[e] = color;
    }
    void tuple(u64 t, u64 color) const { out.tuple[t] = color; }
};

/// refine and stable at k = 2 and 3 (wl_tuples.cpp). What they do not write is 0 before the call. stable_level returns
/// the status.
void refine_level(const Rule& rule, const BatchArrays& batch, ThreadPool& pool, u32 k, Variant variant, u32 rounds,
                  u64 max_entities, const Outputs& out);
[[nodiscard]] u32 stable_level(const Rule& rule, const BatchArrays& batch, ThreadPool& pool, u32 k, Variant variant,
                               u32 max_rounds, u64 max_entities, std::span<const u8> graphs, const Outputs& out);
}  // namespace mymyr::encoding::wl::host
