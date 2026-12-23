#pragma once
// Refinements by the launches of encoding/wl_launch.hpp, as a device call sees a batch: with the extents of its arrays,
// the words that say how much of them is live, and scratch that holds anything. The reference is the host's call.

#include "wl_support.hpp"

#include "mymyr/encoding/wl_launch.hpp"

namespace mymyr::test::wl_calls
{
/// What a call gives: the rows of refine one after another, or those of stable with the rounds, and the status words.
struct Result
{
    Words graph, entity, tuple;
    std::vector<i32> round;
    std::vector<u8> settled;
    std::array<u64, 2> status = {0, wl::k_no_graph};
    bool operator==(const Result&) const = default;
};

/// Room for the results of a call, with `value` in all of it.
inline Result room_for(const wl::Request& request, const wl::Extents& extents, u64 value)
{
    const u64 rows = request.stable ? 1 : u64{request.rounds} + 1;
    Result out{Words(rows * extents.graphs, value), Words(rows * extents.entities, value),
               Words(request.tuples ? rows * extents.tuples : 0, value), {}, {}};
    if (request.stable)
    {
        out.round.assign(extents.graphs, static_cast<i32>(value));
        out.settled.assign(extents.graphs, static_cast<u8>(value));
    }
    return out;
}
inline wl::Outputs outputs_of(Result& result, const wl::Request& request, const wl::Extents& extents)
{
    return {result.graph.data(), result.entity.data(), request.tuples ? result.tuple.data() : nullptr,
            request.stable ? result.round.data() : nullptr, request.stable ? result.settled.data() : nullptr,
            extents.graphs, extents.entities, extents.tuples};
}

/// A batch with the extents of its arrays.
struct Batch
{
    wl::BatchArrays arrays;
    wl::Extents extents;
    std::vector<u8> asked = {};  // the graphs whose stable colours are asked for; empty: all

    Batch(const rl::ArrayBundle& bundle, const EncodingSchema& schema) : arrays(wl::BatchArrays::of(bundle, schema))
    {
        const auto extent = [&](const char* name)
        {
            const rl::ArrayInfo* info = bundle.find(name);
            return info ? info->elements() : u64{0};
        };
        const bool wide = arrays.index == IndexType::I64, simple = wide ? arrays.wide.simple : arrays.narrow.simple;
        extents.graphs = arrays.graph_extent;
        extents.entities = arrays.entities;
        extents.tuples = arrays.tuples;
        extents.arguments = simple ? extent("edge_index") / 4 : extent("relation_args");
        extents.static_arguments = extent("static_args");
        extents.cells = wide ? u64{arrays.wide.relations} + arrays.wide.static_relations
                             : u64{arrays.narrow.relations} + arrays.narrow.static_relations;
        extents.wide = wide;
    }
};

/// The host's call, which names a graph above the limit of the entities instead of refusing it.
inline Result by_host(const wl::Rule& rule, const Batch& batch, const wl::Request& request)
{
    ThreadPool pool(1);
    Result out = room_for(request, batch.extents, 7);
    const wl::Outputs to = outputs_of(out, request, batch.extents);
    const wl::Limits limits{request.stable && request.rounds != ~u32{0} ? std::optional(request.rounds) : std::nullopt,
                            request.max_entities};
    out.status[0] = request.stable
                        ? wl::stable(rule, batch.arrays, pool, request.k, request.variant, limits, batch.asked, to.graph,
                                     to.entity, to.tuple, to.round, to.settled, &out.status[1])
                        : wl::refine(rule, batch.arrays, pool, request.k, request.variant, request.rounds, limits,
                                     to.graph, to.entity, to.tuple, &out.status[1]);
    return out;
}

/// The requests of a level and variant: the rounds 0 to 2, and the stable colours with and without tuples.
inline std::vector<wl::Request> requests_of(u32 k, Variant variant, u64 max_entities = 0)
{
    std::vector<wl::Request> out;
    for (const u32 rounds : {0u, 2u})
        out.push_back({false, k, variant, rounds, max_entities, rounds != 0});
    out.push_back({true, k, variant, ~u32{0}, max_entities, true});
    out.push_back({true, k, variant, 1, max_entities, false});
    return out;
}
inline std::string name_of(const wl::Request& request)
{
    return (request.stable ? "stable" : "refine") + (" k=" + std::to_string(request.k)) + " " +
           std::string(to_string(request.variant)) + " rounds " + std::to_string(static_cast<i32>(request.rounds)) +
           (request.tuples ? "" : " without tuples");
}
}  // namespace mymyr::test::wl_calls
