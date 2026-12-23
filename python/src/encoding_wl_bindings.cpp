// mymyr._core._encoding_wl: the Weisfeiler-Leman hierarchy of host batches (mymyr.encoding.wl).

#include "arrays.hpp"
#include "encoding_batch.hpp"
#include "encoding_wl.hpp"
#include "named_arrays.hpp"
#include "py_pool.hpp"
#include "typing.hpp"

#include "mymyr/core/threads.hpp"
#include "mymyr/encoding/wl.hpp"

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>

#include <algorithm>
#include <atomic>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace mymyr::python::ann
{
struct WlBatch
{
};
struct WlSchema
{
};
struct WlNeighbors
{
};
struct WlVariant
{
};
struct WlKind
{
};
}  // namespace mymyr::python::ann

namespace nanobind::detail
{
template<>
struct type_caster<mymyr::python::ann::WlBatch>
{
    static constexpr auto Name = const_name("mymyr._core._encoding.FlatBatch");
};
template<>
struct type_caster<mymyr::python::ann::WlSchema>
{
    static constexpr auto Name = const_name("mymyr._core._encoding.EncodingSchema");
};
template<>
struct type_caster<mymyr::python::ann::WlNeighbors>
{
    static constexpr auto Name = const_name("typing.Literal['multiset', 'set']");
};
template<>
struct type_caster<mymyr::python::ann::WlVariant>
{
    static constexpr auto Name = const_name("typing.Literal['folklore', 'oblivious']");
};
template<>
struct type_caster<mymyr::python::ann::WlKind>
{
    static constexpr auto Name = const_name("typing.Literal['graph', 'entity', 'tuple']");
};
}  // namespace nanobind::detail

namespace mymyr::python
{
namespace
{
namespace wl = encoding::wl;
using namespace nb::literals;

using ArrayOut = Arg<ann::Any>;
using ArrayIn = Arg<ann::Any>;
using PoolArg = Arg<PyPool>;
using BatchArg = Arg<ann::WlBatch>;
using NamesArg = Arg<std::vector<std::string>>;
using NeighborsArg = Arg<ann::WlNeighbors>;
using VariantArg = Arg<ann::WlVariant>;

[[noreturn]] void refuse(const std::string& why) { throw nb::value_error(("mymyr: wl: " + why).c_str()); }
[[noreturn]] void refuse_type(const std::string& why) { throw nb::type_error(("mymyr: wl: " + why).c_str()); }

std::string class_name_of(nb::handle obj) { return nb::cast<std::string>(nb::str(obj.type().attr("__name__"))); }

// ------------------------------------------------------------------------------------------------ arrays

/// An array of `shape` in memory of its own, filled with the GIL released.
struct Output
{
    std::shared_ptr<Block> block;
    rl::DType dtype;
    std::vector<i64> shape;

    Output(rl::DType dtype_, std::vector<u64> extents) : dtype(dtype_)
    {
        u64 count = 1;
        for (const u64 extent : extents)
        {
            count = checked_mul({count, extent}, "an output array");
            shape.push_back(static_cast<i64>(extent));
        }
        block = Block::make(checked_mul({count, rl::dtype_bytes(dtype)}, "an output array"));
    }
    template<class T>
    [[nodiscard]] T* data() const
    {
        return reinterpret_cast<T*>(block->data());
    }
    /// Colours reach torch as int64 (the same bits) and JAX as uint32 halves [..., 2], the low one first.
    [[nodiscard]] ArrayOut out(Framework fw) const
    {
        ArraySpec spec{block, block->data(), dtype, shape, {}, false, false};
        const bool colors = dtype == rl::DType::U64;
        if (colors && fw == Framework::Torch)
            spec.dtype = rl::DType::I64;
        if (colors && fw == Framework::Jax)
        {
            spec.shape.push_back(1);
            spec.words = true;
        }
        return ArrayOut(export_array(std::move(spec), fw, default_words(fw)));
    }
};

/// The entries of a one-dimensional host array of T, in order.
template<class T>
std::vector<T> read_vector(nb::handle array, const char* name)
{
    const nb::ndarray<nb::ro> a = host_array(array, name);
    if (a.dtype() != nb::dtype<T>() || a.ndim() != 1)
        refuse_type(std::string(name) + " must be a one-dimensional array of " + dtype_name<T>());
    std::vector<T> out(a.shape(0));
    const auto* base = static_cast<const std::byte*>(a.data());
    for (usize i = 0; i < out.size(); ++i)
        std::memcpy(&out[i], base + static_cast<i64>(i) * a.stride(0) * static_cast<i64>(sizeof(T)), sizeof(T));
    return out;
}

// ------------------------------------------------------------------------------------------------ arguments

std::vector<std::string> names_arg(nb::handle value, const char* name)
{
    if (nb::isinstance<nb::str>(value) || !PyObject_HasAttrString(value.ptr(), "__iter__"))
        refuse_type(std::string(name) + " must be a collection of strings, not " + class_name_of(value));
    std::vector<std::string> out;
    for (nb::handle item : value)
    {
        if (!nb::isinstance<nb::str>(item))
            refuse_type(std::string(name) + " must be a collection of strings, not of " + class_name_of(item));
        out.push_back(nb::cast<std::string>(item));
    }
    return out;
}

wl::Neighbors neighbors_arg(nb::handle value)
{
    for (const wl::Neighbors n : {wl::Neighbors::Multiset, wl::Neighbors::Set})
        if (nb::isinstance<nb::str>(value) && nb::cast<std::string>(value) == wl::to_string(n))
            return n;
    refuse("neighbors must be 'multiset' or 'set', got " + nb::cast<std::string>(nb::repr(value)));
}

wl::Variant variant_arg(nb::handle value)
{
    for (const wl::Variant v : {wl::Variant::Folklore, wl::Variant::Oblivious})
        if (nb::isinstance<nb::str>(value) && nb::cast<std::string>(value) == wl::to_string(v))
            return v;
    refuse("variant must be 'folklore' or 'oblivious', got " + nb::cast<std::string>(nb::repr(value)));
}

u32 level_arg(nb::handle value)
{
    const i64 k = int_arg<i64>(value, "wl: k");
    if (k < 1 || k > wl::k_max_level)
        refuse("k must be 1, 2 or 3, got " + std::to_string(k));
    return static_cast<u32>(k);
}

/// The entities that a graph may have at level k, 0 for the default.
u64 max_entities_arg(nb::handle value, u32 k)
{
    const u64 most = k == 1 ? std::numeric_limits<u64>::max() : wl::most_entities(k);
    return opt_int_arg<u64>(value, "wl: max_entities", 1, most).value_or(0);
}

/// A batch with the rule that reads it.
struct Input
{
    HostBatch host;
    wl::BatchArrays arrays;
    std::shared_ptr<const wl::Rule> rule;
};

Input input_of(nb::handle batch, nb::handle ignore, nb::handle neighbors)
{
    Input in;
    in.host = host_batch_of(batch);
    if (!in.host.arrays)
        refuse_type("the batch must be a mymyr.encoding.FlatBatch (a batch in host memory), not " +
                    class_name_of(batch));
    if (in.host.overflowed)
        refuse("the batch overflowed its capacities, so its arrays are all zero: encode it with the capacities that "
               "batch.sizes names");
    in.rule = wl::Rule::create(*in.host.schema, {names_arg(ignore, "ignore"), neighbors_arg(neighbors)});
    in.arrays = wl::BatchArrays::of(*in.host.arrays, *in.host.schema);
    return in;
}

/// Runs `work(pool)` with the GIL released, on `pool` or on `threads` members (0: one per hardware thread; no more than
/// there are graphs for).
template<class Work>
void run(u32 k, u64 graphs, nb::handle threads_in, nb::handle pool_in, Work&& work)
{
    const u32 threads = threads_arg(threads_in);
    PyPool* held = pool_arg(pool_in);
    nb::gil_scoped_release release;
    if (held)
    {
        std::lock_guard lock(held->mutex);
        work(*held->pool);
        return;
    }
    ThreadPool own(wl::threads_for(k, graphs, threads == 0 ? hardware_threads() : threads));
    work(own);
}

// ------------------------------------------------------------------------------------------------ calls

/// An array of colours, if it is asked for.
std::optional<Output> colors_of(bool asked, std::vector<u64> extents)
{
    return asked ? std::optional<Output>(std::in_place, rl::DType::U64, std::move(extents)) : std::nullopt;
}
u64* data_of(const std::optional<Output>& out) { return out ? out->data<u64>() : nullptr; }
std::optional<ArrayOut> out_of(const std::optional<Output>& out, Framework fw)
{
    return out ? std::optional<ArrayOut>(out->out(fw)) : std::nullopt;
}

/// The status of a call: a NumPy int64, or an array of no dimensions, int64 for torch and uint32 for JAX.
ArrayOut status_out(u32 status, Framework fw)
{
    if (fw == Framework::Numpy)
        return ArrayOut(nb::module_::import_("numpy").attr("int64")(status));
    const bool jax = fw == Framework::Jax;
    const Output out(jax ? rl::DType::U32 : rl::DType::I64, {});
    if (jax)
        *out.data<u32>() = status;
    else
        *out.data<i64>() = status;
    return out.out(fw);
}

using Rows = std::tuple<ArrayOut, std::optional<ArrayOut>, std::optional<ArrayOut>, ArrayOut>;

Rows refine(BatchArg batch, IntArg rounds_in, IntArg k_in, VariantArg variant_in, NamesArg ignore,
            NeighborsArg neighbors, bool tuples, IntArg max_entities, IntArg threads, PoolArg pool, bool numpy,
            bool entities)
{
    const Input in = input_of(batch, ignore, neighbors);
    const u32 k = level_arg(k_in);
    const wl::Variant variant = variant_arg(variant_in);
    const u32 rounds = int_arg<u32>(rounds_in, "wl: rounds", 0, u32{1} << 30);
    const wl::Limits limits{std::nullopt, max_entities_arg(max_entities, k)};
    in.rule->check_level(k);
    const wl::BatchArrays& b = in.arrays;
    const Output graph(rl::DType::U64, {u64{rounds} + 1, b.graph_extent});
    const std::optional<Output> entity = colors_of(entities, {u64{rounds} + 1, b.entities}),
                                tuple = colors_of(tuples, {u64{rounds} + 1, b.tuples});
    u32 status = 0;
    run(k, b.graphs, threads, pool,
        [&](ThreadPool& p)
        {
            status = wl::refine(*in.rule, b, p, k, variant, rounds, limits, graph.data<u64>(), data_of(entity),
                                data_of(tuple));
        });
    const Framework fw = numpy ? Framework::Numpy : in.host.framework;
    return {graph.out(fw), out_of(entity, fw), out_of(tuple, fw), status_out(status, fw)};
}

using StableRows =
    std::tuple<ArrayOut, std::optional<ArrayOut>, std::optional<ArrayOut>, ArrayOut, ArrayOut, ArrayOut>;

StableRows stable(BatchArg batch, IntArg k_in, VariantArg variant_in, NamesArg ignore, NeighborsArg neighbors,
                  bool tuples, IntArg max_rounds, IntArg max_entities, IntArg threads, PoolArg pool, bool numpy,
                  bool entities, ArrayIn graphs)
{
    const Input in = input_of(batch, ignore, neighbors);
    const u32 k = level_arg(k_in);
    const wl::Variant variant = variant_arg(variant_in);
    const wl::Limits limits{opt_int_arg<u32>(max_rounds, "wl: max_rounds", 1), max_entities_arg(max_entities, k)};
    in.rule->check_level(k);
    const wl::BatchArrays& b = in.arrays;
    const std::vector<u8> asked = graphs.is_none() ? std::vector<u8>{} : read_vector<u8>(graphs, "graphs");
    const Output graph(rl::DType::U64, {b.graph_extent});
    const std::optional<Output> entity = colors_of(entities, {b.entities}), tuple = colors_of(tuples, {b.tuples});
    const Output round(rl::DType::I32, {b.graph_extent}), settled(rl::DType::U8, {b.graph_extent});
    u32 status = 0;
    run(k, b.graphs, threads, pool,
        [&](ThreadPool& p)
        {
            status = wl::stable(*in.rule, b, p, k, variant, limits, asked, graph.data<u64>(), data_of(entity),
                                data_of(tuple), round.data<i32>(), settled.data<u8>());
        });
    const Framework fw = numpy ? Framework::Numpy : in.host.framework;
    return {graph.out(fw),
            out_of(entity, fw),
            out_of(tuple, fw),
            round.out(fw),
            status_out(status, fw),
            settled.out(Framework::Numpy)};
}

// ------------------------------------------------------------------------------------------------ calls by address

PyWlRule rule_of(nb::handle schema, NamesArg ignore, NeighborsArg neighbors)
{
    PyWlRule out;
    out.schema = schema_of(schema);
    if (!out.schema)
        refuse_type("the schema must be a mymyr.encoding.EncodingSchema, not " + class_name_of(schema));
    out.rule = wl::Rule::create(*out.schema, {names_arg(ignore, "ignore"), neighbors_arg(neighbors)});
    out.arrays = wl::array_names(*out.schema);
    return out;
}

std::vector<std::pair<std::string, std::string>> arrays_of(const PyWlRule& rule)
{
    std::vector<std::pair<std::string, std::string>> out;
    for (const auto& [name, dtype] : rule.arrays)
        out.emplace_back(name, dtype == rl::DType::U8    ? "uint8"
                               : dtype == rl::DType::I32 ? "int32"
                               : dtype == rl::DType::I64 ? "int64"
                               : dtype == rl::DType::F32 ? "float32"
                                                         : "float64");
    return out;
}

WlRequestArg request_of(const PyWlRule& rule, bool stable, IntArg k_in, VariantArg variant_in, IntArg rounds_in,
                        IntArg max_rounds, IntArg max_entities, bool tuples, IntArg threads)
{
    (void)threads_arg(threads);
    const u32 k = level_arg(k_in);
    const bool oblivious = variant_arg(variant_in) == wl::Variant::Oblivious;
    const u32 rounds = stable ? opt_int_arg<u32>(max_rounds, "wl: max_rounds", 1).value_or(~u32{0})
                              : int_arg<u32>(rounds_in, "wl: rounds", 0, u32{1} << 30);
    const u64 entities = max_entities_arg(max_entities, k);
    rule.rule->check_level(k);
    return {stable, k, oblivious, rounds, entities, tuples};
}

void run_rule(const PyWlRule& rule, const WlRequestArg& request, const WlArraysArg& arrays,
              const WlExtentsArg& extents, const WlCountsArg& counts, const WlResultsArg& results, IntArg threads_in)
{
    const u32 threads = threads_arg(threads_in);
    const nb::gil_scoped_release release;
    wl_run(rule, wl_request(request), arrays, extents, counts, results, threads);
}

/// Pairs of graphs apart from their batches: the slots 2p and 2p + 1 hold the pair p. An object of one call of
/// mymyr.encoding.wl.hierarchy, which no two threads share.
struct PyPairs
{
    std::vector<wl::Structure> slots;

    void read(BatchArg batch, ArrayIn slots_in, ArrayIn graphs, ArrayIn nodes, Arg<ann::WlKind> kind, NamesArg ignore)
    {
        const Input in = input_of(batch, ignore, nb::str("multiset"));
        take(*in.rule, in.arrays, slots_in, graphs, nodes, kind);
    }

    void read_arrays(const PyWlRule& rule, const WlArraysArg& arrays, IntArg live, ArrayIn slots_in, ArrayIn graphs,
                     ArrayIn nodes, Arg<ann::WlKind> kind)
    {
        const u64 held = int_arg<u64>(live, "live", 0, wl_extent(rule, arrays, "num_objects"));
        take(*rule.rule, wl::BatchArrays::over(*rule.schema, held, wl_find(rule, arrays)), slots_in, graphs, nodes,
             kind);
    }

    void take(const wl::Rule& rule, const wl::BatchArrays& batch, ArrayIn slots_in, ArrayIn graphs_in,
              ArrayIn nodes_in, Arg<ann::WlKind> kind_in)
    {
        const auto at = read_vector<i64>(slots_in, "slots"), graphs = read_vector<i64>(graphs_in, "graphs"),
                   nodes = read_vector<i64>(nodes_in, "nodes");
        const std::string text = nb::cast<std::string>(nb::handle(kind_in));
        const wl::Item::Kind kind = text == "graph"    ? wl::Item::Kind::Graph
                                    : text == "entity" ? wl::Item::Kind::Entity
                                                       : wl::Item::Kind::Tuple;
        if (at.size() != graphs.size() || at.size() != nodes.size())
            refuse("slots, graphs and nodes are of one length");
        for (const i64 slot : at)
            if (slot < 0 || static_cast<usize>(slot) >= slots.size())
                refuse("slot " + std::to_string(slot) + " of " + std::to_string(slots.size()));
        for (const i64 g : graphs)
            if (g < 0 || static_cast<u64>(g) >= batch.graphs)
                refuse("graph " + std::to_string(g) + " of " + std::to_string(batch.graphs));
        nb::gil_scoped_release release;
        for (usize i = 0; i < at.size(); ++i)
            slots[static_cast<usize>(at[i])] =
                wl::structure_of(rule, batch, {static_cast<u64>(graphs[i]), kind, static_cast<u64>(nodes[i])});
    }

    ArrayOut same_graph(IntArg threads, PoolArg pool) const
    {
        const u64 pairs = slots.size() / 2;
        const Output out(rl::DType::I8, {pairs});
        run(wl::k_max_level, pairs, threads, pool,
            [&](ThreadPool& p)
            {
                std::atomic<u64> next = 0;
                p.run(
                    [&](u32)
                    {
                        for (u64 i; (i = next.fetch_add(1, std::memory_order_relaxed)) < pairs;)
                            out.data<i8>()[i] = static_cast<i8>(wl::same_graph(slots[2 * i], slots[2 * i + 1]));
                    });
            });
        return out.out(Framework::Numpy);
    }
};
}  // namespace

void wl_run(const PyWlRule& rule, const wl::Request& request, const WlArraysArg& arrays, const WlExtentsArg& extents,
            const WlCountsArg& counts, const WlResultsArg& results, u32 threads)
{
    const wl::Outputs out = wl_outputs(extents, results);
    const auto* live = reinterpret_cast<const i64*>(std::get<0>(counts));
    const auto* sizes = reinterpret_cast<const i64*>(std::get<1>(counts));
    const auto* asked = reinterpret_cast<const u8*>(std::get<2>(counts));
    auto* status = reinterpret_cast<u64*>(std::get<5>(results));
    const u64 rows = request.stable ? 1 : u64{request.rounds} + 1;
    const wl::FindArray find = wl_find(rule, arrays);
    const void* offsets = find("entity_offsets")->data;
    const wl::Admitted held =
        rule.schema->options().index == encoding::IndexType::I64
            ? wl::admitted(static_cast<const i64*>(offsets), live, sizes, out.graphs, out.entities)
            : wl::admitted(static_cast<const i32*>(offsets), live, sizes, out.graphs, out.entities);
    status[0] = held.bits;
    status[1] = wl::k_no_graph;
    // the colours of what a batch does not have
    std::fill_n(out.graph, rows * out.graphs, u64{0});
    std::fill_n(out.entity, out.entity ? rows * out.entities : 0, u64{0});
    std::fill_n(out.tuple, out.tuple ? rows * out.tuples : 0, u64{0});
    std::fill_n(out.round, out.round ? out.graphs : 0, -1);
    std::fill_n(out.settled, out.settled ? out.graphs : 0, u8{0});
    if (held.bits != 0)
        return;
    wl::BatchArrays batch = wl::BatchArrays::over(*rule.schema, held.graphs, find);
    batch.graph_extent = out.graphs;
    batch.entities = out.entities;
    batch.tuples = out.tuples;
    ThreadPool pool(wl::threads_for(request.k, batch.graphs, resolve_threads(threads)));
    const wl::Limits limits{request.stable && request.rounds != ~u32{0} ? std::optional(request.rounds) : std::nullopt,
                            request.max_entities};
    const std::span<const u8> of(asked, asked ? batch.graphs : 0);
    status[0] = request.stable ? wl::stable(*rule.rule, batch, pool, request.k, request.variant, limits, of, out.graph,
                                            out.entity, out.tuple, out.round, out.settled, &status[1])
                               : wl::refine(*rule.rule, batch, pool, request.k, request.variant, request.rounds, limits,
                                            out.graph, out.entity, out.tuple, &status[1]);
}

void bind_encoding_wl(nb::module_& parent)
{
    nb::module_ m = parent.def_submodule("_encoding_wl",
                                         "The Weisfeiler-Leman hierarchy of encoded batches (mymyr.encoding.wl)");
    m.attr("HASH_VERSION") = wl::k_hash_version;
    m.def("entity_limit", &wl::entity_limit, "level"_a, "k"_a, "max_entities"_a,
          "The most entities of a graph that level 2 or 3 refines in a call for level k with max_entities.");
    m.def("refine", &refine, "batch"_a, "rounds"_a, "k"_a = 1, nb::kw_only(), "variant"_a = "folklore",
          "ignore"_a = nb::tuple(), "neighbors"_a = "multiset", "tuples"_a = true,
          "max_entities"_a.none() = nb::none(), "threads"_a = 1, "pool"_a = nb::none(),
          "numpy"_a = false, "entities"_a = true,
          "See mymyr.encoding.wl.refine. numpy: NumPy arrays whatever the batch's framework. entities=False leaves the "
          "colours of the entities out.");
    m.def("stable", &stable, "batch"_a, "k"_a = 1, nb::kw_only(), "variant"_a = "folklore", "ignore"_a = nb::tuple(),
          "neighbors"_a = "multiset", "tuples"_a = true, "max_rounds"_a.none() = nb::none(),
          "max_entities"_a.none() = nb::none(), "threads"_a = 1, "pool"_a = nb::none(),
          "numpy"_a = false, "entities"_a = true, "graphs"_a = nb::none(),
          "See mymyr.encoding.wl.stable. numpy and entities as in refine. graphs: uint8 [G], the graphs asked for; the "
          "others have the colours 0 and the round -1. The last array, in NumPy uint8 [G], says which graphs have "
          "entities that all differ: two of them with one colour have one at every later step.");
    nb::class_<PyWlRule>(m, "Rule", nb::is_weak_referenceable(),
                         "How the graphs of the batches of a schema are read (mymyr.encoding._wl_call). Immutable.")
        .def(
            "__init__",
            [](PyWlRule* self, nb::typed<nb::handle, ann::WlSchema> schema, NamesArg ignore, NeighborsArg neighbors)
            { new (self) PyWlRule(rule_of(schema, ignore, neighbors)); },
            "schema"_a, "ignore"_a = nb::tuple(), "neighbors"_a = "multiset")
        .def_prop_ro("arrays", &arrays_of, "The arrays of a batch that a call takes, with their dtypes, in this order.")
        .def("request", &request_of, "stable"_a, nb::kw_only(), "k"_a = 1, "variant"_a = "folklore", "rounds"_a = 0,
             "max_rounds"_a.none() = nb::none(), "max_entities"_a.none() = nb::none(), "tuples"_a = true,
             "threads"_a = 1,
             "The checked options of a call: stable, k, oblivious, the rounds, max_entities (0: the default), tuples.")
        .def("run", &run_rule, "request"_a, "arrays"_a, "extents"_a, "counts"_a, "results"_a, "threads"_a = 1,
             "Refines a batch in host memory. arrays: the address and the entries of each of the arrays. extents: the "
             "graphs, entities and tuples of the results. counts: the addresses of the live graphs (int64), the size "
             "words of a batch encoded with capacities, and the uint8 mask of the graphs asked for; 0 for none. "
             "results: the addresses of graph, entity, tuple (0: not asked for), round and settled (0 for refine) and "
             "status, int64 [2]: the bits, and for a graph above max_entities, which the call leaves without colours, "
             "its number and its entities as (graph << 32 | entities), those of the first one, or -1.");
    nb::class_<PyPairs>(m, "Pairs", "Pairs of graphs, or of entities or tuples in them, to compare up to names.")
        .def(
            "__init__",
            [](PyPairs* self, IntArg pairs)
            { new (self) PyPairs{std::vector<wl::Structure>(2 * int_arg<u64>(pairs, "pairs", 0, u64{1} << 32))}; },
            "pairs"_a)
        .def("read", &PyPairs::read, "batch"_a, "slots"_a, "graphs"_a, "nodes"_a, "kind"_a, "ignore"_a = nb::tuple(),
             "Puts the graphs of a batch, with the entity or tuple nodes[i] of graph graphs[i], into the slots "
             "(int64): 2 * p and 2 * p + 1 are the pair p.")
        .def("read_arrays", &PyPairs::read_arrays, "rule"_a, "arrays"_a, "live"_a, "slots"_a, "graphs"_a, "nodes"_a,
             "kind"_a,
             "read for a batch of `live` graphs in host memory that is given as in Rule.run, by the address and the "
             "entries of each of the arrays of a rule with neighbors='multiset'.")
        .def("same_graph", &PyPairs::same_graph, "threads"_a = 1, "pool"_a = nb::none(),
             "int8 per pair: 1 if the two are one up to the names of the entities, 0 if not, -1 if the search ended "
             "without telling.");
}
}  // namespace mymyr::python
