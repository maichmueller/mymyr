// mymyr.cuda: device A* and device GBFS (cuda/astar.hpp, cuda/gbfs.hpp): astar, gbfs and their result,
// DeviceSearchResult. Registered by bind_cuda
// (cuda_bindings.cpp), which passes the lookup of a task's device context.

#include "py_task.hpp"

#include "mymyr/cuda/astar.hpp"
#include "mymyr/cuda/gbfs.hpp"
#include "mymyr/cuda/heuristics.hpp"
#include "mymyr/cuda/waits.hpp"

#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/variant.h>
#include <nanobind/stl/vector.h>

#include <stdexcept>
#include <string>
#include <vector>

namespace mymyr::python::ann
{
/// A mymyr.cuda.Context (bound in cuda_bindings.cpp).
struct CudaContext
{
};
/// The heuristics of the device searches.
struct DeviceKind
{
};
struct HeuristicCosts
{
};
struct HeuristicVariant
{
};
}  // namespace mymyr::python::ann

namespace nanobind::detail
{
template<>
struct type_caster<mymyr::python::ann::CudaContext>
{
    static constexpr auto Name = const_name("mymyr._core._cuda.Context");
};
template<>
struct type_caster<mymyr::python::ann::DeviceKind>
{
    static constexpr auto Name =
        const_name("typing.Literal['blind', 'max', 'add', 'ff', 'h2', 'set_additive', 'lmcut']");
};
template<>
struct type_caster<mymyr::python::ann::HeuristicCosts>
{
    static constexpr auto Name = const_name("typing.Literal['auto', 'unit', 'real']");
};
template<>
struct type_caster<mymyr::python::ann::HeuristicVariant>
{
    static constexpr auto Name = const_name("typing.Literal['auto', 'sweep', 'frontier']");
};
}  // namespace nanobind::detail

namespace mymyr::python
{
using namespace nb::literals;

using ContextLookup = cuda::ContextPtr (*)(PyTaskCore& core, nb::handle ctx, int device);

void bind_cuda_heuristics(nb::module_& m, ContextLookup lookup);

namespace
{
ContextLookup g_lookup = nullptr;

// ------------------------------------------------------------------------------------------------ argument types
using TaskArg = Arg<std::variant<PyTask, PyHandle>>;
using ContextArg = Arg<ann::CudaContext>;
using KindArg = Arg<ann::DeviceKind>;
using CostsArg = Arg<ann::HeuristicCosts>;
using VariantArg = Arg<ann::HeuristicVariant>;
using StateArg = Arg<PyState>;
using ActionList = nb::typed<nb::list, PyAction>;
using StatsDict = nb::typed<nb::dict, std::string, std::variant<double, u64, bool, std::string>>;

std::string str_of(nb::handle v, const char* name)
{
    if (!nb::isinstance<nb::str>(v))
        throw nb::type_error((std::string("mymyr: ") + name + " must be a string").c_str());
    return nb::cast<std::string>(v);
}

/// A heuristic kind (heuristics::parse_kind's names); the device refuses kinds it does not run itself.
heuristics::Kind kind_of(nb::handle v, const char* name)
{
    try
    {
        return heuristics::parse_kind(str_of(v, name));
    }
    catch (const std::invalid_argument& e)
    {
        throw nb::value_error(e.what());
    }
}

heuristics::Costs costs_of(nb::handle v)
{
    const std::string c = str_of(v, "costs");
    if (c == "auto")
        return heuristics::Costs::Auto;
    if (c == "unit")
        return heuristics::Costs::Unit;
    if (c == "real")
        return heuristics::Costs::Real;
    throw nb::value_error("mymyr: costs must be 'auto', 'unit' or 'real'");
}

cuda::HeuristicVariant variant_of(nb::handle v)
{
    const std::string s = str_of(v, "variant");
    if (s == "auto")
        return cuda::HeuristicVariant::Auto;
    if (s == "sweep")
        return cuda::HeuristicVariant::Sweep;
    if (s == "frontier")
        return cuda::HeuristicVariant::Frontier;
    throw nb::value_error("mymyr: variant must be 'auto', 'sweep' or 'frontier'");
}

/// A State of the task `o` (TypeError / ValueError otherwise).
const State& task_state(const Owner& o, nb::handle v, const char* name)
{
    if (!is_state(v))
        throw nb::type_error((std::string("mymyr: ") + name + " must be a mymyr.State").c_str());
    const PyState& s = state_of(v);
    if (s.core->task->uid() != o.core->task->uid())
        throw nb::value_error((std::string("mymyr: ") + name + " belongs to another task").c_str());
    return s.s;
}

// ------------------------------------------------------------------------------------------------ searches

struct PyDeviceSearchResult
{
    cuda::DeviceBestFirstResult r;
    Owner o;
};

ActionList plan_list(const Owner& o, const std::vector<Action>& plan)
{
    ActionList out{nb::list()};
    std::vector<i32> b;
    for (const Action& a : plan)
    {
        b.assign(a.binding.size(), 0);
        for (usize j = 0; j < a.binding.size(); ++j)
            b[j] = static_cast<i32>(a.binding[j].v);
        out.append(make_label(o, a.schema.v, b.data(), static_cast<u32>(a.binding.size())));
    }
    return out;
}

PyDeviceSearchResult run_search(bool greedy, TaskArg task, nb::handle heuristic, nb::handle costs, nb::handle ctx, nb::handle start,
                                u32 batch, bool single_bucket, bool reopen, bool witness_pruning, bool canonical_order,
                                nb::handle max_states, nb::handle max_expanded, nb::handle max_depth, nb::handle max_seconds,
                                nb::handle chunk_states, nb::handle variant)
{
    const cuda::WaitScope scope(greedy ? "gbfs" : "astar", "the search's progress");
    const Owner o = owner_of(task);
    const TaskPtr& t = o.core->task;
    const cuda::ContextPtr c = g_lookup(*o.core, ctx, 0);
    cuda::DeviceBestFirstOptions opts;
    search::BestFirstOptions& so = opts.search;
    so.heuristic.kind = kind_of(heuristic, "heuristic");
    so.heuristic.costs = costs_of(costs);
    if (!start.is_none())
        so.start = task_state(o, start, "start");
    so.reopen = reopen;
    so.witness_pruning = witness_pruning;
    so.canonical_order = canonical_order;
    if (!max_states.is_none())
        so.control.budget.max_states = int_arg<u64>(max_states, "max_states");
    if (!max_expanded.is_none())
        so.control.budget.max_expanded = int_arg<u64>(max_expanded, "max_expanded");
    if (!max_depth.is_none())
        so.control.budget.max_depth = int_arg<u32>(max_depth, "max_depth");
    if (const auto s = opt_float_arg(max_seconds, "max_seconds", 0))
        so.control.budget.max_seconds = *s;
    if (batch == 0)
        throw nb::value_error("mymyr: batch must be positive");
    opts.batch = batch;
    opts.single_bucket = single_bucket;
    if (!chunk_states.is_none())
    {
        opts.chunk_states = int_arg<u64>(chunk_states, "chunk_states");
        if (opts.chunk_states == 0)
            throw nb::value_error("mymyr: chunk_states must be positive");
    }
    opts.heuristic.variant = variant_of(variant);
    PyDeviceSearchResult x;
    x.o = o;
    {
        nb::gil_scoped_release release;
        x.r = greedy ? cuda::gbfs(c, t, opts) : cuda::astar(c, t, opts);
    }
    return x;
}

StatsDict device_stats(const cuda::DeviceBestFirstStats& s)
{
    StatsDict d{nb::dict()};
    d["steps"] = s.steps;
    d["chunks"] = s.chunks;
    d["popped"] = s.popped;
    d["stale"] = s.stale;
    d["max_batch"] = s.max_batch;
    d["open_entries"] = s.open_entries;
    d["graph_steps"] = s.graph_steps;
    d["host_steps"] = s.host_steps;
    d["loops"] = s.loops;
    d["captures"] = s.captures;
    d["aborts"] = s.aborts;
    d["host_rounds"] = s.host_rounds;
    d["widenings"] = u64{s.widenings};
    d["rehashes"] = u64{s.rehashes};
    d["uploads"] = u64{s.uploads};
    d["table_slots"] = s.table_slots;
    d["device_bytes"] = s.device_bytes;
    d["host_ms"] = s.host_ms;
    d["heuristic_ms"] = s.heuristic_ms;
    return d;
}
}  // namespace

// ------------------------------------------------------------------------------------------------ bindings

void bind_cuda_heuristics(nb::module_& m, ContextLookup lookup)
{
    g_lookup = lookup;

    nb::class_<PyDeviceSearchResult>(m, "DeviceSearchResult",
                                     "The result of mymyr.cuda.astar / gbfs: what mymyr.search.BestFirstResult reports, and "
                                     "the device statistics.")
        .def_prop_ro("status", [](const PyDeviceSearchResult& x) { return x.r.result.status; },
                     "How the search ended (mymyr.search.Status).")
        .def_prop_ro("solved", [](const PyDeviceSearchResult& x) { return x.r.result.status == search::SearchStatus::Solved; },
                     "True when status is Status.SOLVED (there is a plan).")
        .def_prop_ro("plan", [](const PyDeviceSearchResult& x) { return plan_list(x.o, x.r.result.plan); },
                     "The plan: a list of Actions from the start state to a goal state (empty without a plan).")
        .def_prop_ro("cost", [](const PyDeviceSearchResult& x) { return x.r.result.cost; },
                     "The plan's cost under the task's metric (0.0 without a plan).")
        .def_prop_ro("goal_state",
                     [](const PyDeviceSearchResult& x) -> Arg<std::optional<PyState>> {
                         if (!x.r.result.goal_state)
                             return Arg<std::optional<PyState>>(nb::none());
                         return Arg<std::optional<PyState>>(make_state(x.o, State(*x.r.result.goal_state)));
                     },
                     "The State the plan reaches (None without a plan).")
        .def_prop_ro("stats",
                     [](const PyDeviceSearchResult& x) {
                         return x.r.result.stats;
                     },
                     "The search's counts and time (mymyr.search.Statistics; memory_bytes: the device store).")
        .def_prop_ro("evaluations", [](const PyDeviceSearchResult& x) { return x.r.result.evaluations; },
                     "Heuristic evaluations by the search.")
        .def_prop_ro("dead_ends", [](const PyDeviceSearchResult& x) { return x.r.result.dead_ends; },
                     "States the heuristic rated +inf.")
        .def_prop_ro("reopened", [](const PyDeviceSearchResult& x) { return x.r.result.reopened; },
                     "A*: states whose g decreased after they were opened.")
        .def_prop_ro("initial_h", [](const PyDeviceSearchResult& x) { return x.r.result.initial_h; },
                     "The heuristic value of the start state.")
        .def_prop_ro("heuristic", [](const PyDeviceSearchResult& x) { return x.r.result.heuristic; },
                     "The evaluator's counts when the search ended (HeuristicStatistics).")
        .def_prop_ro("setup_seconds", [](const PyDeviceSearchResult& x) { return x.r.result.setup_seconds; },
                     "Seconds spent building the device heuristic and uploading the task, before the search.")
        .def_prop_ro("algorithm", [](const PyDeviceSearchResult& x) { return x.r.result.algorithm; },
                     "The search that ran, e.g. 'astar_eager' or 'gbfs'.")
        .def_prop_ro("store", [](const PyDeviceSearchResult& x) { return x.r.result.store; }, "The state store used.")
        .def_prop_ro("queue", [](const PyDeviceSearchResult& x) { return x.r.result.queue; }, "The open list used.")
        .def_prop_ro("message", [](const PyDeviceSearchResult& x) { return x.r.result.message; },
                     "Why the search stopped early or could not run (empty when it ran to its end).")
        .def_prop_ro("counters", [](const PyDeviceSearchResult& x) { return device_stats(x.r.device); },
                     "A dict of device counters: steps (graph / host-driven), device loops, captures, aborts, host rounds, chunks, popped / stale entries, the largest batch, "
                     "device bytes, host and heuristic times")
        .def("__repr__", [](const PyDeviceSearchResult& x) {
            const search::BestFirstResult& r = x.r.result;
            return "DeviceSearchResult(algorithm=" + r.algorithm + ", status=" + search::to_string(r.status) +
                   ", plan_length=" + std::to_string(r.plan.size()) + ", cost=" + std::to_string(r.cost) +
                   ", expanded=" + std::to_string(r.stats.expanded) + ", steps=" + std::to_string(x.r.device.steps) + ")";
        });

#define MYMYR_DEVICE_SEARCH_ARGS                                                                                           \
    "costs"_a = "auto", "ctx"_a = nb::none(), "start"_a = nb::none(), "batch"_a = 10000, "single_bucket"_a = true,       \
        "reopen"_a = true, "witness_pruning"_a = false, "canonical_order"_a = true, "max_states"_a = nb::none(),         \
        "max_expanded"_a = nb::none(), "max_depth"_a = nb::none(), "max_seconds"_a = nb::none(),                        \
        "chunk_states"_a = nb::none(), "variant"_a = "auto"

    m.def(
        "astar",
        [](TaskArg task, KindArg heuristic, CostsArg costs, ContextArg ctx, StateArg start, IntArg batch_in, bool single_bucket,
           bool reopen, bool witness_pruning, bool canonical_order, IntArg max_states, IntArg max_expanded, IntArg max_depth,
           FloatArg max_seconds, IntArg chunk_states, VariantArg variant) {
            const u32 batch = int_arg<u32>(batch_in, "batch", 1);
            return run_search(false, task, heuristic, costs, ctx, start, batch, single_bucket, reopen, witness_pruning,
                              canonical_order, max_states, max_expanded, max_depth, max_seconds, chunk_states, variant);
        },
        "task"_a, nb::kw_only(), "heuristic"_a = "max", MYMYR_DEVICE_SEARCH_ARGS,
        "A* on the device with batched expansion: every step expands up to `batch` open nodes of the lowest bucket "
        "(f, h; single_bucket=False: the whole lowest f layer), the heuristic of the new states in one batch. With "
        "an admissible heuristic, costs='auto' (the default, the task's objective) and non-negative additive costs the plan "
        "is optimal; at batch=1 it is mymyr.search.astar "
        "(same statistics and plan). Numeric tasks evaluate fluent costs and state metrics on the device and use a "
        "host double-priority heap, one parent per step, with CPU eager tie ordering; they do not capture graphs.");

    m.def(
        "gbfs",
        [](TaskArg task, KindArg heuristic, CostsArg costs, ContextArg ctx, StateArg start, IntArg batch_in, bool single_bucket,
           bool reopen, bool witness_pruning, bool canonical_order, IntArg max_states, IntArg max_expanded, IntArg max_depth,
           FloatArg max_seconds, IntArg chunk_states, VariantArg variant) {
            const u32 batch = int_arg<u32>(batch_in, "batch", 1);
            return run_search(true, task, heuristic, costs, ctx, start, batch, single_bucket, reopen, witness_pruning,
                              canonical_order, max_states, max_expanded, max_depth, max_seconds, chunk_states, variant);
        },
        "task"_a, nb::kw_only(), "heuristic"_a = "ff", MYMYR_DEVICE_SEARCH_ARGS,
        "Greedy best-first search on the device with batched expansion: every step expands the `batch` open nodes "
        "of the smallest (h, g); at batch=1 with 'max' or 'add' it is mymyr.search.gbfs. A batch expands many "
        "more states than the sequential search would. Numeric tasks use one parent per step with a host double-priority "
        "heap and device fluent/conditional cost and state-metric programs.");
#undef MYMYR_DEVICE_SEARCH_ARGS
}
}  // namespace mymyr::python
