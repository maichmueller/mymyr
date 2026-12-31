// mymyr.cuda: device A*, device GBFS, the device anytime search and device enforced hill-climbing (cuda/astar.hpp,
// cuda/gbfs.hpp, cuda/anytime.hpp, cuda/ehc.hpp): astar, gbfs, anytime_astar, ehc and their results,
// DeviceSearchResult, DeviceAnytimeResult and DeviceEhcResult. Registered by bind_cuda (cuda_bindings.cpp), which
// passes the lookup of a task's device context.

#include "py_cancel.hpp"
#include "py_task.hpp"

#include "mymyr/cuda/anytime.hpp"
#include "mymyr/cuda/astar.hpp"
#include "mymyr/cuda/ehc.hpp"
#include "mymyr/cuda/gbfs.hpp"
#include "mymyr/cuda/heuristics.hpp"
#include "mymyr/cuda/waits.hpp"

#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/variant.h>
#include <nanobind/stl/vector.h>

#include <limits>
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
struct DeviceHelpfulActions
{
};
struct DeviceEhcFallback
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
template<>
struct type_caster<mymyr::python::ann::DeviceHelpfulActions>
{
    static constexpr auto Name = const_name("typing.Literal['auto', 'off', 'only', 'first']");
};
template<>
struct type_caster<mymyr::python::ann::DeviceEhcFallback>
{
    static constexpr auto Name = const_name("typing.Literal['gbfs', 'none']");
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
using CancelArg = Arg<PyCancelToken>;
using StateArg = Arg<PyState>;
using WeightsArg = Arg<nb::typed<nb::sequence, double>>;
using HelpfulArg = Arg<ann::DeviceHelpfulActions>;
using FallbackArg = Arg<ann::DeviceEhcFallback>;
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

struct PyDeviceAnytimeResult : PyDeviceSearchResult
{
    std::vector<search::AnytimeSolution> solutions;
    std::vector<search::AnytimeIteration> iterations;
    bool optimal = false;
};

struct PyDeviceEhcResult : PyDeviceSearchResult
{
    search::EhcStatistics ehc;
    cuda::DeviceEhcStats device;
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

/// The arguments every device search takes.
struct SearchArgs
{
    nb::handle heuristic, costs, ctx, start;
    u32 batch = 0;
    bool single_bucket = true, reopen = true, witness_pruning = false, canonical_order = true;
    nb::handle max_states, max_expanded, max_depth, max_seconds, chunk_states, variant, cancel;
};

/// The device options of `a` for the task of `o`.
cuda::DeviceBestFirstOptions options_of(const Owner& o, const SearchArgs& a)
{
    cuda::DeviceBestFirstOptions opts;
    search::BestFirstOptions& so = opts.search;
    so.heuristic.kind = kind_of(a.heuristic, "heuristic");
    so.heuristic.costs = costs_of(a.costs);
    if (!a.start.is_none())
        so.start = task_state(o, a.start, "start");
    so.reopen = a.reopen;
    so.witness_pruning = a.witness_pruning;
    so.canonical_order = a.canonical_order;
    if (!a.max_states.is_none())
        so.control.budget.max_states = int_arg<u64>(a.max_states, "max_states");
    if (!a.max_expanded.is_none())
        so.control.budget.max_expanded = int_arg<u64>(a.max_expanded, "max_expanded");
    if (!a.max_depth.is_none())
        so.control.budget.max_depth = int_arg<u32>(a.max_depth, "max_depth");
    if (const auto s = opt_float_arg(a.max_seconds, "max_seconds", 0))
        so.control.budget.max_seconds = *s;
    if (!a.cancel.is_none())
        so.control.cancel = cancel_token(a.cancel);
    if (a.batch == 0)
        throw nb::value_error("mymyr: batch must be positive");
    opts.batch = a.batch;
    opts.single_bucket = a.single_bucket;
    if (!a.chunk_states.is_none())
    {
        opts.chunk_states = int_arg<u64>(a.chunk_states, "chunk_states");
        if (opts.chunk_states == 0)
            throw nb::value_error("mymyr: chunk_states must be positive");
    }
    opts.heuristic.variant = variant_of(a.variant);
    return opts;
}

double cost_bound_of(nb::handle v)
{
    return opt_float_arg(v, "cost_bound").value_or(std::numeric_limits<double>::infinity());
}

PyDeviceSearchResult run_search(bool greedy, TaskArg task, const SearchArgs& a, double weight, double cost_bound)
{
    const cuda::WaitScope scope(greedy ? "gbfs" : "astar", "the search's progress");
    const Owner o = owner_of(task);
    const TaskPtr& t = o.core->task;
    const cuda::ContextPtr c = g_lookup(*o.core, a.ctx, 0);
    cuda::DeviceBestFirstOptions opts = options_of(o, a);
    opts.search.weight = weight;
    opts.search.cost_bound = cost_bound;
    PyDeviceSearchResult x;
    x.o = o;
    {
        nb::gil_scoped_release release;
        x.r = greedy ? cuda::gbfs(c, t, opts) : cuda::astar(c, t, opts);
    }
    return x;
}

PyDeviceAnytimeResult run_anytime(TaskArg task, const SearchArgs& a, nb::handle weights, bool lazy, double cost_bound,
                                  nb::handle max_expanded_local)
{
    const cuda::WaitScope scope("anytime_astar", "the search's progress");
    const Owner o = owner_of(task);
    const TaskPtr& t = o.core->task;
    const cuda::ContextPtr c = g_lookup(*o.core, a.ctx, 0);
    cuda::DeviceAnytimeOptions opts;
    static_cast<cuda::DeviceBestFirstOptions&>(opts) = options_of(o, a);
    opts.search.cost_bound = cost_bound;
    opts.weights.clear();
    for (nb::handle w : nb::iter(weights))
        opts.weights.push_back(float_arg(w, "weights", 1.0));
    opts.lazy = lazy;
    opts.max_expanded_local = opt_int_arg<u64>(max_expanded_local, "max_expanded_local", 0).value_or(~u64{0});
    PyDeviceAnytimeResult x;
    x.o = o;
    {
        nb::gil_scoped_release release;
        cuda::DeviceAnytimeResult r = cuda::anytime_astar(c, t, opts);
        x.r.device = r.device;
        x.r.result = std::move(static_cast<search::BestFirstResult&>(r.result));
        x.solutions = std::move(r.result.solutions);
        x.iterations = std::move(r.result.iterations);
        x.optimal = r.result.optimal;
    }
    return x;
}

search::EhcOptions::Helpful helpful_of(nb::handle v)
{
    const std::string h = str_of(v, "helpful_actions");
    if (h == "auto")
        return search::EhcOptions::Helpful::Auto;
    if (h == "off")
        return search::EhcOptions::Helpful::Off;
    if (h == "only")
        return search::EhcOptions::Helpful::Only;
    if (h == "first")
        return search::EhcOptions::Helpful::First;
    throw nb::value_error("mymyr: helpful_actions must be 'auto', 'off', 'only' or 'first'");
}

search::EhcOptions::Fallback fallback_of(nb::handle v)
{
    const std::string f = str_of(v, "fallback");
    if (f == "gbfs")
        return search::EhcOptions::Fallback::Gbfs;
    if (f == "none")
        return search::EhcOptions::Fallback::None;
    throw nb::value_error("mymyr: fallback must be 'gbfs' or 'none'");
}

PyDeviceEhcResult run_ehc(TaskArg task, const SearchArgs& a, nb::handle helpful_actions, nb::handle fallback)
{
    const cuda::WaitScope scope("ehc", "the search's progress");
    const Owner o = owner_of(task);
    const TaskPtr& t = o.core->task;
    const cuda::ContextPtr c = g_lookup(*o.core, a.ctx, 0);
    const cuda::DeviceBestFirstOptions base = options_of(o, a);
    cuda::DeviceEhcOptions opts;
    search::EhcOptions& so = opts.search;
    so.control = base.search.control;
    so.heuristic = base.search.heuristic;
    so.start = base.search.start;
    so.witness_pruning = base.search.witness_pruning;
    so.canonical_order = base.search.canonical_order;
    so.helpful_actions = helpful_of(helpful_actions);
    so.fallback = fallback_of(fallback);
    opts.batch = base.batch;
    opts.heuristic = base.heuristic;
    PyDeviceEhcResult x;
    x.o = o;
    {
        nb::gil_scoped_release release;
        cuda::DeviceEhcResult r = cuda::ehc(c, t, opts);
        x.ehc = r.result.ehc;
        x.r.result = std::move(static_cast<search::BestFirstResult&>(r.result));
        x.r.device = r.device.fallback;
        x.device = r.device;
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
    d["wide_searches"] = s.wide_searches;
    d["table_slots"] = s.table_slots;
    d["device_bytes"] = s.device_bytes;
    d["host_ms"] = s.host_ms;
    d["heuristic_ms"] = s.heuristic_ms;
    return d;
}

StatsDict ehc_device_stats(const cuda::DeviceEhcStats& s)
{
    StatsDict d{nb::dict()};
    d["batches"] = s.batches;
    d["chunks"] = s.chunks;
    d["evaluated"] = s.evaluated;
    d["expanded"] = s.expanded;
    d["candidates"] = s.candidates;
    d["max_batch"] = s.max_batch;
    d["widenings"] = u64{s.widenings};
    d["rehashes"] = u64{s.rehashes};
    d["uploads"] = u64{s.uploads};
    d["table_slots"] = s.table_slots;
    d["device_bytes"] = s.device_bytes;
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
                     "searches with wide open-list keys, device bytes, host and heuristic times")
        .def("__repr__", [](const PyDeviceSearchResult& x) {
            const search::BestFirstResult& r = x.r.result;
            return "DeviceSearchResult(algorithm=" + r.algorithm + ", status=" + search::to_string(r.status) +
                   ", plan_length=" + std::to_string(r.plan.size()) + ", cost=" + std::to_string(r.cost) +
                   ", expanded=" + std::to_string(r.stats.expanded) + ", steps=" + std::to_string(x.r.device.steps) + ")";
        });

    nb::class_<PyDeviceAnytimeResult, PyDeviceSearchResult>(
        m, "DeviceAnytimeResult",
        "The result of mymyr.cuda.anytime_astar: what mymyr.search.AnytimeResult reports, and the device counters "
        "(summed over the iterations).")
        .def_prop_ro("solutions", [](const PyDeviceAnytimeResult& x) { return x.solutions; },
                     "The plans found, each cheaper than the one before (mymyr.search.AnytimeSolutions in the order "
                     "found; the last is the result's plan).")
        .def_prop_ro("iterations", [](const PyDeviceAnytimeResult& x) { return x.iterations; },
                     "The weighted A* iterations in the order run (mymyr.search.AnytimeIterations).")
        .def_prop_ro("optimal", [](const PyDeviceAnytimeResult& x) { return x.optimal; },
                     "Whether the plan is proven optimal: an iteration with reopening exhausted the states cheaper "
                     "than the plan, or one with weight 1 and an admissible heuristic found it.");

    nb::class_<PyDeviceEhcResult, PyDeviceSearchResult>(
        m, "DeviceEhcResult",
        "The result of mymyr.cuda.ehc: what mymyr.search.EhcResult reports, and the device counters of hill-climbing.")
        .def_prop_ro("ehc", [](const PyDeviceEhcResult& x) { return x.ehc; },
                     "The hill-climbing counters (mymyr.search.EhcStatistics).")
        .def_prop_ro("counters", [](const PyDeviceEhcResult& x) { return ehc_device_stats(x.device); },
                     "A dict of hill-climbing's device counters: batches of evaluated states, expansions launched "
                     "(chunks), states evaluated and expanded on the device (at least what the search counts: the "
                     "device works ahead), successors generated, the largest batch, widenings, rehashes, uploads, "
                     "table slots and device bytes. The fallback's work is in the result's stats and evaluations.")
        .def("__repr__", [](const PyDeviceEhcResult& x) {
            const search::BestFirstResult& r = x.r.result;
            return "DeviceEhcResult(status=" + std::string(search::to_string(r.status)) +
                   ", plan_length=" + std::to_string(r.plan.size()) + ", cost=" + std::to_string(r.cost) +
                   ", expanded=" + std::to_string(r.stats.expanded) +
                   ", lookaheads=" + std::to_string(x.ehc.lookaheads) +
                   ", fallback=" + (x.ehc.fallback ? "True" : "False") + ")";
        });

#define MYMYR_DEVICE_SEARCH_ARGS                                                                                       \
    "costs"_a = "auto", "ctx"_a = nb::none(), "start"_a = nb::none(), "batch"_a = 10000, "single_bucket"_a = true,     \
        "reopen"_a = true, "witness_pruning"_a = false, "canonical_order"_a = true, "max_states"_a = nb::none(),       \
        "max_expanded"_a = nb::none(), "max_depth"_a = nb::none(), "max_seconds"_a = nb::none(),                       \
        "chunk_states"_a = nb::none(), "variant"_a = "auto", "cancel"_a = nb::none()
#define MYMYR_DEVICE_SEARCH_PARAMS                                                                                     \
    CostsArg costs, ContextArg ctx, StateArg start, IntArg batch, bool single_bucket, bool reopen,                     \
        bool witness_pruning, bool canonical_order, IntArg max_states, IntArg max_expanded, IntArg max_depth,          \
        FloatArg max_seconds, IntArg chunk_states, VariantArg variant, CancelArg cancel
#define MYMYR_DEVICE_SEARCH_VALUES                                                                                     \
    SearchArgs                                                                                                         \
    {                                                                                                                  \
        heuristic, costs, ctx, start, int_arg<u32>(batch, "batch", 1), single_bucket, reopen, witness_pruning,         \
            canonical_order, max_states, max_expanded, max_depth, max_seconds, chunk_states, variant, cancel           \
    }

    m.def(
        "astar",
        [](TaskArg task, KindArg heuristic, FloatArg weight, FloatArg cost_bound, MYMYR_DEVICE_SEARCH_PARAMS) {
            return run_search(false, task, MYMYR_DEVICE_SEARCH_VALUES, float_arg(weight, "weight", 1.0),
                              cost_bound_of(cost_bound));
        },
        "task"_a, nb::kw_only(), "heuristic"_a = "max", "weight"_a = 1.0, "cost_bound"_a = nb::none(),
        MYMYR_DEVICE_SEARCH_ARGS,
        "A* on the device with batched expansion: every step expands up to `batch` open nodes of the lowest bucket "
        "(f, h; single_bucket=False: the whole lowest f layer), the heuristic of the new states in one batch. With "
        "an admissible heuristic, costs='auto' (the default, the task's objective) and non-negative additive costs "
        "the plan is optimal; at batch=1 it is mymyr.search.astar "
        "(same statistics and plan). Numeric tasks evaluate fluent costs and state metrics on the device and use a "
        "host double-priority heap, one parent per step, with CPU eager tie ordering; they do not capture graphs.\n\n"
        "weight: weighted A*, f = g + weight * h (finite, >= 1), in mymyr.search.astar's order; with reopen=True "
        "and an admissible heuristic the plan costs at most weight times the optimum, with every batch.\n\n"
        "cost_bound: plans cost less than it; states with g >= cost_bound, and with an admissible heuristic those "
        "with g + h >= cost_bound, are not opened, and the search ends EXHAUSTED when nothing is cheaper.\n\n"
        "cancel: a mymyr.search.CancelToken, checked between the steps of the search on the device; a cancelled search "
        "ends with Status.CANCELLED.");

    m.def(
        "gbfs",
        [](TaskArg task, KindArg heuristic, MYMYR_DEVICE_SEARCH_PARAMS) {
            return run_search(true, task, MYMYR_DEVICE_SEARCH_VALUES, 1.0, std::numeric_limits<double>::infinity());
        },
        "task"_a, nb::kw_only(), "heuristic"_a = "ff", MYMYR_DEVICE_SEARCH_ARGS,
        "Greedy best-first search on the device with batched expansion: every step expands the `batch` open nodes "
        "of the smallest (h, g); at batch=1 with 'max' or 'add' it is mymyr.search.gbfs. A batch expands many "
        "more states than the sequential search would. Numeric tasks use one parent per step with a host "
        "double-priority heap and device fluent/conditional cost and state-metric programs.");

    m.def(
        "anytime_astar",
        [](TaskArg task, WeightsArg weights, bool lazy, KindArg heuristic, FloatArg cost_bound,
           IntArg max_expanded_local, MYMYR_DEVICE_SEARCH_PARAMS) {
            return run_anytime(task, MYMYR_DEVICE_SEARCH_VALUES, weights, lazy, cost_bound_of(cost_bound),
                               max_expanded_local);
        },
        "task"_a, nb::kw_only(), "weights"_a = nb::make_tuple(5, 3, 2, 1), "lazy"_a = false, "heuristic"_a = "ff",
        "cost_bound"_a = nb::none(), "max_expanded_local"_a = nb::none(), MYMYR_DEVICE_SEARCH_ARGS,
        "Anytime search on the device: mymyr.search.anytime_astar's schedule over mymyr.cuda.astar. Iteration k runs "
        "weighted A* from the start state with the weight weights[min(k, len(weights) - 1)] and the cost bound of the "
        "best plan so far (before the first plan: cost_bound), so each plan it finds is cheaper than the one before. "
        "The heuristic and its grounding are built once and every iteration reuses the device memory of the ones "
        "before.\n\nmax_seconds, max_states and max_expanded bound the whole search, max_expanded_local the expansions "
        "of each iteration and max_depth the depth within each iteration. lazy=True is refused: the device evaluates "
        "eagerly. The other options are astar's.");

    m.def(
        "ehc",
        [](TaskArg task, KindArg heuristic, HelpfulArg helpful_actions, FallbackArg fallback, CostsArg costs,
           ContextArg ctx, StateArg start, IntArg batch, bool witness_pruning, bool canonical_order, IntArg max_states,
           IntArg max_expanded, IntArg max_depth, FloatArg max_seconds, VariantArg variant, CancelArg cancel) {
            const nb::object none = nb::none();
            const SearchArgs a{
                heuristic,  costs,           ctx,             start,      int_arg<u32>(batch, "batch", 1), true,
                true,       witness_pruning, canonical_order, max_states, max_expanded,                    max_depth,
                max_seconds, none,           variant,         cancel};
            return run_ehc(task, a, helpful_actions, fallback);
        },
        "task"_a, nb::kw_only(), "heuristic"_a = "ff", "helpful_actions"_a = "auto", "fallback"_a = "gbfs",
        "costs"_a = "auto", "ctx"_a = nb::none(), "start"_a = nb::none(), "batch"_a = 1000, "witness_pruning"_a = false,
        "canonical_order"_a = true, "max_states"_a = nb::none(), "max_expanded"_a = nb::none(),
        "max_depth"_a = nb::none(), "max_seconds"_a = nb::none(), "variant"_a = "auto",
        "cancel"_a = nb::none(),
        "Enforced hill-climbing on the device: mymyr.search.ehc with its lookaheads expanded and evaluated in "
        "batches of up to `batch` states. The committed states, the plan, the counts in ehc, stats, evaluations and "
        "dead_ends are mymyr.search.ehc's whatever the batch (they count what the search did; counters say what the "
        "device did ahead). helpful_actions and fallback are mymyr.search.ehc's; 'ff' and 'set_additive' give "
        "preferred operators (the actions of the relaxed plan, ties broken as on the CPU). The fallback is "
        "mymyr.cuda.gbfs with the same batch and what is left of the budgets. The other options are astar's.");
#undef MYMYR_DEVICE_SEARCH_ARGS
#undef MYMYR_DEVICE_SEARCH_PARAMS
#undef MYMYR_DEVICE_SEARCH_VALUES
}
}  // namespace mymyr::python
