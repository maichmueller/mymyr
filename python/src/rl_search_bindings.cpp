// mymyr._core._rl_search: the engines of mymyr.rl.BatchSearch over arrays that Python owns: NumPy arrays
// (mymyr/rl/_search.py) and, in a CUDA build, torch tensors on a device (mymyr/rl/torch/_search.py), whose pointers the
// device engine takes.

#include "arrays.hpp"
#include "py_landmarks.hpp"
#include "py_pool.hpp"
#include "py_rows.hpp"
#include "py_table.hpp"
#include "py_task.hpp"
#include "rl_search.hpp"

#include "mymyr/rl/batch_search.hpp"
#if defined(MYMYR_HAS_CUDA)
#include "cuda_stream.hpp"
#include "mymyr/cuda/batch_search.hpp"
#endif

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/variant.h>
#include <nanobind/stl/vector.h>

#include <algorithm>
#include <condition_variable>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace mymyr::python
{
using namespace nb::literals;
#if defined(MYMYR_HAS_CUDA)
cuda::ContextPtr process_context(int device);  // cuda_bindings.cpp
#endif

namespace
{
namespace bs = rl::batch_search;
using PoolArg = Arg<PyPool>;
using ArrayOut = Arg<ann::Any>;
using GoalsArg = Arg<nb::typed<nb::tuple, ann::ArrayLike, ann::ArrayLike>>;
using HostArray = nb::ndarray<nb::c_contig, nb::device::cpu>;

/// The pointers of the arrays of one set of searches, with what keeps them alive.
struct PyBatchArrays
{
    rl::BatchSearchArrays a;
    std::vector<HostArray> keep;
};

const char* dtype_name(rl::DType d)
{
    switch (d)
    {
        case rl::DType::U8: return "uint8";
        case rl::DType::I32: return "int32";
        case rl::DType::I64: return "int64";
        case rl::DType::U32: return "uint32";
        case rl::DType::U64: return "uint64";
        case rl::DType::F32: return "float32";
        case rl::DType::F64: return "float64";
        default: return "bool";
    }
}

/// `obj` as a writable C-contiguous host array of `dtype` with `size` elements (size 0: any).
HostArray host_array(nb::handle obj, const char* name, rl::DType dtype, usize size)
{
    HostArray arr;
    if (!nb::try_cast<HostArray>(obj, arr, false))
        throw nb::type_error((std::string("mymyr: BatchSearch: '") + name + "' must be a C-contiguous array").c_str());
    const nb::dlpack::dtype dt = arr.dtype();
    const auto code = [&]
    {
        switch (dtype)
        {
            case rl::DType::F32:
            case rl::DType::F64: return nb::dlpack::dtype_code::Float;
            case rl::DType::I32:
            case rl::DType::I64: return nb::dlpack::dtype_code::Int;
            default: return nb::dlpack::dtype_code::UInt;
        }
    }();
    if (dt.code != static_cast<uint8_t>(code) || dt.bits != 8 * rl::dtype_bytes(dtype) || dt.lanes != 1)
        throw nb::type_error(
            (std::string("mymyr: BatchSearch: '") + name + "' must have dtype " + dtype_name(dtype)).c_str());
    if (size && arr.size() != size)
        throw nb::value_error((std::string("mymyr: BatchSearch: '") + name + "' must have " + std::to_string(size) +
                               " elements")
                                  .c_str());
    return arr;
}

PyBatchArrays make_arrays(const PyBatchSearch& self, nb::dict arrays, u32 searches, u32 pad_instance)
{
    PyBatchArrays out;
    const u32 B = self.engine->config().searches;
    if (searches > B)
        throw nb::value_error("mymyr: BatchSearch: more searches than the engine holds");
    out.a.searches = searches;
    out.a.pad_instance = pad_instance;
    for (const rl::BatchSearchArray& s : self.engine->layout())
    {
        if (!arrays.contains(s.name))
            throw nb::value_error((std::string("mymyr: BatchSearch: there is no array '") + s.name + "'").c_str());
        usize size = 1;
        for (usize i = 0; i < s.shape.size(); ++i)
        {
            const bool sliced = i == 0 && s.scope == rl::BatchSearchArray::Scope::Search;
            size *= static_cast<usize>(sliced ? searches : s.shape[i]);
        }
        HostArray arr = host_array(arrays[s.name], s.name, s.dtype, size);
        rl::HostBatchSearch::assign(out.a, s.name, arr.data());
        out.keep.push_back(std::move(arr));
    }
    return out;
}

/// The engine's std::invalid_argument as ValueError, with the GIL released while it runs.
template<class F>
void run(F&& f)
{
    try
    {
        nb::gil_scoped_release release;
        f();
    }
    catch (const std::invalid_argument& e)
    {
        throw nb::value_error(e.what());
    }
}

/// Checks the host inputs of init for n searches and calls f(ids, starts, goals masks or null).
template<class F>
void with_starts(const rl::TaskSuite& suite, u32 n, nb::handle task_ids, nb::handle states, nb::handle goals, F&& f)
{
    const HostArray ids_array = host_array(task_ids, "task_ids", rl::DType::I32, n);
    const i32* ids = static_cast<const i32*>(ids_array.data());
    for (u32 b = 0; b < n; ++b)
        if (ids[b] < 0 || ids[b] >= static_cast<i64>(suite.size()))
            throw nb::value_error(("mymyr: BatchSearch: task id " + std::to_string(ids[b]) + " is outside the " +
                                   suite.noun() + "'s " + std::to_string(suite.size()) + " instances")
                                      .c_str());
    StateBatch pos, neg;
    rl::RowGoalMasks masks;
    if (!goals.is_none())
    {
        if (!nb::isinstance<nb::sequence>(goals) || nb::isinstance<nb::str>(goals) || nb::len(goals) != 2)
            throw nb::value_error(
                "mymyr: BatchSearch: goals must be a pair (goal_pos, goal_neg) of masks over the fluent atoms");
        pos = import_states(nb::borrow(goals)[0], 0);
        neg = import_states(nb::borrow(goals)[1], 0);
        masks = {pos.view, neg.view};
    }
    const rl::RowGoalMasks* given = goals.is_none() ? nullptr : &masks;
    if (states.is_none())
    {
        const u32 W = suite.words(), NN = suite.numeric_words();
        std::vector<u64> rows(usize{n} * (W + NN));
        for (u32 b = 0; b < n; ++b)
            suite.initial_row(static_cast<u32>(ids[b]), rows.data() + usize{b} * (W + NN), W, NN);
        f(ids, rl::StateBatchView{rows.data(), n, W, W + NN, NN}, given);
        return;
    }
    const StateBatch in = import_table_states(states, suite);
    if (in.view.rows != n)
        throw nb::value_error(("mymyr: BatchSearch: states has " + std::to_string(in.view.rows) + " rows for " +
                               std::to_string(n) + " searches")
                                  .c_str());
    const TaskIds checked(task_ids, in, suite);
    f(ids, in.view, given);
}

std::vector<std::tuple<std::string, std::string, std::vector<i64>, std::string>>
described(const std::vector<rl::BatchSearchArray>& layout)
{
    std::vector<std::tuple<std::string, std::string, std::vector<i64>, std::string>> out;
    for (const rl::BatchSearchArray& s : layout)
        out.emplace_back(s.name, dtype_name(s.dtype), s.shape,
                         s.scope == rl::BatchSearchArray::Scope::Search ? "search"
                         : s.scope == rl::BatchSearchArray::Scope::Set  ? "set"
                                                                        : "scratch");
    return out;
}

rl::BatchSearchConfig config_of(const std::string& algorithm, const std::string& scores, u32 searches, u32 width,
                                u32 max_states, u32 parents, u32 successors, u32 evaluations, double weight,
                                bool reopen, const IntArg& max_expanded, const IntArg& max_depth, bool unit_costs,
                                bool root_successors, bool stop_at_goal)
{
    rl::BatchSearchConfig c;
    c.algorithm = algorithm == "beam"   ? bs::Algorithm::Beam
                  : algorithm == "gbfs" ? bs::Algorithm::Gbfs
                  : algorithm == "iw"   ? bs::Algorithm::Iw
                                        : bs::Algorithm::Astar;
    c.scores = scores == "state"    ? bs::Scores::State
               : scores == "action" ? bs::Scores::Action
                                    : bs::Scores::Policy;
    c.searches = searches;
    c.width = width;
    c.max_states = max_states;
    c.parents = parents;
    c.successors = successors;
    c.evaluations = evaluations;
    c.weight = weight;
    c.reopen = reopen;
    if (!max_expanded.is_none())
        c.max_expanded = int_arg<u64>(max_expanded, "max_expanded", 0);
    if (!max_depth.is_none())
        c.max_depth = int_arg<u32>(max_depth, "max_depth", 0);
    c.unit_costs = unit_costs;
    c.root_successors = root_successors;
    c.stop_at_goal = stop_at_goal;
    return c;
}

rl::BatchSearchConfig tree_config(u32 searches, u32 max_edges, u32 successors, u32 simulations, u32 considered,
                                  double gamma, double step_reward, double goal_reward, double dead_end_reward,
                                  double cost_weight, double visit_offset, double value_scale, bool mask_revisits,
                                  const IntArg& max_depth)
{
    rl::BatchSearchConfig c;
    c.algorithm = bs::Algorithm::Tree;
    c.scores = bs::Scores::Policy;
    c.searches = searches;
    c.max_edges = max_edges;
    c.successors = successors;
    c.simulations = simulations;
    c.considered = considered;
    c.gamma = gamma;
    c.step_reward = step_reward;
    c.goal_reward = goal_reward;
    c.dead_end_reward = dead_end_reward;
    c.cost_weight = cost_weight;
    c.visit_offset = visit_offset;
    c.value_scale = value_scale;
    c.mask_revisits = mask_revisits;
    if (!max_depth.is_none())
        c.max_depth = int_arg<u32>(max_depth, "max_depth", 0);
    return c;
}

template<class Plan>
nb::typed<nb::list, PyAction> actions_of(const SuiteRef& table, u32 instance, const Plan& plan)
{
    const Owner owner = table.owner(instance);
    nb::typed<nb::list, PyAction> out{nb::list()};
    for (const Action& a : plan)
        out.append(action_object(owner, a));
    return out;
}

/// HostBatchSearch::finish_plan of the recorded actions [n] of a search (BatchSearch.paths).
nb::typed<nb::list, PyAction> planned(const rl::HostBatchSearch& engine, const SuiteRef& table, u32 instance,
                                      nb::handle start, double start_cost, nb::handle schema, nb::handle binding,
                                      nb::handle replaced)
{
    const rl::TaskSuite& suite = *engine.suite();
    if (instance >= suite.size())
        throw nb::index_error("mymyr: BatchSearch: no such instance");
    const usize L = suite.label_width();
    const HostArray row = host_array(start, "start", rl::DType::U64, suite.words() + suite.numeric_words());
    const HostArray schemas = host_array(schema, "schema", rl::DType::I32, 0);
    const usize n = schemas.size();
    const HostArray bindings = host_array(binding, "binding", rl::DType::I32, n * L);
    const HostArray others = host_array(replaced, "replaced", rl::DType::I32, n);
    const auto* k = static_cast<const i32*>(schemas.data());
    const auto* objects = static_cast<const ObjectId*>(bindings.data());
    const std::vector<u32>& arities = suite.table_of(instance).schema_arities();
    std::vector<Action> actions;
    actions.reserve(n);
    for (usize i = 0; i < n; ++i)
        actions.emplace_back(SchemaId{static_cast<u32>(k[i])},
                             std::vector<ObjectId>(objects + i * L, objects + i * L + arities[k[i]]));
    std::vector<Action> plan;
    run(
        [&]
        {
            const u64* first = static_cast<const u64*>(row.data());
            plan = engine.finish_plan(instance, first, start_cost, std::move(actions),
                                      std::span<const i32>(static_cast<const i32*>(others.data()), n));
        });
    return actions_of(table, instance, plan);
}

#if defined(MYMYR_HAS_CUDA)
struct PyDeviceSearch
{
    std::shared_ptr<cuda::DeviceBatchSearch> engine;
    SuiteRef table;
};

/// The device pointers of the arrays and the scratch of one set of searches (Python keeps the tensors).
struct PyDeviceArrays
{
    rl::BatchSearchArrays a;
    cuda::BatchSearchScratch d;
};

PyDeviceArrays device_arrays(const PyDeviceSearch& self, nb::dict pointers, u32 searches, u32 pad_instance)
{
    PyDeviceArrays out;
    if (searches > self.engine->host().config().searches)
        throw nb::value_error("mymyr: BatchSearch: more searches than the engine holds");
    out.a.searches = searches;
    out.a.pad_instance = pad_instance;
    auto pointer = [&](const char* name)
    {
        if (!pointers.contains(name))
            throw nb::value_error((std::string("mymyr: BatchSearch: there is no array '") + name + "'").c_str());
        return reinterpret_cast<void*>(nb::cast<std::uintptr_t>(pointers[name]));
    };
    for (const rl::BatchSearchArray& s : self.engine->host().layout())
        rl::HostBatchSearch::assign(out.a, s.name, pointer(s.name));
    for (const rl::BatchSearchArray& s : self.engine->scratch_layout())
        cuda::DeviceBatchSearch::assign_scratch(out.d, s.name, pointer(s.name));
    return out;
}

/// The engines that captured graphs held until their last launch: CUDA's callbacks may not call CUDA, so a thread of
/// its own lets go of them.
class Reclaimer
{
public:
    struct Item
    {
        std::shared_ptr<cuda::DeviceBatchSearch> engine;
        Item* next = nullptr;
    };

    static Reclaimer& get()
    {
        static auto* instance = new Reclaimer;  // (CUDA releases graphs after static destructors too)
        return *instance;
    }

    void release(Item* item) noexcept
    {
        {
            std::lock_guard lock(m_mutex);
            item->next = m_head;
            m_head = item;
        }
        m_ready.notify_one();
    }

private:
    Reclaimer()
    {
        std::thread(
            [this]
            {
                for (;;)
                {
                    Item* items = nullptr;
                    {
                        std::unique_lock lock(m_mutex);
                        m_ready.wait(lock, [this] { return m_head != nullptr; });
                        items = std::exchange(m_head, nullptr);
                    }
                    while (items)
                        delete std::exchange(items, items->next);
                }
            })
            .detach();
    }

    std::mutex m_mutex;
    std::condition_variable m_ready;
    Item* m_head = nullptr;
};

/// The graph that the stream captures keeps the engine until its last launch completes; false if it captures none.
bool retain_if_capturing(const PyDeviceSearch& self, std::intptr_t stream)
{
    cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
    cudaGraph_t graph = nullptr;
    const cuda::DeviceGuard guard(self.engine->context()->device());
    cuda::check(cudaStreamGetCaptureInfo(cuda_stream(stream), &status, nullptr, &graph), "cudaStreamGetCaptureInfo");
    if (status != cudaStreamCaptureStatusActive)
        return false;
    (void)Reclaimer::get();
    auto item = std::make_unique<Reclaimer::Item>();
    item->engine = self.engine;
    cudaUserObject_t object = nullptr;
    cuda::check(cudaUserObjectCreate(&object, item.get(),
                                     [](void* p) { Reclaimer::get().release(static_cast<Reclaimer::Item*>(p)); }, 1,
                                     cudaUserObjectNoDestructorSync),
                "cudaUserObjectCreate");
    (void)item.release();  // the user object owns it
    const cudaError_t retained = cudaGraphRetainUserObject(graph, object, 1, cudaGraphUserObjectMove);
    if (retained != cudaSuccess)
        (void)cudaUserObjectRelease(object);
    cuda::check(retained, "cudaGraphRetainUserObject");
    return true;
}

void retain(const PyDeviceSearch& self, std::intptr_t stream)
{
    if (!retain_if_capturing(self, stream))
        throw nb::value_error("mymyr: BatchSearch: the stream captures no graph");
}

template<class T>
T* at(std::uintptr_t pointer)
{
    return reinterpret_cast<T*>(pointer);
}

void bind_device(nb::module_& m)
{
    nb::class_<PyDeviceArrays>(m, "DeviceBatchArrays", "The device pointers of a set of searches.");
    nb::class_<PyDeviceSearch>(m, "DeviceBatchSearch",
                               "The device engine of mymyr.rl.torch.BatchSearch for one domain.")
        .def(
            "__init__",
            [](PyDeviceSearch* self, SuiteArg table, const std::string& algorithm, const std::string& scores,
               u32 searches, u32 width, u32 max_states, u32 parents, u32 successors, u32 evaluations, double weight,
               bool reopen, IntArg max_expanded, IntArg max_depth, bool unit_costs, bool root_successors,
               bool stop_at_goal, u32 domain, int device)
            {
                const rl::BatchSearchConfig c =
                    config_of(algorithm, scores, searches, width, max_states, parents, successors, evaluations, weight,
                              reopen, max_expanded, max_depth, unit_costs, root_successors, stop_at_goal);
                SuiteRef ref = suite_of(table);
                std::shared_ptr<cuda::DeviceBatchSearch> engine;
                run(
                    [&]
                    {
                        engine = std::make_shared<cuda::DeviceBatchSearch>(process_context(device), ref.suite,
                                                                           domain, c);
                    });
                new (self) PyDeviceSearch{std::move(engine), std::move(ref)};
            },
            "table"_a, "algorithm"_a, "scores"_a, "searches"_a, "width"_a, "max_states"_a, "parents"_a, "successors"_a,
            "evaluations"_a, "weight"_a, "reopen"_a, "max_expanded"_a.none(), "max_depth"_a.none(), "unit_costs"_a,
            "root_successors"_a, "stop_at_goal"_a, "domain"_a, "device"_a)
        .def_static(
            "tree",
            [](SuiteArg table, u32 searches, u32 max_edges, u32 successors, u32 simulations, u32 considered,
               double gamma, double step_reward, double goal_reward, double dead_end_reward, double cost_weight,
               double visit_offset, double value_scale, bool mask_revisits, IntArg max_depth, u32 domain, int device)
            {
                const rl::BatchSearchConfig c =
                    tree_config(searches, max_edges, successors, simulations, considered, gamma, step_reward,
                                goal_reward, dead_end_reward, cost_weight, visit_offset, value_scale, mask_revisits,
                                max_depth);
                SuiteRef ref = suite_of(table);
                std::shared_ptr<cuda::DeviceBatchSearch> engine;
                run(
                    [&]
                    {
                        engine = std::make_shared<cuda::DeviceBatchSearch>(process_context(device), ref.suite,
                                                                           domain, c);
                    });
                return PyDeviceSearch{std::move(engine), std::move(ref)};
            },
            "table"_a, "searches"_a, "max_edges"_a, "successors"_a, "simulations"_a, "considered"_a, "gamma"_a,
            "step_reward"_a, "goal_reward"_a, "dead_end_reward"_a, "cost_weight"_a, "visit_offset"_a, "value_scale"_a,
            "mask_revisits"_a, "max_depth"_a.none(), "domain"_a, "device"_a,
            "The device engine of mymyr.rl.torch.TreeSearch for one domain.")
        .def(
            "supply_tree",
            [](PyDeviceSearch& self, PyDeviceArrays& x, std::uintptr_t logits, std::uintptr_t values,
               u32 flat_exponent, std::uintptr_t overflow, std::intptr_t stream)
            {
                run([&]
                    { self.engine->supply_tree(x.a, x.d, at<const f32>(logits), at<const f32>(values), flat_exponent,
                                               at<const i64>(overflow), cuda_stream(stream)); });
            },
            "arrays"_a, "logits"_a, "values"_a, "flat_exponent"_a, "overflow"_a, "stream"_a)
        .def(
            "tree_result",
            [](PyDeviceSearch& self, PyDeviceArrays& x, std::uintptr_t begin, std::uintptr_t action,
               std::uintptr_t schema, std::uintptr_t binding, std::uintptr_t value, std::uintptr_t raw_value,
               std::uintptr_t policy, std::uintptr_t visits, std::uintptr_t q, u64 rows, std::intptr_t stream)
            {
                rl::TreeSearchOutputs out;
                out.begin = at<const i64>(begin);
                out.action = at<i32>(action);
                out.schema = at<i32>(schema);
                out.binding = at<i32>(binding);
                out.value = at<f32>(value);
                out.raw_value = at<f32>(raw_value);
                out.policy = at<f32>(policy);
                out.visits = at<i32>(visits);
                out.q = at<f32>(q);
                run([&] { self.engine->tree_result(x.a, x.d, out, rows, cuda_stream(stream)); });
            },
            "arrays"_a, "begin"_a, "action"_a, "schema"_a, "binding"_a, "value"_a, "raw_value"_a, "policy"_a,
            "visits"_a, "q"_a, "rows"_a, "stream"_a)
        .def("layout", [](const PyDeviceSearch& self) { return described(self.engine->host().layout()); })
        .def("scratch_layout", [](const PyDeviceSearch& self) { return described(self.engine->scratch_layout()); })
        .def("async_unsupported", [](const PyDeviceSearch& self, u64 rows)
             { return self.engine->async_unsupported(rows); }, "rows"_a)
        .def("chunk_rows", [](const PyDeviceSearch& self, u32 rows) { return self.engine->chunk_rows(rows); }, "rows"_a)
        .def(
            "arrays",
            [](const PyDeviceSearch& self, nb::dict pointers, u32 searches, u32 pad_instance)
            { return device_arrays(self, pointers, searches, pad_instance); },
            "pointers"_a, "searches"_a, "pad_instance"_a)
        .def(
            "init",
            [](PyDeviceSearch& self, PyDeviceArrays& x, nb::handle task_ids, nb::handle states, GoalsArg goals,
               std::intptr_t stream)
            {
                with_starts(*self.engine->host().suite(), x.a.searches, task_ids, states, goals,
                            [&](const i32* ids, rl::StateBatchView starts, const rl::RowGoalMasks* masks)
                            { run([&] { self.engine->init(x.a, x.d, ids, starts, masks, cuda_stream(stream)); }); });
            },
            "arrays"_a, "task_ids"_a, "states"_a.none(), "goals"_a.none(), "stream"_a)
        .def("start_unsupported",
             [](const PyDeviceSearch& self, bool goals) { return self.engine->start_unsupported(goals); }, "goals"_a,
             "IW: why start() cannot run (empty: it can).")
        .def(
            "start",
            [](PyDeviceSearch& self, PyDeviceArrays& x, std::uintptr_t task_ids, std::uintptr_t states, u32 words,
               std::uintptr_t goal_pos, std::uintptr_t goal_neg, u32 goal_words, std::intptr_t stream)
            {
                cuda::searchk::StartRows from;
                from.task_ids = at<const i32>(task_ids);
                from.states = at<const u64>(states);
                from.words = words;
                from.goal_pos = at<const u64>(goal_pos);
                from.goal_neg = at<const u64>(goal_neg);
                from.goal_words = goal_words;
                run([&] { self.engine->start(x.a, x.d, from, cuda_stream(stream)); });
                (void)retain_if_capturing(self, stream);
            },
            "arrays"_a, "task_ids"_a, "states"_a, "words"_a, "goal_pos"_a, "goal_neg"_a, "goal_words"_a, "stream"_a,
            "IW: starts the searches from device memory (0: the default) without a wait.")
        .def(
            "advance",
            [](PyDeviceSearch& self, PyDeviceArrays& x, bool goals, bool sync, std::intptr_t stream)
            {
                run(
                    [&]
                    {
                        if (sync)
                            self.engine->advance_sync(x.a, x.d, goals, cuda_stream(stream));
                        else
                            self.engine->advance(x.a, x.d, goals, cuda_stream(stream));
                    });
            },
            "arrays"_a, "goals"_a, "sync"_a, "stream"_a)
        .def(
            "supply",
            [](PyDeviceSearch& self, PyDeviceArrays& x, std::uintptr_t values, std::uintptr_t overflow,
               std::intptr_t stream)
            {
                run([&]
                    { self.engine->supply(x.a, x.d, at<const f32>(values), at<const i64>(overflow),
                                          cuda_stream(stream)); });
            },
            "arrays"_a, "values"_a, "overflow"_a, "stream"_a)
        .def(
            "paths",
            [](PyDeviceSearch& self, PyDeviceArrays& x, std::uintptr_t node, u32 steps, std::uintptr_t schema,
               std::uintptr_t binding, std::uintptr_t index, std::uintptr_t length, std::uintptr_t replaced,
               std::intptr_t stream)
            {
                run(
                    [&]
                    {
                        self.engine->paths(x.a, x.d, at<const i32>(node), steps, at<i32>(schema), at<i32>(binding),
                                           at<i32>(index), at<i32>(length), at<i32>(replaced), cuda_stream(stream));
                    });
            },
            "arrays"_a, "node"_a, "steps"_a, "schema"_a, "binding"_a, "index"_a, "length"_a, "replaced"_a,
            "stream"_a)
        .def(
            "plan",
            [](const PyDeviceSearch& self, u32 instance, nb::handle start, double start_cost, nb::handle schema,
               nb::handle binding, nb::handle replaced)
            {
                return planned(self.engine->host(), self.table, instance, start, start_cost, schema, binding,
                               replaced);
            },
            "instance"_a, "start"_a, "start_cost"_a, "schema"_a, "binding"_a, "replaced"_a)
        .def("retain", [](const PyDeviceSearch& self, std::intptr_t stream) { retain(self, stream); }, "stream"_a,
             "The graph that the stream captures keeps this engine.");
}
#endif
}  // namespace

void bind_rl_search(nb::module_& parent)
{
    nb::module_ m = parent.def_submodule("_rl_search", "The engines of the searches of a batch (use mymyr.rl).");
    nb::class_<PyBatchArrays>(m, "BatchArrays", "The arrays of a set of searches (BatchSearch.arrays).");
    nb::class_<PyBatchSearch>(m, "BatchSearch", "The host engine of mymyr.rl.BatchSearch.")
        .def(
            "__init__",
            [](PyBatchSearch* self, SuiteArg table, const std::string& algorithm, const std::string& scores,
               u32 searches, u32 width, u32 max_states, u32 parents, u32 successors, u32 evaluations, double weight,
               bool reopen, IntArg max_expanded, IntArg max_depth, bool unit_costs, bool root_successors,
               bool stop_at_goal, PoolArg pool)
            {
                const rl::BatchSearchConfig c =
                    config_of(algorithm, scores, searches, width, max_states, parents, successors, evaluations, weight,
                              reopen, max_expanded, max_depth, unit_costs, root_successors, stop_at_goal);
                PyPool* p = pool_arg(pool);
                SuiteRef ref = suite_of(table);
                std::shared_ptr<rl::HostBatchSearch> engine;
                run([&]
                    { engine = std::make_shared<rl::HostBatchSearch>(ref.suite, c, p ? p->pool : nullptr); });
                new (self) PyBatchSearch{std::move(engine), std::move(ref)};
            },
            "table"_a, "algorithm"_a, "scores"_a, "searches"_a, "width"_a, "max_states"_a, "parents"_a, "successors"_a,
            "evaluations"_a, "weight"_a, "reopen"_a, "max_expanded"_a.none(), "max_depth"_a.none(), "unit_costs"_a,
            "root_successors"_a, "stop_at_goal"_a, "pool"_a.none())
        .def_static(
            "tree",
            [](SuiteArg table, u32 searches, u32 max_edges, u32 successors, u32 simulations, u32 considered,
               double gamma, double step_reward, double goal_reward, double dead_end_reward, double cost_weight,
               double visit_offset, double value_scale, bool mask_revisits, IntArg max_depth, PoolArg pool)
            {
                const rl::BatchSearchConfig c =
                    tree_config(searches, max_edges, successors, simulations, considered, gamma, step_reward,
                                goal_reward, dead_end_reward, cost_weight, visit_offset, value_scale, mask_revisits,
                                max_depth);
                PyPool* p = pool_arg(pool);
                SuiteRef ref = suite_of(table);
                std::shared_ptr<rl::HostBatchSearch> engine;
                run([&]
                    { engine = std::make_shared<rl::HostBatchSearch>(ref.suite, c, p ? p->pool : nullptr); });
                return PyBatchSearch{std::move(engine), std::move(ref)};
            },
            "table"_a, "searches"_a, "max_edges"_a, "successors"_a, "simulations"_a, "considered"_a, "gamma"_a,
            "step_reward"_a, "goal_reward"_a, "dead_end_reward"_a, "cost_weight"_a, "visit_offset"_a, "value_scale"_a,
            "mask_revisits"_a, "max_depth"_a.none(), "pool"_a.none(), "The host engine of mymyr.rl.TreeSearch.")
        .def(
            "draws",
            [](const PyBatchSearch& self, PyBatchArrays& arrays, u64 seed, nb::handle env_ids, nb::handle draws,
               bool noise)
            {
                const usize n = arrays.a.searches;
                const HostArray e = host_array(env_ids, "env_ids", rl::DType::U64, n);
                const HostArray d = host_array(draws, "draws", rl::DType::U64, n);
                run(
                    [&]
                    {
                        self.engine->draws(arrays.a, seed, static_cast<const u64*>(e.data()),
                                           static_cast<const u64*>(d.data()), noise);
                    });
            },
            "arrays"_a, "seed"_a, "env_ids"_a, "draws"_a, "noise"_a)
        .def(
            "supply_tree",
            [](PyBatchSearch& self, PyBatchArrays& arrays, nb::handle logits, nb::handle values, u32 flat_exponent,
               bool overflow)
            {
                const rl::BatchSearchConfig& c = self.engine->config();
                const HostArray l = host_array(logits, "logits", rl::DType::F32, c.successors);
                const HostArray v = host_array(values, "value", rl::DType::F32, c.parents);
                run(
                    [&]
                    {
                        self.engine->supply_tree(arrays.a, static_cast<const f32*>(l.data()),
                                                 static_cast<const f32*>(v.data()), flat_exponent, overflow);
                    });
            },
            "arrays"_a, "logits"_a, "values"_a, "flat_exponent"_a, "overflow"_a)
        .def(
            "tree_result",
            [](PyBatchSearch& self, PyBatchArrays& arrays, nb::handle begin, nb::handle action, nb::handle schema,
               nb::handle binding, nb::handle value, nb::handle raw_value, nb::handle policy, nb::handle visits,
               nb::handle q)
            {
                const usize n = arrays.a.searches, L = self.engine->suite()->label_width();
                const HostArray at = host_array(begin, "begin", rl::DType::I64, n);
                HostArray act = host_array(action, "action", rl::DType::I32, n);
                HostArray sch = host_array(schema, "schema", rl::DType::I32, n);
                HostArray bind = host_array(binding, "binding", rl::DType::I32, n * L);
                HostArray val = host_array(value, "value", rl::DType::F32, n);
                HostArray raw = host_array(raw_value, "raw_value", rl::DType::F32, n);
                HostArray pol = host_array(policy, "policy", rl::DType::F32, 0);
                const usize M = pol.size();
                HostArray vis = host_array(visits, "visits", rl::DType::I32, M);
                HostArray qs = host_array(q, "q", rl::DType::F32, M);
                rl::TreeSearchOutputs out;
                out.begin = static_cast<const i64*>(at.data());
                out.action = static_cast<i32*>(act.data());
                out.schema = static_cast<i32*>(sch.data());
                out.binding = static_cast<i32*>(bind.data());
                out.value = static_cast<f32*>(val.data());
                out.raw_value = static_cast<f32*>(raw.data());
                out.policy = static_cast<f32*>(pol.data());
                out.visits = static_cast<i32*>(vis.data());
                out.q = static_cast<f32*>(qs.data());
                run([&] { self.engine->result(arrays.a, out); });
            },
            "arrays"_a, "begin"_a, "action"_a, "schema"_a, "binding"_a, "value"_a, "raw_value"_a, "policy"_a,
            "visits"_a, "q"_a)
        .def(
            "layout", [](const PyBatchSearch& self) { return described(self.engine->layout()); },
            "(name, dtype, shape, scope) of every array; scope 'search' arrays have one row per search.")
        .def(
            "arrays",
            [](const PyBatchSearch& self, nb::dict arrays, u32 searches, u32 pad_instance)
            { return make_arrays(self, arrays, searches, pad_instance); },
            "arrays"_a, "searches"_a, "pad_instance"_a, nb::keep_alive<0, 2>())
        .def(
            "init",
            [](PyBatchSearch& self, PyBatchArrays& arrays, nb::handle task_ids, nb::handle states, GoalsArg goals)
            {
                with_starts(*self.engine->suite(), arrays.a.searches, task_ids, states, goals,
                            [&](const i32* ids, rl::StateBatchView starts, const rl::RowGoalMasks* masks)
                            { run([&] { self.engine->init(arrays.a, ids, starts, masks); }); });
            },
            "arrays"_a, "task_ids"_a, "states"_a.none(), "goals"_a.none())
        .def(
            "advance",
            [](PyBatchSearch& self, PyBatchArrays& arrays) { run([&] { self.engine->advance(arrays.a); }); },
            "arrays"_a)
        .def(
            "supply",
            [](PyBatchSearch& self, PyBatchArrays& arrays, nb::handle values, bool overflow)
            {
                const rl::BatchSearchConfig& c = self.engine->config();
                const usize size = c.scores == bs::Scores::State ? c.evaluations : c.successors;
                const HostArray v = host_array(values, "values", rl::DType::F32, size);
                const auto* data = static_cast<const f32*>(v.data());
                run([&] { self.engine->supply(arrays.a, data, overflow); });
            },
            "arrays"_a, "values"_a, "overflow"_a)
        .def(
            "paths",
            [](PyBatchSearch& self, PyBatchArrays& arrays, nb::handle node, nb::handle schema, nb::handle binding,
               nb::handle index, nb::handle length, u32 steps, nb::handle replaced)
            {
                const usize n = arrays.a.searches, L = self.engine->suite()->label_width();
                const HostArray nodes = host_array(node, "node", rl::DType::I32, n);
                HostArray s = host_array(schema, "schema", rl::DType::I32, n * steps);
                HostArray bind = host_array(binding, "binding", rl::DType::I32, n * steps * L);
                HostArray i = host_array(index, "index", rl::DType::I32, n * steps);
                HostArray len = host_array(length, "length", rl::DType::I32, n);
                HostArray other;
                if (!replaced.is_none())
                    other = host_array(replaced, "replaced", rl::DType::I32, n * steps);
                i32* others = replaced.is_none() ? nullptr : static_cast<i32*>(other.data());
                run(
                    [&]
                    {
                        self.engine->paths(arrays.a, static_cast<const i32*>(nodes.data()), steps,
                                           static_cast<i32*>(s.data()), static_cast<i32*>(bind.data()),
                                           static_cast<i32*>(i.data()), static_cast<i32*>(len.data()), others);
                    });
            },
            "arrays"_a, "node"_a, "schema"_a, "binding"_a, "index"_a, "length"_a, "steps"_a,
            "replaced"_a.none() = nb::none())
        .def(
            "plan",
            [](PyBatchSearch& self, PyBatchArrays& arrays, u32 search)
            {
                if (search >= arrays.a.searches)
                    throw nb::index_error("mymyr: BatchSearch: no such search");
                std::vector<Action> plan;
                run([&] { plan = self.engine->plan(arrays.a, search); });
                return actions_of(self.table, static_cast<u32>(arrays.a.task_ids[search]), plan);
            },
            "arrays"_a, "search"_a, "The plan to the goal node of a search ([] without one).")
        .def(
            "finish_plan",
            [](const PyBatchSearch& self, u32 instance, nb::handle start, double start_cost, nb::handle schema,
               nb::handle binding, nb::handle replaced)
            {
                return planned(*self.engine, self.table, instance, start, start_cost, schema, binding, replaced);
            },
            "instance"_a, "start"_a, "start_cost"_a, "schema"_a, "binding"_a, "replaced"_a,
            "The plan from the recorded actions to a goal (paths) of a search from the row `start`.")
        .def(
            "start_rows",
            [](const PyBatchSearch& self, nb::handle task_ids, nb::handle states, GoalsArg goals, nb::handle rows)
            {
                const rl::TaskSuite& suite = *self.engine->suite();
                const HostArray ids_array = host_array(task_ids, "task_ids", rl::DType::I32, 0);
                const u32 n = static_cast<u32>(ids_array.size());
                const usize RW = suite.words() + suite.numeric_words();
                HostArray out = host_array(rows, "rows", rl::DType::U64, n * RW);
                with_starts(suite, n, task_ids, states, goals,
                            [&](const i32* ids, rl::StateBatchView starts, const rl::RowGoalMasks* masks)
                            {
                                run(
                                    [&]
                                    {
                                        const rl::BatchSearchStarts from =
                                            self.engine->starts(n, ids, starts, masks, 0);
                                        std::copy(from.rows.begin(), from.rows.end(), static_cast<u64*>(out.data()));
                                    });
                            });
            },
            "task_ids"_a, "states"_a.none(), "goals"_a.none(), "rows"_a,
            "Checks the inputs of init for len(task_ids) searches and writes their start rows to `rows`.");
    // the functions of rl/tree_search.hpp that every backend computes the same, for tests against other libraries
    m.def("tree_exp", &rl::tree_exp, "x"_a);
    m.def("tree_log", &rl::tree_log, "x"_a);
#if defined(MYMYR_HAS_CUDA)
    bind_device(m);
#endif
}
}  // namespace mymyr::python
