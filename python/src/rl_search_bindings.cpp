// mymyr._core._rl_search: the host engine of mymyr.rl.BatchSearch over NumPy arrays that Python owns
// (mymyr/rl/_search.py).

#include "arrays.hpp"
#include "py_landmarks.hpp"
#include "py_pool.hpp"
#include "py_rows.hpp"
#include "py_table.hpp"
#include "py_task.hpp"

#include "mymyr/rl/batch_search.hpp"

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/variant.h>
#include <nanobind/stl/vector.h>

#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace mymyr::python
{
using namespace nb::literals;

namespace
{
namespace bs = rl::batch_search;
using PoolArg = Arg<PyPool>;
using ArrayOut = Arg<ann::Any>;
using GoalsArg = Arg<nb::typed<nb::tuple, ann::ArrayLike, ann::ArrayLike>>;
using HostArray = nb::ndarray<nb::c_contig, nb::device::cpu>;

struct PyBatchSearch
{
    std::unique_ptr<rl::HostBatchSearch> engine;
    SuiteRef table;
};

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
            case rl::DType::I32: return nb::dlpack::dtype_code::Int;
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

void init(PyBatchSearch& self, PyBatchArrays& arrays, nb::handle task_ids, nb::handle states, nb::handle goals)
{
    const rl::TaskSuite& suite = *self.engine->suite();
    const u32 n = arrays.a.searches;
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
        run([&] { self.engine->init(arrays.a, ids, {rows.data(), n, W, W + NN, NN}, given); });
        return;
    }
    const StateBatch in = import_table_states(states, suite);
    if (in.view.rows != n)
        throw nb::value_error(("mymyr: BatchSearch: states has " + std::to_string(in.view.rows) + " rows for " +
                               std::to_string(n) + " searches")
                                  .c_str());
    const TaskIds checked(task_ids, in, suite);
    run([&] { self.engine->init(arrays.a, ids, in.view, given); });
}
}  // namespace

void bind_rl_search(nb::module_& parent)
{
    nb::module_ m = parent.def_submodule("_rl_search", "The host engine of the searches of a batch (use mymyr.rl).");
    nb::class_<PyBatchArrays>(m, "BatchArrays", "The arrays of a set of searches (BatchSearch.arrays).");
    nb::class_<PyBatchSearch>(m, "BatchSearch", "The host engine of mymyr.rl.BatchSearch.")
        .def(
            "__init__",
            [](PyBatchSearch* self, SuiteArg table, const std::string& algorithm, const std::string& scores,
               u32 searches, u32 width, u32 max_states, u32 parents, u32 successors, u32 evaluations, double weight,
               bool reopen, IntArg max_expanded, IntArg max_depth, bool unit_costs, PoolArg pool)
            {
                rl::BatchSearchConfig c;
                c.algorithm = algorithm == "beam" ? bs::Algorithm::Beam
                              : algorithm == "gbfs" ? bs::Algorithm::Gbfs
                                                    : bs::Algorithm::Astar;
                c.scores = scores == "state" ? bs::Scores::State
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
                PyPool* p = pool_arg(pool);
                SuiteRef ref = suite_of(table);
                std::unique_ptr<rl::HostBatchSearch> engine;
                run([&]
                    { engine = std::make_unique<rl::HostBatchSearch>(ref.suite, c, p ? p->pool : nullptr); });
                new (self) PyBatchSearch{std::move(engine), std::move(ref)};
            },
            "table"_a, "algorithm"_a, "scores"_a, "searches"_a, "width"_a, "max_states"_a, "parents"_a, "successors"_a,
            "evaluations"_a, "weight"_a, "reopen"_a, "max_expanded"_a.none(), "max_depth"_a.none(), "unit_costs"_a,
            "pool"_a.none())
        .def(
            "layout",
            [](const PyBatchSearch& self)
            {
                std::vector<std::tuple<std::string, std::string, std::vector<i64>, std::string>> out;
                for (const rl::BatchSearchArray& s : self.engine->layout())
                    out.emplace_back(s.name, dtype_name(s.dtype), s.shape,
                                     s.scope == rl::BatchSearchArray::Scope::Search ? "search"
                                     : s.scope == rl::BatchSearchArray::Scope::Set  ? "set"
                                                                                    : "scratch");
                return out;
            },
            "(name, dtype, shape, scope) of every array; scope 'search' arrays have one row per search.")
        .def(
            "arrays",
            [](const PyBatchSearch& self, nb::dict arrays, u32 searches, u32 pad_instance)
            { return make_arrays(self, arrays, searches, pad_instance); },
            "arrays"_a, "searches"_a, "pad_instance"_a, nb::keep_alive<0, 2>())
        .def(
            "init",
            [](PyBatchSearch& self, PyBatchArrays& arrays, nb::handle task_ids, nb::handle states, GoalsArg goals)
            { init(self, arrays, task_ids, states, goals); },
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
               nb::handle index, nb::handle length, u32 steps)
            {
                const usize n = arrays.a.searches, L = self.engine->suite()->label_width();
                const HostArray nodes = host_array(node, "node", rl::DType::I32, n);
                HostArray s = host_array(schema, "schema", rl::DType::I32, n * steps);
                HostArray bind = host_array(binding, "binding", rl::DType::I32, n * steps * L);
                HostArray i = host_array(index, "index", rl::DType::I32, n * steps);
                HostArray len = host_array(length, "length", rl::DType::I32, n);
                run(
                    [&]
                    {
                        self.engine->paths(arrays.a, static_cast<const i32*>(nodes.data()), steps,
                                           static_cast<i32*>(s.data()), static_cast<i32*>(bind.data()),
                                           static_cast<i32*>(i.data()), static_cast<i32*>(len.data()));
                    });
            },
            "arrays"_a, "node"_a, "schema"_a, "binding"_a, "index"_a, "length"_a, "steps"_a)
        .def(
            "plan",
            [](PyBatchSearch& self, PyBatchArrays& arrays, u32 search)
            {
                if (search >= arrays.a.searches)
                    throw nb::index_error("mymyr: BatchSearch: no such search");
                std::vector<Action> plan;
                run([&] { plan = self.engine->plan(arrays.a, search); });
                const Owner owner = self.table.owner(static_cast<u32>(arrays.a.task_ids[search]));
                nb::typed<nb::list, PyAction> out{nb::list()};
                for (const Action& a : plan)
                    out.append(action_object(owner, a));
                return out;
            },
            "arrays"_a, "search"_a, "The plan to the goal node of a search ([] without one).");
}
}  // namespace mymyr::python
