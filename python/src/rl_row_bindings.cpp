// mymyr._core._rl_rows: functions of state rows and of task ids on the host, for the public functions of
// mymyr/rl/_rows.py. States are State objects or host arrays of any framework; the outputs are in their framework.

#include "arrays.hpp"
#include "py_pool.hpp"
#include "py_datasets.hpp"
#include "py_row_heuristic.hpp"
#include "py_rows.hpp"
#include "py_table.hpp"
#include "py_task.hpp"

#include "mymyr/rl/row_goals.hpp"
#include "mymyr/rl/row_heuristic.hpp"
#include "mymyr/rl/step_costs.hpp"

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/variant.h>
#include <nanobind/stl/vector.h>

#include <algorithm>
#include <memory>
#include <string>

namespace mymyr::python
{
using namespace nb::literals;

namespace
{
DeviceSpaceHook g_device_space = nullptr;

/// The distances of one instance's space: None, a mymyr.datasets.StateSpace or a mymyr.cuda.DeviceStateSpace.
rl::DistanceSpacePtr distances_of(nb::handle space, usize instance)
{
    if (space.is_none())
        return nullptr;
    if (nb::isinstance<PyStateSpace>(space))
        return rl::distance_space(nb::cast<const PyStateSpace&>(space).space);
    if (g_device_space)
        if (rl::DistanceSpacePtr d = g_device_space(space))
            return d;
    throw nb::type_error(("mymyr: RowHeuristic: the space of instance " + std::to_string(instance) +
                          " must be a mymyr.datasets.StateSpace, a mymyr.cuda.DeviceStateSpace or None")
                             .c_str());
}
using PoolArg = Arg<PyPool>;
using ArrayOut = Arg<ann::Any>;
using GoalsArg = Arg<nb::typed<nb::tuple, ann::ArrayLike, ann::ArrayLike>>;

/// The masks (goal_pos, goal_neg) of a call; None: the instances' goals.
struct Goals
{
    StateBatch pos, neg;
    rl::RowGoalMasks masks;
    bool given = false;

    explicit Goals(nb::handle goals)
    {
        if (goals.is_none())
            return;
        if (!nb::isinstance<nb::sequence>(goals) || nb::isinstance<nb::str>(goals) || nb::len(goals) != 2)
            throw nb::value_error("mymyr: goals must be a pair (goal_pos, goal_neg) of masks over the fluent atoms");
        pos = import_states(nb::borrow(goals)[0], 0);
        neg = import_states(nb::borrow(goals)[1], 0);
        masks = {pos.view, neg.view};
        given = true;
    }
    [[nodiscard]] const rl::RowGoalMasks* ptr() const noexcept { return given ? &masks : nullptr; }
};

enum class What
{
    Holds,
    Count,
    Status
};

ArrayOut row_goals(What what, const char* name, nb::handle table, nb::handle states, nb::handle task_ids,
                   nb::handle goals_in, nb::handle pool)
{
    const SuiteRef ref = suite_of(table);
    const StateBatch in = import_table_states(states, *ref.suite);
    const TaskIds ids(task_ids, in, *ref.suite, what == What::Status ? TaskIdRange::Any : TaskIdRange::Padded);
    const Goals goals(goals_in);
    PyPool* p = pool_arg(pool);
    const u64 N = in.view.rows;
    auto block = Block::make(std::max<u64>(N, 1) * (what == What::Count ? sizeof(i32) : 1));
    rl::RowGoalOutputs out;
    if (what == What::Count)
        out.count = reinterpret_cast<i32*>(block->data());
    else
        (what == What::Holds ? out.holds : out.status) = reinterpret_cast<u8*>(block->data());
    {
        nb::gil_scoped_release release;
        rl::row_goals(*ref.suite, in.view, ids.ptr, goals.ptr(), out,
                      what == What::Status ? rl::Invalid::Mark : rl::Invalid::Throw, p ? p->pool.get() : nullptr, name);
    }
    using rl::DType;
    const DType dtype = what == What::Holds ? DType::Bool : what == What::Count ? DType::I32 : DType::U8;
    return row_array(std::move(block), dtype, {static_cast<i64>(N)}, in);
}

using LabelArray = nb::ndarray<const i32, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using BindingArray = nb::ndarray<const i32, nb::ndim<2>, nb::c_contig, nb::device::cpu>;

/// rl.action_costs of host states: the actions [count] as int32 NumPy arrays; `first` is the length of the first axis
/// of the caller's array of schemas, which without parents has one entry per state.
ArrayOut action_costs(nb::handle table, nb::handle states, LabelArray schema, BindingArray binding,
                      nb::handle task_ids, std::optional<LabelArray> parent, u64 first)
{
    const SuiteRef ref = suite_of(table);
    const std::shared_ptr<const rl::StepCosts> priced = ref.step_costs();
    const StateBatch in = import_table_states(states, *ref.suite);
    const TaskIds ids(task_ids, in, *ref.suite, TaskIdRange::Any);
    const u64 N = in.view.rows, count = schema.shape(0);
    if (!ids.ptr && ref.suite->size() > 1 && N)
        throw nb::value_error(("mymyr: action_costs: a batch over " + std::to_string(ref.suite->size()) +
                               " instances needs task ids")
                                  .c_str());
    if (!parent && first != N)
        throw nb::value_error(("mymyr: action_costs: without parent=, the actions have one row per state, not " +
                               std::to_string(first) + " for " + std::to_string(N) + " states")
                                  .c_str());
    auto block = Block::make(std::max<u64>(count, 1) * sizeof(f32));
    {
        const rl::ActionLabels labels{parent ? parent->data() : nullptr, schema.data(), binding.data(), count,
                                      static_cast<u32>(binding.shape(1))};
        nb::gil_scoped_release release;
        priced->actions(in.view, ids.ptr, labels, reinterpret_cast<f32*>(block->data()), rl::Invalid::Throw);
    }
    return row_array(std::move(block), rl::DType::F32, {static_cast<i64>(count)}, in);
}

/// The arrays of the instances that instance_rows reads (mymyr/rl/_rows.py names them).
enum class InstanceArray : u32
{
    InitialStates,
    GoalPos,
    GoalNeg,
    Objects,
    Domains,
    NumericSlots,
    Words
};

/// Row i: the array `what` of instance task_ids[i]; a row with id -1 holds the marker. Without ids that of instance i,
/// read-only.
nb::object instance_rows(const rl::TaskSuite& s, InstanceArray what, nb::handle task_ids, Framework fw)
{
    const bool goal = what == InstanceArray::GoalPos || what == InstanceArray::GoalNeg;
    if (goal)
        check_goal_masks(s);
    std::vector<i32> copy;
    std::shared_ptr<void> keep;
    const i32* ids = nullptr;
    u64 n = s.size();
    if (!task_ids.is_none())
    {
        n = nb::len(task_ids);
        ids = import_task_ids(task_ids, n, s.size(), copy, keep, "task_ids", s.noun(), TaskIdRange::Padded);
        for (u64 i = 0; i < n; ++i)  // an int32 array is read in place, unchecked
            if (ids[i] < -1 || ids[i] >= static_cast<i64>(s.size()))
                throw nb::value_error(("mymyr: task id " + std::to_string(ids[i]) + " of row " + std::to_string(i) +
                                       " is outside the " + s.noun() + "'s " + std::to_string(s.size()) +
                                       " instances (-1 names a padding row)")
                                          .c_str());
    }
    const auto id = [&](u64 i) { return ids ? ids[i] : static_cast<i32>(i); };
    const u32 W = s.words(), NN = s.numeric_words();
    if (goal || what == InstanceArray::InitialStates)
    {
        const u64 width = goal ? W : u64{W} + NN;
        auto block = Block::make(std::max<u64>(n * width, 1) * sizeof(u64));
        auto* out = reinterpret_cast<u64*>(block->data());
        {
            nb::gil_scoped_release release;
            for (u64 i = 0; i < n; ++i)
            {
                u64* row = out + i * width;
                if (id(i) < 0)
                    std::fill_n(row, width, u64{0});
                else if (!goal)
                    s.initial_row(static_cast<u32>(id(i)), row, W, NN);
                else
                {
                    const auto& instance = s.instance(static_cast<u32>(id(i)));
                    const std::vector<u64>& mask =
                        what == InstanceArray::GoalPos ? instance.goal_pos : instance.goal_neg;
                    const u64 own = std::min<u64>(mask.size(), W);
                    std::copy_n(mask.data(), own, row);
                    std::fill(row + own, row + W, u64{0});
                }
            }
        }
        ArraySpec a{block, out, rl::DType::U64, {static_cast<i64>(n), static_cast<i64>(width)}, {}, !ids, true};
        return export_array(std::move(a), fw, default_words(fw));
    }
    auto block = Block::make(std::max<u64>(n, 1) * sizeof(i32));
    auto* out = reinterpret_cast<i32*>(block->data());
    for (u64 i = 0; i < n; ++i)
    {
        if (id(i) < 0)
        {
            out[i] = what == InstanceArray::Domains ? -1 : 0;
            continue;
        }
        const u32 g = static_cast<u32>(id(i));
        const Task& task = *s.task(g);
        out[i] = static_cast<i32>(what == InstanceArray::Objects        ? task.num_objects()
                                  : what == InstanceArray::Domains      ? s.ref(g).domain
                                  : what == InstanceArray::NumericSlots ? task.numeric_slots()
                                                                        : task.words());
    }
    ArraySpec a{block, out, rl::DType::I32, {static_cast<i64>(n)}, {}, !ids, false};
    return export_array(std::move(a), fw, default_words(fw));
}

heuristics::Costs parse_row_costs(const std::string& s)
{
    if (s == "auto")
        return heuristics::Costs::Auto;
    if (s == "unit")
        return heuristics::Costs::Unit;
    if (s == "real")
        return heuristics::Costs::Real;
    throw nb::value_error("mymyr: RowHeuristic: costs must be 'auto', 'unit' or 'real'");
}

/// (value, status) of host rows.
std::tuple<ArrayOut, ArrayOut> row_heuristic(const PyRowHeuristic& self, nb::handle states, nb::handle task_ids,
                                             nb::handle goals_in, bool mark)
{
    const rl::RowHeuristic& h = *self.h;
    const StateBatch in = import_table_states(states, *h.suite());
    const TaskIds ids(task_ids, in, *h.suite(), mark ? TaskIdRange::Any : TaskIdRange::Padded);
    const Goals goals(goals_in);
    const u64 N = in.view.rows;
    auto values = Block::make(std::max<u64>(N, 1) * sizeof(f32));
    auto status = Block::make(std::max<u64>(N, 1));
    {
        nb::gil_scoped_release release;
        h.evaluate(in.view, ids.ptr, goals.ptr(), reinterpret_cast<f32*>(values->data()),
                   reinterpret_cast<u8*>(status->data()), mark ? rl::Invalid::Mark : rl::Invalid::Throw,
                   "RowHeuristic");
    }
    return {row_array(std::move(values), rl::DType::F32, {static_cast<i64>(N)}, in),
            row_array(std::move(status), rl::DType::U8, {static_cast<i64>(N)}, in)};
}

/// The shapes of the rows of a source.
struct RowInfo
{
    u32 instances, words, numeric_words, numeric_slots;
    bool f64;
};
}  // namespace

void set_device_space_hook(DeviceSpaceHook hook) noexcept { g_device_space = hook; }

void bind_rl_rows(nb::module_& parent)
{
    nb::module_ m = parent.def_submodule("_rl_rows", "Functions of state rows on the host (use mymyr.rl).");
    m.def(
        "is_goal",
        [](SuiteArg table, StatesLike states, TaskIdsArg task_ids, GoalsArg goals, PoolArg pool)
        { return row_goals(What::Holds, "is_goal", table, states, task_ids, goals, pool); },
        "table"_a, "states"_a, "task_ids"_a.none() = nb::none(), "goals"_a.none() = nb::none(),
        "pool"_a.none() = nb::none(), "mymyr.rl.is_goal of host rows.");
    m.def(
        "num_unsatisfied_goals",
        [](SuiteArg table, StatesLike states, TaskIdsArg task_ids, GoalsArg goals, PoolArg pool)
        { return row_goals(What::Count, "num_unsatisfied_goals", table, states, task_ids, goals, pool); },
        "table"_a, "states"_a, "task_ids"_a.none() = nb::none(), "goals"_a.none() = nb::none(),
        "pool"_a.none() = nb::none(), "mymyr.rl.num_unsatisfied_goals of host rows.");
    m.def(
        "row_status",
        [](SuiteArg table, StatesLike states, TaskIdsArg task_ids, GoalsArg goals)
        { return row_goals(What::Status, "row_status", table, states, task_ids, goals, nb::none()); },
        "table"_a, "states"_a, "task_ids"_a.none() = nb::none(), "goals"_a.none() = nb::none(),
        "mymyr.rl.row_status of host rows.");
    m.def("action_costs", &action_costs, "table"_a, "states"_a, "schema"_a, "binding"_a, "task_ids"_a = nb::none(),
          "parent"_a = nb::none(), "first"_a = 0, "The costs of actions of host states (see mymyr.rl.action_costs).");
    m.def(
        "numeric_values",
        [](SuiteArg table, StatesLike states, TaskIdsArg task_ids)
        {
            const SuiteRef ref = suite_of(table);
            const StateBatch in = import_table_states(states, *ref.suite);
            const TaskIds ids(task_ids, in, *ref.suite, TaskIdRange::Padded);
            const u32 S = rl::max_numeric_slots(*ref.suite);
            const u64 N = in.view.rows;
            auto block = Block::make(std::max<u64>(N * S, 1) * sizeof(f64));
            {
                nb::gil_scoped_release release;
                rl::numeric_values(*ref.suite, in.view, ids.ptr, reinterpret_cast<f64*>(block->data()), S);
            }
            return row_array(std::move(block), rl::DType::F64, {static_cast<i64>(N), static_cast<i64>(S)}, in);
        },
        "table"_a, "states"_a, "task_ids"_a.none() = nb::none(), "mymyr.rl.numeric_values of host rows.");
    m.def(
        "instance_rows",
        [](SuiteArg table, u32 what, TaskIdsArg task_ids, FrameworkArg framework)
        {
            if (what > static_cast<u32>(InstanceArray::Words))
                throw nb::value_error("mymyr: instance_rows: no such array of the instances");
            return ArrayOut(instance_rows(*suite_of(table).suite, static_cast<InstanceArray>(what), task_ids,
                                          parse_framework(framework, nb::none())));
        },
        "table"_a, "what"_a, "task_ids"_a.none() = nb::none(), "framework"_a.none() = nb::none(),
        "The array `what` of instance task_ids[i] as row i (None: of every instance): 0 initial states, 1 and 2 the "
        "positive and negative goal masks, 3 object counts, 4 domains, 5 numeric slots, 6 atom words. Rows with id -1 "
        "hold 0 (-1 for a domain).");
    nb::class_<PyRowHeuristic>(m, "RowHeuristic",
                               "The delete-relaxation heuristic of rows over a table or suite (mymyr.rl.RowHeuristic).")
        .def(
            "__init__",
            [](PyRowHeuristic* self, SuiteArg table_obj, const std::string& kind, const std::string& costs,
               IntArg max_operators, IntArg max_bindings, IntArg max_scratch_bytes, nb::handle pool)
            {
                rl::RowHeuristicOptions o;
                try
                {
                    o.kind = heuristics::parse_kind(kind);
                }
                catch (const std::invalid_argument& e)
                {
                    throw nb::value_error(e.what());
                }
                o.costs = parse_row_costs(costs);
                if (!max_operators.is_none())
                    o.budget.max_operators = int_arg<u64>(max_operators, "max_operators", 1);
                if (!max_bindings.is_none())
                    o.budget.max_bindings = int_arg<u64>(max_bindings, "max_bindings", 1);
                if (!max_scratch_bytes.is_none())
                    o.max_scratch_bytes = int_arg<u64>(max_scratch_bytes, "max_scratch_bytes", 0);
                PyPool* p = pool_arg(pool);
                const SuiteRef ref = suite_of(table_obj);
                std::shared_ptr<const rl::RowHeuristic> made;
                try
                {
                    nb::gil_scoped_release release;
                    made = rl::RowHeuristic::create(ref.suite, o, p ? p->pool : nullptr);
                }
                catch (const std::invalid_argument& e)
                {
                    throw nb::value_error(e.what());
                }
                new (self) PyRowHeuristic{std::move(made), nb::borrow(pool), nb::borrow(table_obj)};
            },
            "table"_a, "kind"_a = "ff", nb::kw_only(), "costs"_a = "auto", "max_operators"_a.none() = nb::none(),
            "max_bindings"_a.none() = nb::none(), "max_scratch_bytes"_a.none() = nb::none(),
            "pool"_a.none() = nb::none())
        .def_static(
            "perfect",
            [](SuiteArg table_obj, nb::handle spaces, const std::string& costs, PoolArg pool)
            {
                const heuristics::Costs c = parse_row_costs(costs);
                PyPool* p = pool_arg(pool);
                const SuiteRef ref = suite_of(table_obj);
                const datasets::KnowledgeBasePtr kb = knowledge_base_of(spaces);
                std::vector<rl::DistanceSpacePtr> each;
                if (!kb)
                {
                    if (!nb::isinstance<nb::sequence>(spaces) || nb::isinstance<nb::str>(spaces))
                        throw nb::type_error("mymyr: RowHeuristic: spaces must be a KnowledgeBase, a state space, or a "
                                             "sequence of one state space (or None) per instance");
                    for (nb::handle space : nb::borrow<nb::sequence>(spaces))
                        each.push_back(distances_of(space, each.size()));
                }
                std::shared_ptr<const rl::RowHeuristic> made;
                try
                {
                    nb::gil_scoped_release release;
                    made = kb ? rl::RowHeuristic::perfect(ref.suite, *kb, c, p ? p->pool : nullptr)
                              : rl::RowHeuristic::perfect(ref.suite, std::move(each), c, p ? p->pool : nullptr);
                }
                catch (const std::invalid_argument& e)
                {
                    throw nb::value_error(e.what());
                }
                return PyRowHeuristic{std::move(made), nb::borrow(pool), nb::borrow(table_obj)};
            },
            "table"_a, "spaces"_a, nb::kw_only(), "costs"_a = "auto", "pool"_a.none() = nb::none(),
            "The perfect heuristic of rows (mymyr.rl.RowHeuristic.perfect).")
        .def(
            "__call__",
            [](const PyRowHeuristic& self, StatesLike states, TaskIdsArg task_ids, GoalsArg goals, bool mark)
            { return row_heuristic(self, states, task_ids, goals, mark); },
            "states"_a, "task_ids"_a.none() = nb::none(), "goals"_a.none() = nb::none(), "mark"_a = false)
        .def_prop_ro("table", [](const PyRowHeuristic& s) { return s.table; })
        .def_prop_ro("kind", [](const PyRowHeuristic& s) { return std::string(heuristics::to_string(s.h->options().kind)); })
        .def_prop_ro("instances", [](const PyRowHeuristic& s) { return s.h->suite()->size(); })
        .def_prop_ro("propositions", [](const PyRowHeuristic& s) { return s.h->counters().propositions; })
        .def_prop_ro("operators", [](const PyRowHeuristic& s) { return s.h->counters().operators; })
        .def_prop_ro("ground_actions", [](const PyRowHeuristic& s) { return s.h->counters().ground_actions; })
        .def_prop_ro("grounding_seconds", [](const PyRowHeuristic& s) { return s.h->counters().grounding_seconds; })
        .def_prop_ro("launch_classes",
                     [](const PyRowHeuristic& s)
                     {
                         std::lock_guard lock(s.devices->mutex);
                         return s.devices->launch_classes;
                     })
        .def_prop_ro("device_bytes",
                     [](const PyRowHeuristic& s)
                     {
                         std::lock_guard lock(s.devices->mutex);
                         return s.devices->device_bytes;
                     })
        .def_prop_ro("scale", [](const PyRowHeuristic& s) { return s.h->scale(0); });
    nb::class_<RowInfo>(m, "RowInfo", "The shapes of the rows of a table, a suite or a task (row_info).")
        .def_ro("instances", &RowInfo::instances, "The number of instances.")
        .def_ro("words", &RowInfo::words, "The atom words of the widest instance.")
        .def_ro("numeric_words", &RowInfo::numeric_words, "The numeric words after a row's atom words.")
        .def_ro("numeric_slots", &RowInfo::numeric_slots, "The most numeric slots of any instance.")
        .def_ro("f64", &RowInfo::f64, "Whether numeric words hold one float64 each, not two int32.");
    m.def(
        "row_info",
        [](SuiteArg table)
        {
            const rl::TaskSuitePtr s = suite_of(table).suite;
            RowInfo info{s->size(), s->words(), s->numeric_words(), rl::max_numeric_slots(*s), false};
            for (u32 g = 0; g < info.instances && info.numeric_slots; ++g)
                if (s->task(g)->numeric_slots())
                {
                    info.f64 = s->task(g)->numeric_storage() == NumericStorage::F64;
                    break;
                }
            return info;
        },
        "table"_a, "The shapes of the rows of `table`.");
}
}  // namespace mymyr::python
