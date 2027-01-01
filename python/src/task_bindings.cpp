// mymyr.Task, TaskHandle, State, Action, Atom. See py_task.hpp for the object model.
//
// Hot-path rules for free-threaded Python:
//   - per-state calls (applicable_actions, successors, apply, is_goal) run on the calling thread's workspace of the
//     task and hold no lock; bulk calls release the thread state (nb::gil_scoped_release) while native code runs;
//   - objects created through a handle own a reference to the handle, not to the shared Task object, so threads that
//     each use task.local() never touch one reference count together.

#include "arrays.hpp"
#include "formalism_task.hpp"
#include "formalism_views.hpp"
#include "py_domain.hpp"
#include "py_formula.hpp"
#include "py_task.hpp"
#include "translate_bindings.hpp"
#include "py_pool.hpp"

#include "mymyr/core/bitset.hpp"
#include "mymyr/formalism/pddl_writer.hpp"
#include "mymyr/formalism/text_format.hpp"
#include "mymyr/rl/expand.hpp"
#include "mymyr/successor/bindings.hpp"
#include "mymyr/successor/successors.hpp"
#include "mymyr/task/workspace.hpp"

#include <nanobind/nanobind.h>
#include <nanobind/stl/filesystem.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/string_view.h>
#include <nanobind/stl/variant.h>
#include <nanobind/stl/vector.h>

#include <algorithm>
#include <atomic>
#include <cstring>
#include <memory>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>

namespace mymyr::python
{
using namespace nb::literals;

// ------------------------------------------------------------------------------------------------ core

PyTaskCore::PyTaskCore(TaskPtr t, std::shared_ptr<const formalism::TaskData> d, std::shared_ptr<const TaskSource> s)
    : task(std::move(t)), data(std::move(d)), source(std::move(s))
{
    label_width = rl::max_label_width(*task);
}

const NameIndex& PyTaskCore::names()
{
    m_names_once.call([this] {
        const formalism::TaskData& D = *data;
        for (u32 i = 0; i < D.objects.size(); ++i)
            m_names.objects.emplace(std::string(D.str(D.objects[i].name)), i);
        for (u32 i = 0; i < D.predicates.size(); ++i)
            m_names.predicates.emplace(std::string(D.str(D.predicates[i].name)), i);
        for (u32 i = 0, n = D.num_actions(); i < n; ++i)
            m_names.schemas.emplace(std::string(D.str(D.schemas[i].name)), i);
    });
    return m_names;
}

namespace
{
u64 slots_key(const Task& t) { return (static_cast<u64>(t.atoms().fluent_slots()) << 32) | t.atoms().derived_slots(); }
}  // namespace

std::shared_ptr<const rl::ArrayBundle> PyTaskCore::atom_metadata()
{
    std::lock_guard lock(m_mutex);
    const u64 key = slots_key(*task);
    if (!m_meta || m_meta_key != key)
    {
        m_meta = std::make_shared<const rl::ArrayBundle>(rl::atom_metadata(*task));
        m_meta_key = key;
    }
    return m_meta;
}

std::shared_ptr<const rl::ArrayBundle> PyTaskCore::device_arrays(u32 version)
{
    std::lock_guard lock(m_mutex);
    if (version != rl::k_device_arrays_version)
        return std::make_shared<const rl::ArrayBundle>(rl::device_arrays(*task, version));  // throws
    const u64 key = slots_key(*task);
    if (!m_device || m_device_key != key)
    {
        m_device = std::make_shared<const rl::ArrayBundle>(rl::device_arrays(*task, version));
        m_device_key = slots_key(*task);  // after the goal's atoms got their slots
    }
    return m_device;
}

std::shared_ptr<const rl::GoalMasks> PyTaskCore::goal_masks()
{
    std::lock_guard lock(m_mutex);
    if (!m_goal)
        m_goal = std::make_shared<const rl::GoalMasks>(rl::goal_masks(*task));  // slots never move: compute once
    return m_goal;
}

// ------------------------------------------------------------------------------------------------ owners

Owner owner_of(nb::handle h)
{
    if (nb::isinstance<PyTask>(h))
        return {nb::inst_ptr<PyTask>(h)->core.get(), nb::borrow(h)};
    if (nb::isinstance<PyHandle>(h))
        return {nb::inst_ptr<PyHandle>(h)->core.get(), nb::borrow(h)};
    if (nb::isinstance<PyState>(h))
    {
        const PyState* s = nb::inst_ptr<PyState>(h);
        return {s->core, s->owner};
    }
    if (nb::isinstance<PyAction>(h))
    {
        const PyAction* a = nb::inst_ptr<PyAction>(h);
        return {a->core, a->owner};
    }
    throw nb::type_error("mymyr: expected a Task, TaskHandle, State or Action");
}

Arg<PyTask> task_object(nb::handle owner)
{
    if (nb::isinstance<PyHandle>(owner))
        return nb::inst_ptr<PyHandle>(owner)->task;
    return nb::borrow(owner);
}

Arg<PyState> make_state(const Owner& o, State&& s)
{
    return nb::cast(PyState{std::move(s), o.obj, o.core}, nb::rv_policy::move);
}

Arg<PyAction> make_label(const Owner& o, u32 schema, const i32* binding, u32 arity)
{
    PyAction a;
    a.schema = schema;
    a.binding.assign(binding, binding + arity);
    a.owner = o.obj;
    a.core = o.core;
    return nb::cast(std::move(a), nb::rv_policy::move);
}

bool is_state(nb::handle h) { return nb::isinstance<PyState>(h); }
const PyState& state_of(nb::handle h) { return *nb::inst_ptr<PyState>(h); }

/// A copy of the task's data whose initial fluent atoms and numeric values are those of `s` (to write `s` as a
/// problem's initial state).
formalism::TaskData with_initial_state(const PyTaskCore& core, StateView s)
{
    const Task& T = *core.task;
    formalism::TaskData d = *core.data;
    d.fluent_init.clear();
    d.fluent_values.clear();
    const AtomIndex& A = T.atoms();
    for (const u32 b : A.slots_in_canonical_order(AtomKind::Fluent, s.w, s.nw))
    {
        const SlotId slot{b};
        const auto args = A.arguments(slot);
        const formalism::Range r{static_cast<u32>(d.object_ids.size()), static_cast<u32>(args.size())};
        for (const u32 x : args)
            d.object_ids.push_back(ObjectId{x});
        d.fluent_init.push_back({A.predicate(slot), r});
    }
    const plan::Numeric& N = T.numeric();
    for (u32 i = 0; i < N.slots; ++i)
    {
        const u32 b = N.slot_args_begin[i], e = N.slot_args_begin[i + 1];
        const formalism::Range r{static_cast<u32>(d.object_ids.size()), e - b};
        d.object_ids.insert(d.object_ids.end(), N.slot_args.begin() + b, N.slot_args.begin() + e);
        d.fluent_values.push_back({FunctionId{N.slot_function[i]}, r, T.numeric_value(s, i)});
    }
    return d;
}

/// The states of a batch for `task`. Numeric tasks: rows are [bits | slots]; arrays are [N, W + NN] (the last
/// task.numeric_words() columns are the numeric words), States are packed with their values.
StateBatch import_task_states(nb::handle obj, const Task& task)
{
    StateBatch b = import_rows(obj, task.words(), task.numeric_words());
    check_task_rows(b, task);
    return b;
}

namespace
{
std::string row_name(const StateBatch& b, u64 i)
{
    return b.single ? std::string("the state") : "state " + std::to_string(i);
}
}  // namespace

void check_task_rows(const StateBatch& b, const Task& task)
{
    for (u64 i = 0; i < b.owners.size(); ++i)
        if (b.owners[i] != task.uid())
            throw nb::value_error(("mymyr: " + row_name(b, i) + " belongs to another task").c_str());
    if (!b.owners.empty())
        return;  // States of this task: their rows are its rows
    if (!b.view.rows)
        return;
    if (!task.atoms().frozen())
        throw nb::value_error("mymyr: state rows for a task with lazy atom slots: its slots are numbered in the order "
                              "searches meet its atoms, so a row cannot be checked against them (pass States, or build "
                              "the task with atoms 'auto', 'reachable' or 'dense')");
    const u32 W = b.view.words;
    if (W < task.words())
        throw nb::value_error(("mymyr: rows of " + std::to_string(W) + " atom words; this task's states have " +
                               std::to_string(task.words()))
                                  .c_str());
    // words past the task's own are padding (a wider batch's): never read
    const u32 limit = task.atoms().fluent_slots();
    if (static_cast<u64>(task.words()) * 64 <= limit)
        return;
    for (u64 i = 0; i < b.view.rows; ++i)
    {
        const u64* w = b.view.row(i);
        const u64 bad = w[limit >> 6] & ~((u64{1} << (limit & 63)) - 1);
        if (bad)
            throw nb::value_error(("mymyr: " + row_name(b, i) +
                                   " sets atom slots this task does not have (a state of another task?)")
                                      .c_str());
    }
}

StateBatch import_rows(nb::handle obj, u32 words, u32 NN)
{
    if (NN == 0)
        return import_states(obj, words);
    const bool seq = nb::isinstance<nb::list>(obj) || nb::isinstance<nb::tuple>(obj);
    if (is_state(obj) || seq)
    {
        std::vector<const State*> states;
        if (seq)
            for (nb::handle item : nb::borrow<nb::sequence>(obj))
            {
                if (!is_state(item))
                    throw nb::type_error("mymyr: expected an array of state rows, a State, or a sequence of States");
                states.push_back(&state_of(item).s);
            }
        else
            states.push_back(&state_of(obj).s);
        u32 W = std::max<u32>(1, words);
        for (const State* s : states)
            W = std::max(W, s->size_words());
        StateBatch b;
        if (seq)
            for (nb::handle item : nb::borrow<nb::sequence>(obj))
            {
                b.owners.push_back(state_of(item).core->task->uid());
                b.owner_tasks.push_back(state_of(item).core->task);
            }
        else
        {
            b.owners.push_back(state_of(obj).core->task->uid());
            b.owner_tasks.push_back(state_of(obj).core->task);
        }
        b.packed = std::make_shared<std::vector<u64>>(states.size() * (W + NN), 0);
        for (usize i = 0; i < states.size(); ++i)
        {
            u64* row = b.packed->data() + i * (W + NN);
            std::copy(states[i]->words().begin(), states[i]->words().end(), row);
            if (states[i]->numeric_words() > NN)
                throw nb::value_error("mymyr: a state of another task (numeric words)");
            std::copy(states[i]->numeric().begin(), states[i]->numeric().end(), row + W);
        }
        b.view = {b.packed->data(), states.size(), W, W + NN, NN};
        b.single = !seq;
        b.enc = {64, false};
        return b;
    }
    StateBatch b = import_states(obj, 0);
    if (b.view.words <= NN)
        throw nb::value_error((std::string("mymyr: states of a numeric task are rows [W + NN]: the atom words, then the ") +
                              std::to_string(NN) + " numeric words")
                                  .c_str());
    b.view.words -= NN;
    b.view.numeric_words = NN;
    return b;
}

TaskOptions make_options(std::string_view atoms, std::string_view matching, IntArg fc_free_params,
                         std::string_view numeric_storage, FloatArg numeric_quantum, bool numeric_tolerant,
                         IntArg reachability_budget)
{
    TaskOptions o;
    if (atoms == "auto")
        o.atoms = TaskOptions::Atoms::Auto;
    else if (atoms == "reachable")
        o.atoms = TaskOptions::Atoms::Reachable;
    else if (atoms == "dense")
        o.atoms = TaskOptions::Atoms::Dense;
    else if (atoms == "lazy")
        o.atoms = TaskOptions::Atoms::Lazy;
    else
        throw nb::value_error("mymyr: atoms must be 'auto', 'reachable', 'dense' or 'lazy'");
    if (matching == "auto")
        o.matching = TaskOptions::Matching::Auto;
    else if (matching == "fixed")
        o.matching = TaskOptions::Matching::FixedOrder;
    else if (matching == "fc")
        o.matching = TaskOptions::Matching::ForwardChecking;
    else
        throw nb::value_error("mymyr: matching must be 'auto', 'fixed' or 'fc'");
    if (numeric_storage == "auto")
        o.numeric_storage = TaskOptions::NumericStorageMode::Auto;
    else if (numeric_storage == "f64")
        o.numeric_storage = TaskOptions::NumericStorageMode::F64;
    else if (numeric_storage == "i32")
        o.numeric_storage = TaskOptions::NumericStorageMode::I32;
    else
        throw nb::value_error("mymyr: numeric_storage must be 'auto', 'f64' or 'i32'");
    o.fc_auto_free_params = int_arg<u32>(fc_free_params, "fc_free_params");
    o.numeric_quantum = float_arg(numeric_quantum, "numeric_quantum", 0.0, std::numeric_limits<double>::max());
    o.numeric_tolerant = numeric_tolerant;
    o.reachability_budget = opt_int_arg<u64>(reachability_budget, "reachability_budget", 0).value_or(~u64{0});
    return o;
}

CorePtr build_core(std::shared_ptr<const formalism::TaskData> data, std::shared_ptr<const TaskSource> source,
                   const TaskOptions& options)
{
    TaskPtr task;
    {
        nb::gil_scoped_release release;  // compiling (and the reachability analysis) can take a while
        task = Task::create(formalism::TaskData(*data), options);
    }
    return std::make_shared<PyTaskCore>(std::move(task), std::move(data), std::move(source));
}

/// Parses "(name a b)" into tokens; ValueError for unbalanced parentheses.
std::vector<std::string> tokens(std::string_view s)
{
    std::vector<std::string> out;
    std::string cur;
    int depth = 0;
    for (char c : s)
    {
        depth += c == '(' ? 1 : c == ')' ? -1 : 0;
        if (depth < 0)
            break;
        if (c == '(' || c == ')' || c == ' ' || c == '\t' || c == '\n' || c == ',')
        {
            if (!cur.empty())
                out.push_back(std::move(cur));
            cur.clear();
        }
        else
            cur.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
    }
    if (depth != 0)
        throw nb::value_error(("mymyr: unbalanced parentheses in '" + std::string(s) + "'").c_str());
    if (!cur.empty())
        out.push_back(std::move(cur));
    return out;
}

namespace
{
// ------------------------------------------------------------------------------------------------ helpers

std::string name_of(const formalism::TaskData& D, formalism::Str s) { return std::string(D.str(s)); }

const char* atoms_option_name(TaskOptions::Atoms a)
{
    switch (a)
    {
        case TaskOptions::Atoms::Auto: return "auto";
        case TaskOptions::Atoms::Reachable: return "reachable";
        case TaskOptions::Atoms::Dense: return "dense";
        case TaskOptions::Atoms::Lazy: return "lazy";
    }
    return "auto";
}

const char* storage_option_name(TaskOptions::NumericStorageMode m)
{
    return m == TaskOptions::NumericStorageMode::F64 ? "f64" : m == TaskOptions::NumericStorageMode::I32 ? "i32" : "auto";
}

/// The options as a tuple in make_options' argument order (pickles).
nb::tuple options_tuple(const TaskOptions& o)
{
    const char* matching = o.matching == TaskOptions::Matching::Auto        ? "auto"
                           : o.matching == TaskOptions::Matching::FixedOrder ? "fixed"
                                                                             : "fc";
    return nb::make_tuple(atoms_option_name(o.atoms), matching, o.fc_auto_free_params, storage_option_name(o.numeric_storage),
                          o.numeric_quantum, o.numeric_tolerant,
                          o.reachability_budget == ~u64{0} ? nb::object(nb::none()) : nb::cast(o.reachability_budget));
}

TaskOptions options_of_tuple(nb::handle t)
{
    const nb::tuple o = nb::cast<nb::tuple>(t);
    if (o.size() != 7)
        throw nb::value_error("mymyr: corrupt task pickle (options)");
    return make_options(nb::cast<std::string_view>(o[0]), nb::cast<std::string_view>(o[1]), nb::borrow<IntArg>(o[2]),
                        nb::cast<std::string_view>(o[3]), nb::borrow<FloatArg>(o[4]), nb::cast<bool>(o[5]),
                        nb::borrow<IntArg>(o[6]));
}

constexpr const char* k_options_doc =
    "Options: atoms ('auto': one slot per relaxed-reachable atom, or the "
    "typed-dense layout where that is no wider, and dense when the analysis passes reachability_budget; 'reachable'; "
    "'dense'; 'lazy': slots on first touch, for searches only), matching ('auto', 'fixed', 'fc'), fc_free_params, "
    "numeric_storage ('auto': 'i32' for statically integral tasks without a quantum, else 'f64'; 'f64'; 'i32'), "
    "numeric_quantum (> 0: stored values snap to multiples of it), numeric_tolerant (tolerant numeric semantics), "
    "reachability_budget (the analysis' work bound in join steps; None: unbounded). The same task and options give the "
    "same encoding in every run and process (atoms='lazy' aside).";

/// A state argument: a State of this task, or state words (one row).
struct StateArg
{
    StateView view;
    StateBatch batch;  // keeps an imported array alive
};

StateArg state_arg(PyTaskCore& core, nb::handle h)
{
    StateArg a;
    if (is_state(h))
    {
        const PyState& s = state_of(h);
        if (s.core->task->uid() != core.task->uid())
            throw nb::value_error("mymyr: the state belongs to another task");
        a.view = s.s.view();
        return a;
    }
    a.batch = import_task_states(h, *core.task);
    if (a.batch.view.rows != 1)
        throw nb::value_error("mymyr: expected one state");
    const u64* w = a.batch.view.data;
    const u32 nw = a.batch.view.words;
    const u32 NN = a.batch.view.numeric_words;
    a.view = StateView{w, std::min(nw, core.task->words()), NN ? w + nw : nullptr, NN};
    return a;
}

u32 object_index(PyTaskCore& core, nb::handle h)
{
    if (nb::isinstance<nb::int_>(h))
    {
        const i64 v = int_arg<i64>(h, "an object index");
        if (v < 0 || v >= static_cast<i64>(core.data->objects.size()))
            throw nb::index_error("mymyr: object index out of range");
        return static_cast<u32>(v);
    }
    const std::string name = nb::cast<std::string>(nb::str(h));
    const auto& names = core.names().objects;
    auto it = names.find(name);
    if (it == names.end())
        throw nb::key_error(("mymyr: no object named '" + name + "'").c_str());
    return it->second;
}

/// (schema, binding) from an Action, a string "(stack a b)", or (schema, objects) with names or indices.
std::pair<u32, std::vector<u32>> action_label(PyTaskCore& core, nb::handle schema, nb::handle objects)
{
    std::pair<u32, std::vector<u32>> out;
    if (objects.is_none())
    {
        if (nb::isinstance<PyAction>(schema))
        {
            const PyAction& a = *nb::inst_ptr<PyAction>(schema);
            if (a.core->task->uid() != core.task->uid() && a.core->task->fingerprint() != core.task->fingerprint())
                throw nb::value_error("mymyr: the action belongs to another task");
            return {a.schema, a.binding};
        }
        if (nb::isinstance<nb::str>(schema))
        {
            const std::vector<std::string> t = tokens(nb::cast<std::string_view>(schema));
            if (t.empty())
                throw nb::value_error("mymyr: empty action string");
            auto it = core.names().schemas.find(t[0]);
            if (it == core.names().schemas.end())
                throw nb::key_error(("mymyr: no schema named '" + t[0] + "'").c_str());
            out.first = it->second;
            for (usize i = 1; i < t.size(); ++i)
                out.second.push_back(object_index(core, nb::str(t[i].c_str())));
        }
        else
        {
            // (schema, binding) tuple
            nb::sequence seq = nb::borrow<nb::sequence>(schema);
            if (nb::len(seq) != 2)
                throw nb::type_error("mymyr: expected an Action, '(schema o1 ... on)', or (schema, objects)");
            return action_label(core, seq[0], seq[1]);
        }
    }
    else
    {
        if (nb::isinstance<nb::int_>(schema))
            out.first = nb::cast<u32>(schema);
        else
        {
            const std::string n = nb::cast<std::string>(nb::str(schema));
            auto it = core.names().schemas.find(n);
            if (it == core.names().schemas.end())
                throw nb::key_error(("mymyr: no schema named '" + n + "'").c_str());
            out.first = it->second;
        }
        for (nb::handle o : nb::borrow<nb::iterable>(objects))
            out.second.push_back(object_index(core, o));
    }
    if (out.first >= core.task->num_actions())
        throw nb::index_error("mymyr: schema index out of range");
    const formalism::Schema& sc = core.data->schemas[out.first];
    if (sc.collapsed.count != 0 && out.second.size() == sc.arity() + sc.collapsed.count)
    {
        // the objects of every parameter before collapsing (as str() writes the action): a collapsed parameter takes
        // any object of its type
        std::vector<u32> bound;
        usize c = 0;
        const auto collapsed = core.data->collapsed_of(sc);
        for (usize k = 0; k < out.second.size(); ++k)
        {
            if (c < collapsed.size() && collapsed[c].position == k)
            {
                const formalism::Parameter& p = core.data->params[collapsed[c].param];
                if (!formalism::has_type(*core.data, ObjectId{out.second[k]}, p.types))
                    throw nb::value_error(("mymyr: object '" + name_of(*core.data, core.data->objects[out.second[k]].name) +
                                           "' is not of the type of parameter ?" + name_of(*core.data, p.name) + " of '" +
                                           name_of(*core.data, sc.name) + "'")
                                              .c_str());
                ++c;
                continue;
            }
            bound.push_back(out.second[k]);
        }
        out.second = std::move(bound);
    }
    if (out.second.size() != core.data->schemas[out.first].arity())
        throw nb::value_error(("mymyr: schema '" + name_of(*core.data, core.data->schemas[out.first].name) + "' takes " +
                               std::to_string(core.data->schemas[out.first].arity()) + " objects")
                                  .c_str());
    return out;
}

Arg<PyAction> make_action(const Owner& o, u32 schema, const ObjectId* b, u32 arity)
{
    PyAction a;
    a.schema = schema;
    a.binding.resize(arity);
    for (u32 i = 0; i < arity; ++i)
        a.binding[i] = b[i].v;
    a.owner = o.obj;
    a.core = o.core;
    return nb::cast(std::move(a), nb::rv_policy::move);
}

std::string action_str(const PyAction& a)
{
    const formalism::TaskData& D = *a.core->data;
    const formalism::Schema& sc = D.schemas[a.schema];
    std::string s = "(" + name_of(D, sc.name);
    if (sc.collapsed.count != 0 && formalism::has_representatives(D, sc))
    {
        // the collapsed parameters as their representatives
        std::vector<ObjectId> b(a.binding.size());
        for (usize i = 0; i < b.size(); ++i)
            b[i] = ObjectId{a.binding[i]};
        for (ObjectId o : formalism::full_binding(D, sc, b))
            s += " " + name_of(D, D.objects[o.v].name);
        return s + ")";
    }
    for (u32 o : a.binding)
        s += " " + name_of(D, D.objects[o].name);
    return s + ")";
}

/// The object of a name, an index or an Object; a lowercase name.
std::string lower(std::string s)
{
    for (char& c : s)
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

u32 predicate_index(PyTaskCore& core, nb::handle h)
{
    if (nb::isinstance<PredicateView>(h))
    {
        const PredicateView& v = *nb::inst_ptr<PredicateView>(h);
        if (v.t.get() == core.data.get())
            return v.i;
        return predicate_index(core, nb::str(v.d().str(v.d().predicates[v.i].name).data(), v.d().str(v.d().predicates[v.i].name).size()));
    }
    if (nb::isinstance<nb::int_>(h))
    {
        const i64 v = int_arg<i64>(h, "a predicate index");
        if (v < 0 || v >= static_cast<i64>(core.data->predicates.size()))
            throw nb::index_error("mymyr: predicate index out of range");
        return static_cast<u32>(v);
    }
    if (!nb::isinstance<nb::str>(h))
        throw nb::type_error("mymyr: a predicate is a name, an index or a mymyr.formalism.Predicate");
    const std::string name = lower(nb::cast<std::string>(h));
    const auto it = core.names().predicates.find(name);
    if (it == core.names().predicates.end())
        throw nb::key_error(("mymyr: no predicate named '" + name + "'").c_str());
    return it->second;
}

/// A term as the formula constructors take it: an object, or a variable by name (with the types of a Variable).
struct TermSpec
{
    bool variable = false;
    u32 object = 0;
    std::string name;  // variable: without '?'
    std::vector<TypeId> types;
};

/// An atom or literal as the formula constructors take it.
struct LiteralSpec
{
    u32 pred = 0;
    bool positive = true;
    std::vector<TermSpec> terms;
    [[nodiscard]] bool ground() const
    {
        return std::ranges::none_of(terms, [](const TermSpec& t) { return t.variable; });
    }
};

u32 object_value(PyTaskCore& core, nb::handle h);

TermSpec term_spec(PyTaskCore& core, nb::handle h)
{
    if (nb::isinstance<PyVariable>(h))
    {
        const PyVariable& v = *nb::inst_ptr<PyVariable>(h);
        return {true, 0, v.name, v.types};
    }
    if (nb::isinstance<nb::str>(h))
    {
        const std::string t = nb::cast<std::string>(h);
        if (!t.empty() && t[0] == '?')
        {
            if (t.size() == 1)
                throw nb::value_error("mymyr: a variable needs a name ('?x')");
            return {true, 0, lower(t.substr(1)), {}};
        }
    }
    return {false, object_value(core, h), {}, {}};
}

void check_arity(PyTaskCore& core, const LiteralSpec& l)
{
    const auto& p = core.data->predicates[l.pred];
    if (l.terms.size() != p.arity)
        throw nb::value_error(("mymyr: predicate '" + name_of(*core.data, p.name) + "' takes " + std::to_string(p.arity) +
                               " arguments, got " + std::to_string(l.terms.size()))
                                  .c_str());
}

void check_data(PyTaskCore& core, const FormulaOwner& o, const char* what)
{
    if (o.data.get() != core.data.get())
        throw nb::value_error((std::string("mymyr: the ") + what + " belongs to another task").c_str());
}

LiteralSpec lifted_spec(const PyLiftedAtom& a, bool positive)
{
    LiteralSpec l{a.predicate.v, positive, {}};
    for (formalism::Term x : a.terms)
    {
        if (formalism::is_object(x))
            l.terms.push_back({false, formalism::term_object(x).v, {}, {}});
        else
        {
            const u32 v = formalism::term_parameter(x);
            TermSpec t{true, 0, "x" + std::to_string(v), {}};
            if (a.vars && v < a.vars->size())
            {
                if (!(*a.vars)[v].name.empty())
                    t.name = (*a.vars)[v].name;
                t.types = (*a.vars)[v].types;
            }
            l.terms.push_back(std::move(t));
        }
    }
    return l;
}

LiteralSpec ground_spec(const GroundAtom& a, bool positive)
{
    LiteralSpec l{a.predicate.v, positive, {}};
    for (ObjectId o : a.objects)
        l.terms.push_back({false, o.v, {}, {}});
    return l;
}

/// An atom or literal: a GroundAtom, GroundLiteral, Atom or Literal; '(on a ?x)' or '(not (on a ?x))'; a fluent slot;
/// or a tuple ('on', 'a', '?x') / ('on', ['a', '?x']). Terms are object names, '?name' variables, Objects or Variables.
LiteralSpec literal_spec(PyTaskCore& core, nb::handle x)
{
    LiteralSpec l;
    if (nb::isinstance<PyGroundAtom>(x))
    {
        const PyGroundAtom& a = *nb::inst_ptr<PyGroundAtom>(x);
        check_data(core, a.o, "atom");
        return ground_spec(a.a, true);
    }
    if (nb::isinstance<PyGroundLiteral>(x))
    {
        const PyGroundLiteral& a = *nb::inst_ptr<PyGroundLiteral>(x);
        check_data(core, a.o, "literal");
        return ground_spec(a.l.atom, a.l.positive);
    }
    if (nb::isinstance<PyLiftedAtom>(x))
    {
        const PyLiftedAtom& a = *nb::inst_ptr<PyLiftedAtom>(x);
        check_data(core, a.o, "atom");
        return lifted_spec(a, true);
    }
    if (nb::isinstance<PyLiteral>(x))
    {
        const PyLiteral& a = *nb::inst_ptr<PyLiteral>(x);
        check_data(core, a.atom.o, "literal");
        return lifted_spec(a.atom, a.positive);
    }
    if (nb::isinstance<nb::int_>(x))
    {
        const i64 s = int_arg<i64>(x, "an atom slot");
        if (s < 0 || s >= core.task->atoms().fluent_slots())
            throw nb::index_error("mymyr: atom slot out of range");
        const auto args = core.task->atoms().arguments(SlotId{static_cast<u32>(s)});
        l.pred = core.task->atoms().predicate(SlotId{static_cast<u32>(s)}).v;
        for (u32 o : args)
            l.terms.push_back({false, o, {}, {}});
        return l;
    }
    if (nb::isinstance<nb::str>(x))
    {
        std::vector<std::string> t = tokens(nb::cast<std::string_view>(x));
        usize at = 0;
        if (!t.empty() && t[0] == "not")
        {
            l.positive = false;
            at = 1;
        }
        if (at >= t.size())
            throw nb::value_error("mymyr: empty atom string");
        l.pred = predicate_index(core, nb::str(t[at].c_str()));
        for (usize i = at + 1; i < t.size(); ++i)
            l.terms.push_back(term_spec(core, nb::str(t[i].c_str())));
    }
    else
    {
        if (!nb::isinstance<nb::sequence>(x))
            throw nb::type_error("mymyr: expected an atom or literal: a GroundAtom, GroundLiteral, Atom or Literal, "
                                 "'(on a b)', '(not (on a b))', ('on', 'a', 'b') or a fluent slot");
        nb::sequence seq = nb::borrow<nb::sequence>(x);
        const usize n = nb::len(seq);
        if (n == 0)
            throw nb::value_error("mymyr: empty atom");
        l.pred = predicate_index(core, seq[0]);
        if (n == 2 && !nb::isinstance<nb::str>(seq[1]) && !nb::isinstance<nb::int_>(seq[1]) && !nb::isinstance<ObjectView>(seq[1]) &&
            !nb::isinstance<PyVariable>(seq[1]))
            for (nb::handle o : nb::borrow<nb::iterable>(seq[1]))
                l.terms.push_back(term_spec(core, o));
        else
            for (usize i = 1; i < n; ++i)
                l.terms.push_back(term_spec(core, seq[i]));
    }
    check_arity(core, l);
    return l;
}

GroundAtom ground_atom(const LiteralSpec& l)
{
    GroundAtom a{PredicateId{l.pred}, {}};
    for (const TermSpec& t : l.terms)
        a.objects.push_back(ObjectId{t.object});
    return a;
}

/// A ground atom given as anything Task.atom takes (a lifted one raises ValueError).
GroundAtom atom_key(PyTaskCore& core, nb::handle x)
{
    const LiteralSpec l = literal_spec(core, x);
    if (!l.positive)
        throw nb::value_error("mymyr: expected an atom, got a negative literal");
    if (!l.ground())
        throw nb::value_error("mymyr: expected a ground atom, got one with variables");
    return ground_atom(l);
}

/// A lifted atom or literal over its own variables (numbered by first appearance), or a ground one.
nb::object make_formula(const FormulaOwner& o, const LiteralSpec& l, bool literal)
{
    if (l.ground())
    {
        if (literal)
            return make_ground_literal(o, GroundLiteral{ground_atom(l), l.positive});
        return make_ground_atom(o, ground_atom(l));
    }
    auto vars = std::make_shared<Variables>();
    std::vector<formalism::Term> terms;
    for (const TermSpec& t : l.terms)
    {
        if (!t.variable)
        {
            terms.push_back(formalism::object_term(ObjectId{t.object}));
            continue;
        }
        u32 v = 0;
        while (v < vars->size() && (*vars)[v].name != t.name)
            ++v;
        if (v == vars->size())
            vars->push_back({t.name, t.types});
        terms.push_back(static_cast<formalism::Term>(v));
    }
    if (literal)
        return make_literal(o, PredicateId{l.pred}, l.positive, std::move(terms), std::move(vars));
    return make_lifted_atom(o, PredicateId{l.pred}, std::move(terms), std::move(vars));
}

/// A predicate with its terms (atom(predicate, *terms)), or one atom or literal argument.
LiteralSpec formula_args(PyTaskCore& core, nb::handle first, nb::args rest)
{
    const bool predicate_alone = nb::isinstance<PredicateView>(first);
    if (rest.size() == 0 && !predicate_alone)
        return literal_spec(core, first);
    LiteralSpec l{predicate_index(core, first), true, {}};
    for (nb::handle t : rest)
        l.terms.push_back(term_spec(core, t));
    check_arity(core, l);
    return l;
}

TypeId type_index(PyTaskCore& core, nb::handle h)
{
    const formalism::TaskData& D = *core.data;
    if (nb::isinstance<TypeView>(h))
    {
        const TypeView& v = *nb::inst_ptr<TypeView>(h);
        if (v.t.get() == core.data.get())
            return TypeId{v.i};
        return type_index(core, nb::str(v.d().str(v.d().types[v.i].name).data(), v.d().str(v.d().types[v.i].name).size()));
    }
    if (nb::isinstance<nb::int_>(h))
    {
        const i64 v = int_arg<i64>(h, "a type index");
        if (v < 0 || v >= static_cast<i64>(D.types.size()))
            throw nb::index_error("mymyr: type index out of range");
        return TypeId{static_cast<u32>(v)};
    }
    const std::string name = lower(nb::cast<std::string>(nb::str(h)));
    for (u32 i = 0; i < D.types.size(); ++i)
        if (D.str(D.types[i].name) == name)
            return TypeId{i};
    throw nb::key_error(("mymyr: no type named '" + name + "'").c_str());
}

/// The variables of Task.condition: '?x', a Variable, or (name, type) / (name, [types]).
Variables parameters_arg(PyTaskCore& core, nb::handle parameters)
{
    Variables out;
    for (nb::handle p : nb::borrow<nb::iterable>(parameters))
    {
        ConjunctiveCondition::Variable v;
        if (nb::isinstance<PyVariable>(p))
        {
            const PyVariable& x = *nb::inst_ptr<PyVariable>(p);
            v = {x.name, x.types};
        }
        else if (nb::isinstance<nb::str>(p))
            v.name = lower(nb::cast<std::string>(p));
        else if (nb::isinstance<nb::sequence>(p) && nb::len(p) == 2)
        {
            v.name = lower(nb::cast<std::string>(nb::str(p[0])));
            nb::object ts = p[1];
            if (nb::isinstance<nb::str>(ts) || nb::isinstance<nb::int_>(ts) || nb::isinstance<TypeView>(ts))
                v.types.push_back(type_index(core, ts));
            else
                for (nb::handle t : nb::borrow<nb::iterable>(ts))
                    v.types.push_back(type_index(core, t));
        }
        else
            throw nb::type_error("mymyr: a parameter is '?x', a Variable, or (name, type) / (name, [types])");
        if (!v.name.empty() && v.name[0] == '?')
            v.name.erase(0, 1);
        if (v.name.empty())
            throw nb::value_error("mymyr: a parameter needs a name");
        for (const auto& w : out)
            if (w.name == v.name)
                throw nb::value_error(("mymyr: the parameter '?" + v.name + "' appears twice").c_str());
        out.push_back(std::move(v));
    }
    return out;
}

formalism::Term condition_term(const Variables& vars, const TermSpec& t)
{
    if (!t.variable)
        return formalism::object_term(ObjectId{t.object});
    for (u32 v = 0; v < vars.size(); ++v)
        if (vars[v].name == t.name)
            return static_cast<formalism::Term>(v);
    throw nb::value_error(("mymyr: the variable '?" + t.name + "' is not a parameter of the condition").c_str());
}

/// A constraint as PDDL text: a string, or a NumericConstraint (its text).
std::string constraint_arg(nb::handle k)
{
    if (nb::isinstance<nb::str>(k) || nb::isinstance<PyNumericConstraint>(k))
        return nb::cast<std::string>(nb::str(k));
    throw nb::type_error("mymyr: a numeric constraint is PDDL text, e.g. '(>= (fuel ?x) 1)', or a NumericConstraint");
}

/// Converts the library's invalid_argument into ValueError with its message.
template<class F>
auto checked(F&& f)
{
    try
    {
        return f();
    }
    catch (const std::invalid_argument& e)
    {
        throw nb::value_error(e.what());
    }
}

ConjunctiveCondition make_condition_value(PyTaskCore& core, nb::handle parameters, nb::handle literals, nb::handle equalities,
                                          nb::handle constraints)
{
    ConjunctiveCondition c;
    c.variables = parameters_arg(core, parameters);
    for (nb::handle x : nb::borrow<nb::iterable>(literals))
    {
        const LiteralSpec l = literal_spec(core, x);
        ConjunctiveCondition::Literal lit{PredicateId{l.pred}, l.positive, {}};
        for (const TermSpec& t : l.terms)
            lit.terms.push_back(condition_term(c.variables, t));
        c.literals.push_back(std::move(lit));
    }
    for (nb::handle e : nb::borrow<nb::iterable>(equalities))
    {
        ConjunctiveCondition::Equality q;
        if (nb::isinstance<nb::str>(e))
        {
            std::vector<std::string> t = tokens(nb::cast<std::string_view>(e));
            usize at = 0;
            if (!t.empty() && t[0] == "not")
            {
                q.positive = false;
                at = 1;
            }
            if (t.size() != at + 3 || (t[at] != "=" && t[at] != "!="))
                throw nb::value_error("mymyr: an equality is '(= t1 t2)', '(!= t1 t2)' or '(not (= t1 t2))'");
            if (t[at] == "!=")
                q.positive = !q.positive;
            q.lhs = condition_term(c.variables, term_spec(core, nb::str(t[at + 1].c_str())));
            q.rhs = condition_term(c.variables, term_spec(core, nb::str(t[at + 2].c_str())));
        }
        else
        {
            const usize n = nb::len(e);
            if (n != 2 && n != 3)
                throw nb::type_error("mymyr: an equality is (lhs, rhs), (lhs, rhs, positive) or '(= t1 t2)'");
            q.lhs = condition_term(c.variables, term_spec(core, e[0]));
            q.rhs = condition_term(c.variables, term_spec(core, e[1]));
            if (n == 3)
                q.positive = nb::cast<bool>(e[2]);
        }
        c.equalities.push_back(q);
    }
    checked([&] {
        for (nb::handle k : nb::borrow<nb::iterable>(constraints))
            c.add_constraint(*core.task, constraint_arg(k));
        c.validate(*core.task);
        return 0;
    });
    return c;
}

GroundCondition make_ground_condition_value(PyTaskCore& core, nb::handle literals, nb::handle constraints)
{
    GroundCondition g;
    for (nb::handle x : nb::borrow<nb::iterable>(literals))
    {
        const LiteralSpec l = literal_spec(core, x);
        if (!l.ground())
            throw nb::value_error("mymyr: a ground condition takes ground literals (this one has variables)");
        g.literals.push_back({ground_atom(l), l.positive});
    }
    checked([&] {
        for (nb::handle k : nb::borrow<nb::iterable>(constraints))
            g.add_constraint(*core.task, constraint_arg(k));
        g.validate(*core.task);
        return 0;
    });
    return g;
}

/// A ground condition as a condition without variables (a binding target).
ConjunctiveCondition as_condition(const GroundCondition& g)
{
    ConjunctiveCondition c;
    for (const GroundLiteral& l : g.literals)
    {
        ConjunctiveCondition::Literal x{l.atom.predicate, l.positive, {}};
        for (ObjectId o : l.atom.objects)
            x.terms.push_back(formalism::object_term(o));
        c.literals.push_back(std::move(x));
    }
    c.constraints = g.constraints;
    c.exprs = g.exprs;
    c.expr_terms = g.expr_terms;
    return c;
}

// ------------------------------------------------------------------------------------------------ per-state API

using ActionList = nb::typed<nb::list, PyAction>;
using StateList = nb::typed<nb::list, PyState>;
using SuccessorList = nb::typed<nb::list, nb::typed<nb::tuple, PyAction, PyState>>;
using AtomList = nb::typed<nb::list, PyGroundAtom>;
/// A schema: a name or an index, or the whole action as action() takes it without objects.
using SchemaLike = Arg<std::variant<PyAction, std::string, int, nb::typed<nb::tuple, ObjectKey, ObjectKeys>>>;
using ObjectsArg = Arg<ObjectKeys>;
/// What Task.state takes: fluent atoms (a list, tuple, set or frozenset), a State, or state words.
using AtomsOrWords = Arg<std::variant<nb::typed<nb::iterable, AtomLike>, PyState, ann::ArrayLike>>;
using WordsArg = Arg<ann::ArrayLike>;
/// Numeric values: a sequence in slot order or a dict from numeric_names to values; None for a classical task.
using ValuesArg = Arg<std::variant<nb::typed<nb::sequence, float>, nb::typed<nb::dict, std::string, float>>>;

/// The values of every numeric slot from Task.state's `values`.
std::vector<f64> numeric_values_arg(PyTaskCore& core, nb::handle values)
{
    const Task& t = *core.task;
    const u32 n = t.numeric_slots();
    if (values.is_none())
    {
        if (n > 0)
            throw nb::value_error("mymyr: a state of a numeric task needs the values of its numeric slots (values=)");
        return {};
    }
    std::vector<f64> out;
    if (nb::isinstance<nb::dict>(values))
    {
        std::unordered_map<std::string, u32> slot_of;
        for (u32 i = 0; i < n; ++i)
            slot_of.emplace(t.numeric_name(i), i);
        out.assign(n, 0.0);
        std::vector<char> given(n, 0);
        for (auto [k, v] : nb::borrow<nb::dict>(values))
        {
            const std::string name = nb::cast<std::string>(k);
            const auto it = slot_of.find(name);
            if (it == slot_of.end())
                throw nb::value_error(("mymyr: no numeric slot named '" + name + "'").c_str());
            out[it->second] = nb::cast<f64>(v);
            given[it->second] = 1;
        }
        for (u32 i = 0; i < n; ++i)
            if (!given[i])
                throw nb::value_error(("mymyr: no value for the numeric slot " + t.numeric_name(i)).c_str());
        return out;
    }
    for (nb::handle v : nb::borrow<nb::iterable>(values))
        out.push_back(nb::cast<f64>(v));
    return out;
}
/// An exported array bundle (export_bundle): scalars and arrays by name.
using BundleDict = nb::typed<nb::dict, std::string, ann::Any>;

/// The applicable actions of s in canonical order.
ActionList applicable_actions(const Owner& o, StateView s)
{
    const WorkspaceLease lease = o.core->task->workspace();
    Successors& succ = lease->successors();
    std::vector<u32> schemas;
    std::vector<ObjectId> bindings;
    succ.prepare(s);
    succ.generate<false>(
        [&](u32 schema, const ObjectId* b, const Delta&)
        {
            schemas.push_back(schema);
            bindings.insert(bindings.end(), b, b + succ.arity(schema));
            return true;
        },
        false, true, 0, o.core->task->num_actions());
    nb::list out;
    usize at = 0;
    for (u32 schema : schemas)
    {
        const u32 k = succ.arity(schema);
        out.append(make_action(o, schema, bindings.data() + at, k));
        at += k;
    }
    return out;
}

/// The lazy applicable actions of a state (Task.iter_applicable_actions): the actions of one schema at a time, in
/// canonical order. Each refill prepares the state in the calling thread's workspace, so the iterator may be advanced
/// from any thread, and other calls in between do not disturb it.
struct PyApplicableIter
{
    State s;
    Owner o;
    u32 next_schema = 0;
    std::vector<u32> schemas;  // the buffered actions of the current schema
    std::vector<ObjectId> bindings;
    usize pos = 0, at = 0;
    nb::ft_mutex m;
};

Arg<PyAction> applicable_next(PyApplicableIter& it)
{
    nb::ft_lock_guard lock(it.m);
    const WorkspaceLease lease = it.o.core->task->workspace();
    Successors& succ = lease->successors();
    if (it.pos == it.schemas.size())
    {
        it.schemas.clear();
        it.bindings.clear();
        it.pos = it.at = 0;
        const u32 n = it.o.core->task->num_actions();
        if (it.next_schema < n)
        {
            succ.prepare(it.s.view());
            while (it.next_schema < n && it.schemas.empty())
            {
                const u32 k = it.next_schema++;
                succ.generate<false>(
                    [&](u32 schema, const ObjectId* b, const Delta&) {
                        it.schemas.push_back(schema);
                        it.bindings.insert(it.bindings.end(), b, b + succ.arity(schema));
                        return true;
                    },
                    false, true, k, k + 1);
            }
        }
        if (it.schemas.empty())
            throw nb::stop_iteration();
    }
    const u32 schema = it.schemas[it.pos++];
    const u32 k = succ.arity(schema);
    Arg<PyAction> a = make_action(it.o, schema, it.bindings.data() + it.at, k);
    it.at += k;
    return a;
}

Arg<PyApplicableIter> iter_applicable(const Owner& o, StateView s)
{
    auto it = std::make_unique<PyApplicableIter>();
    it->s = State(s);
    it->o = o;
    return nb::cast(it.release(), nb::rv_policy::take_ownership);
}

/// The derived atoms of a state: the closure of its fluent atoms under the axioms.
AtomList derived_atoms(const Owner& o, StateView s)
{
    const Task& t = *o.core->task;
    AtomList out{nb::list()};
    if (!t.has_axioms())
        return out;
    std::vector<u32> slots;
    {
        const WorkspaceLease lease = t.workspace();
        Successors& succ = lease->successors();
        succ.prepare(s);
        const detail::Engine& e = succ.engine();
        slots = t.atoms().slots_in_canonical_order(AtomKind::Derived, e.derived(), e.derived_words());
    }
    const CanonicalLayout& L = t.compiled().layout;
    for (u32 slot : slots)
    {
        const u32* r = t.atoms().record(AtomKind::Derived, slot);
        GroundAtom a{PredicateId{r[0]}, {}};
        for (u32 k = 0; k < L.arity[r[0]]; ++k)
            a.objects.push_back(ObjectId{r[1 + k]});
        out.append(make_ground_atom(task_owner(o), std::move(a)));
    }
    return out;
}

/// Successor states in canonical order; with labels, (Action, State) pairs.
nb::list successors(const Owner& o, StateView s, bool labels)
{
    o.core->task->require_deterministic("successors");
    const WorkspaceLease lease = o.core->task->workspace();
    Successors& succ = lease->successors();
    std::vector<State> states;
    std::vector<u32> schemas;
    std::vector<ObjectId> bindings;
    LineVector<u64> tmp;  // per-thread hot scratch (see LineAllocator)
    succ.prepare(s);
    succ.generate<false>(
        [&](u32 schema, const ObjectId* b, const Delta& d)
        {
            const u32 n = apply_delta(s.w, s.nw, d, tmp);
            states.emplace_back(tmp.data(), n, d.num, d.nnum);
            if (labels)
            {
                schemas.push_back(schema);
                bindings.insert(bindings.end(), b, b + succ.arity(schema));
            }
            return true;
        },
        false, true);
    PyObject* list = PyList_New(static_cast<Py_ssize_t>(states.size()));
    if (!list)
        throw nb::python_error();
    nb::list out = nb::steal<nb::list>(list);
    usize at = 0;
    for (usize i = 0; i < states.size(); ++i)
    {
        nb::object st = make_state(o, std::move(states[i]));
        if (labels)
        {
            const u32 k = succ.arity(schemas[i]);
            nb::object a = make_action(o, schemas[i], bindings.data() + at, k);
            at += k;
            PyList_SET_ITEM(list, static_cast<Py_ssize_t>(i), nb::make_tuple(a, st).release().ptr());
        }
        else
            PyList_SET_ITEM(list, static_cast<Py_ssize_t>(i), st.release().ptr());
    }
    return out;
}

// Single-state queries. Each takes a workspace of its own, so they may be called from inside a search's callbacks.
bool any_applicable(const Task& t, StateView s)
{
    const WorkspaceLease ws = t.workspace();
    return ws->successors().any_applicable(s);
}

bool is_applicable(const Task& t, StateView s, const ActionLabel& a)
{
    const WorkspaceLease ws = t.workspace();
    return ws->successors().is_applicable(s, a);
}

/// The successor of s under a; std::invalid_argument (ValueError) if a is not applicable in s.
State apply_action(const Task& t, StateView s, const ActionLabel& a)
{
    t.require_deterministic("apply");
    const WorkspaceLease ws = t.workspace();
    StateBuilder b;
    ws->successors().apply(s, a, b);
    return b.build();
}

Arg<PyState> apply(const Owner& o, StateView s, nb::handle action)
{
    const auto [schema, binding] = action_label(*o.core, action, nb::none());
    const ActionLabel label{SchemaId{schema}, {reinterpret_cast<const ObjectId*>(binding.data()), binding.size()}};
    return make_state(o, apply_action(*o.core->task, s, label));
}

// ------------------------------------------------------------------------------------------------ binding generators

i64 py_hash(u64 h);

/// A schema name or index.
using SchemaArg = Arg<std::variant<std::string, int>>;
/// What Task.bindings enumerates: a schema (name or index), a ConjunctiveCondition, or a GroundCondition (as a
/// condition without variables).
using TargetArg = Arg<std::variant<std::string, int, PyConjunctiveCondition, PyGroundCondition>>;
/// A limit (None: no limit).
using LimitArg = Arg<int>;
using ObjectTuple = nb::typed<nb::tuple, ObjectView, nb::ellipsis>;
using BindingItem = Arg<std::variant<PyAction, ObjectTuple>>;
using GroundLiteralList = nb::typed<nb::list, PyGroundLiteral>;
using ConjunctionItem = Arg<nb::typed<nb::tuple, std::variant<PyAction, ObjectTuple>, GroundLiteralList, GroundLiteralList,
                                      GroundLiteralList>>;

u32 schema_index(PyTaskCore& core, nb::handle h)
{
    if (nb::isinstance<nb::int_>(h))
    {
        const i64 v = int_arg<i64>(h, "a schema index");
        if (v < 0 || v >= static_cast<i64>(core.task->num_actions()))
            throw nb::index_error("mymyr: schema index out of range");
        return static_cast<u32>(v);
    }
    const std::string n = nb::cast<std::string>(nb::str(h));
    const auto it = core.names().schemas.find(n);
    if (it == core.names().schemas.end())
        throw nb::key_error(("mymyr: no schema named '" + n + "'").c_str());
    return it->second;
}

/// A binding target: a schema, or a condition (cond set).
struct Target
{
    u32 schema = 0;
    std::shared_ptr<const ConjunctiveCondition> cond;
    u32 arity = 0;
};

Target target_arg(PyTaskCore& core, nb::handle h)
{
    if (nb::isinstance<PyConjunctiveCondition>(h))
    {
        const PyConjunctiveCondition& c = *nb::inst_ptr<PyConjunctiveCondition>(h);
        check_data(core, c.o, "condition");
        return {0, c.c, c.c->arity()};
    }
    if (nb::isinstance<PyGroundCondition>(h))
    {
        const PyGroundCondition& c = *nb::inst_ptr<PyGroundCondition>(h);
        check_data(core, c.o, "condition");
        return {0, std::make_shared<const ConjunctiveCondition>(as_condition(*c.c)), 0};
    }
    const u32 s = schema_index(core, h);
    return {s, nullptr, core.data->schemas[s].arity()};
}

/// The variable names of a target, without '?'.
std::vector<std::string> variable_names(PyTaskCore& core, const Target& t)
{
    std::vector<std::string> out;
    if (t.cond)
        for (const auto& v : t.cond->variables)
            out.push_back(v.name);
    else
        for (const formalism::Parameter& p : formalism::TaskData::slice(core.data->params, core.data->schemas[t.schema].params))
            out.push_back(name_of(*core.data, p.name));
    return out;
}

/// An object argument: an Object of this task's problem (by name if it comes from another parse), a name, or an index.
u32 object_value(PyTaskCore& core, nb::handle h)
{
    if (nb::isinstance<ObjectView>(h))
    {
        const ObjectView& v = *nb::inst_ptr<ObjectView>(h);
        if (v.t.get() == core.data.get())
            return v.i;
        return object_index(core, nb::str(v.d().str(v.d().objects[v.i].name).data(), v.d().str(v.d().objects[v.i].name).size()));
    }
    return object_index(core, h);
}

std::vector<std::optional<ObjectId>> partial_arg(PyTaskCore& core, const Target& t, nb::handle h)
{
    std::vector<std::optional<ObjectId>> out;
    if (h.is_none())
        return out;
    out.resize(t.arity);
    if (nb::isinstance<nb::dict>(h))
    {
        std::vector<std::string> names;
        for (auto [k, v] : nb::borrow<nb::dict>(h))
        {
            u32 var = 0;
            if (nb::isinstance<nb::int_>(k))
            {
                const i64 i = int_arg<i64>(k, "a variable index");
                if (i < 0 || i >= static_cast<i64>(t.arity))
                    throw nb::index_error(("mymyr: partial: variable index " + std::to_string(i) + " out of range (arity " +
                                           std::to_string(t.arity) + ")")
                                              .c_str());
                var = static_cast<u32>(i);
            }
            else if (nb::isinstance<nb::str>(k) || nb::isinstance<PyVariable>(k))
            {
                if (names.empty())
                    names = variable_names(core, t);
                std::string n = nb::isinstance<PyVariable>(k) ? nb::inst_ptr<PyVariable>(k)->name : nb::cast<std::string>(k);
                if (!n.empty() && n[0] == '?')
                    n.erase(0, 1);
                u32 found = 0, hits = 0;
                for (u32 i = 0; i < names.size(); ++i)
                    if (names[i] == n)
                        found = i, ++hits;
                if (hits != 1)
                    throw nb::key_error(("mymyr: partial: " + std::string(hits ? "more than one variable" : "no variable") +
                                         " named '?" + n + "'")
                                            .c_str());
                var = found;
            }
            else
                throw nb::type_error("mymyr: partial: the keys are variable indices, names or Variables");
            if (!v.is_none())
                out[var] = ObjectId{object_value(core, v)};
        }
        return out;
    }
    if (nb::isinstance<nb::str>(h) || !nb::isinstance<nb::sequence>(h))
        throw nb::type_error("mymyr: partial: expected a dict {variable: object} or a sequence with None for the free variables");
    nb::sequence seq = nb::borrow<nb::sequence>(h);
    if (nb::len(seq) != t.arity)
        throw nb::value_error(("mymyr: partial: expected " + std::to_string(t.arity) + " entries (one per variable), got " +
                               std::to_string(nb::len(seq)))
                                  .c_str());
    for (u32 i = 0; i < t.arity; ++i)
    {
        nb::object v = seq[i];
        if (!v.is_none())
            out[i] = ObjectId{object_value(core, v)};
    }
    return out;
}

u64 limit_arg(nb::handle h)
{
    if (h.is_none())
        return ~u64{0};
    return int_arg<u64>(h, "limit");
}

ObjectTuple object_tuple(PyTaskCore& core, const ObjectId* b, u32 n)
{
    PyObject* t = PyTuple_New(static_cast<Py_ssize_t>(n));
    if (!t)
        throw nb::python_error();
    nb::tuple out = nb::steal<nb::tuple>(t);
    for (u32 i = 0; i < n; ++i)
        PyTuple_SET_ITEM(t, static_cast<Py_ssize_t>(i), nb::cast(ObjectView{{core.data, b[i].v}}).release().ptr());
    return ObjectTuple(std::move(out));
}

/// The lazy bindings of a target in a state (Task.bindings, Task.ground_conjunctions). Chunks of bindings are
/// enumerated with the thread state released, holding no Python objects, on the calling thread's workspace; the
/// next chunk resumes after the last binding of the previous one (BindingOptions::resume_after).
struct PyBindingsIter
{
    Owner o;
    State s;
    Target t;
    std::vector<std::optional<ObjectId>> partial;
    bool ground = false;
    u64 remaining = 0;  // the limit left
    u64 chunk = 16;     // grows to k_max_chunk
    bool done = false;  // no binding after the buffered ones
    bool busy = false;  // a chunk is being enumerated (the thread state is released)
    std::vector<ObjectId> buf;   // the bindings of the chunk
    std::vector<u32> lits;       // ground: per binding, per kind (static, fluent, derived) a count, then the literals
    std::vector<usize> lit_at;   // ground: where each binding's literals start in `lits`
    std::vector<ObjectId> last;  // the last binding enumerated
    usize pos = 0, count = 0;
    nb::ft_mutex m;

    static constexpr u64 k_max_chunk = 4096;
};

struct PyGroundConjunctionsIter : PyBindingsIter
{
};

void refill(PyBindingsIter& it)
{
    it.buf.clear();
    it.lits.clear();
    it.lit_at.clear();
    it.pos = it.count = 0;
    const u64 want = std::min(it.chunk, it.remaining);
    if (want == 0)
    {
        it.done = true;
        return;
    }
    const Task& task = *it.o.core->task;
    it.busy = true;
    struct Busy
    {
        bool& b;
        ~Busy() { b = false; }
    } busy{it.busy};
    u64 n = 0;
    {
        nb::gil_scoped_release release;
        BindingOptions opt;
        opt.limit = want;
        opt.resume_after = it.last;
        const PartialBinding partial(it.partial);
        const WorkspaceLease lease = task.workspace();
        Workspace& ws = *lease;
        if (it.ground)
        {
            auto keep = [&](const GroundConjunction& g)
            {
                it.buf.insert(it.buf.end(), g.binding.begin(), g.binding.end());
                it.lit_at.push_back(it.lits.size());
                for (std::span<const GroundLiteralView> part : {g.static_literals, g.fluent_literals, g.derived_literals})
                {
                    it.lits.push_back(static_cast<u32>(part.size()));
                    for (const GroundLiteralView& l : part)
                    {
                        it.lits.push_back(l.predicate.v);
                        it.lits.push_back(l.positive ? 1 : 0);
                        for (ObjectId o : l.objects)
                            it.lits.push_back(o.v);
                    }
                }
            };
            n = it.t.cond ? for_each_ground_conjunction(task, ws, *it.t.cond, it.s.view(), partial, keep, opt)
                          : for_each_ground_conjunction(task, ws, SchemaId{it.t.schema}, it.s.view(), partial, keep, opt);
        }
        else
        {
            auto keep = [&](std::span<const ObjectId> b) { it.buf.insert(it.buf.end(), b.begin(), b.end()); };
            n = it.t.cond ? for_each_binding(task, ws, *it.t.cond, it.s.view(), partial, keep, opt)
                          : for_each_binding(task, ws, SchemaId{it.t.schema}, it.s.view(), partial, keep, opt);
        }
    }
    it.count = static_cast<usize>(n);
    it.remaining -= n;
    if (n < want || it.t.arity == 0)
        it.done = true;  // a condition without variables has at most one binding
    if (n > 0)
        it.last.assign(it.buf.end() - it.t.arity, it.buf.end());
    it.chunk = std::min(it.chunk * 2, PyBindingsIter::k_max_chunk);
}

GroundLiteralList ground_literals(PyBindingsIter& it, const u32*& p)
{
    const formalism::TaskData& D = *it.o.core->data;
    GroundLiteralList out{nb::list()};
    const u32 n = *p++;
    for (u32 j = 0; j < n; ++j)
    {
        GroundLiteral l;
        l.atom.predicate = PredicateId{*p++};
        l.positive = *p++ != 0;
        const u32 ar = D.predicates[l.atom.predicate.v].arity;
        for (u32 k = 0; k < ar; ++k)
            l.atom.objects.push_back(ObjectId{p[k]});
        p += ar;
        out.append(make_ground_literal(task_owner(it.o), std::move(l)));
    }
    return out;
}

/// The next binding: an Action for a schema, a tuple of Objects for a condition; with ground literals, the tuple
/// (binding, static, fluent, derived).
nb::object bindings_next(PyBindingsIter& it)
{
    nb::ft_lock_guard lock(it.m);
    if (it.busy)
        throw std::runtime_error("mymyr: the binding iterator is being advanced by another thread");
    if (it.pos == it.count)
    {
        if (it.done)
            throw nb::stop_iteration();
        refill(it);
        if (it.count == 0)
            throw nb::stop_iteration();
    }
    const usize i = it.pos++;
    const ObjectId* b = it.buf.data() + i * it.t.arity;
    nb::object item = it.t.cond ? nb::object(object_tuple(*it.o.core, b, it.t.arity))
                                : nb::object(make_action(it.o, it.t.schema, b, it.t.arity));
    if (!it.ground)
        return item;
    const u32* p = it.lits.data() + it.lit_at[i];
    GroundLiteralList st = ground_literals(it, p);
    GroundLiteralList fl = ground_literals(it, p);
    GroundLiteralList de = ground_literals(it, p);
    return nb::make_tuple(item, st, fl, de);
}

template<class Iter>
nb::object make_bindings_iter(const Owner& o, StateView s, nb::handle target, nb::handle partial, nb::handle limit, bool ground)
{
    auto it = std::make_unique<Iter>();
    it->o = o;
    it->s = State(s);
    it->t = target_arg(*o.core, target);
    it->partial = partial_arg(*o.core, it->t, partial);
    it->remaining = limit_arg(limit);
    it->ground = ground;
    return nb::cast(it.release(), nb::rv_policy::take_ownership);
}

/// The applicable actions of one schema with some parameters fixed, in canonical order (by binding).
ActionList schema_actions(const Owner& o, StateView s, u32 schema, const std::vector<std::optional<ObjectId>>& partial)
{
    const Task& task = *o.core->task;
    std::vector<std::vector<ObjectId>> found;
    {
        const WorkspaceLease ws = task.workspace();
        found = mymyr::bindings(task, *ws, SchemaId{schema}, s, partial);
    }
    std::ranges::sort(found, [](const std::vector<ObjectId>& a, const std::vector<ObjectId>& b)
                      { return std::ranges::lexicographical_compare(a, b, {}, &ObjectId::v, &ObjectId::v); });
    ActionList out{nb::list()};
    for (const auto& b : found)
        out.append(make_action(o, schema, b.data(), static_cast<u32>(b.size())));
    return out;
}

Arg<PyConjunctiveCondition> make_condition(const Owner& o, ConjunctiveCondition&& c)
{
    return Arg<PyConjunctiveCondition>(make_conjunctive_condition(task_owner(o), std::move(c)));
}

/// What State.holds takes: a ground atom (as Task.atom takes it), a GroundLiteral or a GroundCondition.
using HoldsArg = Arg<std::variant<PyGroundAtom, PyGroundLiteral, PyGroundCondition, std::string, int, AtomTuple>>;
/// A term: an Object, an object name or index, a variable '?x', or a Variable.
using TermArg = std::variant<ObjectView, PyVariable, std::string, int>;
/// The first argument of Task.atom / Task.literal: a predicate (then the terms follow), or a whole atom or literal.
using FormulaHead = Arg<std::variant<std::string, int, PredicateView, PyGroundAtom, PyLiftedAtom, PyGroundLiteral, PyLiteral, AtomTuple>>;
/// A parameter of Task.condition: '?x', a Variable, or (name, type) / (name, [types]).
using ParameterArg = std::variant<std::string, PyVariable, nb::typed<nb::tuple, std::string, std::variant<std::string, TypeView>>,
                                  nb::typed<nb::tuple, std::string, nb::typed<nb::sequence, std::variant<std::string, TypeView>>>>;
/// A literal of Task.condition: a literal or atom (lifted or ground), or its PDDL text.
using LiteralArg = std::variant<PyLiteral, PyGroundLiteral, PyLiftedAtom, PyGroundAtom, std::string, AtomTuple>;
using EqualityArg = std::variant<std::string, nb::typed<nb::tuple, TermArg, TermArg>, nb::typed<nb::tuple, TermArg, TermArg, bool>>;
using ConstraintArg = std::variant<std::string, PyNumericConstraint>;

bool holds_arg(const PyState& s, nb::handle x)
{
    if (nb::isinstance<PyGroundCondition>(x))
        return nb::cast<bool>(x.attr("holds")(nb::cast(s)));
    if (nb::isinstance<PyGroundLiteral>(x))
        return nb::cast<bool>(x.attr("holds")(nb::cast(s)));
    if (nb::isinstance<PyConjunctiveCondition>(x) || nb::isinstance<PyLiteral>(x) || nb::isinstance<PyLiftedAtom>(x))
        throw nb::type_error("mymyr: holds takes ground atoms, literals and conditions; ground a lifted condition first "
                             "(ConjunctiveCondition.ground(state))");
    const LiteralSpec l = literal_spec(*s.core, x);
    if (!l.ground())
        throw nb::type_error("mymyr: holds takes ground atoms, literals and conditions (this one has variables)");
    return mymyr::holds(*s.core->task, s.s.view(), GroundLiteral{ground_atom(l), l.positive});
}

/// Methods shared by Task and TaskHandle (the owner of what they return is `self`).
nb::object outcomes_of(const PyTaskCore& core, u32 action)
{
    if (!core.task->is_probabilistic())
        throw nb::value_error("mymyr: outcomes: the task is not probabilistic (every action has one outcome)");
    const formalism::TaskData& D = *core.data;
    nb::list out;
    for (u32 s = 0; s < D.outcomes.size(); ++s)
        if (const formalism::SchemaOutcome& o = D.outcomes[s]; o.action == action)
            out.append(nb::make_tuple(o.index, o.numerator, o.denominator, s));
    return nb::module_::import_("mymyr._probabilistic").attr("outcomes")(out);
}

nb::object determinization_of(const PyTaskCore& core)
{
    const formalism::TaskData& D = *core.data;
    if (!D.determinized)
        return nb::none();
    nb::list action, numerator, denominator;
    for (const formalism::SchemaOutcome& o : D.outcomes)
    {
        action.append(o.action);
        numerator.append(o.numerator);
        denominator.append(o.denominator);
    }
    return nb::module_::import_("mymyr._probabilistic").attr("determinization")(action, numerator, denominator);
}

nb::object determinized_task(nb::handle source)
{
    const Owner owner = owner_of(source);
    PyTaskCore& core = *owner.core;
    if (!core.task->is_probabilistic())
        throw nb::value_error("mymyr: determinized: the task is not probabilistic (every action has one outcome)");
    nb::ft_lock_guard lock(core.determinized_mutex);
    auto& cached = core.determinized_core;
    if (cached.wrapper.is_valid())
    {
        nb::object wrapper = cached.wrapper();
        if (!wrapper.is_none())
            return wrapper;
    }
    if (!cached.core)
    {
        auto data = std::make_shared<formalism::TaskData>(*core.data);
        data->determinized = true;
        const TaskOptions options = core.task->options();
        cached.core = build_core(std::move(data), core.source, options);
        if (!core.task->atoms().frozen() && !cached.core->task->atoms().frozen())
            adopt_lazy_slots(*cached.core->task, lazy_slots(*core.task), "probabilistic task");
    }
    nb::object wrapper = nb::cast(PyTask{cached.core});
    cached.wrapper = nb::weakref(wrapper);
    return wrapper;
}

template<class C>
void bind_task_api(nb::class_<C>& cls)
{
    using Self = nb::pointer_and_handle<C>;
    auto owner = [](const Self& self) { return Owner{self.p->core.get(), nb::borrow(self.h)}; };
    cls.def_prop_ro(
           "is_probabilistic", [](Self self) { return self.p->core->task->is_probabilistic(); },
           "Whether actions have several outcomes that chance chooses among (PPDDL's probabilistic effects). "
           "applicable_actions, bindings and the schemas are then those of the actions; see outcomes() and "
           "determinized(). Everything that plans or enumerates refuses such a task.")
        .def(
            "outcomes",
            [](Self self, SchemaArg schema) {
                PyTaskCore& core = *self.p->core;
                return Arg<ann::Any>(outcomes_of(core, schema_index(core, schema)));
            },
            "schema"_a,
            "The outcomes of an action (name or index) of a probabilistic task: a tuple of mymyr.Outcome(index, "
            "probability, schema), probability a fractions.Fraction and schema the outcome's schema index in "
            "determinized(). "
            "The probabilities sum to 1. The outcome that changes nothing, from the mass missing to 1, comes last, unless "
            "the choice already has such an outcome, to which the mass is then added. An action that a disjunctive "
            "precondition splits has several schemas of one name: the name gives the outcomes of the first, the index "
            "those of each. Raises ValueError for a task that is not probabilistic.")
        .def(
            "determinized",
            [](nb::handle self) { return Arg<PyTask>(determinized_task(self)); },
            "The all-outcomes determinization of a probabilistic task: an ordinary Task in which every outcome is an "
            "action of its own (outcome 0 under the action's name, outcome j under 'name@j'), with the same atoms. "
            "Search, heuristics, datasets and rl take it. Plans, costs, heuristic values and distances found there are "
            "optimistic: they choose what happens. Raises ValueError for a task that is not probabilistic.")
        .def_prop_ro(
            "determinization",
            [](Self self) { return Arg<ann::Any>(determinization_of(*self.p->core)); },
            "Of a determinized() task: mymyr.Determinization(action int32[S], probability float64[S], exact), for each "
            "schema the action of the probabilistic task it is an outcome of and the probability. None for other "
            "tasks.")
        .def("translate", [](Self self, StatesLike states, Arg<std::variant<PyTask, PyHandle>> other, std::string_view missing,
                            Arg<PyPool> pool, Arg<ann::ArrayLike> status, StreamArg stream, Arg<ann::Any> ctx) {
               return Arg<ann::Any>(translate_task(self.h, states, other, missing, pool, status, stream, ctx));
           }, "states"_a, "other"_a, nb::kw_only(), "missing"_a = "raise", "pool"_a = nb::none(),
              "status"_a = nb::none(), "stream"_a = nb::none(), "ctx"_a = nb::none(),
              "Translate States or rows into another task by atom and function names. missing='drop' also returns a bool [N] mask.")
        .def("frozen", [](nb::handle self, std::string_view atoms) {
                 return Arg<PyTask>(frozen_task(self, atoms));
             }, "atoms"_a = "auto",
             "The cached task of this parse and options with fixed slots ('auto', 'reachable' or 'dense'). "
             "Returns this task for its own mode. Auto uses this task's reachability_budget.")
        .def_prop_ro(
           "initial_state", [owner](Self self) { return make_state(owner(self), State(self.p->core->task->initial_state())); },
           "The initial state.")
        .def(
            "applicable_actions",
            [owner](Self self, StateLike state, SchemaArg schema, PartialArg partial) {
                StateArg s = state_arg(*self.p->core, state);
                if (schema.is_none())
                {
                    if (!partial.is_none())
                        throw nb::value_error("mymyr: partial= needs schema=");
                    return applicable_actions(owner(self), s.view);
                }
                const Target t = target_arg(*self.p->core, schema);
                return schema_actions(owner(self), s.view, t.schema, partial_arg(*self.p->core, t, partial));
            },
            "state"_a, nb::kw_only(), "schema"_a = nb::none(), "partial"_a = nb::none(),
            "The applicable ground actions of a state in canonical order (schema, then binding), witness pruning off. "
            "With schema= (a name or index), the actions of that schema only; partial= then fixes some of its "
            "parameters, as in bindings().")
        .def(
            "bindings",
            [owner](Self self, TargetArg target, StateLike state, PartialArg partial, LimitArg limit) {
                StateArg s = state_arg(*self.p->core, state);
                return Arg<PyBindingsIter>(make_bindings_iter<PyBindingsIter>(owner(self), s.view, target, partial, limit, false));
            },
            "target"_a, "state"_a, "partial"_a = nb::none(), "limit"_a = nb::none(),
            "The bindings of a schema, a ConjunctiveCondition or a GroundCondition (no variables) in a state, as a "
            "lazy iterator (Bindings).\n\n"
            "A schema (name or index) yields its applicable Actions (every parameter enumerated, the numeric "
            "applicability rules included); a condition (precondition(), goal_condition) yields tuples of "
            "mymyr.formalism.Object, one per variable, such that every literal, equality and numeric constraint "
            "holds in the state (derived atoms by the axioms).\n\n"
            "partial fixes variables in advance: a dict {index, name ('?x' or 'x') or Variable: object} or a sequence with one "
            "entry per variable and None for the free ones; an object is a mymyr.formalism.Object, a name or an "
            "index. A fixed object that violates the variable's type or the condition gives no binding. limit caps "
            "the number of bindings.\n\n"
            "Order: deterministic, lexicographic by object index over the free variables in an order chosen per "
            "(target, fixed variables), the same in every state and thread (applicable_actions(state, schema=...) "
            "sorts canonically instead). The iterator enumerates chunks of bindings natively with the thread state "
            "released and continues each chunk after the previous one, so stopping early saves the rest.")
        .def(
            "ground_conjunctions",
            [owner](Self self, TargetArg target, StateLike state, PartialArg partial, LimitArg limit) {
                StateArg s = state_arg(*self.p->core, state);
                return Arg<PyGroundConjunctionsIter>(
                    make_bindings_iter<PyGroundConjunctionsIter>(owner(self), s.view, target, partial, limit, true));
            },
            "target"_a, "state"_a, "partial"_a = nb::none(), "limit"_a = nb::none(),
            "The bindings of bindings() with the condition's literals grounded under each: an iterator "
            "(GroundConjunctions) of (binding, static, fluent, derived), the GroundLiterals split by predicate kind in "
            "the condition's literal order. Equalities and numeric constraints are not literals and do not appear.")
        .def(
            "precondition",
            [owner](Self self, SchemaArg schema) {
                const u32 k = schema_index(*self.p->core, schema);
                return make_condition(owner(self), ConjunctiveCondition::precondition(*self.p->core->task, SchemaId{k}));
            },
            "schema"_a,
            "The precondition of a schema (name or index) as a ConjunctiveCondition over its parameters. Its "
            "bindings are those of the precondition alone; bindings(schema) also applies the numeric effect rules.")
        .def_prop_ro(
            "goal_condition",
            [owner](Self self) {
                return Arg<PyGroundCondition>(make_ground_condition(task_owner(owner(self)), GroundCondition::goal(*self.p->core->task)));
            },
            "The goal as a GroundCondition (each literal once, then the numeric constraints).")
        .def_prop_ro(
            "encoding_goal",
            [owner](Self self) { return make_encoding_goal(task_owner(owner(self))); },
            "The goal as written, expanded into signed ground literals for encodings: conjunctions flattened, `forall` "
            "expanded over the objects of the quantified types (constants included, in object order), `imply` with a "
            "static antecedent expanded, negation pushed inward, a disjunction (`or`, `exists`, `imply`, `not and`, "
            "`not forall`) whose disjuncts static atoms decide but one expanded to that one. A tuple of GroundLiterals, "
            "positive ones first, then by predicate and objects, without duplicates. A literal over a static predicate that fails in the initial atoms is kept "
            "(encoding_goal_unsatisfiable). A conjunct that cannot be expanded is left out and clears "
            "encoding_goal_complete. The planner's goal (goal_condition) is unaffected.")
        .def_prop_ro("encoding_goal_complete", [](Self self) { return self.p->core->task->encoding_goal_complete(); },
                     "Whether encoding_goal is the whole goal: False when it has a conjunct that is not expandable "
                     "(a disjunction with two or more disjuncts that static atoms do not decide, a numeric constraint, "
                     "too many quantifier bindings). A task built from a text "
                     "(Task.from_text) has no goal as written: its encoding goal is the goal without the predicates "
                     "that goal normalization introduced, complete iff none were left out.")
        .def_prop_ro("encoding_goal_unsatisfiable", [](Self self) { return self.p->core->task->encoding_goal_unsatisfiable(); },
                     "Whether a static literal of encoding_goal fails in the initial atoms, so that no state is a goal.")
        .def(
            "iter_applicable_actions",
            [owner](Self self, StateLike state) {
                StateArg s = state_arg(*self.p->core, state);
                return iter_applicable(owner(self), s.view);
            },
            "state"_a,
            "The applicable actions of a state as a lazy iterator (ApplicableActions): the actions of a schema are "
            "enumerated only when the iterator reaches it, so stopping early saves the remaining schemas. Same actions "
            "and order as applicable_actions.")
        .def(
            "any_applicable",
            [](Self self, StateLike state) {
                StateArg s = state_arg(*self.p->core, state);
                return any_applicable(*self.p->core->task, s.view);
            },
            "state"_a, "Whether some action is applicable in the state (stops at the first one).")
        .def(
            "is_dead_end",
            [](Self self, StateLike state) {
                StateArg s = state_arg(*self.p->core, state);
                return !any_applicable(*self.p->core->task, s.view);
            },
            "state"_a, "Whether no action is applicable in the state (not any_applicable).")
        .def(
            "derived_atoms",
            [owner](Self self, StateLike state) {
                StateArg s = state_arg(*self.p->core, state);
                return derived_atoms(owner(self), s.view);
            },
            "state"_a,
            "The derived atoms of a state: its fluent atoms closed under the axioms (including the derived predicates "
            "that normalization introduced). Empty for a task without axioms.")
        .def(
            "successors",
            [owner](Self self, StateLike state) {
                StateArg s = state_arg(*self.p->core, state);
                return SuccessorList(successors(owner(self), s.view, true));
            },
            "state"_a, "(Action, State) pairs in canonical order.")
        .def(
            "successor_states",
            [owner](Self self, StateLike state) {
                StateArg s = state_arg(*self.p->core, state);
                return StateList(successors(owner(self), s.view, false));
            },
            "state"_a, "Successor states in canonical order (the labels are those of applicable_actions).")
        .def(
            "apply",
            [owner](Self self, StateLike state, ActionLike action) {
                StateArg s = state_arg(*self.p->core, state);
                return apply(owner(self), s.view, action);
            },
            "state"_a, "action"_a,
            "The successor under an action: an Action, '(schema o1 ... on)', or (schema, objects). Raises ValueError if it "
            "is not applicable.")
        .def(
            "is_goal",
            [](Self self, StateLike state) {
                StateArg s = state_arg(*self.p->core, state);
                return self.p->core->task->is_goal(s.view);
            },
            "state"_a,
            "Whether the goal holds in `state` (derived atoms evaluated through the axioms).")
        .def(
            "is_applicable",
            [](Self self, StateLike state, ActionLike action) {
                StateArg s = state_arg(*self.p->core, state);
                const auto [schema, binding] = action_label(*self.p->core, action, nb::none());
                const ActionLabel label{SchemaId{schema}, {reinterpret_cast<const ObjectId*>(binding.data()), binding.size()}};
                return is_applicable(*self.p->core->task, s.view, label);
            },
            "state"_a, "action"_a,
            "Whether `action` (an Action, '(schema o1 ... on)' or (schema, objects)) is applicable in `state`.")
        .def(
            "action",
            [owner](Self self, SchemaLike schema, ObjectsArg objects) {
                const auto [s, b] = action_label(*self.p->core, schema, objects);
                return make_action(owner(self), s, reinterpret_cast<const ObjectId*>(b.data()), static_cast<u32>(b.size()));
            },
            "schema"_a, "objects"_a = nb::none(),
            "An action label: action('stack', ['a', 'b']), action(2, [0, 1]), action('(stack a b)'). Not checked for "
            "applicability.")
        .def(
            "atom",
            [owner](Self self, FormulaHead predicate, nb::args terms) {
                const LiteralSpec l = formula_args(*self.p->core, predicate, terms);
                if (!l.positive)
                    throw nb::value_error("mymyr: atom() takes an atom; literal() makes a negative literal");
                return Arg<std::variant<PyGroundAtom, PyLiftedAtom>>(make_formula(task_owner(owner(self)), l, false));
            },
            "predicate"_a, "terms"_a,
            "An atom: atom('on', 'a', 'b') (terms are object names, Objects, indices, variables '?x' or Variables; the "
            "predicate a name, an index or a Predicate), or one argument: '(on a b)', ('on', 'a', 'b'), "
            "('on', ['a', 'b']) or a fluent slot. A GroundAtom without variables, else an Atom over its variables "
            "(numbered by first appearance). Arities are checked; whether the atom holds anywhere is not.")
        .def(
            "literal",
            [owner](Self self, FormulaHead predicate, nb::args terms, bool positive) {
                LiteralSpec l = formula_args(*self.p->core, predicate, terms);
                l.positive = l.positive == positive;
                return Arg<std::variant<PyGroundLiteral, PyLiteral>>(make_formula(task_owner(owner(self)), l, true));
            },
            "predicate"_a, "terms"_a, "positive"_a = true,
            "A literal: the arguments of atom(), or an atom or literal (lifted or ground), or '(not (on a b))'; "
            "positive=False negates it. A GroundLiteral without variables, else a Literal.")
        .def(
            "condition",
            [owner](Self self, nb::typed<nb::iterable, ParameterArg> parameters, nb::typed<nb::iterable, LiteralArg> literals,
                    nb::typed<nb::iterable, EqualityArg> equalities, nb::typed<nb::iterable, ConstraintArg> constraints) {
                return make_condition(owner(self), make_condition_value(*self.p->core, parameters, literals, equalities, constraints));
            },
            "parameters"_a, "literals"_a, nb::kw_only(), "equalities"_a = nb::tuple(), "constraints"_a = nb::tuple(),
            "A ConjunctiveCondition over the parameters ('?x', a Variable, or (name, type) / (name, [types]); "
            "untyped ranges over every object). literals: atoms and literals as literal() takes them, their variables "
            "among the parameters; equalities: (lhs, rhs) or (lhs, rhs, positive), or '(= ?x ?y)' / '(!= ?x a)'; "
            "constraints: numeric constraints as PDDL, e.g. '(>= (fuel ?x) (* 2 (distance ?x a)))' (comparators "
            "= != < <= > >=, operators + - * /), or NumericConstraints. Raises ValueError for unknown names, wrong "
            "arities and variables that are no parameters.")
        .def(
            "ground_condition",
            [owner](Self self, nb::typed<nb::iterable, GroundLiteralLike> literals, nb::typed<nb::iterable, ConstraintArg> constraints) {
                return Arg<PyGroundCondition>(
                    make_ground_condition(task_owner(owner(self)), make_ground_condition_value(*self.p->core, literals, constraints)));
            },
            "literals"_a = nb::tuple(), nb::kw_only(), "constraints"_a = nb::tuple(),
            "A GroundCondition: ground literals and atoms as literal() takes them (static, fluent and derived, either "
            "polarity), and ground numeric constraints as PDDL, e.g. '(>= (fuel truck1) 10)'. A goal of the searches "
            "(goal=).")
        .def(
            "state",
            [owner](Self self, AtomsOrWords x, ValuesArg values) {
                PyTaskCore& core = *self.p->core;
                if (nb::isinstance<nb::list>(x) || nb::isinstance<nb::tuple>(x) || nb::isinstance<nb::set>(x) ||
                    nb::isinstance<nb::frozenset>(x))
                {
                    std::vector<GroundAtom> given;
                    for (nb::handle item : nb::borrow<nb::iterable>(x))
                        given.push_back(atom_key(core, item));
                    std::vector<AtomArgs> atoms(given.size());
                    for (usize i = 0; i < atoms.size(); ++i)
                        atoms[i] = AtomArgs{given[i].predicate, given[i].objects};
                    const std::vector<f64> v = numeric_values_arg(core, values);
                    return make_state(owner(self), core.task->make_state(atoms, v));  // invalid_argument -> ValueError
                }
                if (!values.is_none())
                    throw nb::value_error("mymyr: values go with atoms; state words carry their numeric words");
                StateArg s = state_arg(core, x);
                return make_state(owner(self), State(s.view));
            },
            "atoms_or_words"_a, "values"_a = nb::none(),
            "A state from its fluent atoms (strings, tuples or GroundAtoms) and, for a numeric task, the values of its numeric "
            "slots (a sequence in the order of numeric_names, or a dict from those names to values, every slot given); or "
            "a copy of a State; or a state from state words (one [W + NN] row of an array). Derived atoms follow from the "
            "axioms (State.derived_atoms, State.holds). Raises ValueError for static or derived atoms, atoms outside the "
            "reachable domains, and missing or NaN values; OverflowError for a value an int32 slot cannot hold.")
        .def(
            "encode",
            [](Self self, StatesLike states, FrameworkArg framework) {
                StateBatch b = import_task_states(states, *self.p->core->task);
                const Framework fw = parse_framework(framework, nb::none());
                const u32 RW = b.view.words + b.view.numeric_words;  // numeric tasks: [W | NN] rows
                auto block = Block::make(b.view.rows * RW * sizeof(u64));
                auto* out = reinterpret_cast<u64*>(block->data());
                for (u64 i = 0; i < b.view.rows; ++i)
                    std::memcpy(out + i * RW, b.view.row(i), RW * sizeof(u64));
                ArraySpec spec{block, out, rl::DType::U64, {static_cast<i64>(b.view.rows), static_cast<i64>(RW)}, {}, false, true};
                return Arg<ann::Any>(export_array(std::move(spec), fw, default_words(fw)));
            },
            "states"_a, "framework"_a = nb::none(),
            "States as a fresh [N, W] word array (NumPy uint64, torch int64, JAX uint32 [N, 2W]); numeric tasks: "
            "[N, W + NN], the numeric words last.")
        .def(
            "decode",
            [owner](Self self, WordsArg words) {
                PyTaskCore& core = *self.p->core;
                StateBatch b = import_task_states(words, *core.task);
                const u32 NN = b.view.numeric_words, nw = std::min(b.view.words, core.task->words());
                StateList out{nb::list()};
                for (u64 i = 0; i < b.view.rows; ++i)
                {
                    const u64* w = b.view.row(i);
                    out.append(make_state(owner(self), State(w, nw, NN ? w + b.view.words : nullptr, NN)));
                }
                return out;
            },
            "words"_a,
            "States from a word array [N, W] (any framework, W >= words; the words past the task's own are padding and "
            "are not read); numeric tasks: [N, W + NN] rows. Raises ValueError for rows narrower than words, rows that "
            "set atom slots the task does not have, and any rows of a task with lazy atom slots (their numbering is "
            "the task object's own history: pass States instead).");
}

nb::object restore_task(std::string_view kind, std::string a, std::string b, std::string apath, std::string bpath,
                        nb::tuple opts, u64 fingerprint, nb::tuple encoding, bool collapse_unused_parameters);

/// The encoding part of a task pickle: (encoding_fingerprint, lazy slots as bytes; lazy_slots), so the restored task
/// numbers its atoms as the pickled one did when it was pickled.
nb::tuple encoding_state(const Task& T)
{
    std::vector<u64> lazy;
    u64 fingerprint;
    do
    {
        lazy = lazy_slots(T);
        fingerprint = T.encoding_fingerprint();
        // Append counts bracket the hash so that the numbering and fingerprint describe the same snapshot.
    } while (!lazy.empty() && (lazy[0] != T.atoms().fluent_slots() || lazy[1] != T.atoms().derived_slots()));
    return nb::make_tuple(fingerprint,
                          nb::bytes(reinterpret_cast<const char*>(lazy.data()), lazy.size() * sizeof(u64)));
}

nb::object task_reduce(nb::handle self)
{
    const PyTask& task = *nb::inst_ptr<PyTask>(self);
    const PyTaskCore& core = *task.core;
    if (task.frozen_source.is_valid())
        return nb::make_tuple(nb::module_::import_("mymyr._pickle").attr("_restore_frozen_task"),
                              nb::make_tuple(task.frozen_source, atoms_option_name(core.task->options().atoms)));
    nb::object restore = nb::module_::import_("mymyr._pickle").attr("_restore_task");
    const nb::tuple opts = options_tuple(core.task->options());
    const u64 fp = core.task->fingerprint();
    const nb::tuple enc = encoding_state(*core.task);
    if (core.source && core.source->kind == TaskSource::Kind::Pddl)
        return nb::make_tuple(restore, nb::make_tuple(core.data->determinized ? "pddl-determinized" : "pddl", core.source->domain, core.source->problem, core.source->domain_path,
                                                      core.source->problem_path, opts, fp, enc,
                                                      core.data->unused_parameters_collapsed));
    const std::string text = formalism::write_task_text(*core.data, {.encoding_goal = true});
    return nb::make_tuple(restore, nb::make_tuple("text", text, "", "", "", opts, fp, enc,
                                                  core.data->unused_parameters_collapsed));
}

/// Gives the lazy slots of `T` the pickled numbering (encoding_state), then checks the encoding fingerprint.
void restore_encoding(const Task& T, nb::tuple encoding)
{
    if (encoding.size() != 2)
        throw nb::value_error("mymyr: corrupt task pickle (encoding)");
    const nb::bytes lazy_bytes = nb::cast<nb::bytes>(encoding[1]);
    const usize n = lazy_bytes.size() / sizeof(u64);
    if (n)
    {
        std::vector<u64> lazy(n);
        std::memcpy(lazy.data(), lazy_bytes.c_str(), n * sizeof(u64));
        adopt_lazy_slots(T, lazy, "task pickle");
    }
    if (T.encoding_fingerprint() != nb::cast<u64>(encoding[0]))
        throw nb::value_error("mymyr: the restored task encodes states differently from the pickled or saved one (encoding "
                              "fingerprint mismatch): its atom slots or numeric storage changed with mymyr's version");
}

nb::object restore_task(std::string_view kind, std::string a, std::string b, std::string apath, std::string bpath,
                        nb::tuple opts, u64 fingerprint, nb::tuple encoding, bool collapse_unused_parameters)
{
    const TaskOptions options = options_of_tuple(opts);
    std::shared_ptr<const formalism::TaskData> data;
    auto source = std::make_shared<TaskSource>();
    if (kind == "pddl" || kind == "pddl-determinized")
    {
#if defined(MYMYR_HAS_FRONTEND)
        nb::gil_scoped_release release;
        // what loaded under rewards="refuse" loads alike with them dropped
        auto dom = frontend::Domain::from_string(a, apath, {.rewards = frontend::Rewards::Ignore});
        data = dom->instantiate_string(b, bpath, {.collapse_unused_parameters = collapse_unused_parameters});
        if (kind == "pddl-determinized")
        {
            auto det = std::make_shared<formalism::TaskData>(*data);
            det->determinized = true;
            data = std::move(det);
        }
        source->kind = TaskSource::Kind::Pddl;
        source->domain = std::move(a);
        source->problem = std::move(b);
        source->domain_path = std::move(apath);
        source->problem_path = std::move(bpath);
#else
        throw std::runtime_error("mymyr: this build has no PDDL front end; cannot unpickle a task from PDDL");
#endif
    }
    else if (kind == "text")
    {
        std::istringstream in(a);
        data = std::make_shared<const formalism::TaskData>(formalism::read_task_text(in));
        source = nullptr;
    }
    else
        throw nb::value_error("mymyr: unknown task pickle kind");
    CorePtr core = build_core(std::move(data), std::move(source), options);
    if (core->task->fingerprint() != fingerprint)
        throw nb::value_error("mymyr: the restored task differs from the pickled or saved one (content fingerprint mismatch): "
                              "the PDDL or mymyr's normalization changed");
    restore_encoding(*core->task, encoding);
    return nb::cast(PyTask{std::move(core)}, nb::rv_policy::move);
}

nb::bytes to_bytes(const void* p, usize n) { return nb::bytes(static_cast<const char*>(p), n); }

nb::object state_reduce(const PyState& s)
{
    const Task& T = *s.core->task;
    nb::object restore = nb::module_::import_("mymyr._pickle").attr("_restore_state");
    nb::object task = task_object(s.owner);
    std::vector<u64> payload;
    std::string kind;
    if (T.atoms().frozen())
    {
        kind = "w";
        payload.assign(s.s.data(), s.s.data() + s.s.size_words());
    }
    else
    {
        // lazy slots depend on the order of first touch: states cross processes as canonical ids
        kind = "c";
        bits::for_each(s.s.data(), s.s.size_words(),
                       [&](u64 slot) { payload.push_back(T.atoms().canonical(AtomKind::Fluent, static_cast<u32>(slot))); });
    }
    if (s.s.numeric_words())
    {
        // numeric tasks: kind "wn" / "cn", payload = [count, atoms..., numeric words...] (slots in canonical order)
        kind += "n";
        payload.insert(payload.begin(), payload.size());
        payload.insert(payload.end(), s.s.numeric().begin(), s.s.numeric().end());
    }
    return nb::make_tuple(restore, nb::make_tuple(task, T.fingerprint(), kind, to_bytes(payload.data(), payload.size() * sizeof(u64))));
}

nb::object restore_state(nb::handle task, u64 fingerprint, std::string_view kind, nb::bytes payload)
{
    if (!nb::isinstance<PyTask>(task))
        throw nb::type_error("mymyr: _restore_state needs a Task");
    Owner o{nb::inst_ptr<PyTask>(task)->core.get(), nb::borrow(task)};
    const Task& T = *o.core->task;
    if (T.fingerprint() != fingerprint)
        throw nb::value_error("mymyr: the state was pickled from a different task (content fingerprint mismatch)");
    usize n = payload.size() / sizeof(u64);
    std::vector<u64> raw(n);
    if (n)
        std::memcpy(raw.data(), payload.c_str(), n * sizeof(u64));
    const u64 F = T.compiled().layout.fluent_count;
    const u32 slots = T.atoms().fluent_slots();
    std::vector<u64> num;
    if (kind == "wn" || kind == "cn")
    {
        if (n == 0 || raw[0] > n - 1 || n - 1 - raw[0] != T.numeric_words())
            throw nb::value_error("mymyr: corrupt state pickle (numeric words)");
        num.assign(raw.begin() + 1 + static_cast<std::ptrdiff_t>(raw[0]), raw.end());
        raw = std::vector<u64>(raw.begin() + 1, raw.begin() + 1 + static_cast<std::ptrdiff_t>(raw[0]));
        n = raw.size();
        kind = kind.substr(0, 1);
    }
    else if (T.numeric_words())
        throw nb::value_error("mymyr: corrupt state pickle (no numeric words for a numeric task)");
    if (kind == "w")
    {
        // the words of frozen slots: the task restored with the state has the same encoding (restore_task checks it)
        if (!T.atoms().frozen())
            throw nb::value_error("mymyr: corrupt state pickle (state words for a task with lazy atom slots)");
        bool ok = true;
        bits::for_each(raw.data(), static_cast<u32>(n), [&](u64 b) { ok = ok && b < slots; });
        if (!ok)
            throw nb::value_error("mymyr: corrupt state pickle (atom slot out of range)");
        return make_state(o, State(raw.data(), static_cast<u32>(n), num.data(), static_cast<u32>(num.size())));
    }
    if (kind != "c")
        throw nb::value_error("mymyr: unknown state pickle kind");
    StateBuilder b;
    for (u64 c : raw)
    {
        const u32 slot = c < F ? T.atoms().slot_if_any(c) : AtomIndex::k_empty;
        if (slot == AtomIndex::k_empty)
            throw nb::value_error("mymyr: corrupt state pickle (an atom this task has no slot for)");
        b.set(SlotId{slot});
    }
    b.numeric() = std::move(num);
    return make_state(o, b.build());
}

std::string state_str(const PyState& s, usize limit)
{
    const std::vector<std::string> atoms = s.core->task->format_atoms(s.s.view());
    std::string out;
    for (usize i = 0; i < atoms.size() && i < limit; ++i)
        out += (i ? ", " : "") + atoms[i];
    if (atoms.size() > limit)
        out += ", ... (" + std::to_string(atoms.size() - limit) + " more)";
    // numeric tasks: "(function objects)=value" per slot
    const Task& T = *s.core->task;
    for (u32 i = 0; i < T.numeric_slots() && i < limit; ++i)
    {
        std::ostringstream v;
        v << T.numeric_value(s.s.view(), i);
        out += (out.empty() ? "" : ", ") + T.numeric_name(i) + "=" + v.str();
    }
    if (T.numeric_slots() > limit)
        out += ", ... (" + std::to_string(T.numeric_slots() - limit) + " more values)";
    return out;
}

i64 py_hash(u64 h)
{
    const i64 v = static_cast<i64>(h >> 1);
    return v == -1 ? -2 : v;
}
}  // namespace

std::pair<u32, std::vector<u32>> action_label_of(PyTaskCore& core, nb::handle action)
{
    return action_label(core, action, nb::none());
}

GroundLiteral ground_literal_of(PyTaskCore& core, nb::handle literal)
{
    const LiteralSpec l = literal_spec(core, literal);
    if (!l.ground())
        throw nb::value_error(("mymyr: the literal " + nb::cast<std::string>(nb::repr(literal)) +
                               " has variables: literals must be ground")
                                  .c_str());
    return GroundLiteral{ground_atom(l), l.positive};
}

namespace
{
struct FrozenCacheProbe
{
    std::atomic<bool> entering{false};

    void wait()
    {
        nb::gil_scoped_release release;
        entering.wait(false, std::memory_order_acquire);
    }
};

nb::object frozen_task_impl(nb::handle source, std::string_view atoms, FrozenCacheProbe* probe = nullptr,
                            nb::handle locked = {})
{
    const TaskOptions::Atoms mode = atoms == "auto" ? TaskOptions::Atoms::Auto :
                                    atoms == "reachable" ? TaskOptions::Atoms::Reachable :
                                    atoms == "dense" ? TaskOptions::Atoms::Dense : TaskOptions::Atoms::Lazy;
    if (mode == TaskOptions::Atoms::Lazy)
        throw nb::value_error("mymyr: frozen atoms must be 'auto', 'reachable' or 'dense'");
    const Owner owner = owner_of(source);
    TaskPtr twin;
    {
        nb::gil_scoped_release release;
        twin = owner.core->task->frozen(mode);
    }
    if (twin.get() == owner.core->task.get())
        return nb::isinstance<PyHandle>(source) ? nb::inst_ptr<PyHandle>(source)->task : nb::borrow(source);
    nb::object original = nb::isinstance<PyHandle>(source) ? nb::inst_ptr<PyHandle>(source)->task : nb::borrow(source);
    if (probe && !locked.is_valid())
    {
        // No Python calls or safepoints between the handoff and acquiring the cache lock.
        probe->entering.store(true, std::memory_order_release);
        probe->entering.notify_one();
    }
    nb::ft_lock_guard lock(owner.core->frozen_mutex);
    if (locked.is_valid())
        locked();
    auto& cached = owner.core->frozen_cores[twin->uid()];
    if (cached.wrapper.is_valid())
    {
        nb::object wrapper = cached.wrapper();
        if (!wrapper.is_none())
            return wrapper;
    }
    if (!cached.core)
        cached.core = std::make_shared<PyTaskCore>(twin, owner.core->data, owner.core->source);
    nb::object wrapper = nb::cast(PyTask{cached.core, std::move(original)});
    cached.wrapper = nb::weakref(wrapper);
    return wrapper;
}
}  // namespace

nb::object frozen_task(nb::handle source, std::string_view atoms) { return frozen_task_impl(source, atoms); }

std::vector<std::optional<ObjectId>> condition_partial(PyTaskCore& core, const std::shared_ptr<const ConjunctiveCondition>& c,
                                                       nb::handle partial)
{
    return partial_arg(core, Target{0, c, c->arity()}, partial);
}

std::vector<u64> lazy_slots(const Task& T)
{
    std::vector<u64> lazy;
    if (!T.atoms().frozen())
    {
        const u32 nf = T.atoms().fluent_slots(), nd = T.atoms().derived_slots();
        lazy.reserve(2 + u64{nf} + nd);
        lazy.push_back(nf);
        lazy.push_back(nd);
        for (u32 s = 0; s < nf; ++s)
            lazy.push_back(T.atoms().canonical(AtomKind::Fluent, s));
        for (u32 s = 0; s < nd; ++s)
            lazy.push_back(T.atoms().canonical(AtomKind::Derived, s));
    }
    return lazy;
}

void adopt_lazy_slots(const Task& T, std::span<const u64> lazy, const char* what)
{
    const CanonicalLayout& L = T.compiled().layout;
    const usize n = lazy.size();
    if (T.atoms().frozen() || n < 2 || n != 2 + lazy[0] + lazy[1])
        throw nb::value_error((std::string("mymyr: corrupt ") + what + " (lazy atom slots)").c_str());
    const auto refuse = [&] {
        throw nb::value_error((std::string("mymyr: the task cannot number its lazy atom slots as the ") + what +
                               " does (its atoms got slots in another order)")
                                  .c_str());
    };
    // first without assigning slots: the task's numbering so far must agree with the saved one
    const u64 have[2] = {T.atoms().fluent_slots(), T.atoms().derived_slots()};
    for (usize i = 0; i < n - 2; ++i)
    {
        const u64 c = lazy[2 + i];
        const bool fluent = i < lazy[0];
        const u64 slot = fluent ? i : i - lazy[0];
        if (c >= L.total || (c < L.fluent_count) != fluent)
            throw nb::value_error((std::string("mymyr: corrupt ") + what + " (lazy atom slots)").c_str());
        if (T.atoms().find(c) != (slot < have[fluent ? 0 : 1] ? slot : AtomIndex::k_empty))
            refuse();
    }
    for (usize i = 0; i < n - 2; ++i)
        if (T.atoms().intern(lazy[2 + i]) != (i < lazy[0] ? i : i - lazy[0]))
            refuse();  // another thread gave the task's atoms slots meanwhile
}

u64 limit_value(nb::handle limit) { return limit_arg(limit); }

GroundAtom ground_atom_of(const Owner& o, nb::handle atom) { return atom_key(*o.core, atom); }

// ------------------------------------------------------------------------------------------------ bindings

void bind_task(nb::module_& m)
{
    nb::class_<FrozenCacheProbe>(m, "_FrozenCacheProbe")
        .def(nb::init<>())
        .def("wait", &FrozenCacheProbe::wait)
        .def("frozen", [](FrozenCacheProbe& probe, nb::handle source, nb::object locked, std::string_view atoms) {
            return frozen_task_impl(source, atoms, &probe, locked.is_none() ? nb::handle{} : locked);
        }, "source"_a, "locked"_a = nb::none(), "atoms"_a = "auto");
    nb::class_<PyApplicableIter>(m, "ApplicableActions",
                                 "An iterator over the applicable actions of a state (iter_applicable_actions): lazy per "
                                 "schema (the actions of a schema are enumerated when the iterator reaches it), in "
                                 "canonical order. It may be advanced from any thread.")
        .def("__iter__", [](nb::handle self) { return Arg<PyApplicableIter>(nb::borrow(self)); })
        .def("__next__", &applicable_next);

    nb::class_<PyBindingsIter>(m, "Bindings",
                               "An iterator over the bindings of a schema (Actions) or a condition (tuples of Objects) "
                               "in a state (Task.bindings). It may be advanced from any thread, one at a time.")
        .def("__iter__", [](nb::handle self) { return Arg<PyBindingsIter>(nb::borrow(self)); })
        .def("__next__", [](PyBindingsIter& it) { return BindingItem(bindings_next(it)); });
    nb::class_<PyGroundConjunctionsIter>(m, "GroundConjunctions",
                                         "An iterator over (binding, static, fluent, derived) ground literals "
                                         "(Task.ground_conjunctions). It may be advanced from any thread, one at a time.")
        .def("__iter__", [](nb::handle self) { return Arg<PyGroundConjunctionsIter>(nb::borrow(self)); })
        .def("__next__", [](PyGroundConjunctionsIter& it) { return ConjunctionItem(bindings_next(it)); });

    // --- Task
    nb::class_<PyTask> task(m, "Task", nb::is_weak_referenceable(),
                            "An immutable compiled planning task, shared by any number of threads. Per-state methods "
                            "run on the calling thread's workspace; use task.local() for a per-thread handle in hot "
                            "loops.");
    task.def(
            "__init__",
            [](PyTask* self, const FormalismTask& normalized, MYMYR_TASK_OPTION_PARAMS) {
                const TaskOptions o = make_options(MYMYR_TASK_OPTION_VALUES);
                new (self) PyTask{build_core(normalized.t, normalized.source, o)};
            },
            "normalized"_a, MYMYR_TASK_OPTION_ARGS, k_options_doc)
        .def_static(
            "from_text",
            [](const std::filesystem::path& path, MYMYR_TASK_OPTION_PARAMS) {
                const TaskOptions o = make_options(MYMYR_TASK_OPTION_VALUES);
                std::shared_ptr<const formalism::TaskData> data;
                {
                    nb::gil_scoped_release release;
                    data = std::make_shared<const formalism::TaskData>(formalism::read_task_text_file(path.string()));
                }
                return PyTask{build_core(std::move(data), nullptr, o)};
            },
            "path"_a, MYMYR_TASK_OPTION_ARGS,
            "A task in mymyr's normalized text format (formalism::write_task_text writes it).")
#if defined(MYMYR_HAS_FRONTEND)
        .def_static(
            "from_pddl",
            [](Arg<std::variant<PyDomain, std::filesystem::path>> domain, const std::filesystem::path& problem,
               MYMYR_TASK_OPTION_PARAMS, bool collapse_unused_parameters, std::string_view rewards) {
                const TaskOptions o = make_options(MYMYR_TASK_OPTION_VALUES);
                const frontend::Rewards r = rewards_of(rewards);
                PyDomain dom;
                const bool callers = nb::isinstance<PyDomain>(domain);
                if (callers)
                {
                    dom = *nb::inst_ptr<PyDomain>(domain);
                    if (r == frontend::Rewards::Ignore && dom.d->options().rewards != r)
                        throw nb::value_error("mymyr: rewards= belongs to the mymyr.Domain; give it when the domain is "
                                              "read");
                }
                else
                {
                    const std::filesystem::path path = nb::cast<std::filesystem::path>(domain);
                    nb::gil_scoped_release release;
                    dom = load_domain(path, r);
                }
                std::shared_ptr<const formalism::TaskData> data;
                auto source = std::make_shared<TaskSource>();
                {
                    nb::gil_scoped_release release;
                    source->kind = TaskSource::Kind::Pddl;
                    source->domain = dom.text ? *dom.text : std::string();
                    source->domain_path = dom.path;
                    if (callers)
                        source->parsed = dom.d;  // shared with the caller; a domain read here is not kept
                    source->problem = read_problem(problem);
                    source->problem_path = problem.string();
                    data = dom.d->instantiate_file(problem, {.collapse_unused_parameters = collapse_unused_parameters});
                }
                return PyTask{build_core(std::move(data), std::move(source), o)};
            },
            "domain"_a, "problem"_a, MYMYR_TASK_OPTION_ARGS, "collapse_unused_parameters"_a = true,
            "rewards"_a = "refuse",
            "Parse (domain: a path or a mymyr.Domain) and instantiate the problem file.\n\n"
            "collapse_unused_parameters: remove the action parameters that nothing but their type mentions (no "
            "precondition, effect or effect condition), so that one action stands for the actions with any object of the "
            "type; it is written with the first object of the type. False binds them to every object of their type.\n\n"
            "rewards: what to do with PPDDL's rewards, (:goal-reward f) and (increase (reward) f): 'refuse' "
            "(PddlError) or 'ignore' (drop them).")
#endif
        .def("local", [](nb::handle self) { return PyHandle{nb::inst_ptr<PyTask>(self)->core, nb::borrow(self)}; },
             "A per-thread handle: same methods, but the states and actions it creates reference the handle instead of "
             "this shared object (no reference-count contention between threads).")
        .def_prop_ro("uid", [](const PyTask& t) { return t.core->task->uid(); }, "Process-unique id of this instance.")
        .def_prop_ro("fingerprint", [](const PyTask& t) { return t.core->task->fingerprint(); },
                     "Content hash of the normalized task (equal across processes).")
        .def_prop_ro("formalism", [](const PyTask& t) { return FormalismTask{t.core->data, t.core->source}; },
                     "The normalized task (mymyr.formalism.NormalizedTask).")
        .def(
            "to_text",
            [](const PyTask& t) {
                nb::gil_scoped_release release;
                return formalism::write_task_text(*t.core->data, {.encoding_goal = true});
            },
            "The task in mymyr's normalized text format, which Task.from_text reads back into an equal task.\n\n"
            "The format names predicates, functions, actions and the constants of the domain, not the other objects "
            "(object i becomes o<i>).")
        .def(
            "to_pddl",
            [](const PyTask& t, Arg<std::optional<PyState>> start) {
                const PyState* st = nullptr;
                if (!start.is_none())
                {
                    if (!nb::isinstance<PyState>(start))
                        throw nb::type_error("mymyr: start must be a State");
                    st = &state_of(start);
                    if (st->core->task->uid() != t.core->task->uid())
                        throw nb::value_error("mymyr: the start state belongs to another task");
                }
                formalism::PddlFiles f;
                {
                    nb::gil_scoped_release release;
                    if (st == nullptr)
                        f = formalism::write_pddl(*t.core->data);
                    else
                        f = formalism::write_pddl(with_initial_state(*t.core, st->s.view()));
                }
                return nb::make_tuple(f.domain, f.problems.front());
            },
            nb::kw_only(), "start"_a = nb::none(),
            "The task as PDDL, which Task.from_pddl reads back into an equal task.\n\n"
            "The texts describe the normalized task: conditions are conjunctions of literals, and what normalization "
            "compiled into derived predicates stays derived predicates with their rules, but for the goal's, which "
            "are written back into the goal as the formula they stand for. mymyr.write_pddl writes one domain for "
            "several problems.\n\n"
            "Args:\n"
            "    start: A State of this task to write as the problem's initial state (its fluent atoms and numeric "
            "values; the static atoms stay the task's). Default: the task's initial state.\n\n"
            "Returns:\n"
            "    A tuple (domain, problem) of PDDL texts.\n\n"
            "Raises:\n"
            "    ValueError: start belongs to another task.")
        .def_prop_ro("domain_name", [](const PyTask& t) { return t.core->data->domain_name; },
                     "The name of the PDDL domain.")
        .def_prop_ro("problem_name", [](const PyTask& t) { return t.core->data->problem_name; },
                     "The name of the PDDL problem.")
        .def_prop_ro("num_objects", [](const PyTask& t) { return t.core->task->num_objects(); },
                     "The number of objects, constants included.")
        .def_prop_ro("num_schemas", [](const PyTask& t) { return t.core->task->num_actions(); },
                     "The number of action schemas after normalization (an action may become several). Of a "
                     "probabilistic task: the actions, however many outcomes they have.")
        .def_prop_ro("num_predicates", [](const PyTask& t) { return t.core->data->predicates.size(); },
                     "The number of predicates (static, fluent and derived, normalization's included).")
        .def_prop_ro("objects", [](const PyTask& t) {
            std::vector<std::string> v;
            for (const auto& o : t.core->data->objects)
                v.push_back(name_of(*t.core->data, o.name));
            return v;
        }, "Object names by index.")
        .def_prop_ro("schemas", [](const PyTask& t) {
            std::vector<std::string> v;
            for (u32 i = 0, n = t.core->task->num_actions(); i < n; ++i)
                v.push_back(name_of(*t.core->data, t.core->data->schemas[i].name));
            return v;
        }, "Schema names by index.")
        .def_prop_ro("predicates", [](const PyTask& t) {
            std::vector<std::string> v;
            for (const auto& p : t.core->data->predicates)
                v.push_back(name_of(*t.core->data, p.name));
            return v;
        }, "Predicate names by index.")
        .def_prop_ro("words", [](const PyTask& t) { return t.core->task->words(); },
                     "Atom words W of a state row: ceil(num_atoms / 64). Fixed, except under lazy slots (it grows as "
                     "slots are assigned, up to max_words).")
        .def_prop_ro("max_words", [](const PyTask& t) { return t.core->task->max_words(); },
                     "The widest a state of this task can be: words, except under lazy slots (the typed-dense width).")
        .def_prop_ro("num_atoms", [](const PyTask& t) { return t.core->task->atoms().fluent_slots(); },
                     "Fluent atom slots, the bits of a row that can be set: the relaxed-reachable fluent atoms "
                     "('reachable'), every atom of the typed-dense space ('dense'), or the slots assigned so far "
                     "('lazy').")
        .def_prop_ro("atom_mode", [](const PyTask& t) { return atom_mode_name(t.core->task->atoms().mode()); },
                     "How atoms get slots: 'reachable', 'dense' (what atoms='auto' chose, or what was asked for) or "
                     "'lazy'.")
        .def_prop_ro("encoding_fingerprint", [](const PyTask& t) { return t.core->task->encoding_fingerprint(); },
                     "A hash of the state encoding: the slot of every fluent and derived atom, the numeric slots and "
                     "their storage. Two tasks with equal encoding fingerprints read and write rows alike. A function "
                     "of the task and its options, except under lazy slots (it then changes as slots are assigned).")
        .def_prop_ro("label_width", [](const PyTask& t) { return t.core->label_width; }, "Largest schema arity.")
        .def_prop_ro("derived_words", [](const PyTask& t) { return (t.core->task->atoms().derived_slots() + 63) / 64; },
                     "u64 words of the derived-atom bitset of a state (rl.expand(..., derived=True)); 0 without derived "
                     "atoms.")
        .def_prop_ro("numeric_slots", [](const PyTask& t) { return t.core->task->numeric_slots(); },
                     "Numeric fluent slots (ground fluent functions with a value; 0 for classical tasks).")
        .def_prop_ro("numeric_words", [](const PyTask& t) { return t.core->task->numeric_words(); },
                     "u64 words per state holding the numeric values (after the atom words in rl rows).")
        .def_prop_ro("numeric_storage", [](const PyTask& t) -> Arg<std::optional<std::string>> {
            if (t.core->task->numeric_slots() == 0)
                return nb::none();
            return nb::str(t.core->task->numeric_storage() == NumericStorage::I32 ? "i32" : "f64");
        }, "'i32' (two int32 per word) or 'f64' (one double per word); None without numeric slots.")
        .def_prop_ro("numeric_names", [](const PyTask& t) {
            std::vector<std::string> v;
            for (u32 i = 0; i < t.core->task->numeric_slots(); ++i)
                v.push_back(t.core->task->numeric_name(i));
            return v;
        }, "The ground function of each numeric slot, e.g. '(fuel truck1)'.")
        .def_prop_ro("has_axioms", [](const PyTask& t) { return t.core->task->has_axioms(); },
                     "Whether the task has axioms (derived predicates).")
        .def_prop_ro("options", [](const PyTask& t) {
            const nb::tuple o = options_tuple(t.core->task->options());
            nb::typed<nb::dict, std::string, ann::Any> d{nb::dict()};
            d["atoms"] = o[0];
            d["matching"] = o[1];
            d["fc_free_params"] = o[2];
            d["numeric_storage"] = o[3];
            d["numeric_quantum"] = o[4];
            d["numeric_tolerant"] = o[5];
            d["reachability_budget"] = o[6];
            return d;
        }, "The construction options, as keyword arguments of Task.from_pddl.")
        .def_prop_ro("info", [](const PyTask& t) {
            const TaskInfo& i = t.core->task->info();
            nb::typed<nb::dict, std::string, ann::Any> d{nb::dict()};
            d["atom_mode"] = atom_mode_name(i.atom_mode);
            d["dense_fluent"] = i.dense_fluent;
            d["dense_derived"] = i.dense_derived;
            d["reachable_fluent"] = i.reachable_fluent;
            d["reachable_derived"] = i.reachable_derived;
            d["reachability_steps"] = i.reachability_steps;
            d["reachability_complete"] = i.reachability_complete;
            d["build_seconds"] = i.build_s;
            return d;
        }, "Construction facts: atom_mode, the typed-dense and relaxed-reachable atom counts (dense_fluent, "
           "dense_derived, reachable_fluent, reachable_derived; the latter 0 when the analysis did not run or did not "
           "finish), reachability_steps, reachability_complete, build_seconds.")
        .def(
            "atom_metadata",
            [](const PyTask& t, FrameworkArg framework) {
                const Framework fw = parse_framework(framework, nb::none());
                std::shared_ptr<const rl::ArrayBundle> b;
                {
                    nb::gil_scoped_release release;
                    b = t.core->atom_metadata();
                }
                return nb::borrow<BundleDict>(export_bundle(b, fw, default_words(fw)));
            },
            "framework"_a = nb::none(),
            "Atom metadata for encoders, zero-copy views of a cached snapshot: atom_pred, atom_args (CSR with "
            "atom_args_offsets), atom_args_padded, atom_cid, pred_slots / pred_slot_offsets, pred_arity, pred_kind, "
            "derived_* (with derived_pred_slots / derived_pred_slot_offsets) and static_* atoms, and scalars "
            "(num_atoms, num_objects, atom_mode: 0 lazy, 1 dense, 2 reachable, ...). Under fixed slots (every mode but "
            "lazy) the slots of a predicate are one range, ascending in the lexicographic order of their object "
            "tuples: predicate p's fluent slots are pred_slot_offsets[p] .. pred_slot_offsets[p + 1] - 1 (pred_slots "
            "is the identity; derived ones likewise). Under lazy slots the snapshot covers the slots assigned so far, "
            "and pred_slots lists each predicate's slots.")
        .def(
            "device_arrays",
            [](const PyTask& t, IntArg version_in, FrameworkArg framework) {
                const u32 version = int_arg<u32>(version_in, "version");
                const Framework fw = parse_framework(framework, nb::none());
                std::shared_ptr<const rl::ArrayBundle> b;
                {
                    nb::gil_scoped_release release;
                    b = t.core->device_arrays(version);
                }
                return nb::borrow<BundleDict>(export_bundle(b, fw, default_words(fw)));
            },
            "version"_a = rl::k_device_arrays_version, "framework"_a = nb::none(),
            "The flat, versioned POD export of the task: scalars plus arrays (a dict: a JAX pytree or torch "
            "tensors). Version 1 = atom metadata + init + goal masks + canonical layout + schema table; version 2 (the "
            "default) adds section 'plan': the matcher tables of the lifted successor generator as offsets (plan_*, "
            "section_core, section_plan), which mymyr.cuda.DeviceTask uploads.")
        .def(
            "goal_masks",
            [](const PyTask& t, FrameworkArg framework) {
                const Framework fw = parse_framework(framework, nb::none());
                auto g = t.core->goal_masks();
                if (!g->undecided.empty())
                    throw nb::value_error(("mymyr: the goal has " + g->undecided +
                                           "; a mask test cannot decide it (rl.is_goal does; encoding.goal_masks makes "
                                           "goal inputs of encoders)")
                                              .c_str());
                auto one = [&](const std::vector<u64>& v) {
                    ArraySpec s{std::shared_ptr<const void>(g, v.data()), v.data(), rl::DType::U64,
                                {static_cast<i64>(v.size())}, {}, true, true};
                    return export_array(std::move(s), fw, default_words(fw));
                };
                return nb::typed<nb::tuple, ann::Any, ann::Any>(nb::make_tuple(one(g->pos), one(g->neg)));
            },
            "framework"_a = nb::none(),
            "(gpos, gneg): the goal as masks over the state words, its positive and its negative fluent atoms "
            "(zero-copy, read-only). Raises ValueError for a goal that the masks do not decide: derived literals, "
            "numeric constraints, a statically false part, or a positive literal over an atom that no reachable state "
            "has.")
        .def("__reduce__", &task_reduce)
        .def("__repr__", [](const PyTask& t) {
            return "Task(" + t.core->data->domain_name + "/" + t.core->data->problem_name + ", " +
                   std::to_string(t.core->task->num_objects()) + " objects, " + std::to_string(t.core->task->num_actions()) +
                   " schemas, " + atom_mode_name(t.core->task->atoms().mode()) + " slots" +
                   (t.core->task->is_probabilistic() ? ", probabilistic)" : ")");
        });
    bind_task_api(task);
#if defined(MYMYR_HAS_FRONTEND)
    bind_problems(task);
#endif

    // --- TaskHandle
    nb::class_<PyHandle> handle(m, "TaskHandle", nb::is_weak_referenceable(),
                                "A per-thread handle of a Task (task.local()): the Task's per-state methods, without "
                                "sharing a Python object between threads.");
    handle.def_prop_ro("task", [](const PyHandle& h) { return Arg<PyTask>(h.task); },
                       "The Task this handle serves.")
        .def("__reduce__", [](const PyHandle& h) {
            return nb::make_tuple(nb::module_::import_("mymyr._pickle").attr("_restore_handle"), nb::make_tuple(h.task));
        })
        .def("__repr__", [](const PyHandle& h) { return "TaskHandle(" + h.core->data->problem_name + ")"; });
    bind_task_api(handle);

    // --- State
    nb::class_<PyState>(m, "State",
                        "A state: an immutable value (its fluent atoms as u64 words) plus the task it belongs to. "
                        "Hashable; equal to the states of the same task instance with the same atoms; picklable.")
        .def("__eq__",
             [](const PyState& a, nb::handle b) -> nb::object {
                 if (!is_state(b))
                     return nb::borrow(Py_NotImplemented);
                 const PyState& o = state_of(b);
                 return nb::bool_(a.core->task->uid() == o.core->task->uid() && a.s == o.s);
             })
        .def("__ne__",
             [](const PyState& a, nb::handle b) -> nb::object {
                 if (!is_state(b))
                     return nb::borrow(Py_NotImplemented);
                 const PyState& o = state_of(b);
                 return nb::bool_(!(a.core->task->uid() == o.core->task->uid() && a.s == o.s));
             })
        .def("__hash__", [](const PyState& s) { return py_hash(hash::combine(s.core->task->uid(), s.s.hash())); })
        .def("__len__", [](const PyState& s) { return s.s.count(); }, "Number of true fluent atoms.")
        .def_prop_ro("words",
                     [](nb::handle self) {
                         const PyState& s = state_of(self);
                         const size_t shape[1] = {s.s.size_words()};
                         return nb::ndarray<nb::numpy, const u64, nb::ndim<1>>(s.s.data(), 1, shape, self);
                     },
                     "The trimmed state words as a read-only NumPy uint64 view.")
        .def_prop_ro("num_words", [](const PyState& s) { return s.s.size_words(); },
                     "The number of 64-bit words of the state's row (atom words, then numeric words).")
        .def("numeric_values",
             [](const PyState& s) {
                 const std::vector<f64> v = s.core->task->numeric_values(s.s.view());
                 auto* data = new f64[std::max<usize>(1, v.size())];
                 std::copy(v.begin(), v.end(), data);
                 nb::capsule owner(data, [](void* p) noexcept { delete[] static_cast<f64*>(p); });
                 const size_t shape[1] = {v.size()};
                 return nb::ndarray<nb::numpy, f64, nb::ndim<1>>(data, 1, shape, owner);
             },
             "The values of the task's numeric slots (task.numeric_names) as a new float64 array (empty for classical "
             "tasks).")
        .def_prop_ro("numeric_words",
                     [](nb::handle self) {
                         const PyState& s = state_of(self);
                         const size_t shape[1] = {s.s.numeric_words()};
                         return nb::ndarray<nb::numpy, const u64, nb::ndim<1>>(s.s.numeric().data(), 1, shape, self);
                     },
                     "The numeric words as a read-only NumPy uint64 view (task.numeric_storage encoding; empty for "
                     "classical tasks).")
        .def_prop_ro("task", [](const PyState& s) { return task_object(s.owner); },
                     "The Task this state belongs to.")
        .def_prop_ro("owner", [](const PyState& s) { return Arg<std::variant<PyTask, PyHandle>>(s.owner); },
                     "The Task or TaskHandle that created it.")
        .def("canonical_hash", [](const PyState& s) { return s.core->task->canonical_hash(s.s.view()); },
             "Hash over the canonical ids of the true atoms: equal for equal states of tasks with equal content, under "
             "any slot numbering.")
        .def("atom_slots",
             [](const PyState& s) {
                 std::vector<u32> slots;
                 bits::for_each(s.s.data(), s.s.size_words(), [&](u64 b) { slots.push_back(static_cast<u32>(b)); });
                 return slots;
             },
             "Slots of the true fluent atoms (ascending).")
        .def("atoms",
             [](const PyState& s) {
                 const Owner o{s.core, s.owner};
                 AtomList out{nb::list()};
                 const AtomIndex& A = s.core->task->atoms();
                 for (const u32 b : A.slots_in_canonical_order(AtomKind::Fluent, s.s.data(), s.s.size_words()))
                 {
                     const SlotId slot{b};
                     const auto args = A.arguments(slot);
                     out.append(make_ground_atom(task_owner(o), GroundAtom{A.predicate(slot),
                                                                           std::vector<ObjectId>(args.begin(), args.end())}));
                 }
                 return out;
             },
             "The true fluent atoms, by predicate and then by arguments in the task's canonical atom order (the same "
             "order under every atom mode).")
        .def("holds",
             [](const PyState& s, HoldsArg formula) { return holds_arg(s, formula); }, "formula"_a,
             "Truth of a ground atom (a GroundAtom, '(on a b)', ('on', 'a', 'b') or a slot), a GroundLiteral or "
             "'(not (on a b))', or a GroundCondition: fluent atoms from the state, static ones from the task, derived "
             "ones by evaluating the axioms, numeric constraints by the state's values.")
        .def("is_goal", [](const PyState& s) { return s.core->task->is_goal(s.s.view()); },
             "Whether the task's goal holds in this state.")
        .def("applicable_actions",
             [](const PyState& s) { return applicable_actions(Owner{s.core, s.owner}, s.s.view()); },
             "The applicable actions (Task.applicable_actions).")
        .def("iter_applicable_actions",
             [](const PyState& s) { return iter_applicable(Owner{s.core, s.owner}, s.s.view()); },
             "The applicable actions as a lazy iterator (Task.iter_applicable_actions).")
        .def("any_applicable",
             [](const PyState& s) { return any_applicable(*s.core->task, s.s.view()); },
             "Whether some action is applicable (stops at the first one).")
        .def("is_dead_end",
             [](const PyState& s) { return !any_applicable(*s.core->task, s.s.view()); },
             "Whether no action is applicable (not any_applicable).")
        .def("derived_atoms", [](const PyState& s) { return derived_atoms(Owner{s.core, s.owner}, s.s.view()); },
             "The derived atoms: the fluent atoms closed under the axioms (Task.derived_atoms).")
        .def("successors",
             [](const PyState& s) { return SuccessorList(successors(Owner{s.core, s.owner}, s.s.view(), true)); },
             "(Action, State) pairs (Task.successors).")
        .def("successor_states",
             [](const PyState& s) { return StateList(successors(Owner{s.core, s.owner}, s.s.view(), false)); },
             "Successor states (Task.successor_states).")
        .def("apply",
             [](const PyState& s, ActionLike action) { return apply(Owner{s.core, s.owner}, s.s.view(), action); },
             "action"_a,
             "The successor under `action` (an Action, '(schema o1 ... on)' or (schema, objects)).\n\nRaises:\n    "
             "ValueError: the action is not applicable in this state.")
        .def("__reduce__", &state_reduce)
        .def("__str__", [](const PyState& s) { return "{" + state_str(s, ~usize{0}) + "}"; })
        .def("__repr__", [](const PyState& s) { return "State({" + state_str(s, 8) + "})"; });

    // --- Action
    nb::class_<PyAction>(m, "Action",
                         "An action label (schema, binding): the schema's parameters bound to objects. "
                         "Equal to the labels of the same task with the same schema and binding.")
        .def_prop_ro("schema", [](const PyAction& a) { return a.schema; },
                     "The index of the action's schema in Task.formalism.schemas.")
        .def_prop_ro("binding", [](const PyAction& a) {
            nb::list l;
            for (u32 o : a.binding)
                l.append(o);
            return nb::typed<nb::tuple, int, nb::ellipsis>(nb::tuple(l));
        },
                     "The object indices bound to the schema's parameters, in parameter order (a tuple of ints).")
        .def_prop_ro("label", [](nb::handle self) {
            nb::object b = self.attr("binding");
            return nb::typed<nb::tuple, int, nb::typed<nb::tuple, int, nb::ellipsis>>(
                nb::make_tuple(nb::inst_ptr<PyAction>(self)->schema, b));
        }, "(schema, binding)")
        .def_prop_ro("name", [](const PyAction& a) { return name_of(*a.core->data, a.core->data->schemas[a.schema].name); },
                     "The schema name.")
        .def_prop_ro("objects", [](const PyAction& a) {
            std::vector<std::string> v;
            for (u32 o : a.binding)
                v.push_back(name_of(*a.core->data, a.core->data->objects[o].name));
            return v;
        }, "Object names of the binding (the collapsed parameters of the schema are not bound; str() writes their "
           "representatives).")
        .def_prop_ro("arity", [](const PyAction& a) { return a.binding.size(); },
                     "The number of bound parameters (the schema's arity, normalization's parameters included, the "
                     "collapsed ones not).")
        .def_prop_ro("original_arity", [](const PyAction& a) { return a.core->data->schemas[a.schema].original_arity; },
                     "Parameters written in the PDDL (the rest were introduced by normalization).")
        .def_prop_ro("task", [](const PyAction& a) { return task_object(a.owner); },
                     "The Task this action belongs to.")
        .def("apply",
             [](const PyAction& a, StateLike state) {
                 const Owner o{a.core, a.owner};
                 StateArg s = state_arg(*a.core, state);
                 return make_state(o, apply_action(*a.core->task, s.view, a.label()));
             },
             "state"_a,
             "The successor of `state` under this action.\n\nRaises:\n    ValueError: the action is not applicable "
             "in `state`, or `state` belongs to another task.")
        .def("is_applicable",
             [](const PyAction& a, StateLike state) {
                 StateArg s = state_arg(*a.core, state);
                 return is_applicable(*a.core->task, s.view, a.label());
             },
             "state"_a,
             "Whether this action is applicable in `state` (its precondition holds and its effects are defined).")
        .def("__eq__",
             [](const PyAction& a, nb::handle b) -> nb::object {
                 if (!nb::isinstance<PyAction>(b))
                     return nb::borrow(Py_NotImplemented);
                 const PyAction& o = *nb::inst_ptr<PyAction>(b);
                 return nb::bool_(a.core->task->uid() == o.core->task->uid() && a.schema == o.schema && a.binding == o.binding);
             })
        .def("__ne__",
             [](const PyAction& a, nb::handle b) -> nb::object {
                 if (!nb::isinstance<PyAction>(b))
                     return nb::borrow(Py_NotImplemented);
                 const PyAction& o = *nb::inst_ptr<PyAction>(b);
                 return nb::bool_(!(a.core->task->uid() == o.core->task->uid() && a.schema == o.schema && a.binding == o.binding));
             })
        .def("__hash__", [](const PyAction& a) {
            u64 h = hash::combine(a.core->task->uid(), a.schema);
            for (u32 o : a.binding)
                h = hash::combine(h, o);
            return py_hash(h);
        })
        .def("__reduce__", [](const PyAction& a) {
            nb::list b;
            for (u32 o : a.binding)
                b.append(o);
            return nb::make_tuple(nb::module_::import_("mymyr._pickle").attr("_restore_action"),
                                  nb::make_tuple(task_object(a.owner), a.core->task->fingerprint(), a.schema, nb::tuple(b)));
        })
        .def("__str__", [](const PyAction& a) { return action_str(a); })
        .def("__repr__", [](const PyAction& a) { return "Action" + action_str(a); });

    m.def(
        "write_pddl",
        [](nb::typed<nb::sequence, PyTask> tasks) {
            std::vector<const formalism::TaskData*> data;
            std::vector<std::shared_ptr<const formalism::TaskData>> keep;
            for (nb::handle h : tasks)
            {
                if (!nb::isinstance<PyTask>(h))
                    throw nb::type_error("mymyr: write_pddl takes a sequence of Tasks");
                keep.push_back(nb::inst_ptr<PyTask>(h)->core->data);
                data.push_back(keep.back().get());
            }
            formalism::PddlFiles f;
            {
                nb::gil_scoped_release release;
                f = formalism::write_pddl(data);
            }
            return nb::make_tuple(f.domain, f.problems);
        },
        "tasks"_a,
        "Tasks of one domain as PDDL: a tuple (domain, problems) with one problem text per task.\n\n"
        "Each problem's goal holds the derived predicates normalization introduced for it as the formula they stand "
        "for, so that the domain is shared (Task.to_pddl writes them into the domain instead). Raises ValueError when "
        "the tasks do not share their domain, or for no tasks.");

    // --- pickling helpers (module-level, so pickle can find them by name)
    m.def("_restore_task", &restore_task);
    m.def("_restore_state", &restore_state);
    m.def("_restore_action", [](nb::handle task, u64 fingerprint, u32 schema, nb::tuple binding) {
        if (!nb::isinstance<PyTask>(task))
            throw nb::type_error("mymyr: _restore_action needs a Task");
        PyTaskCore& core = *nb::inst_ptr<PyTask>(task)->core;
        if (core.task->fingerprint() != fingerprint)
            throw nb::value_error("mymyr: the action was pickled from a different task (content fingerprint mismatch)");
        const auto [s, b] = action_label(core, nb::int_(schema), binding);
        return make_action(Owner{&core, nb::borrow(task)}, s, reinterpret_cast<const ObjectId*>(b.data()), static_cast<u32>(b.size()));
    });
    m.def("_restore_handle", [](nb::handle task) {
        if (!nb::isinstance<PyTask>(task))
            throw nb::type_error("mymyr: _restore_handle needs a Task");
        return PyHandle{nb::inst_ptr<PyTask>(task)->core, nb::borrow(task)};
    });
}
}  // namespace mymyr::python
