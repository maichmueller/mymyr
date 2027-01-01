// mymyr.Task.from_problem and Task.variant: a task from objects, atoms, values and a goal given as Python values. The
// values are written as a PDDL problem (frontend::problem_text) that the front end reads, so the task pickles as every
// task of PDDL does.

#include "formalism_task.hpp"
#include "formalism_views.hpp"
#include "py_domain.hpp"
#include "py_formula.hpp"
#include "py_task.hpp"

#include "mymyr/formalism/pddl_writer.hpp"
#include "mymyr/frontend/problem.hpp"

#include <nanobind/nanobind.h>
#include <nanobind/stl/filesystem.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/string_view.h>
#include <nanobind/stl/variant.h>

#include <algorithm>
#include <cmath>
#include <map>
#include <mutex>
#include <optional>
#include <set>

namespace nb = nanobind;
using namespace nb::literals;

namespace mymyr::python
{
namespace
{
using frontend::ProblemSpec;

/// A ground atom or literal as from_problem and variant take it: the forms of Task.literal, by names.
using NamedLiteral = std::variant<PyGroundAtom, PyGroundLiteral, std::string, AtomTuple>;
using NamedLiterals = nb::typed<nb::iterable, NamedLiteral>;
using ObjectTypes = std::optional<std::variant<std::string, nb::typed<nb::sequence, std::string>>>;
// (an argument with the default None is declared without None in its type: the default adds it)
using ObjectsArg = Arg<std::variant<nb::typed<nb::dict, std::string, ObjectTypes>, nb::typed<nb::sequence, std::string>>>;
using NamesArg = Arg<nb::typed<nb::iterable, std::string>>;
using InitArg = Arg<NamedLiterals>;
using VariantInitArg = Arg<std::variant<PyState, NamedLiterals>>;
using NamedValuesArg = Arg<nb::typed<nb::dict, std::variant<std::string, AtomTuple>, double>>;
using GoalArg = Arg<std::variant<std::string, NamedLiterals>>;
using DomainArg = Arg<std::variant<PyDomain, std::filesystem::path>>;

/// Runs `f` and names the entry in its refusal: "mymyr: init[1]: empty atom string".
template<class F>
auto in_entry(const std::string& entry, F&& f)
{
    try
    {
        return f();
    }
    catch (const nb::builtin_exception& e)
    {
        std::string_view what = e.what();
        if (what.starts_with("mymyr: "))
            what.remove_prefix(7);
        throw nb::builtin_exception(e.type(), ("mymyr: " + entry + ": " + std::string(what)).c_str());
    }
}

std::string indexed(const char* list, usize i) { return std::string(list) + "[" + std::to_string(i) + "]"; }

std::string keyed(const char* dict, nb::handle key) { return std::string(dict) + "[" + nb::repr(key).c_str() + "]"; }

std::string text_of(nb::handle h, const char* what)
{
    if (!nb::isinstance<nb::str>(h))
        throw nb::type_error((std::string("mymyr: ") + what).c_str());
    return nb::cast<std::string>(h);
}

std::string name_in(const formalism::TaskData& d, formalism::Str s) { return std::string(d.str(s)); }

ProblemSpec::Literal ground_literal_of(const formalism::TaskData& d, PredicateId predicate,
                                       const std::vector<ObjectId>& objects, bool positive)
{
    ProblemSpec::Literal l{name_in(d, d.predicates[predicate.v].name), {}, positive};
    for (const ObjectId o : objects)
        l.objects.push_back(name_in(d, d.objects[o.v].name));
    return l;
}

/// The name of a term of an atom tuple.
std::string term_name(nb::handle h)
{
    if (nb::isinstance<ObjectView>(h))
    {
        const ObjectView& v = *nb::inst_ptr<ObjectView>(h);
        return name_in(v.d(), v.d().objects[v.i].name);
    }
    return text_of(h, "the objects of an atom are names or Objects (an index says nothing about a new problem)");
}

/// The head and the arguments of '(on a b)' or ('on', 'a', 'b') or ('on', ['a', 'b']).
std::pair<std::string, std::vector<std::string>> term_parts(nb::handle x)
{
    std::pair<std::string, std::vector<std::string>> out;
    if (nb::isinstance<nb::str>(x))
    {
        std::vector<std::string> t = tokens(nb::cast<std::string_view>(x));
        if (t.empty())
            throw nb::value_error("mymyr: empty atom string");
        out.first = std::move(t.front());
        out.second.assign(std::make_move_iterator(t.begin() + 1), std::make_move_iterator(t.end()));
        return out;
    }
    if (!nb::isinstance<nb::sequence>(x))
        throw nb::type_error("mymyr: expected an atom or literal: a GroundAtom or GroundLiteral, '(on a b)', "
                             "'(not (on a b))' or ('on', 'a', 'b')");
    const nb::sequence seq = nb::borrow<nb::sequence>(x);
    const usize n = nb::len(seq);
    if (n == 0)
        throw nb::value_error("mymyr: empty atom");
    const nb::object head = seq[0];
    if (nb::isinstance<PredicateView>(head))
    {
        const PredicateView& v = *nb::inst_ptr<PredicateView>(head);
        out.first = name_in(v.d(), v.d().predicates[v.i].name);
    }
    else
        out.first = text_of(head, "the predicate of an atom is a name or a Predicate");
    if (n == 2 && !nb::isinstance<nb::str>(seq[1]) && !nb::isinstance<ObjectView>(seq[1]) &&
        nb::isinstance<nb::iterable>(seq[1]))
        for (nb::handle o : nb::borrow<nb::iterable>(seq[1]))
            out.second.push_back(term_name(o));
    else
        for (usize i = 1; i < n; ++i)
            out.second.push_back(term_name(seq[i]));
    return out;
}

ProblemSpec::Literal literal_of(nb::handle x)
{
    if (nb::isinstance<PyGroundAtom>(x))
    {
        const PyGroundAtom& a = *nb::inst_ptr<PyGroundAtom>(x);
        return ground_literal_of(*a.o.data, a.a.predicate, a.a.objects, true);
    }
    if (nb::isinstance<PyGroundLiteral>(x))
    {
        const PyGroundLiteral& a = *nb::inst_ptr<PyGroundLiteral>(x);
        return ground_literal_of(*a.o.data, a.l.atom.predicate, a.l.atom.objects, a.l.positive);
    }
    if (nb::isinstance<nb::str>(x))
    {
        auto [head, args] = term_parts(x);
        if (head != "not")
            return {std::move(head), std::move(args), true};
        if (args.empty())
            throw nb::value_error("mymyr: empty atom string");
        std::string predicate = std::move(args.front());
        args.erase(args.begin());
        return {std::move(predicate), std::move(args), false};
    }
    auto [head, args] = term_parts(x);
    return {std::move(head), std::move(args), true};
}

std::vector<ProblemSpec::Literal> literals_of(nb::handle x, const char* what)
{
    if (nb::isinstance<nb::str>(x) || !nb::isinstance<nb::iterable>(x))
        throw nb::type_error((std::string("mymyr: ") + what + " is a list of atoms").c_str());
    std::vector<ProblemSpec::Literal> out;
    for (nb::handle item : nb::borrow<nb::iterable>(x))
        out.push_back(in_entry(indexed(what, out.size()), [&] { return literal_of(item); }));
    return out;
}

std::vector<ProblemSpec::Object> objects_of_arg(nb::handle x, const char* what)
{
    std::vector<ProblemSpec::Object> out;
    const std::string usage = std::string("mymyr: ") + what + " is a dict from names to types, or a list of names";
    if (x.is_none())
        return out;
    if (nb::isinstance<nb::dict>(x))
    {
        for (auto [name, type] : nb::borrow<nb::dict>(x))
        {
            ProblemSpec::Object o{text_of(name, usage.c_str() + 7), {}};
            if (nb::isinstance<nb::str>(type))
                o.types.push_back(nb::cast<std::string>(type));
            else if (!type.is_none())
                in_entry(keyed(what, name), [&] {
                    constexpr const char* k_type = "the type of an object is a name, a list of names (either) or None";
                    if (!nb::isinstance<nb::iterable>(type))
                        throw nb::type_error((std::string("mymyr: ") + k_type).c_str());
                    for (nb::handle t : nb::borrow<nb::iterable>(type))
                        o.types.push_back(text_of(t, k_type));
                });
            out.push_back(std::move(o));
        }
        return out;
    }
    if (nb::isinstance<nb::str>(x) || !nb::isinstance<nb::iterable>(x))
        throw nb::type_error(usage.c_str());
    for (nb::handle name : nb::borrow<nb::iterable>(x))
        out.push_back(in_entry(indexed(what, out.size()),
                               [&] { return ProblemSpec::Object{text_of(name, "a name is a str"), {}}; }));
    return out;
}

std::vector<ProblemSpec::Value> values_of(nb::handle x)
{
    std::vector<ProblemSpec::Value> out;
    if (x.is_none())
        return out;
    if (!nb::isinstance<nb::dict>(x))
        throw nb::type_error("mymyr: values is a dict from ground functions, e.g. '(fuel truck1)', to numbers");
    for (auto [key, value] : nb::borrow<nb::dict>(x))
        out.push_back(in_entry(keyed("values", key), [&] {
            auto [function, args] = term_parts(key);
            double v;
            if (!nb::try_cast(value, v))
                throw nb::type_error("mymyr: a value is a number");
            return ProblemSpec::Value{std::move(function), std::move(args), v};
        }));
    return out;
}

/// Puts a goal argument into the spec: a str is a PDDL formula, anything else a list of literals.
void set_goal(ProblemSpec& spec, nb::handle goal)
{
    if (nb::isinstance<nb::str>(goal))
        spec.goal_text = nb::cast<std::string>(goal);
    else
        spec.goal = literals_of(goal, "goal");
}

/// An error of reading `problem`, which was written from the values and which the caller has not seen: in place of a
/// line number, the message names the goal or metric when the line lies in that section, and quotes the line.
frontend::PddlError in_written(const frontend::PddlError& e, std::string_view problem)
{
    std::string_view section, line;
    u32 number = 0;
    for (usize begin = 0; begin < problem.size() && number < e.line();)
    {
        const usize end = std::min(problem.find('\n', begin), problem.size());
        line = problem.substr(begin, end - begin);
        begin = end + 1;
        ++number;
        if (line.starts_with("  (:"))
            section = line.substr(4, line.find_first_of(" )", 4) - 4);
    }
    if (e.line() == 0 || number != e.line())
        return e;
    const usize first = line.find_first_not_of(" \t");
    line.remove_prefix(first == std::string_view::npos ? line.size() : first);
    std::string message;
    if (section == "goal" || section == "metric")
        message = std::string(section) + ": ";
    message += e.message();
    constexpr usize k_quoted = 120;
    if (!section.empty())
        message += " (in '" + std::string(line.substr(0, k_quoted)) + (line.size() > k_quoted ? "..." : "") +
                   "' of the problem written from the values)";
    else
        message += " (in the problem written from the values)";
    return frontend::PddlError(message, "", 0, e.action());
}

/// The task of a spec of `domain`: its PDDL problem, read; the task pickles as the two texts. With `keep` the task
/// keeps the parsed domain, which others hold too: the caller's mymyr.Domain, or the one of the task that it is a
/// variant of.
Arg<PyTask> make_task(const PyDomain& domain, bool keep, const ProblemSpec& spec, const TaskOptions& options,
                      bool collapse_unused_parameters)
{
    std::shared_ptr<const formalism::TaskData> data;
    auto source = std::make_shared<TaskSource>();
    {
        nb::gil_scoped_release release;
        source->kind = TaskSource::Kind::Pddl;
        source->domain = domain.text ? *domain.text : std::string();
        source->domain_path = domain.path;
        if (keep)
            source->parsed = domain.d;
        source->problem = frontend::problem_text(*domain.d, spec);
        try
        {
            data = domain.d->instantiate_string(source->problem, "",
                                                {.collapse_unused_parameters = collapse_unused_parameters});
        }
        catch (const frontend::PddlError& e)
        {
            throw in_written(e, source->problem);
        }
    }
    return nb::cast(PyTask{build_core(std::move(data), std::move(source), options)}, nb::rv_policy::move);
}

/// The parsed domain of the PDDL `text` read from `path`: one for all tasks that ask while one of them keeps it.
std::shared_ptr<const frontend::Domain> shared_domain(const std::string& text, const std::string& path)
{
    static std::mutex mutex;
    static std::map<std::pair<std::string, std::string>, std::weak_ptr<const frontend::Domain>> domains;
    const std::pair key{text, path};
    {
        const std::lock_guard lock(mutex);
        if (const auto it = domains.find(key); it != domains.end())
            if (std::shared_ptr<const frontend::Domain> d = it->second.lock())
                return d;
    }
    // parsed without the lock, so that other domains do not wait; of two that parse the same one, the first stays
    std::shared_ptr<const frontend::Domain> parsed = frontend::Domain::from_string(text, path, {.rewards = frontend::Rewards::Ignore});
    const std::lock_guard lock(mutex);
    std::erase_if(domains, [](const auto& entry) { return entry.second.expired(); });
    std::weak_ptr<const frontend::Domain>& known = domains[key];
    if (std::shared_ptr<const frontend::Domain> d = known.lock())
        return d;
    known = parsed;
    return parsed;
}

/// The parsed domain of a task of PDDL. A task that has none yet (one that is unpickled, or whose domain was given as a
/// path) gets it now and keeps it, so that only tasks which need a domain hold one.
std::shared_ptr<const frontend::Domain> domain_of(const TaskSource& source)
{
    const std::lock_guard lock(source.parse_mutex);
    if (!source.parsed)
        source.parsed = shared_domain(source.domain, source.domain_path);
    return source.parsed;
}

/// The domain of a task and the PDDL its problem was read from. A task that was not read from PDDL has the domain and
/// problem that to_pddl writes (`written`).
struct Origin
{
    PyDomain domain;
    std::string problem;
    bool written = false;
};

Origin origin_of(const PyTaskCore& core)
{
    nb::gil_scoped_release release;
    Origin out;
    if (core.source && core.source->kind == TaskSource::Kind::Pddl)
    {
        const TaskSource& s = *core.source;
        auto text = std::make_shared<const std::string>(s.domain);
        out.domain = {domain_of(s), std::move(text), s.domain_path};
        out.problem = s.problem;
        return out;
    }
    formalism::PddlFiles files = formalism::write_pddl(*core.data);
    auto text = std::make_shared<const std::string>(std::move(files.domain));
    out.domain = {shared_domain(*text, ""), text, ""};
    out.problem = std::move(files.problems.front());
    out.written = true;
    return out;
}

std::string lower(std::string s)
{
    for (char& c : s)
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

using Term = std::pair<std::string, std::vector<std::string>>;

Term value_key(const ProblemSpec::Value& v)
{
    Term k{lower(v.function), v.objects};
    for (std::string& o : k.second)
        o = lower(std::move(o));
    return k;
}

/// The atoms and numeric values of a state of the task, by names.
std::pair<std::vector<ProblemSpec::Literal>, std::vector<ProblemSpec::Value>> contents(const PyTaskCore& core,
                                                                                       StateView s)
{
    const Task& T = *core.task;
    const formalism::TaskData& D = *core.data;
    std::pair<std::vector<ProblemSpec::Literal>, std::vector<ProblemSpec::Value>> out;
    const AtomIndex& A = T.atoms();
    for (const u32 b : A.slots_in_canonical_order(AtomKind::Fluent, s.w, s.nw))
    {
        const SlotId slot{b};
        ProblemSpec::Literal l{name_in(D, D.predicates[A.predicate(slot).v].name), {}, true};
        for (const u32 o : A.arguments(slot))
            l.objects.push_back(name_in(D, D.objects[o].name));
        out.first.push_back(std::move(l));
    }
    const plan::Numeric& N = T.numeric();
    for (u32 i = 0; i < N.slots; ++i)
    {
        const f64 v = T.numeric_value(s, i);
        if (std::isnan(v))
            continue;  // undefined: no value in the initial state
        ProblemSpec::Value x{name_in(D, D.functions[N.slot_function[i]].name), {}, v};
        for (u32 j = N.slot_args_begin[i]; j < N.slot_args_begin[i + 1]; ++j)
            x.objects.push_back(name_in(D, D.objects[N.slot_args[j].v].name));
        out.second.push_back(std::move(x));
    }
    return out;
}

Arg<PyTask> variant(const PyTask& task, nb::handle add_objects, nb::handle remove_objects, nb::handle init,
                    nb::handle values, nb::handle goal, const std::optional<std::string>& metric,
                    const std::optional<std::string>& name)
{
    const PyTaskCore& core = *task.core;
    const Origin origin = origin_of(core);
    const frontend::Domain& domain = *origin.domain.d;
    const formalism::TaskData& schema = domain.domain_data();
    ProblemSpec spec = frontend::problem_spec(domain, *core.data, origin.problem);
    if (origin.written)
    {
        // the goal as written by to_pddl is not the goal as it was given
        if (goal.is_none())
            throw nb::value_error("mymyr: the task was not read from PDDL, so its goal as written is not known: give goal=");
        spec.requirements.clear();
        spec.definitions.clear();
    }

    // what is given takes the place of the task's
    ProblemSpec given;
    if (!goal.is_none())
    {
        spec.goal_text.reset();
        set_goal(given, goal);
    }
    if (metric)
    {
        spec.metric.reset();
        given.metric = metric;
    }
    if (name)
        spec.name = *name;
    if (!init.is_none())
    {
        // the static atoms stay the task's; the given ones are added to them
        std::set<std::string> fluent;
        for (const formalism::Predicate& p : schema.predicates)
            if (p.kind == formalism::PredKind::Fluent)
                fluent.insert(name_in(schema, p.name));
        std::erase_if(spec.init, [&](const ProblemSpec::Literal& l) { return fluent.contains(l.predicate); });
        if (is_state(init))
        {
            const PyState& s = state_of(init);
            if (s.core->task->uid() != core.task->uid())
                throw nb::value_error("mymyr: init: the state belongs to another task (give its atoms and values=)");
            std::set<std::string> fluent_functions;
            for (const formalism::Function& f : schema.functions)
                if (f.kind == formalism::FuncKind::Fluent)
                    fluent_functions.insert(name_in(schema, f.name));
            std::erase_if(spec.values,
                          [&](const ProblemSpec::Value& v) { return fluent_functions.contains(v.function); });
            // the state's are filtered by remove_objects as the task's own are
            auto [atoms, numbers] = contents(core, s.s.view());
            std::ranges::move(atoms, std::back_inserter(spec.init));
            std::ranges::move(numbers, std::back_inserter(spec.values));
        }
        else
            given.init = literals_of(init, "init");
    }
    given.values = values_of(values);

    std::vector<std::string> removed;
    if (!remove_objects.is_none())
    {
        if (nb::isinstance<nb::str>(remove_objects) || !nb::isinstance<nb::iterable>(remove_objects))
            throw nb::type_error("mymyr: remove_objects is a list of names");
        for (nb::handle n : nb::borrow<nb::iterable>(remove_objects))
            removed.push_back(in_entry(indexed("remove_objects", removed.size()), [&] {
                if (!nb::isinstance<ObjectView>(n))
                    return text_of(n, "a name is a str or an Object");
                return term_name(n);
            }));
    }
    frontend::remove_objects(domain, spec, removed);

    std::set<std::string> objects;
    for (const ProblemSpec::Object& o : spec.objects)
        objects.insert(lower(o.name));
    for (ProblemSpec::Object& o : objects_of_arg(add_objects, "add_objects"))
    {
        if (objects.contains(lower(o.name)))
            throw nb::value_error(("mymyr: add_objects['" + o.name + "']: the task has an object of that name").c_str());
        spec.objects.push_back(std::move(o));
    }

    // check the given lists on their own, so that messages count their entries as given
    given.objects = spec.objects;
    given.definitions = spec.definitions;
    if (!given.goal_text && goal.is_none())
        given.goal_text = "(and)";
    (void)frontend::problem_text(domain, given);

    // the ones given with values= override the task's and the state's
    std::map<Term, usize> at;
    for (usize i = 0; i < spec.values.size(); ++i)
        at.emplace(value_key(spec.values[i]), i);
    for (ProblemSpec::Value& v : given.values)
    {
        const auto [it, added] = at.emplace(value_key(v), spec.values.size());
        if (added)
            spec.values.push_back(std::move(v));
        else
            spec.values[it->second].value = v.value;
    }
    spec.init.insert(spec.init.end(), std::make_move_iterator(given.init.begin()),
                     std::make_move_iterator(given.init.end()));
    if (!goal.is_none())
    {
        spec.goal = std::move(given.goal);
        spec.goal_text = std::move(given.goal_text);
    }
    if (metric)
        spec.metric = metric;
    Arg<PyTask> out = make_task(origin.domain, true, spec, core.task->options(), core.data->unused_parameters_collapsed);
    if (core.data->determinized)
        return Arg<PyTask>(out.attr("determinized")());
    return out;
}
}  // namespace

void bind_problems(nb::class_<PyTask>& task)
{
    task.def_static(
        "from_problem",
        [](DomainArg domain, MYMYR_TASK_OPTION_PARAMS, ObjectsArg objects, InitArg init, NamedValuesArg values,
           GoalArg goal, const std::optional<std::string>& metric, const std::string& name,
           bool collapse_unused_parameters) {
            const TaskOptions o = make_options(MYMYR_TASK_OPTION_VALUES);
            PyDomain dom;
            const bool callers = nb::isinstance<PyDomain>(domain);
            if (callers)
                dom = *nb::inst_ptr<PyDomain>(domain);
            else
            {
                const std::filesystem::path path = nb::cast<std::filesystem::path>(domain);
                nb::gil_scoped_release release;
                dom = load_domain(path);
            }
            ProblemSpec spec;
            spec.name = name;
            spec.objects = objects_of_arg(objects, "objects");
            if (!init.is_none())
                spec.init = literals_of(init, "init");
            spec.values = values_of(values);
            set_goal(spec, goal);
            spec.metric = metric;
            return make_task(dom, callers, spec, o, collapse_unused_parameters);
        },
        "domain"_a, nb::kw_only(), MYMYR_TASK_OPTION_KEYWORDS, "objects"_a = nb::none(), "init"_a = nb::none(),
        "values"_a = nb::none(), "goal"_a, "metric"_a = nb::none(), "name"_a = "problem",
        "collapse_unused_parameters"_a = true,
        "A task from values in place of a problem file: what a PDDL problem of the domain (a mymyr.Domain or a path) "
        "would say.\n\n"
        "objects: a dict from names to types (a name, a list of names for either, None without a type), or a list of "
        "names; the constants of the domain are objects already.\n"
        "init: the initial atoms, static ones included, in the forms of Task.literal: '(on a b)', ('on', 'a', 'b'), "
        "GroundAtom.\n"
        "values: the initial values of numeric fluents, a dict from ground functions, e.g. '(total-cost)', to numbers.\n"
        "goal: a list of ground literals, or a str with a PDDL goal formula.\n"
        "metric: e.g. 'minimize (total-cost)'.\n\n"
        "The other keywords are those of Task.from_pddl. The values are written as a PDDL problem that the front end "
        "reads, so the task is the one the parser makes of that problem, and it pickles as every task does. Raises "
        "ValueError naming the entry for an unknown name, a wrong number or type of arguments, a derived predicate or "
        "negative literal in init, and an object given twice; mymyr.PddlError for what only reading the problem shows "
        "(an error inside a goal formula or metric, which the message names).");
    task.def(
        "variant",
        [](const PyTask& self, ObjectsArg add_objects, NamesArg remove_objects, VariantInitArg init,
           NamedValuesArg values, GoalArg goal, const std::optional<std::string>& metric,
           const std::optional<std::string>& name) {
            return variant(self, add_objects, remove_objects, init, values, goal, metric, name);
        },
        nb::kw_only(), "add_objects"_a = nb::none(), "remove_objects"_a = nb::none(), "init"_a = nb::none(),
        "values"_a = nb::none(), "goal"_a = nb::none(), "metric"_a = nb::none(), "name"_a = nb::none(),
        "A task of the same domain with some things changed; what is not given stays this task's, the options "
        "included.\n\n"
        "add_objects: as objects of from_problem, after the task's objects. remove_objects: names; the initial atoms "
        "and values of the task, or of a State given as init, that name one are dropped, and a kept goal or metric "
        "that names one is refused.\n"
        "init: a State of this task, or a list of atoms. The static atoms stay the task's (a list may add some, e.g. "
        "those of added objects), and so do the values that init says nothing about.\n"
        "values: numeric values by ground function; each takes the place of the one the task or the state has.\n"
        "goal: as in from_problem. Without it, the goal is the :goal section of the problem the task was read from; a "
        "task that was not read from PDDL (Task.from_text) needs it, and its domain is the one to_pddl writes.\n"
        "metric, name: the metric and the problem name.\n\n"
        "Raises ValueError and mymyr.PddlError as from_problem does.");
}
}  // namespace mymyr::python
