// Problems from values (frontend/problem.hpp): the checks of a ProblemSpec, its PDDL text, and the spec of a task.

#include "mymyr/frontend/problem.hpp"

#include "init_reader.hpp"
#include "mymyr/formalism/pddl_writer.hpp"

#include <algorithm>
#include <cmath>
#include <map>
#include <set>
#include <stdexcept>

namespace mymyr::frontend
{
namespace
{
using formalism::PredKind;
using formalism::TaskData;

[[noreturn]] void fail(const std::string& entry, const std::string& what)
{
    throw std::invalid_argument("mymyr: " + entry + ": " + what);
}

std::string lower(std::string_view s)
{
    std::string out(s);
    for (char& c : out)
        if (c >= 'A' && c <= 'Z')
            c = static_cast<char>(c - 'A' + 'a');
    return out;
}

bool is_letter(char c) { return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z'); }
bool is_space(char c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f' || c == '\v'; }

/// A PDDL name as loki reads it: an ASCII letter, then letters, digits, '-' and '_'.
bool is_name(std::string_view s)
{
    return !s.empty() && is_letter(s.front()) && std::ranges::all_of(s, [](char c) {
        return is_letter(c) || (c >= '0' && c <= '9') || c == '-' || c == '_';
    });
}

constexpr std::string_view k_not_a_name = "not a PDDL name (a letter, then letters, digits, '-' and '_')";

/// The text of a fragment as the front end reads it (without comments, lower-case), without surrounding space.
std::string cleaned(std::string_view text)
{
    std::string s = detail::preprocess_pddl(text);
    while (!s.empty() && is_space(s.back()))
        s.pop_back();
    const auto first = std::ranges::find_if_not(s, is_space);
    s.erase(s.begin(), first);
    return s;
}

/// The end of the element that starts at `i`: a parenthesized list (npos if it is not closed) or a word.
size_t element_end(std::string_view s, size_t i)
{
    if (s[i] == '(')
    {
        size_t depth = 0;
        for (; i < s.size(); ++i)
        {
            if (s[i] == '(')
                ++depth;
            else if (s[i] == ')' && --depth == 0)
                return i + 1;
        }
        return std::string_view::npos;
    }
    while (i < s.size() && !is_space(s[i]) && s[i] != '(' && s[i] != ')')
        ++i;
    return i;
}

/// The elements of the cleaned text `s`, words and lists; std::nullopt if its parentheses do not match.
std::optional<std::vector<std::string_view>> elements(std::string_view s)
{
    std::vector<std::string_view> out;
    for (size_t i = 0; i < s.size();)
    {
        if (is_space(s[i]))
        {
            ++i;
            continue;
        }
        const size_t e = s[i] == ')' ? std::string_view::npos : element_end(s, i);
        if (e == std::string_view::npos)
            return std::nullopt;
        out.push_back(s.substr(i, e - i));
        i = e;
    }
    return out;
}

/// The elements inside a list "(...)".
std::vector<std::string_view> inside(std::string_view list)
{
    return elements(list.substr(1, list.size() - 2)).value_or(std::vector<std::string_view>{});
}

bool is_list(std::string_view element) { return !element.empty() && element.front() == '('; }

/// Whether the cleaned text is one parenthesized list.
bool is_one_list(std::string_view s) { return is_list(s) && element_end(s, 0) == s.size(); }

/// Calls `f` with every word of the list that can name an object: not the head of a list, not a variable and not a
/// type (after '-'; a '-' that is the head of a list is the difference of two expressions).
template<class F>
void object_words(std::string_view list, const F& f, u32 depth = 0)
{
    const std::vector<std::string_view> parts = inside(list);
    for (size_t i = 0; i < parts.size() && depth < 1000; ++i)
    {
        if (parts[i] == "-" && i > 0)
            ++i;  // the type
        else if (is_list(parts[i]))
            object_words(parts[i], f, depth + 1);
        else if (i > 0 && parts[i].front() != '?')
            f(parts[i]);
    }
}

std::string atom_text(const std::string& head, const std::vector<std::string>& args)
{
    std::string s = "(" + head;
    for (const std::string& a : args)
        s += " " + a;
    return s + ")";
}

std::string literal_text(const ProblemSpec::Literal& l)
{
    const std::string a = atom_text(l.predicate, l.objects);
    return l.positive ? a : "(not " + a + ")";
}

std::string indexed(const char* list, size_t i, const std::string& text)
{
    return std::string(list) + "[" + std::to_string(i) + "] '" + text + "'";
}

/// What a spec is checked against: the domain's names, the predicates that the problem declares itself, and the types
/// of the objects the problem has.
class Checker
{
public:
    explicit Checker(const Domain& domain) : m_domain(domain), D(domain.domain_data())
    {
        for (u32 t = 0; t < D.types.size(); ++t)
            m_types.emplace(std::string(D.str(D.types[t].name)), t);
        // a type predicate comes before a declared predicate of its name: the declared one stays
        for (u32 p = 0; p < D.predicates.size(); ++p)
            m_predicates.insert_or_assign(std::string(D.str(D.predicates[p].name)), p);
        for (u32 f = 0; f < D.functions.size(); ++f)
            m_functions.emplace(std::string(D.str(D.functions[f].name)), f);
        for (u32 o = 0; o < D.objects.size(); ++o)
        {
            std::vector<u32> types;
            for (const TypeId t : TaskData::slice(D.type_ids, D.objects[o].types))
                types.push_back(t.v);
            m_objects.emplace(std::string(D.str(D.objects[o].name)), std::move(types));
            m_constants.emplace(D.str(D.objects[o].name));
        }
    }

    void add_objects(const std::vector<ProblemSpec::Object>& objects)
    {
        for (const ProblemSpec::Object& o : objects)
        {
            const std::string entry = "objects['" + o.name + "']";
            if (!is_name(o.name))
                fail(entry, std::string(k_not_a_name));
            const std::string name = lower(o.name);
            if (m_constants.contains(name))
                fail(entry, "it is a constant of the domain, which every problem has");
            std::vector<u32> types;
            for (const std::string& t : o.types)
            {
                const auto it = m_types.find(lower(t));
                if (it == m_types.end())
                    fail(entry, "there is no type '" + t + "'");
                types.push_back(it->second);
            }
            if (!m_objects.emplace(name, std::move(types)).second)
                fail(entry, "the object is given twice");
        }
    }

    /// The types of each parameter of a predicate or function (none: any object).
    using Parameters = std::vector<std::vector<u32>>;

    /// The predicates of the problem's own `(:predicates ...)` sections, which are derived predicates. What the front
    /// end refuses in them is left to it.
    void add_definitions(const std::vector<std::string>& definitions)
    {
        for (const std::string& definition : definitions)
        {
            const std::string section = cleaned(definition);
            if (!is_one_list(section))
                continue;
            const std::vector<std::string_view> entries = inside(section);
            if (entries.empty() || entries.front() != ":predicates")
                continue;
            for (size_t i = 1; i < entries.size(); ++i)
            {
                if (!is_list(entries[i]))
                    continue;
                const std::vector<std::string_view> parts = inside(entries[i]);
                if (parts.empty())
                    continue;
                Parameters params;
                size_t untyped = 0;  // the first parameter that waits for its type
                for (size_t k = 1; k < parts.size(); ++k)
                {
                    if (parts[k] != "-")
                    {
                        params.emplace_back();
                        continue;
                    }
                    if (++k >= parts.size())
                        break;
                    std::vector<std::string_view> names{parts[k]};
                    if (is_list(parts[k]))  // (either t u ...)
                    {
                        names = inside(parts[k]);
                        if (!names.empty())
                            names.erase(names.begin());
                    }
                    std::vector<u32> types;
                    for (const std::string_view t : names)
                        if (const auto it = m_types.find(std::string(t)); it != m_types.end())
                            types.push_back(it->second);
                    for (; untyped < params.size(); ++untyped)
                        params[untyped] = types;
                }
                m_own.insert_or_assign(std::string(parts.front()), std::move(params));
            }
        }
    }

    /// The objects and their types as the arguments of an atom or function, against the parameters.
    void arguments(const std::string& entry, const std::string& head, const std::vector<std::string>& args,
                   const Parameters& params) const
    {
        const size_t arity = params.size();
        if (args.size() != arity)
            fail(entry, "'" + lower(head) + "' takes " + std::to_string(arity) + " argument" + (arity == 1 ? "" : "s") +
                            ", got " + std::to_string(args.size()));
        for (size_t i = 0; i < arity; ++i)
        {
            const std::vector<u32>& have = object(entry, args[i]);
            const std::vector<u32>& want = params[i];
            if (!compatible(have, want))
                fail(entry, "object '" + args[i] + "' is of type " + type_names(have) + ", argument " + std::to_string(i) +
                                " of '" + lower(head) + "' takes " + type_names(want));
        }
    }

    const std::vector<u32>& object(const std::string& entry, const std::string& name) const
    {
        const auto it = m_objects.find(lower(name));
        if (it == m_objects.end())
            fail(entry, "there is no object '" + name + "'");
        return it->second;
    }

    /// Whether the domain has the predicate of `=`, which it has with the requirement :equality (or :adl).
    [[nodiscard]] bool has_equality() const { return m_predicates.contains("="); }

    struct Predicate
    {
        bool derived;
        Parameters params;
    };

    /// The predicate of a literal, declared by the domain or by the problem itself.
    [[nodiscard]] Predicate predicate(const std::string& entry, const std::string& name) const
    {
        const std::string n = lower(name);
        const auto it = m_predicates.find(n);
        if (it != m_predicates.end() && m_domain.declares_predicate(n))
        {
            const formalism::Predicate& p = D.predicates[it->second];
            return {p.kind == PredKind::Derived, parameters(p.params, p.arity)};
        }
        if (const auto own = m_own.find(n); own != m_own.end())
            return {true, own->second};
        if (m_types.contains(n))
            fail(entry, "'" + name + "' is a type, not a predicate: give the types of objects with the objects");
        fail(entry, "there is no predicate '" + name + "'");
    }

    const formalism::Function& function(const std::string& entry, const std::string& name) const
    {
        const auto it = m_functions.find(lower(name));
        if (it == m_functions.end())
            fail(entry, "there is no function '" + name + "'");
        return D.functions[it->second];
    }

    /// The parameter types of a predicate or function of the domain.
    [[nodiscard]] Parameters parameters(formalism::Range params, u32 arity) const
    {
        Parameters out(arity);
        for (u32 i = 0; i < arity; ++i)
            for (const TypeId t : TaskData::slice(D.type_ids, D.params[params.begin + i].types))
                out[i].push_back(t.v);
        return out;
    }

private:
    bool compatible(const std::vector<u32>& have, const std::vector<u32>& want) const
    {
        if (want.empty() || std::ranges::any_of(want, [&](u32 t) { return D.str(D.types[t].name) == "object"; }))
            return true;
        std::vector<u32> todo = have;
        std::vector<bool> seen(D.types.size(), false);
        while (!todo.empty())
        {
            const u32 t = todo.back();
            todo.pop_back();
            if (std::ranges::find(want, t) != want.end())
                return true;
            if (seen[t])
                continue;
            seen[t] = true;
            for (const TypeId b : TaskData::slice(D.type_ids, D.types[t].bases))
                todo.push_back(b.v);
        }
        return false;
    }

    std::string type_names(const std::vector<u32>& types) const
    {
        std::string s;
        for (const u32 t : types)
            s += (s.empty() ? "'" : " or '") + std::string(D.str(D.types[t].name)) + "'";
        return s.empty() ? "'object'" : s;
    }

    const Domain& m_domain;
    const TaskData& D;
    std::map<std::string, u32> m_types, m_predicates, m_functions;
    std::map<std::string, Parameters> m_own;  // the predicates the problem declares
    std::map<std::string, std::vector<u32>> m_objects;  // constants and the problem's objects, with their types
    std::set<std::string, std::less<>> m_constants;
};

void add_flag(std::vector<std::string>& flags, std::string flag)
{
    if (std::ranges::find(flags, flag) == flags.end())
        flags.push_back(std::move(flag));
}

/// The requirement flags the operators of a goal formula need.
void formula_requirements(std::string_view list, std::vector<std::string>& flags, u32 depth = 0)
{
    const std::vector<std::string_view> parts = inside(list);
    if (parts.empty() || depth >= 1000)
        return;
    const std::string_view head = parts.front();
    if (head == "not")
        add_flag(flags, ":negative-preconditions");
    else if (head == "or" || head == "imply")
        add_flag(flags, ":disjunctive-preconditions");
    else if (head == "exists")
        add_flag(flags, ":existential-preconditions");
    else if (head == "forall")
        add_flag(flags, ":universal-preconditions");
    else if (head == "<" || head == ">" || head == "<=" || head == ">=")
        add_flag(flags, ":numeric-fluents");
    else if (head == "=" && std::ranges::any_of(parts.begin() + 1, parts.end(), [](std::string_view p) {
                 return is_list(p) || (!is_letter(p.front()) && p.front() != '?');
             }))
        add_flag(flags, ":numeric-fluents");  // a comparison of numbers; an equality of objects needs the domain's
    for (const std::string_view p : parts)
        if (is_list(p))
            formula_requirements(p, flags, depth + 1);
}
}  // namespace

std::string problem_text(const Domain& domain, const ProblemSpec& spec)
{
    const TaskData& D = domain.domain_data();
    Checker check(domain);
    if (!is_name(spec.name))
        fail("name '" + spec.name + "'", std::string(k_not_a_name));
    check.add_objects(spec.objects);
    check.add_definitions(spec.definitions);

    std::vector<std::string> requirements;
    const bool typed = std::ranges::any_of(spec.objects, [](const ProblemSpec::Object& o) {
        return std::ranges::any_of(o.types, [](const std::string& t) { return lower(t) != "object"; });
    });
    if (typed)
        add_flag(requirements, ":typing");

    std::string init;
    for (size_t i = 0; i < spec.init.size(); ++i)
    {
        const ProblemSpec::Literal& l = spec.init[i];
        const std::string entry = indexed("init", i, literal_text(l));
        if (!l.positive)
            fail(entry, "the initial state has no negative literals: leave the atom out");
        if (l.predicate == "=")
            fail(entry, "equality is not an initial atom; the values of numeric fluents are given as values");
        const auto p = check.predicate(entry, l.predicate);
        if (p.derived)
            fail(entry, "'" + l.predicate + "' is a derived predicate: its atoms follow from the axioms");
        check.arguments(entry, l.predicate, l.objects, p.params);
        init += "\n    " + lower(literal_text(l));
    }

    std::set<std::string> valued;
    for (const ProblemSpec::Value& v : spec.values)
    {
        const std::string term = atom_text(v.function, v.objects);
        const std::string entry = "values['" + term + "']";
        const formalism::Function& f = check.function(entry, v.function);
        check.arguments(entry, v.function, v.objects, check.parameters(f.params, f.arity));
        if (!std::isfinite(v.value))
            fail(entry, "the value is not finite");
        if (!valued.insert(lower(term)).second)
            fail(entry, "the value is given twice");
        init += "\n    (= " + lower(term) + " " + formalism::pddl_number(v.value) + ")";
    }
    if (!spec.values.empty())
        add_flag(requirements, ":numeric-fluents");

    std::string goal;
    if (spec.goal_text)
    {
        if (!spec.goal.empty())
            fail("goal", "give either literals or a formula, not both");
        goal = cleaned(*spec.goal_text);
        if (!is_one_list(goal))
            fail("goal", "expected one PDDL formula '(...)'");
        formula_requirements(goal, requirements);
    }
    else
    {
        for (size_t i = 0; i < spec.goal.size(); ++i)
        {
            const ProblemSpec::Literal& l = spec.goal[i];
            const std::string entry = indexed("goal", i, literal_text(l));
            if (l.predicate == "=")
            {
                if (!check.has_equality())
                    fail(entry, "the domain does not require :equality, which '=' needs");
                if (l.objects.size() != 2)
                    fail(entry, "'=' takes 2 arguments, got " + std::to_string(l.objects.size()));
                (void)check.object(entry, l.objects[0]);
                (void)check.object(entry, l.objects[1]);
            }
            else
            {
                check.arguments(entry, l.predicate, l.objects, check.predicate(entry, l.predicate).params);
            }
            if (!l.positive)
                add_flag(requirements, ":negative-preconditions");
            goal += " " + lower(literal_text(l));
        }
        goal = "(and" + goal + ")";
    }

    // the flags the domain lacks, then the ones asked for
    const auto declared = [&](std::string_view flag) {
        return std::ranges::any_of(D.requirements, [flag](const std::string& r) { return r == flag; });
    };
    std::erase_if(requirements, [&](const std::string& r) {
        return declared(r) || (r == ":numeric-fluents" && (declared(":fluents") || declared(":action-costs")));
    });
    for (size_t i = 0; i < spec.requirements.size(); ++i)
    {
        const std::string r = lower(spec.requirements[i]);
        if (r.size() < 2 || r.front() != ':' || !is_name(std::string_view(r).substr(1)))
            fail(indexed("requirements", i, spec.requirements[i]), "expected a requirement flag such as ':adl'");
        add_flag(requirements, r);
    }

    std::string metric;
    if (spec.metric)
    {
        metric = cleaned(*spec.metric);
        const auto parts = elements(metric);
        if (!parts || parts->size() != 2 || ((*parts)[0] != "minimize" && (*parts)[0] != "maximize"))
            fail("metric '" + *spec.metric + "'", "expected 'minimize <expression>' or 'maximize <expression>'");
    }

    std::string predicates, axioms;
    for (size_t i = 0; i < spec.definitions.size(); ++i)
    {
        const std::string d = cleaned(spec.definitions[i]);
        const std::string_view head = is_one_list(d) && !inside(d).empty() ? inside(d).front() : std::string_view{};
        if (head == ":predicates")
            predicates += "  " + d + "\n";
        else if (head == ":derived")
            axioms += "  " + d + "\n";
        else
            fail(indexed("definitions", i, spec.definitions[i]), "expected '(:predicates ...)' or '(:derived ...)'");
    }

    std::string out = "(define (problem " + lower(spec.name) + ")\n  (:domain " + domain.name() + ")\n";
    if (!requirements.empty())
    {
        out += "  (:requirements";
        for (const std::string& r : requirements)
            out += " " + r;
        out += ")\n";
    }
    if (!spec.objects.empty())
    {
        out += "  (:objects";
        for (const ProblemSpec::Object& o : spec.objects)
        {
            out += "\n    " + lower(o.name);
            if (!typed)
                continue;
            if (o.types.size() < 2)
                out += " - " + (o.types.empty() ? std::string("object") : lower(o.types.front()));
            else
            {
                out += " - (either";
                for (const std::string& t : o.types)
                    out += " " + lower(t);
                out += ")";
            }
        }
        out += ")\n";
    }
    out += predicates;
    out += "  (:init" + init + ")\n";
    out += "  (:goal " + goal + ")\n";
    if (spec.metric)
        out += "  (:metric " + metric + ")\n";
    return out + axioms + ")\n";
}

ProblemSpec problem_spec(const Domain& domain, const formalism::TaskData& task, std::string_view problem)
{
    const TaskData& D = domain.domain_data();
    ProblemSpec spec;
    if (!task.problem_name.empty())
        spec.name = task.problem_name;
    std::set<std::string_view> constants;
    for (const formalism::Object& o : D.objects)
        constants.insert(D.str(o.name));
    auto name_of = [&](ObjectId o) { return std::string(task.str(task.objects[o.v].name)); };
    for (const formalism::Object& o : task.objects)
    {
        if (constants.contains(task.str(o.name)))
            continue;
        ProblemSpec::Object out{std::string(task.str(o.name)), {}};
        for (const TypeId t : TaskData::slice(task.type_ids, o.types))
            out.types.emplace_back(task.str(task.types[t.v].name));
        if (out.types.size() == 1 && out.types.front() == "object")
            out.types.clear();
        spec.objects.push_back(std::move(out));
    }
    for (const auto* atoms : {&task.static_init, &task.fluent_init})
        for (const formalism::GroundAtom& a : *atoms)
        {
            const std::string name(task.str(task.predicates[a.pred.v].name));
            if (name == "=" || !domain.declares_predicate(name))
                continue;
            ProblemSpec::Literal l{name, {}, true};
            for (const ObjectId o : task.objects_of(a))
                l.objects.push_back(name_of(o));
            spec.init.push_back(std::move(l));
        }
    for (const auto* values : {&task.static_values, &task.fluent_values})
        for (const formalism::GroundFunctionValue& v : *values)
        {
            ProblemSpec::Value out{std::string(task.str(task.functions[v.func.v].name)), {}, v.value};
            for (const ObjectId o : TaskData::slice(task.object_ids, v.objects))
                out.objects.push_back(name_of(o));
            spec.values.push_back(std::move(out));
        }
    if (task.auxiliary_initial)
        for (const formalism::Function& f : task.functions)
            if (f.kind == formalism::FuncKind::Auxiliary)
                spec.values.push_back({std::string(task.str(f.name)), {}, *task.auxiliary_initial});

    // the sections of the problem as they are written
    const std::string text = cleaned(problem);
    if (!is_one_list(text))
        return spec;
    for (const std::string_view section : inside(text))
    {
        if (!is_list(section))
            continue;
        const std::vector<std::string_view> parts = inside(section);
        if (parts.empty())
            continue;
        if (parts.front() == ":requirements")
            spec.requirements.assign(parts.begin() + 1, parts.end());
        else if (parts.front() == ":goal" && parts.size() == 2)
            spec.goal_text = std::string(parts[1]);
        else if (parts.front() == ":metric" && parts.size() == 3)
            spec.metric = std::string(parts[1]) + " " + std::string(parts[2]);
        else if (parts.front() == ":predicates" || parts.front() == ":derived")
            spec.definitions.emplace_back(section);
    }
    return spec;
}

void remove_objects(const Domain& domain, ProblemSpec& spec, std::span<const std::string> names)
{
    if (names.empty())
        return;
    const TaskData& D = domain.domain_data();
    std::set<std::string, std::less<>> have, removed;
    for (const ProblemSpec::Object& o : spec.objects)
        have.insert(lower(o.name));
    std::map<std::string, std::string> given;  // the name as given, for messages
    for (const std::string& n : names)
    {
        const std::string name = lower(n), entry = "remove_objects['" + n + "']";
        if (std::ranges::any_of(D.objects, [&](const formalism::Object& o) { return D.str(o.name) == name; }))
            fail(entry, "it is a constant of the domain, which every problem has");
        if (!have.contains(name))
            fail(entry, "there is no object '" + n + "'");
        removed.insert(name);
        given.emplace(name, n);
    }

    auto refuse = [&](std::string_view word, const char* who) {
        if (const auto it = removed.find(lower(word)); it != removed.end())
            fail("remove_objects['" + given.at(*it) + "']", std::string(who) + " names it: give another one");
    };
    for (const ProblemSpec::Literal& l : spec.goal)
        for (const std::string& o : l.objects)
            refuse(o, "the goal");
    if (spec.goal_text)
        if (const std::string g = cleaned(*spec.goal_text); is_one_list(g))
            object_words(g, [&](std::string_view w) { refuse(w, "the goal"); });
    if (spec.metric)
    {
        const std::string m = "(" + cleaned(*spec.metric) + ")";
        if (is_one_list(m))
            object_words(m, [&](std::string_view w) { refuse(w, "the metric"); });
    }
    for (const std::string& d : spec.definitions)
        if (const std::string c = cleaned(d); is_one_list(c))
            object_words(c, [&](std::string_view w) { refuse(w, "a derived predicate of the problem"); });

    auto names_removed = [&](const std::vector<std::string>& objects) {
        return std::ranges::any_of(objects, [&](const std::string& o) { return removed.contains(lower(o)); });
    };
    std::erase_if(spec.objects, [&](const ProblemSpec::Object& o) { return removed.contains(lower(o.name)); });
    std::erase_if(spec.init, [&](const ProblemSpec::Literal& l) { return names_removed(l.objects); });
    std::erase_if(spec.values, [&](const ProblemSpec::Value& v) { return names_removed(v.objects); });
}
}  // namespace mymyr::frontend
