// PDDL writer (formalism/pddl_writer.hpp).

#include "mymyr/formalism/pddl_writer.hpp"

#include <algorithm>
#include <array>
#include <ranges>
#include <cctype>
#include <charconv>
#include <cmath>
#include <map>
#include <set>
#include <stdexcept>
#include <string_view>

namespace mymyr::formalism
{
std::string pddl_number(f64 v)
{
    if (!std::isfinite(v))
        throw std::invalid_argument("mymyr write_pddl: a number is not finite");
    std::array<char, 400> buf{};  // a double in fixed notation has at most 309 integral and 767 fractional digits,
                                  // but its shortest round-trip form has at most 17 significant ones
    const auto r = std::to_chars(buf.data(), buf.data() + buf.size(), v, std::chars_format::fixed);
    if (r.ec != std::errc{})
        throw std::invalid_argument("mymyr write_pddl: a number has no short decimal form");
    return std::string(buf.data(), r.ptr);
}

namespace
{
std::string requirement(std::string_view r)
{
    while (!r.empty() && r.front() == ':')
        r.remove_prefix(1);
    return std::string(r);
}

class Writer
{
public:
    explicit Writer(const TaskData& t) : T(t)
    {
        m_type_pred.assign(t.predicates.size(), false);
        m_problem_pred.assign(t.predicates.size(), false);
        for (u32 p = 0; p < t.predicates.size(); ++p)
        {
            const Predicate& P = t.predicates[p];
            const std::string_view name = t.str(P.name);
            // a task read from text has no types, but its predicates of the built-in types object and number
            if (P.kind == PredKind::Static && P.arity == 1 &&
                (name == "object" || name == "number" || either_predicate(P) ||
                 std::ranges::any_of(t.types, [&](const Type& ty) { return t.str(ty.name) == name; })))
                m_type_pred[p] = true;
            if (P.kind == PredKind::Static && P.arity == 2 && name == "=")
                m_eq = p;
        }
        for (const Axiom& a : t.axioms)
            if (a.from_problem)
                m_problem_pred[a.head.pred.v] = true;
        for (u32 p = 0; p < t.predicates.size(); ++p)
            if (t.predicates[p].helper == HelperKind::Problem)
                m_problem_pred[p] = true;
        name_helpers();
        name_schemas();
        for (const Type& ty : t.types)
            if (const std::string_view n = t.str(ty.name); n != "object" && n != "number")
                m_typing = true;
        // constants: the objects declared so, and those the domain names (a task without recorded constants marks none)
        m_constant.resize(t.objects.size());
        for (u32 i = 0; i < t.objects.size(); ++i)
            m_constant[i] = t.objects[i].constant;
        m_collect = true;
        (void)domain({});
        m_collect = false;
    }

    /// The domain with the requirements `req` (without the problem's goal axioms and their predicates).
    std::string domain(const std::vector<std::string>& req) const
    {
        std::string o = "(define (domain " + name_or(T.domain_name, "domain") + ")\n";
        o += "  (:requirements";
        for (const std::string& r : req)
            o += " :" + r;
        o += ")\n";
        if (m_typing)
        {
            o += "  (:types";
            for (const Type& ty : T.types)
            {
                const std::string_view n = T.str(ty.name);
                if (n == "object" || n == "number")
                    continue;
                o += " " + std::string(n);
                if (ty.bases.count > 0)
                    o += " - " + type_text(ty.bases);
            }
            o += ")\n";
        }
        std::string constants;
        for (u32 i = 0; i < T.objects.size(); ++i)
            if (m_constant[i])
                constants += " " + typed_object(i);
        if (!constants.empty())
            o += "  (:constants" + constants + ")\n";
        o += "  (:predicates";
        bool any = false;
        for (u32 p = 0; p < T.predicates.size(); ++p)
        {
            if (m_type_pred[p] || p == m_eq || m_problem_pred[p])
                continue;
            const Predicate& P = T.predicates[p];
            o += "\n    (" + m_pred_name[p] + typed_params(P.params, P.arity) + ")";
            any = true;
        }
        o += any ? "\n  )\n" : ")\n";
        std::string functions;
        for (const Function& f : T.functions)
            functions += "\n    (" + std::string(T.str(f.name)) + typed_params(f.params, f.arity) + ")";
        if (!functions.empty())
            o += "  (:functions" + functions + "\n  )\n";
        for (const Axiom& a : T.axioms)
            if (!problem_axiom(a))
                o += axiom(a);
        // the schemas of one name are one action (normalization splits a disjunctive precondition); of a probabilistic
        // task the actions alone, their outcomes in their effects
        const u32 actions = T.num_actions();
        std::vector<bool> done(T.schemas.size(), false);
        for (u32 s = 0; s < actions; ++s)
        {
            if (done[s])
                continue;
            std::vector<u32> group;
            for (u32 x = s; x < actions; ++x)
                if (!done[x] && T.str(T.schemas[x].name) == T.str(T.schemas[s].name))
                {
                    group.push_back(x);
                    done[x] = true;
                }
            o += action(group);
        }
        return o + ")\n";
    }

    /// The problem, its goal axioms written into the goal as the formula they stand for.
    std::string problem() const
    {
        std::string o = "(define (problem " + name_or(T.problem_name, "problem") + ")\n";
        o += "  (:domain " + name_or(T.domain_name, "domain") + ")\n";
        std::string objects;
        for (u32 i = 0; i < T.objects.size(); ++i)
            if (!m_constant[i])
                objects += "\n    " + typed_object(i);
        if (!objects.empty())
            o += "  (:objects" + objects + "\n  )\n";
        o += "  (:init";
        auto atoms = [&](const std::vector<GroundAtom>& v) {
            for (const GroundAtom& a : v)
            {
                if (m_type_pred[a.pred.v] || a.pred.v == m_eq)
                    continue;
                o += "\n    (" + m_pred_name[a.pred.v];
                for (const ObjectId x : T.objects_of(a))
                    o += " " + object_name(x);
                o += ")";
            }
        };
        atoms(T.static_init);
        atoms(T.fluent_init);
        auto values = [&](const std::vector<GroundFunctionValue>& v) {
            for (const GroundFunctionValue& f : v)
            {
                o += "\n    (= (" + std::string(T.str(T.functions[f.func.v].name));
                for (u32 j = f.objects.begin; j < f.objects.end(); ++j)
                    o += " " + object_name(T.object_ids[j]);
                o += ") " + pddl_number(f.value) + ")";
            }
        };
        values(T.static_values);
        values(T.fluent_values);
        if (T.auxiliary_initial)
            for (const Function& f : T.functions)
                if (f.kind == FuncKind::Auxiliary)
                    o += "\n    (= (" + std::string(T.str(f.name)) + ") " + pddl_number(*T.auxiliary_initial) + ")";
        o += "\n  )\n";
        const Vars none;
        std::vector<std::string> goal;
        for (const Literal& l : T.literals_of(T.goal))
        {
            if (m_problem_pred[l.pred.v])
            {
                std::vector<std::string> args;
                for (const Term t : T.terms_of(l))
                    args.push_back(term(t, none));
                std::string f = inline_atom(l.pred, args, 0);
                goal.push_back(l.positive ? f : "(not " + f + ")");
            }
            else
                goal.push_back(literal(l, none));
        }
        for (const NumericConstraint& c : T.constraints_of(T.goal))
            goal.push_back(constraint(c, none));
        o += "  (:goal " + (goal.empty() ? std::string("(and)") : conjunction(goal)) + ")\n";
        if (T.metric)
            o += "  (:metric " + std::string(T.metric->minimize ? "minimize " : "maximize ") + expr(T.metric->expr, none) +
                 ")\n";
        return o + ")\n";
    }

    /// The predicate the front end adds for a parameter of type (either t1 ... tk): "either_t1_..._tk" over that type.
    bool either_predicate(const Predicate& P) const
    {
        const Range types = T.params[P.params.begin].types;
        if (types.count < 2)
            return false;
        std::string expected = "either";
        for (u32 j = types.begin; j < types.end(); ++j)
            expected += "_" + std::string(T.str(T.types[T.type_ids[j].v].name));
        return T.str(P.name) == expected;
    }

    /// The requirements of the task and those its domain and problem as written need (the goal axioms inlined into
    /// the goal), without repeats.
    std::vector<std::string> requirements() const
    {
        std::vector<std::string> req;
        auto add = [&](std::string r) {
            if (std::ranges::find(req, r) == req.end())
                req.push_back(std::move(r));
        };
        for (const std::string& r : T.requirements)
            if (!T.determinized || requirement(r) != "probabilistic-effects")
                add(requirement(r));
        if (T.is_probabilistic())
            add("probabilistic-effects");
        add("strips");
        if (m_typing)
            add("typing");
        bool negative = false, conditional = false, existential = false, disjunctive = false;
        for (const Literal& l : T.literals)
            negative |= !l.positive;
        for (const NumericConstraint& c : T.constraints)
            negative |= c.cmp == Comparator::Ne;  // written as (not (= ...))
        for (const Schema& s : T.schemas)
        {
            existential |= s.arity() > s.original_arity;
            for (const CollapsedParameter& c : T.collapsed_of(s))
                existential |= !c.written;
            for (const ConditionalEffect& e : T.effects_of(s))
                conditional |= e.condition.literals.count + e.condition.constraints.count > 0 || e.extra_params.count > 0;
        }
        for (u32 s = 0; s < T.schemas.size(); ++s)
            for (u32 x = s + 1; x < T.schemas.size(); ++x)
                disjunctive |= T.str(T.schemas[s].name) == T.str(T.schemas[x].name);
        if (negative)
            add("negative-preconditions");
        if (m_eq != ~u32{0})
            add("equality");
        if (conditional)
            add("conditional-effects");
        if (existential || std::ranges::any_of(T.axioms, [](const Axiom& a) { return a.params.count > 0; }))
            add("existential-preconditions");
        if (disjunctive || std::ranges::any_of(T.axioms, [&](const Axiom& a) { return problem_axiom(a); }))
            add("disjunctive-preconditions");
        if (std::ranges::any_of(T.axioms, [&](const Axiom& a) { return !problem_axiom(a); }))
            add("derived-predicates");
        if (std::ranges::any_of(T.functions, [](const Function& f) { return f.kind != FuncKind::Auxiliary; }))
            add("numeric-fluents");
        if (std::ranges::any_of(T.functions, [](const Function& f) { return f.kind == FuncKind::Auxiliary; }))
            add("action-costs");
        return req;
    }

private:
    using Vars = std::vector<std::string>;  // the name of each variable of a scope, by index

    const TaskData& T;
    std::vector<bool> m_type_pred, m_problem_pred;
    std::vector<std::string> m_pred_name;  // per predicate: the name written (helper_pddl_name for a helper)
    std::vector<std::string> m_schema_name;
    u32 m_eq = ~u32{0};
    bool m_typing = false;
    mutable u32 m_fresh = 0;  // fresh variables of inlined goal axioms
    mutable std::vector<bool> m_constant;  // per object: written as a constant of the domain
    mutable bool m_collect = false;        // writing the domain marks the objects it names as constants

    /// Whether the rule defines a predicate of the problem (written into the goal, not into the domain).
    bool problem_axiom(const Axiom& a) const { return m_problem_pred[a.head.pred.v]; }

    /// m_schema_name: the schemas keep their names; those of a determinized task's outcomes (with '@', not a PDDL
    /// name) are written with "--o" in its place ("drive@1" -> "drive--o1"), with more '-' if that name is taken.
    void name_schemas()
    {
        m_schema_name.resize(T.schemas.size());
        std::set<std::string_view> taken;
        for (u32 s = 0; s < T.schemas.size(); ++s)
            taken.insert(T.str(T.schemas[s].name));
        std::map<std::string_view, u32> written;  // per name with '@': the first schema of it
        for (u32 s = 0; s < T.schemas.size(); ++s)
        {
            const std::string_view name = T.str(T.schemas[s].name);
            m_schema_name[s] = name;
            const usize at = name.find('@');
            if (at == std::string_view::npos || !T.determinized)
                continue;
            // the parts of a split action share their name, in the written domain too
            if (const auto [it, fresh] = written.try_emplace(name, s); !fresh)
            {
                m_schema_name[s] = m_schema_name[it->second];
                continue;
            }
            for (std::string dashes = "--";; dashes += '-')
            {
                m_schema_name[s] = std::string(name.substr(0, at)) + dashes + "o" + std::string(name.substr(at + 1));
                if (!taken.contains(m_schema_name[s]))
                    break;
            }
            taken.insert(m_schema_name[s]);  // m_schema_name keeps its size, so the view stays valid
        }
    }

    /// The schemas that are the outcomes of the action at schema `a`, in order.
    std::vector<u32> outcomes_of(u32 a) const
    {
        std::vector<u32> out{a};
        for (u32 s = T.num_actions(); s < T.schemas.size(); ++s)
            if (T.outcomes[s].action == a)
                out.push_back(s);
        return out;
    }

    /// The effect of the action at schema `a`: of a probabilistic task, the choice among its outcomes.
    std::string action_effect(u32 a) const
    {
        if (!T.is_probabilistic())
            return effects(T.schemas[a]);
        const std::vector<u32> outcomes = outcomes_of(a);
        if (outcomes.size() == 1)
            return effects(T.schemas[a]);
        // PDDL has no numeric effect inside a probabilistic one (only of the total cost): what every outcome does to
        // a fluent is written around the choice
        std::vector<std::vector<std::pair<std::string, bool>>> entries;
        for (const u32 s : outcomes)
            entries.push_back(effect_entries(T.schemas[s]));
        std::vector<std::string> shared;
        for (const auto& [text, fluent] : entries[0])
            if (fluent)
                shared.push_back(text);
        // numeric effects take effect together, so the order they are listed in does not matter
        std::vector<std::string> sorted_shared = shared;
        std::ranges::sort(sorted_shared);
        for (auto& list : entries)
        {
            std::vector<std::string> own;
            for (const auto& [text, fluent] : list)
                if (fluent)
                    own.push_back(text);
            std::ranges::sort(own);
            if (own != sorted_shared)
                throw std::invalid_argument("mymyr write_pddl: the outcomes of action '" +
                                            std::string(T.str(T.schemas[a].name)) +
                                            "' differ in a numeric effect on a fluent other than the total cost, which "
                                            "PDDL cannot express");
            std::erase_if(list, [](const auto& x) { return x.second; });
        }
        std::string o = "(probabilistic";
        for (usize i = 0; i < outcomes.size(); ++i)
        {
            const SchemaOutcome& x = T.outcomes[outcomes[i]];
            std::vector<std::string> parts;
            for (auto& [text, fluent] : entries[i])
                parts.push_back(std::move(text));
            o += " " + std::to_string(x.numerator) + "/" + std::to_string(x.denominator) + " " +
                 (parts.empty() ? "(and)" : conjunction(parts));
        }
        o += ")";
        if (shared.empty())
            return o;
        shared.push_back(std::move(o));
        return conjunction(shared);
    }


    /// m_pred_name: the declared predicates keep their names; a helper (a name with '@', not a PDDL name) is written
    /// as `helper-` followed by its name without the '@' and with every other character that PDDL names cannot
    /// contain left out ("@domain-3" -> "helper-domain-3"). If that name is taken by a declared predicate, function or
    /// type, or by another helper, the prefix grows by '_' ("helper_-domain-3", ...) until every name is distinct.
    void name_helpers()
    {
        m_pred_name.resize(T.predicates.size());
        std::set<std::string> taken{"object", "number"};
        std::vector<u32> helpers;
        for (u32 p = 0; p < T.predicates.size(); ++p)
        {
            m_pred_name[p] = std::string(T.str(T.predicates[p].name));
            if (T.predicates[p].compiled())
                helpers.push_back(p);
            else
                taken.insert(m_pred_name[p]);
        }
        if (helpers.empty())
            return;
        for (const Function& f : T.functions)
            taken.insert(std::string(T.str(f.name)));
        for (const Type& ty : T.types)
            taken.insert(std::string(T.str(ty.name)));
        std::vector<std::string> base;
        for (u32 p : helpers)
        {
            std::string b;
            for (const char c : m_pred_name[p])
                if (std::isalnum(static_cast<unsigned char>(c)) || c == '-' || c == '_')
                    b += c;
            base.push_back(b);
        }
        // helpers whose names differ only in characters PDDL cannot spell are told apart by predicate id
        std::map<std::string, u32> uses;
        for (const std::string& b : base)
            ++uses[b];
        for (usize i = 0; i < helpers.size(); ++i)
            if (uses[base[i]] > 1)
                base[i] += (base[i].empty() ? "" : "-") + std::to_string(helpers[i]);
        for (std::string prefix = "helper";; prefix += '_')
        {
            std::set<std::string> names;
            bool free = true;
            for (const std::string& b : base)
            {
                std::string n = b.empty() ? prefix : prefix + "-" + b;
                free = free && !taken.contains(n) && names.insert(std::move(n)).second;
            }
            if (!free && prefix.size() > 64 + taken.size())
                throw std::invalid_argument("mymyr write_pddl: the helper predicates have no distinct PDDL names");
            if (!free)
                continue;
            for (usize i = 0; i < helpers.size(); ++i)
                m_pred_name[helpers[i]] = base[i].empty() ? prefix : prefix + "-" + base[i];
            return;
        }
    }

    std::string name_or(const std::string& s, const char* fallback) const { return s.empty() ? fallback : s; }
    std::string object_name(ObjectId o) const { return std::string(T.str(T.objects[o.v].name)); }


    std::string type_text(Range types) const
    {
        if (types.count == 1)
            return std::string(T.str(T.types[T.type_ids[types.begin].v].name));
        std::string o = "(either";
        for (u32 j = types.begin; j < types.end(); ++j)
            o += " " + std::string(T.str(T.types[T.type_ids[j].v].name));
        return o + ")";
    }

    std::string typed(std::string_view name, Range types) const
    {
        std::string o(name);
        if (m_typing && types.count > 0)
            o += " - " + type_text(types);
        return o;
    }

    std::string typed_object(u32 i) const { return typed(T.str(T.objects[i].name), T.objects[i].types); }

    std::string var_name(u32 param, u32 index) const
    {
        const std::string_view n = T.str(T.params[param].name);
        return n.empty() ? "?x" + std::to_string(index) : "?" + std::string(n);
    }

    /// " ?a - t ?b - t" for the parameters [range.begin, range.begin + count)
    std::string typed_params(Range params, u32 count) const
    {
        std::string o;
        for (u32 i = 0; i < count; ++i)
        {
            if (i >= params.count)
            {
                o += " ?x" + std::to_string(i);
                continue;
            }
            const Parameter& p = T.params[params.begin + i];
            o += " " + typed(var_name(params.begin + i, i), p.types);
        }
        return o;
    }

    std::string typed_vars(const Vars& vars, u32 from, u32 to, Range params, u32 param_offset) const
    {
        std::string o;
        for (u32 i = from; i < to; ++i)
        {
            if (!o.empty())
                o += " ";
            o += typed(vars[i], T.params[params.begin + i - param_offset].types);
        }
        return o;
    }

    std::string term(Term t, const Vars& vars) const
    {
        if (is_object(t))
        {
            if (m_collect)
                m_constant[term_object(t).v] = true;
            return object_name(term_object(t));
        }
        const u32 i = term_parameter(t);
        return i < vars.size() ? vars[i] : "?x" + std::to_string(i);
    }

    std::string atom(PredicateId p, std::span<const Term> terms, const Vars& vars) const
    {
        std::string o = "(" + (p.v == m_eq ? std::string("=") : m_pred_name[p.v]);
        for (const Term t : terms)
            o += " " + term(t, vars);
        return o + ")";
    }

    std::string literal(const Literal& l, const Vars& vars) const
    {
        const std::string a = atom(l.pred, T.terms_of(l), vars);
        return l.positive ? a : "(not " + a + ")";
    }

    /// A type literal over one of the variables [from, to) of its scope: normalization adds it again from the
    /// variable's declared type, and a type is no predicate in PDDL.
    bool type_literal(const Literal& l, u32 from, u32 to) const
    {
        if (!m_type_pred[l.pred.v])
            return false;
        const Term t = T.terms[l.terms.begin];
        return !is_object(t) && term_parameter(t) >= from && term_parameter(t) < to;
    }

    std::string expr(u32 e, const Vars& vars) const
    {
        const Expr& x = T.exprs[e];
        switch (x.op)
        {
            case ExprOp::Number: return pddl_number(x.value);
            case ExprOp::Function:
            {
                std::string o = "(" + std::string(T.str(T.functions[x.func.v].name));
                for (u32 j = x.terms.begin; j < x.terms.end(); ++j)
                    o += " " + term(T.terms[j], vars);
                return o + ")";
            }
            case ExprOp::Add: return "(+ " + expr(x.a, vars) + " " + expr(x.b, vars) + ")";
            case ExprOp::Sub: return "(- " + expr(x.a, vars) + " " + expr(x.b, vars) + ")";
            case ExprOp::Mul: return "(* " + expr(x.a, vars) + " " + expr(x.b, vars) + ")";
            case ExprOp::Div: return "(/ " + expr(x.a, vars) + " " + expr(x.b, vars) + ")";
            case ExprOp::Neg: return "(- " + expr(x.a, vars) + ")";
        }
        throw std::invalid_argument("mymyr write_pddl: an expression of unknown kind");
    }

    std::string constraint(const NumericConstraint& c, const Vars& vars) const
    {
        const std::string l = expr(c.lhs, vars), r = expr(c.rhs, vars);
        switch (c.cmp)
        {
            case Comparator::Eq: return "(= " + l + " " + r + ")";
            case Comparator::Ne: return "(not (= " + l + " " + r + "))";
            case Comparator::Lt: return "(< " + l + " " + r + ")";
            case Comparator::Le: return "(<= " + l + " " + r + ")";
            case Comparator::Gt: return "(> " + l + " " + r + ")";
            case Comparator::Ge: return "(>= " + l + " " + r + ")";
        }
        throw std::invalid_argument("mymyr write_pddl: a comparison of unknown kind");
    }

    static std::string conjunction(const std::vector<std::string>& parts)
    {
        if (parts.size() == 1)
            return parts[0];
        std::string o = "(and";
        for (const std::string& p : parts)
            o += " " + p;
        return o + ")";
    }

    /// The literals and constraints of c, without the type literals over the variables [from, to) and without
    /// repeats (the first occurrence stays).
    std::vector<std::string> condition(const Condition& c, const Vars& vars, u32 from, u32 to) const
    {
        std::vector<std::string> parts;
        auto add = [&](std::string p)
        {
            if (std::find(parts.begin(), parts.end(), p) == parts.end())
                parts.push_back(std::move(p));
        };
        for (const Literal& l : T.literals_of(c))
            if (!type_literal(l, from, to))
                add(literal(l, vars));
        for (const NumericConstraint& k : T.constraints_of(c))
            add(constraint(k, vars));
        return parts;
    }

    std::string numeric_effect(const NumericEffect& e, const Vars& vars) const
    {
        static constexpr std::array<const char*, 5> ops{"assign", "increase", "decrease", "scale-up", "scale-down"};
        std::string f = "(" + std::string(T.str(T.functions[e.func.v].name));
        for (u32 j = e.terms.begin; j < e.terms.end(); ++j)
            f += " " + term(T.terms[j], vars);
        f += ")";
        return "(" + std::string(ops[static_cast<usize>(e.op)]) + " " + f + " " + expr(e.expr, vars) + ")";
    }

    /// The literal and numeric effects of e over `vars`.
    std::vector<std::string> effect_parts(const ConditionalEffect& e, const Vars& vars) const
    {
        std::vector<std::string> parts;
        for (u32 j = e.effects.begin; j < e.effects.end(); ++j)
            parts.push_back(literal(T.literals[j], vars));
        for (u32 j = e.numeric_effects.begin; j < e.numeric_effects.end(); ++j)
            parts.push_back(numeric_effect(T.numeric_effects[j], vars));
        if (e.auxiliary)
            parts.push_back(numeric_effect(*e.auxiliary, vars));
        return parts;
    }

    static bool unconditional(const ConditionalEffect& e)
    {
        return e.extra_params.count == 0 && e.condition.literals.count == 0 && e.condition.constraints.count == 0;
    }

    /// `sorted`: the parts of every conjunction in sorted order (for comparing, not for writing).
    std::string effect(const ConditionalEffect& e, Vars vars, bool sorted) const
    {
        const u32 from = static_cast<u32>(vars.size());
        for (u32 j = 0; j < e.extra_params.count; ++j)
            vars.push_back(var_name(e.extra_params.begin + j, from + j));
        std::vector<std::string> parts = effect_parts(e, vars);
        if (sorted)
            std::ranges::sort(parts);
        std::string o = parts.empty() ? "(and)" : conjunction(parts);
        std::vector<std::string> cond = condition(e.condition, vars, from, static_cast<u32>(vars.size()));
        if (sorted)
            std::ranges::sort(cond);
        if (!cond.empty())
            o = "(when " + conjunction(cond) + " " + o + ")";
        if (e.extra_params.count > 0)
            o = "(forall (" + typed_vars(vars, from, static_cast<u32>(vars.size()), e.extra_params, from) + ") " + o +
                ")";
        return o;
    }

    Vars schema_vars(const Schema& s) const
    {
        Vars vars;
        for (u32 i = 0; i < s.arity(); ++i)
            vars.push_back(var_name(s.params.begin + i, i));
        return vars;
    }

    std::string precondition(const Schema& s) const
    {
        const Vars vars = schema_vars(s);
        const std::vector<std::string> parts = condition(s.precondition, vars, 0, s.arity());
        std::string o = parts.empty() ? "(and)" : conjunction(parts);
        std::string exists = typed_vars(vars, s.original_arity, s.arity(), s.params, 0);
        for (const CollapsedParameter& c : T.collapsed_of(s))
            if (!c.written)  // an existential variable of its type alone
                exists += (exists.empty() ? "" : " ") + typed(collapsed_name(c), T.params[c.param].types);
        if (!exists.empty())
            o = "(exists (" + exists + ") " + o + ")";
        return o;
    }

    static std::string collapsed_name(const CollapsedParameter& c)
    {
        return "?collapsed" + std::to_string(c.position);
    }

    /// The parameters the action declares, collapsed ones included, typed.
    std::string written_params(const Schema& s) const
    {
        const Vars vars = schema_vars(s);
        const std::span<const CollapsedParameter> collapsed = T.collapsed_of(s);
        std::string o;
        usize c = 0;
        u32 kept = 0;
        for (u32 k = 0, n = written_arity(T, s); k < n; ++k)
        {
            if (!o.empty())
                o += " ";
            if (c < collapsed.size() && collapsed[c].position == k)
            {
                const Parameter& p = T.params[collapsed[c].param];
                const std::string_view name = T.str(p.name);
                o += typed(name.empty() ? collapsed_name(collapsed[c]) : "?" + std::string(name), p.types);
                ++c;
                continue;
            }
            o += typed(vars[kept], T.params[s.params.begin + kept].types);
            ++kept;
        }
        return o;
    }

    /// Whether the numeric effect changes a fluent other than the total cost.
    bool changes_fluent(const NumericEffect& n) const { return T.str(T.functions[n.func.v].name) != "total-cost"; }

    bool changes_fluent(const ConditionalEffect& e) const
    {
        for (u32 j = e.numeric_effects.begin; j < e.numeric_effects.end(); ++j)
            if (changes_fluent(T.numeric_effects[j]))
                return true;
        return e.auxiliary && changes_fluent(*e.auxiliary);
    }

    /// The effects of `s` as written, each of them: the text, and whether it changes a fluent other than the total
    /// cost.
    std::vector<std::pair<std::string, bool>> effect_entries(const Schema& s, bool sorted = false) const
    {
        const Vars vars = schema_vars(s);
        // In reverse order: the front end lists an action's effects in the reverse of their order in the PDDL, so
        // that the written action reads back with its effects in this order.
        std::vector<std::pair<std::string, bool>> parts;
        const std::span<const ConditionalEffect> effs = T.effects_of(s);
        for (const ConditionalEffect& e : std::views::reverse(effs))
        {
            if (unconditional(e))  // its effects at the top level, as the action declared them
            {
                for (u32 j = e.effects.begin; j < e.effects.end(); ++j)
                    parts.emplace_back(literal(T.literals[j], vars), false);
                for (u32 j = e.numeric_effects.begin; j < e.numeric_effects.end(); ++j)
                    parts.emplace_back(numeric_effect(T.numeric_effects[j], vars),
                                       changes_fluent(T.numeric_effects[j]));
                if (e.auxiliary)
                    parts.emplace_back(numeric_effect(*e.auxiliary, vars), changes_fluent(*e.auxiliary));
            }
            else
                parts.emplace_back(effect(e, vars, sorted), changes_fluent(e));
        }
        return parts;
    }

    std::vector<std::string> effect_list(const Schema& s, bool sorted = false) const
    {
        std::vector<std::string> parts;
        for (auto& [text, fluent] : effect_entries(s, sorted))
            parts.push_back(std::move(text));
        return parts;
    }

    std::string effects(const Schema& s) const
    {
        const std::vector<std::string> parts = effect_list(s);
        return parts.empty() ? "(and)" : conjunction(parts);
    }

    /// The effects of the action of schema `a`, of each outcome, in no order: the copies of a split action have the
    /// same, though a parameter that a disjunct of its precondition added can change the order of their literals.
    std::vector<std::vector<std::string>> effect_key(u32 a) const
    {
        std::vector<std::vector<std::string>> key;
        for (const u32 s : T.is_probabilistic() ? outcomes_of(a) : std::vector<u32>{a})
        {
            std::vector<std::string>& parts = key.emplace_back(effect_list(T.schemas[s], true));
            if (T.is_probabilistic())
                parts.push_back(std::to_string(T.outcomes[s].numerator) + "/" +
                                std::to_string(T.outcomes[s].denominator));
            std::ranges::sort(parts);
        }
        return key;
    }

    std::string action(const std::vector<u32>& group) const
    {
        const Schema& s = T.schemas[group[0]];
        const std::string params = written_params(s);
        const std::string eff = action_effect(group[0]);
        const auto key = effect_key(group[0]);
        std::vector<std::string> pre;
        for (const u32 x : group)
        {
            const Schema& o = T.schemas[x];
            if (written_params(o) != params || effect_key(x) != key)
                throw std::invalid_argument("mymyr write_pddl: the schemas named '" + std::string(T.str(s.name)) +
                                            "' differ in their parameters or effects: they are no split action");
            pre.push_back(precondition(o));
        }
        std::string p;
        if (pre.size() == 1)
            p = pre[0];
        else
        {
            p = "(or";
            for (const std::string& x : pre)
                p += " " + x;
            p += ")";
        }
        return "  (:action " + m_schema_name[group[0]] + "\n    :parameters (" + params + ")\n    :precondition " + p +
               "\n    :effect " + eff + ")\n";
    }

    /// The head variables of axiom a (its head's terms, each a distinct parameter) and the order of its variables:
    /// head variables first, then the others.
    std::string axiom(const Axiom& a) const
    {
        Vars vars;
        for (u32 i = 0; i < a.params.count; ++i)
            vars.push_back(var_name(a.params.begin + i, i));
        std::vector<bool> in_head(a.params.count, false);
        std::string head = "(" + m_pred_name[a.head.pred.v];
        for (const Term t : T.terms_of(a.head))
        {
            if (is_object(t) || term_parameter(t) >= a.params.count || in_head[term_parameter(t)])
                throw std::invalid_argument("mymyr write_pddl: the head of a rule for '" +
                                            std::string(T.str(T.predicates[a.head.pred.v].name)) +
                                            "' is not a list of distinct variables");
            const u32 i = term_parameter(t);
            in_head[i] = true;
            head += " " + typed(vars[i], T.params[a.params.begin + i].types);
        }
        head += ")";
        const std::vector<std::string> parts = condition(a.body, vars, 0, a.params.count);
        std::string body = parts.empty() ? "(and)" : conjunction(parts);
        std::string ex;
        for (u32 i = 0; i < a.params.count; ++i)
            if (!in_head[i])
                ex += (ex.empty() ? "" : " ") + typed(vars[i], T.params[a.params.begin + i].types);
        if (!ex.empty())
            body = "(exists (" + ex + ") " + body + ")";
        return "  (:derived " + head + "\n    " + body + ")\n";
    }

    /// The formula a goal axiom's predicate stands for under `args` (one term text per head variable): the
    /// disjunction over its rules, each an exists over its other variables.
    std::string inline_atom(PredicateId pred, const std::vector<std::string>& args, u32 depth) const
    {
        if (depth > T.axioms.size())
            throw std::invalid_argument("mymyr write_pddl: the goal axioms are recursive");
        std::vector<std::string> disjuncts;
        for (const Axiom& a : T.axioms)
        {
            if (a.head.pred != pred)
                continue;
            Vars vars(a.params.count);
            std::vector<bool> bound(a.params.count, false);
            const std::span<const Term> head = T.terms_of(a.head);
            for (usize j = 0; j < head.size() && j < args.size(); ++j)
                if (!is_object(head[j]) && term_parameter(head[j]) < a.params.count)
                {
                    vars[term_parameter(head[j])] = args[j];
                    bound[term_parameter(head[j])] = true;
                }
            std::string ex;
            for (u32 i = 0; i < a.params.count; ++i)
                if (!bound[i])
                {
                    vars[i] = "?g" + std::to_string(m_fresh++);
                    ex += (ex.empty() ? "" : " ") + typed(vars[i], T.params[a.params.begin + i].types);
                }
            std::vector<std::string> parts;
            std::vector<std::string> seen;  // the body's literals over the rule's variables, each written once
            for (const Literal& l : T.literals_of(a.body))
            {
                std::string key = literal(l, vars);
                if (std::find(seen.begin(), seen.end(), key) != seen.end())
                    continue;
                seen.push_back(std::move(key));
                if (m_type_pred[l.pred.v])
                {
                    const Term t = T.terms[l.terms.begin];
                    if (!is_object(t))
                        continue;  // the variable's declared type, or a head variable's object of that type
                }
                if (m_problem_pred[l.pred.v])
                {
                    std::vector<std::string> inner;
                    for (const Term t : T.terms_of(l))
                        inner.push_back(term(t, vars));
                    const std::string f = inline_atom(l.pred, inner, depth + 1);
                    parts.push_back(l.positive ? f : "(not " + f + ")");
                }
                else
                    parts.push_back(literal(l, vars));
            }
            for (const NumericConstraint& k : T.constraints_of(a.body))
                parts.push_back(constraint(k, vars));
            std::string body = parts.empty() ? "(and)" : conjunction(parts);
            if (!ex.empty())
                body = "(exists (" + ex + ") " + body + ")";
            disjuncts.push_back(std::move(body));
        }
        if (disjuncts.empty())
            return "(or)";
        if (disjuncts.size() == 1)
            return disjuncts[0];
        std::string o = "(or";
        for (const std::string& d : disjuncts)
            o += " " + d;
        return o + ")";
    }
};
}  // namespace

PddlFiles write_pddl(const TaskData& task)
{
    const TaskData* const one[1] = {&task};
    return write_pddl(std::span<const TaskData* const>(one));
}

PddlFiles write_pddl(std::span<const TaskData* const> tasks)
{
    if (tasks.empty())
        throw std::invalid_argument("mymyr write_pddl: no tasks");
    // one domain: the tasks' domains agree but for their requirements, which it takes all of
    PddlFiles out;
    std::vector<std::string> req;
    std::string body;
    for (usize i = 0; i < tasks.size(); ++i)
    {
        const Writer w(*tasks[i]);
        for (std::string& r : w.requirements())
            if (std::ranges::find(req, r) == req.end())
                req.push_back(std::move(r));
        std::string d = w.domain({});
        if (i == 0)
            body = std::move(d);
        else if (d != body)
            throw std::invalid_argument("mymyr write_pddl: task " + std::to_string(i) + " (" + tasks[i]->problem_name +
                                        ") has another domain than task 0 (" + tasks[0]->problem_name + ")");
        out.problems.push_back(w.problem());
    }
    out.domain = Writer(*tasks[0]).domain(req);
    return out;
}
}  // namespace mymyr::formalism
