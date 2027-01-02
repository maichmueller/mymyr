#include "mymyr/formalism/text_format.hpp"
#include "../third_party/fast_float.h"

#include <algorithm>
#include <cctype>
#include <charconv>
#include <cmath>
#include <fstream>
#include <istream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace mymyr::formalism
{
namespace
{
[[noreturn]] void fail(const std::string& msg) { throw std::runtime_error("task text: " + msg); }

class Reader
{
public:
    explicit Reader(std::istream& in) : m_in(in) {}

    TaskData read()
    {
        expect("O");
        const u32 n = u();
        for (u32 i = 0; i < n; ++i)
        {
            Object o;
            o.name = t.intern_string("o" + std::to_string(i));
            t.objects.push_back(o);
        }
        expect("P");
        const u32 np = u();
        for (u32 i = 0; i < np; ++i)
        {
            const std::string kind = word();
            Predicate p;
            p.kind = kind == "S"                                 ? PredKind::Static
                     : kind == "F"                               ? PredKind::Fluent
                     : kind == "D" || kind == "C" || kind == "P" ? PredKind::Derived
                                                                 : (fail("bad predicate kind " + kind), PredKind::Static);
            p.helper = kind == "C" ? HelperKind::Domain : kind == "P" ? HelperKind::Problem : HelperKind::None;
            p.arity = parameters(0);
            p.name = t.intern_string(word());
            p.params = anonymous_params(p.arity);
            t.predicates.push_back(p);
        }
        std::string tag = word();
        m_numeric = tag == "N";
        if (m_numeric)
        {
            const u32 nf = u();
            for (u32 i = 0; i < nf; ++i)
            {
                const std::string kind = word();
                Function f;
                f.kind = kind == "S" ? FuncKind::Static : kind == "F" ? FuncKind::Fluent : kind == "A" ? FuncKind::Auxiliary
                                                                                                       : (fail("bad function kind " + kind), FuncKind::Static);
                f.arity = parameters(0);
                f.name = t.intern_string(word());
                f.params = anonymous_params(f.arity);
                t.functions.push_back(f);
            }
            tag = word();
        }
        if (tag != "SI")
            fail("expected SI, got " + tag);
        read_atoms_body(t.static_init);
        expect("FI");
        read_atoms_body(t.fluent_init);
        if (m_numeric)
        {
            expect("NI");
            const u32 k = u();
            for (u32 i = 0; i < k; ++i)
            {
                GroundFunctionValue v;
                v.func = FunctionId{u()};
                const Function& f = t.functions.at(v.func.v);
                const u32 ar = f.kind == FuncKind::Auxiliary ? 0 : f.arity;
                std::vector<ObjectId> objs(ar);
                for (auto& o : objs)
                    o = term_object(i32v());
                v.objects = TaskData::append<ObjectId>(t.object_ids, objs);
                v.value = number();
                if (f.kind == FuncKind::Auxiliary)
                    t.auxiliary_initial = v.value;
                else
                    (f.kind == FuncKind::Static ? t.static_values : t.fluent_values).push_back(v);
            }
        }
        expect("G");
        {
            const u32 k = u();
            std::vector<Literal> goal;
            for (u32 i = 0; i < k; ++i)
                goal.push_back(literal(/*ground=*/true));
            t.goal.literals = TaskData::append<Literal>(t.literals, goal);
        }
        if (m_numeric)
        {
            t.goal.constraints = constraints("NG");
            expect("M");
            const std::string m = word();
            if (m != "none")
            {
                Metric metric;
                metric.minimize = m == "min";
                metric.expr = expr();
                t.metric = metric;
            }
        }
        expect("A");
        const u32 ns = u();
        for (u32 i = 0; i < ns; ++i)
            t.schemas.push_back(schema());
        bool more = static_cast<bool>(m_in >> tag);
        if (more && tag == "X")
        {
            const u32 nx = u();
            for (u32 i = 0; i < nx; ++i)
            {
                Axiom a;
                a.head.pred = PredicateId{u()};
                a.head.positive = true;
                const u32 arity = parameters(0);
                a.params = anonymous_params(arity);
                expect("H");
                std::vector<Term> head(t.predicates.at(a.head.pred.v).arity);
                for (auto& x : head)
                    x = i32v();
                a.head.terms = TaskData::append<Term>(t.terms, head);
                a.body = condition();
                t.axioms.push_back(a);
            }
            more = static_cast<bool>(m_in >> tag);
        }
        if (more && tag == "C")
        {
            // collapsed parameters: "C <k>", then k lines "<schema> <position> <written> <representative or -1>",
            // ascending in (schema, position)
            t.unused_parameters_collapsed = true;
            const u32 k = u();
            std::vector<std::vector<CollapsedParameter>> per(t.schemas.size());
            for (u32 i = 0; i < k; ++i)
            {
                const u32 s = u();
                if (s >= t.schemas.size())
                    fail("collapsed parameter of an unknown schema");
                CollapsedParameter c;
                c.position = u();
                Parameter param;
                c.written = u() != 0;
                if (c.written)  // the others stay without a name: write_pddl calls them by a name of their own
                    param.name = t.intern_string("x" + std::to_string(c.position));
                c.param = static_cast<u32>(t.params.size());
                t.params.push_back(param);
                const i32 rep = i32v();
                if (rep >= 0)
                    c.representative = ObjectId{static_cast<u32>(rep)};
                per[s].push_back(c);
            }
            for (u32 s = 0; s < t.schemas.size(); ++s)
                t.schemas[s].collapsed = TaskData::append<CollapsedParameter>(t.collapsed_params, per[s]);
            more = static_cast<bool>(m_in >> tag);
        }
        if (more && tag == "PR")
        {
            // probabilistic effects: "PR <determinized> <k>", then "<action> <index> <numerator> <denominator>" per schema
            t.determinized = u() != 0;
            const u32 k = u();
            if (k != t.schemas.size())
                fail("one outcome entry per schema");
            for (u32 i = 0; i < k; ++i)
            {
                SchemaOutcome o;
                o.action = u();
                o.index = u();
                o.numerator = u64v();
                o.denominator = u64v();
                t.outcomes.push_back(o);
            }
            more = static_cast<bool>(m_in >> tag);
        }
        if (more && tag == "K")
        {
            constants();
            more = static_cast<bool>(m_in >> tag);
        }
        if (more && tag == "EG")
        {
            const bool complete = u() != 0;
            const u32 k = u();
            std::vector<GroundLiteralData> lits;
            for (u32 i = 0; i < k; ++i)
            {
                GroundLiteralData g;
                g.pred = PredicateId{u()};
                g.positive = u() != 0;
                for (u32 j = 0; j < t.predicates.at(g.pred.v).arity; ++j)
                    g.objects.push_back(ObjectId{u()});
                lits.push_back(std::move(g));
            }
            set_encoding_goal(t, std::move(lits), complete);
        }
        else if (more)
            fail("unexpected section " + tag);
        else
            set_encoding_goal_from_normalized(t);
        for (const Schema& s : t.schemas)
            name_by_position(s);
        validate(t);
        return std::move(t);
    }

private:
    void expect(const char* s)
    {
        const std::string w = word();
        if (w != s)
            fail(std::string("expected ") + s + ", got '" + w + "'");
    }
    std::string word()
    {
        std::string w;
        if (!(m_in >> w))
            fail("unexpected end of input");
        return w;
    }
    /// The constants of the domain: the first objects and their names. The other objects keep names of their own.
    void constants()
    {
        const u32 k = u();
        if (k > t.objects.size())
            fail(std::to_string(k) + " constants of " + std::to_string(t.objects.size()) + " objects");
        std::unordered_set<std::string> names;
        for (u32 i = 0; i < k; ++i)
        {
            const std::string name = word();
            if (!names.insert(name).second)
                fail("two constants are named '" + name + "'");
            t.objects[i].name = t.intern_string(name);
            t.objects[i].constant = true;
        }
        for (u32 i = k; i < t.objects.size() && k != 0; ++i)
        {
            std::string name = "o" + std::to_string(i);
            if (!names.contains(name))
                continue;
            while (names.contains(name))
                name += '_';
            t.objects[i].name = t.intern_string(name);
        }
        t.constants_recorded = true;
    }
    /// A parameter count: with `before` parameters already bound, at most k_max_parameters in all.
    /// Names the parameters of a schema by their positions among the parameters it had before the unused ones were
    /// collapsed, as the collapsed ones are named, so that the copies of a split action name them alike. The variables
    /// of the effects are numbered behind the action's own parameters.
    void name_by_position(const Schema& s)
    {
        const std::span<const CollapsedParameter> collapsed = t.collapsed_of(s);
        const u32 written =
            static_cast<u32>(std::ranges::count_if(collapsed, [](const CollapsedParameter& c) { return c.written; }));
        const u32 all = s.original_arity + written;  // the action's own parameters
        u32 position = 0, k = 0;
        for (u32 j = 0; j < s.arity(); ++j, ++position)
        {
            for (; k < collapsed.size() && collapsed[k].position == position; ++k)
                ++position;
            t.params[s.params.begin + j].name = t.intern_string("x" + std::to_string(position));
        }
        for (const ConditionalEffect& ce : t.effects_of(s))
            for (u32 j = 0; j < ce.extra_params.count; ++j)
                t.params[ce.extra_params.begin + j].name = t.intern_string("x" + std::to_string(all + j));
    }

    /// Whether a term is a parameter from `lo` up to (not including) `hi`.
    static bool in_range(Term x, u32 lo, u32 hi)
    {
        return !is_object(x) && term_parameter(x) >= lo && term_parameter(x) < hi;
    }

    bool uses_added_parameter(const Expr& x, u32 lo, u32 hi, u32 depth = 0) const
    {
        if (depth > 10000)
            return false;
        const auto child = [&](u32 e)
        { return e < t.exprs.size() && uses_added_parameter(t.exprs[e], lo, hi, depth + 1); };
        switch (x.op)
        {
            case ExprOp::Number: return false;
            case ExprOp::Function:
                return std::ranges::any_of(TaskData::slice(t.terms, x.terms),
                                           [&](Term y) { return in_range(y, lo, hi); });
            case ExprOp::Neg: return child(x.a);
            default: return child(x.a) || child(x.b);
        }
    }

    /// Whether a conditional effect (its condition, literals, numeric effects with their values and the total-cost
    /// effect) uses a parameter of the schema from `lo` up to `hi`: those that a disjunct of the precondition added.
    bool uses_added_parameter(const ConditionalEffect& ce, u32 lo, u32 hi) const
    {
        const auto expr = [&](u32 e) { return e < t.exprs.size() && uses_added_parameter(t.exprs[e], lo, hi); };
        const auto terms = [&](std::span<const Term> ts)
        { return std::ranges::any_of(ts, [&](Term y) { return in_range(y, lo, hi); }); };
        for (const Literal& l : t.literals_of(ce.condition))
            if (terms(t.terms_of(l)))
                return true;
        for (const NumericConstraint& c : t.constraints_of(ce.condition))
            if (expr(c.lhs) || expr(c.rhs))
                return true;
        for (const Literal& l : TaskData::slice(t.literals, ce.effects))
            if (terms(t.terms_of(l)))
                return true;
        for (const NumericEffect& e : TaskData::slice(t.numeric_effects, ce.numeric_effects))
            if (terms(TaskData::slice(t.terms, e.terms)) || expr(e.expr))
                return true;
        return ce.auxiliary && expr(ce.auxiliary->expr);
    }

    u32 parameters(u32 before)
    {
        const u32 n = u();
        if (n > k_max_parameters - before)
            fail(std::to_string(n) + (before ? " more" : "") + " parameters exceed the maximum of " + std::to_string(k_max_parameters));
        return n;
    }

    u32 u()
    {
        const std::string w = word();
        u32 v = 0;
        auto [p, ec] = std::from_chars(w.data(), w.data() + w.size(), v);
        if (ec != std::errc{} || p != w.data() + w.size())
            fail("expected unsigned integer, got '" + w + "'");
        return v;
    }
    u64 u64v()
    {
        const std::string w = word();
        u64 v = 0;
        auto [p, ec] = std::from_chars(w.data(), w.data() + w.size(), v);
        if (ec != std::errc{} || p != w.data() + w.size())
            fail("expected unsigned integer, got '" + w + "'");
        return v;
    }
    i32 i32v()
    {
        const std::string w = word();
        i32 v = 0;
        auto [p, ec] = std::from_chars(w.data(), w.data() + w.size(), v);
        if (ec != std::errc{} || p != w.data() + w.size())
            fail("expected integer, got '" + w + "'");
        return v;
    }
    f64 number()
    {
        const std::string w = word();
        f64 v = 0;
        const auto [p, ec] = fast_float::from_chars(w.data(), w.data() + w.size(), v);
        if (ec != std::errc{} || p != w.data() + w.size() ||
            (!std::isfinite(v) && w != "inf" && w != "-inf" && w != "nan" && w != "-nan"))
            fail("expected number, got '" + w + "'");
        return v;
    }

    Range anonymous_params(u32 n)
    {
        std::vector<Parameter> ps(n);
        for (u32 i = 0; i < n; ++i)
            ps[i].name = t.intern_string("x" + std::to_string(i));
        return TaskData::append<Parameter>(t.params, ps);
    }

    void read_atoms_body(std::vector<GroundAtom>& out)
    {
        const u32 k = u();
        for (u32 i = 0; i < k; ++i)
        {
            GroundAtom a;
            a.pred = PredicateId{u()};
            std::vector<ObjectId> objs(t.predicates.at(a.pred.v).arity);
            for (auto& o : objs)
                o = ObjectId{u()};
            a.objects = TaskData::append<ObjectId>(t.object_ids, objs);
            out.push_back(a);
        }
    }

    Literal literal(bool ground)
    {
        Literal l;
        l.pred = PredicateId{u()};
        l.positive = u() != 0;
        std::vector<Term> ts(t.predicates.at(l.pred.v).arity);
        for (auto& x : ts)
            x = ground ? object_term(ObjectId{u()}) : i32v();
        l.terms = TaskData::append<Term>(t.terms, ts);
        return l;
    }

    Range literals(const char* tag)
    {
        expect(tag);
        const u32 k = u();
        std::vector<Literal> ls;
        for (u32 i = 0; i < k; ++i)
            ls.push_back(literal(false));
        return TaskData::append<Literal>(t.literals, ls);
    }

    Condition condition()
    {
        Condition c;
        c.literals = literals("L");
        if (m_numeric)
            c.constraints = constraints("NC");
        return c;
    }

    // postfix token count followed by tokens; returns the root expr index
    u32 expr()
    {
        const u32 nt = u();
        std::vector<u32> stack;
        for (u32 i = 0; i < nt; ++i)
        {
            const std::string s = word();
            Expr e;
            if (s == "c")
            {
                e.op = ExprOp::Number;
                e.value = number();
            }
            else if (s == "s" || s == "f" || s == "a")
            {
                e.op = ExprOp::Function;
                e.func = FunctionId{u()};
                const u32 ar = s == "a" ? 0 : t.functions.at(e.func.v).arity;
                std::vector<Term> ts(ar);
                for (auto& x : ts)
                    x = i32v();
                e.terms = TaskData::append<Term>(t.terms, ts);
            }
            else if (s == "+" || s == "-" || s == "*" || s == "/")
            {
                if (stack.size() < 2)
                    fail("expression stack underflow");
                e.op = s == "+" ? ExprOp::Add : s == "-" ? ExprOp::Sub : s == "*" ? ExprOp::Mul : ExprOp::Div;
                e.b = stack.back();
                stack.pop_back();
                e.a = stack.back();
                stack.pop_back();
            }
            else if (s == "u")
            {
                if (stack.empty())
                    fail("expression stack underflow");
                e.op = ExprOp::Neg;
                e.a = stack.back();
                stack.pop_back();
            }
            else
                fail("bad expression token '" + s + "'");
            stack.push_back(static_cast<u32>(t.exprs.size()));
            t.exprs.push_back(e);
        }
        if (stack.size() != 1)
            fail("malformed expression");
        return stack.back();
    }

    Comparator comparator()
    {
        const std::string s = word();
        if (s == "=") return Comparator::Eq;
        if (s == "!=") return Comparator::Ne;
        if (s == "<") return Comparator::Lt;
        if (s == "<=") return Comparator::Le;
        if (s == ">") return Comparator::Gt;
        if (s == ">=") return Comparator::Ge;
        fail("bad comparator '" + s + "'");
    }

    AssignOp assign_op(const std::string& s)
    {
        if (s == "assign") return AssignOp::Assign;
        if (s == "increase") return AssignOp::Increase;
        if (s == "decrease") return AssignOp::Decrease;
        if (s == "scale-up") return AssignOp::ScaleUp;
        if (s == "scale-down") return AssignOp::ScaleDown;
        fail("bad assign operator '" + s + "'");
    }

    Range constraints(const char* tag)
    {
        expect(tag);
        const u32 k = u();
        std::vector<NumericConstraint> cs;
        for (u32 i = 0; i < k; ++i)
        {
            NumericConstraint c;
            c.cmp = comparator();
            c.lhs = expr();
            c.rhs = expr();
            cs.push_back(c);
        }
        return TaskData::append<NumericConstraint>(t.constraints, cs);
    }

    Schema schema()
    {
        Schema s;
        s.name = t.intern_string(word());
        const u32 arity = parameters(0);
        s.original_arity = arity;  // unless the schema says which of its parameters a disjunct of a precondition added
        if (m_in >> std::ws; std::isdigit(m_in.peek()))
        {
            s.original_arity = u();
            if (s.original_arity > arity)
                fail("original arity above the arity of schema '" + std::string(t.str(s.name)) + "'");
        }
        s.params = anonymous_params(arity);
        s.precondition = condition();
        expect("E");
        const u32 ne = u();
        std::vector<ConditionalEffect> ces;
        for (u32 i = 0; i < ne; ++i)
        {
            ConditionalEffect ce;
            const u32 extra = parameters(arity);
            ce.extra_params = TaskData::append<Parameter>(t.params, std::vector<Parameter>(extra));
            ce.condition = condition();
            ce.effects = literals("F");
            if (m_numeric)
            {
                expect("NE");
                const u32 nn = u();
                std::vector<NumericEffect> nes;
                for (u32 j = 0; j < nn; ++j)
                {
                    NumericEffect e;
                    e.op = assign_op(word());
                    e.func = FunctionId{u()};
                    std::vector<Term> ts(t.functions.at(e.func.v).arity);
                    for (auto& x : ts)
                        x = i32v();
                    e.terms = TaskData::append<Term>(t.terms, ts);
                    e.expr = expr();
                    nes.push_back(e);
                }
                ce.numeric_effects = TaskData::append<NumericEffect>(t.numeric_effects, nes);
                expect("NA");
                const std::string op = word();
                if (op != "-")
                {
                    NumericEffect aux;
                    aux.op = assign_op(op);
                    for (u32 f = 0; f < t.functions.size(); ++f)
                        if (t.functions[f].kind == FuncKind::Auxiliary)
                            aux.func = FunctionId{f};
                    aux.expr = expr();
                    ce.auxiliary = aux;
                }
            }
            if (s.original_arity < arity && uses_added_parameter(ce, s.original_arity, arity))
                fail("an effect of schema '" + std::string(t.str(s.name)) +
                     "' uses a parameter that a disjunct of its precondition added");
            ces.push_back(ce);
        }
        s.effects = TaskData::append<ConditionalEffect>(t.conditional_effects, ces);
        return s;
    }

    std::istream& m_in;
    TaskData t;
    bool m_numeric = false;
};

// ------------------------------------------------------------------------------------------------ writer

class Writer
{
public:
    Writer(const TaskData& t, const TextSections& sections)
        : t(t), m_sections(sections), m_numeric(t.has_numerics() || t.metric.has_value())
    {
    }

    std::string write()
    {
        o << "O " << t.objects.size() << "\nP " << t.predicates.size() << "\n";
        for (const auto& p : t.predicates)
            o << (p.kind == PredKind::Static         ? 'S'
                  : p.kind == PredKind::Fluent       ? 'F'
                  : p.helper == HelperKind::Domain   ? 'C'
                  : p.helper == HelperKind::Problem  ? 'P'
                                                     : 'D')
              << " " << p.arity << " " << t.str(p.name) << "\n";
        if (m_numeric)
        {
            o << "N " << t.functions.size() << "\n";
            for (const auto& f : t.functions)
                o << (f.kind == FuncKind::Static ? 'S' : f.kind == FuncKind::Fluent ? 'F' : 'A') << " " << f.arity << " "
                  << t.str(f.name) << "\n";
        }
        atoms("SI", t.static_init);
        atoms("FI", t.fluent_init);
        if (m_numeric)
        {
            std::vector<const GroundFunctionValue*> vals;
            for (const auto& v : t.static_values)
                vals.push_back(&v);
            for (const auto& v : t.fluent_values)
                vals.push_back(&v);
            u32 aux_fid = ~0u;
            for (u32 f = 0; f < t.functions.size(); ++f)
                if (t.functions[f].kind == FuncKind::Auxiliary)
                    aux_fid = f;
            const bool aux = t.auxiliary_initial.has_value() && aux_fid != ~0u;
            o << "NI " << vals.size() + (aux ? 1 : 0) << "\n";
            for (const auto* v : vals)
            {
                o << v->func.v;
                for (ObjectId x : TaskData::slice(t.object_ids, v->objects))
                    o << " " << object_term(x);
                o << " " << num(v->value) << "\n";
            }
            if (aux)
                o << aux_fid << " " << num(*t.auxiliary_initial) << "\n";
        }
        o << "G " << t.goal.literals.count << "\n";
        for (const auto& l : t.literals_of(t.goal))
        {
            o << l.pred.v << " " << (l.positive ? 1 : 0);
            for (Term x : t.terms_of(l))
                o << " " << term_object(x).v;
            o << "\n";
        }
        if (m_numeric)
        {
            constraints("NG", t.goal.constraints);
            if (t.metric)
            {
                o << "M " << (t.metric->minimize ? "min" : "max") << " ";
                expr(t.metric->expr);
                o << "\n";
            }
            else
                o << "M none\n";
        }
        o << "A " << t.schemas.size() << "\n";
        for (const auto& s : t.schemas)
        {
            o << t.str(s.name) << " " << s.arity();
            // the parameters that a disjunct of the precondition added are not the action's
            if (m_sections.original_arities && s.original_arity != s.arity())
                o << " " << s.original_arity;
            o << "\n";
            condition(s.precondition);
            o << "E " << s.effects.count << "\n";
            for (const auto& ce : t.effects_of(s))
            {
                o << ce.extra_params.count << "\n";
                condition(ce.condition);
                lits("F", ce.effects);
                if (m_numeric)
                {
                    o << "NE " << ce.numeric_effects.count << "\n";
                    for (const auto& e : TaskData::slice(t.numeric_effects, ce.numeric_effects))
                    {
                        o << assign_op(e.op) << " " << e.func.v;
                        for (Term x : TaskData::slice(t.terms, e.terms))
                            o << " " << x;
                        o << " ";
                        expr(e.expr);
                        o << "\n";
                    }
                    if (ce.auxiliary)
                    {
                        o << "NA " << assign_op(ce.auxiliary->op) << " ";
                        expr(ce.auxiliary->expr);
                        o << "\n";
                    }
                    else
                        o << "NA -\n";
                }
            }
        }
        if (m_numeric || !t.axioms.empty())
        {
            o << "X " << t.axioms.size() << "\n";
            for (const auto& a : t.axioms)
            {
                o << a.head.pred.v << " " << a.params.count << "\nH";
                for (Term x : t.terms_of(a.head))
                    o << " " << x;
                o << "\n";
                condition(a.body);
            }
        }
        if (t.unused_parameters_collapsed)
        {
            u32 k = 0;
            for (const auto& s : t.schemas)
                k += s.collapsed.count;
            o << "C " << k << "\n";
            for (u32 s = 0; s < t.schemas.size(); ++s)
                for (const auto& c : t.collapsed_of(t.schemas[s]))
                    o << s << " " << c.position << " " << (c.written ? 1 : 0) << " "
                      << (c.representative.valid() ? static_cast<i64>(c.representative.v) : i64{-1}) << "\n";
        }
        if (!t.outcomes.empty())
        {
            o << "PR " << (t.determinized ? 1 : 0) << " " << t.outcomes.size() << "\n";
            for (const SchemaOutcome& x : t.outcomes)
                o << x.action << " " << x.index << " " << x.numerator << " " << x.denominator << "\n";
        }
        if (m_sections.constants && t.constants_recorded)
        {
            u32 k = 0;
            while (k < t.objects.size() && t.objects[k].constant)
                ++k;
            o << "K " << k;
            for (u32 i = 0; i < k; ++i)
                o << " " << t.str(t.objects[i].name);
            o << "\n";
        }
        if (m_sections.encoding_goal && t.encoding_goal_recorded)
        {
            o << "EG " << (t.encoding_goal_complete ? 1 : 0) << " " << t.encoding_goal.count << "\n";
            for (const auto& l : t.encoding_goal_literals())
            {
                o << l.pred.v << " " << (l.positive ? 1 : 0);
                for (Term x : t.terms_of(l))
                    o << " " << term_object(x).v;
                o << "\n";
            }
        }
        return o.str();
    }

private:
    static std::string num(f64 v)
    {
        // Canonical NaN spellings keep the format independent of the standard library's payload notation.
        if (std::isnan(v))
            return std::signbit(v) ? "-nan" : "nan";
        char b[64];
        const auto [p, ec] = std::to_chars(b, b + sizeof b, v);
        if (ec != std::errc{})
            fail("number has no decimal form");
        return std::string(b, p);
    }
    static const char* assign_op(AssignOp op)
    {
        switch (op)
        {
            case AssignOp::Assign: return "assign";
            case AssignOp::Increase: return "increase";
            case AssignOp::Decrease: return "decrease";
            case AssignOp::ScaleUp: return "scale-up";
            case AssignOp::ScaleDown: return "scale-down";
        }
        return "?";
    }
    static const char* comparator(Comparator c)
    {
        switch (c)
        {
            case Comparator::Eq: return "=";
            case Comparator::Ne: return "!=";
            case Comparator::Lt: return "<";
            case Comparator::Le: return "<=";
            case Comparator::Gt: return ">";
            case Comparator::Ge: return ">=";
        }
        return "?";
    }
    void atoms(const char* tag, const std::vector<GroundAtom>& as)
    {
        o << tag << " " << as.size() << "\n";
        for (const auto& a : as)
        {
            o << a.pred.v;
            for (ObjectId x : t.objects_of(a))
                o << " " << x.v;
            o << "\n";
        }
    }
    void lits(const char* tag, Range r)
    {
        o << tag << " " << r.count << "\n";
        for (const auto& l : TaskData::slice(t.literals, r))
        {
            o << l.pred.v << " " << (l.positive ? 1 : 0);
            for (Term x : t.terms_of(l))
                o << " " << x;
            o << "\n";
        }
    }
    void condition(const Condition& c)
    {
        lits("L", c.literals);
        if (m_numeric)
            constraints("NC", c.constraints);
    }
    void constraints(const char* tag, Range r)
    {
        o << tag << " " << r.count << "\n";
        for (const auto& c : TaskData::slice(t.constraints, r))
        {
            o << comparator(c.cmp) << " ";
            expr(c.lhs);
            o << " ";
            expr(c.rhs);
            o << "\n";
        }
    }
    void postfix(u32 e, std::vector<std::string>& toks) const
    {
        const Expr& x = t.exprs[e];
        switch (x.op)
        {
            case ExprOp::Number: toks.push_back("c " + num(x.value)); return;
            case ExprOp::Function:
            {
                const Function& f = t.functions[x.func.v];
                std::string s = f.kind == FuncKind::Static ? "s " : f.kind == FuncKind::Fluent ? "f " : "a ";
                s += std::to_string(x.func.v);
                if (f.kind != FuncKind::Auxiliary)
                    for (Term tt : TaskData::slice(t.terms, x.terms))
                        s += " " + std::to_string(tt);
                toks.push_back(std::move(s));
                return;
            }
            case ExprOp::Neg:
                postfix(x.a, toks);
                toks.push_back("u");
                return;
            default:
                postfix(x.a, toks);
                postfix(x.b, toks);
                toks.push_back(x.op == ExprOp::Add ? "+" : x.op == ExprOp::Sub ? "-" : x.op == ExprOp::Mul ? "*" : "/");
        }
    }
    void expr(u32 e)
    {
        std::vector<std::string> toks;
        postfix(e, toks);
        o << toks.size();
        for (const auto& s : toks)
            o << " " << s;
    }

    const TaskData& t;
    TextSections m_sections;
    bool m_numeric;
    std::ostringstream o;
};
}  // namespace

TaskData read_task_text(std::istream& in) { return Reader(in).read(); }

TaskData read_task_text_file(const std::string& path)
{
    std::ifstream in(path);
    if (!in)
        throw std::runtime_error("task text: cannot open " + path);
    return read_task_text(in);
}

std::string write_task_text(const TaskData& t, const TextSections& sections) { return Writer(t, sections).write(); }
}  // namespace mymyr::formalism
