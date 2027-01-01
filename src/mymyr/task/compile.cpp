// TaskData -> plan::Compiled. The matcher compiler (compile_matcher, compile_schema, the axiom stratification and
// the typed-dense domain rule of freeze_dense_ids) uses a fixed literal classification, binding order heuristic and
// forward-checking data, so that it enumerates exactly the same bindings in the same order on every run.

#include "compile.hpp"

#include "mymyr/core/bitset.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <deque>
#include <functional>
#include <limits>
#include <map>
#include <set>
#include <stdexcept>
#include <span>
#include <string>
#include <tuple>
#include <unordered_map>
#include <vector>

namespace mymyr::detail
{
using namespace formalism;
using plan::TableRef;

void check_supported(const TaskData& t)
{
    for (const auto& p : t.predicates)
        if (p.arity > 64)
            throw std::invalid_argument("mymyr: predicate arity above 64 is not supported");
    for (const auto& f : t.functions)
        if (f.arity > 64)
            throw std::invalid_argument("mymyr: function arity above 64 is not supported");
}

namespace
{
std::vector<u32> distinct_params(std::span<const Term> terms)
{
    std::vector<u32> v;
    for (Term x : terms)
        if (x >= 0 && std::find(v.begin(), v.end(), static_cast<u32>(x)) == v.end())
            v.push_back(static_cast<u32>(x));
    return v;
}

u64 sat_mul(u64 a, u64 b)
{
    constexpr u64 cap = u64{1} << 62;
    if (a == 0 || b == 0)
        return 0;
    if (a > cap / b)
        return cap;
    return std::min(cap, a * b);
}

class Compiler
{
public:
    Compiler(const TaskData& t, const TaskOptions& opt, plan::Compiled& c) : T(t), O(opt), C(c) {}

    void run()
    {
        n = T.num_objects();
        OW = plan::object_words(n);
        C.num_objects = n;
        C.ow = OW;
        const u32 m = static_cast<u32>(T.predicates.size());
        C.kinds.resize(m);
        C.arity.resize(m);
        for (u32 p = 0; p < m; ++p)
        {
            C.kinds[p] = T.predicates[p].kind;
            C.arity[p] = T.predicates[p].arity;
        }
        check_parameters();
        setup_statics();
        setup_view();
        setup_numeric();
        compile_schemas();
        compile_axioms();
        compile_goal();
        compile_metric();
        build_layout();
        resolve_patterns();
        for (const auto& a : T.fluent_init)
        {
            std::vector<u32> rec{a.pred.v};
            for (ObjectId o : T.objects_of(a))
                rec.push_back(o.v);
            C.initial.push_back(std::move(rec));
        }
    }

private:
    // ------------------------------------------------------------------------------------------------ statics
    void setup_statics()
    {
        const u32 m = static_cast<u32>(T.predicates.size());
        s_unary.assign(m, {});
        static_atoms.assign(m, {});
        for (const auto& a : T.static_init)
            static_atoms[a.pred.v].push_back(&a);
        C.statics.resize(m);
        for (u32 p = 0; p < m; ++p)
            if (C.kinds[p] == PredKind::Static)
                build_relation(p, C.arity[p],
                               [&] { return "static predicate '" + std::string(T.str(T.predicates[p].name)) + "'"; });
    }

    /// The static relation p of arity `ar` from static_atoms[p] (`name` names it in errors).
    void build_relation(u32 p, u32 ar, auto&& name)
    {
        if (ar == 1)
        {
            s_unary[p].assign(OW, 0);
            for (const GroundAtom* a : static_atoms[p])
                bits::set(s_unary[p].data(), T.objects_of(*a)[0].v);
        }
        plan::StaticRelation& R = C.statics[p];
        R.arity = ar;
        std::vector<std::vector<u32>> rank(ar, std::vector<u32>(n, ~0u));
        std::vector<u32> dsize(ar, 0);
        for (const GroundAtom* a : static_atoms[p])
        {
            auto objs = T.objects_of(*a);
            for (u32 i = 0; i < ar; ++i)
                if (rank[i][objs[i].v] == ~0u)
                    rank[i][objs[i].v] = 0;  // mark; ranks assigned in object order below
        }
        for (u32 i = 0; i < ar; ++i)
            for (u32 o = 0; o < n; ++o)
                if (rank[i][o] == 0)
                    rank[i][o] = dsize[i]++;
        u64 size = 1;
        for (u32 i = 0; i < ar; ++i)
            size = sat_mul(size, dsize[i]);
        if (size >= plan::StaticRelation::k_outside)
            throw std::invalid_argument("mymyr: " + name() + " has a key space of 2^56 or more");
        R.size = size;
        R.rs.assign(static_cast<usize>(ar) * n, plan::StaticRelation::k_outside);
        u64 stride = 1;
        for (u32 i = ar; i-- > 0;)
        {
            for (u32 o = 0; o < n; ++o)
                if (rank[i][o] != ~0u)
                    R.rs[static_cast<usize>(i) * n + o] = rank[i][o] * stride;
            stride *= std::max<u32>(1, dsize[i]);
        }
        auto key_of = [&](const GroundAtom& a)
        {
            u64 k = 0;
            auto objs = T.objects_of(a);
            for (u32 i = 0; i < ar; ++i)
                k += R.rs[static_cast<usize>(i) * n + objs[i].v];
            return k;
        };
        const u64 count = static_atoms[p].size();
        if (size <= (u64{1} << 24))
        {
            R.bits.assign(std::max<u32>(1, bits::words_for(size)), 0);
            for (const GroundAtom* a : static_atoms[p])
                bits::set(R.bits.data(), key_of(*a));
        }
        else
        {
            u64 cap = 64;
            while (cap < 2 * count)
                cap *= 2;
            R.table.assign(cap, 0);
            R.mask = cap - 1;
            for (const GroundAtom* a : static_atoms[p])
            {
                const u64 k = key_of(*a);
                for (u64 j = plan::StaticRelation::hash_key(k) & R.mask;; j = (j + 1) & R.mask)
                {
                    if (R.table[j] == k + 1)
                        break;
                    if (R.table[j] == 0)
                    {
                        R.table[j] = k + 1;
                        break;
                    }
                }
            }
        }
    }

    bool static_ground_holds(const Literal& l) const
    {
        const plan::StaticRelation& R = C.statics[l.pred.v];
        u64 k = 0;
        auto terms = T.terms_of(l);
        for (u32 i = 0; i < R.arity; ++i)
            k += R.rs[static_cast<usize>(i) * n + term_object(terms[i]).v];
        return R.contains(k);
    }

    /// Word offset (into C.static_words) of the n * OW row table of static `pred`: row(a[from]) has bit a[to].
    u64 static_rows(u32 pred, u32 from, u32 to)
    {
        const auto key = std::make_tuple(pred, from, to);
        if (auto it = row_tables.find(key); it != row_tables.end())
            return it->second;
        const u64 off = C.static_words.size();
        C.static_words.resize(off + static_cast<usize>(n) * OW, 0);
        for (const GroundAtom* a : static_atoms[pred])
        {
            auto objs = T.objects_of(*a);
            bits::set(C.static_words.data() + off + static_cast<usize>(objs[from].v) * OW, objs[to].v);
        }
        row_tables.emplace(key, off);
        return off;
    }

    void setup_view()
    {
        const u32 m = static_cast<u32>(T.predicates.size());
        ViewLayout& V = C.view;
        V.num_objects = n;
        V.ow = OW;
        V.unary_row.assign(m, ViewLayout::k_none);
        V.fwd_row.assign(m, ViewLayout::k_none);
        V.bwd_row.assign(m, ViewLayout::k_none);
        u32 rows = 0;
        for (u32 p = 0; p < m; ++p)
        {
            if (C.kinds[p] == PredKind::Static)
                continue;
            if (C.arity[p] == 1)
                V.unary_row[p] = rows++;
            else if (C.arity[p] == 2)
            {
                V.fwd_row[p] = rows;
                rows += n;
                V.bwd_row[p] = rows;
                rows += n;
            }
        }
        V.rows = rows;
    }

    // ------------------------------------------------------------------------------------------------ numerics
    /// Parameters (terms >= 0) of the function terms of expression e.
    void expr_params(u32 e, std::vector<u32>& out) const
    {
        const Expr& x = T.exprs[e];
        switch (x.op)
        {
            case ExprOp::Number: return;
            case ExprOp::Function:
                for (Term t : TaskData::slice(T.terms, x.terms))
                    if (t >= 0 && std::find(out.begin(), out.end(), static_cast<u32>(t)) == out.end())
                        out.push_back(static_cast<u32>(t));
                return;
            case ExprOp::Neg: expr_params(x.a, out); return;
            default:
                expr_params(x.a, out);
                expr_params(x.b, out);
        }
    }
    std::vector<u32> constraint_params(const NumericConstraint& c) const
    {
        std::vector<u32> v;
        expr_params(c.lhs, v);
        expr_params(c.rhs, v);
        return v;
    }
    void effect_params(const NumericEffect& e, std::vector<u32>& out) const
    {
        for (Term t : TaskData::slice(T.terms, e.terms))
            if (t >= 0 && std::find(out.begin(), out.end(), static_cast<u32>(t)) == out.end())
                out.push_back(static_cast<u32>(t));
        expr_params(e.expr, out);
    }

    /// Whether expression e keeps integral values integral (integral numbers and static values, no division).
    bool integral_expr(u32 e) const
    {
        const Expr& x = T.exprs[e];
        switch (x.op)
        {
            case ExprOp::Number: return std::isfinite(x.value) && x.value == std::nearbyint(x.value);
            case ExprOp::Function:
            {
                const Function& f = T.functions[x.func.v];
                if (f.kind == FuncKind::Static)
                    return static_integral[x.func.v] != 0;
                return f.kind == FuncKind::Fluent;
            }
            case ExprOp::Neg: return integral_expr(x.a);
            case ExprOp::Div: return false;
            default: return integral_expr(x.a) && integral_expr(x.b);
        }
    }

    u64 function_key(const plan::FunctionTable& F, std::span<const ObjectId> objs) const
    {
        u64 k = 0;
        for (u32 i = 0; i < F.arity; ++i)
            k += F.rs[static_cast<usize>(i) * n + objs[i].v];
        return k;
    }
    /// A ground function's arguments and value (NaN: undefined).
    struct KeyValue
    {
        std::span<const ObjectId> args;
        f64 value = 0;
    };

    u32 new_slot(u32 f, std::span<const ObjectId> args)
    {
        const u32 s = N.slots++;
        N.initial.push_back(0);
        N.slot_function.push_back(f);
        N.slot_args.insert(N.slot_args.end(), args.begin(), args.end());
        N.slot_args_begin.push_back(static_cast<u32>(N.slot_args.size()));
        return s;
    }

    /// The argument table of function f from its values (fluent: new slots in the order of `vals`).
    void build_function_table(u32 f, const std::vector<KeyValue>& vals)
    {
        plan::FunctionTable& F = N.tables[f];
        const u32 ar = T.functions[f].arity;
        F.arity = ar;
        F.fluent = T.functions[f].kind == FuncKind::Fluent;
        std::vector<std::vector<u32>> rank(ar, std::vector<u32>(n, ~0u));
        std::vector<u32> dsize(ar, 0);
        for (const KeyValue& v : vals)
            for (u32 i = 0; i < ar; ++i)
                rank[i][v.args[i].v] = 0;
        for (u32 i = 0; i < ar; ++i)
            for (u32 o = 0; o < n; ++o)
                if (rank[i][o] == 0)
                    rank[i][o] = dsize[i]++;
        u64 size = vals.empty() ? 0 : 1;
        for (u32 i = 0; i < ar && size; ++i)
            size = sat_mul(size, dsize[i]);
        if (size >= plan::FunctionTable::k_outside)
            throw std::invalid_argument("mymyr: function '" + std::string(T.str(T.functions[f].name)) + "' has a key space of 2^56 or more");
        F.size = size;
        F.rs.assign(static_cast<usize>(ar) * n, plan::FunctionTable::k_outside);
        u64 stride = 1;
        for (u32 i = ar; i-- > 0;)
        {
            for (u32 o = 0; o < n; ++o)
                if (rank[i][o] != ~0u)
                    F.rs[static_cast<usize>(i) * n + o] = rank[i][o] * stride;
            stride *= std::max<u32>(1, dsize[i]);
        }
        const bool dense = size <= (u64{1} << 24);
        if (!dense)
        {
            u64 cap = 64;
            while (cap < 2 * vals.size())
                cap *= 2;
            F.hkeys.assign(cap, 0);
            F.hmask = cap - 1;
            if (F.fluent)
                F.hslot.assign(cap, plan::FunctionTable::k_none);
            else
                F.hvalue.assign(cap, std::numeric_limits<f64>::quiet_NaN());
        }
        else if (F.fluent)
            F.slot.assign(size, plan::FunctionTable::k_none);
        else
            F.value.assign(size, std::numeric_limits<f64>::quiet_NaN());
        for (const KeyValue& v : vals)
        {
            const u64 k = function_key(F, v.args);
            if (dense)
            {
                if (F.fluent)
                {
                    if (F.slot[k] == plan::FunctionTable::k_none)
                        F.slot[k] = new_slot(f, v.args);
                    N.initial[F.slot[k]] = v.value;  // a repeated value overrides
                }
                else
                    F.value[k] = v.value;
                continue;
            }
            u64 j = plan::FunctionTable::hash_key(k) & F.hmask;
            while (F.hkeys[j] != 0 && F.hkeys[j] != k + 1)
                j = (j + 1) & F.hmask;
            if (F.hkeys[j] == 0)
            {
                F.hkeys[j] = k + 1;
                if (F.fluent)
                    F.hslot[j] = new_slot(f, v.args);
            }
            if (F.fluent)
                N.initial[F.hslot[j]] = v.value;
            else
                F.hvalue[j] = v.value;
        }
    }

    void setup_numeric()
    {
        N.num_objects = n;
        N.quantum = O.numeric_quantum;
        N.tolerant = O.numeric_tolerant;
        N.slot_args_begin.assign(1, 0);
        const u32 m = static_cast<u32>(T.functions.size());
        N.tables.assign(m, {});
        static_integral.assign(m, 1);
        std::vector<std::vector<KeyValue>> svals(m), fvals(m);
        for (const auto& v : T.static_values)
        {
            svals[v.func.v].push_back({TaskData::slice(T.object_ids, v.objects), v.value});
            if (!(std::isfinite(v.value) && v.value == std::nearbyint(v.value)))
                static_integral[v.func.v] = 0;
        }
        for (const auto& v : T.fluent_values)
            fvals[v.func.v].push_back({TaskData::slice(T.object_ids, v.objects), v.value});
        // the ground fluents an assign effect can give a value to also get a slot, undefined until assigned
        assignable_keys(fvals);
        for (const auto& [f, args] : undefined_keys)
            fvals[f].push_back({args, std::numeric_limits<f64>::quiet_NaN()});
        for (u32 f = 0; f < m; ++f)  // slots in (function, arguments) order
            std::stable_sort(fvals[f].begin(), fvals[f].end(), [](const KeyValue& a, const KeyValue& b)
                             { return std::ranges::lexicographical_compare(a.args, b.args); });
        for (u32 f = 0; f < m; ++f)
            switch (T.functions[f].kind)
            {
                case FuncKind::Static: build_function_table(f, svals[f]); break;
                case FuncKind::Fluent: build_function_table(f, fvals[f]); break;
                case FuncKind::Auxiliary: N.has_aux = true; break;
            }
        N.aux_initial = T.auxiliary_initial.value_or(0.0);
        // storage: I32 when the task is statically integral and exact
        bool integral = O.numeric_quantum == 0 && !O.numeric_tolerant;
        for (f64 v : N.initial)
            integral = integral && std::isfinite(v) && v == std::nearbyint(v) && v >= -2147483648.0 && v <= 2147483647.0;
        for (const NumericEffect& e : T.numeric_effects)
            integral = integral && e.op != AssignOp::ScaleDown && integral_expr(e.expr);
        switch (O.numeric_storage)
        {
            case TaskOptions::NumericStorageMode::F64: N.storage = NumericStorage::F64; break;
            case TaskOptions::NumericStorageMode::I32: N.storage = NumericStorage::I32; break;
            case TaskOptions::NumericStorageMode::Auto: N.storage = integral ? NumericStorage::I32 : NumericStorage::F64; break;
        }
        N.words = plan::Numeric::words_for(N.slots, N.storage);
        if (N.storage == NumericStorage::I32)
            for (u32 s = 0; s < N.slots; ++s)
            {
                const f64 v = N.initial[s];
                if (std::isnan(v))
                    throw std::invalid_argument("mymyr: numeric_storage I32 cannot hold undefined values, and function '" +
                                                std::string(T.str(T.functions[N.slot_function[s]].name)) +
                                                "' has one an assign effect can define (use numeric_storage F64 or Auto)");
                if (!(v >= -2147483648.0 && v <= 2147483647.0) || v != std::nearbyint(v))
                    throw std::invalid_argument("mymyr: numeric_storage I32, but an initial value is not an int32");
            }
    }

    /// The ground fluents without an initial value that an `assign` effect can target, into undefined_keys: the
    /// effect's target under every binding of its variables that satisfies the static literals of the precondition
    /// and of the effect's condition over these variables (a superset of the targets of applicable actions).
    void assignable_keys(const std::vector<std::vector<KeyValue>>& fvals)
    {
        constexpr u64 k_max_undefined = u64{1} << 16;  // slots for undefined values
        constexpr u64 k_max_visits = u64{1} << 26;     // bindings visited by the enumeration
        const u32 m = static_cast<u32>(T.functions.size());
        std::vector<std::set<std::vector<u32>>> seen(m);  // per function: the keys with a slot
        std::vector<u8> seeded(m, 0);
        std::vector<u32> key;
        u64 visits = 0;
        for (const Schema& sc : T.schemas)
            for (const ConditionalEffect& ce : T.effects_of(sc))
                for (const NumericEffect& e : TaskData::slice(T.numeric_effects, ce.numeric_effects))
                {
                    if (e.op != AssignOp::Assign || T.functions[e.func.v].kind != FuncKind::Fluent)
                        continue;
                    const u32 f = e.func.v;
                    if (!seeded[f])
                    {
                        seeded[f] = 1;
                        for (const KeyValue& v : fvals[f])
                        {
                            key.clear();
                            for (ObjectId o : v.args)
                                key.push_back(o.v);
                            seen[f].insert(key);
                        }
                    }
                    const auto targs = TaskData::slice(T.terms, e.terms);
                    auto fail = [&](const char* what)
                    {
                        throw std::invalid_argument(std::string("mymyr: an assign effect of action '") + std::string(T.str(sc.name)) +
                                                    "' can target " + what + " of function '" +
                                                    std::string(T.str(T.functions[f].name)) +
                                                    "' that have no initial value (each needs a numeric slot); give them "
                                                    "initial values or constrain the action's parameters with static predicates");
                    };
                    const bool all = static_bindings(
                        targs, {T.literals_of(sc.precondition), T.literals_of(ce.condition)}, visits, k_max_visits,
                        [&](std::span<const ObjectId> args)
                        {
                            key.clear();
                            for (ObjectId o : args)
                                key.push_back(o.v);
                            if (seen[f].insert(key).second)
                            {
                                if (undefined_keys.size() >= k_max_undefined)
                                    fail("more than 65536 values");
                                undefined_keys.emplace_back(f, std::vector<ObjectId>(args.begin(), args.end()));
                            }
                            return true;
                        });
                    if (!all)
                        fail("too many values to enumerate");
                }
    }

    /// Calls f(objects) with the ground instance of `terms` (objects and parameters) under every binding of their
    /// parameters that satisfies the static literals of `conditions` over these parameters and constants, until f
    /// returns false. `visits` counts the objects tried; false when it would exceed `most`.
    template<class F>
    bool static_bindings(std::span<const Term> terms, std::initializer_list<std::span<const Literal>> conditions,
                         u64& visits, u64 most, F&& f) const
    {
        const std::vector<u32> vars = distinct_params(terms);
        auto var_of = [&](Term t)
        { return static_cast<u32>(std::ranges::find(vars, term_parameter(t)) - vars.begin()); };
        // the static literals over these variables and constants, each checked at its last variable
        std::vector<std::vector<const Literal*>> at(vars.size() + 1);
        for (std::span<const Literal> ls : conditions)
            for (const Literal& l : ls)
            {
                if (T.predicates[l.pred.v].kind != PredKind::Static)
                    continue;
                u32 last = 0;
                bool inside = true;
                for (Term t : T.terms_of(l))
                    if (!is_object(t))
                    {
                        const u32 i = var_of(t);
                        inside = inside && i < vars.size();
                        last = std::max(last, i + 1);
                    }
                if (inside)
                    at[last].push_back(&l);
            }
        std::vector<u32> val(vars.size(), 0);
        auto object = [&](Term t) { return is_object(t) ? term_object(t) : ObjectId{val[var_of(t)]}; };
        auto holds = [&](const Literal* l)
        {
            const plan::StaticRelation& R = C.statics[l->pred.v];
            const auto ts = T.terms_of(*l);
            u64 k = 0;
            for (u32 i = 0; i < R.arity; ++i)
                k += R.rs[static_cast<usize>(i) * n + object(ts[i]).v];
            return R.contains(k) == l->positive;
        };
        if (!std::ranges::all_of(at[0], holds))
            return true;
        std::vector<ObjectId> args;
        bool inside = true;
        std::function<bool(u32)> bind = [&](u32 d)  // whether to go on
        {
            if (d == vars.size())
            {
                args.clear();
                for (Term t : terms)
                    args.push_back(object(t));
                return static_cast<bool>(f(std::span<const ObjectId>(args)));
            }
            for (u32 o = 0; o < n; ++o)
            {
                if (++visits > most)
                    return inside = false;
                val[d] = o;
                if (std::ranges::all_of(at[d + 1], holds) && !bind(d + 1))
                    return false;
            }
            return true;
        };
        bind(0);
        return inside;
    }

    // ------------------------------------------------------------------------------------------------ total-cost
    // An action whose total-cost effect has an undefined value, or whose total-cost effects are incompatible, is not
    // applicable. For the unconditional effects this is a static property of the binding: the preconditions get the
    // literals that say so, over static relations of their own ("static function f has a value there"), so that every
    // matcher, mask and applicability test drops these bindings, whether or not it evaluates numeric effects.

    /// A static function that an expression reads at `terms`: it must have a value there (`nonzero`: other than 0).
    struct Need
    {
        u32 func;
        bool nonzero;
        Range terms;
    };
    [[nodiscard]] bool has_value(const Need& x, std::span<const ObjectId> args) const
    {
        const plan::FunctionTable& F = N.tables[x.func];
        const f64 v = F.value_of(function_key(F, args));
        return !std::isnan(v) && !(x.nonzero && v == 0);
    }
    /// What is known statically of the value of an expression of a total-cost effect.
    struct CostValue
    {
        f64 most = 0;        // bound of its magnitude where it is defined
        bool never = false;  // it is undefined under every binding
        bool open = false;   // it may be undefined where its needs are met
    };
    /// The value of expression e, with what it needs to be defined appended to `needs`. `nonzero`: a divisor, or the
    /// factor of a scale-down, which must not be 0 either.
    CostValue cost_value(u32 e, bool nonzero, std::vector<Need>& needs) const
    {
        const Expr& x = T.exprs[e];
        auto constant = [&](f64 v) { return CostValue{std::abs(v), std::isnan(v) || (nonzero && v == 0), false}; };
        CostValue r;
        switch (x.op)
        {
            case ExprOp::Number: return constant(x.value);
            case ExprOp::Function:
            {
                const u32 f = x.func.v;
                if (T.functions[f].kind == FuncKind::Auxiliary)
                    return constant(0);  // as in emit_expr
                const plan::FunctionTable& F = N.tables[f];
                if (F.fluent)
                    return {0, N.slots == 0, true};
                const auto terms = TaskData::slice(T.terms, x.terms);
                if (std::ranges::all_of(terms, [](Term t) { return is_object(t); }))
                {
                    std::vector<ObjectId> objs;
                    for (Term t : terms)
                        objs.push_back(term_object(t));
                    return constant(F.value_of(function_key(F, objs)));
                }
                for (const auto& v : T.static_values)
                    if (v.func.v == f && !std::isnan(v.value))
                        r.most = std::max(r.most, std::abs(v.value));
                needs.push_back({f, nonzero, x.terms});
                break;
            }
            case ExprOp::Neg: r = cost_value(x.a, nonzero, needs); break;
            default:
            {
                const bool division = x.op == ExprOp::Div;
                const CostValue a = cost_value(x.a, false, needs), b = cost_value(x.b, division, needs);
                r.never = a.never || b.never;
                r.open = a.open || b.open || nonzero;  // a compound factor may be 0
                r.most = x.op == ExprOp::Mul ? a.most * b.most : division ? a.most / smallest(x.b) : a.most + b.most;
                break;
            }
        }
        r.open = r.open || !std::isfinite(r.most);  // the arithmetic may leave the finite values
        return r;
    }
    /// The smallest magnitude other than 0 of divisor e (0: unknown).
    f64 smallest(u32 e) const
    {
        const Expr& x = T.exprs[e];
        if (x.op == ExprOp::Number)
            return std::abs(x.value);
        if (x.op == ExprOp::Neg)
            return smallest(x.a);
        if (x.op != ExprOp::Function || T.functions[x.func.v].kind != FuncKind::Static)
            return 0;
        f64 least = std::numeric_limits<f64>::infinity();
        for (const auto& v : T.static_values)
            if (v.func.v == x.func.v && !std::isnan(v.value) && v.value != 0)
                least = std::min(least, std::abs(v.value));
        return least;
    }

    /// The literal that says so, over a static relation of its own past the predicates'.
    Literal need_literal(const Need& x)
    {
        const auto [it, fresh] = value_relations.try_emplace({x.func, x.nonzero}, static_cast<u32>(C.statics.size()));
        const u32 p = it->second;
        if (fresh)
        {
            C.statics.emplace_back();
            s_unary.emplace_back();
            static_atoms.emplace_back();
            for (const auto& v : T.static_values)
                if (v.func.v == x.func && has_value(x, TaskData::slice(T.object_ids, v.objects)))
                    static_atoms[p].push_back(&value_atoms.emplace_back(PredicateId{p}, v.objects));
            build_relation(p, T.functions[x.func].arity,
                           [&] { return "function '" + std::string(T.str(T.functions[x.func].name)) + "'"; });
        }
        return {PredicateId{p}, true, x.terms};
    }

    /// The preconditions that the total-cost effects of a schema imply.
    struct CostRules
    {
        std::vector<Literal> pre;  // static literals the schema's own do not imply
        bool never = false;        // no binding is applicable
        bool open = false;         // Schema::cost_decides
    };
    CostRules cost_rules(const Schema& s)
    {
        CostRules r;
        const auto pre = T.literals_of(s.precondition);
        // the needs that the static literals of `conditions` do not imply; the budget bounds the time per task, a need
        // beyond it is kept
        auto open_needs = [&](std::vector<Need> needs, std::initializer_list<std::span<const Literal>> conditions)
        {
            std::erase_if(needs, [&](const Need& x)
            {
                bool implied = true;
                const bool all = static_bindings(TaskData::slice(T.terms, x.terms), conditions, cost_visits,
                                                 u64{1} << 22, [&](std::span<const ObjectId> args)
                                                 { return implied = has_value(x, args); });
                return all && implied;
            });
            return needs;
        };
        auto conditional = [](const ConditionalEffect& ce)
        {
            return ce.extra_params.count != 0 || ce.condition.literals.count != 0 ||
                   ce.condition.constraints.count != 0;
        };
        std::vector<Need> needs;
        u8 fixed = 0;
        for (const ConditionalEffect& ce : T.effects_of(s))
            if (ce.auxiliary && !conditional(ce))
            {
                const u8 family = plan::effect_family(ce.auxiliary->op);
                const CostValue v = cost_value(ce.auxiliary->expr, ce.auxiliary->op == AssignOp::ScaleDown, needs);
                r.never = r.never || v.never || !plan::compatible_family(fixed, family);
                r.open = r.open || v.open;
                fixed = family;
            }
        for (const Need& x : open_needs(std::move(needs), {pre}))
            r.pre.push_back(need_literal(x));
        for (const ConditionalEffect& ce : T.effects_of(s))
            if (ce.auxiliary && conditional(ce))
            {
                // an effect that does not fire decides nothing: these are never static preconditions
                const u8 family = plan::effect_family(ce.auxiliary->op);
                needs.clear();
                const CostValue v = cost_value(ce.auxiliary->expr, ce.auxiliary->op == AssignOp::ScaleDown, needs);
                // two firings of one effect with forall parameters are compatible as two effects are
                const bool alone = fixed == 0 && (ce.extra_params.count == 0 || family != 1);
                r.open = r.open || v.never || v.open || !(alone || (fixed && plan::compatible_family(fixed, family))) ||
                         !open_needs(needs, {pre, T.literals_of(ce.condition)}).empty();
                fixed = family;
            }
        return r;
    }

    /// The cost rules of every schema. Applicability does not depend on the outcome of an action of a probabilistic
    /// domain: the outcomes of one action share the rules of all of them.
    std::vector<CostRules> schema_cost_rules()
    {
        std::vector<CostRules> rules;
        if (T.outcomes.empty())
            return rules;
        for (const Schema& s : T.schemas)
            rules.push_back(cost_rules(s));
        std::vector<CostRules> all(T.schemas.size());
        for (u32 s = 0; s < T.schemas.size(); ++s)
        {
            CostRules& a = all[T.outcomes[s].action];
            a.never = a.never || rules[s].never;
            a.open = a.open || rules[s].open;
            for (const Literal& l : rules[s].pre)
                if (std::ranges::none_of(a.pre, [&](const Literal& k)
                                         { return k.pred == l.pred && std::ranges::equal(T.terms_of(k), T.terms_of(l)); }))
                    a.pre.push_back(l);
        }
        // a cost that is decided when the action is applied must be the same in every outcome
        for (u32 s = 0; s < T.schemas.size(); ++s)
        {
            const u32 a = T.outcomes[s].action;
            if (all[a].open && cost_key(T.schemas[s]) != cost_key(T.schemas[a]))
                throw std::invalid_argument(
                    "mymyr: action " + std::string(T.str(T.schemas[a].name)) +
                    ": the outcomes have different total-cost effects, while whether the action is applicable can only "
                    "be told when it is applied: some total-cost amount reads a fluent or lacks a value under a "
                    "conditional effect, or conditional effects on total-cost may conflict. Either give every outcome "
                    "the same total-cost effects, or write all amounts with numbers and static functions, outside "
                    "conditional effects");
        }
        for (u32 s = 0; s < T.schemas.size(); ++s)
            rules[s] = all[T.outcomes[s].action];
        return rules;
    }

    /// The total-cost effects of a schema, as text that equal effects share.
    std::string cost_key(const Schema& s) const
    {
        std::string out;
        auto terms = [&](Range r)
        {
            for (const formalism::Term t : TaskData::slice(T.terms, r))
                out += std::to_string(t) + ",";
        };
        auto expr = [&](this auto&& self, u32 e) -> void
        {
            const formalism::Expr& x = T.exprs[e];
            out += std::to_string(static_cast<int>(x.op)) + ":";
            if (x.op == formalism::ExprOp::Number)
                out += std::to_string(std::bit_cast<u64>(x.value));
            else if (x.op == formalism::ExprOp::Function)
            {
                out += std::to_string(x.func.v) + "(";
                terms(x.terms);
                out += ")";
            }
            else
            {
                self(x.a);
                if (x.op != formalism::ExprOp::Neg)
                    self(x.b);
            }
        };
        for (const ConditionalEffect& ce : T.effects_of(s))
        {
            if (!ce.auxiliary)
                continue;
            out += "[" + std::to_string(ce.extra_params.count);
            for (const Literal& l : T.literals_of(ce.condition))
            {
                out += " " + std::to_string(l.pred.v) + (l.positive ? "+" : "-");
                terms(l.terms);
            }
            for (const NumericConstraint& c : T.constraints_of(ce.condition))
            {
                out += " " + std::to_string(static_cast<int>(c.cmp));
                expr(c.lhs);
                expr(c.rhs);
            }
            out += " " + std::to_string(static_cast<int>(ce.auxiliary->op));
            expr(ce.auxiliary->expr);
            out += "]";
        }
        return out;
    }

    void emit_const(f64 v)
    {
        N.code.push_back({plan::NumOp::Const, 0, static_cast<u32>(N.consts.size()), 0});
        N.consts.push_back(v);
    }
    [[nodiscard]] bool single_const_since(usize start) const
    {
        return N.code.size() == start + 1 && N.code.back().op == plan::NumOp::Const;
    }
    /// Structural key of code[b, e): operators, constant bit patterns, slots, tables and their argument terms (the
    /// offsets into N.consts / N.terms do not matter).
    [[nodiscard]] std::string code_key(usize b, usize e) const
    {
        std::string k;
        auto put = [&](u64 v) { k.append(reinterpret_cast<const char*>(&v), sizeof v); };
        for (usize i = b; i < e; ++i)
        {
            const plan::NumIns& in = N.code[i];
            put(static_cast<u64>(in.op) | (static_cast<u64>(in.ar) << 8));
            switch (in.op)
            {
                case plan::NumOp::Const: put(std::bit_cast<u64>(N.consts[in.a])); break;
                case plan::NumOp::SlotF64:
                case plan::NumOp::SlotI32: put(in.a); break;
                case plan::NumOp::LoadF64:
                case plan::NumOp::LoadI32:
                case plan::NumOp::LoadStatic:
                    put(in.a);
                    for (u32 j = 0; j < in.ar; ++j)
                        put(static_cast<u64>(static_cast<i64>(N.terms[in.b + j])));
                    break;
                default: break;
            }
        }
        return k;
    }

    /// Postfix code of expression e with constant folding (static functions of objects, operators over constants).
    void emit_expr(u32 e)
    {
        const Expr& x = T.exprs[e];
        const f64 nan = std::numeric_limits<f64>::quiet_NaN();
        switch (x.op)
        {
            case ExprOp::Number: emit_const(x.value); return;
            case ExprOp::Function:
            {
                const Function& f = T.functions[x.func.v];
                const auto terms = TaskData::slice(T.terms, x.terms);
                if (f.kind == FuncKind::Auxiliary)
                {
                    emit_const(0.0);  // total-cost is not part of the state (it only feeds the metric)
                    return;
                }
                const plan::FunctionTable& F = N.tables[x.func.v];
                if (std::all_of(terms.begin(), terms.end(), [](Term t) { return t < 0; }))
                {
                    std::vector<ObjectId> objs;
                    for (Term t : terms)
                        objs.push_back(term_object(t));
                    const u64 k = function_key(F, objs);
                    if (!F.fluent)
                        emit_const(F.value_of(k));
                    else if (const u32 s = F.slot_of(k); s == plan::FunctionTable::k_none)
                        emit_const(nan);
                    else
                        N.code.push_back({N.storage == NumericStorage::I32 ? plan::NumOp::SlotI32 : plan::NumOp::SlotF64, 0, s, 0});
                    return;
                }
                const plan::NumOp op = !F.fluent ? plan::NumOp::LoadStatic
                                                 : (N.storage == NumericStorage::I32 ? plan::NumOp::LoadI32 : plan::NumOp::LoadF64);
                N.code.push_back({op, static_cast<u8>(terms.size()), x.func.v, static_cast<u32>(N.terms.size())});
                N.terms.insert(N.terms.end(), terms.begin(), terms.end());
                return;
            }
            case ExprOp::Neg:
            {
                const usize start = N.code.size();
                emit_expr(x.a);
                if (single_const_since(start))
                    N.consts[N.code.back().a] = -N.consts[N.code.back().a];
                else
                    N.code.push_back({plan::NumOp::Neg, 0, 0, 0});
                return;
            }
            default:
            {
                const usize start = N.code.size();
                emit_expr(x.a);
                const bool ca = single_const_since(start);
                const usize mid = N.code.size();
                emit_expr(x.b);
                const bool cb = single_const_since(mid);
                if (ca && cb)
                {
                    const f64 r = N.consts[N.code.back().a];
                    N.code.pop_back();
                    f64& l = N.consts[N.code.back().a];
                    switch (x.op)
                    {
                        case ExprOp::Add: l = l + r; break;
                        case ExprOp::Sub: l = l - r; break;
                        case ExprOp::Mul: l = l * r; break;
                        default: l = r == 0 ? nan : l / r; break;
                    }
                    if (N.tolerant && !std::isfinite(l))
                        l = nan;
                    return;
                }
                plan::NumOp op = plan::NumOp::Div;
                if (x.op == ExprOp::Add)
                    op = plan::NumOp::Add;
                else if (x.op == ExprOp::Sub)
                    op = plan::NumOp::Sub;
                else if (x.op == ExprOp::Mul)
                    op = plan::NumOp::Mul;
                // Commutative operands in a canonical order, so that equal expressions compile to equal
                // code (compile_expr shares it); a + b and b + a (a * b, b * a) are the same IEEE-754 result
                if ((op == plan::NumOp::Add || op == plan::NumOp::Mul) && code_key(mid, N.code.size()) < code_key(start, mid))
                    std::rotate(N.code.begin() + static_cast<std::ptrdiff_t>(start), N.code.begin() + static_cast<std::ptrdiff_t>(mid),
                                N.code.end());
                N.code.push_back({op, 0, 0, 0});
            }
        }
    }
    plan::NumProg compile_expr(u32 e)
    {
        plan::NumProg p;
        const usize consts = N.consts.size(), terms = N.terms.size();
        p.begin = static_cast<u32>(N.code.size());
        emit_expr(e);
        p.end = static_cast<u32>(N.code.size());
        // equal expressions share one program
        std::string key = code_key(p.begin, p.end);
        if (const auto it = m_programs.find(key); it != m_programs.end())
        {
            N.code.resize(p.begin);
            N.consts.resize(consts);
            N.terms.resize(terms);
            return it->second;
        }
        m_programs.emplace(std::move(key), p);
        u32 sp = 0, mx = 0;
        for (u32 i = p.begin; i < p.end; ++i)
            switch (N.code[i].op)
            {
                case plan::NumOp::Add:
                case plan::NumOp::Sub:
                case plan::NumOp::Mul:
                case plan::NumOp::Div: --sp; break;
                case plan::NumOp::Neg: break;
                default: mx = std::max(mx, ++sp); break;
            }
        if (mx > plan::Numeric::k_max_stack)
            throw std::invalid_argument("mymyr: a numeric expression is nested too deeply");
        return p;
    }
    plan::NumCheck compile_check(const NumericConstraint& c) { return {c.cmp, compile_expr(c.lhs), compile_expr(c.rhs)}; }
    plan::NumEffect compile_effect(const NumericEffect& e)
    {
        plan::NumEffect c;
        c.op = e.op;
        c.expr = compile_expr(e.expr);
        const auto terms = TaskData::slice(T.terms, e.terms);
        const plan::FunctionTable& F = N.tables[e.func.v];
        c.arity = static_cast<u8>(terms.size());
        if (std::all_of(terms.begin(), terms.end(), [](Term t) { return t < 0; }))
        {
            std::vector<ObjectId> objs;
            for (Term t : terms)
                objs.push_back(term_object(t));
            c.slot = F.slot_of(function_key(F, objs));
        }
        else
        {
            c.lifted = true;
            c.table = e.func.v;
            c.terms = static_cast<u32>(N.terms.size());
            N.terms.insert(N.terms.end(), terms.begin(), terms.end());
        }
        return c;
    }

    void compile_metric()
    {
        if (!T.metric)
            return;
        N.has_metric = true;
        N.minimize = T.metric->minimize;
        N.metric = compile_expr(T.metric->expr);
    }

    // ------------------------------------------------------------------------------------------------ matchers
    /// Static relations of the plan's own follow the predicates' in C.statics (need_literal).
    bool is_static(u32 p) const { return p >= C.kinds.size() || C.kinds[p] == PredKind::Static; }
    plan::LitKind kind_of(u32 p) const
    {
        if (is_static(p))
            return plan::LitKind::Static;
        switch (C.kinds[p])
        {
            case PredKind::Static: return plan::LitKind::Static;
            case PredKind::Fluent: return plan::LitKind::Fluent;
            case PredKind::Derived: return plan::LitKind::Derived;
        }
        return plan::LitKind::Static;
    }
    plan::Pattern pattern(const Literal& l) const
    {
        plan::Pattern pt;
        pt.kind = kind_of(l.pred.v);
        pt.pred = l.pred.v;
        pt.terms = l.terms;
        return pt;
    }
    plan::Check check(const Literal& l) const { return {pattern(l), l.positive}; }

    u64* dom(plan::Matcher& m, u32 v) { return m.dom0.data() + static_cast<usize>(v) * OW; }
    void and_words(u64* d, const u64* s, bool neg)
    {
        for (u32 w = 0; w < OW; ++w)
            d[w] &= neg ? ~s[w] : s[w];
    }
    long popc(const plan::Matcher& m, u32 v) const
    {
        long k = 0;
        for (u32 w = 0; w < OW; ++w)
            k += std::popcount(m.dom0[static_cast<usize>(v) * OW + w]);
        return k;
    }

    plan::Matcher matcher(std::span<const Literal> lits, u32 total, u32 first_free, const std::vector<u8>& relevant,
                          std::span<const NumericConstraint> cons = {})
    {
        plan::Matcher m;
        m.total = total;
        m.first_free = first_free;
        m.dom0.assign(static_cast<usize>(total) * OW, 0);
        for (u32 v = first_free; v < total; ++v)
            for (u32 o = 0; o < n; ++o)
                bits::set(dom(m, v), o);
        std::vector<std::vector<plan::Unary>> unary(total);
        auto is_free = [&](Term x) { return x >= 0 && static_cast<u32>(x) >= first_free; };

        struct Binary
        {
            u32 a, b;  // parameters at positions pa, pb of pred
            u32 pred, pa, pb;
            bool fluent, pos;
        };
        std::vector<Binary> binaries;
        std::vector<const Literal*> leaf;
        for (const Literal& l : lits)
        {
            const u32 p = l.pred.v;
            const bool fluent = !is_static(p);  // fluent or derived: per-state
            const auto terms = T.terms_of(l);
            const auto vars = distinct_params(terms);
            std::vector<u32> fvars;
            for (u32 v : vars)
                if (v >= first_free)
                    fvars.push_back(v);
            if (fvars.empty())
            {
                if (!fluent && vars.empty())
                {
                    if (static_ground_holds(l) != l.positive)
                        m.never = true;
                }
                else
                    m.pre_checks.push_back(check(l));
                continue;
            }
            const u32 ar = l.terms.count;
            if (ar == 1)
            {
                const u32 v = fvars[0];
                if (fluent)
                    unary[v].push_back({TableRef::view_row(C.view.unary_row[p]), !l.positive});
                else
                    and_words(dom(m, v), s_unary[p].data(), !l.positive);
                continue;
            }
            if (ar == 2 && terms[0] != terms[1])
            {
                const bool f0 = is_free(terms[0]), f1 = is_free(terms[1]);
                if (f0 && f1)
                {
                    binaries.push_back({static_cast<u32>(terms[0]), static_cast<u32>(terms[1]), p, 0, 1, fluent, l.positive});
                    continue;
                }
                // exactly one free parameter; the other term is a constant or a prebound parameter
                const u32 fpos = f0 ? 0 : 1, opos = 1 - fpos;
                const u32 v = static_cast<u32>(terms[fpos]);
                const Term other = terms[opos];
                if (other >= 0)
                {
                    binaries.push_back({static_cast<u32>(other), v, p, opos, fpos, fluent, l.positive});
                    continue;
                }
                const u32 cobj = term_object(other).v;
                if (fluent)
                {
                    const u32 row = fpos == 0 ? C.view.bwd_row[p] + cobj : C.view.fwd_row[p] + cobj;
                    unary[v].push_back({TableRef::view_row(row), !l.positive});
                }
                else
                {
                    const u64 off = static_rows(p, opos, fpos);
                    and_words(dom(m, v), C.static_words.data() + off + static_cast<usize>(cobj) * OW, !l.positive);
                }
                continue;
            }
            // arity >= 3 or repeated variables: checked when bound. Static positive k-ary literals additionally
            // contribute projections as row / domain constraints (sound over-approximations).
            if (!fluent && l.positive && ar >= 3)
            {
                for (u32 i = 0; i < ar; ++i)
                    for (u32 j = 0; j < ar; ++j)
                        if (i != j && is_free(terms[j]) && terms[i] >= 0 && terms[i] != terms[j] && (!is_free(terms[i]) || i < j))
                            binaries.push_back({static_cast<u32>(terms[i]), static_cast<u32>(terms[j]), p, i, j, false, true});
                for (u32 i = 0; i < ar; ++i)
                    if (is_free(terms[i]))
                    {
                        std::vector<u64> proj(OW, 0);
                        for (const GroundAtom* a : static_atoms[p])
                        {
                            auto objs = T.objects_of(*a);
                            bool ok = true;
                            for (u32 j = 0; j < ar && ok; ++j)
                                if (terms[j] < 0 && objs[j] != term_object(terms[j]))
                                    ok = false;
                            if (ok)
                                bits::set(proj.data(), objs[i].v);
                        }
                        and_words(dom(m, static_cast<u32>(terms[i])), proj.data(), false);
                    }
            }
            leaf.push_back(&l);
        }
        for (u32 v = first_free; v < total; ++v)
            if (!bits::any(dom(m, v), OW))
                m.never = true;

        // Order free parameters: effect-relevant first, then witness-only; inside each group greedily pick the
        // parameter with the most constraints to already placed parameters, ties broken by fewest candidates.
        std::vector<u32> order;
        std::vector<bool> placed(total, false);
        for (u32 v = 0; v < first_free; ++v)
            placed[v] = true;
        for (int group = 0; group < 2; ++group)
            for (;;)
            {
                int best = -1;
                long best_score = 0;
                for (u32 v = first_free; v < total; ++v)
                {
                    if (placed[v] || (relevant[v] != 0) != (group == 0))
                        continue;
                    long links = 0;
                    for (const auto& b : binaries)
                        if ((b.a == v && placed[b.b]) || (b.b == v && placed[b.a]))
                            ++links;
                    const long score = links * 1000000 + static_cast<long>(unary[v].size()) * 10000 - popc(m, v);
                    if (best < 0 || score > best_score)
                        best = static_cast<int>(v), best_score = score;
                }
                if (best < 0)
                    break;
                placed[best] = true;
                order.push_back(static_cast<u32>(best));
            }
        m.first_exist = 0;
        while (m.first_exist < order.size() && relevant[order[m.first_exist]])
            ++m.first_exist;
        std::vector<i32> pos_of(total, -1);  // prebound parameters come "before" step 0
        for (u32 d = 0; d < order.size(); ++d)
            pos_of[order[d]] = static_cast<i32>(d);

        std::vector<std::vector<plan::Row>> step_rows(order.size());
        std::vector<std::vector<u32>> step_checks(order.size());
        for (const auto& b : binaries)
        {
            const bool a_first = pos_of[b.a] < pos_of[b.b];
            const u32 later = a_first ? b.b : b.a, earlier = a_first ? b.a : b.b;
            const u32 epos = a_first ? b.pa : b.pb, lpos = a_first ? b.pb : b.pa;
            TableRef base;
            if (b.fluent)  // binary fluent: row indexed by the value at epos, bits over values at lpos
                base = TableRef::view_row(epos == 0 ? C.view.fwd_row[b.pred] : C.view.bwd_row[b.pred]);
            else
                base = TableRef::static_words(static_rows(b.pred, epos, lpos));
            step_rows[pos_of[later]].push_back({base, earlier, !b.pos});
        }
        for (const Literal* l : leaf)
        {
            i32 last = -1;
            for (u32 v : distinct_params(T.terms_of(*l)))
                last = std::max(last, pos_of[v]);
            step_checks[last].push_back(static_cast<u32>(m.checks.size()));
            m.checks.push_back(check(*l));
        }
        // numeric constraints: checked at the step of their last free parameter (the probe's early placement)
        std::vector<std::vector<u32>> step_nchecks(order.size());
        std::vector<std::vector<u32>> nfree;
        for (const NumericConstraint& c : cons)
        {
            std::vector<u32> fv;
            for (u32 v : constraint_params(c))
                if (v >= first_free)
                    fv.push_back(v);
            const plan::NumCheck nc = compile_check(c);
            if (fv.empty())
            {
                m.npre.push_back(nc);
                continue;
            }
            i32 last = -1;
            for (u32 v : fv)
                last = std::max(last, pos_of[v]);
            step_nchecks[last].push_back(static_cast<u32>(m.nchecks.size()));
            m.nchecks.push_back(nc);
            nfree.push_back(std::move(fv));
        }
        for (u32 d = 0; d < order.size(); ++d)
        {
            plan::Step st;
            st.param = order[d];
            st.row_begin = static_cast<u32>(m.rows.size());
            m.rows.insert(m.rows.end(), step_rows[d].begin(), step_rows[d].end());
            st.row_end = static_cast<u32>(m.rows.size());
            st.check_begin = static_cast<u32>(m.step_checks.size());
            m.step_checks.insert(m.step_checks.end(), step_checks[d].begin(), step_checks[d].end());
            st.check_end = static_cast<u32>(m.step_checks.size());
            st.ncheck_begin = static_cast<u32>(m.step_nchecks.size());
            m.step_nchecks.insert(m.step_nchecks.end(), step_nchecks[d].begin(), step_nchecks[d].end());
            st.ncheck_end = static_cast<u32>(m.step_nchecks.size());
            m.steps.push_back(st);
        }
        {
            std::vector<std::vector<u32>> nchecks_of(total);
            m.ncheck_vars_begin.assign(1, 0);
            for (u32 ci = 0; ci < m.nchecks.size(); ++ci)
            {
                for (u32 v : nfree[ci])
                {
                    m.ncheck_vars.push_back(v);
                    nchecks_of[v].push_back(ci);
                }
                m.ncheck_vars_begin.push_back(static_cast<u32>(m.ncheck_vars.size()));
            }
            m.fc_nchecks_begin.assign(total + 1, 0);
            for (u32 v = 0; v < total; ++v)
            {
                m.fc_nchecks_begin[v] = static_cast<u32>(m.fc_nchecks.size());
                m.fc_nchecks.insert(m.fc_nchecks.end(), nchecks_of[v].begin(), nchecks_of[v].end());
            }
            m.fc_nchecks_begin[total] = static_cast<u32>(m.fc_nchecks.size());
        }
        m.unary_begin.assign(total + 1, 0);
        for (u32 v = 0; v < total; ++v)
        {
            m.unary_begin[v] = static_cast<u32>(m.unary.size());
            m.unary.insert(m.unary.end(), unary[v].begin(), unary[v].end());
        }
        m.unary_begin[total] = static_cast<u32>(m.unary.size());

        // Forward-checking data: rows in both directions between free parameters, prebound rows folded up front.
        m.relevant = relevant;
        m.free_params = order;
        std::vector<std::vector<plan::Edge>> fc_out(total);
        auto row_base = [&](const Binary& b, bool from_a) -> TableRef
        {
            const u32 fpos = from_a ? b.pa : b.pb, tpos = from_a ? b.pb : b.pa;
            if (b.fluent)
                return TableRef::view_row(fpos == 0 ? C.view.fwd_row[b.pred] : C.view.bwd_row[b.pred]);
            return TableRef::static_words(static_rows(b.pred, fpos, tpos));
        };
        for (const auto& b : binaries)
        {
            const bool a_free = b.a >= first_free, b_free = b.b >= first_free;
            if (a_free && b_free)
            {
                fc_out[b.a].push_back({b.b, row_base(b, true), !b.pos});
                fc_out[b.b].push_back({b.a, row_base(b, false), !b.pos});
            }
            else if (a_free)
            {
                m.fc_pre.push_back({row_base(b, false), b.b, !b.pos});
                m.fc_pre_to.push_back(b.a);
            }
            else
            {
                m.fc_pre.push_back({row_base(b, true), b.a, !b.pos});
                m.fc_pre_to.push_back(b.b);
            }
        }
        m.fc_out_begin.assign(total + 1, 0);
        for (u32 v = 0; v < total; ++v)
        {
            m.fc_out_begin[v] = static_cast<u32>(m.fc_out.size());
            m.fc_out.insert(m.fc_out.end(), fc_out[v].begin(), fc_out[v].end());
        }
        m.fc_out_begin[total] = static_cast<u32>(m.fc_out.size());
        std::vector<std::vector<u32>> checks_of(total);
        m.check_vars_begin.push_back(0);
        for (u32 ci = 0; ci < m.checks.size(); ++ci)
        {
            for (u32 v : distinct_params(T.terms_of(*leaf[ci])))
                if (v >= first_free)
                {
                    m.check_vars.push_back(v);
                    checks_of[v].push_back(ci);
                }
            m.check_vars_begin.push_back(static_cast<u32>(m.check_vars.size()));
        }
        m.fc_checks_begin.assign(total + 1, 0);
        for (u32 v = 0; v < total; ++v)
        {
            m.fc_checks_begin[v] = static_cast<u32>(m.fc_checks.size());
            m.fc_checks.insert(m.fc_checks.end(), checks_of[v].begin(), checks_of[v].end());
        }
        m.fc_checks_begin[total] = static_cast<u32>(m.fc_checks.size());

        switch (O.matching)
        {
            case TaskOptions::Matching::FixedOrder: m.use_fc = false; break;
            case TaskOptions::Matching::ForwardChecking: m.use_fc = true; break;
            case TaskOptions::Matching::Auto: m.use_fc = order.size() > O.fc_auto_free_params; break;
        }
        m.binds_in_order = !m.use_fc;
        for (u32 d = 0; d < order.size(); ++d)
            if (order[d] != first_free + d)
                m.binds_in_order = false;
        return m;
    }

    /// Refuses a task whose schemas or axioms bind more variables than binding enumeration supports.
    void check_parameters() const
    {
        auto refuse = [](const std::string& what, u32 n)
        {
            throw std::invalid_argument("mymyr: " + what + " has " + std::to_string(n) + " parameters; at most " +
                                        std::to_string(formalism::k_max_parameters) + " are supported");
        };
        for (const Schema& s : T.schemas)
        {
            u32 extra = 0;
            for (const ConditionalEffect& ce : T.effects_of(s))
                extra = std::max(extra, ce.extra_params.count);
            if (s.arity() + u64{extra} > formalism::k_max_parameters)
                refuse("action " + std::string(T.str(s.name)), s.arity() + extra);
        }
        for (const Axiom& a : T.axioms)
            if (a.params.count > formalism::k_max_parameters)
                refuse("an axiom of " + std::string(T.str(T.predicates[a.head.pred.v].name)), a.params.count);
    }

    /// Per schema, or per action of a task with outcomes (the other entries are empty): the parameters in literal
    /// effects, conditions of conditional effects (literals and numeric constraints), numeric effects (targets and
    /// values) and total-cost effects. Bindings that differ only in the other (witness) parameters must not differ in any
    /// effect, applicability rule or cost.
    std::vector<std::vector<u8>> relevant_parameters() const
    {
        std::vector<std::vector<u8>> out(T.schemas.size());
        for (u32 si = 0; si < T.schemas.size(); ++si)
        {
            const Schema& s = T.schemas[si];
            std::vector<u8>& relevant = out[T.outcomes.empty() ? si : T.outcomes[si].action];
            relevant.resize(s.arity(), 0);
            auto mark = [&](const std::vector<u32>& ps)
            {
                for (u32 x : ps)
                    if (x < s.arity())
                        relevant[x] = 1;
            };
            for (const auto& ce : T.effects_of(s))
            {
                for (Range r : {ce.condition.literals, ce.effects})
                    for (const Literal& l : TaskData::slice(T.literals, r))
                        for (Term x : T.terms_of(l))
                            if (x >= 0 && static_cast<u32>(x) < s.arity())
                                relevant[x] = 1;
                for (const NumericConstraint& nc : T.constraints_of(ce.condition))
                    mark(constraint_params(nc));
                std::vector<u32> ps;
                for (const NumericEffect& e : TaskData::slice(T.numeric_effects, ce.numeric_effects))
                    effect_params(e, ps);
                if (ce.auxiliary)
                    effect_params(*ce.auxiliary, ps);
                mark(ps);
            }
        }
        return out;
    }

    void compile_schemas()
    {
        std::vector<CostRules> cost_rules_of = schema_cost_rules();
        const std::vector<std::vector<u8>> relevance = relevant_parameters();
        for (u32 si = 0; si < T.schemas.size(); ++si)
        {
            const Schema& s = T.schemas[si];
            plan::Schema c;
            c.arity = s.arity();
            c.masks = std::make_unique<plan::MaskMatcher[]>(c.arity + 1);
            c.bind_size = c.arity;
            // Effect-relevant parameters (relevant_parameters). The outcomes of a probabilistic action share theirs, so
            // that witness pruning keeps the same bindings for each of them.
            const std::vector<u8>& relevant = relevance[T.outcomes.empty() ? si : T.outcomes[si].action];
            const CostRules costs = T.outcomes.empty() ? cost_rules(s) : cost_rules_of[si];
            c.cost_decides = costs.open;
            std::vector<Literal> pre(std::from_range, T.literals_of(s.precondition));
            pre.insert(pre.end(), costs.pre.begin(), costs.pre.end());
            const auto pre_cons = T.constraints_of(s.precondition);
            c.pre[0] = matcher(pre, c.arity, 0, relevant, pre_cons);
            c.pre[1] = matcher(pre, c.arity, 0, std::vector<u8>(c.arity, 1), pre_cons);
            for (const Literal& l : pre)
                c.pre_lits.push_back(check(l));
            for (const NumericConstraint& nc : pre_cons)
                c.pre_nums.push_back(compile_check(nc));
            if (costs.never || !formalism::has_representatives(T, s))
            {
                // A total-cost effect without a value, or a collapsed parameter without an object of its type: the
                // schema has no action. Its matchers never match, and a check that never holds (a key outside every
                // static relation) refuses a given binding.
                c.pre[0].never = c.pre[1].never = true;
                plan::Check none;
                none.pat.kind = plan::LitKind::Static;
                none.pat.base = plan::StaticRelation::k_outside;
                if (!T.predicates.empty())
                    c.pre_lits.push_back(none);
            }
            for (const auto& ce : T.effects_of(s))
            {
                const auto effs = TaskData::slice(T.literals, ce.effects);
                const auto neffs = TaskData::slice(T.numeric_effects, ce.numeric_effects);
                const bool numeric = !neffs.empty() || ce.auxiliary.has_value();
                const u32 extra = ce.extra_params.count;
                if (extra == 0 && ce.condition.literals.count == 0 && ce.condition.constraints.count == 0)
                {
                    for (const Literal& l : effs)
                        (l.positive ? c.adds : c.dels).push_back(pattern(l));
                    if (numeric)
                    {
                        plan::NumGroup g;
                        for (const NumericEffect& e : neffs)
                            g.neffs.push_back(compile_effect(e));
                        if (ce.auxiliary)
                        {
                            g.has_aux = true;
                            g.aux = {ce.auxiliary->op, compile_expr(ce.auxiliary->expr)};
                        }
                        c.num_order.push_back({false, static_cast<u32>(c.uncond_num.size())});
                        c.uncond_num.push_back(std::move(g));
                    }
                    continue;
                }
                const u32 total = c.arity + extra;
                c.bind_size = std::max(c.bind_size, total);
                std::vector<u8> rel(total, 1);
                for (u32 v = c.arity; v < total; ++v)
                    rel[v] = numeric ? 1 : 0;  // every firing of a numeric (non-idempotent) effect counts
                for (const Literal& l : effs)
                    for (Term x : T.terms_of(l))
                        if (x >= 0)
                            rel[x] = 1;
                plan::CondEffect cce;
                cce.cond = matcher(T.literals_of(ce.condition), total, c.arity, rel, T.constraints_of(ce.condition));
                for (const Literal& l : effs)
                    (l.positive ? cce.adds : cce.dels).push_back(pattern(l));
                cce.extras = extra > 0;
                if (extra > 0 && !numeric && !cce.cond.never)
                    choose_driver(cce, T.literals_of(ce.condition), c.arity, total, rel);
                if (numeric)
                {
                    cce.numeric = true;
                    for (const NumericEffect& e : neffs)
                        cce.neffs.push_back(compile_effect(e));
                    if (ce.auxiliary)
                    {
                        cce.has_aux = true;
                        cce.aux = {ce.auxiliary->op, compile_expr(ce.auxiliary->expr)};
                    }
                    c.num_order.push_back({true, static_cast<u32>(c.ces.size())});
                }
                c.ces.push_back(std::move(cce));
                C.has_conditional_effects = true;
            }
            C.max_bind = std::max(C.max_bind, c.bind_size);
            C.schemas.push_back(std::move(c));
        }
    }

    /// Atom-driven enumeration of a conditional effect's forall bindings (plan::CondEffect::driver): the first positive
    /// fluent condition literal of arity >= 3 mentioning every forall parameter, if every forall parameter is effect-
    /// relevant (each binding fires once, as with the matcher, which then emits no witness-pruned duplicates either).
    /// Unary and binary literals stay with the matcher: its view rows already restrict the candidates to true atoms,
    /// while a literal of arity >= 3 is only tested once all its parameters are bound (the object product).
    void choose_driver(plan::CondEffect& cce, std::span<const Literal> cond, u32 arity, u32 total, const std::vector<u8>& rel)
    {
        for (u32 v = arity; v < total; ++v)
            if (!rel[v])
                return;
        for (const Literal& l : cond)
        {
            if (!l.positive || C.kinds[l.pred.v] != PredKind::Fluent || T.terms_of(l).size() < 3)
                continue;
            const auto terms = T.terms_of(l);
            bool covers = true;
            for (u32 v = arity; v < total && covers; ++v)
                covers = std::find(terms.begin(), terms.end(), static_cast<Term>(v)) != terms.end();
            if (!covers)
                continue;
            u32 id = 0;
            while (id < C.drivers.size() && C.drivers[id] != l.pred.v)
                ++id;
            if (id == C.drivers.size())
                C.drivers.push_back(l.pred.v);
            cce.driver = id;
            cce.driver_terms.assign(terms.begin(), terms.end());
            for (const Literal& x : cond)
                cce.lits.push_back(check(x));
            return;
        }
    }

    void compile_axioms()
    {
        const auto& xs = T.axioms;
        if (xs.empty())
            return;
        const u32 m = static_cast<u32>(T.predicates.size());
        std::vector<u32> rank(m, 0);
        for (bool changed = true; changed;)
        {
            changed = false;
            for (const auto& x : xs)
                for (const Literal& l : T.literals_of(x.body))
                    if (C.kinds[l.pred.v] == PredKind::Derived)
                    {
                        const u32 need = rank[l.pred.v] + (l.positive ? 0 : 1);
                        if (rank[x.head.pred.v] < need)
                        {
                            rank[x.head.pred.v] = need;
                            changed = true;
                            if (need > m)
                                throw std::invalid_argument("mymyr: axioms are not stratifiable");
                        }
                    }
        }
        u32 top = 0;
        for (const auto& x : xs)
            top = std::max(top, rank[x.head.pred.v]);
        C.strata.resize(top + 1);
        for (const auto& x : xs)
        {
            const u32 arity = x.params.count;
            std::vector<u8> rel(arity, 0);
            for (Term v : T.terms_of(x.head))
                if (v >= 0)
                    rel[v] = 1;
            C.strata[rank[x.head.pred.v]].axioms.push_back({pattern(x.head), matcher(T.literals_of(x.body), arity, 0, rel, T.constraints_of(x.body))});
            C.max_bind = std::max(C.max_bind, arity);
        }
        for (const auto& x : xs)
            for (const Literal& l : T.literals_of(x.body))
                if (C.kinds[l.pred.v] == PredKind::Derived && rank[l.pred.v] == rank[x.head.pred.v])
                    C.strata[rank[x.head.pred.v]].recursive = true;
        // drop empty strata (ranks without axioms)
        std::erase_if(C.strata, [](const plan::Stratum& s) { return s.axioms.empty(); });
    }

    void compile_goal()
    {
        std::set<std::vector<u32>> seen[2];  // by polarity: a repeated literal is one part of the goal
        for (const Literal& l : T.literals_of(T.goal))
        {
            if (C.kinds[l.pred.v] == PredKind::Static)
            {
                if (static_ground_holds(l) != l.positive)
                    C.goal.unsatisfiable = true;
                continue;
            }
            if (!seen[l.positive].insert(literal_key(l)).second)
                continue;
            C.goal.lits.push_back(check(l));
            C.goal.uses_derived |= C.kinds[l.pred.v] == PredKind::Derived;
        }
        for (const NumericConstraint& c : T.constraints_of(T.goal))
        {
            const plan::NumCheck nc = compile_check(c);
            if (!constant(nc.lhs) || !constant(nc.rhs))
                N.goal.push_back(nc);
            else if (!plan::holds(N, nc, nullptr, nullptr))
                C.goal.unsatisfiable = true;  // no state changes it: decided here, as a static literal is
        }
        // The goal as written, expanded into ground literals the goal implies (TaskData::encoding_goal), decides what
        // goal normalization hides in axioms: a statically false literal there (a disjunction whose disjuncts are all
        // statically false, a quantified equality that fails), or an atom it wants both true and false.
        if (T.encoding_goal_unsatisfiable || contradictory(T.encoding_goal_literals()) ||
            contradictory(T.literals_of(T.goal)))
            C.goal.unsatisfiable = true;
    }

    /// Whether a ground program is a constant: folding leaves one for every expression over static functions.
    [[nodiscard]] bool constant(plan::NumProg p) const
    {
        return p.end == p.begin + 1 && N.code[p.begin].op == plan::NumOp::Const;
    }

    /// The predicate and terms of a literal.
    [[nodiscard]] std::vector<u32> literal_key(const Literal& l) const
    {
        std::vector<u32> k{l.pred.v};
        for (Term x : T.terms_of(l))
            k.push_back(static_cast<u32>(x));
        return k;
    }

    /// Whether a conjunction of ground literals wants one atom both true and false.
    [[nodiscard]] bool contradictory(std::span<const Literal> lits) const
    {
        std::set<std::vector<u32>> positive;
        for (const Literal& l : lits)
            if (l.positive)
                positive.insert(literal_key(l));
        return std::ranges::any_of(lits,
                                   [&](const Literal& l) { return !l.positive && positive.contains(literal_key(l)); });
    }

    // ------------------------------------------------------------------------------------------------ layout
    void build_layout()
    {
        const u32 m = static_cast<u32>(T.predicates.size());
        std::vector<std::vector<std::vector<u64>>> bits(m);
        for (u32 p = 0; p < m; ++p)
            if (C.kinds[p] != PredKind::Static)
                bits[p].assign(C.arity[p], std::vector<u64>(OW, 0));
        auto add_term = [&](u32 p, u32 i, Term t, const plan::Matcher& mt)
        {
            if (t < 0)
                bits::set(bits[p][i].data(), term_object(t).v);
            else
                for (u32 w = 0; w < OW; ++w)
                    bits[p][i][w] |= mt.dom0[static_cast<usize>(t) * OW + w];
        };
        auto add_pattern = [&](const plan::Pattern& pt, auto&& matcher_of)
        {
            const auto terms = TaskData::slice(T.terms, pt.terms);
            for (u32 i = 0; i < terms.size(); ++i)
                add_term(pt.pred, i, terms[i], matcher_of(terms[i]));
        };
        for (const plan::Schema& s : C.schemas)
        {
            for (const auto& a : s.adds)
                add_pattern(a, [&](Term) -> const plan::Matcher& { return s.pre[0]; });
            for (const auto& ce : s.ces)
                for (const auto& a : ce.adds)
                    add_pattern(a, [&](Term t) -> const plan::Matcher&
                                { return (t < 0 || static_cast<u32>(t) < s.arity) ? s.pre[0] : ce.cond; });
        }
        for (const auto& st : C.strata)
            for (const auto& x : st.axioms)
                add_pattern(x.head, [&](Term) -> const plan::Matcher& { return x.body; });
        for (const auto& a : T.fluent_init)
        {
            auto objs = T.objects_of(a);
            for (u32 i = 0; i < objs.size(); ++i)
                bits::set(bits[a.pred.v][i].data(), objs[i].v);
        }

        CanonicalLayout& L = C.layout;
        L.num_objects = n;
        L.arity = C.arity;
        L.offset.assign(m, CanonicalLayout::k_none);
        L.size.assign(m, 0);
        L.pos_begin.assign(m, 0);
        u64 running = 0, positions = 0;
        std::vector<u32> preds;
        for (PredKind k : {PredKind::Fluent, PredKind::Derived})
        {
            for (u32 p = 0; p < m; ++p)
                if (C.kinds[p] == k)
                    preds.push_back(p);
        }
        for (u32 p : preds)
        {
            L.pos_begin[p] = positions;
            positions += C.arity[p];
            L.max_arity = std::max(L.max_arity, C.arity[p]);
        }
        L.rs.assign(positions * n, CanonicalLayout::k_outside);
        L.stride.assign(positions, 0);
        L.domain_size.assign(positions, 0);
        L.domain_begin.assign(positions, 0);
        for (u32 p : preds)
        {
            const u32 ar = C.arity[p];
            u64 size = 1;
            for (u32 i = 0; i < ar; ++i)
            {
                const u64 pos = L.pos_begin[p] + i;
                L.domain_begin[pos] = L.domain.size();
                for (u32 o = 0; o < n; ++o)
                    if (bits::test(bits[p][i].data(), OW, o))
                        L.domain.push_back(o);
                L.domain_size[pos] = static_cast<u32>(L.domain.size() - L.domain_begin[pos]);
                size = sat_mul(size, L.domain_size[pos]);
            }
            u64 st = 1;
            for (u32 i = ar; i-- > 0;)
            {
                const u64 pos = L.pos_begin[p] + i;
                L.stride[pos] = st;
                for (u32 r = 0; r < L.domain_size[pos]; ++r)
                    L.rs[pos * n + L.domain[L.domain_begin[pos] + r]] = r * st;
                st = sat_mul(st, std::max<u32>(1, L.domain_size[pos]));
            }
            L.size[p] = size;
            L.offset[p] = running;
            running = std::min<u64>(running + size, u64{1} << 62);
            if (C.kinds[p] == PredKind::Fluent)
                L.fluent_count = running;  // fluent predicates come first: the end of the fluent block
        }
        L.total = running;
        for (u32 p : preds)
            if (L.size[p] > 0)
                L.by_offset.push_back(p);
    }

    void resolve(plan::Pattern& pt)
    {
        if (pt.kind == plan::LitKind::Static && pt.base == plan::StaticRelation::k_outside && pt.terms.count == 0)
            return;  // the check of a schema without actions: its key stays outside every relation
        const auto terms = TaskData::slice(T.terms, pt.terms);
        pt.var_begin = static_cast<u32>(C.pattern_vars.size());
        pt.var_count = 0;
        pt.base = 0;
        if (pt.kind == plan::LitKind::Static)
        {
            const plan::StaticRelation& R = C.statics[pt.pred];
            for (u32 i = 0; i < terms.size(); ++i)
            {
                const u64* tab = R.position_table(i, n);
                if (terms[i] < 0)
                    pt.base += tab[term_object(terms[i]).v];
                else
                    C.pattern_vars.push_back({static_cast<u32>(terms[i]), tab}), ++pt.var_count;
            }
            return;
        }
        const CanonicalLayout& L = C.layout;
        pt.base = L.offset[pt.pred];
        for (u32 i = 0; i < terms.size(); ++i)
        {
            const u64* tab = L.position_table(pt.pred, i);
            if (terms[i] < 0)
                pt.base += tab[term_object(terms[i]).v];
            else
                C.pattern_vars.push_back({static_cast<u32>(terms[i]), tab}), ++pt.var_count;
        }
    }

    void resolve(plan::Matcher& m)
    {
        for (auto& c : m.pre_checks)
            resolve(c.pat);
        for (auto& c : m.checks)
            resolve(c.pat);
    }

    void resolve_patterns()
    {
        // pattern_vars holds raw pointers into C.layout.rs / C.statics[p].rs, which are final at this point
        for (auto& s : C.schemas)
        {
            resolve(s.pre[0]);
            resolve(s.pre[1]);
            for (auto* v : {&s.adds, &s.dels})
                for (auto& pt : *v)
                    resolve(pt);
            for (auto& c : s.pre_lits)
                resolve(c.pat);
            for (auto& ce : s.ces)
            {
                resolve(ce.cond);
                for (auto* v : {&ce.adds, &ce.dels})
                    for (auto& pt : *v)
                        resolve(pt);
                for (auto& c : ce.lits)
                    resolve(c.pat);
            }
        }
        for (auto& st : C.strata)
            for (auto& x : st.axioms)
            {
                resolve(x.head);
                resolve(x.body);
            }
        for (auto& c : C.goal.lits)
            resolve(c.pat);
    }

    const TaskData& T;
    const TaskOptions& O;
    plan::Compiled& C;
    u32 n = 0, OW = 1;
    std::vector<std::vector<u64>> s_unary;
    std::vector<std::vector<const GroundAtom*>> static_atoms;
    std::deque<std::pair<u32, std::vector<ObjectId>>> undefined_keys;  // (function, arguments) without an initial value
    std::map<std::pair<u32, bool>, u32> value_relations;               // need_literal: (function, nonzero) -> relation
    std::deque<GroundAtom> value_atoms;                                // their atoms
    u64 cost_visits = 0;                                               // cost_rules: objects tried
    std::map<std::tuple<u32, u32, u32>, u64> row_tables;
    plan::Numeric& N = C.num;
    std::unordered_map<std::string, plan::NumProg> m_programs;  // compile_expr: code key -> program
    std::vector<u8> static_integral;  // per function: every static value is an integer
};
}  // namespace

void compile_task(const TaskData& t, const TaskOptions& options, plan::Compiled& out)
{
    Compiler(t, options, out).run();
}

plan::Matcher compile_mask(const plan::Compiled& C, u32 schema, u32 depth)
{
    const plan::Schema& ps = C.schemas.at(schema);
    const plan::Matcher& src = ps.pre[1];
    const bool exists = depth == ps.arity;
    const u32 first = exists ? 0 : depth, total = ps.arity;
    plan::Matcher m;
    m.total = total;
    m.first_free = first;
    m.never = src.never;
    m.use_fc = src.use_fc;
    m.dom0 = src.dom0;
    m.unary = src.unary;
    m.unary_begin = src.unary_begin;
    m.relevant.assign(total, 0);
    for (u32 v = first; v < total; ++v)
        m.relevant[v] = (!exists && v == depth) || (ps.numeric() && ps.pre[0].relevant[v]);

    std::vector<u8> placed(total, 0);
    std::fill(placed.begin(), placed.begin() + first, 1);
    for (u32 group = 0; group < 2; ++group)
        for (;;)
        {
            u32 best = total;
            i64 best_score = std::numeric_limits<i64>::lowest();
            for (u32 v = first; v < total; ++v)
            {
                if (placed[v] || (m.relevant[v] != 0) != (group == 0))
                    continue;
                i64 links = 0;
                for (u32 e = src.fc_out_begin[v]; e < src.fc_out_begin[v + 1]; ++e)
                    links += placed[src.fc_out[e].to];
                const i64 score = links * 1000000 + i64{src.unary_begin[v + 1] - src.unary_begin[v]} * 10000 -
                                  static_cast<i64>(bits::count(src.dom0.data() + usize{v} * C.ow, C.ow));
                if (best == total || score > best_score)
                    best = v, best_score = score;
            }
            if (best == total)
                break;
            placed[best] = 1;
            m.free_params.push_back(best);
            m.first_exist += group == 0;
        }
    std::vector<i32> position(total, -1);
    for (u32 d = 0; d < m.free_params.size(); ++d)
        position[m.free_params[d]] = static_cast<i32>(d);

    // Every fully prebound literal is checked, including unary and binary constraints folded into domains or rows.
    for (const plan::Check& c : ps.pre_lits)
    {
        bool bound = true;
        for (u32 i = 0; i < c.pat.var_count; ++i)
            bound &= C.pattern_vars[c.pat.var_begin + i].param < first;
        if (bound)
            m.pre_checks.push_back(c);
    }
    std::vector<std::vector<u32>> checks(m.free_params.size()), nums(m.free_params.size());
    auto distribute = [&](const auto& input, const auto& begins, const auto& vars, auto& output,
                          auto& pre, auto& var_begin, auto& free_vars, auto& at_step,
                          auto& per_param_begin, auto& per_param)
    {
        std::vector<std::vector<u32>> per(total);
        var_begin.push_back(0);
        for (u32 i = 0; i < input.size(); ++i)
        {
            i32 last = -1;
            for (u32 j = begins[i]; j < begins[i + 1]; ++j)
                last = std::max(last, position[vars[j]]);
            if (last < 0)
            {
                pre.push_back(input[i]);
                continue;
            }
            const u32 ci = static_cast<u32>(output.size());
            output.push_back(input[i]);
            at_step[last].push_back(ci);
            for (u32 j = begins[i]; j < begins[i + 1]; ++j)
                if (vars[j] >= first)
                {
                    free_vars.push_back(vars[j]);
                    per[vars[j]].push_back(ci);
                }
            var_begin.push_back(static_cast<u32>(free_vars.size()));
        }
        per_param_begin.push_back(0);
        for (const auto& indices : per)
        {
            per_param.insert(per_param.end(), indices.begin(), indices.end());
            per_param_begin.push_back(static_cast<u32>(per_param.size()));
        }
    };
    distribute(src.checks, src.check_vars_begin, src.check_vars, m.checks, m.pre_checks,
               m.check_vars_begin, m.check_vars, checks, m.fc_checks_begin, m.fc_checks);
    m.npre = src.npre;
    distribute(src.nchecks, src.ncheck_vars_begin, src.ncheck_vars, m.nchecks, m.npre,
               m.ncheck_vars_begin, m.ncheck_vars, nums, m.fc_nchecks_begin, m.fc_nchecks);

    m.fc_out_begin.push_back(0);
    for (u32 v = 0; v < total; ++v)
    {
        for (u32 e = src.fc_out_begin[v]; e < src.fc_out_begin[v + 1]; ++e)
        {
            const plan::Edge& edge = src.fc_out[e];
            if (v < first && edge.to >= first)
            {
                m.fc_pre.push_back({edge.base, v, edge.neg});
                m.fc_pre_to.push_back(edge.to);
            }
            else if (v >= first && edge.to >= first)
                m.fc_out.push_back(edge);
        }
        m.fc_out_begin.push_back(static_cast<u32>(m.fc_out.size()));
    }
    for (u32 d = 0; d < m.free_params.size(); ++d)
    {
        const u32 v = m.free_params[d];
        plan::Step st;
        st.param = v;
        st.row_begin = static_cast<u32>(m.rows.size());
        for (u32 from = 0; from < total; ++from)
            if (position[from] < static_cast<i32>(d))
                for (u32 e = src.fc_out_begin[from]; e < src.fc_out_begin[from + 1]; ++e)
                    if (const plan::Edge& edge = src.fc_out[e]; edge.to == v)
                        m.rows.push_back({edge.base, from, edge.neg});
        st.row_end = static_cast<u32>(m.rows.size());
        st.check_begin = static_cast<u32>(m.step_checks.size());
        m.step_checks.insert(m.step_checks.end(), checks[d].begin(), checks[d].end());
        st.check_end = static_cast<u32>(m.step_checks.size());
        st.ncheck_begin = static_cast<u32>(m.step_nchecks.size());
        m.step_nchecks.insert(m.step_nchecks.end(), nums[d].begin(), nums[d].end());
        st.ncheck_end = static_cast<u32>(m.step_nchecks.size());
        m.steps.push_back(st);
    }
    return m;
}

const plan::Matcher& mask_matcher(const plan::Compiled& C, u32 schema, u32 entry)
{
    const plan::Schema& ps = C.schemas.at(schema);
    plan::MaskMatcher& cached = ps.masks[entry];
    cached.once.call(
        [&] { cached.matcher = std::make_unique<plan::Matcher>(compile_mask(C, schema, entry ? entry - 1 : ps.arity)); });
    return *cached.matcher;
}
}  // namespace mymyr::detail
