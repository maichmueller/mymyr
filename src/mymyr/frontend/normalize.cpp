#include "normalize.hpp"

#include "diagnose.hpp"

#include <loki/details/pddl/action.hpp>
#include <loki/details/pddl/atom.hpp>
#include <loki/details/pddl/axiom.hpp>
#include <loki/details/pddl/conditions.hpp>
#include <loki/details/pddl/domain_builder.hpp>
#include <loki/details/pddl/effects.hpp>
#include <loki/details/pddl/function.hpp>
#include <loki/details/pddl/function_expressions.hpp>
#include <loki/details/pddl/function_skeleton.hpp>
#include <loki/details/pddl/function_value.hpp>
#include <loki/details/pddl/literal.hpp>
#include <loki/details/pddl/object.hpp>
#include <loki/details/pddl/parameter.hpp>
#include <loki/details/pddl/metric.hpp>
#include <loki/details/pddl/predicate.hpp>
#include <loki/details/pddl/problem.hpp>
#include <loki/details/pddl/problem_builder.hpp>
#include <loki/details/pddl/repositories.hpp>
#include <loki/details/pddl/requirements.hpp>
#include <loki/details/pddl/term.hpp>
#include <loki/details/pddl/type.hpp>
#include <loki/details/pddl/variable.hpp>

#include <algorithm>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <variant>
#include <vector>

namespace mymyr::frontend::detail
{
namespace
{
using VarList = std::vector<loki::Variable>;

void add_unique(VarList& out, loki::Variable v)
{
    if (std::find(out.begin(), out.end(), v) == out.end())
        out.push_back(v);
}

void term_vars(const loki::TermList& ts, const VarList& bound, VarList& out)
{
    for (const auto& t : ts)
        if (const auto* v = std::get_if<loki::Variable>(&t->get_object_or_variable()))
            if (std::find(bound.begin(), bound.end(), *v) == bound.end())
                add_unique(out, *v);
}

void expression_vars(const loki::FunctionExpression& e, const VarList& bound, VarList& out)
{
    std::visit(
        [&](auto&& x)
        {
            using T = std::decay_t<decltype(x)>;
            if constexpr (std::is_same_v<T, loki::FunctionExpressionBinaryOperator>)
            {
                expression_vars(x->get_left_function_expression(), bound, out);
                expression_vars(x->get_right_function_expression(), bound, out);
            }
            else if constexpr (std::is_same_v<T, loki::FunctionExpressionMultiOperator>)
            {
                for (const auto& y : x->get_function_expressions())
                    expression_vars(y, bound, out);
            }
            else if constexpr (std::is_same_v<T, loki::FunctionExpressionMinus>)
                expression_vars(x->get_function_expression(), bound, out);
            else if constexpr (std::is_same_v<T, loki::FunctionExpressionFunction>)
                term_vars(x->get_function()->get_terms(), bound, out);
        },
        e->get_function_expression());
}

/// The free variables of a condition, in the order of their first occurrence.
void free_vars(const loki::Condition& c, VarList& bound, VarList& out)
{
    std::visit(
        [&](auto&& x)
        {
            using T = std::decay_t<decltype(x)>;
            if constexpr (std::is_same_v<T, loki::ConditionLiteral>)
                term_vars(x->get_literal()->get_atom()->get_terms(), bound, out);
            else if constexpr (std::is_same_v<T, loki::ConditionNumericConstraint>)
            {
                expression_vars(x->get_left_function_expression(), bound, out);
                expression_vars(x->get_right_function_expression(), bound, out);
            }
            else if constexpr (std::is_same_v<T, loki::ConditionAnd> || std::is_same_v<T, loki::ConditionOr>)
            {
                for (const auto& part : x->get_conditions())
                    free_vars(part, bound, out);
            }
            else if constexpr (std::is_same_v<T, loki::ConditionNot>)
                free_vars(x->get_condition(), bound, out);
            else if constexpr (std::is_same_v<T, loki::ConditionImply>)
            {
                free_vars(x->get_left_condition(), bound, out);
                free_vars(x->get_right_condition(), bound, out);
            }
            else  // exists, forall
            {
                const size_t n = bound.size();
                for (const auto& p : x->get_parameters())
                    bound.push_back(p->get_variable());
                free_vars(x->get_condition(), bound, out);
                bound.resize(n);
            }
        },
        c->get_condition());
}

VarList free_vars(const loki::Condition& c)
{
    VarList bound, out;
    free_vars(c, bound, out);
    return out;
}

/// Whether the negation normal form of `c` (at `positive` polarity) has a universal quantifier with a free variable in
/// `effect_vars`: loki's RemoveUniversalQuantifiers finds no parameter for such a variable.
bool has_unscoped_universal(const loki::Condition& c, bool positive, const VarList& effect_vars)
{
    return std::visit(
        [&](auto&& x) -> bool
        {
            using T = std::decay_t<decltype(x)>;
            if constexpr (std::is_same_v<T, loki::ConditionLiteral> || std::is_same_v<T, loki::ConditionNumericConstraint>)
                return false;
            else if constexpr (std::is_same_v<T, loki::ConditionAnd> || std::is_same_v<T, loki::ConditionOr>)
                return std::any_of(x->get_conditions().begin(), x->get_conditions().end(),
                                   [&](const loki::Condition& part) { return has_unscoped_universal(part, positive, effect_vars); });
            else if constexpr (std::is_same_v<T, loki::ConditionNot>)
                return has_unscoped_universal(x->get_condition(), !positive, effect_vars);
            else if constexpr (std::is_same_v<T, loki::ConditionImply>)
                return has_unscoped_universal(x->get_left_condition(), !positive, effect_vars)
                       || has_unscoped_universal(x->get_right_condition(), positive, effect_vars);
            else
            {
                const bool universal = std::is_same_v<T, loki::ConditionForall> == positive;
                if (universal)
                    for (const auto& v : free_vars(c))
                        if (std::find(effect_vars.begin(), effect_vars.end(), v) != effect_vars.end())
                            return true;
                return has_unscoped_universal(x->get_condition(), positive, effect_vars);
            }
        },
        c->get_condition());
}

// ------------------------------------------------------------------------------------------------ conditions

// loki's disjunctive normal form loses a disjunction of a conjunction that has two of them (and reads past the end of
// the list), so such a condition is brought into that form before loki sees it.

/// A condition at a polarity: `false` stands for its negation.
using Signed = std::pair<loki::Condition, bool>;

/// The condition under its negations.
Signed without_not(loki::Condition c, bool positive)
{
    while (const auto* n = std::get_if<loki::ConditionNot>(&c->get_condition()))
    {
        c = (*n)->get_condition();
        positive = !positive;
    }
    return {c, positive};
}

/// The operands of a condition that is a conjunction (`conjunction`) or a disjunction in negation normal form;
/// nothing for any other condition.
std::optional<std::vector<Signed>> operands(const Signed& s, bool conjunction)
{
    const auto& [c, positive] = s;
    std::vector<Signed> out;
    if (const auto* a = std::get_if<loki::ConditionAnd>(&c->get_condition()); a && positive == conjunction)
        for (const auto& part : (*a)->get_conditions())
            out.push_back(without_not(part, positive));
    else if (const auto* o = std::get_if<loki::ConditionOr>(&c->get_condition()); o && positive != conjunction)
        for (const auto& part : (*o)->get_conditions())
            out.push_back(without_not(part, positive));
    else if (const auto* i = std::get_if<loki::ConditionImply>(&c->get_condition()); i && positive != conjunction)
        out = {without_not((*i)->get_left_condition(), !positive), without_not((*i)->get_right_condition(), positive)};
    else
        return std::nullopt;
    return out;
}

/// The operands of a conjunction with those of nested conjunctions in their place, without repeats.
void conjuncts_of(const Signed& s, std::vector<Signed>& out)
{
    if (const auto parts = operands(s, true))
        for (const Signed& part : *parts)
            conjuncts_of(part, out);
    else if (std::ranges::find(out, s) == out.end())
        out.push_back(s);
}

/// The body of a quantifier and whether the quantifier is existential at this polarity; nothing for other conditions.
std::optional<std::pair<Signed, bool>> quantified(const Signed& s)
{
    const auto& [c, positive] = s;
    if (const auto* e = std::get_if<loki::ConditionExists>(&c->get_condition()))
        return std::pair{without_not((*e)->get_condition(), positive), positive};
    if (const auto* f = std::get_if<loki::ConditionForall>(&c->get_condition()))
        return std::pair{without_not((*f)->get_condition(), positive), !positive};
    return std::nullopt;
}

/// Whether loki's negation normal form of `s` is a disjunction at the top. Sets `lost` when some conjunction in it,
/// also one in the rule of a universal quantifier, has two disjunctions.
bool disjunctive(const Signed& s, bool& lost)
{
    if (operands(s, true))
    {
        std::vector<Signed> parts;
        conjuncts_of(s, parts);
        u32 disjunctions = 0;
        for (const Signed& part : parts)
            disjunctions += disjunctive(part, lost);
        lost |= disjunctions > 1;
        return disjunctions > 0;
    }
    if (const auto parts = operands(s, false))
    {
        for (const Signed& part : *parts)
            disjunctive(part, lost);
        return true;
    }
    if (const auto q = quantified(s))
    {
        if (q->second)
            return disjunctive(q->first, lost);
        // not (exists x. body): loki makes a predicate whose rule is exists x. body
        disjunctive(without_not(q->first.first, !q->first.second), lost);
    }
    return false;
}

bool needs_distribution(const loki::Condition& c)
{
    bool lost = false;
    disjunctive(without_not(c, true), lost);
    return lost;
}

/// Whether a conditional effect under `s` fires once per disjunct or per witness after loki's translation.
bool has_alternatives(const Signed& s)
{
    for (const bool conjunction : {true, false})
        if (const auto parts = operands(s, conjunction))
            return (!conjunction && parts->size() > 1) || std::ranges::any_of(*parts, has_alternatives);
    const auto q = quantified(s);
    return q && q->second;
}

/// Whether `e` has a numeric effect that counts each time it fires.
bool accumulates(const loki::Effect& e)
{
    return std::visit(
        [](auto&& x) -> bool
        {
            using T = std::decay_t<decltype(x)>;
            if constexpr (std::is_same_v<T, loki::EffectNumeric>)
                return x->get_assign_operator() != loki::AssignOperatorEnum::ASSIGN;
            else if constexpr (std::is_same_v<T, loki::EffectAnd> || std::is_same_v<T, loki::EffectCompositeOneof>)
                return std::ranges::any_of(x->get_effects(), [](const loki::Effect& part) { return accumulates(part); });
            else if constexpr (std::is_same_v<T, loki::EffectCompositeProbabilistic>)
                return std::ranges::any_of(x->get_effect_distribution(),
                                           [](const auto& part) { return accumulates(part.second); });
            else if constexpr (std::is_same_v<T, loki::EffectCompositeForall> || std::is_same_v<T, loki::EffectCompositeWhen>)
                return accumulates(x->get_effect());
            else
                return false;
        },
        e->get_effect());
}

/// Whether the condition of the conditional effect of `x` must become a derived predicate, so that the effect counts
/// once however many disjuncts or witnesses make it hold.
bool counts_once(const loki::Condition& condition, const loki::Effect& effect)
{
    return accumulates(effect) && has_alternatives(without_not(condition, true));
}

/// Whether some condition of `e` needs distribution.
bool needs_distribution(const loki::Effect& e)
{
    return std::visit(
        [](auto&& x) -> bool
        {
            using T = std::decay_t<decltype(x)>;
            if constexpr (std::is_same_v<T, loki::EffectAnd> || std::is_same_v<T, loki::EffectCompositeOneof>)
                return std::ranges::any_of(x->get_effects(), [](const loki::Effect& p) { return needs_distribution(p); });
            else if constexpr (std::is_same_v<T, loki::EffectCompositeProbabilistic>)
                return std::ranges::any_of(x->get_effect_distribution(),
                                           [](const auto& p) { return needs_distribution(p.second); });
            else if constexpr (std::is_same_v<T, loki::EffectCompositeForall>)
                return needs_distribution(x->get_effect());
            else if constexpr (std::is_same_v<T, loki::EffectCompositeWhen>)
                return needs_distribution(x->get_condition()) || needs_distribution(x->get_effect());
            else
                return false;
        },
        e->get_effect());
}

/// Whether some conditional effect of `e` needs lifting: inside a forall effect, its condition has a universal
/// quantifier over a variable of an enclosing forall effect, or its effect must count once (counts_once).
bool needs_lifting(const loki::Effect& e, VarList& effect_vars)
{
    return std::visit(
        [&](auto&& x) -> bool
        {
            using T = std::decay_t<decltype(x)>;
            if constexpr (std::is_same_v<T, loki::EffectAnd> || std::is_same_v<T, loki::EffectCompositeOneof>)
                return std::any_of(x->get_effects().begin(), x->get_effects().end(),
                                   [&](const loki::Effect& part) { return needs_lifting(part, effect_vars); });
            else if constexpr (std::is_same_v<T, loki::EffectCompositeProbabilistic>)
                return std::any_of(x->get_effect_distribution().begin(), x->get_effect_distribution().end(),
                                   [&](const auto& part) { return needs_lifting(part.second, effect_vars); });
            else if constexpr (std::is_same_v<T, loki::EffectCompositeForall>)
            {
                const size_t n = effect_vars.size();
                for (const auto& p : x->get_parameters())
                    effect_vars.push_back(p->get_variable());
                const bool out = needs_lifting(x->get_effect(), effect_vars);
                effect_vars.resize(n);
                return out;
            }
            else if constexpr (std::is_same_v<T, loki::EffectCompositeWhen>)
                return (!effect_vars.empty() && has_unscoped_universal(x->get_condition(), true, effect_vars))
                       || counts_once(x->get_condition(), x->get_effect()) || needs_lifting(x->get_effect(), effect_vars);
            else
                return false;
        },
        e->get_effect());
}

// ------------------------------------------------------------------------------------------------ choices

/// One effect of an outcome: a choice-free effect of the parsed domain under the conditions of the conditional effects
/// around it, outermost first.
struct Item
{
    std::vector<loki::Condition> when;
    loki::Effect effect;
};

struct Outcome
{
    formalism::Fraction probability{1, 1};
    std::vector<Item> items;
};

/// The most outcomes that an action may have while its choices are multiplied out, before equal ones are merged.
constexpr usize k_max_partial = usize{1} << 16;

bool has_choice(const loki::Effect& e)
{
    return std::visit(
        [](auto&& x) -> bool
        {
            using T = std::decay_t<decltype(x)>;
            if constexpr (std::is_same_v<T, loki::EffectCompositeProbabilistic>)
                return true;
            else if constexpr (std::is_same_v<T, loki::EffectAnd> || std::is_same_v<T, loki::EffectCompositeOneof>)
                return std::ranges::any_of(x->get_effects(), [](const loki::Effect& part) { return has_choice(part); });
            else if constexpr (std::is_same_v<T, loki::EffectCompositeForall> || std::is_same_v<T, loki::EffectCompositeWhen>)
                return has_choice(x->get_effect());
            else
                return false;
        },
        e->get_effect());
}

/// Whether `e` changes nothing however its quantifiers are instantiated.
bool is_empty(const loki::Effect& e)
{
    return std::visit(
        [](auto&& x) -> bool
        {
            using T = std::decay_t<decltype(x)>;
            if constexpr (std::is_same_v<T, loki::EffectAnd>)
                return std::ranges::all_of(x->get_effects(), [](const loki::Effect& p) { return is_empty(p); });
            else if constexpr (std::is_same_v<T, loki::EffectCompositeForall> || std::is_same_v<T, loki::EffectCompositeWhen>)
                return is_empty(x->get_effect());
            else
                return false;
        },
        e->get_effect());
}

/// The smallest code of a probability in `e`, which orders choices as the text does; ~0 without one.
f64 first_code(const loki::Effect& e)
{
    return std::visit(
        [](auto&& x) -> f64
        {
            using T = std::decay_t<decltype(x)>;
            f64 out = std::numeric_limits<f64>::infinity();
            if constexpr (std::is_same_v<T, loki::EffectCompositeProbabilistic>)
                for (const auto& [code, part] : x->get_effect_distribution())
                    out = std::min(out, code);
            else if constexpr (std::is_same_v<T, loki::EffectAnd>)
                for (const auto& part : x->get_effects())
                    out = std::min(out, first_code(part));
            else if constexpr (std::is_same_v<T, loki::EffectCompositeForall> || std::is_same_v<T, loki::EffectCompositeWhen>)
                out = first_code(x->get_effect());
            return out;
        },
        e->get_effect());
}

void function_names(const loki::FunctionExpression& e, std::vector<std::string>& out)
{
    std::visit(
        [&](auto&& x)
        {
            using T = std::decay_t<decltype(x)>;
            if constexpr (std::is_same_v<T, loki::FunctionExpressionBinaryOperator>)
            {
                function_names(x->get_left_function_expression(), out);
                function_names(x->get_right_function_expression(), out);
            }
            else if constexpr (std::is_same_v<T, loki::FunctionExpressionMultiOperator>)
                for (const auto& y : x->get_function_expressions())
                    function_names(y, out);
            else if constexpr (std::is_same_v<T, loki::FunctionExpressionMinus>)
                function_names(x->get_function_expression(), out);
            else if constexpr (std::is_same_v<T, loki::FunctionExpressionFunction>)
                out.push_back(x->get_function()->get_function_skeleton()->get_name());
        },
        e->get_function_expression());
}

/// The functions that some effect changes.
void effect_targets(const loki::Effect& e, std::unordered_set<std::string>& out)
{
    std::visit(
        [&](auto&& x)
        {
            using T = std::decay_t<decltype(x)>;
            if constexpr (std::is_same_v<T, loki::EffectNumeric>)
                out.insert(x->get_function()->get_function_skeleton()->get_name());
            else if constexpr (std::is_same_v<T, loki::EffectAnd> || std::is_same_v<T, loki::EffectCompositeOneof>)
                for (const auto& part : x->get_effects())
                    effect_targets(part, out);
            else if constexpr (std::is_same_v<T, loki::EffectCompositeProbabilistic>)
                for (const auto& [code, part] : x->get_effect_distribution())
                    effect_targets(part, out);
            else if constexpr (std::is_same_v<T, loki::EffectCompositeForall> || std::is_same_v<T, loki::EffectCompositeWhen>)
                effect_targets(x->get_effect(), out);
        },
        e->get_effect());
}

/// Multiplies the choices of one action's effect out.
class Multiplier
{
public:
    Multiplier(const std::vector<formalism::Fraction>& probability, const std::unordered_set<std::string>& changed,
               const ActionError& error)
        : m_probability(probability), m_changed(changed), m_error(error)
    {
    }

    /// The outcomes of `e`: merged, in the order of the text's choices.
    std::vector<Outcome> outcomes(const loki::Effect& e)
    {
        std::vector<loki::Condition> when;
        return expand(e, when);
    }

private:
    const std::vector<formalism::Fraction>& m_probability;
    const std::unordered_set<std::string>& m_changed;
    const ActionError& m_error;

    [[noreturn]] void fail(const std::string& message) const
    {
        m_error(message);
        std::abort();  // ActionError does not return
    }

    formalism::Fraction checked(std::optional<formalism::Fraction> f) const
    {
        if (!f)
            fail("the probability of an outcome needs a denominator above 2^63; write the probabilities with fewer "
                    "digits");
        return *f;
    }

    static void items_of(const loki::Effect& e, std::vector<loki::Condition>& when, std::vector<Item>& out)
    {
        std::visit(
            [&](auto&& x)
            {
                using T = std::decay_t<decltype(x)>;
                if constexpr (std::is_same_v<T, loki::EffectAnd>)
                    for (const auto& part : x->get_effects())
                        items_of(part, when, out);
                else if constexpr (std::is_same_v<T, loki::EffectCompositeWhen>)
                {
                    when.push_back(x->get_condition());
                    items_of(x->get_effect(), when, out);
                    when.pop_back();
                }
                else if (!is_empty(e))
                    out.push_back({when, e});
            },
            e->get_effect());
    }

    /// Adds `o` to `out`, or its probability to an equal outcome there.
    void merge(std::vector<Outcome>& out, std::map<std::vector<std::vector<const void*>>, usize>& index, Outcome&& o) const
    {
        if (o.probability.numerator == 0)
            return;
        // the items as a multiset; a literal effect twice is the effect once
        std::vector<std::vector<const void*>> key;
        std::vector<std::pair<std::vector<const void*>, const Item*>> keyed;
        for (const Item& item : o.items)
        {
            std::vector<const void*> k;
            for (const auto& c : item.when)
                k.push_back(&*c);
            k.push_back(&*item.effect);
            key.push_back(std::move(k));
        }
        std::ranges::sort(key);
        std::vector<std::vector<const void*>> unique;
        for (usize i = 0; i < key.size(); ++i)
        {
            const auto* effect = static_cast<const loki::EffectImpl*>(key[i].back());
            if (i > 0 && key[i] == key[i - 1] && std::holds_alternative<loki::EffectLiteral>(effect->get_effect()))
                continue;
            unique.push_back(key[i]);
        }
        const auto [it, fresh] = index.try_emplace(std::move(unique), out.size());
        if (fresh)
            out.push_back(std::move(o));
        else
            out[it->second].probability = checked(formalism::add(out[it->second].probability, o.probability));
        if (out.size() > k_max_partial)
            fail("more than " + std::to_string(k_max_partial) + " outcomes");
    }

    /// The choices of `a` and then `b`, independent of each other.
    std::vector<Outcome> product(const std::vector<Outcome>& a, const std::vector<Outcome>& b) const
    {
        if (a.size() * b.size() > (usize{1} << 20))
            fail("more than " + std::to_string(k_max_partial) + " outcomes");
        std::vector<Outcome> out;
        std::map<std::vector<std::vector<const void*>>, usize> index;
        for (const Outcome& x : a)
            for (const Outcome& y : b)
            {
                Outcome o{checked(formalism::multiply(x.probability, y.probability)), x.items};
                o.items.insert(o.items.end(), y.items.begin(), y.items.end());
                merge(out, index, std::move(o));
            }
        return out;
    }

    /// Refuses the numeric effects inside a choice that applicability could depend on.
    void check_numerics(const loki::Effect& e) const
    {
        std::visit(
            [&](auto&& x)
            {
                using T = std::decay_t<decltype(x)>;
                if constexpr (std::is_same_v<T, loki::EffectNumeric>)
                {
                    const std::string& name = x->get_function()->get_function_skeleton()->get_name();
                    if (name != "total-cost")
                        fail("a numeric effect on '" + name +
                                "' inside a probabilistic effect is not supported; only total-cost may differ between "
                                "outcomes");
                    std::vector<std::string> used;
                    function_names(x->get_function_expression(), used);
                    for (const std::string& f : used)
                        if (m_changed.contains(f))
                            fail("a total-cost inside a probabilistic effect that depends on the fluent '" + f +
                                    "' is not supported; use a constant or a static function");
                }
                else if constexpr (std::is_same_v<T, loki::EffectAnd>)
                    for (const auto& part : x->get_effects())
                        check_numerics(part);
                else if constexpr (std::is_same_v<T, loki::EffectCompositeForall> || std::is_same_v<T, loki::EffectCompositeWhen>)
                    check_numerics(x->get_effect());
            },
            e->get_effect());
    }

    std::vector<Outcome> expand(const loki::Effect& e, std::vector<loki::Condition>& when)
    {
        if (!has_choice(e))
        {
            Outcome o;
            items_of(e, when, o.items);
            return {std::move(o)};
        }
        return std::visit(
            [&](auto&& x) -> std::vector<Outcome>
            {
                using T = std::decay_t<decltype(x)>;
                if constexpr (std::is_same_v<T, loki::EffectAnd>)
                {
                    loki::EffectList parts = x->get_effects();
                    std::ranges::stable_sort(parts, {}, [](const loki::Effect& p) { return first_code(p); });
                    std::vector<Outcome> out{Outcome{}};
                    for (const auto& part : parts)
                        out = product(out, expand(part, when));
                    return out;
                }
                else if constexpr (std::is_same_v<T, loki::EffectCompositeWhen>)
                {
                    when.push_back(x->get_condition());
                    std::vector<Outcome> out = expand(x->get_effect(), when);
                    when.pop_back();
                    return out;
                }
                else if constexpr (std::is_same_v<T, loki::EffectCompositeProbabilistic>)
                {
                    loki::EffectDistribution branches = x->get_effect_distribution();
                    std::ranges::stable_sort(branches, {}, [](const auto& b) { return b.first; });
                    std::vector<Outcome> out;
                    std::map<std::vector<std::vector<const void*>>, usize> index;
                    formalism::Fraction mass;
                    for (const auto& [code, part] : branches)
                    {
                        const formalism::Fraction p = m_probability.at(static_cast<usize>(code));
                        mass = checked(formalism::add(mass, p));
                        check_numerics(part);
                        for (Outcome& o : expand(part, when))
                        {
                            o.probability = checked(formalism::multiply(p, o.probability));
                            merge(out, index, std::move(o));
                        }
                    }
                    merge(out, index, Outcome{checked(formalism::subtract({1, 1}, mass)), {}});
                    return out;
                }
                else if constexpr (std::is_same_v<T, loki::EffectCompositeForall>)
                    fail("a probabilistic effect inside forall has exponentially many outcomes; write one action per "
                            "object");
                else
                    fail(std::string(k_oneof));
            },
            e->get_effect());
    }
};

/// Copies a domain into the repositories of a DomainBuilder, lifting the conditions of the conditional effects that
/// need it (needs_lifting) into derived predicates.
class Lifter
{
public:
    Lifter(loki::DomainBuilder& b, std::unordered_set<std::string> names)
        : m_b(&b), r(b.get_repositories()), m_names(std::move(names))
    {
    }
    /// For a problem, which has no conditional effects: nothing is lifted.
    explicit Lifter(loki::Repositories& repositories) : r(repositories) {}

    loki::Type type(const loki::Type& t) { return r.get_or_create_type(t->get_name(), types(t->get_bases())); }
    loki::TypeList types(const loki::TypeList& ts)
    {
        loki::TypeList out;
        for (const auto& t : ts)
            out.push_back(type(t));
        return out;
    }
    loki::Object object(const loki::Object& o) { return r.get_or_create_object(o->get_name(), types(o->get_bases())); }
    loki::Variable var(const loki::Variable& v) { return r.get_or_create_variable(v->get_name()); }
    loki::Term term(const loki::Term& t)
    {
        if (const auto* o = std::get_if<loki::Object>(&t->get_object_or_variable()))
            return r.get_or_create_term(object(*o));
        return r.get_or_create_term(var(std::get<loki::Variable>(t->get_object_or_variable())));
    }
    loki::TermList terms(const loki::TermList& ts)
    {
        loki::TermList out;
        for (const auto& t : ts)
            out.push_back(term(t));
        return out;
    }
    loki::Parameter param(const loki::Parameter& p) { return r.get_or_create_parameter(var(p->get_variable()), types(p->get_bases())); }
    loki::ParameterList params(const loki::ParameterList& ps)
    {
        loki::ParameterList out;
        for (const auto& p : ps)
            out.push_back(param(p));
        return out;
    }
    loki::Predicate predicate(const loki::Predicate& p) { return r.get_or_create_predicate(p->get_name(), params(p->get_parameters())); }
    loki::Literal literal(const loki::Literal& l)
    {
        const auto& a = l->get_atom();
        return r.get_or_create_literal(l->get_polarity(), r.get_or_create_atom(predicate(a->get_predicate()), terms(a->get_terms())));
    }
    loki::FunctionSkeleton skeleton(const loki::FunctionSkeleton& f)
    {
        return r.get_or_create_function_skeleton(f->get_name(), params(f->get_parameters()), type(f->get_type()));
    }
    loki::Function function(const loki::Function& f) { return r.get_or_create_function(skeleton(f->get_function_skeleton()), terms(f->get_terms())); }

    loki::FunctionExpression expression(const loki::FunctionExpression& e)
    {
        return std::visit(
            [&](auto&& x) -> loki::FunctionExpression
            {
                using T = std::decay_t<decltype(x)>;
                if constexpr (std::is_same_v<T, loki::FunctionExpressionNumber>)
                    return r.get_or_create_function_expression(r.get_or_create_function_expression_number(x->get_number()));
                else if constexpr (std::is_same_v<T, loki::FunctionExpressionBinaryOperator>)
                {
                    const auto a = expression(x->get_left_function_expression());
                    const auto b = expression(x->get_right_function_expression());
                    return r.get_or_create_function_expression(r.get_or_create_function_expression_binary_operator(x->get_binary_operator(), a, b));
                }
                else if constexpr (std::is_same_v<T, loki::FunctionExpressionMultiOperator>)
                {
                    loki::FunctionExpressionList xs;
                    for (const auto& y : x->get_function_expressions())
                        xs.push_back(expression(y));
                    return r.get_or_create_function_expression(r.get_or_create_function_expression_multi_operator(x->get_multi_operator(), xs));
                }
                else if constexpr (std::is_same_v<T, loki::FunctionExpressionMinus>)
                    return r.get_or_create_function_expression(r.get_or_create_function_expression_minus(expression(x->get_function_expression())));
                else
                    return r.get_or_create_function_expression(r.get_or_create_function_expression_function(function(x->get_function())));
            },
            e->get_function_expression());
    }

    loki::Condition condition(const loki::Condition& c)
    {
        return std::visit(
            [&](auto&& x) -> loki::Condition
            {
                using T = std::decay_t<decltype(x)>;
                if constexpr (std::is_same_v<T, loki::ConditionLiteral>)
                    return r.get_or_create_condition(r.get_or_create_condition_literal(literal(x->get_literal())));
                else if constexpr (std::is_same_v<T, loki::ConditionAnd>)
                    return r.get_or_create_condition(r.get_or_create_condition_and(conditions(x->get_conditions())));
                else if constexpr (std::is_same_v<T, loki::ConditionOr>)
                    return r.get_or_create_condition(r.get_or_create_condition_or(conditions(x->get_conditions())));
                else if constexpr (std::is_same_v<T, loki::ConditionNot>)
                    return r.get_or_create_condition(r.get_or_create_condition_not(condition(x->get_condition())));
                else if constexpr (std::is_same_v<T, loki::ConditionImply>)
                {
                    const auto a = condition(x->get_left_condition());
                    const auto b = condition(x->get_right_condition());
                    return r.get_or_create_condition(r.get_or_create_condition_imply(a, b));
                }
                else if constexpr (std::is_same_v<T, loki::ConditionExists>)
                {
                    const auto ps = params(x->get_parameters());
                    return r.get_or_create_condition(r.get_or_create_condition_exists(ps, condition(x->get_condition())));
                }
                else if constexpr (std::is_same_v<T, loki::ConditionForall>)
                {
                    const auto ps = params(x->get_parameters());
                    return r.get_or_create_condition(r.get_or_create_condition_forall(ps, condition(x->get_condition())));
                }
                else
                {
                    const auto a = expression(x->get_left_function_expression());
                    const auto b = expression(x->get_right_function_expression());
                    return r.get_or_create_condition(r.get_or_create_condition_numeric_constraint(x->get_binary_comparator(), a, b));
                }
            },
            c->get_condition());
    }
    /// The disjuncts of a condition, each the list of its conjuncts: literals, comparisons and quantifiers.
    using Dnf = std::vector<loki::ConditionList>;

    Dnf distribute(const Signed& s)
    {
        if (const auto parts = operands(s, true))
        {
            Dnf out{{}};
            for (const Signed& part : *parts)
            {
                const Dnf next = distribute(part);
                if (out.size() * next.size() > (usize{1} << 16))
                    throw std::runtime_error("mymyr frontend: a condition has more than 65536 disjuncts");
                Dnf product;
                for (const auto& a : out)
                    for (const auto& b : next)
                    {
                        loki::ConditionList both = a;
                        for (const auto& c : b)
                            if (std::ranges::find(both, c) == both.end())
                                both.push_back(c);
                        product.push_back(std::move(both));
                    }
                out = std::move(product);
            }
            return out;
        }
        if (const auto parts = operands(s, false))
        {
            Dnf out;
            for (const Signed& part : *parts)
                for (auto& disjunct : distribute(part))
                    out.push_back(std::move(disjunct));
            return out;
        }
        const auto& [c, positive] = s;
        if (const auto q = quantified(s))
        {
            const auto& [body, existential] = *q;
            const auto* e = std::get_if<loki::ConditionExists>(&c->get_condition());
            const loki::ParameterList ps =
                params(e ? (*e)->get_parameters() : std::get<loki::ConditionForall>(c->get_condition())->get_parameters());
            const auto exists = [&](const loki::Condition& x)
            { return r.get_or_create_condition(r.get_or_create_condition_exists(ps, x)); };
            if (existential)
            {
                Dnf out;
                for (const auto& disjunct : distribute(body))
                    out.push_back({exists(formula(Dnf{disjunct}))});
                return out;
            }
            // not (exists x. D), with D the disjunctive normal form of the negated body
            const loki::Condition negated = formula(distribute(without_not(body.first, !body.second)));
            if (e)
                return {{negation(exists(negated))}};
            return {{r.get_or_create_condition(r.get_or_create_condition_forall(ps, negation(negated)))}};
        }
        const loki::Condition copy = condition(c);
        return {{positive ? copy : negation(copy)}};
    }

    loki::Condition negation(const loki::Condition& c)
    {
        return r.get_or_create_condition(r.get_or_create_condition_not(c));
    }

    loki::Condition formula(const Dnf& d)
    {
        loki::ConditionList parts;
        for (const auto& disjunct : d)
            parts.push_back(disjunct.size() == 1 ? disjunct[0]
                                                 : r.get_or_create_condition(r.get_or_create_condition_and(disjunct)));
        if (parts.size() == 1)
            return parts[0];
        return r.get_or_create_condition(r.get_or_create_condition_or(parts));
    }

    /// The condition as loki translates it correctly: distributed where it would lose a disjunction, else a copy.
    loki::Condition normalized(const loki::Condition& c)
    {
        return needs_distribution(c) ? formula(distribute(without_not(c, true))) : condition(c);
    }

    loki::ConditionList conditions(const loki::ConditionList& cs)
    {
        loki::ConditionList out;
        for (const auto& c : cs)
            out.push_back(condition(c));
        return out;
    }

    /// The effect, with the conditions that need lifting replaced by helper literals. `scope`: the parameters of the
    /// action and of the enclosing forall effects, innermost last.
    loki::Effect effect(const loki::Effect& e, loki::ParameterList& scope, size_t num_action_params)
    {
        return std::visit(
            [&](auto&& x) -> loki::Effect
            {
                using T = std::decay_t<decltype(x)>;
                if constexpr (std::is_same_v<T, loki::EffectLiteral>)
                    return r.get_or_create_effect(r.get_or_create_effect_literal(literal(x->get_literal())));
                else if constexpr (std::is_same_v<T, loki::EffectAnd> || std::is_same_v<T, loki::EffectCompositeOneof>)
                {
                    loki::EffectList parts;
                    for (const auto& part : x->get_effects())
                        parts.push_back(effect(part, scope, num_action_params));
                    if constexpr (std::is_same_v<T, loki::EffectAnd>)
                        return r.get_or_create_effect(r.get_or_create_effect_and(parts));
                    else
                        return r.get_or_create_effect(r.get_or_create_effect_composite_oneof(parts));
                }
                else if constexpr (std::is_same_v<T, loki::EffectNumeric>)
                {
                    const auto f = function(x->get_function());
                    return r.get_or_create_effect(r.get_or_create_effect_numeric(x->get_assign_operator(), f, expression(x->get_function_expression())));
                }
                else if constexpr (std::is_same_v<T, loki::EffectCompositeForall>)
                {
                    const auto ps = params(x->get_parameters());
                    const size_t n = scope.size();
                    scope.insert(scope.end(), x->get_parameters().begin(), x->get_parameters().end());
                    const auto inner = effect(x->get_effect(), scope, num_action_params);
                    scope.resize(n);
                    return r.get_or_create_effect(r.get_or_create_effect_composite_forall(ps, inner));
                }
                else if constexpr (std::is_same_v<T, loki::EffectCompositeWhen>)
                {
                    VarList effect_vars;
                    for (size_t i = num_action_params; i < scope.size(); ++i)
                        effect_vars.push_back(scope[i]->get_variable());
                    const bool lifted = (!effect_vars.empty()
                                         && has_unscoped_universal(x->get_condition(), true, effect_vars))
                                        || counts_once(x->get_condition(), x->get_effect());
                    const loki::Condition c = lifted ? lift(x->get_condition(), scope) : normalized(x->get_condition());
                    return r.get_or_create_effect(r.get_or_create_effect_composite_when(c, effect(x->get_effect(), scope, num_action_params)));
                }
                else
                {
                    loki::EffectDistribution parts;
                    for (const auto& [p, part] : x->get_effect_distribution())
                        parts.emplace_back(p, effect(part, scope, num_action_params));
                    return r.get_or_create_effect(r.get_or_create_effect_composite_probabilistic(parts));
                }
            },
            e->get_effect());
    }

    /// A helper predicate over the free variables of `c` (in the order of their first occurrence, typed as the
    /// parameter of `scope` that binds them, the innermost first) whose rule is `c`; returns its literal. It is named
    /// `axiom_<k>` like loki's helpers, unique among the domain's predicate names; the translation renames every helper.
    loki::Condition lift(const loki::Condition& c, const loki::ParameterList& scope)
    {
        loki::ParameterList ps;
        loki::TermList ts;
        for (const auto& v : free_vars(c))
        {
            auto it = std::find_if(scope.rbegin(), scope.rend(), [&](const loki::Parameter& p) { return p->get_variable() == v; });
            const loki::TypeList bases = it != scope.rend() ? types((*it)->get_bases()) : loki::TypeList{};
            ps.push_back(r.get_or_create_parameter(var(v), bases));
            ts.push_back(r.get_or_create_term(var(v)));
        }
        std::string name;
        do
            name = "axiom_" + std::to_string(m_next++);
        while (m_names.contains(name));
        m_names.insert(name);
        const auto pred = r.get_or_create_predicate(name, ps);
        const auto head = r.get_or_create_literal(true, r.get_or_create_atom(pred, ts));
        m_b->get_predicates().push_back(pred);
        const loki::Condition body = normalized(c);
        m_b->get_axioms().push_back(r.get_or_create_axiom(ps, head, body));
        return r.get_or_create_condition(r.get_or_create_condition_literal(head));
    }

    loki::Action action(const loki::Action& a)
    {
        const auto ps = params(a->get_parameters());
        std::optional<loki::Condition> c;
        if (a->get_condition())
            c = normalized(*a->get_condition());
        std::optional<loki::Effect> e;
        if (a->get_effect())
        {
            loki::ParameterList scope = a->get_parameters();
            e = effect(*a->get_effect(), scope, scope.size());
        }
        return r.get_or_create_action(a->get_name(), a->get_original_arity(), ps, c, e);
    }

    /// The effect of an outcome. Several increases (or decreases) of total-cost under the same conditions become one
    /// with their sum: equal effects would otherwise count once.
    loki::Effect outcome_effect(const std::vector<Item>& items, const loki::ParameterList& action_params)
    {
        std::vector<std::vector<loki::EffectNumeric>> sums;  // by first item
        std::vector<usize> sum_of(items.size(), ~usize{0});
        std::map<std::pair<std::vector<const void*>, int>, usize> sum_index;
        for (usize i = 0; i < items.size(); ++i)
        {
            const auto* n = std::get_if<loki::EffectNumeric>(&items[i].effect->get_effect());
            if (!n || (*n)->get_function()->get_function_skeleton()->get_name() != "total-cost" ||
                ((*n)->get_assign_operator() != loki::AssignOperatorEnum::INCREASE &&
                 (*n)->get_assign_operator() != loki::AssignOperatorEnum::DECREASE))
                continue;
            std::vector<const void*> conditions;
            for (const auto& c : items[i].when)
                conditions.push_back(&*c);
            const auto [it, fresh] = sum_index.try_emplace(
                {std::move(conditions), static_cast<int>((*n)->get_assign_operator())}, sums.size());
            if (fresh)
                sums.emplace_back();
            sums[it->second].push_back(*n);
            sum_of[i] = it->second;
        }
        std::vector<u8> written(sums.size(), 0);
        loki::EffectList parts;
        for (usize i = 0; i < items.size(); ++i)
        {
            const Item& item = items[i];
            const usize k = sum_of[i];
            loki::ParameterList scope = action_params;
            loki::Effect e = nullptr;
            if (k == ~usize{0} || sums[k].size() == 1)
                e = effect(item.effect, scope, scope.size());
            else
            {
                if (written[k]++)
                    continue;
                loki::FunctionExpressionList amounts;
                for (const auto& n : sums[k])
                    amounts.push_back(expression(n->get_function_expression()));
                const auto sum = r.get_or_create_function_expression(
                    r.get_or_create_function_expression_multi_operator(loki::MultiOperatorEnum::PLUS, amounts));
                const auto f = function(sums[k][0]->get_function());
                e = r.get_or_create_effect(r.get_or_create_effect_numeric(sums[k][0]->get_assign_operator(), f, sum));
            }
            for (auto c = item.when.rbegin(); c != item.when.rend(); ++c)
            {
                const loki::Condition copied = counts_once(*c, item.effect) ? lift(*c, action_params) : normalized(*c);
                e = r.get_or_create_effect(r.get_or_create_effect_composite_when(copied, e));
            }
            parts.push_back(e);
        }
        if (parts.size() == 1)
            return parts[0];
        return r.get_or_create_effect(r.get_or_create_effect_and(parts));
    }

    /// `a` under the name `name`, with the effect of one of its outcomes (none: its own effect).
    loki::Action outcome_action(const loki::Action& a, const std::string& name, const std::vector<Item>* items)
    {
        const auto ps = params(a->get_parameters());
        std::optional<loki::Condition> c;
        if (a->get_condition())
            c = normalized(*a->get_condition());
        std::optional<loki::Effect> e;
        if (items)
            e = outcome_effect(*items, a->get_parameters());
        else if (a->get_effect())
        {
            loki::ParameterList scope = a->get_parameters();
            e = effect(*a->get_effect(), scope, scope.size());
        }
        return r.get_or_create_action(name, a->get_original_arity(), ps, c, e);
    }

    loki::Axiom axiom(const loki::Axiom& x)
    {
        const auto ps = params(x->get_parameters());
        const auto head = literal(x->get_literal());
        return r.get_or_create_axiom(ps, head, normalized(x->get_condition()));
    }

private:
    loki::DomainBuilder* m_b = nullptr;
    loki::Repositories& r;
    std::unordered_set<std::string> m_names;  // predicate names in use
    size_t m_next = 0;                        // as loki's create_unique_axiom_name
};
}  // namespace

loki::Problem normalize_problem(const loki::Problem& parsed)
{
    // the goal's conjuncts are translated one by one, so that a disjunction in one cannot displace that of another
    std::vector<Signed> goal;
    if (parsed->get_goal_condition())
        conjuncts_of(without_not(*parsed->get_goal_condition(), true), goal);
    const bool in_goal = std::ranges::any_of(goal,
                                             [](const Signed& s)
                                             {
                                                 bool lost = false;
                                                 disjunctive(s, lost);
                                                 return lost;
                                             });
    if (!in_goal
        && std::ranges::none_of(parsed->get_axioms(),
                                [](const loki::Axiom& a) { return needs_distribution(a->get_condition()); }))
        return parsed;

    loki::ProblemBuilder b(parsed->get_domain());
    auto& r = b.get_repositories();
    Lifter copy(r);
    b.get_filepath() = parsed->get_filepath();
    b.get_name() = parsed->get_name();
    loki::RequirementEnumSet requirements = parsed->get_requirements()->get_requirements();
    b.get_requirements() = r.get_or_create_requirements(std::move(requirements));
    for (const auto& o : parsed->get_objects())
        b.get_objects().push_back(copy.object(o));
    for (const auto& p : parsed->get_predicates())
        b.get_predicates().push_back(copy.predicate(p));
    for (const auto& l : parsed->get_initial_literals())
        b.get_initial_literals().push_back(copy.literal(l));
    for (const auto& v : parsed->get_initial_function_values())
        b.get_initial_function_values().push_back(
            r.get_or_create_function_value(copy.function(v->get_function()), v->get_number()));
    if (const auto& goal_condition = parsed->get_goal_condition())
    {
        if (!in_goal)
            b.get_goal_condition() = copy.condition(*goal_condition);
        else
        {
            loki::ConditionList parts;
            for (const Signed& s : goal)
                parts.push_back(copy.formula(copy.distribute(s)));
            b.get_goal_condition() = r.get_or_create_condition(r.get_or_create_condition_and(parts));
        }
    }
    if (const auto& metric = parsed->get_optimization_metric())
        b.get_optimization_metric() = r.get_or_create_optimization_metric(
            (*metric)->get_optimization_metric(), copy.expression((*metric)->get_function_expression()));
    for (const auto& a : parsed->get_axioms())
        b.get_axioms().push_back(copy.axiom(a));
    return b.get_result(parsed->get_index());
}

NormalizedDomain translate_loki_domain(const loki::Domain& parsed,
                                       const std::vector<formalism::Fraction>* probability,
                                       const std::function<void(const std::string&, const std::string&)>& error)
{
    const bool rewriting =
        std::ranges::any_of(parsed->get_actions(),
                            [](const loki::Action& a)
                            {
                                VarList effect_vars;
                                return (a->get_condition() && needs_distribution(*a->get_condition()))
                                       || (a->get_effect()
                                           && (needs_lifting(*a->get_effect(), effect_vars)
                                               || needs_distribution(*a->get_effect())));
                            })
        || std::ranges::any_of(parsed->get_axioms(),
                               [](const loki::Axiom& a) { return needs_distribution(a->get_condition()); });
    const bool choices = probability != nullptr;
    if (!rewriting && !choices)
        return {loki::translate(parsed), {}};

    // the domain in a builder's repositories: the parsed one's in their order (each list is sorted by index), then the
    // helper predicates and their rules in the order of the effects
    loki::DomainBuilder b;
    std::unordered_set<std::string> names;
    for (const auto& p : parsed->get_predicates())
        names.insert(p->get_name());
    Lifter copy(b, std::move(names));
    auto& r = b.get_repositories();
    b.get_name() = parsed->get_name();
    b.get_filepath() = parsed->get_filepath();
    loki::RequirementEnumSet requirements = parsed->get_requirements()->get_requirements();
    requirements.insert(loki::RequirementEnum::DERIVED_PREDICATES);
    b.get_requirements() = r.get_or_create_requirements(std::move(requirements));
    for (const auto& t : parsed->get_types())
        b.get_types().push_back(copy.type(t));
    for (const auto& o : parsed->get_constants())
        b.get_constants().push_back(copy.object(o));
    for (const auto& p : parsed->get_predicates())
        b.get_predicates().push_back(copy.predicate(p));
    for (const auto& f : parsed->get_function_skeletons())
        b.get_function_skeletons().push_back(copy.skeleton(f));
    for (const auto& l : parsed->get_static_initial_literals())
        b.get_static_initial_literals().push_back(copy.literal(l));
    for (const auto& x : parsed->get_axioms())
        b.get_axioms().push_back(copy.axiom(x));
    std::vector<std::vector<formalism::Fraction>> outcome_probability;
    if (!choices)
        for (const auto& a : parsed->get_actions())
            b.get_actions().push_back(copy.action(a));
    else
    {
        std::unordered_set<std::string> changed;
        for (const auto& a : parsed->get_actions())
            if (a->get_effect())
                effect_targets(*a->get_effect(), changed);
        // one action per outcome, named "<name>@<action>.<outcome>" for order_outcomes; '@' occurs in no PDDL name
        for (const auto& a : parsed->get_actions())
        {
            const usize i = outcome_probability.size();
            const ActionError fail = [&](const std::string& message) { error(message, a->get_name()); std::abort(); };
            std::vector<Outcome> outcomes{Outcome{}};
            const bool chosen = a->get_effect() && has_choice(*a->get_effect());
            if (chosen)
                outcomes = Multiplier(*probability, changed, fail).outcomes(*a->get_effect());
            if (outcomes.size() > formalism::k_max_outcomes)
                fail(std::to_string(outcomes.size()) + " outcomes; at most " + std::to_string(formalism::k_max_outcomes) +
                     " per action are supported");
            auto& p = outcome_probability.emplace_back();
            for (usize j = 0; j < outcomes.size(); ++j)
            {
                p.push_back(outcomes[j].probability);
                b.get_actions().push_back(copy.outcome_action(
                    a, a->get_name() + "@" + std::to_string(i) + "." + std::to_string(j),
                    chosen ? &outcomes[j].items : nullptr));
            }
        }
    }
    const loki::Domain lifted = b.get_result();
    return {loki::DomainTranslationResult(parsed, loki::translate(lifted).get_translated_domain()),
            std::move(outcome_probability)};
}
}  // namespace mymyr::frontend::detail
