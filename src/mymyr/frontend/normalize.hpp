#pragma once
// Conditions of the ADL fragment in mymyr's conjunctive form.
//
// loki's translation (loki::translate) compiles every condition into conjunctions of literals and numeric constraints
// plus derived predicates, the recipe of Fast Downward's translator:
//   - negation normal form (`imply` and `not` over compounds are pushed down to literals and comparisons; a negated
//     comparison is the complementary one);
//   - each universal quantifier (forall), also one that negation normal form makes of `not exists`, becomes the
//     negated literal of a derived helper predicate (formalism::HelperKind) over the quantifier's free variables,
//     whose rule is the existential quantification of the negated body (so a comparison with an undefined side, false
//     under negation as well, does not falsify a universal quantifier);
//   - disjunctions are distributed to the top and split: an action or a derived predicate rule into one copy per
//     disjunct, a conditional effect into one effect per disjunct; a goal part that is not a literal becomes a nullary
//     derived helper predicate first;
//   - existential quantifiers move into the parameters of their action or rule (and turn a conditional effect into a
//     `forall` effect).
// The axioms are stratified by the compiled rules (task/compile.cpp), helpers included: a helper of a universal
// quantifier over a derived predicate lies in a stratum above it. A derived predicate whose rule depends on itself
// through a universal quantifier depends on itself through negation after the compilation and is refused as not
// stratifiable.
//
// These parts complete it:
//   - translate_loki_domain (here): loki keeps no scope for the variables of `forall` effects, so it cannot compile a
//     universal quantifier over such a variable inside an effect condition. The condition of such a conditional
//     effect becomes a derived helper predicate over its free variables first, whose rule loki compiles like any
//     other rule body;
//   - conjuncts (translate.cpp): loki's problem translation adds the type literals of a generated derived
//     predicate's parameters in its last pass, as a conjunction around the rule body, so a body that is a conjunction
//     arrives nested; mymyr reads nested conjunctions flattened;
//   - effect_conjuncts (translate.cpp): loki merges the conditions of nested conditional effects after it moved the
//     existential quantifiers out of them, so an existential condition can arrive inside the conjunction of a
//     conditional effect; its variables become parameters of the conditional effect.
//   - probabilistic effects (probabilistic.hpp): the choices of an action are multiplied out into one action per
//     outcome, each with the action's precondition, before loki::translate. A conditional effect around a choice holds
//     for each of its outcomes, and equal outcomes are merged.
//   - conditions with two disjunctions in one conjunction (here): loki's disjunctive normal form loses one of them, so
//     such a condition is distributed before loki::translate, in preconditions, effect conditions, rules and goals;
//   - numeric effects that add up (here): a conditional effect whose condition has disjunctions or existential
//     quantifiers would fire once per disjunct or witness, so its condition becomes a derived predicate.
// A domain or problem that none of these concerns goes to loki as parsed.

#include "mymyr/formalism/fraction.hpp"

#include <loki/details/pddl/domain.hpp>
#include <loki/details/pddl/translator.hpp>

#include <functional>
#include <string>
#include <vector>

namespace mymyr::frontend::detail
{
/// Reports what is wrong with an action; does not return.
using ActionError = std::function<void(const std::string&)>;

struct NormalizedDomain
{
    loki::DomainTranslationResult translation;
    /// With choices, per action of the parsed domain the probabilities of its outcomes; empty without.
    std::vector<std::vector<formalism::Fraction>> probability;
};

/// `parsed`, or a copy of it with its goal and rules distributed where loki::translate would lose a disjunction.
[[nodiscard]] loki::Problem normalize_problem(const loki::Problem& parsed);

/// loki::translate(domain), after lifting the effect conditions loki cannot scope into derived predicates and, with
/// `probability` (the values of the probability codes), multiplying the choices out (see above). The result's
/// original domain is `parsed`, so problems parsed against it translate with it. `error(message, action)` reports a
/// refused construct and does not return.
NormalizedDomain translate_loki_domain(const loki::Domain& parsed, const std::vector<formalism::Fraction>* probability,
                                       const std::function<void(const std::string&, const std::string&)>& error);
}  // namespace mymyr::frontend::detail
