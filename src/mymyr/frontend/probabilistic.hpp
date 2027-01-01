#pragma once
// PPDDL's probabilistic effects and rewards in the front end.
//
// loki reads probabilistic effects under another spelling, takes probabilities as doubles and merges equal effects, so
// mymyr reads them in three steps:
//   - a pass over the text (prepare_domain, prepare_problem) writes the keyword as loki reads it, replaces every
//     probability by a code, its occurrence number in the text, whose exact value is kept, and supplies the
//     requirement loki asks for. It inserts no line breaks, so the lines of later errors are the file's;
//   - translate_loki_domain (normalize.hpp) multiplies the choices of each action out into one action per outcome,
//     before loki::translate, which would split a conditional effect and draw one choice twice;
//   - order_outcomes makes the translated schemas those of TaskData::outcomes: actions first.
// A text without probabilistic effects and rewards passes unchanged.

#include "mymyr/formalism/fraction.hpp"
#include "mymyr/formalism/task_data.hpp"

#include <string>
#include <vector>

namespace mymyr::frontend::detail
{
/// What the text pass found in a domain.
struct Choices
{
    bool probabilistic = false;      // some effect has a (probabilistic ...)
    bool rewards = false;            // PPDDL's rewards may occur in its problems
    bool added_requirement = false;  // :non-deterministic, for loki
    std::vector<formalism::Fraction> probability;  // of each code; index 0 unused
};

/// The domain's PDDL as loki gets it. `ignore_rewards` drops PPDDL's rewards; without it they are refused. Throws
/// PddlError for a probability that is no number, is negative or exceeds 1, and for a choice whose probabilities sum
/// above 1.
[[nodiscard]] std::string prepare_domain(std::string text, const std::string& path, bool ignore_rewards, Choices& found);

/// The problem's PDDL as loki gets it (the rewards of a problem of a PPDDL domain). Throws PddlError for a
/// probabilistic initial state.
[[nodiscard]] std::string prepare_problem(std::string text, const std::string& path, bool ignore_rewards,
                                          const Choices& domain);

/// Reorders the schemas of a translated domain whose actions are named "<name>@<action>.<outcome>" (what
/// translate_loki_domain makes of a domain with choices; `probability[action][outcome]`), gives them their names
/// ("<name>", "<name>@<outcome>") and sets TaskData::outcomes.
void order_outcomes(formalism::TaskData& t, const std::vector<std::vector<formalism::Fraction>>& probability);
}  // namespace mymyr::frontend::detail
