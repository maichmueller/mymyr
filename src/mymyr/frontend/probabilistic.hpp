#pragma once
// PPDDL's probabilistic effects and rewards in the front end.
//
// loki reads probabilistic effects under another spelling, takes probabilities as doubles and merges equal effects, so
// mymyr reads them in three steps:
//   - a pass over the text (prepare_domain, prepare_problem) writes the keyword as loki reads it, replaces every
//     probability by a code, its occurrence number in the text, whose exact value is kept, and supplies the
//     requirement loki asks for. It completes a PPDDL domain the way a published file needs: the sections in the order
//     loki reads them, `:parameters ()` for an action without, the declaration of `(total-cost)` and a missing last
//     parenthesis. Only moving the sections changes the lines of the text; Choices::lines maps them back, and
//     declare_requirement adds, for the requirements that loki later finds undeclared, what the construct names;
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
    bool lenient = false;            // the domain has a choice or declares :probabilistic-effects: the pass completes it
    bool rewards = false;            // PPDDL's rewards may occur in its problems
    std::vector<std::string> declared;  // the requirements the pass added to the text (":non-deterministic", ...)
    std::vector<u32> lines;  // for each line of the prepared text, the line of the file it came from; empty: the same
    std::vector<formalism::Fraction> probability;  // of each code; index 0 unused
};

/// The PDDL of a `kind` ("domain" or "problem") with the requirement `flag` declared.
[[nodiscard]] std::string declare_requirement(std::string text, std::string_view flag, std::string_view kind);

/// The requirement to declare for loki's complaint `what` about an undeclared one, if it is one that the text pass
/// declares for a domain with probabilistic effects (`text` is what loki read); else empty.
[[nodiscard]] std::string requirement_to_declare(std::string_view what, std::string_view text);

/// The line of the file that line `line` of the prepared text is from.
[[nodiscard]] u32 original_line(const Choices& found, u32 line);

/// The domain's PDDL as loki gets it. `ignore_rewards` drops PPDDL's rewards; without it they are refused. Throws
/// PddlError for a probability that is no number, is negative or exceeds 1, and for a choice whose probabilities sum
/// above 1.
[[nodiscard]] std::string prepare_domain(std::string text, const std::string& path, bool ignore_rewards, Choices& found);

/// The problem of `text`, which may be a domain and then its problem if `lenient` (a domain that prepare_domain
/// completes): the domain is blanked, so that the lines stay. A text that starts with a domain and is not such a file
/// is refused with a PddlError.
[[nodiscard]] std::string problem_part(std::string text, const std::string& path, bool lenient);

/// The problem's PDDL as loki gets it (the rewards of a problem of a PPDDL domain). Throws PddlError for a
/// probabilistic initial state.
[[nodiscard]] std::string prepare_problem(std::string text, const std::string& path, bool ignore_rewards,
                                          const Choices& domain);

/// Reorders the schemas of a translated domain whose actions are named "<name>@<action>.<outcome>" (what
/// translate_loki_domain makes of a domain with choices; `probability[action][outcome]`), gives them their names
/// ("<name>", "<name>@<outcome>") and sets TaskData::outcomes.
void order_outcomes(formalism::TaskData& t, const std::vector<std::vector<formalism::Fraction>>& probability);
}  // namespace mymyr::frontend::detail
