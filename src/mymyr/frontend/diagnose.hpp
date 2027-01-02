#pragma once
// The front end's errors (frontend/domain.hpp, PddlError): what went wrong while loki or mymyr read a PDDL text, as
// one line that names the file, the line, the action and the construct.

#include "mymyr/core/types.hpp"
#include "mymyr/frontend/domain.hpp"

#include <exception>
#include <string>
#include <string_view>
#include <vector>

namespace mymyr::frontend::detail
{
/// "(", ")" or a word, at byte offset `pos`.
struct Token
{
    std::string_view text;
    size_t pos;
};
/// The tokens of a PDDL text. Comments (from ';' to the end of the line) are skipped.
[[nodiscard]] std::vector<Token> tokenize(std::string_view text);

/// A word, or a parenthesized list of nodes, at byte offset `pos`.
struct Node
{
    std::string_view word;  // empty for a list
    size_t pos = 0;
    size_t end = 0;  // behind the word or the closing parenthesis; npos for a list that is not closed
    std::vector<Node> list;
    [[nodiscard]] std::string_view head() const { return list.empty() ? std::string_view{} : list.front().word; }
};
/// The nodes of the tokens from `i` up to the closing parenthesis of the list they are in.
[[nodiscard]] std::vector<Node> nodes(const std::vector<Token>& tk, size_t& i, u32 depth);

inline constexpr std::string_view k_oneof =
    "non-deterministic effects are not supported (oneof has no probabilities; write (probabilistic p1 e1 ...) with "
    "explicit numbers)";

/// The PddlError for an exception `e` thrown while reading `text` (the PDDL of the file `path`, as loki got it).
/// loki's messages are rewritten to name the construct, and a parse error is explained by the first construct of the
/// text that mymyr does not support, if there is one. For a problem, `domain` is its domain's PDDL: loki fails
/// without a usable message on a goal atom with an argument of a wrong type, and the atom is found in the two texts.
/// `choices`: the domain has probabilistic effects, for which the text pass declares :non-deterministic.
[[nodiscard]] PddlError diagnose(const std::exception& e, std::string_view text, const std::string& path,
                                 std::string_view domain = {}, bool choices = false);

/// Throws PddlError if a derived predicate of the domain `text` has other arguments in its head than its declaration
/// has (loki's parser crashes on a head with another number), or a variable in its body that neither the head nor a
/// quantifier declares.
void reject_inconsistent_derived(std::string_view text, const std::string& path);

/// Throws PddlError if `text` has a construct that loki parses but drops, so that mymyr would silently ignore it:
/// a `(:constraints ...)` section. Linear in the text (a substring search).
void reject_dropped_constructs(std::string_view text, const std::string& path);

/// 1-based line of byte offset `pos` of `text`.
[[nodiscard]] u32 line_of(std::string_view text, size_t pos);

/// The name of the action whose definition contains byte offset `pos` of `text`; empty if none does.
[[nodiscard]] std::string action_at(std::string_view text, size_t pos);

/// The byte offset of "(:action <name>" in `text`, however it is spaced; npos without that action.
[[nodiscard]] size_t action_position(std::string_view text, std::string_view name);
}  // namespace mymyr::frontend::detail
