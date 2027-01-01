#pragma once
// PDDL front end: loki parses and normalizes, then a translation layer produces a complete `formalism::TaskData`.
//
//   auto domain = mymyr::frontend::Domain::from_file("domain.pddl");   // parse + normalize once
//   std::shared_ptr<const formalism::TaskData> t = domain->instantiate_file("p01.pddl");  // per problem; thread-safe
//
// Order. Every id and every list order in the TaskData is deterministic: objects (constants first, then problem
// objects in declaration order), predicates (static, fluent, derived by kind, then problem-derived), functions
// (static, fluent, auxiliary), schemas, axioms, and the order of literals, conditional effects, initial atoms and goal
// literals follow the creation order of the entities in the translation (see translate.hpp). Where loki's own output
// depends on heap addresses or on the standard library, the translation makes it deterministic:
//   - loki visits a type hierarchy through an std::unordered_set of type pointers (`collect_types_from_hierarchy`),
//     so in typed domains the order of the type predicates, of the type literals of one object in the initial state
//     and of the type literals of one parameter in a condition would depend on heap addresses. Each such group is in
//     hierarchy order instead, a function of the type names and the hierarchy alone (translate.hpp,
//     hierarchy_ranks). The types themselves are numbered in that name order (`object`, `number`, then
//     alphabetical), because loki lists them in the iteration order of a hash table of type names, which differs
//     between standard libraries;
//   - loki's ToEffectNormalForm sums the numeric effects per (operator, function) in an unordered_map keyed by
//     pointers; each run of such effects is ordered by (function name, arguments, operator);
//   - the arguments of the helper predicates that loki generates for universal quantifiers (formalism::HelperKind)
//     are the free variables in the iteration order of an unordered_set of variable pointers; they are sorted by
//     variable name (DomainOptions::generated_argument_order overrides the order), and the type literals of those axioms'
//     parameters are ordered by parameter;
//   - conditional effects of one schema are grouped in an std::unordered_map keyed by a condition *pointer*; with
//     at most two groups it iterates in reverse insertion order (libstdc++ and libc++ alike; kept), with three or
//     more two conditions whose addresses share a bucket change that order, so it depends on heap addresses (reverse
//     insertion order is kept);
//   - parameters that normalization appends to a schema (moved existentials) are sorted by pointer value; they are
//     sorted by creation order here, which is what the allocator produces in practice;
//   - loki's normalization passes create the parts of an action, axiom, condition or effect inside the argument list
//     of one call (e.g. `get_or_create_action(..., translate(condition), translate(effect))`), and C++ leaves the
//     evaluation order of function arguments unspecified: GCC evaluates them right to left (the effect is translated
//     before the condition), Clang left to right. loki sorts every conjunction, disjunction and action list by
//     creation index, so where a normalized part is shared between contexts (a negated literal of a precondition
//     that recurs in a `when` condition, the branches of an `or`), the order of the literals of a condition and of
//     the schemas that one `or` splits into depends on the compiler that built loki. The orders are taken from loki
//     as they are. The standard library does not affect them: loki's std::unordered_set de-duplications are always
//     followed by such a sort.
// Conditions list each nullary literal twice (once as a lifted literal, once as a "nullary ground literal");
// consumers may dedupe.
//
// Thread safety. A Domain is immutable after construction and may be shared; `instantiate_*` may be called
// concurrently from any number of threads. loki keeps no global state, but `loki::Parser::parse_problem` mutates
// the parser (error handler, problem counter), so problem *parsing* is serialized by a per-Domain mutex. The fast
// path (`InstantiateOptions::fast_init`, the default) hands loki only the problem without its `:init` section, so the
// lock is held for well under a millisecond on typical problems; `:init` itself is read without the lock. With
// `fast_init = false` the whole problem goes through loki and the lock covers loki's parse of the full problem
// (loki's normalization and the translation run unlocked).
//
// Errors. Every PDDL input mymyr cannot read raises PddlError, which names the file, the line (when known), the action
// the error is in (when it is in one) and what is wrong: a syntax error, an undefined or mismatched name, a wrong
// number of arguments, or a construct mymyr does not support (durative actions, processes and events, preferences,
// trajectory constraints, object fluents, timed initial literals, non-deterministic effects (oneof), PPDDL's rewards
// unless DomainOptions::rewards drops them, an unknown requirement flag). A file that cannot be opened raises
// std::filesystem::filesystem_error.
//
// Probabilistic effects (PPDDL's `probabilistic`) are multiplied out into one schema per outcome, actions first, with
// the table TaskData::outcomes. Probabilities are exact fractions (0.9, 9/10, 1e-1); the mass missing to 1 is the
// outcome that changes nothing; several and nested choices and choices inside `when` are supported, `when` and `forall`
// inside a choice too. Refused: a choice inside `forall`, more than 256 outcomes of an action, numeric effects inside a
// choice other than total-cost amounts that depend on no fluent, and probabilistic initial states.
//
// Text preprocessing. Files and strings alike are read with their comments stripped and lower-cased, so names are
// compared without regard to case.

#include "mymyr/core/types.hpp"
#include "mymyr/formalism/task_data.hpp"

#include <filesystem>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace mymyr::frontend
{
using TaskPtr = std::shared_ptr<const formalism::TaskData>;

struct ProblemSpec;  // mymyr/frontend/problem.hpp

/// PDDL that mymyr cannot read (see "Errors" above). what() is one line: "<path>:<line>: <message> (in action
/// <name>)", with the parts that are known.
class PddlError : public std::invalid_argument
{
public:
    explicit PddlError(std::string message, std::string path = {}, u32 line = 0, std::string action = {});

    /// What is wrong, without the location.
    [[nodiscard]] const std::string& message() const noexcept { return m_message; }
    /// The file; empty for text given as a string.
    [[nodiscard]] const std::string& path() const noexcept { return m_path; }
    /// 1-based line in the file; 0 when unknown.
    [[nodiscard]] u32 line() const noexcept { return m_line; }
    /// The action the error is in; empty when it is in none or unknown.
    [[nodiscard]] const std::string& action() const noexcept { return m_action; }

private:
    std::string m_message, m_path;
    u32 m_line = 0;
    std::string m_action;
};

/// What to do with PPDDL's rewards: (reward), (:goal-reward f), (:metric maximize (reward)) and the requirements
/// :rewards and :mdp.
enum class Rewards : u8
{
    Refuse,  // PddlError
    Ignore,  // drop them
};

struct DomainOptions
{
    /// Argument order of the helper predicates that normalization generates for universal quantifiers
    /// ("@domain-<k>", "@problem-<k>"; formalism::HelperKind), as variable names (with or without '?'), by predicate
    /// name. The default sorts their arguments by variable name;
    /// naming an order here overrides it for the predicate. Predicates not listed keep the default.
    std::map<std::string, std::vector<std::string>> generated_argument_order {};
    /// PPDDL's rewards, of the domain and of its problems. mymyr's environments set their own reward.
    Rewards rewards = Rewards::Refuse;
};

struct InstantiateOptions
{
    /// One-pass `:objects`/`:init` path: loki normalizes the problem without its `:init`; the initial atoms and
    /// function values are read straight into the TaskData, merged with loki's type and equality atoms in loki's
    /// order. Produces exactly the TaskData of the full loki path (guarded by golden tests).
    bool fast_init = true;
    /// Collapse the action parameters that nothing but their type mentions (formalism::collapse_unused_parameters):
    /// the schemas lose them, each of their actions stands for the actions with any object of the type, and it is
    /// written with the first object of the type. Off: every such parameter is bound to every object of its type, so
    /// an expansion lists one transition per combination.
    bool collapse_unused_parameters = true;
};

class Domain
{
public:
    static std::shared_ptr<const Domain> from_file(const std::filesystem::path& path, const DomainOptions& options = {});
    /// `path` is used for error messages only.
    static std::shared_ptr<const Domain> from_string(std::string_view text, const std::filesystem::path& path = "",
                                                     const DomainOptions& options = {});

    /// Instantiates a problem of this domain. Thread-safe. Throws PddlError on input mymyr cannot read.
    [[nodiscard]] TaskPtr instantiate_file(const std::filesystem::path& problem_path, const InstantiateOptions& options = {}) const;
    [[nodiscard]] TaskPtr instantiate_string(std::string_view text, const std::filesystem::path& path = "",
                                             const InstantiateOptions& options = {}) const;
    /// Instantiates a problem given by values: instantiate_string(problem_text(*this, spec)). Thread-safe. Throws
    /// std::invalid_argument for a spec that problem_text refuses, PddlError for what only reading the text shows.
    [[nodiscard]] TaskPtr instantiate(const ProblemSpec& spec, const InstantiateOptions& options = {}) const;

    /// Whether the domain's PDDL declares a predicate of this (lower-case) name. The type predicates that
    /// normalization adds are not declared.
    [[nodiscard]] bool declares_predicate(std::string_view name) const;

    /// The normalized domain alone (problem sections empty): types, constants, predicates, functions, schemas,
    /// domain axioms.
    [[nodiscard]] const formalism::TaskData& domain_data() const;
    [[nodiscard]] const std::string& name() const;
    [[nodiscard]] const std::filesystem::path& path() const;
    /// The options the domain was read with.
    [[nodiscard]] const DomainOptions& options() const;

    ~Domain();
    Domain(const Domain&) = delete;
    Domain& operator=(const Domain&) = delete;

    struct Impl;

private:
    explicit Domain(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> m_impl;
};

/// Convenience: parse the domain and instantiate one problem.
[[nodiscard]] TaskPtr load_task(const std::filesystem::path& domain_path, const std::filesystem::path& problem_path,
                                const InstantiateOptions& options = {});
}  // namespace mymyr::frontend
