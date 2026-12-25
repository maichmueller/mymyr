#pragma once

// What a source of facts can hold, decided from its declaration: containment and disjointness of the conjunctions of
// masks that relations, node sets and targets are over. The builder of a definition (spec.cpp) refuses what holds in no
// domain, the binder (schema.cpp) decides the rest for the predicates of one. Not part of the interface.

#include "mymyr/encoding/schema.hpp"
#include "mymyr/encoding/spec.hpp"

#include <compare>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace mymyr::encoding::detail
{
/// One mask over the ground atoms: a state (of the call, the previous one, a state-words input, of a row or after an
/// action) or the literals of a sign at a goal level or in the signed masks of an input.
struct MaskId
{
    TermSource source = TermSource::State;
    u32 level = 0;     // Goal
    std::string name;  // Words: the input; Masks, States: `<input>.<column>`, with `[<input>.<reference>]` behind it
                       // for the state of the row that a reference column names; After: `actions.after`
    i32 sign = 0;      // Goal, Masks

    [[nodiscard]] bool literal() const noexcept { return source == TermSource::Goal || source == TermSource::Masks; }
    [[nodiscard]] friend auto operator<=>(const MaskId&, const MaskId&) = default;
};

struct MaskTerm
{
    MaskId mask;
    bool holds = true;  // the item is in the mask, or it is not

    [[nodiscard]] friend auto operator<=>(const MaskTerm&, const MaskTerm&) = default;
};

/// What the rules of a predicate family tell apart.
struct PredicateClass
{
    PredicateKind kind = PredicateKind::Fluent;
    bool equality = false, compiled = false, type = false;
};

/// A conjunction of masks over a predicate, or over each member of a family.
struct Conjunction
{
    std::string predicate;                  // empty for a family's
    std::optional<PredicateFilter> filter;  // a family's
    std::optional<PredicateKind> kind;      // the declared kind of the predicate, if any
    std::optional<PredicateClass> known;    // the predicate of a domain
    i32 sign = 0;                           // of literals
    std::string rows;                       // the input whose rows the facts are of, k_action_rows for those of the
                                            // successor states, empty for facts of a graph
    u32 from = 0;                           // the first retained rows without facts
    std::vector<MaskTerm> terms;            // sorted, each mask once
};

/// Conjunction::rows of facts per action of the call: not the name of an input.
inline constexpr std::string_view k_action_rows = "the actions";

/// What an item of a facts source is: the literal of its lowest literal term (goal, subgoal levels, then the signed
/// masks of an input), or the atom.
struct Home
{
    std::optional<MaskId> literal;
    std::string rows;

    [[nodiscard]] friend bool operator==(const Home&, const Home&) = default;
};

enum class Verdict : u8
{
    No,        // in no domain
    Depends,   // on what the predicate is in the domain
    Yes,
};

[[nodiscard]] bool passes(const PredicateFilter& filter, const PredicateClass& c) noexcept;
/// Whether the predicate `name` is one of the types every domain has.
[[nodiscard]] bool is_top_type(std::string_view name) noexcept;
[[nodiscard]] PredicateClass class_of(const DomainSignature::Predicate& predicate);

[[nodiscard]] Home home_of(const Conjunction& x);
/// Whether no atom can satisfy the conjunction: a mask is wanted and refused. The atoms of a static predicate have the
/// same truth in every state.
[[nodiscard]] bool contradictory(const Conjunction& x, const PredicateClass& c);
/// Whether every item of `x`, taken as `home`, is an item of one of `parts` with that home.
[[nodiscard]] Verdict inside(const Conjunction& x, const Home& home, std::span<const Conjunction> parts);
/// The homes under which the items of `x` can be named: each literal it wants, and the atom.
[[nodiscard]] std::vector<Home> homes_of(const Conjunction& x);
/// How the items of `x` are named in a node set over `parts`.
struct Naming
{
    Verdict verdict = Verdict::No;  // whether every item has a node; a family's: Yes or No
    bool twice = false;             // an item has two nodes, in every domain that names them
    std::vector<Home> homes;        // what the items are there, for some predicate; two at least if `twice`
};
[[nodiscard]] Naming naming(const Conjunction& x, std::span<const Conjunction> parts);
/// Whether an item can be in both conjunctions (they have one home).
[[nodiscard]] Verdict overlap(const Conjunction& a, const Conjunction& b);
/// Whether an atom can satisfy both conjunctions.
[[nodiscard]] Verdict shared(const Conjunction& a, const Conjunction& b);
/// The plain name of what the items are: `at`, `[+]at[g]`, `[-]at` for the literals of an input.
[[nodiscard]] std::string home_name(const Home& home, std::string_view predicate);
/// The name of a home among others: with the rows it is of.
[[nodiscard]] std::string home_text(const Home& home, std::string_view predicate);
/// The facts `x` of the rows of an input as facts of the rows of `to`, in the row that the reference column `column`
/// ("<input>.<column>") names: the states that x reads by the column are the states of those rows.
[[nodiscard]] Conjunction in_named_row(Conjunction x, std::string_view column, std::string_view to);

/// The conjunctions of the nodes, or with `targets` of the targets, that a preset gives the literals of its goal or of
/// its subgoal levels.
[[nodiscard]] std::vector<Conjunction> preset_literals(const FlatOptions& options, NodeKind kind, bool targets);
/// The predicates with goal relations of a preset, or of a definition without one.
[[nodiscard]] PredicateFilter goal_filter(const std::optional<FlatOptions>& preset);
}
