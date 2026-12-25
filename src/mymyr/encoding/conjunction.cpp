#include "conjunction.hpp"

#include <algorithm>
#include <array>
#include <stdexcept>

namespace mymyr::encoding::detail
{
namespace
{
/// The classes a predicate of a domain can have. The types and the equality are static, the helpers derived.
constexpr std::array<PredicateClass, 6> k_classes = {
    PredicateClass{PredicateKind::Fluent, false, false, false}, PredicateClass{PredicateKind::Derived, false, false, false},
    PredicateClass{PredicateKind::Derived, false, true, false}, PredicateClass{PredicateKind::Static, false, false, false},
    PredicateClass{PredicateKind::Static, true, false, false},  PredicateClass{PredicateKind::Static, false, false, true}};

std::vector<PredicateClass> classes(const Conjunction& x)
{
    if (x.known)
        return {*x.known};
    std::vector<PredicateClass> out;
    for (const PredicateClass& c : k_classes)
        if (x.filter ? passes(*x.filter, c)
                     : (!x.kind || *x.kind == c.kind) && c.equality == (x.predicate == "=") &&
                           c.type == is_top_type(x.predicate))
            out.push_back(c);
    return out;
}

/// The masks of the conjunctions as variables: for a static predicate the states are one.
MaskId variable(const MaskId& mask, const PredicateClass& c)
{
    return !mask.literal() && c.kind == PredicateKind::Static ? MaskId{} : mask;
}

bool holds(const Conjunction& x, const PredicateClass& c, const std::vector<MaskId>& variables, u32 truth)
{
    return std::ranges::all_of(x.terms, [&](const MaskTerm& t)
                               {
                                   const auto at = std::ranges::find(variables, variable(t.mask, c));
                                   return (((truth >> (at - variables.begin())) & 1u) != 0) == t.holds;
                               });
}

/// Calls f(truth) for every truth of the masks of the conjunctions until it returns true; returns whether it did.
template<class F>
bool some_truth(const PredicateClass& c, std::initializer_list<std::span<const Conjunction>> of,
                std::vector<MaskId>& variables, F&& f)
{
    for (const std::span<const Conjunction> xs : of)
        for (const Conjunction& x : xs)
            for (const MaskTerm& t : x.terms)
                if (const MaskId v = variable(t.mask, c); std::ranges::find(variables, v) == variables.end())
                    variables.push_back(v);
    if (variables.size() > 20)
        throw std::invalid_argument("mymyr: encoding: a node set has sources over more than 20 masks of one predicate");
    for (u32 truth = 0; truth < (1u << variables.size()); ++truth)
        if (f(truth))
            return true;
    return false;
}

/// Whether the facts of `x` can be of a predicate of class `c`, and for a named one of the same as `other`'s.
bool covers(const Conjunction& x, const Conjunction& other, const PredicateClass& c)
{
    if (x.filter)
        return passes(*x.filter, c);
    if (!x.predicate.empty() && !other.predicate.empty())
        return x.predicate == other.predicate;
    return false;
}

/// Whether every item of `x`, of a predicate of class `c` and taken as `home`, is an item of a part with that home.
bool inside(const Conjunction& x, const Home& home, std::span<const Conjunction> parts, const PredicateClass& c)
{
    std::vector<Conjunction> about;
    for (const Conjunction& part : parts)
        if (home_of(part) == home && covers(part, x, c) && (home.rows.empty() || part.from <= x.from))
            about.push_back(part);
    std::vector<MaskId> variables;
    return !some_truth(c, {std::span(&x, 1), about}, variables,
                       [&](u32 truth)
                       {
                           return holds(x, c, variables, truth) &&
                                  std::ranges::none_of(about, [&](const Conjunction& part)
                                                       { return holds(part, c, variables, truth); });
                       });
}

Verdict verdict(usize yes, usize all)
{
    return yes == 0 ? Verdict::No : yes == all ? Verdict::Yes : Verdict::Depends;
}
}  // namespace

bool is_top_type(std::string_view name) noexcept { return name == "object" || name == "number"; }

bool passes(const PredicateFilter& f, const PredicateClass& c) noexcept
{
    const bool kind = c.kind == PredicateKind::Static    ? f.static_predicates
                      : c.kind == PredicateKind::Derived ? f.derived
                                                         : f.fluent;
    return kind && (!c.equality || f.equality) && (!c.compiled || f.compiled) && (!c.type || f.types);
}

PredicateClass class_of(const DomainSignature::Predicate& p)
{
    return {p.kind, p.name == "=", p.compiled, is_top_type(p.name)};
}

Home home_of(const Conjunction& x)
{
    // the terms are sorted: goal levels before the signed masks
    for (const MaskTerm& t : x.terms)
        if (t.mask.literal() && t.holds)
            return {t.mask, x.rows};
    return {std::nullopt, x.rows};
}

std::vector<Home> homes_of(const Conjunction& x)
{
    std::vector<Home> out;
    for (const std::string& rows : x.rows.empty() ? std::vector<std::string>{""} : std::vector<std::string>{"", x.rows})
    {
        for (const MaskTerm& t : x.terms)
            if (t.mask.literal() && t.holds)
                out.push_back({t.mask, rows});
        out.push_back({std::nullopt, rows});
    }
    return out;
}

bool contradictory(const Conjunction& x, const PredicateClass& c)
{
    std::vector<MaskId> variables;
    return !some_truth(c, {std::span(&x, 1)}, variables, [&](u32 truth) { return holds(x, c, variables, truth); });
}

Verdict inside(const Conjunction& x, const Home& home, std::span<const Conjunction> parts)
{
    const std::vector<PredicateClass> all = classes(x);
    return verdict(static_cast<usize>(std::ranges::count_if(all, [&](const PredicateClass& c)
                                                            { return inside(x, home, parts, c); })),
                   all.size());
}

Naming naming(const Conjunction& x, std::span<const Conjunction> parts)
{
    std::vector<Home> homes = homes_of(x);
    std::erase_if(homes, [&](const Home& home)
                  { return std::ranges::none_of(parts, [&](const Conjunction& part) { return home_of(part) == home; }); });
    Naming out;
    const std::vector<PredicateClass> all = classes(x);
    std::vector<u8> used(homes.size(), 0), spare(homes.size(), 0), both;
    usize named = 0, twice = 0;
    const bool masked = std::ranges::any_of(x.terms, [](const MaskTerm& t)
                                            { return t.mask.source == TermSource::Masks && t.holds; });
    std::vector<u8> mine(homes.size(), 0);
    for (const PredicateClass& c : all)
    {
        usize found = 0;
        // no fact of a contradictory conjunction asks for a node
        const bool none = contradictory(x, c);
        for (usize h = 0; h < homes.size(); ++h)
            found += mine[h] = !(none && found > 0) && inside(x, homes[h], parts, c) ? 1 : 0;
        // signed masks hold no static literal, and a domain where the fact has two nodes is refused: what its nodes
        // would be says nothing about the others
        const bool idle = none || found > 1 || (masked && c.kind == PredicateKind::Static);
        for (usize h = 0; h < homes.size(); ++h)
            (idle ? spare : used)[h] |= mine[h];
        if (found > 1 && both.empty())
            both = mine;
        named += found > 0 ? 1 : 0;
        twice += found > 1 ? 1 : 0;
    }
    // every member of a family has its node; whether a named predicate does may depend on what it is in the domain
    out.verdict = x.filter && named < all.size() ? Verdict::No : verdict(named, all.size());
    out.twice = x.filter ? twice > 0 : named > 0 && twice == named;
    if (out.twice)
        used = std::move(both);  // the two nodes that the refusal names
    else if (std::ranges::none_of(used, [](u8 u) { return u != 0; }))
        used = std::move(spare);
    for (usize h = 0; h < homes.size(); ++h)
        if (used[h])
            out.homes.push_back(std::move(homes[h]));
    return out;
}

Verdict overlap(const Conjunction& a, const Conjunction& b)
{
    return home_of(a) == home_of(b) ? shared(a, b) : Verdict::No;
}

Verdict shared(const Conjunction& a, const Conjunction& b)
{
    // the classes of the more specific one
    const Conjunction& x = a.filter ? b : a;
    const Conjunction& y = a.filter ? a : b;
    const std::vector<PredicateClass> all = classes(x);
    usize yes = 0;
    for (const PredicateClass& c : all)
    {
        if (!covers(y, x, c))
            continue;
        std::vector<MaskId> variables;
        const std::array<Conjunction, 2> both{x, y};
        yes += some_truth(c, {std::span<const Conjunction>(both)}, variables,
                          [&](u32 truth) { return holds(x, c, variables, truth) && holds(y, c, variables, truth); })
                   ? 1
                   : 0;
    }
    if (yes == 0)
        return Verdict::No;
    // two families share the members of a class; a named predicate may be of another class than the shared ones
    return x.filter || yes == all.size() ? Verdict::Yes : Verdict::Depends;
}

std::string home_text(const Home& home, std::string_view predicate)
{
    const std::string name = home_name(home, predicate);
    if (home.rows.empty())
        return name;
    return home.rows == k_action_rows ? name + " of each action" : name + " of each row of " + home.rows;
}

Conjunction in_named_row(Conjunction x, std::string_view column, std::string_view to)
{
    const std::string named = "[" + std::string(column) + "]";
    for (MaskTerm& t : x.terms)
        if (t.mask.source == TermSource::States || t.mask.source == TermSource::Masks)
        {
            // what the item's own row says is said of no other row
            if (t.mask.source == TermSource::States && t.mask.name.ends_with(named))
                t.mask.name.resize(t.mask.name.size() - named.size());
            else
                t.mask.name += " of the item's row";
        }
    std::ranges::sort(x.terms);
    x.rows = to;
    x.from = k_max_view_start;
    return x;
}

std::string home_name(const Home& home, std::string_view predicate)
{
    if (!home.literal)
        return std::string(predicate);
    if (home.literal->source == TermSource::Goal)
        return goal_relation_name(predicate, home.literal->sign < 0, home.literal->level);
    return std::string(home.literal->sign > 0 ? "[+]" : "[-]").append(predicate);
}

PredicateFilter goal_filter(const std::optional<FlatOptions>& preset)
{
    PredicateFilter filter;
    if (preset)
    {
        filter.equality = preset->equality;
        filter.compiled = preset->include_derived != DerivedRelations::Domain;
    }
    return filter;
}

std::vector<Conjunction> preset_literals(const FlatOptions& options, NodeKind kind, bool targets)
{
    const GoalNodes goals = goal_nodes(options, kind);
    const GoalClasses listed = targets ? goals.targets : goals.nodes;
    // the classes as disjoint conjunctions: all, the satisfied and unsatisfied ones, or the four with a previous state
    std::vector<GoalClasses> groups;
    if (listed == k_all_goals)
        groups = {k_all_goals};
    else
        for (const GoalClasses half : {k_unsatisfied_goals, k_satisfied_goals})
            if ((listed & half) == half)
                groups.push_back(half);
            else
                for (u32 c = 0; c < k_num_goal_classes; ++c)
                    if (((listed & half) >> c) & 1u)
                        groups.push_back(static_cast<GoalClasses>(1u << c));
    std::vector<Conjunction> out;
    const u32 first = kind == NodeKind::Goal ? 0 : 1, last = kind == NodeKind::Goal ? 0 : options.max_goal_level;
    for (u32 level = first; level <= last; ++level)
        for (const i32 sign : {1, -1})
            for (const GoalClasses group : groups)
            {
                Conjunction x;
                x.filter = goal_filter(options);
                x.sign = sign;
                if (group != k_all_goals)
                {
                    const bool satisfied = (group & k_satisfied_goals) != 0;
                    x.terms.push_back({{TermSource::State, 0, {}, 0}, satisfied == (sign > 0)});
                    if (group != k_satisfied_goals && group != k_unsatisfied_goals)
                    {
                        // the still (un)satisfied ones had their truth before, the newly ones the other
                        const bool kept = group == goal_classes(GoalDerivation::KeptSatisfied) ||
                                          group == goal_classes(GoalDerivation::KeptUnsatisfied);
                        x.terms.push_back({{TermSource::Previous, 0, {}, 0}, (satisfied == kept) == (sign > 0)});
                    }
                }
                x.terms.push_back({{TermSource::Goal, level, {}, sign}, true});
                std::ranges::sort(x.terms);
                out.push_back(std::move(x));
            }
    return out;
}
}
