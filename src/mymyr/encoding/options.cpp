#include "mymyr/encoding/options.hpp"

#include <algorithm>
#include <array>
#include <iterator>
#include <stdexcept>
#include <string>
#include <utility>

namespace mymyr::encoding
{
namespace
{
[[noreturn]] void invalid(const std::string& why)
{
    throw std::invalid_argument("mymyr: encoding: " + why);
}

template<class E, usize N>
std::optional<E> parse(const std::array<std::string_view, N>& names, std::string_view text) noexcept
{
    for (usize i = 0; i < N; ++i)
        if (names[i] == text)
            return static_cast<E>(i);
    return std::nullopt;
}

constexpr std::array<std::string_view, 7> k_derivations = {"plain",           "satisfied",         "unsatisfied",
                                                           "added_satisfied", "added_unsatisfied", "kept_satisfied",
                                                           "kept_unsatisfied"};
constexpr std::array<std::string_view, 6> k_node_kinds = {"object", "goal", "subgoal", "action", "history", "state"};
constexpr std::array<std::string_view, 2> k_goal_node_in = {"every", "plain"};
constexpr std::array<std::string_view, 2> k_unsatisfied_at = {"root", "states"};
constexpr std::array<std::string_view, 2> k_layouts = {"graph", "relation"};
constexpr std::array<std::string_view, 2> k_entity_arrays = {"auto", "always"};
constexpr std::array<std::string_view, 3> k_repeated_literals = {"every", "lowest", "highest"};
constexpr std::array<std::string_view, 2> k_statics = {"repeat", "shared"};
constexpr std::array<std::string_view, 2> k_index_types = {"int32", "int64"};
constexpr std::array<std::string_view, 2> k_numeric_dtypes = {"float32", "float64"};
constexpr std::array<std::string_view, 4> k_modes = {"none", "full", "delta", "action"};
constexpr std::array<std::string_view, 3> k_roots = {"include", "exclude", "encode_only"};
constexpr std::array<std::string_view, 2> k_outputs = {"relations", "simple"};
constexpr std::array<std::string_view, 3> k_nullary = {"auxiliary", "arity0", "omit"};
constexpr std::array<std::string_view, 3> k_derived_relations = {"all", "domain", "none"};

// ---- nodes and targets ----------------------------------------------------------------------------------------------

using Names = std::vector<NodeName>;

// Every part comes after the parts that it divides.
constexpr std::array k_goal_parts = {GoalDerivation::Plain,          GoalDerivation::Satisfied,
                                     GoalDerivation::Unsatisfied,    GoalDerivation::AddedSatisfied,
                                     GoalDerivation::AddedUnsatisfied, GoalDerivation::KeptSatisfied,
                                     GoalDerivation::KeptUnsatisfied};

// A value of an option as its text in the Python interface, for the advice at the end of a message.
template<class Members, class Text>
std::string shown(const Members& members, const Text& text)
{
    std::string out = "(";
    usize count = 0;
    for (const auto& member : members)
        out.append(count++ == 0 ? "\"" : ", \"").append(text(member)).append("\"");
    return out + (count == 1 ? ",)" : ")");
}
std::string shown(const Names& names)
{
    return shown(names, [](const NodeName& name) { return name.str(); });
}
std::string shown(GoalDerivations derivations)
{
    return shown(derivations.members(), [](GoalDerivation derivation) { return to_string(derivation); });
}

constexpr bool is_goal_kind(NodeKind kind) noexcept { return kind == NodeKind::Goal || kind == NodeKind::Subgoal; }

// The literals a goal or subgoal name covers: the bare name is every one.
constexpr GoalClasses classes_of(const NodeName& name) noexcept
{
    return goal_classes(name.part.value_or(GoalDerivation::Plain));
}

// The fewest parts that make up the classes.
GoalDerivations parts_of(GoalClasses classes)
{
    GoalDerivations out;
    if (classes == k_all_goals)
        return {GoalDerivation::Satisfied, GoalDerivation::Unsatisfied};
    for (GoalDerivation part : k_goal_parts)
        if (const GoalClasses of = goal_classes(part); (of & ~classes) == 0)
        {
            out.insert(part);
            classes &= static_cast<GoalClasses>(~of);
        }
    return out;
}

std::string said(GoalClasses classes)
{
    std::string out;
    for (GoalDerivation part : parts_of(classes).members())
    {
        out += out.empty() ? "" : " and ";
        switch (part)
        {
            case GoalDerivation::AddedSatisfied: out += "newly satisfied"; break;
            case GoalDerivation::AddedUnsatisfied: out += "newly unsatisfied"; break;
            case GoalDerivation::KeptSatisfied: out += "still satisfied"; break;
            case GoalDerivation::KeptUnsatisfied: out += "still unsatisfied"; break;
            default: out += to_string(part); break;
        }
    }
    return out;
}

// The classes that have a part among the derivations.
GoalClasses classes_of(GoalDerivations derivations)
{
    GoalClasses out = 0;
    for (GoalDerivation part : derivations.members())
        out |= goal_classes(part);
    return out;
}

// The derivations with a relation for each of the classes.
GoalDerivations with_classes(GoalDerivations derivations, GoalClasses classes)
{
    for (GoalDerivation part : parts_of(classes).members())
        derivations.insert(part);
    return derivations;
}

// The derivations that are a part of no other one: they divide the goals that have a relation.
GoalDerivations outermost(GoalDerivations derivations)
{
    GoalDerivations out;
    GoalClasses seen = 0;
    for (GoalDerivation part : k_goal_parts)
        if (derivations.contains(part) && (goal_classes(part) & seen) == 0)
        {
            out.insert(part);
            seen |= goal_classes(part);
        }
    return out;
}

std::string unknown_node(std::string_view option, std::string_view text)
{
    std::string out = std::string(option) + ": '" + std::string(text) + "' is no kind of node; the kinds are ";
    for (std::string_view kind : k_node_kinds)
        out.append(kind).append(", ");
    out += "and goal_ or subgoal_ followed by ";
    for (usize i = 0; i < k_goal_parts.size(); ++i)
        out.append(i == 0 ? "" : ", ").append(to_string(k_goal_parts[i]));
    return out;
}

// The names without repetitions and without those that share goals with a wider name, or with an earlier one as wide.
Names without_overlaps(const Names& names)
{
    Names distinct;
    for (const NodeName& name : names)
        if (std::ranges::find(distinct, name) == distinct.end())
            distinct.push_back(name);
    Names out;
    for (const NodeName& name : distinct)
    {
        // The bare name goes before goal_plain, which goes before a part.
        const auto rank = [](const NodeName& n)
        { return !n.part ? 0 : classes_of(n) == k_all_goals ? 1 : compares_states(*n.part) ? 3 : 2; };
        const auto wider = [&](const NodeName& other) {
            return other.kind == name.kind && (classes_of(other) & classes_of(name)) != 0 && rank(other) < rank(name);
        };
        if (!is_goal_kind(name.kind) || std::ranges::none_of(distinct, wider))
            out.push_back(name);
    }
    return out;
}

// The names with each goal and subgoal name as the bare one, listed once.
Names with_whole_goals(const Names& names)
{
    Names out;
    for (const NodeName& name : names)
        if (const NodeName whole = is_goal_kind(name.kind) ? NodeName{name.kind} : name;
            std::ranges::find(out, whole) == out.end())
            out.push_back(whole);
    return out;
}

// What a list of names says of each kind.
struct Listed
{
    std::array<bool, k_node_kinds.size()> kinds{};
    // Per level (goal, subgoal) the parts, and whether the bare name is listed (then alone).
    std::array<GoalDerivations, 2> parts{};
    std::array<bool, 2> bare{};

    [[nodiscard]] bool contains(NodeKind kind) const noexcept { return kinds[static_cast<usize>(kind)]; }
};

constexpr std::array k_levels = {NodeKind::Goal, NodeKind::Subgoal};

Listed read_names(std::string_view option, const Names& names, const FlatOptions& options)
{
    const auto refuse = [&](const std::string& why, const std::string& advice) {
        invalid(std::string(option) + ": " + why + ": write " + advice);
    };
    const auto rewritten = [&](const Names& advice) { return std::string(option) + "=" + shown(advice); };
    Listed out;
    for (usize i = 0; i < names.size(); ++i)
    {
        const NodeName& name = names[i];
        const std::string text = "'" + name.str() + "'";
        if (option == "targets" && name.kind == NodeKind::Object)
        {
            Names rest;
            std::ranges::copy_if(names, std::back_inserter(rest),
                                 [](const NodeName& other) { return other.kind != NodeKind::Object; });
            refuse(text + " nodes are no targets", rewritten(rest));
        }
        if (name.kind == NodeKind::Subgoal && options.max_goal_level == 0)
            refuse(text + " needs subgoal levels", "max_goal_level=1");
        const auto rest = [&] {
            Names others;
            std::ranges::copy_if(names, std::back_inserter(others),
                                 [&](const NodeName& other) { return other.kind != name.kind; });
            return others;
        };
        const bool horizon = options.horizon.mode != HorizonMode::None;
        if (name.kind == NodeKind::State && !horizon)
            refuse(text + " needs a horizon mode", "horizon_mode=\"full\", or " + rewritten(rest()));
        if (name.kind == NodeKind::State && option == "nodes")
            refuse("a horizon always has its state nodes", rewritten(rest()));
        if (horizon && (name.kind == NodeKind::Action || name.kind == NodeKind::History))
            refuse(text + (name.kind == NodeKind::Action
                               ? " has no nodes in a horizon, whose actions are tuples of the states they lead to"
                               : " needs history, which a horizon does not have"),
                   option == "nodes" ? rewritten(rest()) : "targets=(\"state\",)");
        if (horizon && name.part && compares_states(*name.part))
        {
            // every goal of the levels that name such parts
            Names advice;
            for (const NodeName& other : names)
            {
                const bool compared = std::ranges::any_of(names, [&](const NodeName& x)
                                                          { return x.kind == other.kind && x.part && compares_states(*x.part); });
                const NodeName kept = compared ? NodeName{other.kind} : other;
                if (!std::ranges::contains(advice, kept))
                    advice.push_back(kept);
            }
            refuse(text + " compares a state node with the root, and a goal node belongs to the whole graph",
                   rewritten(advice));
        }
        const std::span<const NodeName> before(names.data(), i);
        if (std::ranges::find(before, name) != before.end())
        {
            Names distinct;
            for (const NodeName& other : names)
                if (std::ranges::find(distinct, other) == distinct.end())
                    distinct.push_back(other);
            refuse(text + " is listed twice", rewritten(distinct));
        }
        out.kinds[static_cast<usize>(name.kind)] = true;
        if (!is_goal_kind(name.kind))
            continue;
        const std::string kind(to_string(name.kind));
        for (const NodeName& other : before)
        {
            const GoalClasses shared = other.kind == name.kind ? classes_of(other) & classes_of(name) : 0;
            if (shared != 0)
                refuse("'" + other.str() + "' and " + text + " both name " +
                           (shared == k_all_goals ? "all" : "the " + said(shared)) + " " + kind +
                           "s, and a " + kind + (option == "nodes" ? " has one node" : " is listed once"),
                       rewritten(without_overlaps(names)));
        }
        const usize level = name.kind == NodeKind::Subgoal;
        if (name.part)
            out.parts[level].insert(*name.part);
        else
            out.bare[level] = true;
    }
    return out;
}

// The nodes and targets of a flat encoding, in the names of what exists.
void resolve_nodes(FlatOptions& options)
{
    const bool given = options.nodes.has_value();
    for (const auto& [option, names] : {std::pair{"nodes", given ? *options.nodes : Names{}},
                                        std::pair{"targets", options.targets}})
        for (const NodeName& name : names)
            if (NodeName::parse(name.str()) != name)
                invalid(unknown_node(option, name.str()));
    const bool horizon = options.horizon.mode != HorizonMode::None;
    if (horizon && options.targets.empty())
        options.targets.push_back(NodeName{NodeKind::State});
    // In a horizon the added parts compare a node with the root: they divide no goals.
    GoalDerivations relations = options.goal_derivations;
    if (horizon)
        relations = {};
    for (GoalDerivation derivation : options.goal_derivations.members())
        if (horizon && !compares_states(derivation))
            relations.insert(derivation);
    const Listed targets = read_names("targets", options.targets, options);
    Listed nodes;
    if (given)
    {
        nodes = read_names("nodes", *options.nodes, options);
        if (options.nodes->empty())
            invalid("nodes: a graph needs a kind of node: write nodes=(\"object\",)");
        if (!nodes.contains(NodeKind::Object))
        {
            Names all{NodeName{NodeKind::Object}};
            all.insert(all.end(), options.nodes->begin(), options.nodes->end());
            invalid("nodes: every graph has object nodes: write nodes=" + shown(all));
        }
    }
    else
    {
        nodes.kinds[static_cast<usize>(NodeKind::Object)] = true;
        nodes.kinds[static_cast<usize>(NodeKind::Action)] = options.include_actions && !horizon;
        nodes.kinds[static_cast<usize>(NodeKind::History)] = targets.contains(NodeKind::History);
        for (usize level = 0; level < k_levels.size(); ++level)
            nodes.bare[level] = targets.contains(k_levels[level]);
    }

    // Actions and history, in the order the lists name them.
    const auto check_other = [&](std::string_view option, const NodeName& name) {
        const auto refuse = [&](std::string_view why, std::string_view advice) {
            invalid(std::string(option) + ": '" + name.str() + "' " + std::string(why) + ": write " +
                    std::string(advice));
        };
        if (name.kind == NodeKind::Action && !options.include_actions)
            refuse("needs the action relations", "include_actions=True");
        if (name.kind == NodeKind::History && !options.history)
            refuse("needs history", "history=True");
        if (!nodes.contains(name.kind))
        {
            Names all = given ? *options.nodes : Names{};
            all.push_back(name);
            refuse("has no nodes", "nodes=" + shown(all));
        }
    };
    if (given)
        for (const NodeName& name : *options.nodes)
            if (!is_goal_kind(name.kind))
                check_other("nodes", name);
    for (const NodeName& name : options.targets)
        if (!is_goal_kind(name.kind) && name.kind != NodeKind::State)
            check_other("targets", name);

    // The goal relations as a division of the goals: one group with the plain relation, else the outermost parts.
    const bool undivided = relations.contains(GoalDerivation::Plain);
    const GoalDerivations whole = outermost(relations);
    const auto classes = [](GoalDerivations derivations) { return classes_of(derivations); };
    const GoalClasses without_relation = k_all_goals & ~classes(whole);
    const auto derivations_with = [&](GoalClasses missing) {
        return "goal_derivations=" + shown(with_classes(options.goal_derivations, missing));
    };
    struct Used
    {
        GoalDerivations nodes, targets;
    };
    std::array<Used, 2> used{};
    for (usize l = 0; l < k_levels.size(); ++l)
    {
        const std::string level(to_string(k_levels[l]));
        const bool all_nodes = nodes.bare[l], all_targets = targets.bare[l];
        if (!nodes.contains(k_levels[l]) && !targets.contains(k_levels[l]))
            continue;
        if (all_nodes && without_relation != 0 && (given || all_targets))
            invalid(std::string(given ? "nodes" : "targets") + ": '" + level + "' is every " + level +
                    ", and goal_derivations has no relation" +
                    (whole.empty() ? "" : " of the " + said(without_relation) + " ones") + ": write " +
                    derivations_with(without_relation));
        Used& u = used[l];
        u.nodes = all_nodes ? whole : nodes.parts[l];
        const GoalClasses have = classes(u.nodes);
        // Every literal of the level as a node.
        const auto give_all_nodes = [&] {
            Names all;
            std::ranges::copy_if(given ? *options.nodes : Names{NodeName{NodeKind::Object}}, std::back_inserter(all),
                                 [&](const NodeName& name) { return name.kind != k_levels[l]; });
            all.push_back(NodeName{k_levels[l]});
            return "nodes=" + shown(all) + (without_relation != 0 ? ", " + derivations_with(without_relation) : "");
        };
        if (all_targets && u.nodes.empty())
            invalid("targets: '" + level + "' has no nodes: write " + give_all_nodes());
        if (all_targets && have != k_all_goals)
            invalid("targets: '" + level + "' is every " + level + ", and nodes names only the " +
                    said(have) + " ones: write " + give_all_nodes());
        u.targets = all_targets ? u.nodes : targets.parts[l];
        const GoalClasses lacking = classes(u.targets) & ~have;
        if (lacking != 0)
            invalid("targets: the " + said(lacking) + " " + level + "s have no " +
                    (given ? "node: write " + give_all_nodes()
                           : "relation and so no node: write " + derivations_with(lacking)));
        GoalClasses held = 0;
        for (GoalDerivation part : k_goal_parts)
            if (horizon && relations.contains(part))
            {
                const bool below = options.horizon.root == RootPolicy::Exclude;
                for (const bool anchored : {false, true})
                    if (const HorizonGoals goals = horizon_goals(options.horizon, part, anchored);
                        (!anchored || below) && (goals.listed & ~have) == 0)
                        held |= goals.whole;
            }
            else if (relations.contains(part) && (goal_classes(part) & ~have) == 0)
                held |= goal_classes(part);
        const GoalClasses bare_nodes = have & ~held;
        for (GoalDerivation part : {GoalDerivation::Unsatisfied, GoalDerivation::Satisfied})
        {
            // the relation of these goals also lists goals without nodes, at the states below the root
            if (!horizon || (bare_nodes & goal_classes(part)) == 0 ||
                (horizon_goals(options.horizon, part).listed & ~have) == 0)
                continue;
            const bool unsatisfied = part == GoalDerivation::Unsatisfied;
            invalid("nodes: the relations of the " + said(goal_classes(part)) + " " + level + "s also list the " + level +
                    "s that " + (unsatisfied ? "do not hold" : "hold") +
                    " at the other states of the horizon, which have no nodes: write " +
                    (unsatisfied ? "unsatisfied_at=\"root\", or " : "") + give_all_nodes());
        }
        if (bare_nodes != 0)
            invalid("nodes: no " + level + " relation is about the " + said(bare_nodes) + " " + level +
                    "s alone, so their nodes would be in no tuple: write " + derivations_with(bare_nodes));
    }

    const GoalDerivations plain{GoalDerivation::Plain};
    const bool goals = !used[0].nodes.empty() || !used[1].nodes.empty();
    if (horizon && goals && options.goal_node_in == GoalNodeIn::Plain)
        invalid("goal_node_in='plain' refers to a goal by its tuple in the plain relation, which a horizon does not do: "
                "write goal_node_in=\"every\"");
    if (options.goal_node_in == GoalNodeIn::Plain)
    {
        const bool fits = std::ranges::all_of(used, [&](const Used& u) {
            return u.nodes.empty() ||
                   (undivided && u.nodes == plain && (u.targets.empty() || u.targets == plain));
        });
        if (!fits)
        {
            std::string advice;
            const auto write = [&](std::string_view option, const auto& now, const auto& then) {
                if (now != then)
                    advice.append(advice.empty() ? "" : ", ").append(option).append("=").append(shown(then));
            };
            GoalDerivations derivations = relations;
            derivations.insert(GoalDerivation::Plain);
            write("goal_derivations", relations, derivations);
            if (given)
                write("nodes", *options.nodes, with_whole_goals(*options.nodes));
            write("targets", options.targets, with_whole_goals(options.targets));
            invalid("goal_node_in='plain' puts the node of a goal into the tuples of its plain relation alone, which "
                    "needs undivided goals: write " +
                    advice);
        }
    }
    if (!goals)
        options.goal_node_in = GoalNodeIn::Every;

    Names out_nodes{NodeName{NodeKind::Object}}, out_targets;
    for (usize l = 0; l < k_levels.size(); ++l)
        for (GoalDerivation part : k_goal_parts)
        {
            const auto name = [&](bool whole_name) {
                return NodeName{k_levels[l], whole_name && part == GoalDerivation::Plain ? std::nullopt
                                                                                        : std::optional(part)};
            };
            if (used[l].nodes.contains(part))
                out_nodes.push_back(name(undivided));
            if (used[l].targets.contains(part))
                out_targets.push_back(name(used[l].nodes == plain));
        }
    for (NodeKind kind : {NodeKind::Action, NodeKind::History})
    {
        if (nodes.contains(kind))
            out_nodes.push_back(NodeName{kind});
        if (targets.contains(kind))
            out_targets.push_back(NodeName{kind});
    }
    if (targets.contains(NodeKind::State))
        out_targets.push_back(NodeName{NodeKind::State});
    options.nodes = std::move(out_nodes);
    options.targets = std::move(out_targets);
}
}

std::optional<NodeName> NodeName::parse(std::string_view text) noexcept
{
    if (const std::optional<NodeKind> kind = encoding::parse<NodeKind>(k_node_kinds, text))
        return NodeName{*kind};
    for (NodeKind kind : k_levels)
    {
        const std::string_view name = to_string(kind);
        if (!text.starts_with(name) || !text.substr(name.size()).starts_with('_'))
            continue;
        const std::optional<GoalDerivation> part = parse_goal_derivation(text.substr(name.size() + 1));
        if (part && std::ranges::find(k_goal_parts, *part) != k_goal_parts.end())
            return NodeName{kind, part};
    }
    return std::nullopt;
}

std::string NodeName::str() const
{
    std::string out(to_string(kind));
    if (part)
        out.append("_").append(to_string(*part));
    return out;
}

std::vector<NodeName> parse_node_names(std::string_view option, std::span<const std::string> texts)
{
    std::vector<NodeName> out;
    out.reserve(texts.size());
    for (const std::string& text : texts)
    {
        const std::optional<NodeName> name = NodeName::parse(text);
        if (!name)
            invalid(unknown_node(option, text));
        out.push_back(*name);
    }
    return out;
}

GoalNodes goal_nodes(const FlatOptions& options, NodeKind kind) noexcept
{
    GoalNodes out;
    const auto collect = [kind](const std::vector<NodeName>& names, GoalClasses& classes, bool& parts, auto& part) {
        for (const NodeName& name : names)
            if (name.kind == kind)
            {
                const GoalClasses held = classes_of(name);
                classes |= held;
                parts = parts || held != k_all_goals;
                for (u32 c = 0; c < k_num_goal_classes; ++c)
                    if ((held >> c) & 1u)
                        part[c] = name.part.value_or(GoalDerivation::Plain);
            }
    };
    if (options.nodes)
        collect(*options.nodes, out.nodes, out.node_parts, out.node_part);
    collect(options.targets, out.targets, out.target_parts, out.target_part);
    return out;
}

HorizonGoals horizon_goals(const HorizonOptions& options, GoalDerivation derivation, bool anchored) noexcept
{
    const bool every_state = options.mode == HorizonMode::Full && (anchored || options.root != RootPolicy::Exclude);
    switch (derivation)
    {
        case GoalDerivation::Plain: return {k_all_goals, k_all_goals};
        case GoalDerivation::Satisfied:
            // the root is among the states of a relation unless it is that of the nodes below it
            return {every_state ? k_all_goals : k_satisfied_goals, anchored ? GoalClasses{0} : k_satisfied_goals};
        case GoalDerivation::Unsatisfied:
            return {every_state && options.unsatisfied_at == UnsatisfiedAt::States ? k_all_goals : k_unsatisfied_goals,
                    anchored ? GoalClasses{0} : k_unsatisfied_goals};
        // what a node newly satisfies does not hold at the root, what it falsifies does
        case GoalDerivation::AddedSatisfied: return {k_unsatisfied_goals, 0};
        case GoalDerivation::AddedUnsatisfied: return {k_satisfied_goals, 0};
        default: return {k_all_goals, 0};
    }
}

bool reads_previous(const FlatOptions& options) noexcept
{
    const auto compared = [](const NodeName& name) { return name.part && compares_states(*name.part); };
    return options.horizon.mode == HorizonMode::None &&
           (std::ranges::any_of(k_goal_parts, [&](GoalDerivation part)
                                { return compares_states(part) && options.goal_derivations.contains(part); }) ||
            (options.nodes && std::ranges::any_of(*options.nodes, compared)) ||
            std::ranges::any_of(options.targets, compared));
}

bool has_goal_parts(const FlatOptions& options) noexcept
{
    return std::ranges::any_of(k_levels, [&](NodeKind kind) {
        const GoalNodes goals = goal_nodes(options, kind);
        return goals.node_parts || goals.target_parts;
    });
}

bool names_node(const FlatOptions& options, NodeKind kind) noexcept
{
    return options.nodes &&
           std::ranges::any_of(*options.nodes, [kind](const NodeName& name) { return name.kind == kind; });
}

bool names_target(const FlatOptions& options, NodeKind kind) noexcept
{
    return std::ranges::any_of(options.targets, [kind](const NodeName& name) { return name.kind == kind; });
}

std::string_view to_string(GoalDerivation value) noexcept { return k_derivations[static_cast<usize>(value)]; }
std::string_view to_string(NodeKind value) noexcept { return k_node_kinds[static_cast<usize>(value)]; }
std::string_view to_string(GoalNodeIn value) noexcept { return k_goal_node_in[static_cast<usize>(value)]; }
std::string_view to_string(UnsatisfiedAt value) noexcept { return k_unsatisfied_at[static_cast<usize>(value)]; }
std::string_view to_string(Layout value) noexcept { return k_layouts[static_cast<usize>(value)]; }
std::string_view to_string(EntityArrays value) noexcept { return k_entity_arrays[static_cast<usize>(value)]; }
std::string_view to_string(RepeatedLiterals value) noexcept { return k_repeated_literals[static_cast<usize>(value)]; }
std::string_view to_string(Statics value) noexcept { return k_statics[static_cast<usize>(value)]; }
std::string_view to_string(IndexType value) noexcept { return k_index_types[static_cast<usize>(value)]; }
std::string_view to_string(NumericDtype value) noexcept { return k_numeric_dtypes[static_cast<usize>(value)]; }
std::string_view to_string(HorizonMode value) noexcept { return k_modes[static_cast<usize>(value)]; }
std::string_view to_string(RootPolicy value) noexcept { return k_roots[static_cast<usize>(value)]; }
std::string_view to_string(Output value) noexcept { return k_outputs[static_cast<usize>(value)]; }
std::string_view to_string(Nullary value) noexcept { return k_nullary[static_cast<usize>(value)]; }
std::string_view to_string(DerivedRelations value) noexcept { return k_derived_relations[static_cast<usize>(value)]; }

std::optional<GoalDerivation> parse_goal_derivation(std::string_view text) noexcept
{
    return parse<GoalDerivation>(k_derivations, text);
}
std::optional<GoalNodeIn> parse_goal_node_in(std::string_view text) noexcept
{
    return parse<GoalNodeIn>(k_goal_node_in, text);
}
std::optional<UnsatisfiedAt> parse_unsatisfied_at(std::string_view text) noexcept
{
    return parse<UnsatisfiedAt>(k_unsatisfied_at, text);
}
std::optional<Layout> parse_layout(std::string_view text) noexcept { return parse<Layout>(k_layouts, text); }
std::optional<EntityArrays> parse_entity_arrays(std::string_view text) noexcept
{
    return parse<EntityArrays>(k_entity_arrays, text);
}
std::optional<Statics> parse_statics(std::string_view text) noexcept { return parse<Statics>(k_statics, text); }
std::optional<RepeatedLiterals> parse_repeated_literals(std::string_view text) noexcept
{
    return parse<RepeatedLiterals>(k_repeated_literals, text);
}
std::optional<IndexType> parse_index_type(std::string_view text) noexcept
{
    return parse<IndexType>(k_index_types, text);
}
std::optional<NumericDtype> parse_numeric_dtype(std::string_view text) noexcept
{
    return parse<NumericDtype>(k_numeric_dtypes, text);
}
std::optional<HorizonMode> parse_horizon_mode(std::string_view text) noexcept
{
    return parse<HorizonMode>(k_modes, text);
}
std::optional<RootPolicy> parse_root_policy(std::string_view text) noexcept
{
    return parse<RootPolicy>(k_roots, text);
}

std::optional<Output> parse_output(std::string_view text) noexcept { return parse<Output>(k_outputs, text); }
std::optional<Nullary> parse_nullary(std::string_view text) noexcept { return parse<Nullary>(k_nullary, text); }
std::optional<DerivedRelations> parse_derived_relations(std::string_view text) noexcept
{
    return parse<DerivedRelations>(k_derived_relations, text);
}

void require_repeated_statics(const FlatOptions& options, std::string_view family)
{
    if (options.statics == Statics::Shared)
        invalid("statics='shared' is not supported by the " + std::string(family) +
                " encoding: its graphs hold the static tuples among their own tuples");
}

FlatOptions normalized(const FlatOptions& options)
{
    FlatOptions out = options;
    const bool horizon = out.horizon.mode != HorizonMode::None;
    if (out.max_goal_level > 3)
        invalid("max_goal_level must be in [0, 3], got " + std::to_string(out.max_goal_level));
    if (out.max_goal_level == 0)
        out.repeated_literals = k_default_repeated_literals;
    const auto derives = [&](GoalDerivation part) { return out.goal_derivations.contains(part); };
    if (horizon && (derives(GoalDerivation::KeptSatisfied) || derives(GoalDerivation::KeptUnsatisfied)))
        invalid("the goal derivations kept_satisfied and kept_unsatisfied compare with a previous state, which a "
                "horizon does not have");
    if (horizon && out.horizon.mode != HorizonMode::Delta &&
        (derives(GoalDerivation::AddedSatisfied) || derives(GoalDerivation::AddedUnsatisfied)))
        invalid("in a horizon the goal derivations added_satisfied and added_unsatisfied compare a node with the root, "
                "which needs the delta mode");
    if (out.horizon.mode != HorizonMode::Full || !out.goal_derivations.contains(GoalDerivation::Unsatisfied))
        out.horizon.unsatisfied_at = UnsatisfiedAt::Root;
    resolve_nodes(out);
    if (!out.history && out.history_max_steps)
        invalid("history_max_steps needs history");
    if (!out.history && out.history_actions)
        invalid("history_actions needs history");
    if (!out.history && out.history_order)
        invalid("history_order needs history");
    if (out.history_max_steps && *out.history_max_steps == 0)
        invalid("history_max_steps must be at least 1 (nullopt: all steps)");
    if (out.history && horizon)
        invalid("history cannot be combined with a horizon mode");
    if (horizon && out.statics == Statics::Shared)
        invalid("statics='shared' cannot be combined with a horizon mode: the static tuples of a horizon graph are "
                "anchored by its root's state node, so they are not those of the instance");
    if (out.horizon.mode == HorizonMode::Action && !out.include_actions)
        invalid("the action horizon mode needs the action relations (include_actions)");
    if (!horizon)
    {
        if (out.horizon.parent_relation)
            invalid("parent_relation needs a horizon mode");
        if (out.horizon.sibling_relation)
            invalid("sibling_relation needs a horizon mode");
        if (out.horizon.cousin_relation)
            invalid("cousin_relation needs a horizon mode");
        if (out.horizon.root != RootPolicy::Include)
            invalid("root_policy '" + std::string(to_string(out.horizon.root)) + "' needs a horizon mode");
    }
    const bool relations = out.outputs.contains(Output::Relations), simple = out.outputs.contains(Output::Simple);
    if (!relations && !simple)
        invalid("outputs must name at least one of 'relations' and 'simple'");
    if (out.constant_labels && !simple)
        invalid("constant_labels needs the 'simple' output");
    if (simple && out.predicate_virtual_nodes)
        invalid("the 'simple' output needs predicate_virtual_nodes off: an atom node's label carries the predicate");
    if (simple && out.entity_arrays == EntityArrays::Auto)
        invalid("the 'simple' output stores entity_role and entity_ref: entity_arrays must be 'always'");
    if (simple)
        require_repeated_statics(out, "Simple");
    if (!relations && out.layout != Layout::Graph)
        invalid("layout 'relation' arranges the relation arrays, which the outputs leave out");
    if (!relations && !out.emit_counts)
        invalid("emit_counts=False omits relation_counts, which the outputs leave out");
    return out;
}
}
