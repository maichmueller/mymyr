#include "mymyr/encoding/schema.hpp"

#include "bind_nodes.hpp"
#include "fnv.hpp"
#include "mymyr/rl/task_arrays.hpp"
#include "mymyr/task/task.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <map>
#include <stdexcept>
#include <tuple>
#include <set>
#include <unordered_map>
#include <unordered_set>

namespace mymyr::encoding
{
namespace
{
[[noreturn]] void invalid(const std::string& why)
{
    throw std::invalid_argument("mymyr: encoding: " + why);
}

/// The relation name of an action schema: its name, with the arity behind a `#` when the name has several arities.
std::string action_relation_name(const DomainSignature::ActionSchema& action, bool split)
{
    return split ? action.name + "#" + std::to_string(action.arity) : action.name;
}

/// Whether the relation lists the atoms of its predicate in the state, without a sign, goal level or derivation.
bool is_plain_state_relation(const Relation& relation)
{
    const bool state_lane = relation.lane == Lane::Fluent || relation.lane == Lane::Static || relation.lane == Lane::Derived;
    return state_lane && relation.sign == 0 && !relation.level && !relation.derivation && !relation.state_anchored;
}

/// Whether the objects are the only things the options name that have nodes.
bool only_objects(const FlatOptions& options)
{
    return options.nodes == std::vector{NodeName{NodeKind::Object}} && !options.predicate_virtual_nodes;
}

constexpr std::array<std::string_view, 4> k_level_suffix = {"[g]", "[sg]", "[ssg]", "[sssg]"};

std::string_view derivation_suffix(GoalDerivation derivation)
{
    switch (derivation)
    {
    case GoalDerivation::Plain: return "";
    case GoalDerivation::Satisfied: return "[sat]";
    case GoalDerivation::Unsatisfied: return "[unsat]";
    case GoalDerivation::AddedSatisfied: return "[sat+]";
    case GoalDerivation::AddedUnsatisfied: return "[sat-]";
    case GoalDerivation::KeptSatisfied: return "[sat=]";
    case GoalDerivation::KeptUnsatisfied: return "[unsat=]";
    }
    return "";
}

/// The kinds of node of the target groups Goal, Subgoal, Action and History.
constexpr std::array k_group_kinds = {NodeKind::Goal, NodeKind::Subgoal, NodeKind::Action, NodeKind::History};

/// Whether the nodes of the normalized options differ from what the groups of the targets say with goal nodes in the
/// plain relations alone: one node per target, actions with their relations.
bool names_more_nodes(const FlatOptions& options)
{
    if (options.horizon.mode != HorizonMode::None)
        return options.nodes->size() != 1 || options.targets != std::vector{NodeName{NodeKind::State}};
    for (NodeKind kind : {NodeKind::Goal, NodeKind::Subgoal})
        if (const GoalNodes goals = goal_nodes(options, kind);
            goals.nodes != 0 && (options.goal_node_in == GoalNodeIn::Every || goals.targets == 0))
            return true;
    return options.include_actions != names_node(options, NodeKind::Action) ||
           names_node(options, NodeKind::History) != names_target(options, NodeKind::History);
}

struct Pending
{
    Relation relation;
    std::vector<SlotRole> roles;
    bool numeric = false;  // a numeric relation: it follows the others in the catalog
};

/// The catalog under construction: relations are added in any order and sorted by name in the end.
class Catalog
{
public:
    Catalog(const DomainSignature& domain, const FlatOptions& options) : m_domain(domain), m_options(options) {}

    void build();
    std::vector<Pending> take() { return std::move(m_pending); }

private:
    struct Key
    {
        i8 sign = 0;
        std::optional<u8> level;
        std::optional<GoalDerivation> derivation;
        std::string_view modifier;
        bool anchored = false;
    };
    [[nodiscard]] static Key key(i8 sign = 0, std::optional<u8> level = {}, std::optional<GoalDerivation> derivation = {},
                                 std::string_view modifier = {}, bool anchored = false)
    {
        return Key{sign, level, derivation, modifier, anchored};
    }

    /// Adds a predicate relation: `lead` roles, the predicate slot with virtual nodes, then the arguments.
    void add_predicate(u32 predicate, Lane lane, const Key& key, std::initializer_list<SlotRole> lead);
    void add_action(u32 schema, bool split, std::initializer_list<SlotRole> lead);
    /// Adds the history relation of an action schema's relation name: the history slots, then the arguments.
    void add_history_action(u32 schema, bool split);
    void add(Pending&& pending);

    [[nodiscard]] static Lane state_lane(PredicateKind kind)
    {
        return kind == PredicateKind::Static ? Lane::Static : kind == PredicateKind::Derived ? Lane::Derived : Lane::Fluent;
    }

    void add_numeric(u32 function);
    void build_flat(u32 predicate, bool state_relation, bool top);
    void build_horizon(u32 predicate, bool state_relation, bool top);

    const DomainSignature& m_domain;
    const FlatOptions& m_options;
    std::vector<Pending> m_pending;
};

void Catalog::add(Pending&& pending)
{
    pending.relation.arity = static_cast<u32>(pending.roles.size());
    m_pending.push_back(std::move(pending));
}

void Catalog::add_predicate(u32 predicate, Lane lane, const Key& key, std::initializer_list<SlotRole> lead)
{
    const DomainSignature::Predicate& source = m_domain.predicates[predicate];
    Pending pending;
    Relation& relation = pending.relation;
    relation.lane = lane;
    relation.sign = key.sign;
    relation.level = key.level;
    relation.derivation = key.derivation;
    relation.state_anchored = key.anchored;
    relation.predicate = static_cast<i32>(predicate);
    relation.compiled = source.compiled;
    relation.logical_arity = source.arity;
    relation.name.reserve(source.name.size() + 16);
    if (key.sign != 0)
        relation.name += key.sign > 0 ? "[+]" : "[-]";
    relation.name += source.name;
    relation.name += key.modifier;
    if (key.level)
        relation.name += k_level_suffix[*key.level];
    if (key.derivation)
        relation.name += derivation_suffix(*key.derivation);
    if (key.anchored)
        relation.name += "[state]";
    pending.roles.assign(lead.begin(), lead.end());
    if (m_options.predicate_virtual_nodes)
        pending.roles.push_back(SlotRole::Predicate);
    if (source.arity == 0)
    {
        if (m_options.nullary == Nullary::Auxiliary)
            pending.roles.push_back(SlotRole::Auxiliary);
    }
    else
        pending.roles.insert(pending.roles.end(), source.arity, SlotRole::Argument);
    add(std::move(pending));
}

void Catalog::add_action(u32 schema, bool split, std::initializer_list<SlotRole> lead)
{
    const DomainSignature::ActionSchema& source = m_domain.schemas[schema];
    // without a node, a schema without parameters is encoded as a nullary predicate is
    const bool bare = lead.size() == 0 && source.arity == 0;
    if (bare && m_options.nullary == Nullary::Omit)
        return;
    Pending pending;
    pending.relation.name = action_relation_name(source, split);
    pending.relation.lane = Lane::Action;
    pending.relation.schema = static_cast<i32>(schema);
    pending.relation.logical_arity = source.arity;
    pending.roles.assign(lead.begin(), lead.end());
    pending.roles.insert(pending.roles.end(), source.arity, SlotRole::Argument);
    if (bare && m_options.nullary == Nullary::Auxiliary)
        pending.roles.push_back(SlotRole::Auxiliary);
    add(std::move(pending));
}

void Catalog::add_history_action(u32 schema, bool split)
{
    const DomainSignature::ActionSchema& source = m_domain.schemas[schema];
    // a schema without parameters is encoded as a nullary predicate is
    if (source.arity == 0 && m_options.nullary == Nullary::Omit)
        return;
    Pending pending;
    pending.relation.name = action_relation_name(source, split) + "[hist]";
    pending.relation.lane = Lane::History;
    pending.relation.schema = static_cast<i32>(schema);
    pending.relation.logical_arity = source.arity;
    if (names_node(m_options, NodeKind::History))
        pending.roles.push_back(SlotRole::HistoryTarget);
    pending.roles.push_back(SlotRole::History);
    if (source.arity == 0)
    {
        if (m_options.nullary == Nullary::Auxiliary)
            pending.roles.push_back(SlotRole::Auxiliary);
    }
    else
        pending.roles.insert(pending.roles.end(), source.arity, SlotRole::Argument);
    add(std::move(pending));
}

void Catalog::add_numeric(u32 function)
{
    const DomainSignature::Function& source = m_domain.functions[function];
    Pending pending;
    pending.numeric = true;
    pending.relation.name = "[num]" + source.name;
    pending.relation.lane = Lane::Numeric;
    pending.relation.function = static_cast<i32>(function);
    pending.relation.logical_arity = source.arity;
    if (source.arity == 0)
    {
        if (m_options.nullary != Nullary::Arity0)
            pending.roles.push_back(SlotRole::Auxiliary);
    }
    else
        pending.roles.assign(source.arity, SlotRole::Argument);
    add(std::move(pending));
}

void Catalog::build_flat(u32 predicate, bool state_relation, bool top)
{
    const DomainSignature::Predicate& source = m_domain.predicates[predicate];
    const FlatOptions& o = m_options;
    if (state_relation)
        add_predicate(predicate, state_lane(source.kind), key(), {});
    if (!top)
        for (u32 level = 0; level <= o.max_goal_level; ++level)
        {
            const GoalClasses nodes = goal_nodes(o, level == 0 ? NodeKind::Goal : NodeKind::Subgoal).nodes;
            const SlotRole node = level == 0 ? SlotRole::GoalTarget : SlotRole::SubgoalTarget;
            for (i8 sign : {i8{1}, i8{-1}})
                for (GoalDerivation derivation : o.goal_derivations.members())
                {
                    const bool plain = derivation == GoalDerivation::Plain;
                    // the literals of a static predicate never change
                    if (source.kind == PredicateKind::Static && (derivation == GoalDerivation::AddedSatisfied ||
                                                                 derivation == GoalDerivation::AddedUnsatisfied))
                        continue;
                    Key goal = key(sign, static_cast<u8>(level));
                    if (!plain)
                        goal.derivation = derivation;
                    // the relation carries the nodes of its literals when every one of them has a node
                    const bool carries = nodes != 0 && (o.goal_node_in == GoalNodeIn::Plain
                                                            ? plain
                                                            : (goal_classes(derivation) & ~nodes) == 0);
                    const Lane lane = plain ? Lane::Goal : Lane::GoalDerivation;
                    if (carries)
                        add_predicate(predicate, lane, goal, {node});
                    else
                        add_predicate(predicate, lane, goal, {});
                }
        }
    for (i8 sign : {i8{1}, i8{-1}})
    {
        const Key hist = key(sign, {}, {}, "[hist]");
        if (names_node(o, NodeKind::History))
            add_predicate(predicate, Lane::History, hist, {SlotRole::HistoryTarget, SlotRole::History});
        else
            add_predicate(predicate, Lane::History, hist, {SlotRole::History});
    }
}

void Catalog::build_horizon(u32 predicate, bool state_relation, bool top)
{
    const DomainSignature::Predicate& source = m_domain.predicates[predicate];
    const FlatOptions& o = m_options;
    const bool delta = o.horizon.mode == HorizonMode::Delta;
    const bool root_slot = o.horizon.root != RootPolicy::Exclude;
    const bool split = o.horizon.mode == HorizonMode::Full && !root_slot;
    // The atoms a delta node adds and deletes only exist for predicates that change.
    const bool changing = source.kind != PredicateKind::Static;
    // The relations of the root carry a state slot unless the root is excluded; those of a candidate node always do. A
    // goal relation has the node of its literal next, when every literal that it can list has one.
    auto add_slots = [&](Lane lane, const Key& key, bool state)
    {
        const bool subgoal = key.level.value_or(0) != 0;
        const SlotRole node = subgoal ? SlotRole::SubgoalTarget : SlotRole::GoalTarget;
        const GoalClasses nodes = key.level ? goal_nodes(o, subgoal ? NodeKind::Subgoal : NodeKind::Goal).nodes : 0;
        const GoalClasses listed =
            horizon_goals(o.horizon, key.derivation.value_or(GoalDerivation::Plain), key.anchored).listed;
        const bool carries = nodes != 0 && (listed & ~nodes) == 0;
        if (state && carries)
            add_predicate(predicate, lane, key, {SlotRole::State, node});
        else if (state)
            add_predicate(predicate, lane, key, {SlotRole::State});
        else if (carries)
            add_predicate(predicate, lane, key, {node});
        else
            add_predicate(predicate, lane, key, {});
    };
    auto add_root = [&](Lane lane, const Key& key) { add_slots(lane, key, root_slot); };
    auto add_candidate = [&](Lane lane, const Key& key) { add_slots(lane, key, true); };

    if (state_relation)
    {
        add_root(state_lane(source.kind), key());
        // the static atoms are the root's alone: no node has a relation of them
        if (split && changing)
            add_candidate(state_lane(source.kind), key(0, {}, {}, {}, true));
    }
    if (top)
        return;
    for (i8 sign : {i8{1}, i8{-1}})
        for (u32 level = 0; level <= o.max_goal_level; ++level)
        {
            Key goal = key(sign, static_cast<u8>(level));
            if (o.goal_derivations.contains(GoalDerivation::Plain))
                add_root(Lane::Goal, goal);
            for (GoalDerivation derivation : {GoalDerivation::Satisfied, GoalDerivation::Unsatisfied})
            {
                if (!o.goal_derivations.contains(derivation))
                    continue;
                goal.derivation = derivation;
                add_root(Lane::GoalSatisfaction, goal);
                // the root alone lists the goals that do not hold, unless the options ask for them at every state
                if (split && (derivation == GoalDerivation::Satisfied ||
                              o.horizon.unsatisfied_at == UnsatisfiedAt::States))
                {
                    Key anchored = goal;
                    anchored.anchored = true;
                    add_candidate(Lane::GoalSatisfaction, anchored);
                }
            }
            for (GoalDerivation derivation : {GoalDerivation::AddedSatisfied, GoalDerivation::AddedUnsatisfied})
                if (o.goal_derivations.contains(derivation) && changing)
                {
                    goal.derivation = derivation;
                    add_candidate(Lane::GoalSatisfaction, goal);
                }
        }
    if (!delta)
        return;
    // A delta horizon also lists the atoms a node adds (+) and deletes (-) relative to its root, for the predicates that
    // change. The goal literals they satisfy are the added-satisfaction relations above.
    if (changing)
        for (i8 sign : {i8{1}, i8{-1}})
            add_candidate(state_lane(source.kind), key(sign));
}

void Catalog::build()
{
    const FlatOptions& o = m_options;
    const bool horizon = o.horizon.mode != HorizonMode::None;
    for (u32 predicate = 0; predicate < m_domain.predicates.size(); ++predicate)
    {
        const DomainSignature::Predicate& source = m_domain.predicates[predicate];
        // under Domain the helpers that normalization introduced have no relation of any lane
        if ((source.arity == 0 && o.nullary == Nullary::Omit) || (source.name == "=" && !o.equality) ||
            (source.compiled && o.include_derived == DerivedRelations::Domain))
            continue;
        const bool state_relation = !(source.kind == PredicateKind::Static && !o.include_static) &&
                                    !(source.kind == PredicateKind::Derived && o.include_derived == DerivedRelations::None);
        const bool top = detail::is_top_type(source.name);
        if (horizon)
            build_horizon(predicate, state_relation, top);
        else
            build_flat(predicate, state_relation, top);
    }
    if (o.include_actions || o.history_actions)
    {
        // Schemas of one name and arity (the front end splits an action with a disjunctive precondition) share a
        // relation; a name with several arities gets one relation per arity, named `name#arity`.
        std::unordered_map<std::string_view, std::set<u32>> arities;
        for (const DomainSignature::ActionSchema& source : m_domain.schemas)
            arities[source.name].insert(source.arity);
        std::set<std::string> seen;
        for (u32 schema = 0; schema < m_domain.schemas.size(); ++schema)
        {
            const DomainSignature::ActionSchema& source = m_domain.schemas[schema];
            const bool split = arities[source.name].size() > 1;
            if (!seen.insert(action_relation_name(source, split)).second)
                continue;
            if (o.include_actions && (horizon || names_node(o, NodeKind::Action)))
                add_action(schema, split, {horizon ? SlotRole::State : SlotRole::Action});
            else if (o.include_actions)
                add_action(schema, split, {});
            if (o.history_actions)
                add_history_action(schema, split);
        }
    }
    if (o.history_order)
    {
        Pending next;
        next.relation.name = "_hist_next_";
        next.relation.lane = Lane::History;
        next.roles = {SlotRole::History, SlotRole::History};
        add(std::move(next));
    }
    if (o.include_numeric && !horizon)
        for (u32 f = 0; f < m_domain.functions.size(); ++f)
            if (m_domain.functions[f].kind == DomainSignature::FunctionKind::Fluent)
                add_numeric(f);
    if (o.horizon.parent_relation)
    {
        Pending parent;
        parent.relation.name = "_parent_";
        parent.relation.lane = Lane::Parent;
        parent.roles = {SlotRole::State, SlotRole::State};
        add(std::move(parent));
    }
    for (const auto& [enabled, name, lane] : {std::tuple{o.horizon.sibling_relation, "_sibling_", Lane::Sibling},
                                              std::tuple{o.horizon.cousin_relation, "_cousin_", Lane::Cousin}})
        if (enabled)
        {
            Pending kin;
            kin.relation.name = name;
            kin.relation.lane = lane;
            kin.roles = {SlotRole::State, SlotRole::State};
            add(std::move(kin));
        }
}

}

DomainSignature DomainSignature::of(const rl::TaskTable& table)
{
    DomainSignature domain;
    if (table.size() != 0)
    {
        const auto functions_of = [](const formalism::TaskData& data)
        {
            std::vector<Function> out;
            for (const formalism::Function& function : data.functions)
                out.push_back({std::string(data.str(function.name)), function.arity,
                               function.kind == formalism::FuncKind::Fluent      ? FunctionKind::Fluent
                               : function.kind == formalism::FuncKind::Auxiliary ? FunctionKind::Auxiliary
                                                                                 : FunctionKind::Static});
            return out;
        };
        const auto same = [](const Function& a, const Function& b)
        { return a.name == b.name && a.arity == b.arity && a.kind == b.kind; };
        domain.functions = functions_of(table.instance(0).task->data());
        for (u32 i = 1; i < table.size(); ++i)
        {
            const std::vector<Function> other = functions_of(table.instance(i).task->data());
            if (!std::ranges::equal(domain.functions, other, same))
                invalid("instance " + std::to_string(i) + " does not declare the numeric functions of instance 0");
        }
    }
    const auto& names = table.predicate_names();
    for (u32 p = 0; p < table.num_domain_predicates(); ++p)
    {
        const i32 code = table.predicate_kinds()[p];
        Predicate predicate;
        predicate.name = names[p];
        predicate.arity = table.predicate_arities()[p];
        predicate.kind = code == rl::k_pred_static ? PredicateKind::Static
                         : code == rl::k_pred_fluent ? PredicateKind::Fluent
                                                     : PredicateKind::Derived;
        predicate.compiled = table.predicate_compiled()[p] != 0;
        domain.predicates.push_back(std::move(predicate));
    }
    // the actions: a probabilistic task's outcomes are no relations of their own
    for (u32 s = 0; s < table.num_actions(); ++s)
        domain.schemas.push_back({table.schema_names()[s], table.schema_arities()[s]});
    for (u32 i = 0; i < table.size() && domain.constants_fault.empty(); ++i)
    {
        const formalism::TaskData& data = table.instance(i).task->data();
        const std::string instance = "instance " + std::to_string(i);
        if (!data.constants_recorded)
        {
            domain.constants_fault = instance + " does not record them (it was read from a task text without a section "
                                                "of the constants): load the task from PDDL, or from a text written by "
                                                "Task.to_text of the task from PDDL";
            break;
        }
        std::vector<std::string> constants;
        for (const formalism::Object& object : data.objects)
            if (object.constant)
                constants.emplace_back(data.str(object.name));
        if (i == 0)
            domain.constants = std::move(constants);
        else if (constants.size() != domain.constants.size())
            domain.constants_fault = instance + " has " + std::to_string(constants.size()) + " constant" +
                                     (constants.size() == 1 ? "" : "s") + " and instance 0 has " +
                                     std::to_string(domain.constants.size());
        else if (const auto [a, b] = std::ranges::mismatch(constants, domain.constants); a != constants.end())
            domain.constants_fault = "constant " + std::to_string(a - constants.begin()) + " of " + instance + " is '" +
                                     *a + "' and that of instance 0 is '" + *b +
                                     "': the instances of a table have the same constants in the same order";
    }
    if (!domain.constants_fault.empty())
        domain.constants.clear();
    return domain;
}

std::string goal_relation_name(std::string_view predicate, bool negative, u32 level)
{
    return std::string(negative ? "[-]" : "[+]").append(predicate).append(k_level_suffix.at(level));
}

std::string_view to_string(Lane lane) noexcept
{
    switch (lane)
    {
    case Lane::Fluent: return "fluent";
    case Lane::Static: return "static";
    case Lane::Derived: return "derived";
    case Lane::Goal: return "goal";
    case Lane::GoalDerivation: return "goal_derivation";
    case Lane::GoalSatisfaction: return "goal_satisfaction";
    case Lane::History: return "history";
    case Lane::Action: return "action";
    case Lane::Parent: return "parent";
    case Lane::Sibling: return "sibling";
    case Lane::Cousin: return "cousin";
    case Lane::Numeric: return "numeric";
    case Lane::Custom: return "custom";
    }
    return "";
}

std::shared_ptr<const EncodingSchema> EncodingSchema::create(const rl::TaskTable& table, const FlatOptions& options)
{
    return create(DomainSignature::of(table), options);
}

/// The steps of building a schema that the built-in catalog and a custom schema share.
struct SchemaBuilder
{
    static void check_domain(const DomainSignature& domain, const FlatOptions& options)
    {
        {
            std::unordered_set<std::string_view> seen;
            for (const auto& predicate : domain.predicates)
                if (!seen.insert(predicate.name).second)
                    invalid("the domain has two predicates named '" + predicate.name + "'");
        }
        if (options.horizon.mode != HorizonMode::None &&
            std::ranges::any_of(domain.functions,
                                [](const auto& f) { return f.kind == DomainSignature::FunctionKind::Fluent; }))
            invalid("horizon encodings do not encode numeric functions");
        std::unordered_set<std::string_view> seen;
        for (const auto& function : domain.functions)
            if (!seen.insert(function.name).second)
                invalid("the domain has two functions named '" + function.name + "'");
    }

    /// Sorts the relations (numeric ones last) and fills everything of the schema but the fingerprint and the
    /// implicit entity rule.
    static void assemble(EncodingSchema& schema, const DomainSignature& domain, std::vector<Pending> pending,
                         std::vector<u8> custom = {});
    static void set_role_names(EncodingSchema& schema);
    static void hash_legacy(EncodingSchema& schema, const DomainSignature& domain);
    static std::shared_ptr<const EncodingSchema> bind(const DomainSignature& domain,
                                                      const std::shared_ptr<const SpecProgram>& program,
                                                      const PhysicalOptions& physical);
};

std::shared_ptr<const EncodingSchema> EncodingSchema::create(const DomainSignature& domain, const FlatOptions& options)
{
    std::shared_ptr<EncodingSchema> schema(new EncodingSchema);
    schema->m_options = normalized(options);
    SchemaBuilder::check_domain(domain, schema->m_options);
    Catalog catalog(domain, schema->m_options);
    catalog.build();
    SchemaBuilder::assemble(*schema, domain, catalog.take());
    SchemaBuilder::set_role_names(*schema);
    const FlatOptions& o = schema->m_options;
    schema->m_implicit_entities = o.entity_arrays == EntityArrays::Auto && only_objects(o) && !o.history &&
                                  o.horizon.mode == HorizonMode::None;
    SchemaBuilder::hash_legacy(*schema, domain);
    return schema;
}

void SchemaBuilder::assemble(EncodingSchema& target, const DomainSignature& domain, std::vector<Pending> pending,
                             std::vector<u8> custom)
{
    EncodingSchema* schema = &target;
    custom.resize(pending.size(), 0);
    std::vector<u32> order(pending.size());
    for (u32 k = 0; k < order.size(); ++k)
        order[k] = k;
    std::ranges::sort(order, {}, [&](u32 k) { return std::tie(pending[k].numeric, pending[k].relation.name); });
    for (usize i = 1; i < order.size(); ++i)
    {
        const Pending& a = pending[order[i - 1]];
        const Pending& b = pending[order[i]];
        if (a.relation.name != b.relation.name)
            continue;
        if (custom[order[i - 1]] != custom[order[i]])
            invalid("the relation name '" + b.relation.name + "' of the definition is also the name of a relation of "
                    "its preset");
        invalid("two relations are named '" + b.relation.name + "'");
    }
    {
        std::vector<Pending> sorted;
        sorted.reserve(pending.size());
        for (u32 k : order)
            sorted.push_back(std::move(pending[k]));
        pending = std::move(sorted);
    }

    schema->m_role_offsets.reserve(pending.size() + 1);
    schema->m_role_offsets.push_back(0);
    schema->m_first_numeric = static_cast<u32>(
        std::ranges::find_if(pending, [](const Pending& p) { return p.numeric; }) - pending.begin());
    for (Pending& entry : pending)
    {
        schema->m_roles.insert(schema->m_roles.end(), entry.roles.begin(), entry.roles.end());
        schema->m_role_offsets.push_back(static_cast<u32>(schema->m_roles.size()));
        const Relation& r = entry.relation;
        schema->m_member_names.emplace_back(r.predicate >= 0  ? domain.predicates[static_cast<u32>(r.predicate)].name
                                            : r.schema >= 0   ? domain.schemas[static_cast<u32>(r.schema)].name
                                            : r.function >= 0 ? domain.functions[static_cast<u32>(r.function)].name
                                                              : std::string());
        schema->m_relations.push_back(std::move(entry.relation));
    }
    for (const auto& action : domain.schemas)
    {
        const bool split = std::ranges::any_of(domain.schemas, [&](const auto& other)
                                               { return other.name == action.name && other.arity != action.arity; });
        if (schema->m_options.include_actions)
        {
            const std::optional<u32> id = schema->find(action_relation_name(action, split));
            schema->m_schema_relation.push_back(id ? static_cast<i32>(*id) : -1);
        }
        if (schema->m_options.history_actions)
        {
            const std::optional<u32> id = schema->find(action_relation_name(action, split) + "[hist]");
            schema->m_schema_history_relation.push_back(id ? static_cast<i32>(*id) : -1);
        }
    }
    {
        // a relation of a definition has the node of its predicate only in a slot of its own
        const auto predicate_of = [&](u32 id)
        {
            const Relation& relation = schema->m_relations[id];
            const std::span roles(schema->m_roles.data() + schema->m_role_offsets[id],
                                  schema->m_role_offsets[id + 1] - schema->m_role_offsets[id]);
            return relation.lane == Lane::Custom && !std::ranges::contains(roles, SlotRole::Predicate) ? -1
                                                                                                       : relation.predicate;
        };
        // the key of a predicate: its plain state relation, else its first relation
        std::unordered_map<i32, i32> key;
        for (u32 id = 0; id < schema->m_relations.size(); ++id)
        {
            const Relation& relation = schema->m_relations[id];
            if (predicate_of(id) < 0)
                continue;
            const auto [held, first] = key.try_emplace(relation.predicate, static_cast<i32>(id));
            if (!first && is_plain_state_relation(relation) &&
                !is_plain_state_relation(schema->m_relations[static_cast<u32>(held->second)]))
                held->second = static_cast<i32>(id);
        }
        for (u32 id = 0; id < schema->m_relations.size(); ++id)
            schema->m_virtual_key.push_back(predicate_of(id) < 0 ? -1 : key.at(predicate_of(id)));
        // the rank of a predicate: its place among the predicates that have relations, ordered by name
        std::vector<i32> predicates;
        for (const auto& [predicate, relation] : key)
            predicates.push_back(predicate);
        std::ranges::sort(predicates, {},
                          [&](i32 p) -> const std::string& { return domain.predicates[static_cast<usize>(p)].name; });
        std::unordered_map<i32, i32> rank;
        for (usize i = 0; i < predicates.size(); ++i)
            rank.emplace(predicates[i], static_cast<i32>(i));
        for (u32 id = 0; id < schema->m_relations.size(); ++id)
            schema->m_virtual_rank.push_back(predicate_of(id) < 0 ? -1 : rank.at(predicate_of(id)));
        schema->m_num_virtual_predicates = static_cast<u32>(predicates.size());
    }
    schema->m_goal_complete = std::ranges::any_of(
        schema->m_relations, [](const Relation& r)
        { return r.lane == Lane::Goal || r.lane == Lane::GoalDerivation || r.lane == Lane::GoalSatisfaction; });
    for (u32 id = 0; id < schema->m_relations.size(); ++id)
        if (schema->m_relations[id].lane == Lane::Static)
            schema->m_static_relations.push_back(id);
    schema->m_subgoals = std::ranges::any_of(
        schema->m_relations, [](const Relation& r)
        {
            return (r.lane == Lane::Goal || r.lane == Lane::GoalDerivation || r.lane == Lane::GoalSatisfaction) &&
                   r.level.value_or(0) > 0;
        });
    const FlatOptions& o = schema->m_options;
    schema->m_constants = domain.constants;
    schema->m_constants_fault = domain.constants_fault;
    schema->m_goal_nodes = o.goal_node_in == GoalNodeIn::Every && (goal_nodes(o, NodeKind::Goal).nodes != 0 ||
                                                                   goal_nodes(o, NodeKind::Subgoal).nodes != 0);
    for (const Relation& relation : schema->m_relations)
    {
        schema->m_simple_max_arity = std::max(schema->m_simple_max_arity, relation.arity);
        schema->m_argumentless_relations += relation.arity == 0 ? 1 : 0;
    }
    if (o.constant_labels)
    {
        if (!domain.constants_fault.empty())
            invalid("constant_labels needs the constants of the domain, but " + domain.constants_fault);
        schema->m_simple_constants = static_cast<u32>(domain.constants.size());
    }
}

void SchemaBuilder::hash_legacy(EncodingSchema& target, const DomainSignature& domain)
{
    EncodingSchema* schema = &target;
    const FlatOptions& o = schema->m_options;
    Hasher hasher;
    hasher.text("mymyr.encoding.schema");
    hasher.integer(k_schema_version);
    hasher.integer(static_cast<u64>(o.layout));
    hasher.integer(static_cast<u64>(o.index));
    // the options of the stored arrays are hashed only when they omit an array, so that an encoding that stores every
    // array keeps one fingerprint however it was asked for
    if (!o.emit_counts)
        hasher.text("omit relation_counts");
    if (schema->m_implicit_entities)
        hasher.text("omit entity_role, entity_ref");
    if (o.statics == Statics::Shared)
        hasher.text("shared statics");
    // Subgoal schemas hash the placement even for the default: their rows can repeat literals across levels.
    if (schema->m_subgoals || o.repeated_literals != k_default_repeated_literals)
    {
        hasher.text("repeated literals");
        hasher.integer(static_cast<u64>(o.repeated_literals));
    }
    {
        u32 groups = 0;
        for (TargetGroup group : {TargetGroup::Goal, TargetGroup::Subgoal, TargetGroup::Action, TargetGroup::History})
            groups |= names_target(o, k_group_kinds[static_cast<usize>(group)]) ? 1u << static_cast<u32>(group) : 0;
        hasher.integer(groups);
    }
    // the nodes are hashed where the groups of the targets do not determine them
    if (names_more_nodes(o))
    {
        hasher.text("nodes");
        hasher.text(to_string(o.goal_node_in));
        for (const std::vector<NodeName>* names : {&*o.nodes, &o.targets})
        {
            hasher.integer(names->size());
            for (const NodeName& name : *names)
                hasher.text(name.str());
        }
    }
    if (o.history)
    {
        hasher.text("history");
        hasher.integer(o.history_max_steps.value_or(0));  // 0 (never a limit): all steps
        // hashed only when on: the fingerprint of a schema without them does not depend on them
        if (o.history_actions)
            hasher.text("history actions");
        if (o.history_order)
            hasher.text("history order");
    }
    if (schema->stores_numeric_values())
    {
        hasher.text("numeric dtype");
        hasher.integer(static_cast<u64>(o.numeric_dtype));
    }
    hasher.integer(static_cast<u64>(o.horizon.mode));
    hasher.integer(o.horizon.mode == HorizonMode::None ? 0 : static_cast<u64>(o.horizon.root));
    if (o.horizon.mode == HorizonMode::Full && o.goal_derivations.contains(GoalDerivation::Unsatisfied) &&
        o.horizon.unsatisfied_at == UnsatisfiedAt::Root)
        hasher.text("unsatisfied goals at the root");
    if (o.outputs != Outputs{Output::Relations})
    {
        hasher.text("outputs");
        hasher.integer(o.outputs.bits());
    }
    if (o.constant_labels)
    {
        hasher.text("constant labels");
        hasher.integer(domain.constants.size());
        for (const std::string& constant : domain.constants)
            hasher.text(constant);
    }
    hasher.integer(schema->m_relations.size());
    for (u32 id = 0; id < schema->m_relations.size(); ++id)
    {
        const Relation& relation = schema->m_relations[id];
        hasher.text(relation.name);
        hasher.integer(static_cast<u64>(relation.lane));
        hasher.integer(relation.arity);
        for (SlotRole role : schema->slot_roles(id))
            hasher.integer(static_cast<u64>(role));
    }
    schema->m_fingerprint = hasher.value();
}

void SchemaBuilder::set_role_names(EncodingSchema& schema)
{
    schema.m_parts = has_goal_parts(schema.m_options);
    const auto listed = [&](std::span<const std::string_view> names, u32 basic)
    {
        const std::span<const std::string_view> all = schema.m_parts ? names : names.first(basic);
        return std::vector<std::string_view>(all.begin(), all.end());
    };
    schema.m_entity_role_names = listed(k_entity_role_names, k_basic_entity_roles);
    schema.m_slot_role_names = listed(k_slot_role_names, k_basic_slot_roles);
    schema.m_target_group_names = listed(k_target_group_names, k_basic_target_groups);
    if (!schema.m_spec)
        return;
    // A node set has an entity role per source, the name of the set unless the source has one of its own, and the slot
    // role `<set>_slot`. A role or a target group that is one of the listed names has its code: the builder has checked
    // that it says what the nodes are. The per-tuple targets of an event log's group have the entity role
    // `<group>_target` and the slot role `<group>_target_slot`. The node set of a preset's history steps and the
    // history targets have the built-in codes. The names of the definition are stored first: the views point into the
    // storage, which does not change afterwards.
    const SpecProgram& program = *schema.m_spec;
    std::set<std::string, std::less<>> entity_names, slot_names, group_names;
    const auto add = [](auto& names, const std::vector<std::string_view>& builtin, const std::string& name)
    {
        if (std::ranges::find(builtin, name) == builtin.end())
            names.insert(name);
    };
    const auto role_of = [](const SpecProgram::Collection& c, const std::string& role)
    { return role.empty() ? c.name : role; };
    for (const SpecProgram::Collection& c : program.collections)
        if (!c.history)
        {
            if (c.input != SpecProgram::k_none)
                add(entity_names, schema.m_entity_role_names, role_of(c, c.role));
            for (const SpecProgram::NodeSource& source : c.sources)
                add(entity_names, schema.m_entity_role_names, role_of(c, source.role));
            slot_names.insert(c.name + "_slot");
        }
    std::set<std::string, std::less<>> per_tuple;
    for (const SpecProgram::Relation& r : program.relations)
        if (!r.target.empty() && r.target != "history")
            per_tuple.insert(r.target);
    for (const std::string& group : per_tuple)
    {
        if (entity_names.contains(group + "_target"))
            invalid("the nodes of a set have the entity role '" + group + "_target' of the targets of the target group '" +
                    group + "': rename one of them");
        entity_names.insert(group + "_target");
        slot_names.insert(group + "_target_slot");
        group_names.insert(group);
    }
    for (const SpecProgram::Target& t : program.targets)
        add(group_names, schema.m_target_group_names, t.group);
    schema.m_role_storage.clear();
    schema.m_role_storage.reserve(entity_names.size() + slot_names.size() + group_names.size());
    const auto limit = [](std::string_view what, usize codes)
    {
        if (codes > k_max_role_codes)
            invalid("the schema has " + std::to_string(codes) + " " + std::string(what) + ", more than the " +
                    std::to_string(k_max_role_codes) + " that a u8 code holds");
    };
    limit("entity roles", schema.m_entity_role_names.size() + entity_names.size());
    limit("slot roles", schema.m_slot_role_names.size() + slot_names.size());
    limit("target groups", schema.m_target_group_names.size() + group_names.size());
    const auto append = [&](std::vector<std::string_view>& names, const std::set<std::string, std::less<>>& own)
    {
        for (const std::string& name : own)
            names.push_back(schema.m_role_storage.emplace_back(name));
    };
    append(schema.m_entity_role_names, entity_names);
    append(schema.m_slot_role_names, slot_names);
    append(schema.m_target_group_names, group_names);
    schema.m_collections.clear();
    const auto code = [](std::span<const std::string_view> names, std::string_view name)
    { return static_cast<u8>(std::ranges::find(names, name) - names.begin()); };
    for (u32 c = 0; c < program.collections.size(); ++c)
    {
        const SpecProgram::Collection& collection = program.collections[c];
        if (collection.history)
            schema.m_collections.push_back(
                {c, static_cast<u8>(EntityRole::History), static_cast<u8>(SlotRole::History)});
        else
            schema.m_collections.push_back(
                {c,
                 code(schema.m_entity_role_names,
                      role_of(collection, collection.input != SpecProgram::k_none ? collection.role
                                                                                  : collection.sources.front().role)),
                 code(schema.m_slot_role_names, collection.name + "_slot")});
    }
}

std::pair<u8, u8> EncodingSchema::target_roles(u8 group) const
{
    const auto pair = [](EntityRole entity, SlotRole slot)
    { return std::pair<u8, u8>{static_cast<u8>(entity), static_cast<u8>(slot)}; };
    switch (group)
    {
    case static_cast<u8>(TargetGroup::Goal): return pair(EntityRole::Goal, SlotRole::GoalTarget);
    case static_cast<u8>(TargetGroup::Subgoal): return pair(EntityRole::Subgoal, SlotRole::SubgoalTarget);
    case static_cast<u8>(TargetGroup::Action): return pair(EntityRole::Action, SlotRole::Action);
    case static_cast<u8>(TargetGroup::History): return pair(EntityRole::HistoryTarget, SlotRole::HistoryTarget);
    case static_cast<u8>(TargetGroup::State): return pair(EntityRole::State, SlotRole::State);
    default: break;
    }
    if (m_parts && group < k_target_group_names.size())
    {
        // the parts have the codes of their names in both tables, the atoms of the state their own slot roles
        const auto code = [](std::span<const std::string_view> names, std::string_view name)
        { return static_cast<u8>(std::ranges::find(names, name) - names.begin()); };
        const std::string_view part = k_target_group_names[group];
        const bool goal = part.starts_with("goal_"), subgoal = part.starts_with("subgoal_");
        if (goal || subgoal)
        {
            const SlotRole slot = goal ? SlotRole::GoalTarget : SlotRole::SubgoalTarget;
            // the role of the nodes that hold the whole part, else the one of its name
            const GoalNodes nodes = goal_nodes(m_options, goal ? NodeKind::Goal : NodeKind::Subgoal);
            if (!nodes.node_parts)
                return pair(goal_role(subgoal, GoalDerivation::Plain), slot);
            const GoalDerivation own = *parse_goal_derivation(part.substr(part.find('_') + 1));
            for (u32 c = 0; c < k_num_goal_classes; ++c)
                if (((nodes.nodes & goal_classes(own)) >> c) & 1u)
                    if (const GoalDerivation holder = nodes.node_part[c];
                        (goal_classes(own) & ~goal_classes(holder)) == 0)
                        return pair(goal_role(subgoal, holder), slot);
            return pair(goal_role(subgoal, own), slot);
        }
        return {code(k_entity_role_names, part), code(k_slot_role_names, std::string(part) + "_slot")};
    }
    const std::string name(m_target_group_names.at(group));
    // the group of a node set's targets: the roles of the first node cell that lists it
    for (const detail::NodeCell& cell : m_nodes.cells)
        for (u32 t = 0; t < cell.targets; ++t)
            if (m_nodes.targets[cell.first_target + t].code == group)
            {
                const u8 slot = cell.collection != detail::k_no_node_input ? m_collections[cell.collection].slot_role
                                : cell.block == static_cast<u32>(detail::NodeBlock::Goal)
                                    ? static_cast<u8>(SlotRole::GoalTarget)
                                : cell.block == static_cast<u32>(detail::NodeBlock::Subgoal)
                                    ? static_cast<u8>(SlotRole::SubgoalTarget)
                                    : static_cast<u8>(SlotRole::Action);
                return {static_cast<u8>(m_nodes.parts[cell.first_part].code), slot};
            }
    const auto code = [](std::span<const std::string_view> names, const std::string& role)
    { return static_cast<u8>(std::ranges::find(names, role) - names.begin()); };
    return {code(m_entity_role_names, name + "_target"), code(m_slot_role_names, name + "_target_slot")};
}

std::vector<u8> EncodingSchema::collection_roles(u32 collection) const
{
    std::set<u8> roles;
    for (const CustomCollection& c : m_collections)
        if (c.collection == collection)
            roles.insert(c.entity_role);
    for (const detail::NodeCell& cell : m_nodes.cells)
        if (cell.collection == collection)
            for (u32 k = 0; k < cell.parts; ++k)
                roles.insert(m_nodes.parts[cell.first_part + k].code);
    return {roles.begin(), roles.end()};
}

std::vector<u8> EncodingSchema::target_entity_roles() const
{
    std::set<u8> roles;
    for (u8 group = 0; group < static_cast<u8>(m_target_group_names.size()); ++group)
        if (group != static_cast<u8>(TargetGroup::State))
            roles.insert(target_roles(group).first);
    for (const detail::NodeCell& cell : m_nodes.cells)
        for (u32 k = 0; k < cell.parts && cell.targets != 0; ++k)
            roles.insert(m_nodes.parts[cell.first_part + k].code);
    return {roles.begin(), roles.end()};
}

ActionCosts EncodingSchema::action_costs(std::span<const u32> arities) const
{
    // the cheapest way to count the rows of each schema: a node, else its widest tuple
    struct Cost
    {
        bool node = false;
        u32 args = 0, rows = 0;
    };
    std::vector<Cost> costs(arities.size());
    const auto read = [&](std::span<const u32> schemas, bool node, u32 args)
    {
        const Cost cost{node, node ? 0 : args, static_cast<u32>(schemas.size())};
        for (const u32 s : schemas)
        {
            Cost& c = costs.at(s);
            if (node || args != 0)
                if (std::tuple(node, cost.args, c.rows) > std::tuple(c.node, c.args, cost.rows))
                    c = cost;
        }
    };
    if (m_options.include_actions)
    {
        std::map<i32, std::vector<u32>> preset;
        for (u32 s = 0; s < m_schema_relation.size(); ++s)
            if (m_schema_relation[s] >= 0)
                preset[m_schema_relation[s]].push_back(s);
        for (const auto& [id, schemas] : preset)
            read(schemas, names_node(m_options, NodeKind::Action), relation(static_cast<u32>(id)).arity);
    }
    for (const detail::NodeCell& cell : m_nodes.cells)
        if (cell.kind == static_cast<u32>(detail::NodeCellKind::Actions) &&
            cell.block == static_cast<u32>(detail::NodeBlock::Own))
            read(std::span(m_nodes.schemas).subspan(cell.a, cell.b - cell.a), true, 0);
    for (const CustomRelation& r : m_custom)
        if (m_spec->operators[r.producer].op == SpecOp::Actions)
            read(r.schemas, false, static_cast<u32>(r.slots.size()));
    ActionCosts out;
    for (usize s = 0; s < costs.size(); ++s)
    {
        const Cost& c = costs[s];
        out.rows = std::max(out.rows, c.rows);
        if (!c.node && arities[s] == 0)
        {
            ++out.graph_rows;
            continue;
        }
        const u32 args = c.node ? 0u : std::max(c.args, 1u);
        out.entities = out.entities || c.node || c.args == 0;
        if (args != 0)
            out.args = out.args == 0 ? args : std::min(out.args, args);
    }
    return out;
}

SlotGroup slot_group(const FlatOptions& options, ProjectionKind kind, u32 arity, Nullary nullary)
{
    SlotGroup group;
    group.predicate = kind == ProjectionKind::PredicateSlots && options.predicate_virtual_nodes;
    if (arity != 0)
        group.arguments = arity;
    else
    {
        group.omitted = nullary == Nullary::Omit;
        group.auxiliary = nullary == Nullary::Auxiliary;
    }
    return group;
}

namespace
{
/// The target group code, entity role code and slot role of the per-tuple targets of group `group` in `schema`.
struct TargetCodes
{
    u8 group, entity_role;
    SlotRole slot_role;
};
TargetCodes target_codes(const EncodingSchema& schema, const std::string& group)
{
    const auto names = schema.target_group_names();
    const u8 code = static_cast<u8>(std::ranges::find(names, group) - names.begin());
    const auto [entity_role, slot_role] = schema.target_roles(code);
    return {code, entity_role, static_cast<SlotRole>(slot_role)};
}

std::string member_name(const std::vector<NameToken>& tokens, const detail::FamilyMember& m)
{
    std::string name;
    for (const NameToken& t : tokens)
        switch (t.kind)
        {
        case NameToken::Kind::Text: name += t.text; break;
        case NameToken::Kind::Name: name += m.name; break;
        case NameToken::Kind::QualifiedName: name += m.qualified; break;
        case NameToken::Kind::Arity: name += std::to_string(m.arity); break;
        }
    return name;
}
}  // namespace

std::vector<BoundRelation> bind_relations(const DomainSignature& domain, const SpecProgram& program,
                                          const FlatOptions& options, const EncodingSchema& schema,
                                          std::span<const CustomCollection> collections, detail::NodeBinder* nodes)
{
    using detail::FamilyMember;
    const detail::Resolver resolver(domain, program);
    std::vector<BoundRelation> out;
    std::unordered_map<std::string, std::string> origin;  // the relation names so far, and what declared them
    for (u32 r = 0; r < program.relations.size(); ++r)
    {
        const SpecProgram::Relation& relation = program.relations[r];
        const SpecProgram::Operator& op = program.operators[relation.producer];
        const std::string what = "relation " + relation.name;
        const bool actions =
            op.op == SpecOp::ItemActions || op.op == SpecOp::Actions || op.op == SpecOp::DistinctActions;
        const bool facts = detail::reads_facts(op.op), literals = op.op == SpecOp::ItemLiterals;
        const std::span<const SpecProgram::Projection> slots =
            std::span(program.projections).subspan(relation.first_projection, relation.slots);
        // the facts of one mask, or of two states, are read by operators of their own unless a slot is more than an
        // object of the item: such a slot follows the rules of the node cells
        const bool expression =
            facts && (op.op == SpecOp::Expression ||
                      std::ranges::any_of(slots,
                                          [&](const SpecProgram::Projection& p)
                                          {
                                              return p.kind == ProjectionKind::Node ||
                                                     p.kind == ProjectionKind::RowObject ||
                                                     (nodes && nodes->is_named(p, relation.producer)) ||
                                                     (p.kind == ProjectionKind::Entity && !literals) ||
                                                     (p.kind == ProjectionKind::Entity &&
                                                      program.collections[p.collection].input == SpecProgram::k_none) ||
                                                     (p.kind == ProjectionKind::PredicateSlots && !literals) ||
                                                     (p.kind == ProjectionKind::Arguments && p.nullary);
                                          }));
        // the members: one per family member, or the one relation of a concrete operator
        std::vector<FamilyMember> members = resolver.members(relation.producer);
        if (!facts && !actions)
            members.push_back({});
        for (const FamilyMember& m : members)
        {
            BoundRelation b;
            b.relation.name = relation.name_template.empty() ? relation.name : member_name(relation.name_template, m);
            b.relation.lane = Lane::Custom;
            b.custom.relation = r;
            b.custom.producer = relation.producer;
            if (literals || op.op == SpecOp::Expression)
            {
                const DomainSignature::Predicate& p = domain.predicates[static_cast<u32>(m.predicate)];
                b.relation.sign = static_cast<i8>(op.sign);
                b.relation.predicate = m.predicate;
                b.relation.compiled = p.compiled;
                b.custom.predicate = m.predicate;
                b.custom.kind = p.kind;
            }
            if (facts && op.family != SpecProgram::k_none)
            {
                // the member's facts: the executor reads its slots like those of the member's own view
                b.custom.predicate = m.predicate;
                b.custom.kind = domain.predicates[static_cast<u32>(m.predicate)].kind;
            }
            if (expression)
                b.custom.expression = nodes->expression(resolver.facts(relation.producer, m), m.predicate);
            if (actions)
            {
                b.relation.schema = static_cast<i32>(m.schemas.front());
                b.custom.schemas = m.schemas;
            }
            bool omitted = false;
            if (!relation.target.empty())
            {
                const TargetCodes t = target_codes(schema, relation.target);
                b.roles.push_back(t.slot_role);
                b.custom.slots.push_back({detail::k_slot_target, t.group, t.entity_role, 0});
            }
            u32 arguments = 0;
            const auto set_role = [&](const SpecProgram::Projection& p)
            {
                return !p.preset                        ? static_cast<SlotRole>(collections[p.collection].slot_role)
                       : *p.preset == NodeKind::Goal    ? SlotRole::GoalTarget
                       : *p.preset == NodeKind::Subgoal ? SlotRole::SubgoalTarget
                                                        : SlotRole::Action;
            };
            for (const SpecProgram::Projection& p : slots)
            {
                if (nodes && nodes->is_named(p, relation.producer))
                {
                    b.roles.push_back(set_role(p));
                    b.custom.slots.push_back({detail::k_slot_named, nodes->name(p, relation.producer, m, what), 0, 0});
                    continue;
                }
                switch (p.kind)
                {
                case ProjectionKind::Ref:
                case ProjectionKind::RefItem: break;
                case ProjectionKind::RowObject:
                    b.roles.push_back(SlotRole::Argument);
                    b.custom.slots.push_back({detail::k_slot_row_object, p.column, p.field,
                                              program.inputs[p.input].fields[p.field].arity});
                    ++arguments;
                    break;
                case ProjectionKind::Object:
                    b.roles.push_back(SlotRole::Argument);
                    b.custom.slots.push_back({detail::k_slot_object, p.column, 0, 0});
                    ++arguments;
                    break;
                case ProjectionKind::Entity:
                    b.roles.push_back(static_cast<SlotRole>(collections[p.collection].slot_role));
                    if (program.collections[p.collection].input != SpecProgram::k_none)
                        b.custom.slots.push_back({detail::k_slot_entity, 0, p.collection, static_cast<u32>(p.position)});
                    else
                        b.custom.slots.push_back({detail::k_slot_row_node, nodes->row_cell(p.collection, op.input), 0,
                                                  static_cast<u32>(p.position)});
                    break;
                case ProjectionKind::Node:
                {
                    const std::optional<u32> cell = nodes->cell(p, relation.producer, m, what);
                    if (!cell)
                    {
                        omitted = true;
                        break;
                    }
                    b.roles.push_back(set_role(p));
                    b.custom.slots.push_back({detail::k_slot_node, *cell, 0, 0});
                    break;
                }
                case ProjectionKind::Arguments:
                case ProjectionKind::PredicateSlots:
                case ProjectionKind::BindingSlots:
                {
                    // the arguments of a nullary atom are none unless the slots say what they are
                    const Nullary nullary = p.nullary ? *p.nullary
                                            : p.kind == ProjectionKind::Arguments ? Nullary::Arity0
                                                                                  : options.nullary;
                    const SlotGroup group = slot_group(options, p.kind, m.arity, nullary);
                    omitted = omitted || group.omitted;
                    if (group.predicate)
                    {
                        b.roles.push_back(SlotRole::Predicate);
                        b.custom.slots.push_back({detail::k_slot_predicate, 0, 0, 0});
                    }
                    for (u32 a = 0; a < group.arguments; ++a)
                    {
                        b.roles.push_back(SlotRole::Argument);
                        b.custom.slots.push_back({detail::k_slot_object, a, 0, 0});
                    }
                    if (group.auxiliary)
                    {
                        b.roles.push_back(SlotRole::Auxiliary);
                        b.custom.slots.push_back({detail::k_slot_auxiliary, 0, 0, 0});
                    }
                    arguments += p.kind == ProjectionKind::Arguments ? m.arity : 0u;
                    break;
                }
                }
            }
            if (omitted)
                continue;
            // the arguments of literals and actions are their own, however many slots repeat them
            const bool grouped = std::ranges::any_of(slots,
                                                     [](const SpecProgram::Projection& p)
                                                     {
                                                         return p.kind == ProjectionKind::PredicateSlots ||
                                                                p.kind == ProjectionKind::BindingSlots;
                                                     });
            b.relation.logical_arity = grouped ? m.arity : arguments;
            b.relation.arity = static_cast<u32>(b.roles.size());
            const std::string declared =
                relation.name_template.empty()
                    ? "the relation '" + relation.name + "'"
                    : "the relation template '" + relation.name + "' for '" + (actions ? m.qualified : m.name) + "'";
            const auto [held, fresh] = origin.try_emplace(b.relation.name, declared);
            if (!fresh)
                invalid("two relations are named '" + b.relation.name + "': " + held->second + " and " + declared);
            out.push_back(std::move(b));
        }
    }
    return out;
}

namespace
{
/// The options of a custom schema without a preset: no relation family of the built-in catalog, the nullary policy of
/// the definition and the subgoal levels it reads. A literal that several levels have is then at each of them.
FlatOptions no_preset_options(const SpecProgram* program = nullptr)
{
    FlatOptions o;
    if (program)
    {
        o.nullary = program->nullary;
        o.max_goal_level = program->subgoal_levels();
        if (o.max_goal_level != 0)
            o.repeated_literals = RepeatedLiterals::Every;
    }
    o.goal_derivations = {};
    o.nodes = std::vector{NodeName{NodeKind::Object}};
    o.include_static = false;
    o.include_derived = DerivedRelations::None;
    o.include_numeric = false;
    o.include_actions = false;
    return o;
}
}  // namespace

std::shared_ptr<const EncodingSchema> SchemaBuilder::bind(const DomainSignature& domain,
                                                          const std::shared_ptr<const SpecProgram>& program,
                                                          const PhysicalOptions& physical)
{
    std::shared_ptr<EncodingSchema> schema(new EncodingSchema);
    schema->m_spec = program;
    if (physical.outputs != Outputs{Output::Relations})
        invalid("a custom schema stores the relation arrays only: outputs=('relations',)");
    if (physical.statics == Statics::Shared)
        invalid("a custom schema repeats the static tuples in every graph: statics='repeat'");
    if (physical.constant_labels)
        invalid("a custom schema has no constant_labels, which are node labels of the Simple graph: declare a relation "
                "that holds the constant");
    schema->m_options = with_physical(
        program->preset ? normalized(*program->preset) : no_preset_options(program.get()), physical);
    const FlatOptions& o = schema->m_options;
    if (o.horizon.mode != HorizonMode::None)
        invalid("a custom schema encodes single states: extend a preset without a horizon");
    if (schema->reads_previous())
        for (const SpecProgram::Input& in : program->inputs)
            if (in.name == "previous" || in.name == "previous_derived")
                invalid("the input '" + in.name + "' is named like the operand of the previous state, which the "
                        "definition reads: rename it");
    if (program->subgoal_levels() > o.max_goal_level)
        invalid("the definition reads subgoal level " + std::to_string(program->subgoal_levels()) +
                ", and its preset has max_goal_level=" + std::to_string(o.max_goal_level));
    for (const SpecProgram::Collection& c : program->collections)
    {
        const SpecProgram::CollectionArrays arrays = c.arrays();
        usize longest = std::max(arrays.offsets.size(), arrays.entity.size());
        for (const std::string& f : arrays.fields)
            longest = std::max(longest, f.size());
        if (longest > rl::ArrayName::k_capacity)
            invalid("the arrays of the node set '" + c.name + "' are named '" + c.name +
                    "_<output>', and a batch's array names have at most " +
                    std::to_string(rl::ArrayName::k_capacity) + " characters: a shorter set or field name");
    }
    check_domain(domain, o);

    std::vector<Pending> pending;
    if (program->preset)
    {
        Catalog catalog(domain, o);
        catalog.build();
        pending = catalog.take();
        if (std::ranges::any_of(pending, [](const Pending& p) { return p.numeric; }))
            invalid("a custom schema has no numeric relations: extend a preset with include_numeric=False");
    }
    const usize preset_relations = pending.size();

    // the operators, resolved against the domain
    std::unordered_map<std::string_view, u32> by_name;
    for (u32 p = 0; p < domain.predicates.size(); ++p)
        by_name.emplace(domain.predicates[p].name, p);
    const auto kind_name = [](PredicateKind kind)
    { return kind == PredicateKind::Static ? "static" : kind == PredicateKind::Fluent ? "fluent" : "derived"; };
    schema->m_resolved.resize(program->operators.size());
    for (u32 k = 0; k < program->operators.size(); ++k)
    {
        const SpecProgram::Operator& op = program->operators[k];
        ResolvedFacts& out = schema->m_resolved[k];
        // a family's facts have no single predicate: each member's relation resolves its own (CustomRelation), and
        // the declaration has refused the members a family's view cannot read (static or derived slots of state
        // words, the static rows of a difference or intersection)
        if (op.family != SpecProgram::k_none)
            continue;
        if (op.op == SpecOp::StateFacts || op.op == SpecOp::InputFacts)
        {
            const auto found = by_name.find(op.predicate);
            if (found == by_name.end())
                invalid("the definition reads " + op.key + ", but the domain has no predicate '" + op.predicate + "'");
            const DomainSignature::Predicate& p = domain.predicates[found->second];
            if (p.arity != op.arity)
                invalid("the definition reads " + op.key + ", but the domain's predicate '" + op.predicate +
                        "' has arity " + std::to_string(p.arity));
            if (op.kind && *op.kind != p.kind)
                invalid("the definition reads " + op.key + ", but the domain's predicate '" + op.predicate + "' is " +
                        kind_name(p.kind));
            if (op.op == SpecOp::InputFacts && p.kind != PredicateKind::Fluent)
                invalid("the definition reads " + op.key + ": state words hold fluent slots, and the domain's "
                        "predicate '" + op.predicate + "' is " + kind_name(p.kind));
            out = {static_cast<i32>(found->second), p.kind};
        }
        else if (op.op == SpecOp::Difference || op.op == SpecOp::Intersection)
        {
            const ResolvedFacts a = schema->m_resolved[op.a], b = schema->m_resolved[op.b];
            if (a.kind != b.kind)
                invalid("the masks of " + op.key + " are over different slot universes: " + kind_name(a.kind) +
                        " and " + kind_name(b.kind) + " slots of '" + op.predicate + "'");
            if (a.kind == PredicateKind::Static)
                invalid("the facts of the static predicate '" + op.predicate + "' are rows, not a mask over slots: " +
                        op.key);
            out = a;
        }
    }

    // the collections' codes, then the custom relations (families expanded over the domain)
    set_role_names(*schema);
    const detail::Resolver resolver(domain, *program);
    detail::NodeBinder nodes(resolver, o, *schema);
    std::vector<BoundRelation> bound = bind_relations(domain, *program, o, *schema, schema->m_collections, &nodes);
    schema->m_nodes = nodes.take();
    std::unordered_map<std::string_view, u32> preset_names;
    for (u32 k = 0; k < pending.size(); ++k)
        preset_names.emplace(pending[k].relation.name, k);
    std::unordered_map<std::string, u32> custom_of;  // relation name -> its `bound` entry
    std::vector<u8> custom(preset_relations, 0);
    bool targets = !program->targets.empty();
    for (u32 k = 0; k < bound.size(); ++k)
    {
        BoundRelation& b = bound[k];
        if (preset_names.contains(b.relation.name))
            invalid("the relation name '" + b.relation.name + "' of the definition is also the name of a relation of "
                    "its preset");
        targets = targets || (!b.custom.slots.empty() && b.custom.slots.front().kind == detail::k_slot_target);
        custom_of.emplace(b.relation.name, k);
        pending.push_back({b.relation, b.roles, false});
        custom.push_back(1);
    }
    assemble(*schema, domain, std::move(pending), std::move(custom));
    schema->m_custom_index.assign(schema->m_relations.size(), ~u32{0});
    for (u32 id = 0; id < schema->m_relations.size(); ++id)
    {
        if (schema->m_relations[id].lane != Lane::Custom)
            continue;
        schema->m_custom_index[id] = static_cast<u32>(schema->m_custom.size());
        schema->m_custom.push_back(std::move(bound[custom_of.at(schema->m_relations[id].name)].custom));
    }
    // every entity of a graph is an object or the auxiliary entity only without node sets and per-tuple targets and
    // under the preset's rule
    schema->m_own_targets = targets;
    schema->m_goal_complete = schema->m_goal_complete || program->reads_goal() || program->subgoal_levels() != 0;
    schema->m_subgoals = schema->m_subgoals || program->subgoal_levels() != 0;
    schema->m_implicit_entities = o.entity_arrays == EntityArrays::Auto && program->collections.empty() && !targets &&
                                  only_objects(o) && !o.history;

    Hasher hasher;
    hasher.text("mymyr.encoding.custom_schema");
    hasher.integer(k_schema_version);
    hasher.integer(program->fingerprint);
    for (const ResolvedFacts& r : schema->m_resolved)
        hasher.integer(r.predicate < 0 ? 0xff : static_cast<u64>(r.kind));
    for (const auto names : {schema->entity_role_names(), schema->slot_role_names(), schema->target_group_names()})
    {
        hasher.integer(names.size());
        for (std::string_view name : names)
            hasher.text(name);
    }
    hasher.integer(schema->m_relations.size());
    for (u32 id = 0; id < schema->m_relations.size(); ++id)
    {
        const Relation& relation = schema->m_relations[id];
        hasher.text(relation.name);
        hasher.integer(static_cast<u64>(relation.lane));
        hasher.integer(relation.arity);
        for (SlotRole role : schema->slot_roles(id))
            hasher.integer(static_cast<u64>(role));
        // the slot universe of a member's literals
        if (const CustomRelation* c = schema->custom_relation(id); c && c->predicate >= 0)
            hasher.integer(static_cast<u64>(c->kind));
    }
    // the node cells: a predicate can have nodes and no relation
    if (!schema->m_nodes.cells.empty())
    {
        hasher.text("nodes");
        hasher.integer(schema->m_nodes.cells.size());
        for (const std::string& name : schema->m_nodes.names)
            hasher.text(name);
    }
    schema->m_fingerprint = hasher.value();
    return schema;
}

std::shared_ptr<const EncodingSchema> EncodingSchema::create(const DomainSignature& domain, const EncodingSpec& spec,
                                                             const PhysicalOptions& physical)
{
    const std::shared_ptr<const SpecProgram>& program = spec.program();
    if (program->is_preset())
        return create(domain, with_physical(*program->preset, physical));
    return SchemaBuilder::bind(domain, program, physical);
}

std::shared_ptr<const EncodingSchema> EncodingSchema::create(const rl::TaskTable& table, const EncodingSpec& spec,
                                                             const PhysicalOptions& physical)
{
    return create(DomainSignature::of(table), spec, physical);
}

std::shared_ptr<const EncodingSchema> EncodingSchema::rebind(const DomainSignature& domain) const
{
    return m_spec ? SchemaBuilder::bind(domain, m_spec, physical()) : create(domain, m_options);
}

std::shared_ptr<const EncodingSchema> EncodingSchema::empty(const DomainSignature& domain,
                                                            const PhysicalOptions& physical)
{
    std::shared_ptr<EncodingSchema> schema(new EncodingSchema);
    schema->m_options = with_physical(no_preset_options(), physical);
    SchemaBuilder::check_domain(domain, schema->m_options);
    SchemaBuilder::assemble(*schema, domain, {});
    SchemaBuilder::set_role_names(*schema);
    Hasher hasher;
    hasher.text("mymyr.encoding.empty_schema");
    hasher.integer(k_schema_version);
    schema->m_fingerprint = hasher.value();
    return schema;
}

const CustomRelation* EncodingSchema::custom_relation(u32 id) const
{
    if (id >= m_relations.size())
        throw std::out_of_range("mymyr: encoding: relation id out of range");
    return m_custom_index.empty() || m_custom_index[id] == ~u32{0} ? nullptr : &m_custom[m_custom_index[id]];
}

u32 EncodingSchema::find(const RelationHandle& relation) const
{
    if (!m_spec)
        invalid("the schema binds no definition with relation handles: find its relations by name");
    const u64 fingerprint = definition_fingerprint(relation);
    if (fingerprint != m_spec->fingerprint)
    {
        char text[2][17];
        std::snprintf(text[0], sizeof text[0], "%016llx", static_cast<unsigned long long>(fingerprint));
        std::snprintf(text[1], sizeof text[1], "%016llx", static_cast<unsigned long long>(m_spec->fingerprint));
        invalid("the relation handle '" + relation.key() + "' belongs to another definition (fingerprint " +
                (fingerprint == 0 ? std::string("none: it is not frozen") : std::string(text[0])) +
                ") than the schema's (" + text[1] + ")");
    }
    const std::optional<u32> id = find(relation.key());
    if (!id || m_relations[*id].lane != Lane::Custom)
        invalid("the schema has no custom relation '" + relation.key() + "'");
    return *id;
}

std::vector<std::string> EncodingSchema::simple_label_names() const
{
    std::vector<std::string> names;
    names.reserve(simple_node_labels());
    for (const std::string_view role : std::span(k_entity_role_names).first(simple_roles()))
        names.emplace_back(role);
    for (const Relation& relation : m_relations)
        names.push_back(relation.name);
    names.insert(names.end(), m_constants.begin(), m_constants.begin() + m_simple_constants);
    return names;
}

std::vector<std::string> EncodingSchema::simple_edge_label_names() const
{
    std::vector<std::string> names;
    names.reserve(simple_edge_labels());
    for (u32 k = 0; k < m_simple_max_arity; ++k)
        names.push_back(std::to_string(k));
    for (u32 k = 0; k < m_simple_max_arity; ++k)
        names.push_back(std::to_string(k) + "^-1");
    return names;
}

std::optional<u32> EncodingSchema::find(std::string_view name) const
{
    // the relations before the numeric ones, and the numeric ones, are each sorted by name
    const auto name_of = [](const Relation& r) -> std::string_view { return r.name; };
    const auto split = m_relations.begin() + m_first_numeric;
    for (const auto& [first, last] : {std::pair{m_relations.begin(), split}, std::pair{split, m_relations.end()}})
    {
        const auto it = std::ranges::lower_bound(first, last, name, {}, name_of);
        if (it != last && it->name == name)
            return static_cast<u32>(it - m_relations.begin());
    }
    return std::nullopt;
}

std::span<const SlotRole> EncodingSchema::slot_roles(u32 id) const
{
    if (id >= m_relations.size())
        throw std::out_of_range("mymyr: encoding: relation id out of range");
    return {m_roles.data() + m_role_offsets[id], m_role_offsets[id + 1] - m_role_offsets[id]};
}
}
