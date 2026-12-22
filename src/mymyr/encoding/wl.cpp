#include "mymyr/encoding/wl.hpp"

#include "encode_pass.hpp"
#include "fnv.hpp"
#include "mymyr/encoding/schema.hpp"
#include "mymyr/encoding/spec.hpp"
#include "mymyr/rl/task_arrays.hpp"
#include "wl_host.hpp"

#include <algorithm>
#include <array>
#include <utility>

namespace mymyr::encoding::wl
{
static_assert(k_auxiliary_role == static_cast<u8>(EntityRole::Auxiliary) &&
              k_virtual_role == static_cast<u8>(EntityRole::PredicateVirtual));

namespace
{
using host::invalid;
using host::MemberScratch;
using host::Outputs;
using host::with_view;

constexpr std::string_view k_goals_group = "goals";
constexpr std::string_view k_numeric_values = "numeric_values";
constexpr std::array<Lane, 13> k_lanes = {
    Lane::Fluent,  Lane::Static, Lane::Derived, Lane::Goal,    Lane::GoalDerivation, Lane::GoalSatisfaction,
    Lane::History, Lane::Action, Lane::Parent,  Lane::Sibling, Lane::Cousin,         Lane::Numeric,
    Lane::Custom};

/// The rounds of a call, whose rows are written one after the other.
constexpr u32 k_max_rounds = u32{1} << 30;

/// Whether `relation` is of the group "goals": the goal itself, in any form, without the subgoal layers.
bool is_goal(const Relation& relation)
{
    const bool lane = relation.lane == Lane::Goal || relation.lane == Lane::GoalSatisfaction ||
                      relation.lane == Lane::GoalDerivation;
    return lane && relation.level.value_or(0) == 0;
}

/// An array of a schema's batches with a value per entity of one role.
struct ValueArray
{
    std::string name, offsets, entity;
    u8 role = 0;
};

/// The entity value arrays of a schema's batches, in the order of RuleView::field and BatchView::fields.
std::vector<ValueArray> value_arrays(const EncodingSchema& schema)
{
    std::vector<ValueArray> out;
    if (schema.has_history())
        out.push_back({"history_dt", "history_offsets", "history_entity", static_cast<u8>(EntityRole::History)});
    if (schema.custom())
        for (const CustomCollection& c : schema.custom_collections())
        {
            const SpecProgram::Collection& collection = schema.spec()->collections[c.collection];
            if (collection.history && schema.has_history())
                continue;
            const SpecProgram::CollectionArrays arrays = collection.arrays();
            for (const std::string& field : arrays.fields)
                out.push_back({field, arrays.offsets, arrays.entity, c.entity_role});
        }
    return out;
}

/// What one name of `ignore` stands for.
struct Named
{
    std::vector<u32> relations;
    std::optional<std::string> value;
    bool history = false;  // the lane of the history steps
};

Named named(const EncodingSchema& schema, const std::vector<ValueArray>& values, const std::string& name)
{
    const std::string_view text = name;
    const bool as_lane = text.starts_with("lane:"), as_relation = text.starts_with("relation:"),
               as_value = text.starts_with("value:"), plain = !as_lane && !as_relation && !as_value;
    const std::string rest(text.substr(as_lane ? 5 : as_relation ? 9 : as_value ? 6 : 0));
    const auto lane = std::ranges::find(k_lanes, std::string_view(rest), [](Lane l) { return to_string(l); });
    const bool names_lane = (plain || as_lane) && (lane != k_lanes.end() || rest == k_goals_group);
    std::vector<u32> of_lane;
    std::string declared;  // the relations of a definition's own
    for (u32 r = 0; names_lane && r < schema.num_relations(); ++r)
    {
        const Relation& relation = schema.relation(r);
        if (lane != k_lanes.end() ? relation.lane == *lane : is_goal(relation))
            of_lane.push_back(r);
        if (relation.lane == Lane::Custom)
            declared += (declared.empty() ? "'" : ", '") + relation.name + "'";
    }
    // a preset may have a lane without a relation, but in a definition the name is refused: 'goals' does not reach the
    // goals that it declares
    const bool is_lane = names_lane && (!of_lane.empty() || declared.empty());
    const std::optional<u32> relation = plain || as_relation ? schema.find(rest) : std::nullopt;
    const bool is_value = (plain || as_value) && ((schema.has_numeric() && rest == k_numeric_values) ||
                                                  std::ranges::find(values, rest, &ValueArray::name) != values.end());
    std::vector<std::pair<std::string, std::string>> meanings;  // of a name without a prefix: what, and how to say it
    if (is_lane)
        meanings.emplace_back("a lane", "'lane:" + rest + "'");
    if (relation)
        meanings.emplace_back("a relation", "'relation:" + rest + "'");
    if (is_value)
        meanings.emplace_back("a value array", "'value:" + rest + "'");
    if (meanings.size() > 1)
    {
        std::string what, write;
        for (const auto& [kind, prefixed] : meanings)
        {
            what += (what.empty() ? "" : " and ") + kind;
            write += (write.empty() ? "" : " or ") + prefixed;
        }
        invalid("ignore names '" + name + "', which is " + what + ": write " + write);
    }
    if (meanings.empty() && names_lane)
        invalid("ignore names '" + name + "', a lane that no relation of the definition is in: those that it declares "
                "are in the lane 'custom', name them one by one: " + declared);
    if (meanings.empty())
    {
        std::string lanes = "'goals'", arrays;
        for (const Lane l : k_lanes)
            lanes += ", '" + std::string(to_string(l)) + "'";
        if (schema.has_numeric())
            arrays = "'" + std::string(k_numeric_values) + "'";
        for (const ValueArray& v : values)
            arrays += (arrays.empty() ? "'" : ", '") + v.name + "'";
        invalid("ignore names '" + name + "', which is " +
                (as_lane       ? "no lane"
                 : as_relation ? "no relation of the schema"
                 : as_value    ? "no value array of the schema"
                               : "neither a lane nor a relation or a value array of the schema") +
                "; the lanes are " + lanes +
                (arrays.empty() ? ", and the schema has no value arrays" : ", the value arrays " + arrays));
    }
    Named out;
    if (is_value)
        out.value = rest;
    else if (relation)
        out.relations.push_back(*relation);
    else
    {
        out.history = lane != k_lanes.end() && *lane == Lane::History;
        out.relations = std::move(of_lane);
    }
    return out;
}

i32 key_position(const EncodingSchema& schema, u32 r)
{
    const std::span<const SlotRole> roles = schema.slot_roles(r);
    const auto at = std::ranges::find(roles, SlotRole::Predicate);
    return at == roles.end() ? -1 : static_cast<i32>(at - roles.begin());
}
}  // namespace

std::string_view to_string(Neighbors value) noexcept { return value == Neighbors::Set ? "set" : "multiset"; }

u64 name_color(std::string_view kind, std::string_view name)
{
    Hasher hasher;
    hasher.integer(k_hash_version);
    hasher.text(kind);
    hasher.text(name);
    return hasher.value();
}

// ------------------------------------------------------------------------------------------------ rules

std::shared_ptr<const Rule> Rule::create(const EncodingSchema& schema, const Options& options)
{
    std::shared_ptr<Rule> rule(new Rule);
    const std::vector<ValueArray> values = value_arrays(schema);
    const u32 relations = schema.num_relations();
    std::vector<u8> used(relations, 1);
    std::vector<std::string> ignored_values;
    bool history = true;
    for (const std::string& name : options.ignore)
    {
        const Named what = named(schema, values, name);
        for (const u32 r : what.relations)
            used[r] = 0;
        if (what.value)
            ignored_values.push_back(*what.value);
        history = history && !what.history;
    }
    const auto counts = [&](std::string_view value) { return !std::ranges::contains(ignored_values, value); };

    // the objects, the steps and nodes of a history or horizon and the entities of a collection are there by
    // themselves; an entity of any other role stands for a tuple
    for (const std::string_view role : schema.entity_role_names())
        rule->m_role.push_back(name_color("role", role));
    rule->m_role_flags.assign(rule->m_role.size(), k_role_of_tuples);
    rule->m_role_flags[static_cast<u8>(EntityRole::Object)] = 0;
    rule->m_role_flags[static_cast<u8>(EntityRole::State)] = 0;
    for (const CustomCollection& c : schema.custom_collections())
        rule->m_role_flags[c.entity_role] = 0;
    rule->m_role_flags[static_cast<u8>(EntityRole::History)] = history ? 0 : k_role_of_tuples;
    for (const ValueArray& v : values)
    {
        rule->m_field.push_back(counts(v.name) ? name_color("value", v.name) : 0);
        if (rule->m_field.back() != 0)
            rule->m_role_flags[v.role] |= k_role_valued;
    }
    for (u32 c = 0; c < schema.simple_constants(); ++c)
        rule->m_constant.push_back(name_color("constant", schema.constants()[c]));

    RuleView& view = rule->m_view;
    view.first_numeric = schema.first_numeric_relation();
    for (u32 r = 0; r < relations; ++r)
    {
        const Relation& relation = schema.relation(r);
        rule->m_name.push_back(relation.name);
        rule->m_relation.push_back(name_color("relation", relation.name));
        rule->m_arity.push_back(relation.arity);
        rule->m_key_position.push_back(key_position(schema, r));
        // the tuples of a cell ascend strictly but for a definition's relations, which list what their sources give
        const bool valued = r >= view.first_numeric && counts(k_numeric_values);
        rule->m_flags.push_back(static_cast<u8>((used[r] ? k_relation_used : 0) |
                                                (relation.lane != Lane::Custom ? k_relation_distinct : 0) |
                                                (valued ? k_relation_valued : 0)));
        view.max_arity = std::max(view.max_arity, relation.arity);
        view.statics = view.statics || (used[r] && schema.shared_statics() && relation.lane == Lane::Static);
    }
    for (u64 p = 0; p < view.max_arity; ++p)
    {
        rule->m_read.push_back(hash::mix64(k_golden * (p + 1)));
        rule->m_send.push_back(hash::mix64(k_golden * (p + 257)));
    }
    view.relations = relations;
    view.constants = static_cast<u32>(rule->m_constant.size());
    view.fields = static_cast<u32>(rule->m_field.size());
    view.set = options.neighbors == Neighbors::Set;
    view.role = rule->m_role.data();
    view.role_flags = rule->m_role_flags.data();
    view.constant = rule->m_constant.data();
    view.relation = rule->m_relation.data();
    view.flags = rule->m_flags.data();
    view.arity = rule->m_arity.data();
    view.key_position = rule->m_key_position.data();
    view.field = rule->m_field.data();
    view.read = rule->m_read.data();
    view.send = rule->m_send.data();
    view.numeric = name_color("value", k_numeric_values);
    view.graph = name_color("graph", "1");
    view.node = name_color("graph", "node");
    view.tuple = name_color("graph", "tuple");
    view.stable = name_color("stable", "1");
    return rule;
}

void Rule::check_level(u32 k) const
{
    if (k < 1 || k > k_max_level)
        invalid("k must be 1, 2 or 3, got " + std::to_string(k));
    if (k == 1)
        return;
    if (m_view.set)
        invalid("neighbors='set' is for k=1, got k=" + std::to_string(k));
    for (u32 r = 0; r < m_view.relations; ++r)
        if ((m_flags[r] & k_relation_used) != 0 && m_arity[r] > k_max_tuple_places)
            invalid("the relation '" + m_name[r] + "' has " + std::to_string(m_arity[r]) + " places, k=" +
                    std::to_string(k) + " takes relations of up to " + std::to_string(k_max_tuple_places) +
                    ": leave it out with ignore=");
}

// ------------------------------------------------------------------------------------------------ batches

namespace
{
/// What a BatchArrays keeps beside the bundle.
template<class I>
struct Owned
{
    std::vector<FieldView<I>> fields;
    std::vector<u64> numeric_skip;
    std::vector<I> relation_offsets, relation_arg_offsets, relation_args;
};

ValueView values_of(const rl::ArrayInfo& info, const void* data)
{
    switch (info.dtype)
    {
        case rl::DType::I32: return {data, ValueType::I32};
        case rl::DType::I64: return {data, ValueType::I64};
        case rl::DType::F32: return {data, ValueType::F32};
        case rl::DType::F64: return {data, ValueType::F64};
        default: invalid("the values of " + info.name.str() + " are neither int32, int64, float32 nor float64");
    }
}

/// The relation arrays (graph layout) of a batch that holds the Simple graph alone: a graph's tuples are its nodes
/// behind those of its entities, relation after relation, and its first half of edges leads from the entities of the
/// tuples to them, position after position.
template<class I>
void read_simple(const EncodingSchema& schema, u64 graphs, const I* entity_offsets, const I* node_offsets,
                 const i32* node_label, const I* edge_offsets, const I* edge_source, Owned<I>& out)
{
    const u64 relations = schema.num_relations();
    const i32 first_relation = static_cast<i32>(k_entity_role_names.size());
    out.relation_offsets.assign(graphs * relations + 1, 0);
    out.relation_arg_offsets.assign(graphs * relations + 1, 0);
    u64 args = 0;
    for (u64 g = 0; g < graphs; ++g)
        args += static_cast<u64>(edge_offsets[g + 1] - edge_offsets[g]) / 2;
    out.relation_args.reserve(args);
    for (u64 g = 0; g < graphs; ++g)
    {
        const I shift = entity_offsets[g] - node_offsets[g];
        for (u64 v = static_cast<u64>(entity_offsets[g + 1] - shift); v < static_cast<u64>(node_offsets[g + 1]); ++v)
        {
            const u32 r = static_cast<u32>(node_label[v] - first_relation);
            ++out.relation_offsets[g * relations + r + 1];
            out.relation_arg_offsets[g * relations + r + 1] += static_cast<I>(schema.relation(r).arity);
        }
        const u64 first = static_cast<u64>(edge_offsets[g]);
        const u64 half = static_cast<u64>(edge_offsets[g + 1] - edge_offsets[g]) / 2;
        for (u64 e = first; e < first + half; ++e)
            out.relation_args.push_back(edge_source[e] + shift);
    }
    for (std::vector<I>* offsets : {&out.relation_offsets, &out.relation_arg_offsets})
        for (usize s = 1; s < offsets->size(); ++s)
            (*offsets)[s] += (*offsets)[s - 1];
}
}  // namespace

BatchArrays BatchArrays::of(const rl::ArrayBundle& arrays, const EncodingSchema& schema)
{
    BatchArrays out;
    const auto info = [&](std::string_view name) -> const rl::ArrayInfo&
    {
        const rl::ArrayInfo* a = arrays.find(name);
        if (!a)
            invalid("the batch has no " + std::string(name));
        return *a;
    };
    const auto data = [&](std::string_view name) { return arrays.data(info(name)); };
    out.index = schema.options().index;
    out.graphs = static_cast<u64>(arrays.scalar("num_graphs"));
    out.graph_extent = info("num_objects").elements();
    const auto fill = [&]<class I>(BatchView<I>& v)
    {
        const auto indices = [&](std::string_view name) { return static_cast<const I*>(data(name)); };
        const auto owned = std::make_shared<Owned<I>>();
        const bool simple = !schema.emits_relations();
        v.graphs = out.graphs;
        v.relations = schema.num_relations();
        v.relation_major = !simple && schema.options().layout == Layout::Relation;
        v.num_objects = indices("num_objects");
        v.entity_offsets = indices("entity_offsets");
        if (simple)
        {
            read_simple(schema, v.graphs, v.entity_offsets, indices("node_offsets"),
                        static_cast<const i32*>(data("node_label")), indices("edge_offsets"), indices("edge_index"),
                        *owned);
            v.relation_offsets = owned->relation_offsets.data();
            v.relation_arg_offsets = owned->relation_arg_offsets.data();
            v.relation_args = owned->relation_args.data();
        }
        else
        {
            v.relation_offsets = indices("relation_offsets");
            v.relation_arg_offsets = indices("relation_arg_offsets");
            v.relation_args = indices("relation_args");
        }
        out.entities = static_cast<u64>(v.entity_offsets[v.graphs]);
        out.tuples = static_cast<u64>(v.relation_offsets[v.graphs * v.relations]);
        if (!schema.implicit_entity_arrays())
        {
            v.entity_role = static_cast<const u8*>(data("entity_role"));
            v.entity_ref = indices("entity_ref");
            out.entities = info("entity_role").elements();
        }
        if (schema.has_numeric())
        {
            const std::string_view name = simple ? std::string_view("node_value") : k_numeric_values;
            v.numeric = values_of(info(name), data(name));
            owned->numeric_skip.resize(v.graphs);
            const u32 first = schema.first_numeric_relation();
            u64 skip = v.relation_major ? static_cast<u64>(v.relation_offsets[u64{first} * v.graphs]) : 0;
            for (u64 g = 0; g < v.graphs; ++g)
            {
                if (simple)
                    // the node of tuple t is t + entity_offsets[g + 1]; the difference is taken modulo 2^64
                    skip = u64{0} - static_cast<u64>(v.entity_offsets[g + 1]);
                else if (!v.relation_major)
                    skip += static_cast<u64>(v.relation_offsets[g * v.relations + first] -
                                             v.relation_offsets[g * v.relations]);
                owned->numeric_skip[g] = skip;
            }
            v.numeric_skip = owned->numeric_skip.data();
        }
        for (const ValueArray& a : value_arrays(schema))
            owned->fields.push_back({indices(a.offsets), indices(a.entity), values_of(info(a.name), data(a.name))});
        v.fields = owned->fields.data();
        if (schema.shared_statics())
        {
            v.static_relations = static_cast<u32>(schema.static_relations().size());
            v.static_instances = info("static_task_ids").elements();
            v.task_ids = static_cast<const i32*>(data("task_ids"));
            v.static_task_ids = static_cast<const i32*>(data("static_task_ids"));
            v.static_relation = indices("static_relations");
            v.static_offsets = indices("static_offsets");
            v.static_arg_offsets = indices("static_arg_offsets");
            v.static_args = indices("static_args");
        }
        out.owned = owned;
    };
    if (out.index == IndexType::I64)
        fill(out.wide);
    else
        fill(out.narrow);
    return out;
}

// ------------------------------------------------------------------------------------------------ level 1

namespace
{
/// Zeroes what the refinement of the graphs leaves unwritten in `rows` rows: unused capacity and the tuples of the
/// ignored relations, or everything (`all`) when graphs may be left out.
void clear(const Rule& rule, const BatchArrays& batch, u64 rows, bool all, const Outputs& out)
{
    const RuleView& r = rule.view();
    const auto rest = [&](u64* colors, u64 live, u64 extent)
    {
        for (u64 row = 0; colors && row < rows; ++row)
            std::fill(colors + row * extent + (all ? 0 : live), colors + (row + 1) * extent, u64{0});
    };
    rest(out.graph, batch.graphs, out.graphs);
    rest(out.entity, with_view(batch, [](const auto& v) { return static_cast<u64>(v.entity_offsets[v.graphs]); }),
         out.entities);
    if (out.tuple && (all || std::ranges::any_of(std::span(r.flags, r.relations),
                                                 [](u8 flags) { return (flags & k_relation_used) == 0; })))
        std::fill(out.tuple, out.tuple + rows * out.tuples, u64{0});
    if (out.round)
        std::fill(out.round + (all ? 0 : batch.graphs), out.round + out.graphs, -1);
}

/// `f(view, scratch, g)` for the graphs of the batch on the pool, each member with a scratch of its own.
template<class F>
void each_graph(const Rule& rule, const BatchArrays& batch, ThreadPool& pool, const F& f)
{
    const u32 members = threads_for(1, batch.graphs, pool.size());
    with_view(batch,
              [&]<class I>(const BatchView<I>& view)
              {
                  encoding::detail::run(pool, members,
                                        [&](u32 t)
                                        {
                                            const auto [lo, hi] = ThreadPool::slice(batch.graphs, t, members);
                                            MemberScratch<I> scratch(rule.view(), view);
                                            for (u64 g = lo; g < hi; ++g)
                                                f(view, scratch, g);
                                        });
              });
}

/// The rows of one graph.
struct RowSink
{
    const Outputs& out;
    u64 g;

    void graph(u32 round, u64 color) const
    {
        if (out.graph)
            out.graph[round * out.graphs + g] = color;
    }
    void entity(u32 round, u64 e, u64 color) const
    {
        if (out.entity)
            out.entity[round * out.entities + e] = color;
    }
    void tuple(u32 round, u64 t, u64 color) const { out.tuple[round * out.tuples + t] = color; }
};

/// The stable colours of one graph.
struct StableSink
{
    const Outputs& out;
    u64 g;

    void graph(u64 color, i32 round, bool) const
    {
        if (out.graph)
            out.graph[g] = color;
        if (out.round)
            out.round[g] = round;
    }
    void entity(u64 e, u64 color) const
    {
        if (out.entity)
            out.entity[e] = color;
    }
    void tuple(u64 t, u64 color) const { out.tuple[t] = color; }
};
}  // namespace

void refine(const Rule& rule, const BatchArrays& batch, ThreadPool& pool, u32 k, u32 rounds, const Limits& limits,
            u64* graph, u64* entity, u64* tuple)
{
    rule.check_level(k);
    if (rounds > k_max_rounds)
        invalid("rounds must be at most 2^30, got " + std::to_string(rounds));
    if (limits.max_rounds)
        invalid("max_rounds is for the stable colours, a refinement runs all its rounds");
    const Outputs out{graph, entity, tuple, nullptr, batch.graph_extent, batch.entities, batch.tuples};
    clear(rule, batch, u64{rounds} + 1, k > 1, out);
    if (k > 1)
        return host::refine_tuples(rule, batch, pool, k, rounds, limits.max_entities, out);
    each_graph(rule, batch, pool,
               [&]<class I>(const BatchView<I>& view, MemberScratch<I>& scratch, u64 g)
               {
                   RowSink sink{out, g};
                   refine_graph(rule.view(), view, g, rounds, tuple != nullptr, encoding::detail::SoloGroup{},
                                SoloMemory{}, scratch.for_rounds(rule.view(), view, g, rounds), sink);
               });
}

void stable(const Rule& rule, const BatchArrays& batch, ThreadPool& pool, u32 k, const Limits& limits,
            std::span<const u8> graphs, u64* graph, u64* entity, u64* tuple, i32* round)
{
    rule.check_level(k);
    if (limits.max_rounds && k > 1)
        invalid("max_rounds is for k=1, got k=" + std::to_string(k));
    if (limits.max_rounds && *limits.max_rounds == 0)
        invalid("max_rounds must be at least 1");
    if (!graphs.empty() && graphs.size() != batch.graphs)
        invalid("the graphs asked for are " + std::to_string(graphs.size()) + " flags for " +
                std::to_string(batch.graphs) + " graphs");
    const Outputs out{graph, entity, tuple, round, batch.graph_extent, batch.entities, batch.tuples};
    clear(rule, batch, 1, k > 1 || limits.max_rounds || !graphs.empty(), out);
    if (k > 1)
        return host::stable_tuples(rule, batch, pool, k, limits.max_entities, graphs, out);
    const u32 rounds = limits.max_rounds.value_or(~u32{0});
    each_graph(rule, batch, pool,
               [&]<class I>(const BatchView<I>& view, MemberScratch<I>& scratch, u64 g)
               {
                   if (!graphs.empty() && graphs[g] == 0)
                       return;
                   StableSink sink{out, g};
                   stable_graph(rule.view(), view, g, rounds, tuple != nullptr, encoding::detail::SoloGroup{},
                                SoloMemory{}, scratch.for_stable(rule.view(), view, g, rounds), sink);
               });
}
}  // namespace mymyr::encoding::wl
