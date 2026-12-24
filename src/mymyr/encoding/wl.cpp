#include "mymyr/encoding/wl.hpp"

#include "encode_pass.hpp"
#include "fnv.hpp"
#include "mymyr/encoding/schema.hpp"
#include "mymyr/encoding/spec.hpp"
#include "mymyr/rl/task_arrays.hpp"
#include "wl_host.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <tuple>
#include <utility>

namespace mymyr::encoding::wl
{
static_assert(k_auxiliary_role == static_cast<u8>(EntityRole::Auxiliary) &&
              k_virtual_role == static_cast<u8>(EntityRole::PredicateVirtual));

namespace
{
using host::invalid;
using host::MemberScratch;
using host::with_view;

constexpr std::string_view k_goals_group = "goals";
constexpr std::string_view k_numeric_values = "numeric_values";
constexpr std::string_view k_simple_values = "node_value";  // those of the Simple graph's nodes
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
std::string_view to_string(Variant value) noexcept { return value == Variant::Oblivious ? "oblivious" : "folklore"; }

u64 name_color(std::string_view kind, std::string_view name)
{
    Hasher hasher;
    hasher.integer(k_hash_version);
    hasher.text(kind);
    hasher.text(name);
    return hasher.value();
}

namespace
{
LevelNames names_of(u32 k)
{
    const std::string level = std::to_string(k);
    LevelNames out;
    for (u32 code = 0; code < (k == 2 ? 2 : 8); ++code)
        out.equal[code] = name_color("equal", level + " " + std::to_string(code));
    for (u32 j = 0; j < k; ++j)
    {
        out.fold[j] = name_color("fold", level + " " + std::to_string(j));
        out.place[j] = name_color("place", level + " " + std::to_string(j));
    }
    out.level = name_color("level", level);
    out.graph = name_color("graph", level);
    return out;
}
}  // namespace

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
        for (const u8 role : schema.collection_roles(c.collection))
            rule->m_role_flags[role] = 0;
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
    view.roles = static_cast<u32>(rule->m_role.size());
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
    static constexpr std::array<std::string_view, k_steps> k_step_names = {"1", "2 oblivious", "2", "3 oblivious", "3"};
    for (u32 step = 0; step < k_steps; ++step)
    {
        view.stable[step] = name_color("stable", k_step_names[step]);
        view.settled[step] = name_color("settled", k_step_names[step]);
    }
    for (u32 k = 2; k <= k_max_level; ++k)
        view.levels[k - 2] = names_of(k);
    return rule;
}

void Rule::check_level(u32 k) const
{
    if (k < 1 || k > k_max_level)
        invalid("k must be 1, 2 or 3, got " + std::to_string(k));
    if (k == 1)
        return;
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
};

ValueView values_of(const ArrayRef& array, std::string_view name)
{
    switch (array.dtype)
    {
        case rl::DType::I32: return {array.data, ValueType::I32};
        case rl::DType::I64: return {array.data, ValueType::I64};
        case rl::DType::F32: return {array.data, ValueType::F32};
        case rl::DType::F64: return {array.data, ValueType::F64};
        default: invalid("the values of " + std::string(name) + " are neither int32, int64, float32 nor float64");
    }
}
}  // namespace

template<class I>
std::pair<BatchView<I>, std::vector<FieldView<I>>> view_of(const EncodingSchema& schema, u64 graphs,
                                                           const FindArray& find)
{
    const auto array = [&](std::string_view name)
    {
        const std::optional<ArrayRef> found = find(name);
        if (!found)
            invalid("the batch has no " + std::string(name));
        return *found;
    };
    const auto indices = [&](std::string_view name) { return static_cast<const I*>(array(name).data); };
    const bool simple = !schema.emits_relations();
    BatchView<I> v;
    v.graphs = graphs;
    v.relations = schema.num_relations();
    v.relation_major = !simple && schema.options().layout == Layout::Relation;
    v.num_objects = indices("num_objects");
    v.entity_offsets = indices("entity_offsets");
    if (simple)
    {
        v.simple = true;
        v.node_offsets = indices("node_offsets");
        v.node_label = static_cast<const i32*>(array("node_label").data);
        v.edge_offsets = indices("edge_offsets");
        v.relation_args = indices("edge_index");
        v.first_label = static_cast<i32>(schema.simple_roles());
    }
    else
    {
        v.relation_offsets = indices("relation_offsets");
        v.relation_arg_offsets = indices("relation_arg_offsets");
        v.relation_args = indices("relation_args");
    }
    if (!schema.implicit_entity_arrays())
    {
        v.entity_role = static_cast<const u8*>(array("entity_role").data);
        v.entity_ref = indices("entity_ref");
    }
    if (schema.has_numeric())
    {
        const std::string_view name = simple ? k_simple_values : k_numeric_values;
        v.numeric = values_of(array(name), name);
    }
    if (schema.shared_statics())
    {
        const ArrayRef instances = array("static_task_ids");
        v.static_relations = static_cast<u32>(schema.static_relations().size());
        v.static_instances = instances.extent;
        v.task_ids = static_cast<const i32*>(array("task_ids").data);
        v.static_task_ids = static_cast<const i32*>(instances.data);
        v.static_relation = indices("static_relations");
        v.static_offsets = indices("static_offsets");
        v.static_arg_offsets = indices("static_arg_offsets");
        v.static_args = indices("static_args");
    }
    std::vector<FieldView<I>> fields;
    for (const ValueArray& a : value_arrays(schema))
        fields.push_back({indices(a.offsets), indices(a.entity), values_of(array(a.name), a.name)});
    return {v, std::move(fields)};
}
template std::pair<BatchView<i32>, std::vector<FieldView<i32>>> view_of(const EncodingSchema&, u64, const FindArray&);
template std::pair<BatchView<i64>, std::vector<FieldView<i64>>> view_of(const EncodingSchema&, u64, const FindArray&);

std::vector<std::pair<std::string, rl::DType>> array_names(const EncodingSchema& schema)
{
    const FlatOptions& options = schema.options();
    const rl::DType index = options.index == IndexType::I64 ? rl::DType::I64 : rl::DType::I32,
                    numeric = options.numeric_dtype == NumericDtype::F64 ? rl::DType::F64 : rl::DType::F32;
    std::vector<std::string> fields;
    for (const ValueArray& a : value_arrays(schema))
        fields.push_back(a.name);
    std::vector<std::pair<std::string, rl::DType>> out;
    const auto note = [&](std::string_view name) -> std::optional<ArrayRef>
    {
        const bool ids = name == "node_label" || name == "task_ids" || name == "static_task_ids";
        const rl::DType dtype = name == "entity_role"                                       ? rl::DType::U8
                                : ids || std::ranges::find(fields, name) != fields.end()    ? rl::DType::I32
                                : name == k_numeric_values || name == k_simple_values       ? numeric
                                                                                            : index;
        if (std::ranges::find(out, name, [](const auto& array) { return std::string_view(array.first); }) == out.end())
            out.emplace_back(name, dtype);
        return ArrayRef{nullptr, dtype, 0};
    };
    if (index == rl::DType::I64)
        (void)view_of<i64>(schema, 0, note);
    else
        (void)view_of<i32>(schema, 0, note);
    return out;
}

BatchArrays BatchArrays::of(const rl::ArrayBundle& arrays, const EncodingSchema& schema)
{
    return over(schema, static_cast<u64>(arrays.scalar("num_graphs")),
                [&](std::string_view name) -> std::optional<ArrayRef>
                {
                    const rl::ArrayInfo* a = arrays.find(name);
                    return a ? std::optional(ArrayRef{arrays.data(*a), a->dtype, a->elements()}) : std::nullopt;
                });
}

BatchArrays BatchArrays::over(const EncodingSchema& schema, u64 graphs, const FindArray& find)
{
    BatchArrays out;
    out.index = schema.options().index;
    out.graphs = graphs;
    const auto fill = [&]<class I>(BatchView<I>& v)
    {
        const auto owned = std::make_shared<Owned<I>>();
        std::tie(v, owned->fields) = view_of<I>(schema, out.graphs, find);
        v.fields = owned->fields.data();
        if (schema.has_numeric() && !v.simple && !v.relation_major)
        {
            u64 skip = 0;
            for (u64 g = 0; g < v.graphs; ++g)
                owned->numeric_skip.push_back(skip += v.other_tuples(schema.first_numeric_relation(), g));
            v.numeric_skip = owned->numeric_skip.data();
        }
        out.graph_extent = find("num_objects")->extent;
        out.entities = v.entity_role ? find("entity_role")->extent : static_cast<u64>(v.entity_offsets[v.graphs]);
        out.tuples = v.tuples();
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
/// Zeroes what the refinement of the graphs leaves unwritten in `rows` rows: unused capacity and, where a relation is
/// ignored, the tuples, or everything (`all`) when graphs may be left out.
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
    const bool ignored = std::ranges::any_of(std::span(r.flags, r.relations),
                                             [](u8 flags) { return (flags & k_relation_used) == 0; });
    rest(out.tuple, ignored ? 0 : with_view(batch, [](const auto& v) { return v.tuples(); }), out.tuples);
    if (out.round)
        std::fill(out.round + (all ? 0 : batch.graphs), out.round + out.graphs, -1);
    if (out.settled)
        std::fill(out.settled + (all ? 0 : batch.graphs), out.settled + out.graphs, u8{0});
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

/// The limits as the levels take them.
void check_limits(u32 k, const Limits& limits)
{
    if (k > 1 && limits.max_entities > most_entities(k))
        invalid("max_entities must be at most " + std::to_string(most_entities(k)) + " for k=" + std::to_string(k) +
                ", got " + std::to_string(limits.max_entities));
    if (limits.max_rounds && *limits.max_rounds == 0)
        invalid("max_rounds must be at least 1");
}
}  // namespace

u32 refine(const Rule& rule, const BatchArrays& batch, ThreadPool& pool, u32 k, Variant variant, u32 rounds,
           const Limits& limits, u64* graph, u64* entity, u64* tuple, u64* too_large)
{
    rule.check_level(k);
    check_limits(k, limits);
    if (rounds > k_max_rounds)
        invalid("rounds must be at most 2^30, got " + std::to_string(rounds));
    if (limits.max_rounds)
        invalid("max_rounds is for the stable colours, a refinement runs all its rounds");
    const Outputs out{graph, entity, tuple, nullptr, nullptr, batch.graph_extent, batch.entities, batch.tuples};
    clear(rule, batch, u64{rounds} + 1, k > 1, out);
    if (k > 1)
        return host::refine_level(rule, batch, pool, k, variant, rounds, limits.max_entities, out, too_large);
    if (too_large)
        *too_large = k_no_graph;
    each_graph(rule, batch, pool,
               [&]<class I>(const BatchView<I>& view, MemberScratch<I>& scratch, u64 g)
               {
                   RowSink sink{out, g};
                   refine_graph(rule.view(), view, g, rounds, tuple != nullptr, encoding::detail::SoloGroup{},
                                SoloMemory{}, scratch.of(rule.view(), view, g), sink);
               });
    return 0;
}

u32 stable(const Rule& rule, const BatchArrays& batch, ThreadPool& pool, u32 k, Variant variant, const Limits& limits,
           std::span<const u8> graphs, u64* graph, u64* entity, u64* tuple, i32* round, u8* settled, u64* too_large)
{
    rule.check_level(k);
    check_limits(k, limits);
    if (!graphs.empty() && graphs.size() != batch.graphs)
        invalid("the graphs asked for are " + std::to_string(graphs.size()) + " flags for " +
                std::to_string(batch.graphs) + " graphs");
    const Outputs out{graph, entity, tuple, round, settled, batch.graph_extent, batch.entities, batch.tuples};
    clear(rule, batch, 1, k > 1 || limits.max_rounds || !graphs.empty(), out);
    const u32 rounds = limits.max_rounds.value_or(~u32{0});
    if (k > 1)
        return host::stable_level(rule, batch, pool, k, variant, rounds, limits.max_entities, graphs, out, too_large);
    if (too_large)
        *too_large = k_no_graph;
    std::atomic<u32> status = 0;
    each_graph(rule, batch, pool,
               [&]<class I>(const BatchView<I>& view, MemberScratch<I>& scratch, u64 g)
               {
                   if (!graphs.empty() && graphs[g] == 0)
                       return;
                   StableSink sink{out, g};
                   if (stable_graph(rule.view(), view, g, 0, rounds, tuple != nullptr, encoding::detail::SoloGroup{},
                                    SoloMemory{}, scratch.of(rule.view(), view, g), sink)
                           .outcome == Outcome::Cut)
                       status.fetch_or(k_cut_rounds, std::memory_order_relaxed);
               });
    return status.load();
}
}  // namespace mymyr::encoding::wl
