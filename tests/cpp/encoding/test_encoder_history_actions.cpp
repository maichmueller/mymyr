// The actions of history steps (FlatOptions::history_actions) and the order of the steps (FlatOptions::history_order):
// their relations, tuples, entities and targets, schemas without parameters and collapsed parameters, the steps that
// history_max_steps leaves out, layouts, thread counts, streams, capacity bounds and the inputs that are refused.

#include "support.hpp"

#include "mymyr/encoding/capacity.hpp"
#include "mymyr/encoding/encoder.hpp"
#include "mymyr/encoding/stream.hpp"
#include "mymyr/encoding/validate.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cstring>
#include <map>
#include <random>
#include <set>
#include <stdexcept>

using namespace mymyr;
using namespace mymyr::encoding;

namespace
{
using Tuple = std::vector<i64>;

std::vector<i64> ints(const rl::ArrayBundle& bundle, const char* name)
{
    const rl::ArrayInfo* info = bundle.find(name);
    std::vector<i64> out;
    if (!info)
    {
        ADD_FAILURE() << "missing array " << name;
        return out;
    }
    for (u64 i = 0; i < info->elements(); ++i)
    {
        const std::byte* at = static_cast<const std::byte*>(bundle.data(*info)) + i * rl::dtype_bytes(info->dtype);
        switch (info->dtype)
        {
            case rl::DType::U8: out.push_back(std::to_integer<u8>(*at)); break;
            case rl::DType::I32: { i32 v; std::memcpy(&v, at, 4); out.push_back(v); break; }
            case rl::DType::I64: { i64 v; std::memcpy(&v, at, 8); out.push_back(v); break; }
            default: ADD_FAILURE() << "unexpected dtype of " << name;
        }
    }
    return out;
}

/// One graph of a batch with graph-local entity ids.
struct Graph
{
    std::vector<std::vector<Tuple>> tuples;  // [relation][tuple]
    std::vector<i64> role, ref;              // per entity
    std::vector<i64> history_entity, history_dt;
    std::vector<i64> target_entity, target_group;
    i64 num_objects = 0;
};

std::vector<Graph> decode(const rl::ArrayBundle& bundle, const EncodingSchema& schema)
{
    const u64 R = schema.num_relations();
    const bool relation_major = schema.options().layout == Layout::Relation;
    const auto entity_offsets = ints(bundle, "entity_offsets");
    const auto num_objects = ints(bundle, "num_objects");
    const auto role = ints(bundle, "entity_role");
    const auto ref = ints(bundle, "entity_ref");
    const auto offsets = ints(bundle, "relation_offsets");
    const auto arg_offsets = ints(bundle, "relation_arg_offsets");
    const auto args = ints(bundle, "relation_args");
    const auto history_offsets = ints(bundle, "history_offsets");
    const auto history_entity = ints(bundle, "history_entity");
    const auto history_dt = ints(bundle, "history_dt");
    std::vector<i64> target_offsets, target_entity, target_group;
    if (schema.has_targets())
    {
        target_offsets = ints(bundle, "target_offsets");
        target_entity = ints(bundle, "target_entity");
        target_group = ints(bundle, "target_group");
    }
    const u64 G = entity_offsets.size() - 1;
    std::vector<Graph> out(G);
    for (u64 g = 0; g < G; ++g)
    {
        Graph& graph = out[g];
        const i64 base = entity_offsets[g];
        graph.num_objects = num_objects[g];
        graph.tuples.assign(R, {});
        for (i64 e = base; e < entity_offsets[g + 1]; ++e)
        {
            graph.role.push_back(role[static_cast<usize>(e)]);
            graph.ref.push_back(ref[static_cast<usize>(e)]);
        }
        for (u64 r = 0; r < R; ++r)
        {
            const u64 s = relation_major ? r * G + g : g * R + r;
            const u32 arity = schema.relation(static_cast<u32>(r)).arity;
            for (i64 t = 0; t < offsets[s + 1] - offsets[s]; ++t)
            {
                Tuple tuple;
                for (u32 k = 0; k < arity; ++k)
                    tuple.push_back(args[static_cast<usize>(arg_offsets[s] + t * arity + k)] - base);
                graph.tuples[r].push_back(tuple);
            }
        }
        for (i64 j = history_offsets[g]; j < history_offsets[g + 1]; ++j)
        {
            graph.history_entity.push_back(history_entity[static_cast<usize>(j)] - base);
            graph.history_dt.push_back(history_dt[static_cast<usize>(j)]);
        }
        if (schema.has_targets())
            for (i64 j = target_offsets[g]; j < target_offsets[g + 1]; ++j)
            {
                graph.target_entity.push_back(target_entity[static_cast<usize>(j)] - base);
                graph.target_group.push_back(target_group[static_cast<usize>(j)]);
            }
    }
    return out;
}

/// One step of a row's history: its dt, its positive literals over fluent atoms and its action (no schema name: none).
struct Step
{
    i32 dt = 0;
    std::vector<std::pair<std::string, Tuple>> literals;
    std::string action;
    Tuple objects;
};

/// The history arrays of rows of one instance: masks over the fluent slots, dt, counts and the steps' actions.
struct ActionHistory
{
    std::vector<u64> pos, neg;
    std::vector<i32> dt, count, schema, binding;
    u32 steps = 0, words = 0, width = 0;

    /// The input; without `masks` the steps have no masks (steps of actions alone).
    [[nodiscard]] HistoryInput input(bool masks = true) const
    {
        HistoryInput in;
        in.masks.layers = steps;
        if (masks)
        {
            in.masks.pos = pos.data();
            in.masks.neg = neg.data();
            in.masks.words = words;
            in.masks.stride = u64{steps} * words;
        }
        in.dt = dt.data();
        in.count = count.data();
        in.action_schema = schema.data();
        in.action_binding = binding.data();
        in.action_width = width;
        return in;
    }
};

i32 schema_id(const rl::TaskTable& table, const std::string& name, u64 arity)
{
    for (u32 s = 0; s < table.num_schemas(); ++s)
        if (table.schema_names()[s] == name && table.schema_arities()[s] == arity)
            return static_cast<i32>(s);
    ADD_FAILURE() << "no schema " << name << "/" << arity;
    return -1;
}

/// The history of `rows` (rows of instance 0), padded to `steps` steps (0: the longest row).
ActionHistory make_history(const rl::TaskTable& table, const std::vector<std::vector<Step>>& rows, u32 steps = 0)
{
    ActionHistory h;
    for (const auto& row : rows)
        h.steps = std::max<u32>(h.steps, static_cast<u32>(row.size()));
    h.steps = std::max(h.steps, steps);
    h.words = table.words();
    h.width = table.label_width();
    const u64 n = rows.size();
    h.pos.assign(n * h.steps * h.words, 0);
    h.neg = h.pos;
    h.dt.assign(n * h.steps, 0);
    h.schema.assign(n * h.steps, -1);
    h.binding.assign(n * h.steps * h.width, -1);
    const Task& task = *table.task(0);
    for (u64 r = 0; r < n; ++r)
    {
        h.count.push_back(static_cast<i32>(rows[r].size()));
        for (u32 j = 0; j < rows[r].size(); ++j)
        {
            const Step& step = rows[r][j];
            const u64 at = r * h.steps + j;
            h.dt[at] = step.dt;
            for (const auto& [name, objects] : step.literals)
            {
                const u32 slot = test::atom_slot(task, AtomKind::Fluent, name, objects);
                h.pos[at * h.words + (slot >> 6)] |= u64{1} << (slot & 63);
            }
            if (step.action.empty())
                continue;
            h.schema[at] = schema_id(table, step.action, step.objects.size());
            for (u64 k = 0; k < step.objects.size(); ++k)
                h.binding[at * h.width + k] = static_cast<i32>(step.objects[k]);
        }
    }
    return h;
}

EncodeInput input_of(const test::Rows& rows)
{
    EncodeInput in;
    in.states = rows.view();
    in.task_ids = rows.task_ids.data();
    return in;
}

FlatOptions history_options(bool actions, bool order, u32 max_steps = 0, bool targets = true,
                            Layout layout = Layout::Graph)
{
    FlatOptions options;
    options.goal_derivations = {};
    options.include_actions = false;
    options.history = true;
    options.history_actions = actions;
    options.history_order = order;
    if (max_steps != 0)
        options.history_max_steps = max_steps;
    options.targets = {};
    if (targets)
        options.targets.insert(TargetSource::History);
    options.layout = layout;
    return options;
}

/// A step tuple of a history relation: the step (graph-local entity id less the first step entity) and the objects.
struct StepTuple
{
    i64 step;
    Tuple objects;
    auto operator<=>(const StepTuple&) const = default;
};

/// The tuples of history relation `name` in graph `g`, without their target entities, the steps counted from 0.
std::vector<StepTuple> step_tuples(const EncodingSchema& schema, const Graph& g, const std::string& name)
{
    const std::optional<u32> id = schema.find(name);
    if (!id)
    {
        ADD_FAILURE() << "no relation " << name;
        return {};
    }
    const bool target = schema.slot_roles(*id).front() == SlotRole::HistoryTarget;
    const i64 first_step = g.history_entity.empty() ? 0 : g.history_entity.front();
    std::vector<StepTuple> out;
    for (const Tuple& t : g.tuples[*id])
    {
        const usize lead = target ? 1 : 0;
        out.push_back({t[lead] - first_step, Tuple(t.begin() + static_cast<std::ptrdiff_t>(lead) + 1, t.end())});
    }
    return out;
}

void expect_same_bytes(const rl::ArrayBundle& a, const rl::ArrayBundle& b, const std::string& where)
{
    ASSERT_EQ(a.bytes(), b.bytes()) << where;
    EXPECT_EQ(std::memcmp(a.block(), b.block(), a.bytes()), 0) << where;
}

// lights: `press` has two parameters that nothing but their types mention (collapsed: no parameter left), `reset`
// has none, `flip` is split by its `or` into two schemas of one parameter each, `wire` keeps both.
constexpr const char* kLights = R"((define (domain lights)
  (:requirements :typing :disjunctive-preconditions)
  (:types switch room)
  (:predicates (on) (lit) (bright) (hot ?r - room) (wired ?s - switch ?r - room))
  (:action press :parameters (?s - switch ?r - room) :precondition (on) :effect (lit))
  (:action reset :parameters () :precondition (lit) :effect (not (lit)))
  (:action flip :parameters (?a - room ?b - room) :precondition (or (hot ?a) (hot ?b)) :effect (bright))
  (:action wire :parameters (?s - switch ?r - room) :precondition (hot ?r) :effect (wired ?s ?r))))";

constexpr const char* kLightsProblem = R"((define (problem p) (:domain lights)
  (:objects s1 s2 - switch r1 r2 r3 - room)
  (:init (on) (hot r2)) (:goal (and (lit) (bright)))))";

rl::TaskTablePtr lights_table()
{
    const auto domain = frontend::Domain::from_string(kLights, "lights.pddl");
    return rl::TaskTable::single(Task::create(*domain->instantiate_string(kLightsProblem, "p.pddl")));
}

/// The expansion rows of the states of `rows`.
struct Expanded
{
    rl::Expansion x;
    std::vector<u64> succ;
    std::vector<i32> parent, schema, binding, offsets;
};

std::unique_ptr<Expanded> expand(const rl::TaskTable& table, const test::Rows& rows)
{
    auto e = std::make_unique<Expanded>();
    e->x.words = rows.words;
    e->x.capacity = 1 << 12;
    e->x.label_width = table.label_width();
    e->succ.assign(e->x.capacity * rows.words, 0);
    e->parent.assign(e->x.capacity, 0);
    e->schema.assign(e->x.capacity, 0);
    e->binding.assign(e->x.capacity * std::max(1u, table.label_width()), 0);
    e->offsets.assign(rows.size() + 1, 0);
    e->x.succ = e->succ.data();
    e->x.parent = e->parent.data();
    e->x.schema = e->schema.data();
    e->x.binding = e->binding.data();
    e->x.offsets = e->offsets.data();
    rl::expand(table, rows.view(), rows.task_ids.data(), e->x);
    EXPECT_FALSE(e->x.overflow());
    return e;
}
}  // namespace

// ------------------------------------------------------------------------------------------------ catalog

TEST(EncoderHistoryActions, EachActionRelationNameHasAHistoryRelationOnlyWithTheOption)
{
    const auto table = rl::TaskTable::single(test::pddl_task("blocks", "smedium"));
    const auto plain = FlatEncoder::create(table, history_options(false, false));
    for (u32 r = 0; r < plain->schema().num_relations(); ++r)
    {
        EXPECT_GE(plain->schema().relation(r).predicate, 0) << plain->schema().relation(r).name;
        EXPECT_EQ(plain->schema().relation(r).schema, -1) << plain->schema().relation(r).name;
    }
    EXPECT_TRUE(plain->schema().schema_history_relations().empty());
    for (const bool targets : {false, true})
    {
        const auto encoder = FlatEncoder::create(table, history_options(true, false, 0, targets));
        const EncodingSchema& schema = encoder->schema();
        ASSERT_EQ(schema.schema_history_relations().size(), table->num_schemas());
        for (u32 s = 0; s < table->num_schemas(); ++s)
        {
            const std::optional<u32> id = schema.find(table->schema_names()[s] + "[hist]");
            ASSERT_TRUE(id.has_value()) << table->schema_names()[s];
            EXPECT_EQ(schema.schema_history_relations()[s], static_cast<i32>(*id));
            const Relation& relation = schema.relation(*id);
            EXPECT_EQ(relation.lane, Lane::History);
            EXPECT_EQ(relation.predicate, -1);
            EXPECT_EQ(relation.schema, static_cast<i32>(s));
            EXPECT_EQ(relation.logical_arity, table->schema_arities()[s]);
            std::vector<SlotRole> roles;
            if (targets)
                roles.push_back(SlotRole::HistoryTarget);
            roles.push_back(SlotRole::History);
            roles.insert(roles.end(), table->schema_arities()[s], SlotRole::Argument);
            const auto got = schema.slot_roles(*id);
            EXPECT_EQ(std::vector<SlotRole>(got.begin(), got.end()), roles);
            EXPECT_EQ(relation.arity, roles.size());
        }
        // the relations of the literals are those of the schema without history actions
        u32 literal_relations = 0;
        for (u32 r = 0; r < schema.num_relations(); ++r)
            literal_relations += schema.relation(r).schema < 0 ? 1 : 0;
        EXPECT_EQ(literal_relations + table->num_schemas(), schema.num_relations());
    }
    // the order relation
    const auto ordered = FlatEncoder::create(table, history_options(false, true));
    const std::optional<u32> next = ordered->schema().find("_hist_next_");
    ASSERT_TRUE(next.has_value());
    EXPECT_EQ(ordered->schema().relation(*next).lane, Lane::History);
    const auto roles = ordered->schema().slot_roles(*next);
    EXPECT_EQ(std::vector<SlotRole>(roles.begin(), roles.end()), (std::vector<SlotRole>{SlotRole::History, SlotRole::History}));
    EXPECT_EQ(ordered->schema().num_relations(), plain->schema().num_relations() + 1);
    // each option has a fingerprint of its own; history off refuses both
    std::set<u64> fingerprints;
    for (const bool actions : {false, true})
        for (const bool order : {false, true})
            fingerprints.insert(FlatEncoder::create(table, history_options(actions, order))->schema().fingerprint());
    EXPECT_EQ(fingerprints.size(), 4u);
    FlatOptions off = history_options(true, false);
    off.history = false;
    off.targets = {};
    EXPECT_THROW((void)FlatEncoder::create(table, off), std::invalid_argument);
    off.history_actions = false;
    off.history_order = true;
    EXPECT_THROW((void)FlatEncoder::create(table, off), std::invalid_argument);
}

TEST(EncoderHistoryActions, SchemasWithoutParametersFollowTheNullaryModeAndSplitSchemasShareARelation)
{
    const auto table = lights_table();
    // press: both parameters collapsed; reset: none; flip: two schemas of one parameter; wire: two parameters
    EXPECT_EQ(table->schema_arities()[static_cast<u32>(schema_id(*table, "press", 0))], 0u);
    u32 flips = 0;
    for (u32 s = 0; s < table->num_schemas(); ++s)
        flips += table->schema_names()[s] == "flip" ? 1 : 0;
    ASSERT_EQ(flips, 2u);
    for (const Nullary nullary : {Nullary::Auxiliary, Nullary::Arity0, Nullary::Omit})
    {
        SCOPED_TRACE(static_cast<int>(nullary));
        FlatOptions options = history_options(true, false, 0, false);
        options.nullary = nullary;
        options.include_actions = true;
        const auto encoder = FlatEncoder::create(table, options);
        const EncodingSchema& schema = encoder->schema();
        for (const char* name : {"press", "reset"})
        {
            const std::optional<u32> id = schema.find(std::string(name) + "[hist]");
            const i32 s = schema_id(*table, name, 0);
            if (nullary == Nullary::Omit)
            {
                EXPECT_FALSE(id.has_value());
                EXPECT_EQ(schema.schema_history_relations()[static_cast<u32>(s)], -1);
                continue;
            }
            ASSERT_TRUE(id.has_value());
            const auto roles = schema.slot_roles(*id);
            const std::vector<SlotRole> expected =
                nullary == Nullary::Auxiliary ? std::vector<SlotRole>{SlotRole::History, SlotRole::Auxiliary}
                                              : std::vector<SlotRole>{SlotRole::History};
            EXPECT_EQ(std::vector<SlotRole>(roles.begin(), roles.end()), expected);
        }
        // both flip schemas have the one history relation `flip[hist]`, as they have the one action relation `flip`
        const std::optional<u32> flip = schema.find("flip[hist]");
        ASSERT_TRUE(flip.has_value());
        for (u32 s = 0; s < table->num_schemas(); ++s)
        {
            if (table->schema_names()[s] == "flip")
            {
                EXPECT_EQ(schema.schema_history_relations()[s], static_cast<i32>(*flip));
            }
        }
        // the history relation of a schema has the logical arity of its action relation
        for (u32 s = 0; s < table->num_schemas(); ++s)
        {
            const i32 history = schema.schema_history_relations()[s];
            if (history >= 0)
            {
                EXPECT_EQ(schema.relation(static_cast<u32>(history)).logical_arity,
                          schema.relation(static_cast<u32>(schema.schema_relations()[s])).logical_arity);
            }
        }
    }
}

// ------------------------------------------------------------------------------------------------ tuples

// blocks smedium: the objects are b a c = 0 1 2
TEST(EncoderHistoryActions, AStepsActionIsATupleOfTheStepAndTheBindingWithItsOwnTarget)
{
    const auto table = rl::TaskTable::single(test::pddl_task("blocks", "smedium"));
    const test::Rows rows = test::random_walk(*table, 0, 1, 1);
    const std::vector<Step> steps = {{-2, {{"clear", {1}}}, "pick-up", {1}},
                                     {-1, {{"holding", {1}}}, "", {}},
                                     {0, {}, "stack", {1, 2}}};
    const ActionHistory history = make_history(*table, {steps});
    const auto encoder = FlatEncoder::create(table, history_options(true, true));
    const EncodingSchema& schema = encoder->schema();
    EncodeInput in = input_of(rows);
    in.history = history.input();
    const auto bundle = encoder->encode(in);
    validate(*bundle, schema);
    const Graph g = decode(*bundle, schema)[0];
    EXPECT_EQ(g.history_dt, (std::vector<i64>{-2, -1, 0}));
    EXPECT_EQ(step_tuples(schema, g, "pick-up[hist]"), (std::vector<StepTuple>{{0, {1}}}));
    EXPECT_EQ(step_tuples(schema, g, "stack[hist]"), (std::vector<StepTuple>{{2, {1, 2}}}));
    EXPECT_TRUE(step_tuples(schema, g, "put-down[hist]").empty());
    EXPECT_TRUE(step_tuples(schema, g, "unstack[hist]").empty());
    EXPECT_EQ(step_tuples(schema, g, "[+]clear[hist]"), (std::vector<StepTuple>{{0, {1}}}));
    EXPECT_EQ(step_tuples(schema, g, "[+]holding[hist]"), (std::vector<StepTuple>{{1, {1}}}));
    // the order of the steps: no tuple past the last step, and no target
    EXPECT_EQ(g.tuples[*schema.find("_hist_next_")],
              (std::vector<Tuple>{{g.history_entity[0], g.history_entity[1]}, {g.history_entity[1], g.history_entity[2]}}));
    // a history target per tuple: two literals and two actions
    EXPECT_EQ(g.target_entity.size(), 4u);
    EXPECT_EQ(std::count(g.role.begin(), g.role.end(), 6), 4);
    for (const i64 group : g.target_group)
        EXPECT_EQ(group, 3);

    // the literals and their targets are those of the same history without actions or order, the actions' target
    // entities follow their relations' places among the history relations
    const auto plain = FlatEncoder::create(table, history_options(false, false));
    EncodeInput literals = input_of(rows);
    literals.history = history.input();
    literals.history.action_schema = nullptr;
    literals.history.action_binding = nullptr;
    literals.history.action_width = 0;
    const Graph p = decode(*plain->encode(literals), plain->schema())[0];
    for (const char* name : {"[+]clear[hist]", "[+]holding[hist]"})
        EXPECT_EQ(step_tuples(plain->schema(), p, name), step_tuples(schema, g, name)) << name;
    EXPECT_EQ(p.history_dt, g.history_dt);
}

TEST(EncoderHistoryActions, TheHistoryTupleOfAnActionIsItsActionRelationTuple)
{
    // the binding of an expansion row as the action of a history step gives the objects of the row's action tuple
    for (const bool lights : {false, true})
    {
        SCOPED_TRACE(lights);
        const auto table = lights ? lights_table() : rl::TaskTable::single(test::pddl_task("blocks", "smedium"));
        const test::Rows rows = test::random_walk(*table, 0, 6, 3);
        const auto expanded = expand(*table, rows);
        FlatOptions options = history_options(true, false, 0, false);
        options.include_actions = true;
        const auto encoder = FlatEncoder::create(table, options);
        const EncodingSchema& schema = encoder->schema();
        // each row's history: the actions of its expansion rows, one per step
        const rl::Expansion& x = expanded->x;
        ActionHistory h;
        for (u64 g = 0; g < rows.size(); ++g)
            h.steps = std::max(h.steps, static_cast<u32>(x.offsets[g + 1] - x.offsets[g]));
        h.width = table->label_width();
        h.dt.assign(rows.size() * h.steps, 0);
        h.schema.assign(rows.size() * h.steps, -1);
        h.binding.assign(rows.size() * h.steps * h.width, -1);
        for (u64 g = 0; g < rows.size(); ++g)
        {
            h.count.push_back(x.offsets[g + 1] - x.offsets[g]);
            for (i32 r = x.offsets[g]; r < x.offsets[g + 1]; ++r)
            {
                const u64 at = g * h.steps + static_cast<u64>(r - x.offsets[g]);
                h.schema[at] = x.schema[r];
                std::copy_n(x.binding + static_cast<u64>(r) * x.label_width, h.width, h.binding.begin() + at * h.width);
            }
        }
        EncodeInput in = input_of(rows);
        in.actions = &x;
        in.history = h.input(false);
        const auto bundle = encoder->encode(in);
        validate(*bundle, schema);
        const auto graphs = decode(*bundle, schema);
        u64 compared = 0;
        for (const Graph& graph : graphs)
            for (u32 s = 0; s < table->num_schemas(); ++s)
            {
                const i32 history = schema.schema_history_relations()[s];
                const i32 action = schema.schema_relations()[s];
                if (history < 0)
                    continue;
                // the action tuples are [action entity] + objects, the history tuples [step] + objects (or the
                // auxiliary entity of a schema without parameters)
                const bool nullary = schema.relation(static_cast<u32>(history)).logical_arity == 0;
                std::set<Tuple> actions, histories;
                for (const Tuple& t : graph.tuples[static_cast<u32>(action)])
                    actions.insert(Tuple(t.begin() + 1, t.end()));
                for (const Tuple& t : graph.tuples[static_cast<u32>(history)])
                    histories.insert(nullary ? Tuple{} : Tuple(t.begin() + 1, t.end()));
                EXPECT_EQ(histories, actions) << schema.relation(static_cast<u32>(history)).name;
                compared += actions.size();
            }
        EXPECT_GT(compared, 0u);
    }
}

TEST(EncoderHistoryActions, ASchemaWithoutParametersIsATupleOverTheAuxiliaryEntityOrOfTheStepAlone)
{
    const auto table = lights_table();
    const test::Rows rows = test::random_walk(*table, 0, 1, 1);
    const std::vector<Step> steps = {{-1, {}, "press", {}}, {0, {}, "reset", {}}};
    const ActionHistory history = make_history(*table, {steps});
    for (const Nullary nullary : {Nullary::Auxiliary, Nullary::Arity0, Nullary::Omit})
    {
        SCOPED_TRACE(static_cast<int>(nullary));
        FlatOptions options = history_options(true, false, 0, false);
        options.nullary = nullary;
        const auto encoder = FlatEncoder::create(table, options);
        const EncodingSchema& schema = encoder->schema();
        EncodeInput in = input_of(rows);
        in.history = history.input();
        const auto bundle = encoder->encode(in);
        validate(*bundle, schema);
        const Graph g = decode(*bundle, schema)[0];
        if (nullary == Nullary::Omit)
        {
            EXPECT_FALSE(schema.find("press[hist]").has_value());
            continue;
        }
        const i64 auxiliary = g.num_objects;
        const Tuple object = nullary == Nullary::Auxiliary ? Tuple{auxiliary} : Tuple{};
        EXPECT_EQ(step_tuples(schema, g, "press[hist]"), (std::vector<StepTuple>{{0, object}}));
        EXPECT_EQ(step_tuples(schema, g, "reset[hist]"), (std::vector<StepTuple>{{1, object}}));
    }
}

TEST(EncoderHistoryActions, TheStepsHistoryMaxStepsLeavesOutHaveNoTuplesAndAreNotRead)
{
    const auto table = rl::TaskTable::single(test::pddl_task("blocks", "smedium"));
    const test::Rows rows = test::random_walk(*table, 0, 3, 1);
    const std::vector<Step> five = {{-4, {}, "pick-up", {0}}, {-3, {}, "put-down", {0}}, {-2, {}, "pick-up", {1}},
                                    {-1, {}, "stack", {1, 0}}, {0, {}, "unstack", {1, 0}}};
    const std::vector<std::vector<Step>> per_row = {five, {}, {five.begin(), five.begin() + 2}};
    ActionHistory history = make_history(*table, per_row);
    for (const u32 k : {0u, 1u, 2u, 3u, 9u})
        for (const bool order : {false, true})
        {
            SCOPED_TRACE(k);
            const auto encoder = FlatEncoder::create(table, history_options(true, order, k));
            const EncodingSchema& schema = encoder->schema();
            EncodeInput in = input_of(rows);
            in.history = history.input();
            const auto bundle = encoder->encode(in);
            validate(*bundle, schema);
            const auto graphs = decode(*bundle, schema);
            for (u64 r = 0; r < per_row.size(); ++r)
            {
                const u32 valid = static_cast<u32>(per_row[r].size());
                const u32 used = k == 0 ? valid : std::min(valid, k);
                ASSERT_EQ(graphs[r].history_dt.size(), used);
                std::map<std::string, std::vector<StepTuple>> expected;
                for (u32 j = 0; j < used; ++j)
                {
                    const Step& step = per_row[r][valid - used + j];
                    expected[step.action + "[hist]"].push_back({j, step.objects});
                    EXPECT_EQ(graphs[r].ref[static_cast<usize>(graphs[r].history_entity[j])], valid - used + j);
                }
                for (const char* name : {"pick-up[hist]", "put-down[hist]", "stack[hist]", "unstack[hist]"})
                    EXPECT_EQ(step_tuples(schema, graphs[r], name), expected[name]) << r << " " << name;
                if (order)
                {
                    EXPECT_EQ(graphs[r].tuples[*schema.find("_hist_next_")].size(), used > 1 ? used - 1 : 0u) << r;
                }
            }
        }
    // an action the encoding leaves out is not read: an object out of range in step 0 of row 0
    history.binding[0] = 99;
    EncodeInput in = input_of(rows);
    in.history = history.input();
    EXPECT_NO_THROW((void)FlatEncoder::create(table, history_options(true, false, 4))->encode(in));
    EXPECT_THROW((void)FlatEncoder::create(table, history_options(true, false, 5))->encode(in), std::invalid_argument);
}

TEST(EncoderHistoryActions, StepsOfActionsAloneNeedNoMasks)
{
    const auto table = rl::TaskTable::single(test::pddl_task("blocks", "smedium"));
    const test::Rows rows = test::random_walk(*table, 0, 4, 2);
    const std::vector<std::vector<Step>> per_row = {
        {{-1, {}, "pick-up", {2}}, {0, {}, "", {}}}, {}, {{0, {}, "unstack", {0, 1}}}, {{-1, {}, "", {}}}};
    const ActionHistory history = make_history(*table, per_row);
    for (const bool order : {false, true})
    {
        const auto encoder = FlatEncoder::create(table, history_options(true, order));
        EncodeInput masks = input_of(rows), none = input_of(rows);
        masks.history = history.input(true);
        none.history = history.input(false);
        const auto a = encoder->encode(masks);
        const auto b = encoder->encode(none);
        validate(*b, encoder->schema());
        expect_same_bytes(*a, *b, "masks");
        // a batch of no step at all, and the order relation of a row with one step: no tuple
        const auto graphs = decode(*b, encoder->schema());
        EXPECT_TRUE(graphs[1].history_entity.empty());
        if (order)
        {
            EXPECT_EQ(graphs[0].tuples[*encoder->schema().find("_hist_next_")].size(), 1u);
            EXPECT_TRUE(graphs[2].tuples[*encoder->schema().find("_hist_next_")].empty());
        }
    }
}

// ------------------------------------------------------------------------------------------------ batches

namespace
{
/// Rows of random histories: up to `max_steps` steps of random dt, literals and actions (of random schemas and objects
/// of the instance, applicable or not); some steps without an action, some rows without steps.
std::vector<std::vector<Step>> random_histories(const rl::TaskTable& table, u64 rows, u32 max_steps, u64 seed)
{
    const Task& task = *table.task(0);
    std::mt19937_64 rng(seed);
    const u32 objects = static_cast<u32>(task.data().objects.size());
    std::vector<std::pair<std::string, Tuple>> atoms;
    for (u32 slot = 0; slot < task.atoms().fluent_slots(); ++slot)
    {
        const u32* record = task.atoms().record(AtomKind::Fluent, slot);
        Tuple args;
        for (u32 k = 0; k < task.compiled().arity[record[0]]; ++k)
            args.push_back(record[1 + k]);
        atoms.emplace_back(std::string(task.data().str(task.data().predicates[record[0]].name)), args);
    }
    std::vector<std::vector<Step>> out(rows);
    for (auto& row : out)
    {
        const u32 steps = static_cast<u32>(rng() % (max_steps + 1));
        for (u32 j = 0; j < steps; ++j)
        {
            Step step;
            step.dt = static_cast<i32>(j) - static_cast<i32>(steps);
            if (rng() % 2)
                step.literals.push_back(atoms[rng() % atoms.size()]);
            if (rng() % 4 != 0)
            {
                const u32 s = static_cast<u32>(rng() % table.num_schemas());
                step.action = table.schema_names()[s];
                for (u32 k = 0; k < table.schema_arities()[s]; ++k)
                    step.objects.push_back(static_cast<i64>(rng() % objects));
            }
            row.push_back(std::move(step));
        }
    }
    return out;
}
}  // namespace

TEST(EncoderHistoryActions, EveryLayoutThreadCountAndRowAloneGiveTheSameGraphs)
{
    for (const bool lights : {false, true})
    {
        SCOPED_TRACE(lights);
        const auto table = lights ? lights_table() : rl::TaskTable::single(test::pddl_task("blocks", "smedium"));
        const u64 n = 300;  // more graphs than one member's share
        const test::Rows rows = test::random_walk(*table, 0, n, 7);
        const auto per_row = random_histories(*table, n, 5, 3);
        const ActionHistory history = make_history(*table, per_row);
        for (const u32 k : {0u, 2u})
        {
            std::vector<std::vector<Graph>> layouts;
            for (const Layout layout : {Layout::Graph, Layout::Relation})
            {
                const auto encoder = FlatEncoder::create(table, history_options(true, true, k, true, layout));
                EncodeInput in = input_of(rows);
                in.history = history.input();
                const auto reference = encoder->encode(in);
                validate(*reference, encoder->schema());
                for (const u32 threads : {2u, 3u, 5u})
                {
                    ThreadPool pool(threads);
                    EncodeScratch scratch;
                    expect_same_bytes(*encoder->encode(in, pool, scratch), *reference, std::to_string(threads));
                }
                layouts.push_back(decode(*reference, encoder->schema()));
                for (u64 g = 0; g < n; g += 37)
                {
                    test::Rows one;
                    one.words = rows.words;
                    one.data.assign(rows.data.begin() + static_cast<std::ptrdiff_t>(g * rows.words),
                                    rows.data.begin() + static_cast<std::ptrdiff_t>((g + 1) * rows.words));
                    one.task_ids = {0};
                    const ActionHistory single = make_history(*table, {per_row[g]});
                    EncodeInput row = input_of(one);
                    row.history = single.input();
                    const Graph alone = decode(*encoder->encode(row), encoder->schema())[0];
                    EXPECT_EQ(alone.tuples, layouts.back()[g].tuples) << g;
                    EXPECT_EQ(alone.role, layouts.back()[g].role) << g;
                    EXPECT_EQ(alone.ref, layouts.back()[g].ref) << g;
                    EXPECT_EQ(alone.target_entity, layouts.back()[g].target_entity) << g;
                }
            }
            for (u64 g = 0; g < n; ++g)
            {
                EXPECT_EQ(layouts[0][g].tuples, layouts[1][g].tuples) << g;
                EXPECT_EQ(layouts[0][g].ref, layouts[1][g].ref) << g;
            }
        }
    }
}

TEST(EncoderHistoryActions, TheCapacityFormKeepsTheBatchAndCapacityBoundsHoldIt)
{
    const auto table = rl::TaskTable::single(test::pddl_task("blocks", "smedium"));
    const u64 n = 40;
    const u32 steps = 3;
    const test::Rows rows = test::random_walk(*table, 0, n, 5);
    for (const bool every_step : {false, true})
    {
        SCOPED_TRACE(every_step);
        std::vector<std::vector<Step>> per_row = random_histories(*table, n, steps, 9);
        if (every_step)
            // every row has every step, each with an action of one schema: the bound of its relation is reached
            for (auto& row : per_row)
            {
                row.assign(steps, {});
                for (Step& step : row)
                    step = {0, {}, "stack", {0, 1}};
            }
        const ActionHistory history = make_history(*table, per_row, steps);
        const auto encoder = FlatEncoder::create(table, history_options(true, true, steps));
        const EncodingSchema& schema = encoder->schema();
        EncodeInput in = input_of(rows);
        in.history = history.input();
        const auto exact = encoder->encode(in);
        const CapacityBounds bounds = capacity_bounds(encoder->context(), {.graphs = n, .actions = false});
        const auto counts = ints(*exact, "relation_offsets");
        std::vector<u64> tuples(schema.num_relations(), 0);
        for (u64 g = 0; g < n; ++g)
            for (u32 r = 0; r < schema.num_relations(); ++r)
                tuples[r] += static_cast<u64>(counts[g * schema.num_relations() + r + 1] - counts[g * schema.num_relations() + r]);
        for (u32 r = 0; r < schema.num_relations(); ++r)
        {
            EXPECT_LE(tuples[r], bounds.relation_tuples[r]) << schema.relation(r).name;
            if (schema.relation(r).lane == Lane::History && bounds.relation_tuples[r] != 0)
            {
                EXPECT_EQ(bounds.relation_exact[r], 0) << schema.relation(r).name;
            }
        }
        EXPECT_EQ(bounds.relation_tuples[*schema.find("_hist_next_")], n * (steps - 1));
        EXPECT_EQ(bounds.relation_tuples[*schema.find("stack[hist]")], n * steps);
        if (every_step)
        {
            EXPECT_EQ(tuples[*schema.find("stack[hist]")], n * steps);
        }
        EXPECT_LE(ints(*exact, "entity_ref").size(), bounds.entities);
        EXPECT_LE(ints(*exact, "relation_args").size(), bounds.args);
        EXPECT_LE(ints(*exact, "target_entity").size(), bounds.targets);
        EXPECT_LE(ints(*exact, "history_entity").size(), bounds.history);
        // the capacity form of the bounds holds the batch
        ThreadPool pool(1);
        EncodeScratch scratch;
        FlatSizes sizes;
        const BatchShape shape{n, bounds.entities, bounds.args, bounds.targets, bounds.history};
        const auto padded = encoder->encode_capacity(in, shape, pool, scratch, sizes);
        EXPECT_FALSE(sizes.overflowed());
        validate(*padded, schema);
        const auto a = decode(*exact, schema), b = decode(*padded, schema);
        for (u64 g = 0; g < n; ++g)
            EXPECT_EQ(a[g].tuples, b[g].tuples) << g;
    }
}

// ------------------------------------------------------------------------------------------------ streams

TEST(EncoderHistoryActions, StreamsEqualTheBatch)
{
    const auto table = rl::TaskTable::single(test::pddl_task("blocks", "smedium"));
    const u64 n = 24;
    const test::Rows rows = test::random_walk(*table, 0, n, 9);
    const auto per_row = random_histories(*table, n, 5, 1);
    const ActionHistory history = make_history(*table, per_row);
    const auto encoder = FlatEncoder::create(table, history_options(true, true, 3));
    EncodeInput all = input_of(rows);
    all.history = history.input();
    const auto reference = encoder->encode(all);
    ThreadPool pool(1);

    struct Slice
    {
        test::Rows rows;
        ActionHistory history;
        EncodeInput input;
    };
    auto slice = [&](u64 from, u64 to, bool masks)
    {
        auto s = std::make_unique<Slice>();
        s->rows.words = rows.words;
        s->rows.data.assign(rows.data.begin() + static_cast<std::ptrdiff_t>(from * rows.words),
                            rows.data.begin() + static_cast<std::ptrdiff_t>(to * rows.words));
        s->rows.task_ids.assign(to - from, 0);
        s->history = make_history(*table, {per_row.begin() + static_cast<std::ptrdiff_t>(from),
                                           per_row.begin() + static_cast<std::ptrdiff_t>(to)});
        s->input = input_of(s->rows);
        s->input.history = s->history.input(masks);
        return s;
    };
    {
        FlatStream stream(encoder);
        for (u64 from = 0; from < n; from += 7)
            stream.append(slice(from, std::min(n, from + 7), true)->input);
        expect_same_bytes(*stream.flush(pool), *reference, "stream");
    }
    {
        // a mutable stream: rows under indices in order, every third replaced by the next row's and back
        FlatMutableStream stream(encoder);
        for (u64 g = 0; g < n; ++g)
        {
            const i64 index = static_cast<i64>(g);
            stream.append(std::span<const i64>(&index, 1), slice(g, g + 1, true)->input);
        }
        for (u64 g = 0; g < n; g += 3)
        {
            const i64 index = static_cast<i64>(g);
            const u64 other = (g + 1) % n;
            stream.update(std::span<const i64>(&index, 1), slice(other, other + 1, true)->input);
        }
        for (u64 g = 0; g < n; g += 3)
        {
            const i64 index = static_cast<i64>(g);
            stream.update(std::span<const i64>(&index, 1), slice(g, g + 1, true)->input);
        }
        expect_same_bytes(*stream.flush(pool), *reference, "mutable stream");
    }
    {
        // rows whose steps have no masks, and rows without actions: their steps have no action
        const auto no_masks = slice(0, n, false);
        FlatStream stream(encoder);
        stream.append(no_masks->input);
        EncodeInput expected = no_masks->input;
        expect_same_bytes(*stream.flush(pool), *encoder->encode(expected), "no masks");
        EncodeInput literals = input_of(rows);
        literals.history = history.input();
        literals.history.action_schema = nullptr;
        literals.history.action_binding = nullptr;
        literals.history.action_width = 0;
        stream.append(literals);
        expect_same_bytes(*stream.flush(pool), *encoder->encode(literals), "no actions");
    }
}

// ------------------------------------------------------------------------------------------------ refusals

TEST(EncoderHistoryActions, InvalidActionsAreRefusedByTheBatchAndTheStream)
{
    const auto table = rl::TaskTable::single(test::pddl_task("blocks", "smedium"));
    const test::Rows rows = test::random_walk(*table, 0, 2, 1);
    const std::vector<std::vector<Step>> per_row = {{{-1, {}, "pick-up", {0}}, {0, {}, "stack", {0, 1}}},
                                                    {{0, {}, "put-down", {2}}}};
    const ActionHistory good = make_history(*table, per_row);
    const auto encoder = FlatEncoder::create(table, history_options(true, false));
    const u32 width = good.width;
    struct Case
    {
        const char* what;
        std::function<void(ActionHistory&)> corrupt;
        const char* message;
    };
    const i32 schemas = static_cast<i32>(table->num_schemas());
    const std::vector<Case> cases = {
        {"schema past the table", [&](ActionHistory& h) { h.schema[1] = schemas; }, "action schemas"},
        {"negative schema", [](ActionHistory& h) { h.schema[1] = -2; }, "action schemas"},
        {"object past the instance", [&](ActionHistory& h) { h.binding[1 * width + 1] = 3; }, "outside the instance"},
        {"negative object", [](ActionHistory& h) { h.binding[0] = -1; }, "outside the instance"},
        {"binding past the arity", [&](ActionHistory& h) { h.binding[0 * width + 1] = 0; }, "past the schema"},
        // row 1 has one valid step of two
        {"action on a padding step", [&](ActionHistory& h) { h.schema[3] = 0; h.binding[3 * width] = 0; },
         "padding step"},
    };
    ThreadPool pool(1);
    for (const Case& c : cases)
    {
        SCOPED_TRACE(c.what);
        ActionHistory bad = good;
        c.corrupt(bad);
        EncodeInput in = input_of(rows);
        in.history = bad.input();
        try
        {
            (void)encoder->encode(in);
            ADD_FAILURE() << "encoded";
        }
        catch (const std::invalid_argument& e)
        {
            EXPECT_NE(std::string(e.what()).find(c.message), std::string::npos) << e.what();
        }
        FlatStream stream(encoder);
        EXPECT_THROW(stream.append(in), std::invalid_argument);
        FlatMutableStream mutable_stream(encoder);
        const std::vector<i64> indices = {0, 1};
        EXPECT_THROW(mutable_stream.append(indices, in), std::invalid_argument);
        EXPECT_EQ(stream.size(), 0u);
    }
    // the arrays: actions without the option, bindings narrower than the table, no bindings
    EncodeInput in = input_of(rows);
    in.history = good.input();
    EXPECT_THROW((void)FlatEncoder::create(table, history_options(false, false))->encode(in), std::invalid_argument);
    EncodeInput narrow = in;
    narrow.history.action_width = width - 1;
    EXPECT_THROW((void)encoder->encode(narrow), std::invalid_argument);
    EncodeInput unbound = in;
    unbound.history.action_binding = nullptr;
    EXPECT_THROW((void)encoder->encode(unbound), std::invalid_argument);
    FlatStream stream(encoder);
    EXPECT_THROW(stream.append(narrow), std::invalid_argument);
    // the valid input encodes
    EXPECT_NO_THROW((void)encoder->encode(in));
}
