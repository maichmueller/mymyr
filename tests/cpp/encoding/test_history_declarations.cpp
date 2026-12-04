// The history of a preset run as declarations (HistoryExecution::Declarations: EncodingSpec::preset_history on the
// executor of relation definitions) against the built-in history cells: equal bytes, sizes, capacity bounds and
// refusals over random histories of several domains and options, both layouts and index types.

#include "support.hpp"

#include "mymyr/core/bitset.hpp"
#include "mymyr/encoding/capacity.hpp"
#include "mymyr/encoding/encoder.hpp"

#include <gtest/gtest.h>

#include <cstring>
#include <random>
#include <stdexcept>
#include <string>

using namespace mymyr;
using namespace mymyr::encoding;

namespace
{
/// Selects how history runs while it lives, and restores the built-in cells afterwards.
class Execution
{
public:
    explicit Execution(HistoryExecution execution) { set_history_execution(execution); }
    ~Execution() { set_history_execution(HistoryExecution::Native); }
    Execution(const Execution&) = delete;
    Execution& operator=(const Execution&) = delete;
};

/// The history arrays of rows of instance 0: random signed masks over the fluent and derived slots, dt, counts and
/// actions of the table's schemas over the instance's objects (none on padding steps).
struct History
{
    std::vector<u64> pos, neg, derived_pos, derived_neg;
    std::vector<i32> dt, count, schema, binding;
    u32 steps = 0, words = 0, derived_words = 0, width = 0;
    bool masks = true, derived = true, counts = true, actions = true;

    [[nodiscard]] HistoryInput input() const
    {
        HistoryInput in;
        in.masks.layers = steps;
        if (masks)
        {
            in.masks.pos = pos.data();
            in.masks.neg = neg.data();
            in.masks.words = words;
            in.masks.stride = u64{steps} * words;
            if (derived && derived_words != 0)
            {
                in.masks.derived_pos = derived_pos.data();
                in.masks.derived_neg = derived_neg.data();
                in.masks.derived_words = derived_words;
                in.masks.derived_stride = u64{steps} * derived_words;
            }
        }
        in.dt = dt.data();
        in.count = counts ? count.data() : nullptr;
        if (actions)
        {
            in.action_schema = schema.data();
            in.action_binding = binding.data();
            in.action_width = width;
        }
        return in;
    }
};

History random_history(const rl::TaskTable& table, u64 rows, u32 steps, std::mt19937_64& rng)
{
    const Task& task = *table.task(0);
    History h;
    h.steps = steps;
    h.words = table.words();
    h.derived_words = bits::words_for(task.atoms().derived_slots());
    h.width = table.label_width();
    const u32 fluent = task.atoms().fluent_slots(), derived = task.atoms().derived_slots();
    h.pos.assign(rows * steps * h.words, 0);
    h.neg = h.pos;
    h.derived_pos.assign(rows * steps * std::max(1u, h.derived_words), 0);
    h.derived_neg = h.derived_pos;
    h.dt.assign(rows * steps, 0);
    h.schema.assign(rows * steps, -1);
    h.binding.assign(rows * steps * h.width, -1);
    for (u64 r = 0; r < rows; ++r)
    {
        h.count.push_back(static_cast<i32>(rng() % (steps + 1)));
        for (u32 j = 0; j < steps; ++j)
        {
            const u64 at = r * steps + j;
            h.dt[at] = static_cast<i32>(rng() % 7) - 1;
            for (u32 s = 0; s < fluent; ++s)
            {
                const u64 roll = rng() % 6;
                if (roll == 0)
                    h.pos[at * h.words + (s >> 6)] |= u64{1} << (s & 63);
                else if (roll == 1)
                    h.neg[at * h.words + (s >> 6)] |= u64{1} << (s & 63);
            }
            for (u32 s = 0; s < derived; ++s)
            {
                const u64 roll = rng() % 5;
                if (roll == 0)
                    h.derived_pos[at * h.derived_words + (s >> 6)] |= u64{1} << (s & 63);
                else if (roll == 1)
                    h.derived_neg[at * h.derived_words + (s >> 6)] |= u64{1} << (s & 63);
            }
            // a valid step's action, or none; a padding step has none
            if (static_cast<i32>(j) >= h.count.back() || table.num_schemas() == 0 || rng() % 4 == 0)
                continue;
            const u32 schema = static_cast<u32>(rng() % table.num_schemas());
            h.schema[at] = static_cast<i32>(schema);
            for (u32 k = 0; k < table.schema_arities()[schema]; ++k)
                h.binding[at * h.width + k] = static_cast<i32>(rng() % task.num_objects());
        }
    }
    return h;
}

struct Outcome
{
    std::shared_ptr<const rl::ArrayBundle> bundle;
    std::string error;
    bool declared = false;
    CapacityBounds bounds;
};

Outcome encode(const rl::TaskTablePtr& table, const FlatOptions& options, const EncodeInput& in,
               HistoryExecution execution)
{
    const Execution scope(execution);
    Outcome out;
    const auto encoder = FlatEncoder::create(table, options);
    out.declared = encoder->context().declares_history();
    CapacityBoundsOptions bounds;
    bounds.graphs = 3;
    bounds.history_steps = 5;
    bounds.actions = false;
    out.bounds = capacity_bounds(encoder->context(), bounds);
    try
    {
        out.bundle = encoder->encode(in);
    }
    catch (const std::invalid_argument& e)
    {
        out.error = e.what();
    }
    return out;
}

/// Encodes `in` both ways and expects equal outcomes; returns whether it encoded.
bool expect_same(const rl::TaskTablePtr& table, const FlatOptions& options, const EncodeInput& in,
                 const std::string& where)
{
    const Outcome native = encode(table, options, in, HistoryExecution::Native);
    const Outcome declared = encode(table, options, in, HistoryExecution::Declarations);
    EXPECT_FALSE(native.declared) << where;
    EXPECT_TRUE(declared.declared) << where;
    EXPECT_EQ(native.error, declared.error) << where;
    EXPECT_EQ(native.bounds.entities, declared.bounds.entities) << where;
    EXPECT_EQ(native.bounds.args, declared.bounds.args) << where;
    EXPECT_EQ(native.bounds.targets, declared.bounds.targets) << where;
    EXPECT_EQ(native.bounds.history, declared.bounds.history) << where;
    if (!native.bundle || !declared.bundle)
    {
        EXPECT_EQ(native.bundle == nullptr, declared.bundle == nullptr) << where;
        return false;
    }
    const rl::ArrayBundle& a = *native.bundle;
    const rl::ArrayBundle& b = *declared.bundle;
    EXPECT_EQ(a.arrays().size(), b.arrays().size()) << where;
    for (const rl::ArrayInfo& info : a.arrays())
    {
        const rl::ArrayInfo* other = b.find(info.name.view());
        if (!other)
        {
            ADD_FAILURE() << where << ": no array " << info.name.view();
            continue;
        }
        EXPECT_EQ(info.dtype, other->dtype) << where << " " << info.name.view();
        EXPECT_EQ(info.elements(), other->elements()) << where << " " << info.name.view();
        if (info.elements() == other->elements() && info.dtype == other->dtype)
        {
            EXPECT_EQ(std::memcmp(a.data(info), b.data(*other), info.elements() * rl::dtype_bytes(info.dtype)), 0)
                << where << " " << info.name.view();
        }
    }
    return true;
}

/// The elements of array `name` of an encoded batch (0 without it).
u64 elements(const rl::TaskTablePtr& table, const FlatOptions& options, const EncodeInput& in, const char* name)
{
    const Execution scope(HistoryExecution::Declarations);
    const auto bundle = FlatEncoder::create(table, options)->encode(in);
    const rl::ArrayInfo* info = bundle->find(name);
    return info ? info->elements() : 0;
}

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

std::vector<std::pair<std::string, rl::TaskTablePtr>> tables()
{
    const auto lights = frontend::Domain::from_string(kLights, "lights.pddl");
    return {{"blocks", rl::TaskTable::single(test::pddl_task("blocks", "smedium")->frozen())},
            {"features", rl::TaskTable::single(test::pddl_task("features", "p01")->frozen())},
            {"lights", rl::TaskTable::single(Task::create(*lights->instantiate_string(kLightsProblem, "p.pddl")))}};
}

FlatOptions random_options(std::mt19937_64& rng)
{
    FlatOptions o;
    o.goal_derivations = {};
    o.history = true;
    o.history_actions = rng() % 3 != 0;
    o.history_order = rng() % 2 == 0;
    if (rng() % 2 == 0)
        o.history_max_steps = static_cast<u32>(1 + rng() % 3);
    o.targets = {};
    if (rng() % 2 == 0)
        o.targets.insert(TargetSource::History);
    o.nullary = static_cast<Nullary>(rng() % 3);
    o.predicate_virtual_nodes = rng() % 3 == 0;
    o.include_derived = static_cast<DerivedRelations>(rng() % 3);
    o.equality = rng() % 2 == 0;
    o.include_actions = rng() % 4 == 0;
    o.layout = rng() % 2 == 0 ? Layout::Graph : Layout::Relation;
    o.index = rng() % 2 == 0 ? IndexType::I32 : IndexType::I64;
    o.entity_arrays = rng() % 4 == 0 ? EntityArrays::Auto : EntityArrays::Always;
    o.emit_counts = rng() % 4 != 0;
    return o;
}
}  // namespace

TEST(HistoryDeclarations, RandomHistoriesEncodeAsTheBuiltInCellsDo)
{
    std::mt19937_64 rng(2026);
    u32 encoded = 0;
    u64 steps_encoded = 0, targets_encoded = 0;
    for (const auto& [name, table] : tables())
        for (u32 round = 0; round < 40; ++round)
        {
            const FlatOptions options = random_options(rng);
            const u64 rows = 1 + rng() % 6;
            const test::Rows states = test::random_walk(*table, 0, rows, rng());
            const u32 steps = std::array<u32, 5>{0, 1, 2, 4, 16}[rng() % 5];
            History h = random_history(*table, rows, steps, rng);
            h.masks = rng() % 5 != 0;
            h.derived = rng() % 3 != 0;
            h.counts = rng() % 4 != 0;
            h.actions = options.history_actions && rng() % 4 != 0;
            if (!h.counts)
                for (u64 at = 0; at < h.schema.size(); ++at)  // every step is valid: actions on all of them
                    if (h.schema[at] < 0 && table->num_schemas() != 0 && rng() % 2 == 0)
                    {
                        const u32 schema = static_cast<u32>(rng() % table->num_schemas());
                        h.schema[at] = static_cast<i32>(schema);
                        for (u32 k = 0; k < table->schema_arities()[schema]; ++k)
                            h.binding[at * h.width + k] = static_cast<i32>(rng() % table->task(0)->num_objects());
                    }
            EncodeInput in;
            in.states = states.view();
            in.task_ids = states.task_ids.data();
            in.history = h.input();
            const std::string where = name + " round " + std::to_string(round);
            if (!expect_same(table, options, in, where))
                continue;
            ++encoded;
            steps_encoded += elements(table, options, in, "history_entity");
            targets_encoded += elements(table, options, in, "target_entity");
        }
    // most histories encode, with steps and history targets
    EXPECT_GT(encoded, 80u);
    EXPECT_GT(steps_encoded, 200u);
    EXPECT_GT(targets_encoded, 200u);
}

TEST(HistoryDeclarations, RefusedHistoriesGiveTheBuiltInMessages)
{
    std::mt19937_64 rng(7);
    for (const auto& [name, table] : tables())
    {
        FlatOptions options = test::encoder_options();
        options.history = true;
        options.history_actions = true;
        options.history_order = true;
        options.targets = {TargetSource::History};
        const test::Rows states = test::random_walk(*table, 0, 3, 11);
        const History base = random_history(*table, 3, 4, rng);
        const auto check = [&](const std::string& what, const auto& change)
        {
            History h = base;
            change(h);
            EncodeInput in;
            in.states = states.view();
            in.task_ids = states.task_ids.data();
            in.history = h.input();
            EXPECT_FALSE(expect_same(table, options, in, name + ": " + what)) << name << ": " << what;
        };
        check("a count past the steps", [](History& h) { h.count[1] = 5; });
        check("a negative count", [](History& h) { h.count[2] = -1; });
        check("an action on a padding step", [](History& h)
              {
                  h.count[0] = 1;
                  h.schema[3] = 0;
              });
        check("a schema past the table's", [&](History& h)
              {
                  h.count[0] = 4;
                  h.schema[1] = static_cast<i32>(table->num_schemas());
              });
        check("an object past the instance's", [&](History& h)
              {
                  h.count[0] = 4;
                  u32 s = 0;
                  while (s < table->num_schemas() && table->schema_arities()[s] == 0)
                      ++s;
                  if (s == table->num_schemas())
                      h.schema[2] = 1000;
                  else
                  {
                      h.schema[2] = static_cast<i32>(s);
                      h.binding[2 * h.width] = static_cast<i32>(table->task(0)->num_objects());
                  }
              });
        check("a bit past the fluent slots", [&](History& h)
              {
                  h.count[1] = 4;
                  const u32 slot = h.words * 64 - 1;
                  if (slot >= table->task(0)->atoms().fluent_slots())
                      h.pos[(4 + 2) * h.words + (slot >> 6)] |= u64{1} << (slot & 63);
                  else
                      h.count[1] = 9;
              });
        check("narrow masks", [](History& h) { h.words = 0; });
    }
}
