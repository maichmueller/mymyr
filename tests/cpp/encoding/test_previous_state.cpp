// The goals of a state compared with its previous state: the newly and the still (un)satisfied goals and subgoals as
// relations, nodes and targets, against the satisfied and the unsatisfied ones of the state and of the previous state.

#include "matrix.hpp"

#include "mymyr/core/thread_pool.hpp"
#include "mymyr/encoding/collate.hpp"
#include "mymyr/encoding/explain.hpp"
#include "mymyr/encoding/stream.hpp"
#include "mymyr/encoding/validate.hpp"

#include <gtest/gtest.h>

#include <map>
#include <set>
#include <string>
#include <tuple>

using namespace mymyr;
using namespace mymyr::encoding;
using namespace mymyr::test::encoding_matrix;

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
        i64 value = 0;
        if (info->dtype == rl::DType::U8)
            value = std::to_integer<u8>(*at);
        else if (info->dtype == rl::DType::I32)
        {
            i32 v;
            std::memcpy(&v, at, 4);
            value = v;
        }
        else
            std::memcpy(&value, at, 8);
        out.push_back(value);
    }
    return out;
}

/// A goal relation without its part: level, predicate and sign.
using Home = std::tuple<u32, i32, i32>;

/// One graph of a batch: the tuples of its goal relations with the graph's own entity ids and without the virtual
/// node of their predicate, and its goal nodes.
struct Graph
{
    std::map<std::pair<Home, GoalDerivation>, std::vector<Tuple>> goals;
    std::vector<i64> role, ref;
    i64 num_objects = 0;
    std::vector<std::pair<i64, i64>> targets;  // entity, group
};

bool is_goal(const Relation& r) { return r.lane == Lane::Goal || r.lane == Lane::GoalDerivation; }

std::vector<Graph> decode(const rl::ArrayBundle& bundle, const EncodingSchema& schema)
{
    const u64 R = schema.num_relations();
    const bool relation_major = schema.options().layout == Layout::Relation;
    const auto entity_offsets = ints(bundle, "entity_offsets"), num_objects = ints(bundle, "num_objects");
    const auto offsets = ints(bundle, "relation_offsets"), arg_offsets = ints(bundle, "relation_arg_offsets");
    const auto args = ints(bundle, "relation_args");
    const bool arrays = bundle.find("entity_role") != nullptr;
    const auto role = arrays ? ints(bundle, "entity_role") : std::vector<i64>{};
    const auto ref = arrays ? ints(bundle, "entity_ref") : std::vector<i64>{};
    const bool targets = schema.has_targets();
    const auto target_offsets = targets ? ints(bundle, "target_offsets") : std::vector<i64>{};
    const auto target_entity = targets ? ints(bundle, "target_entity") : std::vector<i64>{};
    const auto target_group = targets ? ints(bundle, "target_group") : std::vector<i64>{};
    const u64 G = entity_offsets.size() - 1;
    std::vector<Graph> out(G);
    for (u64 g = 0; g < G; ++g)
    {
        Graph& graph = out[g];
        graph.num_objects = num_objects[g];
        for (i64 e = entity_offsets[g]; e < entity_offsets[g + 1]; ++e)
        {
            graph.role.push_back(arrays ? role[static_cast<u64>(e)] : 0);
            graph.ref.push_back(arrays ? ref[static_cast<u64>(e)] : 0);
        }
        if (targets)
            for (i64 t = target_offsets[g]; t < target_offsets[g + 1]; ++t)
                graph.targets.emplace_back(target_entity[static_cast<u64>(t)] - entity_offsets[g],
                                           target_group[static_cast<u64>(t)]);
        for (u32 r = 0; r < R; ++r)
        {
            const Relation& relation = schema.relation(r);
            if (!is_goal(relation))
                continue;
            const u64 s = relation_major ? r * G + g : g * R + r;
            auto& tuples = graph.goals[{Home{*relation.level, relation.predicate, relation.sign},
                                        relation.derivation.value_or(GoalDerivation::Plain)}];
            for (i64 t = 0; t < offsets[s + 1] - offsets[s]; ++t)
            {
                Tuple tuple;
                for (u32 k = 0; k < relation.arity; ++k)
                    if (schema.slot_roles(r)[k] != SlotRole::Predicate)
                        tuple.push_back(args[static_cast<u64>(arg_offsets[s] + t * relation.arity + k)] -
                                        entity_offsets[g]);
                tuples.push_back(std::move(tuple));
            }
        }
    }
    return out;
}

bool has_goal_node(const EncodingSchema& schema, u32 relation)
{
    const auto roles = schema.slot_roles(relation);
    return !roles.empty() && (roles.front() == SlotRole::GoalTarget || roles.front() == SlotRole::SubgoalTarget);
}

/// The options of `o` with the satisfied and the unsatisfied goals as relations and a node for every goal, and nothing
/// that depends on the previous state.
FlatOptions divided(FlatOptions o)
{
    o.goal_derivations = {GoalDerivation::Satisfied, GoalDerivation::Unsatisfied};
    o.history = false;
    o.history_max_steps = {};
    o.predicate_virtual_nodes = false;
    o.entity_arrays = EntityArrays::Always;
    o.targets = {};
    o.nodes = std::vector<NodeName>{NodeKind::Object, NodeKind::Goal};
    if (o.max_goal_level)
        o.nodes->push_back(NodeKind::Subgoal);
    return o;
}

/// Checks the goal relations, nodes and targets of the batch of `encoder` for `in` against the batches of the divided
/// goals for its states and for its previous states. Returns per class (goal_classes) how many literals were seen.
std::array<u64, k_num_goal_classes> expect_parts(const FlatEncoder& encoder, const EncodeInput& in)
{
    std::array<u64, k_num_goal_classes> seen{};
    const EncodingSchema& schema = encoder.schema();
    const FlatOptions options = normalized(schema.options());
    const auto reference = FlatEncoder::create(encoder.table_ptr(), divided(schema.options()));
    EncodeInput now = in;
    now.history = {};
    now.previous = {};
    now.previous_derived = nullptr;
    now.previous_derived_stride = 0;
    EncodeInput before = now;
    before.states = in.previous;
    before.derived = in.previous_derived;
    before.derived_stride = in.previous_derived_stride;
    const auto bundle = encoder.encode(in);
    validate(*bundle, schema);
    const auto got = decode(*bundle, schema);
    const auto state = decode(*reference->encode(now), reference->schema());
    const auto previous = decode(*reference->encode(before), reference->schema());
    const std::array<GoalNodes, 2> nodes{goal_nodes(options, NodeKind::Goal), goal_nodes(options, NodeKind::Subgoal)};
    const bool roles = bundle->find("entity_role") != nullptr;
    for (u64 g = 0; g < got.size(); ++g)
    {
        const Graph &graph = got[g], &s = state[g], &b = previous[g];
        // the classes of the reference nodes, by the truth of their literal in the state and in the previous state
        const auto without_node = [](const Tuple& t) { return Tuple(t.begin() + 1, t.end()); };
        std::map<std::pair<Home, Tuple>, bool> held;
        std::map<std::pair<Home, Tuple>, std::pair<i64, u32>> literals;  // node of the reference, class
        for (const auto& [cell, tuples] : b.goals)
            for (const Tuple& t : tuples)
                held[{cell.first, without_node(t)}] = cell.second == GoalDerivation::Satisfied;
        std::map<i64, std::pair<u32, bool>> of_node;  // class, subgoal
        for (const auto& [cell, tuples] : s.goals)
            for (const Tuple& t : tuples)
            {
                const std::pair<Home, Tuple> literal{cell.first, without_node(t)};
                const bool holds = cell.second == GoalDerivation::Satisfied;
                const auto was = held.find(literal);
                if (was == held.end())
                {
                    ADD_FAILURE() << "graph " << g << ": the goals of the two references differ";
                    return seen;
                }
                const u32 kind = (holds ? 2u : 0u) + (holds != was->second ? 1u : 0u);
                literals[literal] = {t.front(), kind};
                of_node[t.front()] = {kind, std::get<0>(cell.first) != 0};
                ++seen[kind];
            }
        // the nodes: those of the reference whose class has one, in the same order
        i64 entity = graph.num_objects;
        if (static_cast<u64>(entity) < graph.role.size() &&
            (roles ? graph.role[static_cast<u64>(entity)] == static_cast<i64>(EntityRole::Auxiliary) : false))
            ++entity;
        std::map<i64, i64> entity_of;
        std::vector<std::pair<i64, i64>> targets;
        for (const auto& [node, about] : of_node)
        {
            const auto [kind, subgoal] = about;
            const GoalNodes& n = nodes[subgoal];
            if (!((n.nodes >> kind) & 1u))
                continue;
            entity_of[node] = entity;
            if (static_cast<u64>(entity) >= graph.role.size())
            {
                ADD_FAILURE() << "graph " << g << " has too few entities";
                return seen;
            }
            EXPECT_EQ(graph.role[static_cast<u64>(entity)], static_cast<i64>(goal_role(subgoal, n.node_part[kind])))
                << "graph " << g << " entity " << entity;
            EXPECT_EQ(graph.ref[static_cast<u64>(entity)], s.ref[static_cast<u64>(node)]) << "graph " << g;
            if ((n.targets >> kind) & 1u)
                targets.emplace_back(entity, static_cast<i64>(goal_group(subgoal, n.target_part[kind])));
            ++entity;
        }
        std::vector<std::pair<i64, i64>> got_targets;
        for (const auto& target : graph.targets)
            if (target.second != static_cast<i64>(TargetGroup::History))
                got_targets.push_back(target);
        EXPECT_EQ(got_targets, targets) << "graph " << g;
        const auto goal_entity = [](i64 role)
        {
            return role == static_cast<i64>(EntityRole::Goal) || role == static_cast<i64>(EntityRole::Subgoal) ||
                   (role >= static_cast<i64>(EntityRole::GoalSatisfied) &&
                    role <= static_cast<i64>(EntityRole::SubgoalKeptUnsatisfied));
        };
        EXPECT_EQ(static_cast<u64>(std::ranges::count_if(graph.role, goal_entity)), entity_of.size()) << "graph " << g;
        // the relations: the literals of their part, in the order of all of them
        for (u32 r = 0; r < schema.num_relations(); ++r)
        {
            const Relation& relation = schema.relation(r);
            if (!is_goal(relation))
                continue;
            const Home home{*relation.level, relation.predicate, relation.sign};
            const GoalDerivation part = relation.derivation.value_or(GoalDerivation::Plain);
            const bool noded = has_goal_node(schema, r);
            const GoalNodes& n = nodes[*relation.level != 0];
            EXPECT_EQ(noded, n.nodes != 0 && (goal_classes(part) & ~n.nodes) == 0) << relation.name;
            std::vector<Tuple> want;
            for (auto at = literals.lower_bound({home, {}}); at != literals.end() && at->first.first == home; ++at)
                if ((goal_classes(part) >> at->second.second) & 1u)
                {
                    Tuple tuple = at->first.second;
                    if (noded)
                        tuple.insert(tuple.begin(), entity_of.at(at->second.first));
                    want.push_back(std::move(tuple));
                }
            EXPECT_EQ(graph.goals.at({home, part}), want) << "graph " << g << " relation " << relation.name;
        }
        if (::testing::Test::HasFailure())
            return seen;
    }
    return seen;
}

void expect_same_bytes(const rl::ArrayBundle& a, const rl::ArrayBundle& b)
{
    ASSERT_EQ(a.arrays().size(), b.arrays().size());
    for (usize i = 0; i < a.arrays().size(); ++i)
    {
        const rl::ArrayInfo &x = a.arrays()[i], &y = b.arrays()[i];
        ASSERT_EQ(x.elements(), y.elements()) << x.name.str();
        EXPECT_EQ(std::memcmp(a.data(x), b.data(y), x.elements() * rl::dtype_bytes(x.dtype)), 0) << x.name.str();
    }
}

Batch layered_batch(const rl::TaskTablePtr& table, u64 count, bool walk, u64 seed)
{
    Batch b = make_batch(table, count, walk, seed);
    add_layered_rows(b, 3, 4, seed + 1);
    return b;
}

/// Every configuration with previous states.
std::vector<Config> every_config()
{
    std::vector<Config> out = previous_configs(false);
    for (Config& c : previous_configs(true))
        out.push_back(std::move(c));
    return out;
}

FlatOptions four_parts()
{
    FlatOptions o;
    o.goal_derivations = {GoalDerivation::AddedSatisfied, GoalDerivation::AddedUnsatisfied,
                          GoalDerivation::KeptSatisfied, GoalDerivation::KeptUnsatisfied};
    o.targets = {NodeKind::Goal};
    return o;
}

template<class F>
void expect_refused(F&& run, std::string_view part)
{
    try
    {
        run();
        ADD_FAILURE() << "no exception, expected one with: " << part;
    }
    catch (const std::invalid_argument& x)
    {
        EXPECT_NE(std::string_view(x.what()).find(part), std::string_view::npos) << x.what();
    }
}
}  // namespace

TEST(PreviousState, ThePartsAreTheChangesOfTheSatisfiedAndTheUnsatisfiedGoals)
{
    std::array<u64, k_num_goal_classes> seen{};
    for (const Corpus& c : corpus())
    {
        SCOPED_TRACE(c.name);
        Batch batch = layered_batch(c.table, 65, c.walk, 29);
        for (Config config : every_config())
            for (const bool constants : {false, true})
            {
                if (constants && !config.inputs.row_goals)
                    continue;
                SCOPED_TRACE(std::string(config.name) + (constants ? " with constant literals" : ""));
                config.inputs.constants = constants;
                for (const auto& [layout, index] : {std::pair{Layout::Graph, IndexType::I32},
                                                    {Layout::Relation, IndexType::I64}})
                {
                    const auto encoder = FlatEncoder::create(c.table, with(config.options, layout, index));
                    if (constants)
                        add_constant_rows(batch, encoder->context(), config.inputs.layers, 5, 31);
                    const auto now = expect_parts(*encoder, host_input(batch, batch.count, config.inputs));
                    for (u32 k = 0; k < k_num_goal_classes; ++k)
                        seen[k] += now[k];
                    if (HasFailure())
                        return;
                }
            }
    }
    for (const u64 literals : seen)
        EXPECT_GT(literals, 1000u);
}

TEST(PreviousState, DerivedWordsMayBeGivenForEitherState)
{
    const auto table = table_of("philosophers", {"p03-phil4", "p03-phil4-one-blocked"});
    const Batch batch = layered_batch(table, 80, true, 3);
    ASSERT_NE(batch.derived_words, 0u);
    for (const Config& config : every_config())
    {
        SCOPED_TRACE(config.name);
        const auto encoder = FlatEncoder::create(table, config.options);
        const EncodeInput both = host_input(batch, batch.count, config.inputs);
        const auto expected = encoder->encode(both);
        for (const u32 given : {0u, 1u, 2u})
        {
            EncodeInput in = both;
            if (!(given & 1u))
                in.derived = nullptr;
            if (!(given & 2u))
                in.previous_derived = nullptr;
            expect_same_bytes(*expected, *encoder->encode(in));
        }
    }
}

TEST(PreviousState, TheStateAsItsOwnPreviousStateChangesNothing)
{
    for (const Corpus& c : corpus())
    {
        SCOPED_TRACE(c.name);
        const Batch batch = layered_batch(c.table, 40, c.walk, 5);
        for (const Config& config : every_config())
        {
            SCOPED_TRACE(config.name);
            const auto encoder = FlatEncoder::create(c.table, config.options);
            EncodeInput in = host_input(batch, batch.count, config.inputs);
            in.previous = in.states;
            in.previous_derived = in.derived;
            const auto seen = expect_parts(*encoder, in);
            EXPECT_EQ(seen[1] + seen[3], 0u);
            for (const Graph& graph : decode(*encoder->encode(in), encoder->schema()))
                for (const auto& [cell, tuples] : graph.goals)
                    if (cell.second == GoalDerivation::AddedSatisfied ||
                        cell.second == GoalDerivation::AddedUnsatisfied)
                    {
                        EXPECT_TRUE(tuples.empty());
                    }
        }
    }
}

TEST(PreviousState, EveryThreadCountAndBatchSizeGivesTheSameGraphs)
{
    const auto table = table_of("features", {"p01", "p02", "p03", "p04"});
    const u64 count = 3 * k_graphs_per_member + 7;
    const Batch batch = layered_batch(table, count, true, 11);
    for (const Config& config : every_config())
    {
        SCOPED_TRACE(config.name);
        const auto encoder = FlatEncoder::create(table, config.options);
        const EncodeInput in = host_input(batch, count, config.inputs);
        const auto reference = encoder->encode(in);
        for (const u32 threads : {2u, 4u})
        {
            ThreadPool pool(threads);
            EncodeScratch scratch;
            expect_same_bytes(*reference, *encoder->encode(in, pool, scratch));
        }
        const EncodeInput few = host_input(batch, 9, config.inputs);
        const auto graphs = decode(*reference, encoder->schema());
        const auto alone = decode(*encoder->encode(few), encoder->schema());
        ASSERT_EQ(alone.size(), 9u);
        for (u64 g = 0; g < alone.size(); ++g)
        {
            EXPECT_EQ(alone[g].goals, graphs[g].goals);
            EXPECT_EQ(alone[g].role, graphs[g].role);
            EXPECT_EQ(alone[g].ref, graphs[g].ref);
            EXPECT_EQ(alone[g].targets, graphs[g].targets);
        }
        EncodeInput empty = host_input(batch, 0, config.inputs);
        EXPECT_EQ(encoder->encode(empty)->find("num_objects")->elements(), 0u);
    }
}

TEST(PreviousState, TheCapacityFormAndTheBoundsHoldEveryBatch)
{
    for (const Corpus& c : corpus())
    {
        SCOPED_TRACE(c.name);
        const Batch batch = layered_batch(c.table, 33, c.walk, 17);
        for (const Config& config : every_config())
        {
            SCOPED_TRACE(config.name);
            const auto encoder = FlatEncoder::create(c.table, config.options);
            const EncodeInput in = host_input(batch, batch.count, config.inputs);
            ThreadPool pool(1);
            EncodeScratch scratch;
            const FlatSizes sizes = encoder->count(in, pool, scratch);
            BatchShape fits{batch.count, sizes.entities + 5, sizes.args + 7, sizes.targets + 3, sizes.history + 2};
            FlatSizes got;
            const auto padded = encoder->encode_capacity(in, fits, pool, scratch, got);
            EXPECT_FALSE(got.overflowed());
            EXPECT_EQ(got.entities, sizes.entities);
            EXPECT_EQ(got.args, sizes.args);
            EXPECT_EQ(got.targets, sizes.targets);
            validate(*padded, encoder->schema());
            if (sizes.entities == 0)
                continue;
            fits.entities = sizes.entities - 1;
            const auto over = encoder->encode_capacity(in, fits, pool, scratch, got);
            EXPECT_TRUE(got.overflow & k_overflow_capacity);
        }
    }
}

TEST(PreviousState, TheNewlySatisfiedGoalsAreThoseOfADeltaHorizonFromThePreviousState)
{
    for (const auto& [domain, problem] : std::vector<std::pair<std::string, std::string>>{
             {"blocks", "smedium"}, {"gripper", "p01"}, {"features", "p01"}, {"philosophers", "p03-phil4"}})
    {
        SCOPED_TRACE(domain);
        const auto table = rl::TaskTable::single(test::pddl_task(domain, problem));
        const test::Rows roots = test::random_walk(*table, 0, 24, 5);
        const test::Horizon horizon = test::horizon_of(*table, roots, 1);
        FlatOptions delta;
        delta.horizon.mode = HorizonMode::Delta;
        delta.goal_derivations = {GoalDerivation::AddedSatisfied, GoalDerivation::AddedUnsatisfied};
        const auto expected_encoder = FlatEncoder::create(table, delta);
        const auto expected = expected_encoder->encode(horizon.input());
        // every node of a graph but the root is a row whose previous state is the root
        std::vector<u64> states, previous;
        std::vector<u64> graph_of;
        for (u64 g = 0; g < horizon.graphs(); ++g)
        {
            const auto node = [&](i64 k) { return horizon.nodes.begin() + k * horizon.words; };
            for (i64 k = horizon.node_offsets[g] + 1; k < horizon.node_offsets[g + 1]; ++k)
            {
                states.insert(states.end(), node(k), node(k + 1));
                previous.insert(previous.end(), node(horizon.node_offsets[g]), node(horizon.node_offsets[g] + 1));
                graph_of.push_back(g);
            }
        }
        FlatOptions flat;
        flat.goal_derivations = delta.goal_derivations;
        const auto encoder = FlatEncoder::create(table, flat);
        EncodeInput in;
        in.states = {states.data(), graph_of.size(), horizon.words, 0, 0};
        in.previous = {previous.data(), graph_of.size(), horizon.words, 0, 0};
        const auto graphs = decode(*encoder->encode(in), encoder->schema());
        std::vector<std::map<std::string, std::multiset<Tuple>>> got(horizon.graphs()), want(horizon.graphs());
        for (u64 k = 0; k < graphs.size(); ++k)
            for (const auto& [cell, tuples] : graphs[k].goals)
            {
                const auto& [level, predicate, sign] = cell.first;
                const std::string name = std::to_string(predicate) + (sign > 0 ? "+" : "-") +
                                         std::string(to_string(cell.second));
                for (const Tuple& tuple : tuples)
                    got[graph_of[k]][name].insert(
                        tuple.size() == 1 && tuple[0] >= graphs[k].num_objects ? Tuple{} : tuple);
            }
        const auto offsets = ints(*expected, "relation_offsets"), arg_offsets = ints(*expected, "relation_arg_offsets");
        const auto args = ints(*expected, "relation_args"), entities = ints(*expected, "entity_offsets");
        const auto objects = ints(*expected, "num_objects");
        const EncodingSchema& schema = expected_encoder->schema();
        u64 tuples = 0;
        for (u64 g = 0; g < horizon.graphs(); ++g)
            for (u32 r = 0; r < schema.num_relations(); ++r)
            {
                const Relation& relation = schema.relation(r);
                if (!relation.derivation)
                    continue;
                const u64 s = g * schema.num_relations() + r;
                const std::string name = std::to_string(relation.predicate) + (relation.sign > 0 ? "+" : "-") +
                                         std::string(to_string(*relation.derivation));
                for (i64 t = 0; t < offsets[s + 1] - offsets[s]; ++t, ++tuples)
                {
                    Tuple tuple;
                    for (u32 k = 1; k < relation.arity; ++k)  // after the node's state
                        tuple.push_back(args[static_cast<u64>(arg_offsets[s] + t * relation.arity + k)] - entities[g]);
                    want[g][name].insert(tuple.size() == 1 && tuple[0] >= objects[g] ? Tuple{} : tuple);
                }
            }
        EXPECT_GT(tuples, 0u);
        EXPECT_EQ(got, want);
    }
}

TEST(PreviousState, TheSlotMapsMapThePreviousStateToo)
{
    const auto fixed = test::pddl_task("blocks", "probBLOCKS-8-0");
    TaskOptions options;
    options.atoms = TaskOptions::Atoms::Lazy;
    const auto lazy = Task::create(fixed->data(), options);
    const auto twin = lazy->frozen();
    const auto map = lazy->slot_map_to(*twin)->snapshot();
    const State source = lazy->initial_state(), destination = twin->initial_state();
    const auto encoder = FlatEncoder::create(lazy, four_parts());
    // the previous state without the first atom of the state
    std::vector<u64> before(source.words().begin(), source.words().end()), mapped(destination.size_words(), 0);
    before[0] &= before[0] - 1;
    for (u32 slot = 0; slot < map->size(); ++slot)
        if (test_bit(before.data(), slot))
            set_bit(mapped.data(), (*map)[slot]);
    EncodeInput in;
    in.states = {destination.words().data(), 1, destination.size_words(), 0};
    in.previous = {mapped.data(), 1, destination.size_words(), 0};
    const auto expected = encoder->encode(in);
    in.states = {source.words().data(), 1, source.size_words(), 0};
    in.previous = {before.data(), 1, source.size_words(), 0};
    in.slot_map = map->data();
    in.slot_map_size = static_cast<u32>(map->size());
    expect_same_bytes(*expected, *encoder->encode(in));
}

TEST(PreviousState, InputsThatDoNotFitAreRefused)
{
    const auto table = table_of("philosophers", {"p03-phil4"});
    const auto encoder = FlatEncoder::create(table, four_parts());
    const Batch batch = make_batch(table, 4, true, 3);
    const auto encode = [&](auto&& change, const FlatEncoder& with_)
    {
        EncodeInput in = host_input(batch, batch.count, Inputs{true, false, false, 0, false, false, false, true});
        change(in);
        (void)with_.encode(in);
    };
    encode([](EncodeInput&) {}, *encoder);
    expect_refused([&] { encode([](EncodeInput& in) { in.previous = {}; }, *encoder); },
                   "this schema compares with a previous state");
    const auto plain = FlatEncoder::create(table, FlatOptions{});
    expect_refused([&] { encode([](EncodeInput&) {}, *plain); }, "previous states are given");
    expect_refused([&] { encode([](EncodeInput& in) { in.previous.rows = 3; }, *encoder); }, "previous");
    std::vector<u64> foreign = batch.previous;
    foreign[batch.words * 2 + batch.words - 1] |= u64{1} << 63;
    if (table->task(0)->atoms().fluent_slots() % 64 != 0)
    {
        expect_refused([&] { encode([&](EncodeInput& in) { in.previous.data = foreign.data(); }, *encoder); },
                       "the previous state of row 2 sets an atom bit its instance does not have");
    }
}

TEST(PreviousState, ExplainListsThePreviousStateAndTheNodesOfTheParts)
{
    const auto table = table_of("blocks", {"smedium"});
    const Explanation e = explain(FlatEncoder::create(table, four_parts())->context());
    EXPECT_TRUE(std::ranges::any_of(e.inputs, [](const auto& in) { return in.name == "previous" && !in.optional; }));
    std::set<std::string> nodes;
    for (const NodePlan& plan : e.nodes)
        nodes.insert(plan.name);
    for (const char* name : {"goal_added_satisfied", "goal_added_unsatisfied", "goal_kept_satisfied",
                             "goal_kept_unsatisfied"})
        EXPECT_TRUE(nodes.contains(name)) << name;
    const Explanation without = explain(FlatEncoder::create(table, FlatOptions{})->context());
    EXPECT_TRUE(std::ranges::none_of(without.inputs, [](const auto& in) { return in.name == "previous"; }));
}

TEST(PreviousState, CollatedBatchesHoldTheSameGraphs)
{
    const auto table = table_of("features", {"p01", "p02", "p03", "p04"});
    const Batch batch = layered_batch(table, 40, true, 11);
    for (const Config& config : every_config())
        for (const Layout layout : {Layout::Graph, Layout::Relation})
        {
            SCOPED_TRACE(config.name);
            const auto encoder = FlatEncoder::create(table, with(config.options, layout, IndexType::I32));
            const auto many = encoder->encode(host_input(batch, batch.count, config.inputs));
            const auto few = encoder->encode(host_input(batch, 13, config.inputs));
            const auto none = encoder->encode(host_input(batch, 0, config.inputs));
            const std::vector<std::shared_ptr<const rl::ArrayBundle>> parts{few, none, many};
            const auto collated = collate(parts);
            validate(*collated, encoder->schema());
            const auto got = decode(*collated, encoder->schema()), of_many = decode(*many, encoder->schema());
            ASSERT_EQ(got.size(), 13 + of_many.size());
            for (u64 g = 0; g < got.size(); ++g)
            {
                const Graph& want = of_many[g < 13 ? g : g - 13];
                EXPECT_EQ(got[g].goals, want.goals);
                EXPECT_EQ(got[g].role, want.role);
                EXPECT_EQ(got[g].ref, want.ref);
                EXPECT_EQ(got[g].targets, want.targets);
            }
        }
}

/// The rows [from, from + n) of `in`, whose per-row arrays have row strides.
EncodeInput slice(const EncodeInput& in, u64 from, u64 n)
{
    EncodeInput out = in;
    out.states.data = in.states.row(from);
    out.states.rows = out.previous.rows = n;
    out.previous.data = in.previous.row(from);
    out.task_ids = in.task_ids + from;
    out.derived = in.derived ? in.derived + from * in.derived_stride : nullptr;
    out.previous_derived = in.previous_derived ? in.previous_derived + from * in.previous_derived_stride : nullptr;
    out.goal_pos = in.goal_pos ? in.goal_pos + from * in.goal_stride : nullptr;
    out.goal_neg = in.goal_neg ? in.goal_neg + from * in.goal_stride : nullptr;
    out.goal_derived_pos = in.goal_derived_pos ? in.goal_derived_pos + from * in.goal_derived_stride : nullptr;
    out.goal_derived_neg = in.goal_derived_neg ? in.goal_derived_neg + from * in.goal_derived_stride : nullptr;
    return out;
}

TEST(PreviousState, StreamsKeepThePreviousStateOfEachRow)
{
    ThreadPool pool(1);
    const auto table = table_of("features", {"p01", "p02", "p03", "p04"});
    const Batch batch = make_batch(table, 30, true, 21);
    for (const Config& config : previous_configs(false))
    {
        SCOPED_TRACE(config.name);
        const auto encoder = FlatEncoder::create(table, config.options);
        const EncodeInput all = host_input(batch, batch.count, config.inputs);
        const auto expected = encoder->encode(all);
        FlatStream stream(encoder);
        for (const u64 first : {0u, 1u, 12u})
            stream.append(slice(all, first, first == 0 ? 1 : first == 1 ? 11 : 18));
        expect_same_bytes(*expected, *stream.flush(pool));
        // under descending indices, and with rows replaced: the rows in the order of their indices
        FlatMutableStream store(encoder);
        for (u64 g = batch.count; g-- > 0;)
            store.append(std::vector<i64>{static_cast<i64>(g)}, slice(all, (g + 7) % batch.count, 1));
        for (u64 g = 0; g < batch.count; ++g)
            store.update(std::vector<i64>{static_cast<i64>(g)}, slice(all, g, 1));
        expect_same_bytes(*expected, *store.flush(pool));
    }
}

TEST(PreviousState, StreamsRefuseRowsWithoutTheirPreviousState)
{
    ThreadPool pool(1);
    const auto table = table_of("philosophers", {"p03-phil4"});
    const auto encoder = FlatEncoder::create(table, four_parts());
    const Batch batch = make_batch(table, 6, true, 5);
    const Inputs given{true, false, false, 0, false, false, false, true};
    const EncodeInput rows = host_input(batch, batch.count, given);
    ASSERT_NE(rows.previous_derived, nullptr);
    FlatStream stream(encoder), plain(FlatEncoder::create(table, FlatOptions{}));
    stream.append(slice(rows, 0, 3));
    const auto append = [&](FlatStream& to, auto&& change)
    {
        EncodeInput in = slice(rows, 3, 3);
        change(in);
        to.append(in);
    };
    expect_refused([&] { append(stream, [](EncodeInput& in) { in.previous = {}; }); },
                   "this schema compares with a previous state");
    expect_refused([&] { append(stream, [](EncodeInput& in) { in.previous.rows = 2; }); },
                   "the previous states are 2 rows");
    expect_refused([&] { append(stream, [](EncodeInput& in) { in.previous_derived = nullptr; }); },
                   "the derived words of the previous states");
    expect_refused([&] { append(plain, [](EncodeInput&) {}); }, "previous states are given");
    append(stream, [](EncodeInput&) {});
    expect_same_bytes(*encoder->encode(rows), *stream.flush(pool));
}

TEST(PreviousState, AStreamMapsThePreviousStateToTheSlotsOfItsTask)
{
    ThreadPool pool(1);
    const auto fixed = test::pddl_task("blocks", "probBLOCKS-8-0");
    TaskOptions options;
    options.atoms = TaskOptions::Atoms::Lazy;
    const auto lazy = Task::create(fixed->data(), options);
    const auto twin = lazy->frozen();
    const auto map = lazy->slot_map_to(*twin)->snapshot();
    const State source = lazy->initial_state();
    const auto encoder = FlatEncoder::create(lazy, four_parts());
    std::vector<u64> before(source.words().begin(), source.words().end());
    before[0] &= before[0] - 1;
    EncodeInput in;
    in.states = {source.words().data(), 1, source.size_words(), 0};
    in.previous = {before.data(), 1, source.size_words(), 0};
    in.slot_map = map->data();
    in.slot_map_size = static_cast<u32>(map->size());
    FlatStream stream(encoder);
    stream.append(in);
    expect_same_bytes(*encoder->encode(in), *stream.flush(pool));
}
