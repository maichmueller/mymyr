#include "lane_barrier.hpp"
#include "matrix.hpp"

#include <algorithm>
#include <array>
#include <map>
#include <string>
#include <thread>
#include <tuple>

using namespace mymyr;
namespace ed = mymyr::encoding::detail;
using namespace mymyr::test::encoding_matrix;

namespace
{
struct Destination
{
    std::map<std::string, std::vector<std::byte>> arrays;
    explicit Destination(const rl::ArrayBundle& reference)
    {
        for (const auto& a : reference.arrays())
        {
            const auto* first = static_cast<const std::byte*>(reference.data(a));
            arrays[a.name.str()] = {first, first + a.elements() * rl::dtype_bytes(a.dtype)};
        }
    }
    template<class T> T* at(const char* name)
    {
        const auto it = arrays.find(name);
        return it == arrays.end() ? nullptr : reinterpret_cast<T*>(it->second.data());
    }
    void dirty(const char* name)
    {
        const auto it = arrays.find(name);
        if (it != arrays.end())
            std::fill(it->second.begin(), it->second.end(), std::byte{0xa5});
    }
    /// The first byte of each array that differs from `other`'s, or nothing.
    std::string difference(const Destination& other) const
    {
        std::string out;
        for (const auto& [name, bytes] : arrays)
        {
            const auto& expected = other.arrays.at(name);
            const auto at = std::ranges::mismatch(bytes, expected).in1 - bytes.begin();
            if (bytes != expected)
                out += name + " at byte " + std::to_string(at) + " of " + std::to_string(expected.size()) + "; ";
        }
        return out;
    }
    template<class I> ed::GraphOut<I> out(u64 graphs)
    {
        return {graphs, at<I>("num_objects"), at<I>("relation_counts"), at<I>("relation_offsets"),
                at<I>("relation_arg_offsets"), at<I>("relation_args"), at<u8>("entity_role"), at<I>("entity_ref"),
                at<u8>("goal_complete"), at<I>("target_offsets"), at<I>("target_entity"), at<u8>("target_group"),
                at<I>("history_offsets"), at<I>("history_entity"), at<i32>("history_dt")};
    }
};

auto totals(const ed::GraphTotals& t)
{
    return std::tuple{t.entities, t.tuples, t.args,  t.targets,        t.goal_entities, t.actions,
                      t.virtuals, t.flags,  t.subgoal_entities, t.history_steps, t.history_targets, t.goal_targets};
}

/// The lanes of a group as threads: what the lanes of a warp are to a kernel.
class ThreadGroup
{
public:
    static constexpr u32 k_lanes = 32;
    struct Shared
    {
        mymyr::test::LaneBarrier barrier;
        std::array<u64, k_lanes> slots{};
        explicit Shared(u32 lanes) : barrier(lanes) {}
    };

    ThreadGroup(Shared& shared, u32 lane, u32 size) : m_shared(&shared), m_lane(lane), m_size(size) {}
    u32 lane() const { return m_lane; }
    u32 size() const { return m_size; }
    void sync() const { m_shared->barrier.arrive_and_wait(); }
    u64 sum(u64 x) const { return over_lanes(x, m_size, [](u64 a, u64 b) { return a + b; }); }
    u32 sum(u32 x) const { return static_cast<u32>(sum(u64{x})); }
    u32 bit_or(u32 x) const { return static_cast<u32>(over_lanes(x, m_size, [](u64 a, u64 b) { return a | b; })); }
    u32 exclusive_scan(u32 x, u32& total) const
    {
        const u64 before = over_lanes(x, m_lane, [](u64 a, u64 b) { return a + b; });
        total = sum(x);
        return static_cast<u32>(before);
    }

private:
    /// The words of the lanes [0, end) combined.
    template<class Op>
    u64 over_lanes(u64 x, u32 end, Op op) const
    {
        m_shared->slots[m_lane] = x;
        sync();
        u64 out = 0;
        for (u32 k = 0; k < end; ++k)
            out = op(out, m_shared->slots[k]);
        sync();
        return out;
    }

    Shared* m_shared;
    u32 m_lane, m_size;
};

/// The arrays that the plain functions and the group functions write for the batch, against the encoder's. `lanes`: 1
/// for SoloGroup, else a ThreadGroup of as many lanes. `Rows` are the parts of the rows (ed::RowParts).
template<class I, u32 Rows>
void compare_rows(const Batch& batch, const Config& config, encoding::Layout layout, u32 lanes)
{
    const auto encoder = encoding::FlatEncoder::create(batch.table, with(config.options, layout,
        sizeof(I) == 8 ? encoding::IndexType::I64 : encoding::IndexType::I32));
    const auto in = host_input(batch, batch.count, config.inputs);
    const auto reference = encoder->encode(in);
    const u64 G = batch.count, R = encoder->schema().num_relations();
    Destination expected(*reference), plain(*reference), grouped(*reference);
    for (Destination* dst : {&plain, &grouped})
        for (const char* name : {"num_objects", "relation_counts", "relation_args", "entity_role", "entity_ref",
                                 "goal_complete", "target_entity", "target_group", "history_entity", "history_dt"})
            dst->dirty(name);
    for (Destination* dst : {&plain, &grouped})
    {
        if (layout == encoding::Layout::Graph)
            for (const char* name : {"relation_offsets", "relation_arg_offsets"})
            {
                dst->dirty(name);
                dst->at<I>(name)[G * R] = expected.at<I>(name)[G * R];
            }
        for (const char* name : {"target_offsets", "history_offsets"})
            if (dst->at<I>(name))
            {
                dst->dirty(name);
                dst->at<I>(name)[G] = expected.at<I>(name)[G];
            }
    }
    struct Positions
    {
        const I* offsets;
        const I* arguments;
        u32 count(u64 s) const { return static_cast<u32>(offsets[s + 1] - offsets[s]); }
        u64 args(u64 s, u32) const { return static_cast<u64>(arguments[s]); }
        u64 numeric_before(u64 s, u64 block) const { return static_cast<u64>(offsets[s]) - block; }
    } positions{expected.at<I>("relation_offsets"), expected.at<I>("relation_arg_offsets")};
    const auto view = encoder->context().view();
    std::vector<std::vector<u32>> counts(G), group_counts(G), ranks(G);
    std::vector<std::vector<u64>> levels(G);
    std::vector<ed::GraphTotals> sizes(G), group_sizes(G * lanes);
    // the inputs of graph g for one lane of `grp`, with its levels in `storage`, which the lanes share
    const ed::LayerSource source{in.subgoals, in.history, encoder->schema().options().history_max_steps.value_or(0),
                                 in.subgoal_constants};
    const auto row_of = [&](const auto& grp, u64 g, const ed::InstanceView& v, ed::RowLayers& layers, u64* storage)
    {
        ed::RowInput row{batch.states.data() + g * batch.words,
                         batch.derived_words ? batch.derived.data() + g * batch.derived_words : nullptr};
        if (config.inputs.previous)
        {
            row.previous = batch.previous.data() + g * batch.words;
            row.previous_derived =
                batch.derived_words ? batch.previous_derived.data() + g * batch.derived_words : nullptr;
        }
        if (config.inputs.row_goals)
        {
            row.goal_pos = batch.goal_pos.data() + g * batch.words;
            row.goal_neg = batch.goal_neg.data() + g * batch.words;
            if (config.inputs.derived_goals && batch.derived_words)
            {
                row.goal_derived_pos = batch.goal_derived_pos.data() + g * batch.derived_words;
                row.goal_derived_neg = batch.goal_derived_neg.data() + g * batch.derived_words;
            }
            if (in.goal_constants.rows)
                row.goal_constants = ed::constant_rows(in.goal_constants, g);
        }
        if (source.layered() && ed::bind_layers(source, g, layers))
        {
            row.layers = &layers;
            ed::bind_levels(grp, v, row, layers, storage);
        }
        return row;
    };
    const auto offset = [&](const char* name, u64 g)
    { return expected.at<I>(name) ? static_cast<u64>(expected.at<I>(name)[g]) : 0; };
    // counts and writes graph g with the plain functions (`solo`) or as one lane of `grp`
    const auto write = [&](const auto& grp, bool solo, u64 g, const ed::GraphOut<I>& out)
    {
        const auto v = ed::instance_view(view, static_cast<u32>(batch.task_ids[g]));
        ed::RowLayers layers;
        const ed::RowInput row = row_of(grp, g, v, layers, levels[g].data());
        u32* const cells = (solo ? counts : group_counts)[g].data();
        u32* const scratch = ranks[g].data();
        const ed::GraphTotals t = solo ? ed::count_graph<Rows>(v, row, cells, scratch)
                                       : ed::count_graph_group<Rows>(grp, v, row, cells, scratch);
        (solo ? sizes[g] : group_sizes[g * lanes + grp.lane()]) = t;
        grp.sync();
        const u64 entity = offset("entity_offsets", g), target = offset("target_offsets", g),
                  history = offset("history_offsets", g);
        if (layout == encoding::Layout::Graph)
        {
            const u64 tuple = offset("relation_offsets", g * R), arg = offset("relation_arg_offsets", g * R);
            if (solo)
                ed::fill_graph<I, Rows>(v, row, g, tuple, arg, entity, t, out, target, scratch, cells, history);
            else
                ed::fill_graph_group<I, Rows>(grp, v, row, g, tuple, arg, entity, t, out, target, scratch, cells,
                                              history);
        }
        else if (solo)
            ed::fill_graph_positioned<I, decltype(positions), Rows>(v, row, g, entity, t, out, positions, target,
                                                                    scratch, cells, history);
        else
            ed::fill_graph_positioned_group<I, decltype(positions), Rows>(grp, v, row, g, entity, t, out, positions,
                                                                          target, scratch, cells, history);
        grp.sync();
    };
    for (u64 g = 0; g < G; ++g)
    {
        const auto v = ed::instance_view(view, static_cast<u32>(batch.task_ids[g]));
        ASSERT_TRUE(!source.layered() || ed::layer_validity(v, source, g) == ed::LayerValidity::Valid);
        ed::RowLayers layers;
        const bool layered = source.layered() && ed::bind_layers(source, g, layers);
        levels[g].assign(layered ? ed::effective_layer_words(v, layers.subgoals) : 0, 0);
        const ed::CellList list =
            ed::cell_list(v, config.inputs.row_goals, false, layered && layers.subgoals.layers != 0,
                          layered && layers.history.masks.layers != 0, config.inputs.constants);
        counts[g].assign(list.count, 0);
        group_counts[g].assign(list.count, 0);
        ranks[g].assign(v.num_virtual, 0);
        write(ed::SoloGroup{}, true, g, plain.out<I>(G));
    }
    const auto lane = [&](const auto& grp)
    {
        for (u64 g = 0; g < G; ++g)
            write(grp, false, g, grouped.out<I>(G));
    };
    if (lanes == 1)
        lane(ed::SoloGroup{});
    else
    {
        ThreadGroup::Shared shared(lanes);
        std::vector<std::jthread> threads;
        for (u32 k = 0; k < lanes; ++k)
            threads.emplace_back([&, k] { lane(ThreadGroup(shared, k, lanes)); });
    }
    for (u64 g = 0; g < G; ++g)
        for (u32 k = 0; k < lanes; ++k)
            ASSERT_EQ(totals(sizes[g]), totals(group_sizes[g * lanes + k])) << "graph " << g << " lane " << k;
    ASSERT_EQ(counts, group_counts);
    EXPECT_EQ(plain.difference(expected), "");
    EXPECT_EQ(grouped.difference(expected), "");
}

template<class I>
void compare(const Batch& batch, const Config& config, encoding::Layout layout, u32 lanes = 1)
{
    if (config.inputs.previous)
        compare_rows<I, ed::k_row_layers | ed::k_row_previous>(batch, config, layout, lanes);
    else
        compare_rows<I, ed::k_row_layers>(batch, config, layout, lanes);
}

/// The case of the corpus, and the quarter of the option flags.
class EncodingLaneCorpus : public ::testing::TestWithParam<std::tuple<u32, u32>> {};

TEST_P(EncodingLaneCorpus, EverySupportedOptionEqualsThePlainForms)
{
    auto cases = corpus();
    for (const auto& [domain, problem] : std::vector<std::pair<std::string, std::string>>{
             {"logistics00", "probLOGISTICS-6-1"}, {"visitall", "test_problem"}, {"delivery", "test_problem"},
             {"blocks_flags", "p01"}, {"relay", "p01"}})
        cases.push_back({"additional", table_of(domain, {problem}), true});
    const auto [which, quarter] = GetParam();
    const auto& c = cases[which];
    const auto batch = make_batch(c.table, 33, c.walk, 13);
    for (u32 flags = 64 * quarter; flags < 64 * (quarter + 1); ++flags)
        for (u32 goals = 0; goals < 8; ++goals)
            for (u32 targets = 0; targets < 4; ++targets)
            {
                Config config{"options", {}, {}};
                auto& o = config.options;
                o.include_static = (flags & 1) != 0;
                o.include_derived = (flags & 2) != 0 ? encoding::DerivedRelations::All : encoding::DerivedRelations::None;
                o.nullary = (flags & 4) != 0  ? encoding::Nullary::Auxiliary
                            : (targets & 1) ? encoding::Nullary::Arity0
                                            : encoding::Nullary::Omit;
                o.equality = (flags & 8) != 0;
                o.predicate_virtual_nodes = (flags & 16) != 0;
                o.include_actions = (flags & 32) != 0;
                o.emit_counts = (flags & 64) != 0;
                o.entity_arrays = (flags & 128) ? encoding::EntityArrays::Always : encoding::EntityArrays::Auto;
                o.goal_derivations = {};
                for (u32 bit = 0; bit < 3; ++bit)
                    if (goals & (1u << bit))
                        o.goal_derivations.insert(static_cast<encoding::GoalDerivation>(bit));
                if (targets & 1) o.targets.push_back(encoding::NodeKind::Goal);
                if (targets & 2) o.targets.push_back(encoding::NodeKind::Action);
                o.goal_node_in = encoding::GoalNodeIn::Plain;
                if (((targets & 1) && !(goals & 1)) || ((targets & 2) && !o.include_actions))
                    continue;
                SCOPED_TRACE(::testing::Message() << c.name << " flags=" << flags << " goals=" << goals << " targets=" << targets);
                for (u32 input = 0; input < (goals ? (batch.derived_words ? 3u : 2u) : 1u); ++input)
                {
                    config.inputs = Inputs{true, input > 0, input > 1};
                    for (const auto layout : {encoding::Layout::Graph, encoding::Layout::Relation})
                    {
                        compare<i32>(batch, config, layout);
                        compare<i64>(batch, config, layout);
                    }
                }
            }
}
INSTANTIATE_TEST_SUITE_P(Corpus, EncodingLaneCorpus,
                         ::testing::Combine(::testing::Range(u32{0}, u32{11}), ::testing::Range(u32{0}, u32{4})));

TEST(EncodingLaneGroups, GoalNodesEqualThePlainForms)
{
    for (const auto& c : corpus())
    {
        SCOPED_TRACE(c.name);
        auto batch = make_batch(c.table, 33, c.walk, 13);
        add_layered_rows(batch, 3, 4, 14);
        for (const auto& list :
             {node_configs(), layered_node_configs(), previous_configs(false), previous_configs(true)})
            for (const Config& config : list)
            {
                SCOPED_TRACE(config.name);
                for (const auto layout : {encoding::Layout::Graph, encoding::Layout::Relation})
                {
                    compare<i32>(batch, config, layout);
                    compare<i64>(batch, config, layout);
                }
                if (HasFatalFailure())
                    return;
            }
    }
}

TEST(EncodingLaneGroups, GoalsOfConstantLiteralsEqualThePlainForms)
{
    for (const auto& c : corpus())
    {
        SCOPED_TRACE(c.name);
        auto batch = make_batch(c.table, 17, c.walk, 17);
        add_layered_rows(batch, 3, 4, 18);
        for (const auto& list : {configs(), node_configs(), layered_configs(), layered_node_configs(),
                                 previous_configs(false), previous_configs(true)})
            for (Config config : list)
            {
                if (!config.inputs.row_goals && config.inputs.layers == 0)
                    continue;
                SCOPED_TRACE(config.name);
                config.inputs.constants = true;
                add_constant_rows(batch, encoding::FlatEncoder::create(c.table, config.options)->context(),
                                  config.inputs.layers, 5, 19);
                for (const u32 lanes : {1u, 8u})
                    for (const auto layout : {encoding::Layout::Graph, encoding::Layout::Relation})
                        compare<i32>(batch, config, layout, lanes);
                if (HasFatalFailure())
                    return;
            }
    }
}

TEST(EncodingLaneGroups, SeveralLanesWriteWhatOneWrites)
{
    // the kernels' groups: 4 lanes count, 8 and 32 fill
    for (const auto& c : corpus())
    {
        SCOPED_TRACE(c.name);
        auto batch = make_batch(c.table, 9, c.walk, 15);
        add_layered_rows(batch, 3, 4, 16);
        for (const auto& list : {configs(), node_configs(), layered_configs(), layered_node_configs(),
                                 previous_configs(false), previous_configs(true)})
            for (const Config& config : list)
            {
                SCOPED_TRACE(config.name);
                compare<i32>(batch, config, encoding::Layout::Graph, 4);
                compare<i64>(batch, config, encoding::Layout::Relation, 8);
                if (HasFatalFailure())
                    return;
            }
        for (const Config& config : {configs()[1], configs().back(), node_configs()[2], layered_configs()[7],
                                     layered_node_configs()[1]})
        {
            SCOPED_TRACE(config.name);
            compare<i32>(batch, config, encoding::Layout::Graph, 32);
            compare<i32>(batch, config, encoding::Layout::Relation, 32);
        }
    }
}

TEST(EncodingLaneGroups, TheLanesShareTheWordsOrDealTheLiteralsOfAGoalCell)
{
    EXPECT_TRUE(ed::shares_goal_words(1, 40, 32));    // one literal somewhere in many words
    EXPECT_TRUE(ed::shares_goal_words(100, 40, 8));
    EXPECT_FALSE(ed::shares_goal_words(1, 1, 8));     // one word is read by every lane at once
    EXPECT_FALSE(ed::shares_goal_words(60, 1, 32));
    EXPECT_FALSE(ed::shares_goal_words(120, 2, 32));  // two lanes would write what 32 can
}

TEST(EncodingLaneGroups, SubgoalLevelsAndHistoryEqualThePlainForms)
{
    for (const auto& c : corpus())
    {
        SCOPED_TRACE(c.name);
        auto batch = make_batch(c.table, 33, c.walk, 13);
        add_layered_rows(batch, 3, 4, 14);
        for (const Config& config : layered_configs())
        {
            SCOPED_TRACE(config.name);
            for (const auto layout : {encoding::Layout::Graph, encoding::Layout::Relation})
            {
                compare<i32>(batch, config, layout);
                compare<i64>(batch, config, layout);
            }
            if (HasFatalFailure())
                return;
        }
    }
}
}

namespace
{
TEST(EncodingLaneGroups, ARowWithoutLayersLeavesTheLayerStorageUntouched)
{
    const auto table = table_of("philosophers", {"p03-phil4"});
    const auto encoder = encoding::FlatEncoder::create(table, configs().back().options);
    const auto v = ed::instance_view(encoder->context().view(), 0);
    const std::vector<u64> state(std::max<u32>(v.words, 1), 0);
    const ed::RowInput row{state.data(), nullptr};
    ASSERT_EQ(row.layers, nullptr);
    // the layer storage of a row that has neither subgoal layers nor history steps is never set: whatever it holds
    // (a kernel's local memory is not cleared) must not be read as layers
    alignas(ed::RowLayers) unsigned char bytes[sizeof(ed::RowLayers)];
    std::fill(std::begin(bytes), std::end(bytes), static_cast<unsigned char>(0xa5));
    auto& layers = *reinterpret_cast<ed::RowLayers*>(bytes);
    ed::bind_levels(ed::SoloGroup{}, v, row, layers, nullptr);
    for (const unsigned char byte : bytes)
        ASSERT_EQ(byte, 0xa5);
}

TEST(EncodingLaneGroups, TheLevelsOfARowAreAPointerAndAPresenceMask)
{
    // a device thread holds the layers of its row in local memory: the levels name their masks by one storage
    // pointer, the presence of each goal cell kind and the offsets of level_plane_offset, not by a pointer per kind;
    // the history steps add their dt and their actions
    EXPECT_LE(sizeof(ed::LevelPlanes), 32u);
    EXPECT_LE(sizeof(ed::RowLayers), 176u);
    const auto table = table_of("philosophers", {"p03-phil4"});
    const auto encoder = encoding::FlatEncoder::create(table, configs().back().options);
    const auto v = ed::instance_view(encoder->context().view(), 0);
    const std::vector<u64> state(v.words, 0), goal(v.words, 0);
    std::vector<u64> pos(2 * u64{v.words}, 0), neg(2 * u64{v.words}, 0);
    pos[0] = 1;        // level 1: a positive literal the state does not satisfy
    neg[v.words] = 2;  // level 2: a negative literal it satisfies
    const ed::MaskLayers raw{pos.data(), neg.data(), nullptr, nullptr, 2, v.words, 0};
    std::vector<u64> storage(ed::effective_layer_words(v, raw), 0);
    const ed::RowInput row{state.data(), nullptr, goal.data(), goal.data()};  // a row goal without literals
    const ed::LevelPlanes levels =
        ed::effective_layers(v, ed::goal_words(v, row), raw, state.data(), nullptr, storage.data());
    const auto kind = [](u32 level, bool negative, ed::GoalMode mode)
    { return (level << 4) | (negative ? 4u : 0u) | static_cast<u32>(mode); };
    EXPECT_EQ(levels.plane(kind(1, false, ed::GoalMode::Plain)),
              storage.data() + ed::level_plane_offset(v, raw, false, 0, 0));
    EXPECT_EQ(levels.plane(kind(1, false, ed::GoalMode::PlainNode)), levels.plane(kind(1, false, ed::GoalMode::Plain)));
    EXPECT_NE(levels.plane(kind(1, false, ed::GoalMode::Unsatisfied)), nullptr);
    EXPECT_EQ(levels.plane(kind(1, false, ed::GoalMode::Satisfied)), nullptr);
    EXPECT_EQ(levels.plane(kind(1, true, ed::GoalMode::Plain)), nullptr);
    EXPECT_NE(levels.plane(kind(2, true, ed::GoalMode::Satisfied)), nullptr);
    EXPECT_EQ(levels.plane(kind(2, true, ed::GoalMode::Unsatisfied)), nullptr);
    EXPECT_EQ(levels.plane(kind(2, false, ed::GoalMode::Plain)), nullptr);
    EXPECT_EQ(levels.plane(kind(3, false, ed::GoalMode::Plain)), nullptr);
    EXPECT_EQ(levels.plane(kind(1, false, ed::GoalMode::Plain) | 8u), nullptr);  // no derived masks
    // only the plain masks are stored: a satisfied or unsatisfied cell cuts its plain mask down by the state
    EXPECT_EQ(ed::effective_layer_words(v, raw), 2u * 2u * v.words);
    EXPECT_EQ(levels.plane(kind(2, true, ed::GoalMode::Satisfied)), levels.plane(kind(2, true, ed::GoalMode::Plain)));
    EXPECT_EQ(levels.plane(kind(1, false, ed::GoalMode::Unsatisfied)), levels.plane(kind(1, false, ed::GoalMode::Plain)));
}

TEST(EncodingLaneGroups, ALayerCountBeyondTheLevelsComputesNoMoreThanTheLevels)
{
    const auto table = table_of("philosophers", {"p03-phil4"});
    const auto encoder = encoding::FlatEncoder::create(table, configs().back().options);
    const auto v = ed::instance_view(encoder->context().view(), 0);
    ASSERT_GT(v.words, 0u);
    const std::vector<u64> state(v.words, 0);
    const ed::RowInput row{state.data(), nullptr};
    // a count no call gives (as an unbound layer view would hold): masks of that many layers, so that nothing is read
    // past them, and storage for that many, of which only the levels a goal cell kind can name are written
    constexpr u32 garbage = 1000;
    const std::vector<u64> pos(u64{garbage} * v.words, 0x5555555555555555ull), neg(u64{garbage} * v.words, 0);
    const ed::MaskLayers raw{pos.data(), neg.data(), nullptr, nullptr, garbage, v.words, 0};
    ed::MaskLayers levels = raw;
    levels.layers = ed::k_max_subgoal_levels;
    EXPECT_EQ(ed::level_count(raw), ed::k_max_subgoal_levels);
    EXPECT_EQ(ed::effective_layer_words(v, raw), ed::effective_layer_words(v, levels));
    constexpr u64 untouched = 0xa5a5a5a5a5a5a5a5ull;
    std::vector<u64> storage(u64{garbage} * 6 * v.words, untouched);
    (void)ed::effective_layers(v, ed::goal_words(v, row), raw, state.data(), nullptr, storage.data());
    const u64 used = ed::effective_layer_words(v, levels);
    for (u64 i = used; i < storage.size(); ++i)
        ASSERT_EQ(storage[i], untouched) << "word " << i << " of the storage past the levels";
}

TEST(EncodingLaneGroups, GoalStridesRejectOverlapAndAllowBroadcast)
{
    const auto table = table_of("philosophers", {"p03-phil4"});
    const auto batch = make_batch(table, 33, true, 101);
    const auto config = configs().back();
    const auto encoder = encoding::FlatEncoder::create(table, config.options);
    auto in = host_input(batch, 33, config.inputs);
    ASSERT_GT(batch.words, 0u);
    ASSERT_GT(batch.derived_words, 0u);
    ++in.goal_words;
    EXPECT_THROW((void)encoder->encode(in), std::invalid_argument);
    --in.goal_words;
    ++in.goal_derived_words;
    EXPECT_THROW((void)encoder->encode(in), std::invalid_argument);
    --in.goal_derived_words;
    in.goal_stride = in.goal_derived_stride = 0;
    EXPECT_NO_THROW((void)encoder->encode(in));
    ThreadPool pool(1);
    encoding::EncodeScratch scratch;
    encoding::FlatSizes sizes;
    EXPECT_THROW((void)encoder->encode_capacity(in, {32, 1000, 1000, 1000}, pool, scratch, sizes), std::invalid_argument);
}
}
