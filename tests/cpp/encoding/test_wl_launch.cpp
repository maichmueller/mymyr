// The launches of a refinement on a device (encoding/wl_launch.hpp), with threads as the lanes of their workers: they
// give what the host's call gives, bit for bit, for every plan, with several workers and several lanes in each, out of
// scratch that holds anything before.

#include "wl_calls.hpp"

#include <gtest/gtest.h>

using namespace mymyr;
using namespace mymyr::encoding;
using namespace mymyr::test;
using namespace mymyr::test::wl_calls;
namespace em = mymyr::test::encoding_matrix;

namespace
{
/// What says how much of a batch is live.
struct Live
{
    const i64* graphs = nullptr;
    const i64* sizes = nullptr;
};

/// Runs `body(worker, group, line, first)` on `workers` groups of `lanes` threads, whose lanes [first * wide, ..) are
/// the group `line` too.
template<class Memory, class Body>
void run_launch(u64 workers, u32 lanes, u32 wide, const Memory& memory, const Body& body)
{
    const auto crew_of = [&](u32 members) { return std::make_unique<Crew>(members, [&memory] { memory.land(); }); };
    std::vector<std::unique_ptr<Crew>> crews, lines;
    for (u64 worker = 0; worker < workers; ++worker)
    {
        crews.push_back(crew_of(lanes));
        for (u32 line = 0; line < lanes / wide; ++line)
            lines.push_back(crew_of(wide));
    }
    std::vector<std::jthread> threads;
    for (u64 worker = 0; worker < workers; ++worker)
        for (u32 lane = 0; lane < lanes; ++lane)
            threads.emplace_back(
                [&, worker, lane]
                {
                    body(worker, CrewGroup{crews[worker].get(), lane},
                         CrewGroup{lines[worker * (lanes / wide) + lane / wide].get(), lane % wide}, lane / wide);
                });
    threads.clear();
    memory.land();
}

/// The call as cuda/src/wl.cu launches it. The scratch holds garbage and ends in a guard.
template<class I, class Memory = AtomicMemory>
Result by_launches(const wl::Rule& rule, const Batch& batch, const wl::Request& request, const wl::Tuning& tuning,
                   const Live& live = {}, const Memory& memory = {})
{
    const wl::BatchView<I>& view = [&]() -> const auto&
    {
        if constexpr (sizeof(I) == 8)
            return batch.arrays.wide;
        else
            return batch.arrays.narrow;
    }();
    constexpr u64 k_garbage = 0xa5a5a5a5a5a5a5a5;
    Result out = room_for(request, batch.extents, k_garbage);
    wl::Launch<I> p;
    p.request = request;
    p.extents = batch.extents;
    p.rule = rule.view();
    p.batch = view;
    p.batch.graphs = batch.extents.graphs;
    p.batch.numeric_skip = nullptr;
    for (u32 f = 0; f < p.rule.fields; ++f)
        p.field[f] = view.fields[f];
    p.plan = wl::plan_of(request, p.rule.set, p.extents, true, 64, tuning);
    constexpr usize k_guard = 64;
    Words scratch(p.plan.bytes / 8 + k_guard, k_garbage);
    p.scratch = reinterpret_cast<char*>(scratch.data());
    p.live = live.graphs;
    p.sizes = live.sizes;
    p.asked = batch.asked.empty() ? nullptr : batch.asked.data();
    p.out = outputs_of(out, request, batch.extents);
    p.status = out.status.data();
    for (u64 lane = 0; lane < 3; ++lane)
        wl::begin_launch(p, lane, 3);
    u64* skip = p.template at<u64>(p.plan.skip);
    skip[0] = 0;
    for (u64 g = 0; g < p.head().graphs; ++g)
        skip[g + 1] = skip[g] + (view.simple || view.relation_major ? 0 : view.other_tuples(p.rule.first_numeric, g));
    for (const bool wide : {false, true})
        run_launch(wide ? p.plan.wide_workers : p.plan.workers, wide ? tuning.wide_lanes : tuning.lanes,
                   wide ? tuning.wide_lanes : tuning.lanes, memory,
                   [&](u64 worker, const CrewGroup& group, const CrewGroup&, u32)
                   {
                       if (request.stable)
                           wl::level_one_worker<true>(p, wide, worker, group, memory);
                       else
                           wl::level_one_worker<false>(p, wide, worker, group, memory);
                   });
    for (u32 index = 0; index < p.plan.classes; ++index)
    {
        const wl::SizeClass& c = p.plan.size_class[index];
        const u32 wide = std::min(tuning.line_lanes, c.lanes);
        std::vector<Words> local(c.workers, Words(c.local ? 2 * c.bound * (c.lanes / wide) : 0, k_garbage));
        run_launch(c.workers, c.lanes, wide, memory,
                   [&](u64 worker, const CrewGroup& group, const CrewGroup& line, u32 first)
                   {
                       const wl::launch::TupleParts part = wl::launch::tuple_parts(
                           request, p.rule.set, c, p.extents.cells * sizeof(wl::Cell<I>), p.extents.static_arguments);
                       u64* slots = c.local ? local[worker].data()
                                            : p.template at<u64>(p.plan.tuple_scratch + worker * c.stride + part.lines);
                       const wl::GroupFold<CrewGroup, CrewGroup, Memory> fold{
                           group, line, memory, first, c.lanes / wide, slots + 2 * c.bound * first};
                       const auto run = [&]<u32 K>(std::integral_constant<u32, K>)
                       {
                           if (request.stable)
                               wl::tuple_worker<K, true>(p, index, worker, group, memory, fold);
                           else
                               wl::tuple_worker<K, false>(p, index, worker, group, memory, fold);
                       };
                       if (c.level == 2)
                           run(std::integral_constant<u32, 2>{});
                       else
                           run(std::integral_constant<u32, 3>{});
                   });
    }
    EXPECT_TRUE(std::all_of(scratch.end() - k_guard, scratch.end(), [](u64 word) { return word == k_garbage; }))
        << "a launch wrote past its scratch";
    return out;
}

/// Plans with few lanes, for graphs of a few entities: size classes of all kinds, some of the graphs and all of them in
/// the second launch of level 1, workers one after another and several at once, the slots of the lines in the memory of
/// the lanes and in the scratch.
std::vector<wl::Tuning> tunings()
{
    wl::Tuning several;
    several.lanes = 3;
    several.wide_lanes = 4;
    several.narrow = 3;
    several.line_lanes = 2;
    several.local_bytes = 16 * 2 * 4;
    several.all_lanes = 8;
    const wl::Tuning::Class classes[2][4] = {{{2, 2}, {3, 2}, {4, 4}, {6, 4}}, {{1, 2}, {2, 2}, {4, 4}}};
    std::memcpy(several.classes, classes, sizeof classes);
    wl::Tuning one = several;
    one.budget = 1;  // a worker for each launch
    one.lanes = 2;
    one.wide_lanes = 3;
    one.narrow = 0;
    one.line_lanes = 3;
    for (auto& level : one.classes)
        for (wl::Tuning::Class& c : level)
            c.lanes += c.lanes / 2;
    one.local_bytes = 0;
    return {several, one};
}

template<class I, class Memory = AtomicMemory>
void expect_host(const wl::Rule& rule, const Batch& batch, const wl::Request& request, const Memory& memory = {})
{
    const Result reference = by_host(rule, batch, request);
    usize i = 0;
    for (const wl::Tuning& tuning : tunings())
    {
        SCOPED_TRACE(::testing::Message() << name_of(request) << " tuning " << i++);
        EXPECT_EQ((by_launches<I, Memory>(rule, batch, request, tuning, {}, memory)), reference);
    }
}

TEST(WlLaunch, AnyTuplesHaveTheColorsOfTheHost)
{
    const Drawn drawn(drawn_graphs(24, 6, 11)), none({}), empty({Drawn::Graph{}, Drawn::Graph{}});
    for (const Drawn* graphs : {&drawn, &none, &empty})
        for (const auto neighbors : {Neighbors::Multiset, Neighbors::Set})
        {
            SCOPED_TRACE(::testing::Message() << graphs->batch.graphs << " graphs, " << to_string(neighbors));
            const auto rule = graphs->rule(neighbors);
            const Batch batch(*graphs->bundle, *graphs->schema);
            for (const auto& [k, variant] : k_all_steps)
                for (const wl::Request& request : requests_of(k, variant))
                    expect_host<i32>(*rule, batch, request);
        }
}

TEST(WlLaunch, EncodedBatchesHaveTheColorsOfTheHost)
{
    auto rows = em::make_batch(em::table_of("gripper", {"p01", "p02"}), 6, true, 5);
    em::add_layered_rows(rows, 3, 4, 6);
    auto configs = em::layered_configs();
    configs.push_back(em::configs()[4]);
    configs.append_range(em::node_configs());
    configs.append_range(em::layered_node_configs());
    for (const em::Config& config : configs)
        for (const auto index : {IndexType::I32, IndexType::I64})
        {
            FlatOptions options = config.options;
            options.index = index;
            if (config.options.history_max_steps)
                options.statics = Statics::Shared;
            em::Inputs inputs = config.inputs;
            inputs.constants = false;
            const auto encoder = FlatEncoder::create(rows.table, options);
            const auto bundle = encoder->encode(em::host_input(rows, rows.count, inputs));
            const Batch batch(*bundle, encoder->schema());
            for (const auto neighbors : {Neighbors::Multiset, Neighbors::Set})
            {
                SCOPED_TRACE(::testing::Message() << config.name << " " << to_string(neighbors));
                const auto rule = wl::Rule::create(encoder->schema(), ignoring({}, neighbors));
                for (const auto& [k, variant] : std::span(k_all_steps).first(3))
                    for (const wl::Request& request : {wl::Request{false, k, variant, 1, 0, true},
                                                       wl::Request{true, k, variant, ~u32{0}, 0, true}})
                        if (index == IndexType::I64)
                            expect_host<i64>(*rule, batch, request);
                        else
                            expect_host<i32>(*rule, batch, request);
            }
        }
}

TEST(WlLaunch, ValuesAndSimpleGraphsAreReadAsTheHostDoes)
{
    const auto expect_all = [](const EncodingSchema& schema, const rl::ArrayBundle& bundle)
    {
        const Batch batch(bundle, schema);
        for (const auto neighbors : {Neighbors::Multiset, Neighbors::Set})
        {
            const auto rule = wl::Rule::create(schema, ignoring({}, neighbors));
            for (const auto& [k, variant] : std::span(k_all_steps).first(3))
                expect_host<i32>(*rule, batch, {true, k, variant, ~u32{0}, 0, true});
        }
    };
    for (const auto& c : em::numeric_corpus())
        for (const auto layout : {Layout::Graph, Layout::Relation})
        {
            SCOPED_TRACE(::testing::Message() << c.name << " " << to_string(layout));
            FlatOptions options = test::encoder_options();
            options.layout = layout;
            const auto encoder = FlatEncoder::create(c.table, options);
            expect_all(encoder->schema(), *encoder->encode(em::input_of(em::walk_rows(*c.table, 3, 3))));
        }
    const auto rows = em::make_batch(em::table_of("gripper", {"p01", "p02"}), 6, true, 3);
    FlatOptions options = test::encoder_options();
    options.outputs = {Output::Simple};
    const auto encoder = FlatEncoder::create(rows.table, options);
    expect_all(encoder->schema(), *encoder->encode(em::host_input(rows, rows.count, {})));
}

TEST(WlLaunch, WordsOfTheBatchSayWhatIsLive)
{
    const auto graphs = drawn_graphs(12, 5, 21);
    const Drawn drawn(graphs), first({graphs.begin(), graphs.begin() + 7});
    const Batch batch(*drawn.bundle, *drawn.schema), live(*first.bundle, *first.schema);
    const std::array<i64, 6> fits = {7, 0, 0, 0, 0, 0}, overflowed = {7, 0, 0, 0, 0, 5};
    for (const auto neighbors : {Neighbors::Multiset, Neighbors::Set})
        for (const auto& [k, variant] : k_all_steps)
            for (const wl::Request& request : requests_of(k, variant))
            {
                SCOPED_TRACE(::testing::Message() << name_of(request) << " " << to_string(neighbors));
                const auto rule = drawn.rule(neighbors);
                // the colours of the first graphs, in rows of the extent of all
                const Result part = by_host(*rule, live, request);
                Result expected = room_for(request, batch.extents, 0);
                std::ranges::fill(expected.round, -1);
                const auto lay = [](const Words& from, u64 width, Words& to, u64 extent)
                {
                    for (u64 at = 0; at < from.size(); ++at)
                        to[at / width * extent + at % width] = from[at];
                };
                lay(part.graph, live.extents.graphs, expected.graph, batch.extents.graphs);
                lay(part.entity, live.extents.entities, expected.entity, batch.extents.entities);
                lay(part.tuple, live.extents.tuples, expected.tuple, batch.extents.tuples);
                std::ranges::copy(part.round, expected.round.begin());
                std::ranges::copy(part.settled, expected.settled.begin());
                expected.status = part.status;
                const wl::Tuning tuning = tunings()[0];
                EXPECT_EQ(by_launches<i32>(*rule, batch, request, tuning, {fits.data(), fits.data()}), expected);
                // the arrays of a batch that overflowed hold nothing
                Result nothing = room_for(request, batch.extents, 0);
                std::ranges::fill(nothing.round, -1);
                nothing.status[0] = 5;
                EXPECT_EQ(by_launches<i32>(*rule, batch, request, tuning, {fits.data(), overflowed.data()}), nothing);
                // a count outside of the extent is the nearest one inside
                for (const i64 count : {i64{-3}, i64{0}, i64{1000}})
                {
                    nothing.status[0] = 0;
                    EXPECT_EQ(by_launches<i32>(*rule, batch, request, tuning, {&count, nullptr}),
                              count > 0 ? by_host(*rule, batch, request) : nothing);
                }
            }
}

TEST(WlLaunch, ABatchWithMoreEntitiesThanItsExtentHasNoColors)
{
    const Drawn drawn(drawn_graphs(12, 5, 23));
    Batch batch(*drawn.bundle, *drawn.schema);
    const i64 all = static_cast<i64>(batch.extents.graphs);
    i64 fewer = all;  // the most live graphs with fewer entities than all of them
    while (batch.arrays.narrow.entity_offsets[fewer] == batch.arrays.narrow.entity_offsets[all])
        --fewer;
    const u64 entities = batch.extents.entities;
    for (const u64 told : {entities - 1, u64{1}, u64{0}})
        for (const auto neighbors : {Neighbors::Multiset, Neighbors::Set})
            for (const auto& [k, variant] : k_all_steps)
                for (const wl::Request& request : requests_of(k, variant))
                {
                    SCOPED_TRACE(::testing::Message() << name_of(request) << " " << to_string(neighbors) << " " << told
                                                      << " of " << entities);
                    batch.extents.entities = told;
                    Result nothing = room_for(request, batch.extents, 0);
                    std::ranges::fill(nothing.round, -1);
                    nothing.status[0] = k_overflow_capacity;
                    for (const wl::Tuning& tuning : tunings())
                        EXPECT_EQ(by_launches<i32>(*drawn.rule(neighbors), batch, request, tuning), nothing);
                    if (told == entities - 1)  // the live graphs count, not those behind them
                    {
                        const Result live = by_launches<i32>(*drawn.rule(neighbors), batch, request, tunings()[0],
                                                             {&fewer, nullptr});
                        EXPECT_EQ(live.status[0] & k_overflow_capacity, 0u);
                        if (!request.stable)
                        {
                            EXPECT_NE(live.graph[0], 0u);
                        }
                    }
                }
}

TEST(WlLaunch, OnlyTheGraphsAskedForAreRefined)
{
    const Drawn drawn(drawn_graphs(15, 5, 31));
    Batch batch(*drawn.bundle, *drawn.schema);
    for (u64 g = 0; g < batch.extents.graphs; ++g)
        batch.asked.push_back(g % 3 != 1);
    for (const auto& [k, variant] : k_all_steps)
        expect_host<i32>(*drawn.rule(), batch, {true, k, variant, ~u32{0}, 0, true});
}

TEST(WlLaunch, AGraphAboveTheLimitIsNamed)
{
    const Drawn drawn({cycles({2}), cycles({3}), cycles({5}), cycles({4}), cycles({5, 1}), Drawn::Graph{7, {}}});
    const Batch batch(*drawn.bundle, *drawn.schema);
    for (const auto& [k, variant] : std::span(k_all_steps).subspan(1))
        for (const u64 most : {1u, 2u, 3u, 4u, 5u, 6u, 7u, 8u})
            for (const wl::Request& request : requests_of(k, variant, most))
            {
                SCOPED_TRACE(most);
                const Result reference = by_host(*drawn.rule(), batch, request);
                EXPECT_EQ((reference.status[0] & wl::k_too_large) != 0, reference.status[1] != wl::k_no_graph);
                if (!request.stable)
                {
                    EXPECT_EQ(reference.status[0], most < 7 ? wl::k_too_large : 0u);
                }
                expect_host<i32>(*drawn.rule(), batch, request);
            }
}

TEST(WlLaunch, AWriteMayReachTheOtherLanesAsLateAsTheNextSync)
{
    LateMemory::Writes writes;
    const Drawn drawn(drawn_graphs(10, 4, 8));
    const Batch batch(*drawn.bundle, *drawn.schema);
    for (const auto neighbors : {Neighbors::Multiset, Neighbors::Set})
        for (const auto& [k, variant] : k_all_steps)
            for (const wl::Request& request :
                 {wl::Request{false, k, variant, 1, 0, true}, wl::Request{true, k, variant, ~u32{0}, 0, true}})
                expect_host<i32>(*drawn.rule(neighbors), batch, request, LateMemory{&writes});
}

TEST(WlLaunch, APlanKeepsItsPartsApartAndItsBudget)
{
    const wl::Tuning tuning;
    for (const auto& [k, variant] : k_all_steps)
        for (const bool stable : {false, true})
            for (const bool set : {false, true})
                for (const u64 most : {u64{0}, u64{1}, u64{33}, wl::most_entities(k)})
                    for (const auto& [G, E] : std::vector<std::pair<u64, u64>>{
                             {0, 0}, {0, 100}, {1, 0}, {1, 1}, {1, 100'000}, {300, 20'000}, {100'000, 1'000'000}})
                    {
                        const wl::Request request{stable, k, variant, stable ? ~u32{0} : 3, k == 1 ? 0 : most, true};
                        const wl::Extents extents{G, E, 3 * E, 6 * E, G == 300 ? u64{500} : 0, 40, false};
                        const wl::Plan p = wl::plan_of(request, set, extents, true, 1000, tuning);
                        SCOPED_TRACE(::testing::Message() << name_of(request) << " set " << set << " max_entities "
                                                          << most << " " << G << " graphs, " << E << " entities");
                        EXPECT_EQ(p.bytes % 128, 0u);
                        EXPECT_EQ(p.workers == 0, G == 0);
                        const std::vector<u64> begins = {p.head, p.skip, p.scan, p.messages, p.message_slots};
                        EXPECT_TRUE(std::ranges::is_sorted(begins));
                        const std::vector<u64> level_one = {p.cells,          p.color,      p.next, p.slot,
                                                            p.fixed_messages, p.wide_queue, p.bytes};
                        EXPECT_TRUE(std::ranges::is_sorted(level_one));
                        EXPECT_EQ(p.wide_workers != 0, G != 0 && E > tuning.narrow);
                        EXPECT_LE(p.wide_workers * p.narrow, E);
                        EXPECT_LE(p.cells + std::max(p.workers, p.wide_workers) * wl::launch::cell_bytes(extents),
                                  p.color);
                        ASSERT_LE(p.classes, wl::k_max_size_classes);
                        if (k == 1)
                        {
                            EXPECT_EQ(p.classes, 0u);
                            continue;
                        }
                        const u64 largest = std::min(request.entity_limit(), E);
                        u64 below = 0;
                        for (u32 i = 0; i < p.classes; ++i)
                        {
                            const wl::SizeClass& c = p.size_class[i];
                            EXPECT_GT(c.bound + (largest == 0), below);
                            below = c.bound;
                            EXPECT_LE(c.level, k);
                            EXPECT_GE(c.workers, 1u);
                            EXPECT_TRUE(c.workers == 1 || c.workers * c.stride <= tuning.budget);
                            EXPECT_LE(p.tuple_scratch + c.workers * c.stride, p.bytes);
                            EXPECT_EQ(c.lines != 0 || c.local, set && request.folds());
                            if (c.level == 3)
                            {
                                EXPECT_LE(c.bound, wl::entity_limit(3, 3, request.max_entities));
                            }
                        }
                        if (p.classes != 0)
                        {
                            EXPECT_EQ(p.size_class[p.classes - 1].bound, largest);
                        }
                        EXPECT_EQ(p.classes == 0, G == 0 || (stable && E == 0));
                    }
}
}  // namespace
