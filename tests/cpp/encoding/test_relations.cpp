#include "relations_support.hpp"
#include "support.hpp"

#include "mymyr/encoding/capacity.hpp"
#include "mymyr/encoding/context.hpp"
#include "mymyr/encoding/stream.hpp"
#include "mymyr/encoding/validate.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cstring>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

using namespace mymyr;
using namespace mymyr::encoding;
using namespace mymyr::test::relations;

namespace
{
template <class F>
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

/// A batch decoded per graph with graph-local entity ids: the entities' roles and refs, each relation's tuples by name
/// and each collection's entities and field values by name.
struct Graph
{
    std::vector<i64> roles, refs;
    std::map<std::string, std::vector<std::vector<i64>>> tuples;
    std::map<std::string, std::vector<i64>> collections;
    std::vector<i64> targets;  // the target entities' refs
    bool operator==(const Graph&) const = default;
};

template <class T>
const T* data_of(const rl::ArrayBundle& b, const std::string& name)
{
    const rl::ArrayInfo* info = b.find(name);
    EXPECT_NE(info, nullptr) << name;
    return info ? static_cast<const T*>(b.data(*info)) : nullptr;
}

template <class I>
std::vector<Graph> decode_as(const rl::ArrayBundle& b, const EncodingSchema& schema)
{
    const u64 G = static_cast<u64>(b.scalar("num_graphs"));
    const u32 R = static_cast<u32>(schema.num_relations());
    const bool relation_major = b.scalar("layout") == 1;
    const I* entity_offsets = data_of<I>(b, "entity_offsets");
    const u8* roles = b.find("entity_role") ? data_of<u8>(b, "entity_role") : nullptr;
    const I* refs = b.find("entity_ref") ? data_of<I>(b, "entity_ref") : nullptr;
    const I* arg_offsets = data_of<I>(b, "relation_arg_offsets");
    const I* args = data_of<I>(b, "relation_args");
    std::vector<Graph> out(G);
    for (u64 g = 0; g < G; ++g)
    {
        Graph& graph = out[g];
        const i64 base = entity_offsets[g];
        for (i64 e = entity_offsets[g]; roles && e < entity_offsets[g + 1]; ++e)
        {
            graph.roles.push_back(roles[e]);
            graph.refs.push_back(refs[e]);
        }
        for (u32 r = 0; r < R; ++r)
        {
            const u64 segment = relation_major ? u64{r} * G + g : g * R + r;
            const u32 arity = schema.relation(r).arity;
            auto& tuples = graph.tuples[schema.relation(r).name];
            for (i64 k = arg_offsets[segment]; k < arg_offsets[segment + 1]; k += arity)
            {
                std::vector<i64> t;
                for (u32 j = 0; j < arity; ++j)
                    t.push_back(args[k + j] - base);
                tuples.push_back(t);
            }
        }
        if (b.find("target_offsets"))
        {
            const I* t_offsets = data_of<I>(b, "target_offsets");
            const I* t_entity = data_of<I>(b, "target_entity");
            for (i64 k = t_offsets[g]; k < t_offsets[g + 1]; ++k)
                graph.targets.push_back(refs[t_entity[k]]);
        }
        if (schema.spec())
            for (const SpecProgram::Collection& c : schema.spec()->collections)
            {
                const I* offsets = data_of<I>(b, c.name + "_offsets");
                const I* entity = data_of<I>(b, c.name + "_entity");
                auto& values = graph.collections[c.name];
                for (i64 k = offsets[g]; k < offsets[g + 1]; ++k)
                    values.push_back(entity[k] - base);
                for (const SpecProgram::CollectionField& f : c.fields)
                {
                    const i32* field = data_of<i32>(b, c.name + "_" + f.name);
                    auto& column = graph.collections[c.name + "." + f.name];
                    for (i64 k = offsets[g]; k < offsets[g + 1]; ++k)
                        column.push_back(field[k]);
                }
            }
    }
    return out;
}

std::vector<Graph> decode(const rl::ArrayBundle& b, const EncodingSchema& schema)
{
    return b.scalar("index_dtype") == 1 ? decode_as<i64>(b, schema) : decode_as<i32>(b, schema);
}

TEST(EncodingRelations, TheWorkedRowHasItsTuplesEntitiesAndFieldsInEveryLayoutIndexTypeAndRingLayout)
{
    const auto table = eight_blocks();
    const Worked def = worked_definition();
    const auto encoder = FlatEncoder::create(table, def.spec);
    const EncodingSchema& schema = encoder->schema();
    ASSERT_EQ(schema.spec()->inputs[0].name, "candidates");
    ASSERT_EQ(schema.spec()->inputs[2].name, "trace");
    WorkedRows w;
    make_worked_rows(*table, w, false);
    const auto batch = encoder->encode(input_of(w));
    EXPECT_EQ(batch->scalar("version"), 2);
    auto& o = w.object;
    const i64 a = o["a"], b = o["b"], c = o["c"], d = o["d"], g = o["g"], h = o["h"];
    const std::vector<Graph> graphs = decode(*batch, schema);
    ASSERT_EQ(graphs.size(), 3u);
    const u8 step_role = schema.custom_collections()[0].entity_role;
    // graph 0: 8 objects, then the steps of source positions 1 ... 4
    const Graph& g0 = graphs[0];
    ASSERT_EQ(g0.roles.size(), 12u);
    EXPECT_EQ(std::vector<i64>(g0.roles.begin() + 8, g0.roles.end()), std::vector<i64>(4, step_role));
    EXPECT_EQ(std::vector<i64>(g0.refs.begin() + 8, g0.refs.end()), (std::vector<i64>{1, 2, 3, 4}));
    EXPECT_EQ(g0.tuples.at("added_on"), (std::vector<std::vector<i64>>{{b, c}}));
    EXPECT_EQ(g0.tuples.at("proposed_support"), (std::vector<std::vector<i64>>{{d, a}, {a, b}}));
    EXPECT_EQ(g0.tuples.at("next_step"), (std::vector<std::vector<i64>>{{8, 9}, {9, 10}, {10, 11}}));
    EXPECT_EQ(g0.tuples.at("two_steps_back"), (std::vector<std::vector<i64>>{{10, 8}, {11, 9}}));
    EXPECT_EQ(g0.collections.at("step"), (std::vector<i64>{8, 9, 10, 11}));
    EXPECT_EQ(g0.collections.at("step.dt"), (std::vector<i64>{11, 12, 13, 14}));
    // graph 1: an empty trace has no step entity and no edge
    const Graph& g1 = graphs[1];
    EXPECT_EQ(g1.roles.size(), 8u);
    for (const auto& [name, tuples] : g1.tuples)
        EXPECT_TRUE(tuples.empty()) << name;
    EXPECT_TRUE(g1.collections.at("step").empty());
    // graph 2: duplicate rows are kept in input order; two steps have one successor link and none two back
    const Graph& g2 = graphs[2];
    EXPECT_EQ(g2.tuples.at("added_on"), (std::vector<std::vector<i64>>{{a, b}}));
    EXPECT_EQ(g2.tuples.at("proposed_support"), (std::vector<std::vector<i64>>{{h, g}, {g, h}, {h, g}}));
    EXPECT_EQ(g2.tuples.at("next_step"), (std::vector<std::vector<i64>>{{8, 9}}));
    EXPECT_TRUE(g2.tuples.at("two_steps_back").empty());
    EXPECT_EQ(g2.collections.at("step.dt"), (std::vector<i64>{20, 21}));
    EXPECT_EQ(std::vector<i64>(g2.refs.begin() + 8, g2.refs.end()), (std::vector<i64>{0, 1}));
    // the batch-global ids: graph 2's steps follow graph 0's 12 and graph 1's 8 entities
    const i32* step_entity = data_of<i32>(*batch, "step_entity");
    EXPECT_EQ(step_entity[4], 28);
    const u64* size_words = data_of<u64>(*batch, "sizes");
    EXPECT_EQ(size_words[0], 30u);  // entities
    EXPECT_EQ(size_words[5], 0u);   // status
    EXPECT_EQ(size_words[6], 6u);   // the steps

    // the ring layout of the same items gives the same bytes
    WorkedRows ring;
    make_worked_rows(*table, ring, true);
    const auto ringed = encoder->encode(input_of(ring));
    ASSERT_EQ(ringed->arrays().size(), batch->arrays().size());
    for (usize i = 0; i < batch->arrays().size(); ++i)
    {
        const rl::ArrayInfo& x = batch->arrays()[i];
        const rl::ArrayInfo& y = ringed->arrays()[i];
        ASSERT_EQ(x.name, y.name);
        ASSERT_EQ(x.shape, y.shape) << x.name;
        EXPECT_EQ(std::memcmp(batch->data(x), ringed->data(y), x.elements() * rl::dtype_bytes(x.dtype)), 0) << x.name;
    }

    // relation-major with int64 indices decodes to the same graphs
    PhysicalOptions physical;
    physical.layout = Layout::Relation;
    physical.index = IndexType::I64;
    const auto wide = FlatEncoder::create(table, def.spec, physical);
    EXPECT_EQ(decode(*wide->encode(input_of(w)), wide->schema()), graphs);
}

TEST(EncodingRelations, EveryLayoutHoldsTheSameGraphsWithFewOrManyRelations)
{
    const auto table = eight_blocks();
    WorkedRows w;
    make_worked_rows(*table, w, true);
    // the inputs of the worked row and an optional one that the call does not give
    InputArrays inputs[4] = {w.inputs[0], w.inputs[1], w.inputs[2], InputArrays{}};
    EncodeInput in = input_of(w);
    in.inputs = inputs;
    in.num_inputs = 4;
    // `copies` of each relation over each source, interleaved by name: 5 to 140 relations
    for (const u32 copies : {1u, 9u, 28u})
    {
        EncodingSpec spec;
        const StateWords previous = spec.state_words("previous");
        const Facts on = spec.facts({"on", 2});
        const Facts new_on = on - previous.facts({"on", 2});
        const Rows candidates = spec.rows("candidates");
        const Slots candidates_objects = candidates.objects("objects", 2);
        const Rows trace = spec.rows("trace", 4);
        const NodeSet step = spec.entities("step", {trace}, {{"dt", trace.field("dt")}});
        const Ends pair = trace.pairs(0, 1);
        const Rows absent = spec.rows("zz_absent", k_keep_all, true);
        const Slots absent_objects = absent.objects("objects", 1);
        for (u32 k = 0; k < copies; ++k)
        {
            const std::string n = std::to_string(100 + k);
            spec.relation("r" + n + "_absent", absent, absent_objects);
            spec.relation("r" + n + "_added_on", new_on, new_on.objects());
            spec.relation("r" + n + "_proposed", candidates, candidates_objects + candidates_objects);
            spec.relation("r" + n + "_next_step", pair, step[pair.left()] + step[pair.right()]);
            spec.relation("r" + n + "_step", trace, step[trace.item()]);
        }
        const auto graph_major = FlatEncoder::create(table, spec);
        const std::vector<Graph> graphs = decode(*graph_major->encode(in), graph_major->schema());
        ASSERT_EQ(graphs.size(), 3u);
        EXPECT_TRUE(graphs[0].tuples.at("r100_absent").empty());
        const i64 b = w.object["b"], c = w.object["c"];
        EXPECT_EQ(graphs[0].tuples.at("r100_added_on"), (std::vector<std::vector<i64>>{{b, c}}));
        EXPECT_EQ(graphs[0].tuples.at("r100_proposed").size(), 2u);
        EXPECT_EQ(graphs[0].tuples.at("r100_step").size(), 4u);
        for (const IndexType index : {IndexType::I32, IndexType::I64})
        {
            PhysicalOptions physical;
            physical.layout = Layout::Relation;
            physical.index = index;
            const auto relation_major = FlatEncoder::create(table, spec, physical);
            EXPECT_EQ(decode(*relation_major->encode(in), relation_major->schema()), graphs) << copies;
        }
    }
}

TEST(EncodingRelations, CustomCellsInterleaveWithTheNativeOnesAndShiftTheTargetOrdinals)
{
    const auto table = eight_blocks();
    FlatOptions options = test::encoder_options();
    options.goal_derivations = {GoalDerivation::Plain};
    options.targets = {NodeKind::Goal};
    options.goal_node_in = GoalNodeIn::Plain;
    for (const Layout layout : {Layout::Graph, Layout::Relation})
    {
        EncodingSpec spec = EncodingSpec::preset(options);
        PhysicalOptions physical;
        physical.layout = layout;
        // a relation before every native one over an optional input that is missing, one between the native ones,
        // and one after them all over a sequence
        const Rows extra = spec.rows("extra", k_keep_all, true);
        const Slots extra_objects = extra.objects("objects", 1);
        spec.relation("A_first", extra, extra_objects);
        const StateWords previous = spec.state_words("previous");
        const Facts on = spec.facts({"on", 2});
        const Facts new_on = on - previous.facts({"on", 2});
        spec.relation("on_new", new_on, new_on.objects());
        const Rows trace = spec.rows("trace", 3);
        const NodeSet step = spec.entities("step", {trace});
        spec.relation("zzz_steps", trace, step[trace.item()]);
        const auto custom = FlatEncoder::create(table, spec, physical);
        FlatOptions native_options = options;
        native_options.layout = layout;
        const auto native = FlatEncoder::create(table, native_options);
        ASSERT_TRUE(native->schema().has_targets());
        const EncodingSchema& schema = custom->schema();
        ASSERT_EQ(schema.find("A_first"), std::optional<u32>(0u));
        ASSERT_EQ(schema.find("zzz_steps"), std::optional<u32>(schema.num_relations() - 1));

        const test::Rows rows = test::random_walk(*table, 0, 40, 7);
        std::vector<u64> previous_words(rows.data);  // each row's predecessor in the walk (the first row: none)
        std::rotate(previous_words.rbegin(), previous_words.rbegin() + rows.words, previous_words.rend());
        std::fill(previous_words.begin(), previous_words.begin() + rows.words, 0);
        std::vector<i32> count(rows.size()), dt(rows.size() * 5, -1);
        for (u64 g = 0; g < rows.size(); ++g)
            count[g] = static_cast<i32>(g % 6);
        const i32* fields[1] = {nullptr};
        InputArrays inputs[3];  // extra, previous, trace
        inputs[1].words = previous_words.data();
        inputs[1].stride = rows.words;
        inputs[1].width = rows.words;
        inputs[2].count = count.data();
        inputs[2].fields = fields;
        inputs[2].items = 5;
        EncodeInput in;
        in.states = rows.view();
        in.task_ids = rows.task_ids.data();
        in.inputs = inputs;
        in.num_inputs = 3;
        const std::vector<Graph> got = decode(*custom->encode(in), schema);
        in.inputs = nullptr;
        in.num_inputs = 0;
        const std::vector<Graph> want = decode(*native->encode(in), native->schema());
        for (u64 g = 0; g < rows.size(); ++g)
        {
            // every native relation has the tuples of the native encoding
            u64 before = 0;  // the tuples of the custom relations before each native one
            std::map<std::string, u64> shift;
            for (u32 r = 0; r < schema.num_relations(); ++r)
            {
                const std::string& name = schema.relation(r).name;
                if (schema.custom_relation(r))
                    before += got[g].tuples.at(name).size();
                else
                {
                    EXPECT_EQ(got[g].tuples.at(name), want[g].tuples.at(name)) << name << " in graph " << g;
                    shift[name] = before;
                }
            }
            EXPECT_TRUE(got[g].tuples.at("A_first").empty());
            EXPECT_EQ(got[g].tuples.at("zzz_steps").size(), static_cast<u64>(std::min(count[g], 3)));
            // a target's ref is the graph-major ordinal of its tuple: shifted by the custom tuples before it
            ASSERT_EQ(got[g].targets.size(), want[g].targets.size());
            for (usize k = 0; k < want[g].targets.size(); ++k)
            {
                i64 ordinal = want[g].targets[k];
                std::string owner;
                for (u32 r = 0; r < native->schema().num_relations(); ++r)
                {
                    const auto& tuples = want[g].tuples.at(native->schema().relation(r).name);
                    if (ordinal < static_cast<i64>(tuples.size()))
                    {
                        owner = native->schema().relation(r).name;
                        break;
                    }
                    ordinal -= static_cast<i64>(tuples.size());
                }
                ASSERT_FALSE(owner.empty());
                EXPECT_EQ(got[g].targets[k], want[g].targets[k] + static_cast<i64>(shift.at(owner)))
                    << owner << " in graph " << g;
            }
        }
    }
}

TEST(EncodingRelations, OneLessUnitOfEachCapacityIsACapacityOverflowWithTheTrueSizes)
{
    const auto table = eight_blocks();
    const Worked def = worked_definition();
    const auto encoder = FlatEncoder::create(table, def.spec);
    WorkedRows w;
    make_worked_rows(*table, w, false);
    const EncodeInput in = input_of(w);
    ThreadPool pool(2);
    EncodeScratch scratch;
    FlatSizes sizes;
    ExtraSizes extra;
    const BatchShape exact{3, 30, 0, 0, 0, 0};
    BatchShape shape = exact;
    shape.args = 2 * (1 + 2 + 3 + 2 + 1 + 3 + 1);
    const std::vector<u64> steps{6};
    const auto fits = encoder->encode_capacity(in, shape, pool, scratch, sizes, nullptr, &extra, steps);
    EXPECT_EQ(sizes.overflow, 0u);
    EXPECT_EQ(sizes.args, shape.args);
    EXPECT_EQ(extra.collections, steps);
    EXPECT_EQ(decode(*fits, encoder->schema()), decode(*encoder->encode(in), encoder->schema()));
    auto refused = [&](BatchShape caps, std::vector<u64> collections)
    {
        const auto batch = encoder->encode_capacity(in, caps, pool, scratch, sizes, nullptr, &extra, collections);
        EXPECT_EQ(sizes.overflow, k_overflow_capacity);
        const u64* words = data_of<u64>(*batch, "sizes");
        EXPECT_EQ(words[0], 30u);
        EXPECT_EQ(words[2], shape.args);
        EXPECT_EQ(words[5], k_overflow_capacity);
        EXPECT_EQ(words[6], 6u);
        for (const rl::ArrayInfo& info : batch->arrays())
            if (info.name != "sizes")
            {
                const auto* bytes = static_cast<const std::byte*>(batch->data(info));
                for (u64 k = 0; k < info.elements() * rl::dtype_bytes(info.dtype); ++k)
                    ASSERT_EQ(bytes[k], std::byte{0}) << info.name;
            }
    };
    BatchShape less = shape;
    --less.entities;
    refused(less, steps);
    less = shape;
    --less.args;
    refused(less, steps);
    refused(shape, {5});
    expect_refused([&] { (void)encoder->encode_capacity(in, shape, pool, scratch, sizes, nullptr, &extra, {}); },
                   "1 collections, 0 collection capacities");
}

/// Row g of the worked rows alone: a call of one graph with its state, task id and inputs.
struct OneRow
{
    InputArrays inputs[3];
    const i32* fields[1] = {nullptr};
    EncodeInput in;
};

void make_one_row(const WorkedRows& w, u64 g, bool ring, OneRow& one)
{
    const u64 words = w.rows.words;
    for (u32 k = 0; k < 3; ++k)
        one.inputs[k] = w.inputs[k];
    one.inputs[0].count += g;
    one.inputs[0].objects += g * 3 * 2;
    one.inputs[1].words += g * words;
    one.inputs[2].count += g;
    one.fields[0] = (ring ? w.ring_dt.data() : w.dt.data()) + g * 6;
    one.inputs[2].fields = one.fields;
    if (ring)
        one.inputs[2].head += g;
    one.in = input_of(w);
    one.in.states = {w.rows.data.data() + g * words, 1, w.rows.words, words, 0};
    one.in.task_ids = w.rows.task_ids.data() + g;
    one.in.inputs = one.inputs;
}

/// Zeroed arrays with the names and sizes of the arrays of `like` (but `sizes`), and the buffers over them.
struct Arrays
{
    std::map<std::string, std::vector<std::byte>> bytes;
    std::vector<i32*> fields;
    CollectionBuffers collection;
    FlatBuffers out;

    explicit Arrays(const rl::ArrayBundle& like)
    {
        for (const rl::ArrayInfo& info : like.arrays())
            if (info.name != "sizes")
                bytes[info.name.str()].assign(info.elements() * rl::dtype_bytes(info.dtype) + 8, std::byte{0});
        out.task_ids = at<i32>("task_ids");
        out.num_objects = at<void>("num_objects");
        out.entity_offsets = at<void>("entity_offsets");
        out.entity_role = at<u8>("entity_role");
        out.entity_ref = at<void>("entity_ref");
        out.relation_counts = at<void>("relation_counts");
        out.relation_offsets = at<void>("relation_offsets");
        out.relation_arg_offsets = at<void>("relation_arg_offsets");
        out.relation_args = at<void>("relation_args");
        fields.push_back(at<i32>("step_dt"));
        collection = {at<void>("step_offsets"), at<void>("step_entity"), fields.data()};
        out.collections = &collection;
    }
    template<class T>
    T* at(const std::string& name)
    {
        return bytes.contains(name) ? reinterpret_cast<T*>(bytes[name].data()) : nullptr;
    }
    /// Whether every array holds the bytes of the same array of `b`.
    void expect_bytes_of(const rl::ArrayBundle& b, const std::string& what) const
    {
        for (const rl::ArrayInfo& info : b.arrays())
            if (info.name != "sizes")
            {
                const auto* expected = static_cast<const std::byte*>(b.data(info));
                const std::vector<std::byte>& got = bytes.at(info.name.str());
                EXPECT_TRUE(std::equal(expected, expected + info.elements() * rl::dtype_bytes(info.dtype), got.begin()))
                    << what << ": " << info.name;
            }
    }
};

TEST(EncodingRelations, ACallOfOneGraphWritesTheBytesOfTheTwoPassesInEveryCallForm)
{
    const auto table = eight_blocks();
    const Worked def = worked_definition();
    for (const Layout layout : {Layout::Graph, Layout::Relation})
        for (const IndexType index : {IndexType::I32, IndexType::I64})
        {
            PhysicalOptions physical;
            physical.layout = layout;
            physical.index = index;
            const auto encoder = FlatEncoder::create(table, def.spec, physical);
            for (const bool ring : {false, true})
            {
                WorkedRows w;
                make_worked_rows(*table, w, ring);
                const auto batch = decode(*encoder->encode(input_of(w)), encoder->schema());
                for (u64 g = 0; g < 3; ++g)
                {
                    const std::string what = std::string(layout == Layout::Graph ? "graph" : "relation") +
                                             (index == IndexType::I64 ? " int64" : " int32") +
                                             (ring ? " ring" : "") + " row " + std::to_string(g);
                    OneRow one;
                    make_one_row(w, g, ring, one);
                    ThreadPool pool(1);
                    EncodeScratch scratch;
                    // the call of one graph, and the two passes (count, then fill) of the same row
                    const auto exact = encoder->encode(one.in, pool, scratch);
                    EXPECT_EQ(decode(*exact, encoder->schema())[0], batch[g]) << what;
                    ExtraSizes extra;
                    const FlatSizes counted = encoder->count(one.in, pool, scratch, &extra);
                    Arrays passes(*exact);
                    encoder->fill(one.in, counted, passes.out, pool, scratch);
                    passes.expect_bytes_of(*exact, what + " encode");
                    const u64* words = data_of<u64>(*exact, "sizes");
                    EXPECT_EQ(words[0], counted.entities) << what;
                    EXPECT_EQ(words[1], counted.tuples) << what;
                    EXPECT_EQ(words[2], counted.args) << what;
                    EXPECT_EQ(words[6], extra.collections[0]) << what;
                    // the capacity forms with room to spare, against the passes into arrays of the same capacities
                    const BatchShape caps{1, counted.entities + 3, counted.args + 5, 0, 0, 0};
                    const std::vector<u64> steps{extra.collections[0] + 2};
                    FlatSizes sizes;
                    ExtraSizes capacity_extra;
                    const auto capacity =
                        encoder->encode_capacity(one.in, caps, pool, scratch, sizes, nullptr, &capacity_extra, steps);
                    EXPECT_EQ(sizes.overflow, 0u) << what;
                    EXPECT_EQ(sizes.args, counted.args) << what;
                    EXPECT_EQ(capacity_extra.collections, extra.collections) << what;
                    (void)encoder->count(one.in, pool, scratch);
                    Arrays capacity_passes(*capacity);
                    encoder->fill(one.in, counted, capacity_passes.out, pool, scratch);
                    capacity_passes.expect_bytes_of(*capacity, what + " encode_capacity");
                    Arrays into(*capacity);
                    ExtraSizes into_extra;
                    const FlatSizes put =
                        encoder->encode_into(one.in, caps, into.out, pool, scratch, nullptr, &into_extra, steps);
                    EXPECT_EQ(put.overflow, 0u) << what;
                    EXPECT_EQ(put.entities, counted.entities) << what;
                    EXPECT_EQ(into_extra.collections, extra.collections) << what;
                    into.expect_bytes_of(*capacity, what + " encode_into");
                    // one unit less of each capacity: the true sizes, and nothing written
                    for (u32 unit = 0; unit < 3; ++unit)
                    {
                        BatchShape less{1, counted.entities, counted.args, 0, 0, 0};
                        std::vector<u64> less_steps = extra.collections;
                        if (unit == 0)
                            --less.entities;
                        else if (unit == 1 && counted.args != 0)
                            --less.args;
                        else if (unit == 2 && less_steps[0] != 0)
                            --less_steps[0];
                        else
                            continue;
                        Arrays untouched(*capacity);
                        const FlatSizes refused = encoder->encode_into(one.in, less, untouched.out, pool, scratch,
                                                                       nullptr, nullptr, less_steps);
                        EXPECT_EQ(refused.overflow, k_overflow_capacity) << what << " unit " << unit;
                        EXPECT_EQ(refused.args, counted.args) << what << " unit " << unit;
                        for (const auto& [name, array] : untouched.bytes)
                            EXPECT_TRUE(std::ranges::all_of(array, [](std::byte b) { return b == std::byte{0}; }))
                                << what << " unit " << unit << ": " << name;
                    }
                }
            }
        }
}

TEST(EncodingRelations, AnInvalidRowOfACallOfOneGraphIsRefusedAsInABatch)
{
    const auto table = eight_blocks();
    const Worked def = worked_definition();
    const auto encoder = FlatEncoder::create(table, def.spec);
    auto refused = [&](auto edit, std::string_view part)
    {
        WorkedRows w;
        make_worked_rows(*table, w, true);
        edit(w);
        OneRow one;
        make_one_row(w, 0, true, one);
        expect_refused([&] { (void)encoder->encode(one.in); }, part);
        ThreadPool pool(1);
        EncodeScratch scratch;
        FlatSizes sizes;
        expect_refused([&] { (void)encoder->encode_capacity(one.in, {1, 64, 64, 0, 0, 0}, pool, scratch, sizes, nullptr,
                                                            nullptr, std::vector<u64>{8}); },
                       part);
    };
    refused([](WorkedRows& w) { w.trace_count[0] = 7; }, "the input 'trace' of row 0 has the count 7, outside [0, 6]");
    refused([](WorkedRows& w) { w.candidate_objects[3] = 8; },
            "the input 'candidates' of row 0 has the object 8 in column 1 of its live row 1, outside its instance's 8");
    refused([](WorkedRows& w) { w.head[0] = 6; }, "the input 'trace' of row 0 has the ring head 6, outside [0, 6)");
    refused([](WorkedRows& w) { w.rows.task_ids[0] = 1; }, "task id 1 of row 0 is outside the table's 1 instances");
    refused([](WorkedRows& w) { w.rows.data[0] = ~u64{0}; w.rows.data[1] = ~u64{0}; },
            "row 0 sets an atom bit its instance does not have");
    refused([](WorkedRows& w) { w.previous[1] = ~u64{0}; }, "the input 'previous' of row 0 sets an atom bit");
    refused([](WorkedRows& w) { w.inputs[1].words = nullptr; }, "the input 'previous' is required");
}

TEST(EncodingRelations, MalformedInputsAreRefusedNamingTheRowAndTheInput)
{
    const auto table = eight_blocks();
    const Worked def = worked_definition();
    const auto encoder = FlatEncoder::create(table, def.spec);
    auto refused = [&](auto edit, std::string_view part)
    {
        WorkedRows w;
        make_worked_rows(*table, w, true);
        edit(w);
        expect_refused([&] { (void)encoder->encode(input_of(w)); }, part);
    };
    refused([](WorkedRows& w) { w.trace_count[1] = -1; }, "the input 'trace' of row 1 has the count -1, outside [0, 6]");
    refused([](WorkedRows& w) { w.trace_count[2] = 7; }, "the input 'trace' of row 2 has the count 7, outside [0, 6]");
    refused([](WorkedRows& w) { w.candidate_count[0] = 4; }, "the input 'candidates' of row 0 has the count 4");
    refused([](WorkedRows& w) { w.candidate_objects[3] = 8; },
            "the input 'candidates' of row 0 has the object 8 in column 1 of its live row 1, outside its instance's 8");
    refused([](WorkedRows& w) { w.candidate_objects[12] = -1; }, "has the object -1 in column 0 of its live row 0");
    refused([](WorkedRows& w) { w.head[0] = 6; }, "the input 'trace' of row 0 has the ring head 6, outside [0, 6)");
    refused([](WorkedRows& w) { w.head[1] = -2; }, "the ring head -2");
    refused([](WorkedRows& w) { w.inputs[1].width = 0; }, "the input 'previous' of row 0 has 0 words");
    refused([](WorkedRows& w) { w.inputs[1].words = nullptr; }, "the input 'previous' is required");
    refused([](WorkedRows& w) { w.inputs[2].fields = nullptr; }, "the input 'trace' has 6 rows but no columns");
    refused([](WorkedRows& w) { w.inputs[0].head = w.head.data(); },
            "is a list of objects, whose rows all stay: it has no ring heads");
    // padding is never read: poisoned rows and items past a count change nothing
    WorkedRows w;
    make_worked_rows(*table, w, false);
    const auto clean = decode(*encoder->encode(input_of(w)), encoder->schema());
    w.candidate_objects[4] = 1 << 30;
    w.candidate_objects[7] = -1 << 30;
    w.dt[5] = 1 << 30;
    EXPECT_EQ(decode(*encoder->encode(input_of(w)), encoder->schema()), clean);
}

TEST(EncodingRelations, ABatchWithoutRowsNeedsNoInputArrays)
{
    // no input is read, so an array may be null or missing altogether; what an input is not is refused all the same
    const auto table = eight_blocks();
    const Worked def = worked_definition();
    const auto encoder = FlatEncoder::create(table, def.spec);
    ThreadPool pool(1);
    EncodeScratch scratch;
    auto encoded = [&](auto edit)
    {
        WorkedRows w;
        make_worked_rows(*table, w, true);
        edit(w);
        EncodeInput in = input_of(w);
        in.states.data = nullptr;
        in.states.rows = 0;
        in.task_ids = nullptr;
        const auto batch = encoder->encode(in);
        EXPECT_EQ(batch->scalar("num_graphs"), 0);
        FlatSizes sizes;
        const auto capacity = encoder->encode_capacity(in, {2, 64, 64, 0, 0, 0}, pool, scratch, sizes, nullptr, nullptr,
                                                       std::vector<u64>{8});
        EXPECT_EQ(capacity->scalar("num_graphs"), 0);
        EXPECT_EQ(sizes.overflow, 0u);
        return decode(*batch, encoder->schema());
    };
    const auto whole = encoded([](WorkedRows&) {});
    EXPECT_EQ(encoded([](WorkedRows& w) { std::ranges::fill(w.inputs, InputArrays{}); }), whole);
    EXPECT_EQ(encoded([](WorkedRows& w) { w.inputs[0].objects = nullptr; }), whole);
    EXPECT_EQ(encoded([](WorkedRows& w) { w.inputs[1].words = nullptr; }), whole);
    EXPECT_EQ(encoded([](WorkedRows& w) { w.inputs[2].fields = nullptr; }), whole);
    EXPECT_EQ(encoded([](WorkedRows& w) { w.inputs[2].count = nullptr; w.inputs[2].head = nullptr;
                                          w.inputs[2].fields = nullptr; }), whole);
    expect_refused([&] { (void)encoded([](WorkedRows& w) { w.inputs[0].head = w.head.data(); }); },
                   "is a list of objects, whose rows all stay: it has no ring heads");
}

TEST(EncodingRelations, SizesPastThirtyTwoBitsAreCountedExactlyWithoutTheirArrays)
{
    // two collections of 2^31 - 1 retained items per graph: their entities, and the arguments of an arity-4 relation over
    // their pairs, are past 2^32; the counts are read, the (absent) fields never
    const auto table = eight_blocks();
    EncodingSpec spec;
    const u32 big = 0x7fffffffu;
    const Rows left = spec.rows("left", big);
    const Rows right = spec.rows("right", big);
    const NodeSet l = spec.entities("l", {left});
    spec.entities("r", {right});
    const Ends pair = left.pairs(0, 1);
    spec.relation("quad", pair, l[pair.left()] + l[pair.right()] + l[pair.left()] + l[pair.right()]);
    PhysicalOptions physical;
    physical.index = IndexType::I64;
    for (const IndexType index : {IndexType::I32, IndexType::I64})
    {
        physical.index = index;
        const auto encoder = FlatEncoder::create(table, spec, physical);
        test::Rows rows = test::random_walk(*table, 0, 2, 3);
        std::vector<i32> count{static_cast<i32>(big), static_cast<i32>(big)};
        InputArrays inputs[2];
        for (InputArrays& input : inputs)
        {
            input.count = count.data();
            input.items = big;
        }
        EncodeInput in;
        in.states = rows.view();
        in.task_ids = rows.task_ids.data();
        in.inputs = inputs;
        in.num_inputs = 2;
        ThreadPool pool(1);
        EncodeScratch scratch;
        ExtraSizes extra;
        const FlatSizes sizes = encoder->count(in, pool, scratch, &extra);
        EXPECT_EQ(sizes.entities, 2 * (8 + 2 * u64{big}));
        EXPECT_EQ(sizes.tuples, 2 * (u64{big} - 1));
        EXPECT_EQ(sizes.args, 8 * (u64{big} - 1));
        EXPECT_EQ(extra.collections, (std::vector<u64>{2 * u64{big}, 2 * u64{big}}));
        EXPECT_EQ(sizes.overflow, index == IndexType::I32 ? k_overflow_index : 0u);
        FlatSizes capped;
        const auto batch = encoder->encode_capacity(in, {2, 64, 64, 0, 0, 0}, pool, scratch, capped, nullptr, &extra,
                                                    std::vector<u64>{16, 16});
        EXPECT_NE(capped.overflow & k_overflow_capacity, 0u);
        EXPECT_EQ(data_of<u64>(*batch, "sizes")[2], sizes.args);
        if (index == IndexType::I32)
        {
            try
            {
                (void)encoder->encode(in);
                ADD_FAILURE() << "no overflow error";
            }
            catch (const std::overflow_error&)
            {
            }
        }
    }
}

TEST(EncodingRelations, AGraphThatCouldCountPastThirtyTwoBitsInOneCounterIsRefusedBeforeItIsCounted)
{
    constexpr u64 limit = std::numeric_limits<u32>::max();
    const auto table = eight_blocks();
    // the literals of `on` observed at each retained item: one tuple per slot and item, in one relation
    EncodingSpec spec;
    const Rows seen = spec.rows("seen", 0x7fffffffu);
    const Facts on = seen.signed_masks("observed").facts({"on", 2}, +1);
    const NodeSet step = spec.entities("step", {seen});
    spec.relation("seen_on", on, step[on.item()] + on.objects());
    const auto encoder = FlatEncoder::create(table, spec);
    const EncodingContext& context = encoder->context();
    ASSERT_EQ(context.counter_bounds().item_cell.size(), 1u);
    const u64 cell = context.counter_bounds().item_cell[0];
    EXPECT_GT(cell, 1u);
    const u64 fits = limit / cell;
    context.check_counters(0, 0, 0, std::vector<u64>{fits});
    expect_refused([&] { context.check_counters(0, 0, 0, std::vector<u64>{fits + 1}); },
                   "the input 'seen' retains up to " + std::to_string(fits + 1) + " items of up to " +
                       std::to_string(cell) + " tuples of one relation each");

    // a call of that many items is refused when it is counted, before an item is read
    test::Rows rows = test::random_walk(*table, 0, 1, 3);
    const i32 count = static_cast<i32>(fits + 1);
    const std::vector<u64> masks(1, 0);
    InputArrays input;
    input.count = &count;
    input.items = fits + 1;
    input.masks.pos = masks.data();
    input.masks.neg = masks.data();
    input.masks.words = table->words();
    input.masks.stride = input.items * table->words();
    EncodeInput in;
    in.states = rows.view();
    in.task_ids = rows.task_ids.data();
    in.inputs = &input;
    in.num_inputs = 1;
    ThreadPool pool(1);
    EncodeScratch scratch;
    expect_refused([&] { (void)encoder->count(in, pool, scratch); }, "the input 'seen' retains up to");

    // the history steps of a preset: the tuples of a history relation per step, and the entities of a graph with a
    // step's targets; the constant literals of a row with their goal targets
    FlatOptions options;
    options.history = true;
    options.targets = {NodeKind::Goal, NodeKind::History};
    options.goal_node_in = GoalNodeIn::Plain;
    options.goal_derivations = {GoalDerivation::Plain};
    const auto history = FlatEncoder::create(table, options);
    const encoding::detail::CounterBounds& b = history->context().counter_bounds();
    EXPECT_GT(b.step_cell, 1u);
    EXPECT_GT(b.step_entities, 1u);
    EXPECT_GT(b.constant_entities, 0u);
    const u64 steps = std::min(limit / b.step_cell, (limit - b.entities) / b.step_entities);
    history->context().check_counters(steps, 0, 0, {});
    expect_refused([&] { history->context().check_counters(steps + 1, 0, 0, {}); }, "history steps");
    const u64 literals = (limit - b.entities) / b.constant_entities;
    history->context().check_counters(0, literals, 0, {});
    expect_refused([&] { history->context().check_counters(0, literals + 1, 0, {}); },
                   "a graph could have more entities than 32 bits count");
    // an expansion row is one entity of each graph at most, and a graph has at most 2^31 - 1 of them
    history->context().check_counters(0, 0, ~u64{0}, {});
}

TEST(EncodingRelations, CapacityBoundsCoverTheDefinitionAndSaturate)
{
    const auto table = eight_blocks();
    const Worked def = worked_definition();
    const auto encoder = FlatEncoder::create(table, def.spec);
    const EncodingSchema& schema = encoder->schema();
    // candidates K = 3, trace H = 6
    const CapacityBounds bounds = capacity_bounds(encoder->context(), {.graphs = 3, .input_extents = {3, 0, 6}});
    EXPECT_EQ(bounds.collections, std::vector<u64>{12});
    EXPECT_EQ(bounds.relation_tuples[*schema.find("proposed_support")], 9u);
    EXPECT_EQ(bounds.relation_tuples[*schema.find("next_step")], 9u);
    EXPECT_EQ(bounds.relation_tuples[*schema.find("two_steps_back")], 6u);
    EXPECT_EQ(bounds.entities, 3 * (8 + 4u));
    // every batch of the worked rows fits them
    WorkedRows w;
    make_worked_rows(*table, w, false);
    ThreadPool pool(1);
    EncodeScratch scratch;
    FlatSizes sizes;
    ExtraSizes extra;
    (void)encoder->encode_capacity(input_of(w), {bounds.graphs, bounds.entities, bounds.args, 0, 0, 0}, pool,
                                   scratch, sizes, nullptr, &extra, bounds.collections);
    EXPECT_EQ(sizes.overflow, 0u);
    // products past 64 bits saturate
    const CapacityBounds huge =
        capacity_bounds(encoder->context(), {.graphs = u64{1} << 40, .input_extents = {u64{1} << 40, 0, 6}});
    EXPECT_EQ(huge.relation_tuples[*schema.find("proposed_support")], k_unbounded);
    EXPECT_EQ(huge.args, k_unbounded);
    EXPECT_EQ(huge.collections, std::vector<u64>{u64{4} << 40});
    expect_refused([&] { (void)capacity_bounds(encoder->context(), {.graphs = 1, .input_extents = {1}}); },
                   "3 inputs, 1 extents are given");
}

/// The rows [first, first + n) of the rows `w`: its arrays from row `first` on, the inputs in `arrays` and the trace's
/// field in `fields`.
EncodeInput rows_of(const WorkedRows& w, u64 first, u64 n, InputArrays (&arrays)[3], const i32* (&fields)[1])
{
    EncodeInput in = input_of(w);
    in.states.data += first * w.rows.words;
    in.states.rows = n;
    in.task_ids += first;
    std::copy_n(w.inputs, 3, arrays);
    arrays[0].count += first;
    arrays[0].objects += first * arrays[0].rows * 2;
    arrays[1].words += first * arrays[1].stride;
    arrays[2].count += first;
    if (arrays[2].head)
        arrays[2].head += first;
    fields[0] = w.inputs[2].fields[0] + first * arrays[2].items;
    arrays[2].fields = fields;
    in.inputs = arrays;
    return in;
}

void expect_same_bundles(const rl::ArrayBundle& a, const rl::ArrayBundle& b)
{
    ASSERT_EQ(a.bytes(), b.bytes());
    EXPECT_EQ(std::memcmp(a.block(), b.block(), a.bytes()), 0);
    EXPECT_EQ(a.scalars(), b.scalars());
}

TEST(EncodingRelations, AStreamOwnsTheInputsOfItsRowsAndCapturesARingInLogicalOrder)
{
    const auto table = eight_blocks();
    const Worked def = worked_definition();
    const auto encoder = FlatEncoder::create(table, def.spec);
    WorkedRows plain;
    make_worked_rows(*table, plain, false);
    const auto expected = encoder->encode(input_of(plain));
    ThreadPool one(1);
    // the ring layout, appended in two calls; the caller's arrays are overwritten after each append
    FlatStream stream(encoder);
    InputArrays arrays[3];
    const i32* fields[1];
    for (const auto& [first, n] : {std::pair<u64, u64>{0, 2}, {2, 1}})
    {
        WorkedRows ring;
        make_worked_rows(*table, ring, true);
        stream.append(rows_of(ring, first, n, arrays, fields));
        std::ranges::fill(ring.previous, ~u64{0});
        std::ranges::fill(ring.candidate_objects, 999);
        std::ranges::fill(ring.ring_dt, -5);
        std::ranges::fill(ring.head, 1);
        std::ranges::fill(ring.trace_count, 6);
    }
    EXPECT_EQ(stream.size(), 3u);
    const auto flushed = stream.flush(one);
    expect_same_bundles(*flushed, *expected);
    // graph 0 keeps the source positions 1 ... 4 of its retained steps
    const std::vector<Graph> graphs = decode(*flushed, encoder->schema());
    EXPECT_EQ(std::vector<i64>(graphs[0].refs.begin() + 8, graphs[0].refs.end()), (std::vector<i64>{1, 2, 3, 4}));

    // the capacity form takes the collections' capacities
    FlatSizes sizes, true_sizes;
    ExtraSizes extra, true_extra;
    EncodeScratch scratch;
    const BatchShape shape{3, 40, 60, 0, 0, 0};
    const std::vector<u64> steps{8};
    stream.append(input_of(plain));
    const auto fitted = stream.flush(one, shape, sizes, nullptr, &extra, steps);
    const auto direct = encoder->encode_capacity(input_of(plain), shape, one, scratch, true_sizes, nullptr,
                                                 &true_extra, steps);
    EXPECT_FALSE(sizes.overflowed());
    EXPECT_EQ(extra.collections, true_extra.collections);
    expect_same_bundles(*fitted, *direct);
    EXPECT_EQ(stream.size(), 0u);
    // a flush of no rows gives every input empty
    EXPECT_EQ(stream.flush(one)->scalar("num_graphs"), 0);
}

TEST(EncodingRelations, AMutableStreamReplacesAndRemovesTheInputsOfItsRows)
{
    const auto table = eight_blocks();
    const Worked def = worked_definition();
    const auto encoder = FlatEncoder::create(table, def.spec);
    WorkedRows plain, ring;
    make_worked_rows(*table, plain, false);
    make_worked_rows(*table, ring, true);
    ThreadPool one(1);
    InputArrays arrays[3];
    const i32* fields[1];
    FlatMutableStream mutable_stream(encoder);
    const std::vector<i64> indices{30, 10, 20};
    mutable_stream.append(indices, input_of(ring));
    // rows 0 and 2 take turns under the index 10 until the arena of the replaced items is compacted several times
    for (u32 round = 0; round < 3001; ++round)
    {
        const std::vector<i64> at{10};
        mutable_stream.update(at, rows_of(round % 2 == 0 ? plain : ring, round % 2 == 0 ? 2 : 0, 1, arrays, fields));
    }
    const std::vector<i64> removed{30};
    mutable_stream.remove(removed);
    // the rows in index order: 10 holds row 2, 20 row 2
    FlatStream reference(encoder);
    reference.append(rows_of(plain, 2, 1, arrays, fields));
    reference.append(rows_of(plain, 2, 1, arrays, fields));
    const auto expected = reference.flush(one);
    expect_same_bundles(*mutable_stream.flush(one), *expected);
    // a row that gives no input, and a row with a ring head outside the ring, change nothing
    EncodeInput bare = input_of(plain);
    bare.inputs = nullptr;
    bare.num_inputs = 0;
    const std::vector<i64> fresh{40, 41, 42};
    expect_refused([&] { mutable_stream.append(fresh, bare); }, "the definition has 3 inputs, the call gives 0");
    ring.head[1] = 6;
    expect_refused([&] { mutable_stream.append(fresh, input_of(ring)); },
                   "the input 'trace' of row 1 has the ring head 6, outside [0, 6)");
    expect_refused([&] { mutable_stream.update(std::vector<i64>{20}, rows_of(ring, 1, 1, arrays, fields)); },
                   "the input 'trace' of row 0 has the ring head 6");
    EXPECT_EQ(mutable_stream.size(), 2u);
    expect_same_bundles(*mutable_stream.flush(one), *expected);
}

// ------------------------------------------------------------------------------------------------ one scratch

using Call = std::function<std::shared_ptr<const rl::ArrayBundle>(ThreadPool&, EncodeScratch&)>;

TEST(EncodingRelations, OneScratchServesTheCallsOfEverySchemaKindInAnyOrder)
{
    // a horizon, a native schema, the worked definition (lean: the passes and the call of one graph), and a preset
    // with a sequence whose collection exports a field (native cells: the general passes), each in every call form;
    // every call after every other on one scratch writes the bytes of the call on a fresh scratch
    const auto table = eight_blocks();
    const test::Rows roots = test::random_walk(*table, 0, 3, 5);
    const test::Horizon h = test::horizon_of(*table, roots, 1, 3);
    FlatOptions horizon_options;
    horizon_options.include_static = false;
    horizon_options.horizon.mode = HorizonMode::Full;
    const auto horizon = FlatEncoder::create(table, horizon_options);
    const auto native = FlatEncoder::create(table, test::encoder_options());
    const Worked def = worked_definition();
    const auto lean = FlatEncoder::create(table, def.spec);
    EncodingSpec general_spec = EncodingSpec::preset(test::encoder_options());
    const Rows trace = general_spec.rows("trace", 4);
    const NodeSet step = general_spec.entities("step", {trace}, {{"dt", trace.field("dt")}});
    general_spec.relation("zz_step", trace, step[trace.item()]);
    const auto general = FlatEncoder::create(table, general_spec);
    ASSERT_NE(lean->context().lean_program(), nullptr);
    ASSERT_EQ(general->context().lean_program(), nullptr);

    WorkedRows w;
    make_worked_rows(*table, w, true);
    OneRow one;
    make_one_row(w, 0, true, one);
    const EncodeInput rows = input_of(w);
    EncodeInput general_rows = rows;
    general_rows.inputs = w.inputs + 2;
    general_rows.num_inputs = 1;
    EncodeInput native_rows = rows;
    native_rows.inputs = nullptr;
    native_rows.num_inputs = 0;
    const BatchShape horizon_room{h.graphs() + 1, 4096, 8192, 1024, 0, 0};
    const BatchShape lean_room{4, 64, 128, 0, 0, 0};
    const BatchShape general_room{4, 1024, 8192, 1024, 0, 0};
    const std::vector<u64> steps{12};
    const auto capacity = [](const FlatEncoder& e, const EncodeInput& in, const BatchShape& room,
                             std::span<const u64> collections)
    {
        return [&e, in, room, collections](ThreadPool& pool, EncodeScratch& s)
        {
            FlatSizes sizes;
            auto bundle = e.encode_capacity(in, room, pool, s, sizes, nullptr, nullptr, collections);
            EXPECT_EQ(sizes.overflow, 0u);
            return bundle;
        };
    };
    const auto exact = [](const FlatEncoder& e, const EncodeInput& in)
    { return [&e, in](ThreadPool& pool, EncodeScratch& s) { return e.encode(in, pool, s); }; };
    // count, then fill into arrays like those of a fresh encode
    const auto passes = [](const FlatEncoder& e, const EncodeInput& in)
    {
        return [&e, in](ThreadPool& pool, EncodeScratch& s) -> std::shared_ptr<const rl::ArrayBundle>
        {
            EncodeScratch fresh;
            auto expected = e.encode(in, pool, fresh);
            const FlatSizes sizes = e.count(in, pool, s);
            Arrays arrays(*expected);
            e.fill(in, sizes, arrays.out, pool, s);
            arrays.expect_bytes_of(*expected, "count and fill");
            return expected;
        };
    };
    const std::vector<std::pair<std::string, Call>> calls{
        {"horizon", exact(*horizon, h.input())},
        {"horizon capacity", capacity(*horizon, h.input(), horizon_room, {})},
        {"native", exact(*native, native_rows)},
        {"lean", exact(*lean, rows)},
        {"lean one graph", exact(*lean, one.in)},
        {"lean capacity", capacity(*lean, rows, lean_room, steps)},
        {"lean one graph capacity", capacity(*lean, one.in, lean_room, steps)},
        {"lean count and fill", passes(*lean, rows)},
        {"lean one graph count and fill", passes(*lean, one.in)},
        {"general", exact(*general, general_rows)},
        {"general capacity", capacity(*general, general_rows, general_room, steps)},
    };
    ThreadPool pool(2);
    std::vector<std::shared_ptr<const rl::ArrayBundle>> expected;
    for (const auto& [name, call] : calls)
    {
        EncodeScratch fresh;
        expected.push_back(call(pool, fresh));
    }
    for (usize i = 0; i < calls.size(); ++i)
        for (usize j = 0; j < calls.size(); ++j)
        {
            SCOPED_TRACE(calls[i].first + ", then " + calls[j].first);
            EncodeScratch scratch;
            (void)calls[i].second(pool, scratch);
            std::shared_ptr<const rl::ArrayBundle> got;
            ASSERT_NO_THROW(got = calls[j].second(pool, scratch));
            expect_same_bundles(*got, *expected[j]);
        }
}

TEST(EncodingRelations, AnEncodeBetweenCountAndFillTakesTheCountWhateverItsInput)
{
    // fill() writes the count of the count() just before it on the scratch; an encode in between, of the same input
    // or another, in any call form, leaves the scratch without a count
    const auto table = eight_blocks();
    const Worked def = worked_definition();
    const auto encoder = FlatEncoder::create(table, def.spec);
    WorkedRows w;
    make_worked_rows(*table, w, false);
    OneRow a, b;
    make_one_row(w, 0, false, a);
    make_one_row(w, 2, false, b);
    const EncodeInput rows = input_of(w);
    const BatchShape room{4, 64, 128, 0, 0, 0};
    const std::vector<u64> steps{12};
    ThreadPool pool(1);
    for (const EncodeInput* in : std::initializer_list<const EncodeInput*>{&a.in, &rows})
    {
        const auto expected = encoder->encode(*in);
        const std::vector<std::pair<std::string, std::function<void(EncodeScratch&)>>> between{
            {"encode of the same input", [&](EncodeScratch& s) { (void)encoder->encode(*in, pool, s); }},
            {"encode of another input", [&](EncodeScratch& s) { (void)encoder->encode(b.in, pool, s); }},
            {"encode_capacity",
             [&](EncodeScratch& s)
             {
                 FlatSizes sizes;
                 (void)encoder->encode_capacity(*in, room, pool, s, sizes, nullptr, nullptr, steps);
             }},
            {"encode_into",
             [&](EncodeScratch& s)
             {
                 FlatSizes sizes;
                 Arrays into(*encoder->encode_capacity(*in, room, pool, s, sizes, nullptr, nullptr, steps));
                 (void)encoder->encode_into(*in, room, into.out, pool, s, nullptr, nullptr, steps);
             }},
            {"refused encode",
             [&](EncodeScratch& s)
             {
                 EncodeInput wrong = *in;
                 wrong.num_inputs = 2;
                 EXPECT_THROW((void)encoder->encode(wrong, pool, s), std::invalid_argument);
             }},
        };
        for (const auto& [name, call] : between)
        {
            SCOPED_TRACE(std::to_string(in->states.rows) + " rows, " + name);
            EncodeScratch scratch;
            const FlatSizes sizes = encoder->count(*in, pool, scratch);
            call(scratch);
            Arrays out(*expected);
            expect_refused([&] { encoder->fill(*in, sizes, out.out, pool, scratch); },
                           "fill needs the scratch and the sizes of count() of this encoder on the same input");
            // counted again, the fill writes the batch
            EXPECT_EQ(encoder->count(*in, pool, scratch).args, sizes.args);
            encoder->fill(*in, sizes, out.out, pool, scratch);
            out.expect_bytes_of(*expected, name);
        }
    }
}

/// The worked definition with its pairs reversed: the same inputs, relations and sizes, other tuples.
EncodingSpec reversed_worked_definition()
{
    EncodingSpec spec;
    const StateWords previous = spec.state_words("previous");
    const Facts on = spec.facts({"on", 2});
    const Facts new_on = on - previous.facts({"on", 2});
    spec.relation("added_on", new_on, new_on.objects());
    const Rows candidates = spec.rows("candidates");
    const Slots candidates_objects = candidates.objects("objects", 2);
    spec.relation("proposed_support", candidates, candidates_objects);
    const Rows trace = spec.rows("trace", 4);
    const NodeSet step = spec.entities("step", {trace}, {{"dt", trace.field("dt")}});
    const Ends pair = trace.pairs(1, 0);
    spec.relation("next_step", pair, step[pair.left()] + step[pair.right()]);
    const Ends back = trace.pairs(0, 2);
    spec.relation("two_steps_back", back, step[back.left()] + step[back.right()]);
    return spec;
}

TEST(EncodingRelations, AFillTakesOnlyTheCountOfItsOwnEncoder)
{
    // two encoders whose definitions read the same inputs into batches of the same sizes: the count of one is not a
    // count of the other, whatever the input and the sizes
    const auto table = eight_blocks();
    const auto counting = FlatEncoder::create(table, worked_definition().spec);
    const auto other = FlatEncoder::create(table, reversed_worked_definition());
    const auto same_definition = FlatEncoder::create(table, worked_definition().spec);
    WorkedRows w;
    make_worked_rows(*table, w, false);
    const EncodeInput rows = input_of(w);
    ThreadPool pool(1);
    const auto mine = counting->encode(rows);
    const auto theirs = other->encode(rows);
    EncodeScratch scratch;
    const FlatSizes sizes = counting->count(rows, pool, scratch);
    {
        EncodeScratch own;
        const FlatSizes other_sizes = other->count(rows, pool, own);
        ASSERT_EQ(other_sizes.entities, sizes.entities);
        ASSERT_EQ(other_sizes.tuples, sizes.tuples);
        ASSERT_EQ(other_sizes.args, sizes.args);
    }
    for (const auto* encoder : {other.get(), same_definition.get()})
    {
        Arrays out(*theirs);
        expect_refused([&] { encoder->fill(rows, sizes, out.out, pool, scratch); },
                       "fill needs the scratch and the sizes of count() of this encoder");
    }
    // the count stays the counting encoder's
    Arrays out(*mine);
    counting->fill(rows, sizes, out.out, pool, scratch);
    out.expect_bytes_of(*mine, "the counting encoder");
}

/// Adds an optional sequence `zz_opt` (the last input) to `spec`, whose collection `zz_c` exports a field.
void add_optional_sequence(EncodingSpec& spec)
{
    const Rows opt = spec.rows("zz_opt", 3, true);
    const NodeSet c = spec.entities("zz_c", {opt}, {{"v", opt.field("v")}});
    spec.relation("zz_item", opt, c[opt.item()]);
}

/// The first `graphs` worked rows, with `last` as the input of `zz_opt` after the worked inputs (`worked`) or alone.
struct OptionalCall
{
    InputArrays inputs[4];
    EncodeInput in;
};

void make_optional_call(const WorkedRows& w, bool worked, u64 graphs, const InputArrays& last, OptionalCall& call)
{
    std::copy_n(w.inputs, 3, call.inputs);
    call.inputs[3] = last;
    call.in = input_of(w);
    call.in.states.rows = graphs;
    call.in.inputs = worked ? call.inputs : call.inputs + 3;
    call.in.num_inputs = worked ? 4 : 1;
}

TEST(EncodingRelations, ASequenceWithoutFieldArraysGivesItsCollectionNoEntities)
{
    // an optional sequence left out, and one given with counts but no items and no field arrays: no entity of its
    // collection, as when it is given with counts of 0 and its fields, in every layout and form of the call
    const auto table = eight_blocks();
    Worked def = worked_definition();
    add_optional_sequence(def.spec);
    EncodingSpec general_spec = EncodingSpec::preset(test::encoder_options());
    add_optional_sequence(general_spec);
    WorkedRows w;
    make_worked_rows(*table, w, false);
    const std::vector<i32> zero(3, 0), values(9, -77);
    const i32* value_fields[1] = {values.data()};
    InputArrays given{};
    given.count = zero.data();
    given.fields = value_fields;
    given.items = 3;
    InputArrays left_out{};
    InputArrays without_items{};
    without_items.count = zero.data();
    for (const Layout layout : {Layout::Graph, Layout::Relation})
        for (const bool lean : {true, false})
        {
            PhysicalOptions physical;
            physical.layout = layout;
            const auto encoder = FlatEncoder::create(table, lean ? def.spec : general_spec, physical);
            ASSERT_EQ(encoder->context().lean_program() != nullptr, lean);
            for (const u64 graphs : {u64{1}, u64{2}, u64{3}})
            {
                OptionalCall reference;
                make_optional_call(w, lean, graphs, given, reference);
                const auto expected = encoder->encode(reference.in);
                for (const auto& [name, last] : {std::pair<std::string, const InputArrays*>{"left out", &left_out},
                                                 {"without items", &without_items}})
                {
                    SCOPED_TRACE(std::string(layout == Layout::Graph ? "graph" : "relation") +
                                 (lean ? " lean " : " general ") + std::to_string(graphs) + " graphs, " + name);
                    OptionalCall call;
                    make_optional_call(w, lean, graphs, *last, call);
                    const EncodeInput& in = call.in;
                    const auto got = encoder->encode(in);
                    expect_same_bundles(*got, *expected);
                    for (const Graph& graph : decode(*got, encoder->schema()))
                    {
                        EXPECT_TRUE(graph.collections.at("zz_c").empty());
                        EXPECT_TRUE(graph.tuples.at("zz_item").empty());
                    }
                    ThreadPool pool(2);
                    EncodeScratch scratch;
                    FlatSizes sizes, expected_sizes;
                    const std::vector<u64> room{12, 4};  // step (the worked definition's), zz_c
                    const std::span<const u64> steps(room.data() + (lean ? 0 : 1), lean ? 2 : 1);
                    const BatchShape shape{4, 1024, 8192, 1024, 0, 0};
                    const auto padded =
                        encoder->encode_capacity(in, shape, pool, scratch, sizes, nullptr, nullptr, steps);
                    const auto expected_padded = encoder->encode_capacity(reference.in, shape, pool, scratch,
                                                                          expected_sizes, nullptr, nullptr, steps);
                    EXPECT_EQ(sizes.overflow, 0u);
                    expect_same_bundles(*padded, *expected_padded);
                }
            }
        }
}

/// A definition with relations of each shape the lean passes write by a routine of their own, over eight blocks: facts
/// and mask views of 1 to 4 objects (in order and repeated), object rows of 1 to 4 objects (in order and repeated), the
/// items and pairs of a trace, and with `events` the events of two logs, one with a target before each tuple's step and
/// one without, the literals of handempty ending with the auxiliary entity. Between the relations of the first log: its
/// literals of on and of handempty and its actions of stack once more (each reading what an event relation reads, so
/// that the passes cannot write it with that one), and a relation of the state.
EncodingSpec shapes_definition(bool events)
{
    EncodingSpec spec;
    const StateWords previous = spec.state_words("a_previous");
    const Facts on = spec.facts({"on", 2}), clear = spec.facts({"clear", 1});
    spec.relation("on", on, on.objects());
    spec.relation("on_twice", on, on.objects() + on.objects());
    spec.relation("clear", clear, clear.objects());
    spec.relation("clear_thrice", clear, clear.objects() + clear.objects() + clear.objects());
    const Facts gone = previous.facts({"on", 2}) - on;
    spec.relation("gone", gone, gone.objects());
    const Facts kept = previous.facts({"clear", 1}) & clear;
    spec.relation("kept", kept, kept.objects() + kept.objects() + kept.objects() + kept.objects());
    for (u32 arity = 1; arity <= 4; ++arity)
    {
        const Rows rows = spec.rows("b_rows" + std::to_string(arity));
        const Slots rows_objects = rows.objects("objects", arity);
        spec.relation("rows" + std::to_string(arity), rows, rows_objects);
        if (arity == 1)
            spec.relation("rows1_thrice", rows, rows_objects + rows_objects + rows_objects);
        if (arity == 2)
            spec.relation("rows2_twice", rows, rows_objects + rows_objects);
    }
    const Rows trace = spec.rows("c_trace", 4);
    const NodeSet step = spec.entities("step", {trace}, {{"dt", trace.field("dt")}});
    spec.relation("step", trace, step[trace.item()]);
    const Ends pair = trace.pairs(0, 1);
    spec.relation("next", pair, step[pair.left()] + step[pair.right()]);
    if (events)
        for (const bool targets : {true, false})
        {
            const std::string tag = targets ? "d" : "e";
            const Rows log = spec.rows(tag + "_log", targets ? 4 : 3);
            const NodeSet moment = spec.entities(tag + "_moment", {log});
            EventNames names;
            names.literal = [targets](const PredicateFamily& p, i32 sign)
            { return (targets ? (sign > 0 ? "d+" : "d-") : (sign > 0 ? "e+" : "e-")) + p.name(); };
            names.action = [targets](const ActionFamily& a) { return (targets ? "d:" : "e:") + a.qualified_name(); };
            names.group = "event";
            const LiteralSource seen = log.signed_masks("seen");
            const Bindings did = log.bindings("did");
            event_relations(spec, moment, seen, did, names, targets);
            if (!targets)
                continue;
            const Facts on_seen = seen.facts({"on", 2}, 1), empty_seen = seen.facts({"handempty", 0}, -1);
            spec.relation("d0on", on_seen, moment[on_seen.item()] + on_seen.objects());
            spec.relation("d0handempty", empty_seen, moment[empty_seen.item()] + empty_seen.objects());
            const BindingItems stack = did.of("stack", 2);
            spec.relation("d0stack", stack, moment[stack.item()] + stack.objects());
            spec.relation("d1clear", clear, clear.objects());
        }
    return spec;
}

/// The inputs of shapes_definition for `n` rows of random walks over eight blocks: other states' words, up to three
/// object rows, a trace, and two logs (of five slots) whose items hold the literals of other states and the actions of
/// the table's schemas or none; `ring`: the sequences in the ring layout. `mapped`: the call with the identity slot
/// map, which takes the shared rules of a graph.
struct ShapeRows
{
    static constexpr u64 k_items = 5, k_rows = 3;
    test::Rows rows;
    std::vector<u64> previous;
    std::vector<i32> count[4], objects[4];
    std::vector<i32> trace_count, head, dt;
    std::vector<i32> log_count[2], schema[2], binding[2];
    std::vector<u64> pos[2], neg[2];
    u32 width = 0;
    const i32* trace_fields[1] = {nullptr};
    const i32* log_fields[2] = {nullptr, nullptr};  // did, seen: neither an int32 field
    std::vector<InputArrays> inputs;
    std::vector<u32> identity;
    EncodeInput in, mapped;
};

void make_shape_rows(const FlatEncoder& encoder, u64 n, u64 seed, bool ring, ShapeRows& s)
{
    const rl::TaskTable& table = encoder.context().table();
    const Task& task = *table.task(0);
    const u32 words = table.words(), objects = task.num_objects();
    std::mt19937_64 rng(seed);
    const auto below = [&rng](u64 bound) { return static_cast<i32>(rng() % bound); };
    s.rows = test::random_walk(table, 0, n, seed);
    s.previous = test::random_walk(table, 0, n, seed + 1).data;
    for (u32 a = 0; a < 4; ++a)
    {
        s.count[a].resize(n);
        s.objects[a].assign(n * ShapeRows::k_rows * (a + 1), -77);
        for (u64 g = 0; g < n; ++g)
        {
            s.count[a][g] = below(ShapeRows::k_rows + 1);
            for (u64 k = 0; k < static_cast<u64>(s.count[a][g]) * (a + 1); ++k)
                s.objects[a][g * ShapeRows::k_rows * (a + 1) + k] = below(objects);
        }
    }
    s.trace_count.resize(n);
    s.head.resize(n);
    s.dt.resize(n * ShapeRows::k_items);
    for (u64 g = 0; g < n; ++g)
    {
        s.trace_count[g] = below(ShapeRows::k_items + 1);
        s.head[g] = below(ShapeRows::k_items);
        for (u64 h = 0; h < ShapeRows::k_items; ++h)
            s.dt[g * ShapeRows::k_items + h] = below(100) - 50;
    }
    s.trace_fields[0] = s.dt.data();
    const std::vector<u32>& arity = table.schema_arities();
    s.width = *std::ranges::max_element(arity);
    for (u32 l = 0; l < 2; ++l)
    {
        const test::Rows seen = test::random_walk(table, 0, n * ShapeRows::k_items, seed + 2 + l);
        const test::Rows other = test::random_walk(table, 0, n * ShapeRows::k_items, seed + 4 + l);
        s.pos[l] = seen.data;
        s.neg[l].resize(other.data.size());
        for (u64 k = 0; k < other.data.size(); ++k)
            s.neg[l][k] = other.data[k] & ~seen.data[k];
        s.log_count[l].resize(n);
        s.schema[l].assign(n * ShapeRows::k_items, -1);
        s.binding[l].assign(n * ShapeRows::k_items * s.width, -1);
        for (u64 g = 0; g < n; ++g)
        {
            s.log_count[l][g] = below(ShapeRows::k_items + 1);
            for (u64 h = 0; h < ShapeRows::k_items; ++h)
            {
                const i32 a = below(arity.size() + 1) - 1;
                s.schema[l][g * ShapeRows::k_items + h] = a;
                for (u32 k = 0; a >= 0 && k < arity[a]; ++k)
                    s.binding[l][(g * ShapeRows::k_items + h) * s.width + k] = below(objects);
            }
        }
    }
    const auto& program = encoder.context().program()->inputs;
    s.inputs.assign(program.size(), InputArrays{});
    for (u64 i = 0; i < program.size(); ++i)
    {
        const std::string& name = program[i].name;
        InputArrays& a = s.inputs[i];
        if (name == "a_previous")
        {
            a.words = s.previous.data();
            a.stride = words;
            a.width = words;
        }
        else if (name.starts_with("b_rows"))
        {
            const u32 r = static_cast<u32>(name.back() - '1');
            a.count = s.count[r].data();
            a.objects = s.objects[r].data();
            a.rows = ShapeRows::k_rows;
        }
        else
        {
            const bool is_trace = name == "c_trace";
            const u32 l = name == "d_log" ? 0u : 1u;
            a.count = is_trace ? s.trace_count.data() : s.log_count[l].data();
            a.head = ring ? s.head.data() : nullptr;
            a.items = ShapeRows::k_items;
            a.fields = is_trace ? s.trace_fields : s.log_fields;
            if (!is_trace)
            {
                a.masks.pos = s.pos[l].data();
                a.masks.neg = s.neg[l].data();
                a.masks.stride = ShapeRows::k_items * words;
                a.masks.words = words;
                a.schema = s.schema[l].data();
                a.binding = s.binding[l].data();
                a.binding_width = s.width;
            }
        }
    }
    s.in = EncodeInput{};
    s.in.states = s.rows.view();
    s.in.task_ids = s.rows.task_ids.data();
    s.in.inputs = s.inputs.data();
    s.in.num_inputs = s.inputs.size();
    s.identity.resize(task.atoms().fluent_slots());
    std::iota(s.identity.begin(), s.identity.end(), 0u);
    s.mapped = s.in;
    s.mapped.slot_map = s.identity.data();
    s.mapped.slot_map_size = static_cast<u32>(s.identity.size());
}

/// The message of the error `call` throws, or empty.
std::string error_of(const std::function<void()>& call)
{
    try
    {
        call();
    }
    catch (const std::exception& e)
    {
        return e.what();
    }
    return {};
}

/// Faults in the logs of `s` (and an object row), one or several in one row or in two rows: each call refuses `s.in`
/// with the message it gives `s.mapped`, whose graphs take the shared rules. `s` is as it was after each.
void expect_same_log_errors(const FlatEncoder& encoder, ShapeRows& s, bool ring)
{
    const u64 n = s.log_count[0].size(), last = n - 1, words = encoder.context().table().words();
    constexpr u64 items = ShapeRows::k_items;
    const auto refused_alike = [&](const std::string& what)
    {
        SCOPED_TRACE(what);
        ThreadPool pool(3);
        EncodeScratch scratch;
        const std::string expected = error_of([&] { (void)encoder.encode(s.mapped); });
        EXPECT_NE(expected, "");
        EXPECT_EQ(error_of([&] { (void)encoder.encode(s.in); }), expected);
        EXPECT_EQ(error_of([&] { (void)encoder.encode(s.in, pool, scratch); }), expected);
        EXPECT_EQ(error_of([&] { (void)encoder.count(s.in, pool, scratch); }), expected);
    };
    const std::vector<u64> pos[2] = {s.pos[0], s.pos[1]}, neg[2] = {s.neg[0], s.neg[1]};
    const std::vector<i32> log_count[2] = {s.log_count[0], s.log_count[1]};
    const std::vector<i32> schema[2] = {s.schema[0], s.schema[1]}, binding[2] = {s.binding[0], s.binding[1]};
    const std::vector<i32> head = s.head, count = s.count[0], objects = s.objects[0];
    const auto restore = [&]
    {
        for (u32 l = 0; l < 2; ++l)
        {
            std::ranges::copy(pos[l], s.pos[l].begin());
            std::ranges::copy(neg[l], s.neg[l].begin());
            std::ranges::copy(log_count[l], s.log_count[l].begin());
            std::ranges::copy(schema[l], s.schema[l].begin());
            std::ranges::copy(binding[l], s.binding[l].begin());
        }
        std::ranges::copy(head, s.head.begin());
        std::ranges::copy(count, s.count[0].begin());
        std::ranges::copy(objects, s.objects[0].begin());
    };
    // a bit past the instance's slots in every item of log l of row g (`negative`: in its negative mask)
    const auto foreign = [&](u32 l, u64 g, bool negative)
    {
        s.log_count[l][g] = static_cast<i32>(items);
        for (u64 h = 0; h < items; ++h)
            (negative ? s.neg[l] : s.pos[l])[(g * items + h) * words + words - 1] |= u64{1} << 63;
    };
    // the action of schema 0 on an object outside the instance in item h of log l of row g
    const auto bad_action = [&](u32 l, u64 g, u64 h)
    {
        s.log_count[l][g] = static_cast<i32>(items);
        s.schema[l][g * items + h] = 0;
        s.binding[l][(g * items + h) * s.width] = -5;
    };
    foreign(0, last, false);
    refused_alike("a foreign bit");
    restore();
    for (u64 h = 0; h < items; ++h)
        bad_action(1, last, h);
    refused_alike("bad actions");
    restore();
    foreign(0, last, true);
    bad_action(0, last, 3);
    bad_action(1, last, 0);
    refused_alike("foreign bits and bad actions in one row");
    restore();
    // an action of no schema in the log of several groups, past the tables of the schemas
    for (u64 h = 0; h < items; ++h)
        s.schema[0][last * items + h] = h % 2u == 0u ? std::numeric_limits<i32>::max() : -7;
    s.log_count[0][last] = static_cast<i32>(items);
    refused_alike("actions of no schema");
    restore();
    bad_action(0, last, 4);
    foreign(1, last, false);
    s.count[0][last] = 1;
    s.objects[0][last * ShapeRows::k_rows] = 99;
    refused_alike("a bad action, foreign bits and a bad object in one row");
    restore();
    foreign(0, last, false);
    s.log_count[0][last] = static_cast<i32>(items) + 1;
    s.log_count[1][last] = -1;
    refused_alike("foreign bits and bad counts in one row");
    restore();
    if (ring)
    {
        foreign(1, last, true);
        s.head[last] = static_cast<i32>(items);
        refused_alike("foreign bits and a bad ring head in one row");
        restore();
    }
    if (n > 1)
    {
        bad_action(1, 0, 1);
        foreign(0, last, false);
        refused_alike("faults in two rows");
        restore();
        foreign(1, 0, true);
        bad_action(0, 0, 0);
        bad_action(0, last, 4);
        refused_alike("several faults in two rows");
        restore();
    }
}

TEST(EncodingRelations, EveryShapeOfTheLeanPassesWritesTheBytesOfTheSharedRules)
{
    // the routines of each listed shape (the anchors, the objects in order or by column, the auxiliary entity,
    // per-tuple targets) and those of the events write the bytes the shared rules of a graph write (the call with the
    // identity slot map), in every layout, index type and ring layout, exactly, into capacities and into one unit less
    // of each, for one graph and for several; and refuse malformed logs, also with several faults, with the same
    // message
    const auto table = eight_blocks();
    for (const bool events : {false, true})
        for (const Layout layout : {Layout::Graph, Layout::Relation})
            for (const IndexType index : {IndexType::I32, IndexType::I64})
            {
                PhysicalOptions physical;
                physical.layout = layout;
                physical.index = index;
                const auto encoder = FlatEncoder::create(table, shapes_definition(events), physical);
                ASSERT_NE(encoder->context().lean_program(), nullptr);
                for (const bool ring : {false, true})
                    for (const u64 n : {u64{1}, u64{2}, u64{37}})
                    {
                        SCOPED_TRACE(std::string(events ? "events " : "") +
                                     (layout == Layout::Graph ? "graph" : "relation") +
                                     (index == IndexType::I64 ? " int64" : " int32") + (ring ? " ring " : " ") +
                                     std::to_string(n) + " rows");
                        ShapeRows s;
                        make_shape_rows(*encoder, n, 11 * n + (ring ? 1 : 0), ring, s);
                        const auto expected = encoder->encode(s.mapped);
                        ThreadPool pool(3);
                        EncodeScratch scratch;
                        expect_same_bundles(*encoder->encode(s.in, pool, scratch), *expected);
                        expect_same_bundles(*encoder->encode(s.in), *expected);
                        ExtraSizes extra;
                        const FlatSizes counted = encoder->count(s.in, pool, scratch, &extra);
                        EXPECT_EQ(data_of<u64>(*expected, "sizes")[2], counted.args);
                        std::vector<u64> steps = extra.collections;
                        for (u64& c : steps)
                            c += 2;
                        const BatchShape caps{n + 1, counted.entities + 3, counted.args + 5, counted.targets + 1, 0, 0};
                        FlatSizes sizes, expected_sizes;
                        const auto padded =
                            encoder->encode_capacity(s.in, caps, pool, scratch, sizes, nullptr, nullptr, steps);
                        const auto expected_padded = encoder->encode_capacity(s.mapped, caps, pool, scratch,
                                                                              expected_sizes, nullptr, nullptr, steps);
                        EXPECT_EQ(sizes.overflow, 0u);
                        expect_same_bundles(*padded, *expected_padded);
                        // exactly the sizes, and one unit less of each
                        const auto into = [&](const BatchShape& c, const std::vector<u64>& collections, u64 overflow)
                        {
                            FlatSizes got, want;
                            const auto batch =
                                encoder->encode_capacity(s.in, c, pool, scratch, got, nullptr, nullptr, collections);
                            const auto expected_batch = encoder->encode_capacity(s.mapped, c, pool, scratch, want,
                                                                                 nullptr, nullptr, collections);
                            EXPECT_EQ(got.overflow, overflow);
                            EXPECT_EQ(want.overflow, overflow);
                            expect_same_bundles(*batch, *expected_batch);
                        };
                        const BatchShape exact{n, counted.entities, counted.args, counted.targets, 0, 0};
                        into(exact, extra.collections, 0u);
                        for (u64 BatchShape::* unit : {&BatchShape::entities, &BatchShape::args, &BatchShape::targets})
                            if (exact.*unit != 0u)
                            {
                                BatchShape less = exact;
                                --(less.*unit);
                                into(less, extra.collections, k_overflow_capacity);
                            }
                        for (u64 c = 0; c < extra.collections.size(); ++c)
                            if (extra.collections[c] != 0u)
                            {
                                std::vector<u64> less = extra.collections;
                                --less[c];
                                into(exact, less, k_overflow_capacity);
                            }
                        if (events)
                            expect_same_log_errors(*encoder, s, ring);
                    }
            }
}

TEST(EncodingRelations, APredicateFamilyEncodesTheBytesOfItsMembersDeclaredOneByOne)
{
    // the snapshot definition over predicate families binds to the relations, slots and cells of its members declared
    // one by one, and both write the same bytes: by the lean passes and by the shared rules (the call with the identity
    // slot map), alone and beside a preset's relations, in both layouts and index types, for one graph and several, on
    // domains with nullary, static and derived predicates
    for (const rl::TaskTablePtr& table : snapshot_tables())
    {
        const DomainSignature domain = DomainSignature::of(*table);
        const u32 words = table->words();
        for (const bool preset : {false, true})
            for (const Layout layout : {Layout::Graph, Layout::Relation})
                for (const IndexType index : {IndexType::I32, IndexType::I64})
                {
                    PhysicalOptions physical;
                    physical.layout = layout;
                    physical.index = index;
                    const auto family = FlatEncoder::create(table, snapshot_definition(domain, true, preset), physical);
                    const auto each = FlatEncoder::create(table, snapshot_definition(domain, false, preset), physical);
                    const EncodingSchema& fs = family->schema();
                    const EncodingSchema& es = each->schema();
                    ASSERT_EQ(fs.num_relations(), es.num_relations());
                    for (u32 id = 0; id < fs.num_relations(); ++id)
                    {
                        EXPECT_EQ(fs.relation(id).name, es.relation(id).name);
                        EXPECT_EQ(fs.relation(id).arity, es.relation(id).arity);
                        const auto fr = fs.slot_roles(id), er = es.slot_roles(id);
                        EXPECT_TRUE(std::ranges::equal(fr, er)) << fs.relation(id).name;
                    }
                    EXPECT_NE(fs.fingerprint(), es.fingerprint());
                    EXPECT_EQ(family->context().lean_program() != nullptr, !preset);
                    EXPECT_EQ(each->context().lean_program() != nullptr, !preset);
                    for (const u64 n : {u64{1}, u64{2}, u64{37}})
                    {
                        SCOPED_TRACE(domain.predicates.front().name + (preset ? " preset " : " ") +
                                     (layout == Layout::Graph ? "graph" : "relation") +
                                     (index == IndexType::I64 ? " int64 " : " int32 ") + std::to_string(n) + " rows");
                        const test::Rows rows = test::random_walk(*table, 0, n, 7 * n + 1);
                        const std::vector<u64> previous = test::random_walk(*table, 0, n, 7 * n + 2).data;
                        InputArrays words_of{};
                        words_of.words = previous.data();
                        words_of.stride = words;
                        words_of.width = words;
                        EncodeInput in;
                        in.states = rows.view();
                        in.task_ids = rows.task_ids.data();
                        in.inputs = &words_of;
                        in.num_inputs = 1;
                        std::vector<u32> identity(table->task(0)->atoms().fluent_slots());
                        std::iota(identity.begin(), identity.end(), 0u);
                        EncodeInput mapped = in;
                        mapped.slot_map = identity.data();
                        mapped.slot_map_size = static_cast<u32>(identity.size());
                        const auto expected = each->encode(mapped);
                        EXPECT_GT(data_of<u64>(*expected, "sizes")[2], 0u);
                        ThreadPool pool(3);
                        EncodeScratch scratch;
                        expect_same_batches(*family->encode(in), *expected);
                        expect_same_batches(*family->encode(in, pool, scratch), *expected);
                        expect_same_batches(*family->encode(mapped), *expected);
                        expect_same_batches(*each->encode(in), *expected);
                    }
                }
    }
}

TEST(EncodingRelations, APredicateFamilyRecordBindsToEveryDomainWithoutItsDeclaringCode)
{
    // the record of a definition over predicate families is the declaration, not its members: restored from its
    // canonical form it has the same fingerprint, and binds to domains of other vocabularies as their own members
    const auto tables = snapshot_tables();
    const EncodingSpec spec = snapshot_definition(DomainSignature::of(*tables[0]), true, false);
    const EncodingSpec restored = EncodingSpec::from_canonical(spec.program()->canonical);
    EXPECT_EQ(restored.fingerprint(), spec.fingerprint());
    EXPECT_EQ(restored.program()->canonical, spec.program()->canonical);
    EXPECT_EQ(spec.program()->canonical.find("handempty"), std::string::npos);
    for (const rl::TaskTablePtr& table : tables)
    {
        const DomainSignature domain = DomainSignature::of(*table);
        const auto bound = EncodingSchema::create(*table, restored);
        const auto each = EncodingSchema::create(*table, snapshot_definition(domain, false, false));
        ASSERT_EQ(bound->num_relations(), each->num_relations());
        for (u32 id = 0; id < bound->num_relations(); ++id)
            EXPECT_EQ(bound->relation(id).name, each->relation(id).name);
    }
}

/// Two balls at two places: one goal literal holds in the initial state and two do not; go applies twice, press once.
TaskPtr two_balls()
{
    const auto domain = frontend::Domain::from_string(
        "(define (domain balls) (:requirements :strips :negative-preconditions)"
        " (:predicates (at ?b ?p) (free ?p ?b) (lit))"
        " (:action go :parameters (?b ?from ?to) :precondition (and (at ?b ?from) (free ?to ?b))"
        "  :effect (and (at ?b ?to) (free ?from ?b) (not (at ?b ?from)) (not (free ?to ?b))))"
        " (:action press :parameters () :precondition (not (lit)) :effect (lit)))");
    return Task::create(*domain->instantiate_string(
        "(define (problem two) (:domain balls) (:objects a b p q)"
        " (:init (at a p) (at b q) (free q a) (free p b)) (:goal (and (at a p) (at b p) (lit))))"));
}

TEST(EncodingNodeSets, OneRelationTakesNodesOfSeveralSetsAndObjects)
{
    const auto table = rl::TaskTable::single(two_balls());
    const Task& task = *table->task(0);
    const i64 a = object_id(task, "a"), b = object_id(task, "b"), p = object_id(task, "p"), q = object_id(task, "q");
    test::Rows rows;
    rows.words = table->words();
    rows.data.assign(rows.words, 0);
    rows.task_ids = {0};
    for (const auto& [name, objects] : std::vector<std::pair<const char*, std::vector<i64>>>{
             {"at", {a, p}}, {"at", {b, q}}, {"free", {q, a}}, {"free", {p, b}}})
        test::set_bit(rows.data, test::atom_slot(task, AtomKind::Fluent, name, objects));
    std::vector<u64> succ(8 * rows.words);
    std::vector<i32> parent(8), schema(8), binding(8 * table->label_width()), offsets(2);
    rl::Expansion x;
    x.capacity = 8;
    x.words = rows.words;
    x.label_width = table->label_width();
    x.succ = succ.data();
    x.parent = parent.data();
    x.schema = schema.data();
    x.binding = binding.data();
    x.offsets = offsets.data();
    rl::expand(*table, rows.view(), rows.task_ids.data(), x, rl::ExpandOptions{});
    ASSERT_EQ(x.total, 3u);
    EncodeInput in;
    in.states = rows.view();
    in.task_ids = rows.task_ids.data();
    in.actions = &x;

    EncodingSpec spec(Nullary::Arity0);
    const Facts held = spec.state().facts({"at", 2}), want = spec.goal().facts({"at", 2}, 1);
    const BindingItems go = spec.actions().of("go", 3), press = spec.actions().of("press", 0);
    const auto [done, todo] = spec.goal().split(spec.state());
    const NodeSet fact = spec.entities("fact", {held});
    const NodeSet goal = spec.entities("goal", {{"done", done}, {"todo", todo}});
    const NodeSet move = spec.entities("move", {go, press});
    const Facts both = want & held, open = want - held;
    spec.relation("meets", both, both.objects() + fact[both] + goal[both] + both.objects());
    spec.relation("open", open, goal[open] + open.objects());
    // the actions of a relation without objects are apart although their tuples have only the node
    spec.relation("go", go, move[go]);
    // the auxiliary entity exists where one relation asks for it
    spec.relation("press", press, move[press] + press.objects_as(Nullary::Auxiliary));
    spec.targets("open", goal[todo]);

    // the objects a, b, p, q, the auxiliary entity, two facts, the literals by name, the actions by name
    const std::map<std::string, std::vector<std::vector<i64>>> expected{
        {"meets", {{a, p, 5, 7, a, p}}}, {"open", {{8, b, p}}}, {"go", {{10}, {11}}}, {"press", {{12, 4}}}};
    ThreadPool pool(2);
    for (const Layout layout : {Layout::Graph, Layout::Relation})
        for (const IndexType index : {IndexType::I32, IndexType::I64})
        {
            const auto encoder = FlatEncoder::create(table, spec, PhysicalOptions{.layout = layout, .index = index});
            const auto batch = encoder->encode(in);
            EXPECT_NO_THROW(validate(*batch, encoder->schema()));
            const std::vector<Graph> graphs = decode(*batch, encoder->schema());
            ASSERT_EQ(graphs.size(), 1u);
            EXPECT_EQ(graphs[0].roles.size(), 13u);
            EXPECT_EQ(graphs[0].tuples, expected);
            EXPECT_EQ(graphs[0].targets, (std::vector<i64>{graphs[0].refs[8], graphs[0].refs[9]}));
            EXPECT_EQ(graphs[0].collections.at("goal"), (std::vector<i64>{7, 8, 9}));
            // an atom of the state and the goal literal over it have one key
            EXPECT_EQ(graphs[0].refs[5], graphs[0].refs[7]);
            FlatStream stream(encoder);
            stream.append(in);
            expect_same_batches(*stream.flush(pool), *batch);
        }
    // the definition restored from its canonical form encodes alike
    const EncodingSpec restored = EncodingSpec::from_canonical(spec.program()->canonical);
    EXPECT_EQ(restored.fingerprint(), spec.fingerprint());
    expect_same_batches(*FlatEncoder::create(table, restored, PhysicalOptions{})->encode(in),
                        *FlatEncoder::create(table, spec, PhysicalOptions{})->encode(in));
}

/// Rows of nodes with states and rows of edges between them: graph 0 the node 0 with the children 1 and 2, graph 1 one
/// node without edges. References hold the place of a node in its graph plus the graph's `first`.
struct LinkedRows
{
    std::vector<i32> node_count{3, 1}, node_offsets{0, 3, 4}, head{2, 1}, first{0, 0};
    std::vector<i32> edge_count{2, 0}, edge_offsets{0, 2, 2};
    std::vector<u64> state;
    std::vector<i32> src, dst;
    const i32* fields[2] = {nullptr, nullptr};
    StateColumn column;
    InputArrays inputs[2];  // edges, nodes: in the order of their names
};
enum class Form
{
    Padded,
    Ragged,
    Ring,
};

void make_linked_rows(const rl::TaskTable& table, Form form, LinkedRows& w)
{
    const Task& task = *table.task(0);
    const i64 a = object_id(task, "a"), b = object_id(task, "b"), p = object_id(task, "p"), q = object_id(task, "q");
    const u32 words = table.words();
    if (form == Form::Ring)
        w.first = {5, 9};
    // the capacity of a graph's nodes is 4 and that of its edges 2
    auto slot = [&](u32 g, u32 row)
    {
        if (form == Form::Ragged)
            return w.node_offsets[g] + row;
        return g * 4 + (form == Form::Ring ? (w.head[g] + row) % 4 : row);
    };
    w.state.assign((form == Form::Ragged ? 4 : 8) * words, 0);
    auto at = [&](u32 g, u32 row, i64 ball, i64 place)
    {
        std::vector<u64> bits(words, 0);
        test::set_bit(bits, test::atom_slot(task, AtomKind::Fluent, "at", {ball, place}));
        for (u32 k = 0; k < words; ++k)
            w.state[slot(g, row) * words + k] |= bits[k];
    };
    at(0, 0, a, p);
    at(0, 1, a, p);
    at(0, 1, b, q);
    at(0, 2, b, p);
    at(1, 0, b, q);
    w.src = {w.first[0], w.first[0]};
    w.dst = {w.first[0] + 1, w.first[0] + 2};
    if (form != Form::Ragged)  // padding is never read
        for (std::vector<i32>* v : {&w.src, &w.dst})
            v->resize(4, -77);
    w.fields[0] = w.dst.data();
    w.fields[1] = w.src.data();
    w.column = {.words = w.state.data(), .stride = words, .width = words};
    InputArrays& edges = w.inputs[0];
    InputArrays& nodes = w.inputs[1];
    edges.fields = w.fields;
    edges.items = 2;
    nodes.states = &w.column;
    nodes.items = 4;
    if (form == Form::Ragged)
    {
        edges.offsets = w.edge_offsets.data();
        nodes.offsets = w.node_offsets.data();
        return;
    }
    edges.count = w.edge_count.data();
    nodes.count = w.node_count.data();
    if (form == Form::Ring)
    {
        nodes.head = w.head.data();
        nodes.first = w.first.data();
    }
}

TEST(EncodingNodeSets, RowsNameEachOtherAndTheStatesOfTheOthersInEveryForm)
{
    const auto table = rl::TaskTable::single(two_balls());
    const Task& task = *table->task(0);
    const i64 a = object_id(task, "a"), b = object_id(task, "b"), p = object_id(task, "p"), q = object_id(task, "q");
    EncodingSpec spec;
    const encoding::Rows nodes = spec.rows("nodes"), edges = spec.rows("edges");
    const StateSource state = nodes.states("state");
    const RefColumn src = edges.ref("src", nodes), dst = edges.ref("dst", nodes);
    const Ends pairs = edges.distinct(src, dst), siblings = pairs.siblings();
    const Facts held = state.facts({"at", 2});
    const Facts added = state[dst].facts({"at", 2}) - state[src].facts({"at", 2});
    const NodeSet fact = spec.entities("fact", {held}), step = spec.entities("step", {nodes});
    spec.relation("in", held, fact[held] + step[held] + held.objects());
    spec.relation("edge", pairs, step[pairs.left()] + step[pairs.right()]);
    spec.relation("siblings", siblings, step[siblings.left()] + step[siblings.right()]);
    // the node of an atom in the state of another row, beside the node of the row that lacks it
    spec.relation("added", added, step[src] + fact.at(dst, added) + added.objects());

    test::Rows rows;
    rows.words = table->words();
    rows.data.assign(2 * rows.words, 0);
    rows.task_ids = {0, 0};
    // graph 0 has the objects a, b, p, q, the facts of its three rows and the rows, graph 1 one fact and one row
    using Tuples = std::map<std::string, std::vector<std::vector<i64>>>;
    const Tuples first{{"added", {{8, 6, b, q}, {8, 7, b, p}}},
                       {"edge", {{8, 9}, {8, 10}}},
                       {"in", {{4, 8, a, p}, {5, 9, a, p}, {6, 9, b, q}, {7, 10, b, p}}},
                       {"siblings", {{9, 10}, {10, 9}}}};
    const Tuples second{{"added", {}}, {"edge", {}}, {"in", {{4, 5, b, q}}}, {"siblings", {}}};
    ThreadPool pool(2);
    for (const Layout layout : {Layout::Graph, Layout::Relation})
    {
        const auto encoder = FlatEncoder::create(table, spec, PhysicalOptions{.layout = layout});
        for (const Form form : {Form::Padded, Form::Ragged, Form::Ring})
        {
            SCOPED_TRACE(static_cast<int>(form));
            LinkedRows w;
            make_linked_rows(*table, form, w);
            EncodeInput in;
            in.states = rows.view();
            in.task_ids = rows.task_ids.data();
            in.inputs = w.inputs;
            in.num_inputs = 2;
            const auto batch = encoder->encode(in);
            EXPECT_NO_THROW(validate(*batch, encoder->schema()));
            const std::vector<Graph> graphs = decode(*batch, encoder->schema());
            ASSERT_EQ(graphs.size(), 2u);
            EXPECT_EQ(graphs[0].tuples, first);
            EXPECT_EQ(graphs[1].tuples, second);
            FlatStream stream(encoder);
            stream.append(in);
            expect_same_batches(*stream.flush(pool), *batch);
            // a value that names no row is refused, never read
            w.dst[0] = w.first[0] + 3;
            expect_refused([&] { (void)encoder->encode(in); }, " is outside the 3 rows of nodes");
        }
    }
}

TEST(EncodingNodeSets, TheStatesAfterTheActionsAreComparedPerAction)
{
    const auto table = rl::TaskTable::single(two_balls());
    const Task& task = *table->task(0);
    const i64 a = object_id(task, "a"), b = object_id(task, "b"), p = object_id(task, "p"), q = object_id(task, "q");
    test::Rows rows;
    rows.words = table->words();
    rows.data.assign(rows.words, 0);
    rows.task_ids = {0};
    for (const auto& [name, objects] : std::vector<std::pair<const char*, std::vector<i64>>>{
             {"at", {a, p}}, {"at", {b, q}}, {"free", {q, a}}, {"free", {p, b}}})
        test::set_bit(rows.data, test::atom_slot(task, AtomKind::Fluent, name, objects));
    std::vector<u64> succ(8 * rows.words);
    std::vector<i32> parent(8), schema(8), binding(8 * table->label_width()), offsets(2);
    rl::Expansion x;
    x.capacity = 8;
    x.words = rows.words;
    x.label_width = table->label_width();
    x.succ = succ.data();
    x.parent = parent.data();
    x.schema = schema.data();
    x.binding = binding.data();
    x.offsets = offsets.data();
    rl::expand(*table, rows.view(), rows.task_ids.data(), x, rl::ExpandOptions{});
    ASSERT_EQ(x.total, 3u);
    EncodeInput in;
    in.states = rows.view();
    in.task_ids = rows.task_ids.data();
    in.actions = &x;

    EncodingSpec spec;
    const Facts want = spec.goal().facts({"at", 2}, 1);
    const Facts gain = want.false_in(spec.state()).true_in(spec.actions().after());
    const NodeSet goal = spec.entities("goal", {want});
    const NodeSet move = spec.entities("move", {spec.actions().of(spec.each_normalized_action_family())});
    spec.relation("gain", gain, move[gain] + goal[gain] + gain.objects());
    const auto encoder = FlatEncoder::create(table, spec);
    const std::vector<Graph> graphs = decode(*encoder->encode(in), encoder->schema());
    ASSERT_EQ(graphs.size(), 1u);
    // the objects, the two goals over `at`, the moves of a and of b and `press`: moving b reaches a goal
    EXPECT_EQ(graphs[0].tuples, (std::map<std::string, std::vector<std::vector<i64>>>{{"gain", {{7, 5, b, p}}}}));
    // the expansion has to hold the successor states
    x.succ = nullptr;
    expect_refused([&] { (void)encoder->encode(in); }, "successor states");
}

TEST(EncodingNodeSets, TheRowsOfAnExpansionCostWhatTheNodesAndRelationsOfTheirActionsTake)
{
    const auto table = rl::TaskTable::single(two_balls());
    const std::vector<u32> arities = table->schema_arities();  // go with three parameters, press with none
    const auto costs = [&](auto&& declare)
    {
        EncodingSpec spec;
        spec.relation("at", spec.state().facts({"at", 2}), spec.state().facts({"at", 2}).objects());
        declare(spec);
        return FlatEncoder::create(table, spec)->schema().action_costs(arities);
    };
    // every action is a node
    const ActionCosts nodes = costs(
        [](EncodingSpec& spec)
        { spec.entities("move", {spec.actions().of("go", 3), spec.actions().of("press", 0)}); });
    EXPECT_TRUE(nodes.entities);
    EXPECT_EQ(nodes.args, 0u);
    EXPECT_EQ(nodes.graph_rows, 0u);
    // go is a tuple of six arguments; press, which nothing reads, is applicable at most once in a graph
    const ActionCosts tuples = costs(
        [](EncodingSpec& spec)
        {
            const BindingItems go = spec.actions().of("go", 3);
            spec.relation("go", go, go.objects() + go.objects());
        });
    EXPECT_FALSE(tuples.entities);
    EXPECT_EQ(tuples.args, 6u);
    EXPECT_EQ(tuples.graph_rows, 1u);
    EXPECT_EQ(tuples.rows, 1u);
    // go is read by nothing: its rows count as nodes and as tuples of one argument
    const ActionCosts unread = costs([](EncodingSpec& spec)
                                     { spec.entities("move", {spec.actions().of("press", 0)}); });
    EXPECT_TRUE(unread.entities);
    EXPECT_EQ(unread.args, 1u);
}

TEST(EncodingNodeSets, ADeclarationWithoutOneNodePerItemIsRefusedWithItsConflict)
{
    EncodingSpec spec;
    const Facts held = spec.state().facts({"at", 2}), want = spec.goal().facts({"at", 2}, 1);
    const NodeSet goal = spec.entities("goal", {want.true_in(spec.state())});
    // a goal literal that does not hold has no node, and a fact that is no goal has none
    expect_refused([&] { spec.relation("a", want, goal[want]); }, "goal");
    expect_refused([&] { spec.relation("b", held, goal[held]); }, "goal");
    EXPECT_NO_THROW(spec.relation("c", want & held, goal[want & held]));
    // a literal that holds has a node in `goal` already
    expect_refused([&] { spec.entities("again", {{"x", held}, {"y", held}}); }, "two of the sources");
    // of the members of a family only the fluent ones have two nodes, as facts and as goal literals
    const PredicateFamily every = spec.each_domain_predicate();
    const PredicateFamily fluent = spec.each_domain_predicate({.static_predicates = false, .derived = false});
    const NodeSet mixed = spec.entities("mixed", {spec.goal().facts(every, -1), spec.state().facts(fluent)});
    const Facts met = spec.goal().facts(every, -1) & spec.state().facts(every);
    expect_refused([&] { spec.relation("m_" + every.name(), met, mixed[met]); },
                   "an item has two nodes in mixed, one as [-]{name}[g] and one as {name}: use two sets");
    // an atom cannot be true and false in one state
    expect_refused([&] { (void)(want.true_in(spec.state()) & want.false_in(spec.state())); }, "at");
}
}  // namespace
