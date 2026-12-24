// The framework call of a flat schema (mymyr/encoding/call.hpp): the call signature of the worked definition in both
// word forms, its refusals, and the host call against the capacity form of the CPU encoder, byte for byte: every
// result in both word forms and ring layouts, a live prefix, an invalid row, the rows of an expansion and its status
// word, the constant literals of goals and subgoal layers, and shapes that do not match.

#include "matrix.hpp"
#include "relations_support.hpp"
#include "support.hpp"

#include "mymyr/encoding/call.hpp"
#include "mymyr/encoding/signature.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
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

u64 element_bytes(const std::string& dtype)
{
    return dtype == "uint64" || dtype == "int64" || dtype == "float64" ? 8 : dtype == "uint8" ? 1 : 4;
}

/// The presence bitmap of the worked definition: the states, the task ids and every part of its inputs, the ring head
/// with `ring`.
std::vector<u8> present_of(const EncodingSchema& schema, bool ring)
{
    std::vector<u8> present;
    for (const SignatureArray& a : logical_signature(schema).operands)
        present.push_back(a.name == "trace.head" ? u8{ring} : u8{a.name != "derived"});
    return present;
}

std::vector<std::string> names_of(const std::vector<SignatureArray>& arrays)
{
    std::vector<std::string> out;
    for (const SignatureArray& a : arrays)
        out.push_back(a.name);
    return out;
}

/// The operands of a call of the worked rows in the order of `s`, and their extents; `live` the live rows.
struct Operands
{
    std::vector<const void*> data;
    std::vector<std::vector<u64>> extents;
};

Operands operands_of(const CallSignature& s, const WorkedRows& w, const i64* live = nullptr)
{
    Operands o;
    const u64 G = w.rows.size(), W = w.rows.words;
    const u64 halves = s.form.words == WordForm::Halves ? 2 : 1;
    const std::vector<std::string> names = names_of(s.operands);
    const bool ring = std::ranges::find(names, std::string("trace.head")) != names.end();
    for (const SignatureArray& a : s.operands)
    {
        const std::string& n = a.name;
        const auto put = [&](const void* p, std::vector<u64> e)
        {
            o.data.push_back(p);
            o.extents.push_back(std::move(e));
        };
        if (n == "states")
            put(w.rows.data.data(), {G, halves * W});
        else if (n == "task_ids")
            put(w.rows.task_ids.data(), {G});
        else if (n == "candidates.count")
            put(w.candidate_count.data(), {G});
        else if (n == "candidates.objects")
            put(w.candidate_objects.data(), {G, 3, 2});
        else if (n == "previous")
            put(w.previous.data(), {G, halves * W});
        else if (n == "trace.count")
            put(w.trace_count.data(), {G});
        else if (n == "trace.head")
            put(w.head.data(), {G});
        else if (n == "trace.dt")
            put(ring ? w.ring_dt.data() : w.dt.data(), {G, 6});
        else if (n == "live")
            put(live, {halves});
        else
            ADD_FAILURE() << "no operand " << n;
    }
    return o;
}

const std::vector<u64> k_steps{8};

CallShape shape_of(const Operands& o)
{
    CallShape shape;
    shape.extents = o.extents;
    shape.capacities = BatchShape{0, 40, 40, 0, 0, 0};
    shape.collections = k_steps;
    return shape;
}

/// The results of one encode of `call`, each poisoned before: a call writes every byte.
std::vector<std::vector<std::byte>> encode(const HostCall& call, const Operands& o)
{
    std::vector<std::vector<std::byte>> results;
    std::vector<void*> pointers;
    for (usize i = 0; i < call.signature().results.size(); ++i)
    {
        u64 bytes = element_bytes(call.signature().results[i].dtype);
        for (const u64 e : call.result_extents()[i])
            bytes *= e;
        results.emplace_back(bytes, std::byte{0x5a});
    }
    for (auto& r : results)
        pointers.push_back(r.empty() ? nullptr : r.data());
    ThreadPool pool(2);
    EncodeScratch scratch;
    call.encode(o.data, pointers, pool, scratch);
    return results;
}

/// The capacity form of the CPU encoder for the first `graphs` rows.
std::shared_ptr<const rl::ArrayBundle> reference(const FlatEncoder& encoder, const WorkedRows& w, u64 graphs)
{
    EncodeInput in = input_of(w);
    in.states.rows = graphs;
    ThreadPool pool(2);
    EncodeScratch scratch;
    FlatSizes sizes;
    ExtraSizes extra;
    return encoder.encode_capacity(in, BatchShape{graphs, 40, 40, 0, 0, 0}, pool, scratch, sizes, nullptr, &extra,
                                   k_steps);
}

/// Every result of the call holds the bytes of the array of `want` of its name and is zero past them.
void expect_prefixes(const HostCall& call, const std::vector<std::vector<std::byte>>& got, const rl::ArrayBundle& want)
{
    for (usize i = 0; i < got.size(); ++i)
    {
        const std::string& name = call.signature().results[i].name;
        const rl::ArrayInfo* info = want.find(name);
        ASSERT_NE(info, nullptr) << name;
        const u64 bytes = info->elements() * rl::dtype_bytes(info->dtype);
        ASSERT_LE(bytes, got[i].size()) << name;
        if (bytes)
        {
            EXPECT_EQ(std::memcmp(got[i].data(), want.data(*info), bytes), 0) << name;
        }
        for (u64 k = bytes; k < got[i].size(); ++k)
            ASSERT_EQ(got[i][k], std::byte{0}) << name << " at " << k;
    }
}

const std::vector<std::byte>& result(const HostCall& call, const std::vector<std::vector<std::byte>>& got,
                                     std::string_view name)
{
    for (usize i = 0; i < got.size(); ++i)
        if (call.signature().results[i].name == name)
            return got[i];
    throw std::invalid_argument("no result " + std::string(name));
}
}  // namespace

TEST(EncodingCall, TheSignatureOrdersThePresentOperandsAndTheResults)
{
    const auto table = eight_blocks();
    const auto encoder = FlatEncoder::create(table, worked_definition().spec);
    const EncodingSchema& schema = encoder->schema();
    const LogicalSignature logical = logical_signature(schema);
    EXPECT_EQ(CallSignature::k_version, 2u);

    const CallSignature words = call_signature(schema, present_of(schema, true), {});
    EXPECT_EQ(names_of(words.operands), (std::vector<std::string>{"states", "task_ids", "candidates.count",
                                                                  "candidates.objects", "previous", "trace.count",
                                                                  "trace.head", "trace.dt"}));
    ASSERT_EQ(words.passed.size(), words.operands.size());
    for (usize i = 0; i < words.passed.size(); ++i)
        EXPECT_EQ(logical.operands[words.passed[i]].name, words.operands[i].name);
    EXPECT_EQ(words.words, (std::vector<u8>{1, 0, 0, 0, 1, 0, 0, 0}));
    EXPECT_EQ(words.operands[0].dtype, "uint64");
    EXPECT_EQ(words.operands[0].extents, (std::vector<std::string>{"G", "W"}));
    EXPECT_EQ(names_of(words.results), names_of(logical.results));
    EXPECT_EQ(words.results.back().name, "sizes");
    EXPECT_EQ(words.results.back().extents, std::vector<std::string>{"7"});

    // uint32 halves, live rows and the framework's scratch; no ring head
    const CallSignature halves =
        call_signature(schema, present_of(schema, false), {WordForm::Halves, WordForm::Halves, true, true});
    EXPECT_EQ(names_of(halves.operands), (std::vector<std::string>{"states", "task_ids", "candidates.count",
                                                                   "candidates.objects", "previous", "trace.count",
                                                                   "trace.dt", "live"}));
    EXPECT_EQ(halves.operands[0].dtype, "uint32");
    EXPECT_EQ(halves.operands[0].extents, (std::vector<std::string>{"G", "2*W"}));
    EXPECT_EQ(halves.operands[4].extents, (std::vector<std::string>{"G", "2*W"}));
    EXPECT_EQ(halves.operands.back().dtype, "uint32");
    EXPECT_EQ(halves.operands.back().extents, std::vector<std::string>{"2"});
    EXPECT_EQ(halves.passed.back(), ~u32{0});
    ASSERT_GE(halves.results.size(), 2u);
    const SignatureArray& sizes = halves.results[halves.results.size() - 2];
    EXPECT_EQ(sizes.name, "sizes");
    EXPECT_EQ(sizes.dtype, "uint32");
    EXPECT_EQ(sizes.extents, (std::vector<std::string>{"7", "2"}));
    EXPECT_EQ(halves.results.back().name, "scratch");
    EXPECT_EQ(halves.results.back().dtype, "uint8");

    // the live rows of the word form: a signed count
    const CallSignature live =
        call_signature(schema, present_of(schema, false), {WordForm::Words, WordForm::Words, true, false});
    EXPECT_EQ(live.operands.back().name, "live");
    EXPECT_EQ(live.operands.back().dtype, "int64");
    EXPECT_EQ(live.operands.back().extents, std::vector<std::string>{"1"});
}

TEST(EncodingCall, ABitmapWithoutARequiredOperandAndASchemaWithoutAVariantAreRefused)
{
    const auto table = eight_blocks();
    const auto encoder = FlatEncoder::create(table, worked_definition().spec);
    const EncodingSchema& schema = encoder->schema();
    std::vector<u8> present = present_of(schema, true);
    expect_refused([&] { (void)call_signature(schema, std::vector<u8>(3, 1), {}); }, "the presence bitmap has 3 entries");
    present[0] = 0;
    expect_refused([&] { (void)call_signature(schema, present, {}); }, "the operand 'states' is required");
    present = present_of(schema, true);
    const std::vector<std::string> names = names_of(logical_signature(schema).operands);
    present[static_cast<usize>(std::ranges::find(names, std::string("trace.count")) - names.begin())] = 0;
    expect_refused([&] { (void)call_signature(schema, present, {}); }, "'trace.count' is required");

    FlatOptions horizon;
    horizon.include_static = false;
    horizon.horizon.mode = HorizonMode::Full;
    horizon.goal_derivations = {GoalDerivation::Plain, GoalDerivation::Satisfied, GoalDerivation::Unsatisfied};
    const auto horizons = FlatEncoder::create(table, horizon);
    expect_refused([&] { (void)call_signature(horizons->schema(), {}, {}); }, "a horizon schema has no call signature");
}

TEST(EncodingCall, TheHostCallIsTheCapacityFormInBothWordFormsAndRingLayouts)
{
    const auto table = eight_blocks();
    const auto encoder = FlatEncoder::create(table, worked_definition().spec);
    for (const bool ring : {false, true})
        for (const WordForm form : {WordForm::Words, WordForm::Halves})
        {
            SCOPED_TRACE(testing::Message() << "ring " << ring << " halves " << (form == WordForm::Halves));
            WorkedRows w;
            make_worked_rows(*table, w, ring);
            const CallSignature s = call_signature(encoder->schema(), present_of(encoder->schema(), ring), {form, form});
            const Operands o = operands_of(s, w);
            const HostCall call(encoder, s, shape_of(o));
            EXPECT_EQ(call.graphs(), 3u);
            const auto got = encode(call, o);
            expect_prefixes(call, got, *reference(*encoder, w, 3));
            // the size words: 30 entities, the six steps the trace keeps
            const auto* words = reinterpret_cast<const u64*>(result(call, got, "sizes").data());
            EXPECT_EQ(words[0], 30u);
            EXPECT_EQ(words[5], 0u);
            EXPECT_EQ(words[6], 6u);
        }
}

TEST(EncodingCall, LiveRowsEncodeTheirCountClampedToTheRowsAndZeroThePerGraphEntriesPastIt)
{
    const auto table = eight_blocks();
    const auto encoder = FlatEncoder::create(table, worked_definition().spec);
    WorkedRows w;
    make_worked_rows(*table, w, true);
    for (const WordForm form : {WordForm::Words, WordForm::Halves})
    {
        const CallSignature s =
            call_signature(encoder->schema(), present_of(encoder->schema(), true), {form, form, true, false});
        i64 live = 0;
        const Operands o = operands_of(s, w, &live);
        const HostCall call(encoder, s, shape_of(o));
        for (const i64 n : {i64{3}, i64{2}, i64{1}, i64{7}, std::numeric_limits<i64>::max()})
        {
            SCOPED_TRACE(testing::Message() << "live " << n << " halves " << (form == WordForm::Halves));
            live = n;
            expect_prefixes(call, encode(call, o), *reference(*encoder, w, static_cast<u64>(std::min<i64>(n, 3))));
        }
        // a count of zero or below: no rows
        for (const i64 n : {i64{0}, i64{-1}, std::numeric_limits<i64>::min()})
        {
            SCOPED_TRACE(testing::Message() << "live " << n << " halves " << (form == WordForm::Halves));
            live = n;
            for (const auto& r : encode(call, o))
                for (const std::byte b : r)
                    ASSERT_EQ(b, std::byte{0});
        }
    }
}

TEST(EncodingCall, AnInvalidRowWritesTheSizesOfTheValidRowsAndZeroArrays)
{
    const auto table = eight_blocks();
    const auto encoder = FlatEncoder::create(table, worked_definition().spec);
    WorkedRows w;
    make_worked_rows(*table, w, false);
    const CallSignature s = call_signature(encoder->schema(), present_of(encoder->schema(), false), {});
    const Operands o = operands_of(s, w);
    const HostCall call(encoder, s, shape_of(o));
    const auto valid = encode(call, o);
    const auto* all = reinterpret_cast<const u64*>(result(call, valid, "sizes").data());

    // graph 1 alone: its sizes, which the batch without it lacks
    WorkedRows one;
    make_worked_rows(*table, one, false);
    const u64 W = one.rows.words;
    std::copy_n(w.rows.data.begin() + static_cast<std::ptrdiff_t>(W), W, one.rows.data.begin());
    std::copy_n(w.previous.begin() + static_cast<std::ptrdiff_t>(W), W, one.previous.begin());
    one.candidate_count[0] = w.candidate_count[1];
    one.trace_count[0] = w.trace_count[1];
    const auto second = reference(*encoder, one, 1);
    const rl::ArrayInfo* info = second->find("sizes");
    ASSERT_NE(info, nullptr);
    const auto* graph1 = static_cast<const u64*>(second->data(*info));

    w.candidate_count[1] = 4;  // more rows than the input has: graph 1 is invalid
    const auto got = encode(call, o);
    const auto* words = reinterpret_cast<const u64*>(result(call, got, "sizes").data());
    for (const usize k : {0, 1, 2, 3, 4, 6})
        EXPECT_EQ(words[k], all[k] - graph1[k]) << k;
    EXPECT_EQ(words[5], k_overflow_input);
    for (usize i = 0; i < got.size(); ++i)
    {
        if (call.signature().results[i].name == "sizes")
            continue;
        for (const std::byte b : got[i])
            ASSERT_EQ(b, std::byte{0}) << call.signature().results[i].name;
    }
}

namespace
{
/// Rows with applicable actions: three states of a walk.
WorkedRows walked_rows(const rl::TaskTable& table)
{
    WorkedRows w;
    w.rows = test::random_walk(table, 0, 3, 5);
    return w;
}

std::shared_ptr<const rl::TaskTable> blocks()
{
    return rl::TaskTable::single(test::pddl_task("blocks", "smedium"));
}

/// The expansion of three rows, padded past its rows with labels that no graph may read, and its status word.
struct WorkedActions
{
    rl::Expansion x;
    std::vector<i32> parent, schema, binding, offsets, index;
    i32 status = 0;
    u64 rows = 0;
};

void expand_rows(const rl::TaskTable& table, const WorkedRows& w, WorkedActions& a)
{
    a.rows = 64;
    a.parent.assign(a.rows, -5);
    a.schema.assign(a.rows, -5);
    a.binding.assign(a.rows * table.label_width(), -5);
    a.index.assign(a.rows, -5);
    a.offsets.assign(w.rows.size() + 1, 0);
    a.x.capacity = a.rows;
    a.x.words = w.rows.words;
    a.x.label_width = table.label_width();
    a.x.parent = a.parent.data();
    a.x.schema = a.schema.data();
    a.x.binding = a.binding.data();
    a.x.offsets = a.offsets.data();
    a.x.index = a.index.data();
    rl::ExpandOptions options;
    options.drop_noops = true;
    rl::expand(table, w.rows.view(), w.rows.task_ids.data(), a.x, options);
    ASSERT_FALSE(a.x.overflow());
    ASSERT_GT(a.x.total, 0u);
}

/// The operands of a call of the rows with their actions, in the order of `s`.
Operands action_operands(const CallSignature& s, const WorkedRows& w, const WorkedActions& a, const i64* live)
{
    Operands o;
    const u64 G = w.rows.size(), halves = s.form.words == WordForm::Halves ? 2 : 1;
    for (const SignatureArray& array : s.operands)
    {
        const std::string& n = array.name;
        const auto put = [&](const void* p, std::vector<u64> e)
        {
            o.data.push_back(p);
            o.extents.push_back(std::move(e));
        };
        if (n == "states")
            put(w.rows.data.data(), {G, halves * w.rows.words});
        else if (n == "task_ids")
            put(w.rows.task_ids.data(), {G});
        else if (n == "action_offsets")
            put(a.offsets.data(), {G + 1});
        else if (n == "action_schema")
            put(a.schema.data(), {a.rows});
        else if (n == "action_binding")
            put(a.binding.data(), {a.rows, a.x.label_width});
        else if (n == "action_parent")
            put(a.parent.data(), {a.rows});
        else if (n == "action_index")
            put(a.index.data(), {a.rows});
        else if (n == "action_status")
            put(&a.status, {1});
        else if (n == "live")
            put(live, {halves});
        else
            ADD_FAILURE() << "no operand " << n;
    }
    return o;
}

std::vector<u8> present_actions(const EncodingSchema& schema)
{
    std::vector<u8> present;
    for (const SignatureArray& a : logical_signature(schema).operands)
        present.push_back(a.name == "states" || a.name == "task_ids" || a.name.starts_with("action_"));
    return present;
}

CallShape action_shape(const Operands& o)
{
    CallShape shape;
    shape.extents = o.extents;
    shape.capacities = BatchShape{0, 200, 800, 100, 0, 0};
    return shape;
}

u64 size_word(const HostCall& call, const std::vector<std::vector<std::byte>>& got, usize k)
{
    return reinterpret_cast<const u64*>(result(call, got, "sizes").data())[k];
}

void expect_zero_arrays(const HostCall& call, const std::vector<std::vector<std::byte>>& got)
{
    for (usize i = 0; i < got.size(); ++i)
    {
        const std::string& name = call.signature().results[i].name;
        if (name != "sizes")
        {
            EXPECT_TRUE(std::ranges::all_of(got[i], [](std::byte b) { return b == std::byte{0}; })) << name;
        }
    }
}
}  // namespace

TEST(EncodingCall, TheRowsOfAnExpansionAreTheActionsOfTheCapacityForm)
{
    const auto table = blocks();
    FlatOptions options = test::encoder_options();
    options.targets = {NodeKind::Action};
    const auto encoder = FlatEncoder::create(table, options);
    const WorkedRows w = walked_rows(*table);
    WorkedActions a;
    ASSERT_NO_FATAL_FAILURE(expand_rows(*table, w, a));
    for (const WordForm form : {WordForm::Words, WordForm::Halves})
    {
        const CallSignature s =
            call_signature(encoder->schema(), present_actions(encoder->schema()), {form, form, true, false});
        i64 live = 0;
        const Operands o = action_operands(s, w, a, &live);
        const HostCall call(encoder, s, action_shape(o));
        for (const u64 n : {u64{3}, u64{2}, u64{0}})
        {
            SCOPED_TRACE(testing::Message() << "live " << n << " halves " << (form == WordForm::Halves));
            live = static_cast<i64>(n);
            const auto got = encode(call, o);
            EncodeInput in;
            in.states = w.rows.view();
            in.states.rows = n;
            in.task_ids = w.rows.task_ids.data();
            in.actions = &a.x;
            ThreadPool pool(2);
            EncodeScratch scratch;
            FlatSizes sizes;
            const auto want = encoder->encode_capacity(in, BatchShape{n, 200, 800, 100, 0, 0}, pool, scratch, sizes);
            EXPECT_EQ(size_word(call, got, 0), sizes.entities);
            EXPECT_EQ(size_word(call, got, 3), sizes.targets);
            EXPECT_EQ(size_word(call, got, 5), 0u);
            EXPECT_EQ(sizes.targets, static_cast<u64>(a.offsets[n]));
            for (usize i = 0; i < got.size(); ++i)
            {
                const std::string& name = call.signature().results[i].name;
                if (name == "sizes")
                    continue;
                const rl::ArrayInfo* info = want->find(name);
                ASSERT_NE(info, nullptr) << name;
                const u64 bytes = info->elements() * rl::dtype_bytes(info->dtype);
                ASSERT_LE(bytes, got[i].size()) << name;
                if (bytes)
                {
                    EXPECT_EQ(std::memcmp(got[i].data(), want->data(*info), bytes), 0) << name;
                }
                for (u64 k = bytes; k < got[i].size(); ++k)
                    ASSERT_EQ(got[i][k], std::byte{0}) << name << " at " << k;
            }
        }
    }
}

TEST(EncodingCall, ExpansionRowsThatAreNotCompleteOrNotOfTheirStateAreFlagged)
{
    const auto table = blocks();
    const auto encoder = FlatEncoder::create(table, test::encoder_options());
    const WorkedRows w = walked_rows(*table);
    WorkedActions a;
    ASSERT_NO_FATAL_FAILURE(expand_rows(*table, w, a));
    const CallSignature s = call_signature(encoder->schema(), present_actions(encoder->schema()), {});
    const Operands o = action_operands(s, w, a, nullptr);
    const HostCall call(encoder, s, action_shape(o));
    const auto valid = encode(call, o);
    EXPECT_EQ(size_word(call, valid, 5), 0u);
    // the status word of the expansion: nothing is encoded, and the batch says why
    for (const auto& [status, flags] : {std::pair<i32, u32>{1, k_overflow_capacity}, {2, k_overflow_input},
                                        {3, k_overflow_capacity | k_overflow_input}, {4, k_overflow_input}})
    {
        SCOPED_TRACE(testing::Message() << "status " << status);
        a.status = status;
        EXPECT_EQ(refused_actions(a.offsets.data(), &a.status), flags);
        const auto got = encode(call, o);
        for (const usize k : {0, 1, 2, 3, 4})
            EXPECT_EQ(size_word(call, got, k), 0u);
        EXPECT_EQ(size_word(call, got, 5), flags);
        expect_zero_arrays(call, got);
    }
    a.status = 0;
    EXPECT_EQ(refused_actions(a.offsets.data(), nullptr), 0u);

    // the rows of graph 1 name another state, or its slice is past the rows: an empty graph in the sizes
    a.status = 0;
    ASSERT_GT(a.offsets[2], a.offsets[1]);
    i32& parent = a.parent[static_cast<usize>(a.offsets[1])];
    parent = 0;
    auto got = encode(call, o);
    EXPECT_EQ(size_word(call, got, 5), k_overflow_input);
    EXPECT_GT(size_word(call, got, 0), 0u);
    EXPECT_LT(size_word(call, got, 0), size_word(call, valid, 0));
    expect_zero_arrays(call, got);
    parent = 1;
    const i32 end = std::exchange(a.offsets[3], static_cast<i32>(a.rows) + 1);
    got = encode(call, o);
    EXPECT_EQ(size_word(call, got, 5), k_overflow_input);
    expect_zero_arrays(call, got);
    a.offsets[3] = end;
    const auto again = encode(call, o);
    EXPECT_EQ(again, valid);

    CallShape narrow = action_shape(o);
    for (usize i = 0; i < s.operands.size(); ++i)
        if (s.operands[i].name == "action_binding")
            narrow.extents[i][1] -= 1;
    expect_refused([&] { HostCall refused(encoder, s, narrow); }, "fewer than the table's label width");
}

TEST(EncodingCall, TheConstantLiteralsOfTheGoalsAndTheSubgoalLayersAreOperands)
{
    namespace m = test::encoding_matrix;
    const auto table = m::table_of("gripper", {"p01", "p02"});
    FlatOptions options = test::encoder_options();
    options.goal_derivations = {GoalDerivation::Plain, GoalDerivation::Satisfied};
    options.max_goal_level = 2;
    const auto encoder = FlatEncoder::create(table, options);
    const u64 n = 24;
    m::Batch batch = m::make_batch(table, n, true, 71);
    m::add_layered_rows(batch, 2, 1, 73);
    m::Inputs inputs;
    inputs.row_goals = inputs.constants = true;
    inputs.layers = 2;
    m::add_constant_rows(batch, encoder->context(), inputs.layers, 4, 72);
    const EncodeInput in = m::host_input(batch, n, inputs);
    const LogicalSignature logical = logical_signature(encoder->schema());
    const auto present = [&](auto&& given)
    {
        std::vector<u8> bits;
        for (const SignatureArray& a : logical.operands)
            bits.push_back(given(a.name));
        return bits;
    };
    const auto core = [](std::string_view name)
    {
        return name == "states" || name == "task_ids" || name == "goal_pos" || name == "goal_neg" ||
               name == "subgoal_pos" || name == "subgoal_neg";
    };
    const CallForm form{WordForm::Words, WordForm::Words, false, false};
    const CallSignature s = call_signature(
        encoder->schema(),
        present([&](std::string_view name) { return core(name) || name.ends_with("_constants"); }), form);
    Operands o;
    for (const SignatureArray& a : s.operands)
    {
        const bool subgoals = a.name.starts_with("subgoal");
        if (a.name == "task_ids")
            o.data.push_back(batch.task_ids.data()), o.extents.push_back({n});
        else if (a.name.ends_with("_constants"))
        {
            EXPECT_EQ(a.extents, (subgoals ? std::vector<std::string>{"G", "Cs", "Ms"}
                                           : std::vector<std::string>{"G", "Cg", "Mg"}));
            EXPECT_TRUE(a.optional && a.dtype == "int32");
            o.data.push_back((subgoals ? batch.layer_constants : batch.goal_constants).data());
            o.extents.push_back({n, batch.constant_capacity, batch.constant_width});
        }
        else if (subgoals)
        {
            o.data.push_back((a.name == "subgoal_pos" ? batch.layer_pos : batch.layer_neg).data());
            o.extents.push_back({n, batch.layers, batch.words});
        }
        else
        {
            const std::vector<u64>& words =
                a.name == "states" ? batch.states : a.name == "goal_pos" ? batch.goal_pos : batch.goal_neg;
            o.data.push_back(words.data());
            o.extents.push_back({n, batch.words});
        }
    }
    const auto exact = encoder->encode(in);
    ThreadPool pool(1);
    EncodeScratch scratch;
    const FlatSizes sizes = encoder->count(in, pool, scratch);
    EncodeInput bare = in;
    bare.goal_constants = bare.subgoal_constants = {};
    EXPECT_GT(sizes.args, encoder->count(bare, pool, scratch).args) << "no constant literal";
    CallShape shape;
    shape.extents = o.extents;
    shape.capacities = BatchShape{0, sizes.entities, sizes.args, sizes.targets, sizes.history, 0};
    const HostCall call(encoder, s, shape);
    const auto got = encode(call, o);
    for (usize i = 0; i < got.size(); ++i)
    {
        const std::string& name = call.signature().results[i].name;
        if (name == "sizes")
            continue;
        const rl::ArrayInfo* info = exact->find(name);
        ASSERT_NE(info, nullptr) << name;
        ASSERT_EQ(info->elements() * rl::dtype_bytes(info->dtype), got[i].size()) << name;
        if (!got[i].empty())
        {
            EXPECT_EQ(std::memcmp(got[i].data(), exact->data(*info), got[i].size()), 0) << name;
        }
    }
    // the literals of a goal or a layer belong to its masks
    const auto call_with = [&](auto&& given) { return call_signature(encoder->schema(), present(given), form); };
    expect_refused([&] { (void)call_with([](std::string_view name)
                                         { return name == "states" || name == "goal_constants"; }); },
                   "without the goal masks");
    expect_refused([&] { (void)call_with([](std::string_view name)
                                         { return name == "states" || name == "subgoal_constants"; }); },
                   "without the subgoal masks");
}

TEST(EncodingCall, AShapeThatDoesNotMatchTheVariantIsRefused)
{
    const auto table = eight_blocks();
    const auto encoder = FlatEncoder::create(table, worked_definition().spec);
    WorkedRows w;
    make_worked_rows(*table, w, true);
    const CallSignature s = call_signature(encoder->schema(), present_of(encoder->schema(), true), {});
    const Operands o = operands_of(s, w);
    auto refused = [&](usize operand, std::vector<u64> extents, std::string_view part)
    {
        CallShape shape = shape_of(o);
        shape.extents[operand] = std::move(extents);
        expect_refused([&] { HostCall call(encoder, s, shape); }, part);
    };
    refused(1, {2}, "the operand 'task_ids' has extent 2 along G, which is 3");
    refused(7, {3, 6, 1}, "the operand 'trace.dt' has rank 3, its signature 2");
    refused(3, {3, 3, 3}, "the operand 'candidates.objects' has extent 3 along 2, which is 2");
    CallShape shape = shape_of(o);
    shape.collections.clear();
    expect_refused([&] { HostCall call(encoder, s, shape); }, "the call gives 0 collection capacities");

    const CallSignature halves =
        call_signature(encoder->schema(), present_of(encoder->schema(), true), {WordForm::Halves, WordForm::Halves});
    CallShape odd = shape_of(operands_of(halves, w));
    odd.extents[4][1] -= 1;
    expect_refused([&] { HostCall call(encoder, halves, odd); }, "the operand 'previous' has an odd number of uint32 halves");
}
