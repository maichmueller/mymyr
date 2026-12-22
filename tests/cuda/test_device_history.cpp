// History steps on the device: steps that carry an action (FlatOptions::history_actions) and the order of the steps
// (FlatOptions::history_order) in the device batch against the host encoder, invalid actions as invalid input, and the
// history steps of a device ring (DeviceRowStream with RingHistory) and of device collation against one host encode,
// eager and captured.

#include "../cpp/encoding/support.hpp"
#include "mymyr/core/thread_pool.hpp"
#include "mymyr/cuda/encoding.hpp"
#include "mymyr/encoding/encoder.hpp"
#include "mymyr/frontend/domain.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cstring>
#include <functional>
#include <memory>
#include <random>
#include <string>
#include <vector>

using namespace mymyr;

#define SKIP_WITHOUT_GPU()                                                                                              \
    do                                                                                                                  \
    {                                                                                                                   \
        if (cuda::device_count() == 0)                                                                                  \
            GTEST_SKIP() << "no CUDA device";                                                                           \
    } while (0)

namespace
{
cuda::ContextPtr device_context()
{
    cuda::ContextOptions o;
    o.max_bytes = u64{1} << 30;  // the GPU is shared
    return cuda::DeviceContext::create(0, o);
}

template<class T>
cuda::DeviceBuffer upload(const cuda::ContextPtr& ctx, cudaStream_t stream, const std::vector<T>& v)
{
    cuda::DeviceBuffer buffer(ctx, std::max<u64>(v.size() * sizeof(T), 8), stream);
    if (!v.empty())
        cuda::check(cudaMemcpyAsync(buffer.data(), v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice, stream),
                    "upload");
    return buffer;
}

template<class T>
void overwrite(cuda::DeviceBuffer& buffer, cudaStream_t stream, const std::vector<T>& v)
{
    ASSERT_LE(v.size() * sizeof(T), buffer.size());
    cuda::check(cudaMemcpyAsync(buffer.data(), v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice, stream), "upload");
}

// ------------------------------------------------------------------------------------------------ rows and histories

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

/// Two tables: blocks of two instances of different sizes, and one instance with schemas without parameters, with
/// collapsed parameters and split by a disjunction.
std::vector<rl::TaskTablePtr> tables()
{
    const auto domain = frontend::Domain::from_string(kLights, "lights.pddl");
    return {rl::TaskTable::create({test::pddl_task("blocks", "probBLOCKS-8-0"), test::pddl_task("blocks", "smedium")}),
            rl::TaskTable::single(Task::create(*domain->instantiate_string(kLightsProblem, "p.pddl")))};
}

/// Rows of every instance of a table (their atom words, then their numeric words), each with a history of up to `steps` steps: random dt, a
/// literal or two over the fluent slots of its instance and, on three steps in four, an action of a random schema over
/// random objects of the instance (applicable or not). Some rows have no steps.
struct HistoryRows
{
    std::vector<u64> states, pos, neg;
    std::vector<i32> task_ids, dt, count, schema, binding;
    u32 words = 0, numeric_words = 0, steps = 0, width = 0;
    [[nodiscard]] u64 size() const noexcept { return task_ids.size(); }
    /// The words of a state row: its atom words and its numeric words.
    [[nodiscard]] u64 row_words() const noexcept { return u64{words} + numeric_words; }
};

HistoryRows make_rows(const rl::TaskTable& table, u64 per_instance, u32 steps, u64 seed)
{
    HistoryRows r;
    r.words = table.words();
    r.numeric_words = table.numeric_words();
    r.steps = steps;
    r.width = table.label_width();
    for (u32 i = 0; i < table.size(); ++i)
    {
        const test::Rows walk = test::random_walk(table, i, per_instance, seed + i);
        r.states.insert(r.states.end(), walk.data.begin(), walk.data.end());
        r.task_ids.insert(r.task_ids.end(), walk.task_ids.begin(), walk.task_ids.end());
    }
    const u64 n = r.size();
    r.pos.assign(n * steps * r.words, 0);
    r.neg = r.pos;
    r.dt.assign(n * steps, 0);
    r.count.assign(n, 0);
    r.schema.assign(n * steps, -1);
    r.binding.assign(n * steps * r.width, -1);
    std::mt19937_64 rng(seed);
    for (u64 g = 0; g < n; ++g)
    {
        const Task& task = *table.task(static_cast<u32>(r.task_ids[g]));
        const u32 slots = task.atoms().fluent_slots();
        const u64 objects = task.data().objects.size();
        const u32 c = static_cast<u32>(rng() % (steps + 1));
        r.count[g] = static_cast<i32>(c);
        for (u32 j = 0; j < c; ++j)
        {
            const u64 at = g * steps + j;
            r.dt[at] = static_cast<i32>(j) - static_cast<i32>(c);
            const u32 slot = static_cast<u32>(rng() % slots);
            r.pos[at * r.words + (slot >> 6)] |= u64{1} << (slot & 63);
            const u32 other = static_cast<u32>(rng() % slots);
            if (other != slot && rng() % 2)
                r.neg[at * r.words + (other >> 6)] |= u64{1} << (other & 63);
            if (rng() % 4 == 0)
                continue;
            const u32 s = static_cast<u32>(rng() % table.num_schemas());
            r.schema[at] = static_cast<i32>(s);
            for (u32 k = 0; k < table.schema_arities()[s]; ++k)
                r.binding[at * r.width + k] = static_cast<i32>(rng() % objects);
        }
    }
    return r;
}

/// The rows with room for `steps` steps: the steps past the given ones are padding.
HistoryRows padded(const HistoryRows& r, u32 steps)
{
    HistoryRows out = r;
    out.steps = steps;
    const u64 n = r.size();
    out.pos.assign(n * steps * r.words, 0);
    out.neg = out.pos;
    out.dt.assign(n * steps, 0);
    out.schema.assign(n * steps, -1);
    out.binding.assign(n * steps * r.width, -1);
    for (u64 g = 0; g < n; ++g)
        for (u32 j = 0; j < r.steps; ++j)
        {
            const u64 from = g * r.steps + j, to = g * steps + j;
            std::copy_n(r.pos.begin() + static_cast<std::ptrdiff_t>(from * r.words), r.words,
                        out.pos.begin() + static_cast<std::ptrdiff_t>(to * r.words));
            std::copy_n(r.neg.begin() + static_cast<std::ptrdiff_t>(from * r.words), r.words,
                        out.neg.begin() + static_cast<std::ptrdiff_t>(to * r.words));
            out.dt[to] = r.dt[from];
            out.schema[to] = r.schema[from];
            std::copy_n(r.binding.begin() + static_cast<std::ptrdiff_t>(from * r.width), r.width,
                        out.binding.begin() + static_cast<std::ptrdiff_t>(to * r.width));
        }
    return out;
}

/// The rows [from, to) with no history steps.
HistoryRows without_steps(const HistoryRows& r, u64 from, u64 to)
{
    HistoryRows out = r;
    for (u64 g = from; g < to; ++g)
    {
        out.count[g] = 0;
        for (u32 j = 0; j < r.steps; ++j)
        {
            const u64 at = g * r.steps + j;
            std::fill_n(out.pos.begin() + static_cast<std::ptrdiff_t>(at * r.words), r.words, 0);
            std::fill_n(out.neg.begin() + static_cast<std::ptrdiff_t>(at * r.words), r.words, 0);
            out.dt[at] = 0;
            out.schema[at] = -1;
            std::fill_n(out.binding.begin() + static_cast<std::ptrdiff_t>(at * r.width), r.width, -1);
        }
    }
    return out;
}

/// Which parts of the steps an input gives.
struct Form
{
    bool literals = true, actions = true;
};

/// The pointers of the arrays of one copy of the rows, on the host or the device.
struct Pointers
{
    const u64 *states = nullptr, *pos = nullptr, *neg = nullptr;
    const i32 *task_ids = nullptr, *dt = nullptr, *count = nullptr, *schema = nullptr, *binding = nullptr;
};

encoding::HistoryInput history_of(const HistoryRows& r, const Pointers& p, u64 from, const Form& form)
{
    encoding::HistoryInput h;
    h.masks.layers = r.steps;
    if (form.literals)
    {
        h.masks.pos = p.pos + from * r.steps * r.words;
        h.masks.neg = p.neg + from * r.steps * r.words;
        h.masks.words = r.words;
        h.masks.stride = u64{r.steps} * r.words;
    }
    h.dt = p.dt + from * r.steps;
    h.count = p.count + from;
    if (form.actions)
    {
        h.action_schema = p.schema + from * r.steps;
        h.action_binding = p.binding + from * r.steps * r.width;
        h.action_width = r.width;
    }
    return h;
}

Pointers host_pointers(const HistoryRows& r)
{
    return {r.states.data(), r.pos.data(), r.neg.data(), r.task_ids.data(), r.dt.data(), r.count.data(),
            r.schema.data(), r.binding.data()};
}

encoding::EncodeInput host_input(const HistoryRows& r, u64 from, u64 to, const Form& form)
{
    encoding::EncodeInput in;
    in.states = rl::StateBatchView{r.states.data() + from * r.row_words(), to - from, r.words, 0, r.numeric_words};
    in.task_ids = r.task_ids.data() + from;
    in.history = history_of(r, host_pointers(r), from, form);
    return in;
}

/// The rows on the device.
struct DeviceRows
{
    cuda::DeviceBuffer states, pos, neg, task_ids, dt, count, schema, binding;

    DeviceRows(const cuda::ContextPtr& ctx, cudaStream_t stream, const HistoryRows& r)
        : states(upload(ctx, stream, r.states)), pos(upload(ctx, stream, r.pos)), neg(upload(ctx, stream, r.neg)),
          task_ids(upload(ctx, stream, r.task_ids)), dt(upload(ctx, stream, r.dt)), count(upload(ctx, stream, r.count)),
          schema(upload(ctx, stream, r.schema)), binding(upload(ctx, stream, r.binding))
    {
        cuda::check(cudaStreamSynchronize(stream), "upload rows");
    }

    /// Replaces the contents with rows of the same shape.
    void refill(cudaStream_t stream, const HistoryRows& r)
    {
        overwrite(states, stream, r.states);
        overwrite(pos, stream, r.pos);
        overwrite(neg, stream, r.neg);
        overwrite(task_ids, stream, r.task_ids);
        overwrite(dt, stream, r.dt);
        overwrite(count, stream, r.count);
        overwrite(schema, stream, r.schema);
        overwrite(binding, stream, r.binding);
    }

    [[nodiscard]] cuda::DeviceEncodeInput input(const HistoryRows& r, u64 from, u64 to, const Form& form,
                                                bool history = true) const
    {
        const Pointers p{static_cast<const u64*>(states.data()),  static_cast<const u64*>(pos.data()),
                         static_cast<const u64*>(neg.data()),     static_cast<const i32*>(task_ids.data()),
                         static_cast<const i32*>(dt.data()),      static_cast<const i32*>(count.data()),
                         static_cast<const i32*>(schema.data()),  static_cast<const i32*>(binding.data())};
        cuda::DeviceEncodeInput in;
        in.graphs = to - from;
        in.states = p.states + from * r.row_words();
        in.state_stride = r.row_words();
        in.state_words = r.words;
        in.numeric_words = r.numeric_words;
        in.task_ids = p.task_ids + from;
        if (history)
            in.history = history_of(r, p, from, form);
        return in;
    }
};

// ------------------------------------------------------------------------------------------------ results

struct Reference
{
    std::shared_ptr<const rl::ArrayBundle> bundle;
    encoding::FlatSizes sizes;
};

Reference host_reference(const encoding::FlatEncoder& encoder, const encoding::EncodeInput& in)
{
    ThreadPool pool(1);
    encoding::EncodeScratch scratch;
    Reference r;
    r.sizes = encoder.count(in, pool, scratch);
    r.bundle = encoder.encode(in);
    return r;
}

struct DeviceResult
{
    std::vector<std::byte> block;
    cuda::OutputLayout layout;
    encoding::FlatSizes sizes;
};

DeviceResult download(cudaStream_t stream, const cuda::OutputLayout& layout, const cuda::DeviceBuffer& block)
{
    DeviceResult result;
    result.layout = layout;
    result.block.resize(block.size());
    cuda::check(cudaMemcpyAsync(result.block.data(), block.data(), block.size(), cudaMemcpyDeviceToHost, stream),
                "download the output");
    cuda::check(cudaStreamSynchronize(stream), "download the output");
    std::memcpy(&result.sizes, result.block.data() + layout.sizes, sizeof(result.sizes));
    return result;
}

void expect_same_arrays(const rl::ArrayBundle& host, const DeviceResult& device)
{
    const cuda::OutputLayout& l = device.layout;
    const cuda::OutputArrays& a = l.arrays;
    struct Array
    {
        const char* name;
        u64 offset;
        bool present;
    };
    const Array arrays[] = {{"task_ids", l.task_ids, true},
                            {"num_objects", l.num_objects, true},
                            {"entity_offsets", l.entity_offsets, true},
                            {"entity_role", l.entity_role, a.entity_arrays},
                            {"entity_ref", l.entity_ref, a.entity_arrays},
                            {"relation_counts", l.relation_counts, a.counts},
                            {"relation_offsets", l.relation_offsets, a.relations},
                            {"relation_arg_offsets", l.relation_arg_offsets, a.relations},
                            {"relation_args", l.relation_args, a.relations},
                            {"goal_complete", l.goal_complete, a.goal_complete},
                            {"target_offsets", l.target_offsets, a.targets},
                            {"target_entity", l.target_entity, a.targets},
                            {"target_group", l.target_group, a.targets},
                            {"history_offsets", l.history_offsets, a.history},
                            {"history_entity", l.history_entity, a.history},
                            {"history_dt", l.history_dt, a.history}};
    for (const Array& array : arrays)
    {
        const rl::ArrayInfo* info = host.find(array.name);
        ASSERT_EQ(info != nullptr, array.present) << array.name;
        if (!info)
            continue;
        const u64 bytes = info->elements() * rl::dtype_bytes(info->dtype);
        ASSERT_LE(array.offset + bytes, device.block.size()) << array.name;
        EXPECT_EQ(std::memcmp(device.block.data() + array.offset, host.data(*info), bytes), 0) << array.name;
    }
}

void expect_sizes(const encoding::FlatSizes& expected, const encoding::FlatSizes& actual)
{
    EXPECT_EQ(actual.entities, expected.entities);
    EXPECT_EQ(actual.tuples, expected.tuples);
    EXPECT_EQ(actual.args, expected.args);
    EXPECT_EQ(actual.targets, expected.targets);
    EXPECT_EQ(actual.history, expected.history);
    EXPECT_EQ(actual.overflow, expected.overflow);
}

cuda::BatchShape shape_of(u64 graphs, const encoding::FlatSizes& s)
{
    return {graphs, s.entities, s.args, s.targets, s.history};
}

DeviceResult run_device(cuda::DeviceEncoder& device, const cuda::ContextPtr& ctx, cudaStream_t stream,
                        const cuda::DeviceEncodeInput& in, const cuda::BatchShape& shape)
{
    device.reserve(shape, stream);
    const auto layout = device.output_layout(shape);
    cuda::DeviceBuffer block(ctx, layout.bytes, stream);
    cuda::check(cudaMemsetAsync(block.data(), 0, block.size(), stream), "clear the output");
    device.encode(in, cuda::output_of(layout, shape, block.data()), stream);
    return download(stream, layout, block);
}

// ------------------------------------------------------------------------------------------------ options

struct HistoryOptions
{
    const char* name;
    bool actions, order;
    u32 max_steps;
    bool targets;
    encoding::Layout layout;
    encoding::IndexType index;
};

constexpr HistoryOptions kOptionSets[] = {
    {"actions", true, false, 0, true, encoding::Layout::Graph, encoding::IndexType::I32},
    {"actions_order", true, true, 0, true, encoding::Layout::Graph, encoding::IndexType::I32},
    {"newest_two_relation_major_int64", true, true, 2, false, encoding::Layout::Relation, encoding::IndexType::I64},
    {"order_of_literal_steps", false, true, 0, true, encoding::Layout::Graph, encoding::IndexType::I32},
};

encoding::FlatOptions options_of(const HistoryOptions& o)
{
    encoding::FlatOptions options = test::encoder_options();
    options.history = true;
    options.history_actions = o.actions;
    options.history_order = o.order;
    if (o.max_steps)
        options.history_max_steps = o.max_steps;
    if (o.targets)
        options.targets.push_back(encoding::NodeKind::History);
    options.layout = o.layout;
    options.index = o.index;
    return options;
}

std::vector<Form> forms_of(const HistoryOptions& o)
{
    if (!o.actions)
        return {{true, false}};
    return {{true, true}, {false, true}, {true, false}};
}
}  // namespace

// ------------------------------------------------------------------------------------------------ the device batch

TEST(DeviceHistory, StepsWithActionsAndTheirOrderEqualTheHost)
{
    SKIP_WITHOUT_GPU();
    const auto ctx = device_context();
    cuda::Stream stream;
    for (const auto& table : tables())
    {
        const HistoryRows rows = make_rows(*table, 24, 5, 17);
        const DeviceRows device_rows(ctx, stream, rows);
        const u64 n = rows.size();
        for (const HistoryOptions& o : kOptionSets)
        {
            SCOPED_TRACE(o.name);
            const auto encoder = encoding::FlatEncoder::create(table, options_of(o));
            cuda::DeviceEncoder device(ctx, encoder);
            for (const Form& form : forms_of(o))
            {
                SCOPED_TRACE(testing::Message() << "literals " << form.literals << " actions " << form.actions);
                const Reference host = host_reference(*encoder, host_input(rows, 0, n, form));
                const auto in = device_rows.input(rows, 0, n, form);
                const DeviceResult exact = run_device(device, ctx, stream, in, shape_of(n, host.sizes));
                expect_sizes(host.sizes, exact.sizes);
                expect_same_arrays(*host.bundle, exact);
                // the worst case of the steps holds the batch
                const cuda::BatchShape worst = device.worst_case(n, rows.steps);
                EXPECT_GE(worst.entities, host.sizes.entities);
                EXPECT_GE(worst.args, host.sizes.args);
                EXPECT_GE(worst.targets, host.sizes.targets);
                EXPECT_GE(worst.history, host.sizes.history);
                const DeviceResult roomy = run_device(device, ctx, stream, in, worst);
                expect_sizes(host.sizes, roomy.sizes);
                // a row alone equals its graph of the batch
                const u64 g = n / 2;
                const Reference one = host_reference(*encoder, host_input(rows, g, g + 1, form));
                const DeviceResult alone = run_device(device, ctx, stream, device_rows.input(rows, g, g + 1, form),
                                                      shape_of(1, one.sizes));
                expect_same_arrays(*one.bundle, alone);
            }
        }
    }
}

// The options above run the history as declarations on the device (encoding::EncodingContext::for_device); with
// shared statics it runs by the built-in history cells.
TEST(DeviceHistory, TheBuiltInHistoryCellsWithSharedStaticsEqualTheHost)
{
    SKIP_WITHOUT_GPU();
    const auto ctx = device_context();
    cuda::Stream stream;
    for (const auto& table : tables())
    {
        const HistoryRows rows = make_rows(*table, 24, 5, 17);
        const DeviceRows device_rows(ctx, stream, rows);
        const u64 n = rows.size();
        for (const HistoryOptions& o : {kOptionSets[1], kOptionSets[2]})
        {
            SCOPED_TRACE(o.name);
            encoding::FlatOptions options = options_of(o);
            options.statics = encoding::Statics::Shared;
            const auto encoder = encoding::FlatEncoder::create(table, options);
            EXPECT_EQ(encoding::EncodingContext::for_device(encoder->context_ptr()), encoder->context_ptr());
            cuda::DeviceEncoder device(ctx, encoder);
            for (const Form& form : forms_of(o))
            {
                SCOPED_TRACE(testing::Message() << "literals " << form.literals << " actions " << form.actions);
                const Reference host = host_reference(*encoder, host_input(rows, 0, n, form));
                const DeviceResult exact =
                    run_device(device, ctx, stream, device_rows.input(rows, 0, n, form), shape_of(n, host.sizes));
                expect_sizes(host.sizes, exact.sizes);
                expect_same_arrays(*host.bundle, exact);
            }
        }
    }
}

/// Random preset options with history over the tables, philosophers (derived predicates), gripper and a numeric
/// domain without numeric relations: the device runs each history as declarations and gives the bytes of the host's
/// built-in history cells, for every nullary policy, with and without predicate virtual nodes, derived relations,
/// equality, action relations, goal relations and history targets.
TEST(DeviceHistory, RandomPresetOptionsDeclareTheHistoryWithTheBytesOfTheBuiltInCells)
{
    SKIP_WITHOUT_GPU();
    const auto ctx = device_context();
    cuda::Stream stream;
    std::vector<rl::TaskTablePtr> all = tables();
    all.push_back(rl::TaskTable::single(test::pddl_task("philosophers", "p03-phil4")));
    all.push_back(rl::TaskTable::single(test::pddl_task("gripper", "p01")));
    const auto counters = rl::TaskTable::single(test::pddl_task("counters", "p01"));
    std::vector<HistoryRows> rows;
    std::vector<std::unique_ptr<DeviceRows>> device_rows;
    for (usize t = 0; t <= all.size(); ++t)
    {
        rows.push_back(make_rows(t < all.size() ? *all[t] : *counters, 6, 4, 61 + t));
        device_rows.push_back(std::make_unique<DeviceRows>(ctx, stream, rows.back()));
    }
    const auto check = [&](const rl::TaskTablePtr& table, usize t, const encoding::FlatOptions& options)
    {
        const auto encoder = encoding::FlatEncoder::create(table, options);
        ASSERT_TRUE(encoding::EncodingContext::for_device(encoder->context_ptr())->declares_history());
        cuda::DeviceEncoder device(ctx, encoder);
        const HistoryRows& r = rows[t];
        const u64 n = r.size();
        const std::vector<Form> forms = options.history_actions ? std::vector<Form>{{true, true}, {false, true}}
                                                                : std::vector<Form>{{true, false}};
        for (const Form& form : forms)
        {
            SCOPED_TRACE(testing::Message() << "literals " << form.literals);
            const Reference host = host_reference(*encoder, host_input(r, 0, n, form));
            const auto in = device_rows[t]->input(r, 0, n, form);
            const DeviceResult exact = run_device(device, ctx, stream, in, shape_of(n, host.sizes));
            expect_sizes(host.sizes, exact.sizes);
            expect_same_arrays(*host.bundle, exact);
            const DeviceResult roomy = run_device(device, ctx, stream, in, device.worst_case(n, r.steps));
            expect_sizes(host.sizes, roomy.sizes);
        }
    };
    std::mt19937_64 rng(7919);
    constexpr encoding::Nullary k_nullary[] = {encoding::Nullary::Auxiliary, encoding::Nullary::Arity0,
                                               encoding::Nullary::Omit};
    constexpr encoding::DerivedRelations k_derived[] = {
        encoding::DerivedRelations::All, encoding::DerivedRelations::Domain, encoding::DerivedRelations::None};
    for (u32 round = 0; round < 48; ++round)
    {
        encoding::FlatOptions o;
        o.history = true;
        o.history_actions = rng() % 3 != 0;
        o.history_order = rng() % 2 == 0;
        if (rng() % 2)
            o.history_max_steps = 1 + static_cast<u32>(rng() % 3);
        if (rng() % 2)
            o.targets.push_back(encoding::NodeKind::History);
        if (rng() % 3 == 0)
        {
            o.goal_derivations = {encoding::GoalDerivation::Plain, encoding::GoalDerivation::Satisfied};
            o.targets.push_back(encoding::NodeKind::Goal);
            o.goal_node_in = encoding::GoalNodeIn::Plain;
        }
        else if (rng() % 2)
            o.goal_derivations = {};
        o.nullary = k_nullary[rng() % 3];
        o.predicate_virtual_nodes = rng() % 3 == 0;
        o.include_derived = k_derived[rng() % 3];
        o.equality = rng() % 2 == 0;
        o.include_actions = rng() % 4 == 0;
        o.include_static = rng() % 5 != 0;
        o.layout = rng() % 2 ? encoding::Layout::Graph : encoding::Layout::Relation;
        o.index = rng() % 2 ? encoding::IndexType::I32 : encoding::IndexType::I64;
        o.emit_counts = rng() % 10 < 7;
        if (o.targets.empty() && rng() % 3 == 0)
            o.entity_arrays = encoding::EntityArrays::Auto;
        const usize t = rng() % all.size();
        SCOPED_TRACE(testing::Message() << "round " << round << " table " << t);
        check(all[t], t, o);
    }
    // a numeric domain without its numeric relations declares its history too
    for (const bool actions : {false, true})
    {
        SCOPED_TRACE(testing::Message() << "counters, actions " << actions);
        encoding::FlatOptions o;
        o.include_numeric = false;
        o.history = true;
        o.history_actions = actions;
        o.history_order = actions;
        if (actions)
            o.targets.push_back(encoding::NodeKind::History);
        check(counters, all.size(), o);
    }
}

TEST(DeviceHistory, InvalidActionsAreInvalidInputAndTheCallRefusesActionsItCannotRead)
{
    SKIP_WITHOUT_GPU();
    const auto ctx = device_context();
    cuda::Stream stream;
    const auto table = tables().front();
    const HistoryRows good = make_rows(*table, 12, 3, 23);
    const auto encoder = encoding::FlatEncoder::create(table, options_of(kOptionSets[1]));
    cuda::DeviceEncoder device(ctx, encoder);
    const u64 n = good.size();
    // a valid step with an action of a schema with parameters, and a padding step
    u64 step = ~u64{0}, padding = ~u64{0};
    for (u64 g = 0; g < n; ++g)
        for (u32 j = 0; j < good.steps; ++j)
        {
            const u64 at = g * good.steps + j;
            if (j >= static_cast<u32>(good.count[g]))
                padding = std::min(padding, at);
            else if (good.schema[at] >= 0 && table->schema_arities()[static_cast<u32>(good.schema[at])] > 0)
                step = std::min(step, at);
        }
    ASSERT_NE(step, ~u64{0});
    ASSERT_NE(padding, ~u64{0});
    const u32 arity = table->schema_arities()[static_cast<u32>(good.schema[step])];
    struct Case
    {
        const char* what;
        std::function<void(HistoryRows&)> corrupt;
    };
    const std::vector<Case> cases = {
        {"schema past the table", [&](HistoryRows& r) { r.schema[step] = static_cast<i32>(table->num_schemas()); }},
        {"negative schema", [&](HistoryRows& r) { r.schema[step] = -2; }},
        {"object past the instance", [&](HistoryRows& r) { r.binding[step * r.width] = 10'000; }},
        {"negative object", [&](HistoryRows& r) { r.binding[step * r.width] = -1; }},
        {"binding past the arity",
         [&](HistoryRows& r)
         {
             if (arity < r.width)
                 r.binding[step * r.width + arity] = 0;
             else
                 r.schema[step] = -5;
         }},
        {"action on a padding step", [&](HistoryRows& r) { r.schema[padding] = 0; }},
    };
    const cuda::BatchShape shape = device.worst_case(n, good.steps);
    for (const Case& c : cases)
    {
        SCOPED_TRACE(c.what);
        HistoryRows bad = good;
        c.corrupt(bad);
        EXPECT_THROW((void)encoder->encode(host_input(bad, 0, n, {})), std::invalid_argument);
        const DeviceRows device_rows(ctx, stream, bad);
        const DeviceResult result = run_device(device, ctx, stream, device_rows.input(bad, 0, n, {}), shape);
        EXPECT_NE(result.sizes.overflow & encoding::k_overflow_input, 0u);
    }
    // arrays the call cannot read: bindings narrower than the table, no bindings, actions for a schema without them
    const DeviceRows device_rows(ctx, stream, good);
    const auto layout = device.output_layout(shape);
    cuda::DeviceBuffer block(ctx, layout.bytes, stream);
    const auto out = cuda::output_of(layout, shape, block.data());
    auto narrow = device_rows.input(good, 0, n, {});
    narrow.history.action_width = good.width - 1;
    EXPECT_THROW(device.encode(narrow, out, stream), std::invalid_argument);
    auto unbound = device_rows.input(good, 0, n, {});
    unbound.history.action_binding = nullptr;
    EXPECT_THROW(device.encode(unbound, out, stream), std::invalid_argument);
    const auto plain = encoding::FlatEncoder::create(table, options_of(kOptionSets[3]));
    cuda::DeviceEncoder plain_device(ctx, plain);
    const cuda::BatchShape plain_shape = plain_device.worst_case(n, good.steps);
    const auto plain_layout = plain_device.output_layout(plain_shape);
    cuda::DeviceBuffer plain_block(ctx, plain_layout.bytes, stream);
    EXPECT_THROW(plain_device.encode(device_rows.input(good, 0, n, {}),
                                     cuda::output_of(plain_layout, plain_shape, plain_block.data()), stream),
                 std::invalid_argument);
    cuda::check(cudaStreamSynchronize(stream), "wait");
}

// ------------------------------------------------------------------------------------------------ the device ring

TEST(DeviceRowStream, RefusesSubgoalLayersAndHistoryStepsItHasNoRoomFor)
{
    SKIP_WITHOUT_GPU();
    const auto ctx = device_context();
    const auto table = tables().front();
    auto layered = test::encoder_options();
    layered.max_goal_level = 1;
    EXPECT_THROW(cuda::DeviceRowStream(ctx, encoding::FlatEncoder::create(table, layered), 8), std::invalid_argument);
    const auto plain = encoding::FlatEncoder::create(table, test::encoder_options());
    EXPECT_THROW(cuda::DeviceRowStream(ctx, plain, 8, nullptr, false, false, false, 0, {3}), std::invalid_argument);
    const auto literals = encoding::FlatEncoder::create(table, options_of(kOptionSets[3]));
    EXPECT_NO_THROW(cuda::DeviceRowStream(ctx, literals, 8));
    EXPECT_NO_THROW(cuda::DeviceRowStream(ctx, literals, 8, nullptr, false, false, false, 0, {3}));
    // steps of actions alone need actions; derived masks need literal masks
    EXPECT_THROW(cuda::DeviceRowStream(ctx, literals, 8, nullptr, false, false, false, 0, {3, false}),
                 std::invalid_argument);
    const auto actions = encoding::FlatEncoder::create(table, options_of(kOptionSets[1]));
    EXPECT_NO_THROW(cuda::DeviceRowStream(ctx, actions, 8, nullptr, false, false, false, 0, {3, false}));
    EXPECT_THROW(cuda::DeviceRowStream(ctx, actions, 8, nullptr, false, false, false, 0, {3, false, true}),
                 std::invalid_argument);
}

TEST(DeviceRowStream, HistoryStepsEqualTheHostAcrossWrapsAndReplays)
{
    SKIP_WITHOUT_GPU();
    const auto ctx = device_context();
    cuda::Stream stream;
    for (const auto& table : tables())
    {
        // rows with three steps for a ring of four: the fourth is padding
        const HistoryRows rows = make_rows(*table, 18, 3, 29);
        const HistoryRows wide = padded(rows, 4);
        const DeviceRows narrow_rows(ctx, stream, rows), wide_rows(ctx, stream, wide);
        const u64 n = rows.size(), a = n / 3, b = 2 * n / 3;
        for (const HistoryOptions& o : {kOptionSets[1], kOptionSets[2], kOptionSets[3]})
            for (const Form& form : forms_of(o))
            {
                SCOPED_TRACE(testing::Message() << o.name << " literals " << form.literals << " actions "
                                                << form.actions);
                const auto encoder = encoding::FlatEncoder::create(table, options_of(o));
                // rows [a, b) are appended without history: they have none
                const HistoryRows expected = without_steps(wide, a, b);
                const Reference host = host_reference(*encoder, host_input(expected, 0, n, form));
                const cuda::BatchShape shape = shape_of(n + 3, host.sizes);
                const auto layout = cuda::output_layout(shape, o.index, encoder->schema().num_relations(),
                                                        cuda::output_arrays(encoder->schema()));
                cuda::DeviceBuffer block(ctx, layout.bytes, stream);
                const auto out = cuda::output_of(layout, shape, block.data());
                cuda::DeviceRowStream ring(ctx, encoder, n + 3, stream, false, false, false, 0,
                                            {4, form.literals, false});
                const auto append = [&]
                {
                    ring.append(narrow_rows.input(rows, 0, a, form));
                    ring.append(narrow_rows.input(rows, a, b, form, false));
                    ring.append(wide_rows.input(wide, b, n, form));
                };
                for (int pass = 0; pass < 3; ++pass)
                {
                    // the head moves by n rows a pass: the rows wrap around the end of the ring
                    append();
                    ring.flush(out);
                    const DeviceResult result = download(stream, layout, block);
                    expect_sizes(host.sizes, result.sizes);
                    expect_same_arrays(*host.bundle, result);
                }
                // more steps than the ring holds
                const HistoryRows five = padded(rows, 5);
                const DeviceRows five_rows(ctx, stream, five);
                EXPECT_THROW(ring.append(five_rows.input(five, 0, a, form)), std::invalid_argument);
            }
    }
}

TEST(DeviceRowStream, ACapturedAppendAndFlushOfHistoryStepsReadsTheRowsOfEachReplay)
{
    SKIP_WITHOUT_GPU();
    const auto ctx = device_context();
    cuda::Stream stream;
    const auto table = tables().front();
    const HistoryOptions& o = kOptionSets[1];
    const auto encoder = encoding::FlatEncoder::create(table, options_of(o));
    const HistoryRows first = make_rows(*table, 16, 4, 31), second = make_rows(*table, 16, 4, 37);
    const u64 n = first.size();
    DeviceRows device_rows(ctx, stream, first);
    const Reference one = host_reference(*encoder, host_input(first, 0, n, {}));
    const Reference two = host_reference(*encoder, host_input(second, 0, n, {}));
    cuda::DeviceEncoder device(ctx, encoder);
    // a flush writes up to the ring's capacity of graphs
    const cuda::BatchShape shape = device.worst_case(n + 5, 4);
    const auto layout = device.output_layout(shape);
    cuda::DeviceBuffer block(ctx, layout.bytes, stream);
    auto out = cuda::output_of(layout, shape, block.data());
    out.zero_unused = true;
    cuda::DeviceRowStream ring(ctx, encoder, n + 5, stream, false, false, false, 0, {4});
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t executable = nullptr;
    cuda::check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "begin capture");
    ring.append(device_rows.input(first, 0, n / 2, {}));
    ring.append(device_rows.input(first, n / 2, n, {}));
    ring.flush(out);
    cuda::check(cudaStreamEndCapture(stream, &graph), "end capture");
    cuda::check(cudaGraphInstantiate(&executable, graph, 0), "instantiate");
    for (int pass = 0; pass < 3; ++pass)
    {
        cuda::check(cudaGraphLaunch(executable, stream), "replay");
        const DeviceResult result = download(stream, layout, block);
        expect_sizes(one.sizes, result.sizes);
        expect_same_arrays(*one.bundle, result);
    }
    // new rows in the same buffers: the next replay encodes them
    device_rows.refill(stream, second);
    cuda::check(cudaGraphLaunch(executable, stream), "replay");
    const DeviceResult result = download(stream, layout, block);
    expect_sizes(two.sizes, result.sizes);
    expect_same_arrays(*two.bundle, result);
    cuda::check(cudaGraphExecDestroy(executable), "destroy executable");
    cuda::check(cudaGraphDestroy(graph), "destroy graph");
}

/// A device encoder whose context declares the history follows its table as it grows: the refresh uploads the declared
/// context of the grown table, which encodes the new instance's rows as the host does, and a graph captured before the
/// refresh replays with the old generation.
TEST(DeviceHistory, ARefreshDeclaresTheHistoryOfTheGrownTableAndAnOldReplayKeepsItsGeneration)
{
    SKIP_WITHOUT_GPU();
    const auto ctx = device_context();
    cuda::Stream stream;
    const TaskPtr smedium = test::pddl_task("blocks", "smedium"), eight = test::pddl_task("blocks", "probBLOCKS-8-0");
    const auto small = rl::TaskTable::create({smedium});
    const auto grown = rl::TaskTable::create({smedium, eight});
    const HistoryOptions& o = kOptionSets[1];
    const auto before = encoding::FlatEncoder::create(small, options_of(o));
    const auto after = encoding::FlatEncoder::create(grown, options_of(o));
    const auto declared = encoding::EncodingContext::for_device(after->context_ptr());
    ASSERT_TRUE(declared->declares_history());
    ASSERT_TRUE(encoding::EncodingContext::for_device(before->context_ptr())->declares_history());
    cuda::DeviceEncoder device(ctx, before);
    const Form form{};

    // an encode of the small table's rows, captured before the refresh
    const HistoryRows old_rows = make_rows(*small, 12, 4, 71);
    const DeviceRows old_device_rows(ctx, stream, old_rows);
    const u64 n = old_rows.size();
    const Reference old_host = host_reference(*before, host_input(old_rows, 0, n, form));
    const cuda::BatchShape shape = shape_of(n, old_host.sizes);
    const cuda::OutputLayout layout = device.output_layout(shape);
    cuda::DeviceBuffer block(ctx, layout.bytes, stream);
    const cuda::DeviceOutput out = cuda::output_of(layout, shape, block.data());
    const cuda::EncodingAcquisition old_context = device.context().acquire(stream);
    const u64 bytes = device.scratch_bytes(old_context, shape);
    cuda::DeviceBuffer scratch(ctx, std::max<u64>(bytes, 256), stream);
    const auto in = old_device_rows.input(old_rows, 0, n, form);
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t executable = nullptr;
    cuda::check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "begin capture");
    device.encode(old_context, stream, scratch.data(), scratch.size(), shape, in, out);
    cuda::check(cudaStreamEndCapture(stream, &graph), "end capture");
    cuda::check(cudaGraphInstantiate(&executable, graph, 0), "instantiate");

    EXPECT_TRUE(device.refresh(after, stream));
    EXPECT_EQ(device.context().generation(), 2u);
    EXPECT_EQ(device.context().num_instances(), 2u);
    const rl::ArrayBundle& arrays = declared->arrays();
    EXPECT_TRUE(device.context().download(stream) ==
                std::vector<std::byte>(arrays.block(), arrays.block() + arrays.bytes()));
    // the old graph replays with its generation
    cuda::check(cudaMemsetAsync(block.data(), 0, block.size(), stream), "clear the output");
    cuda::check(cudaGraphLaunch(executable, stream), "replay");
    const DeviceResult replayed = download(stream, layout, block);
    expect_sizes(old_host.sizes, replayed.sizes);
    expect_same_arrays(*old_host.bundle, replayed);
    cuda::check(cudaGraphExecDestroy(executable), "destroy executable");
    cuda::check(cudaGraphDestroy(graph), "destroy graph");

    // the rows of both instances with the new generation
    const HistoryRows rows = make_rows(*grown, 8, 4, 73);
    const DeviceRows device_rows(ctx, stream, rows);
    const u64 m = rows.size();
    for (const Form& f : forms_of(o))
    {
        SCOPED_TRACE(testing::Message() << "literals " << f.literals << " actions " << f.actions);
        const Reference host = host_reference(*after, host_input(rows, 0, m, f));
        const DeviceResult result =
            run_device(device, ctx, stream, device_rows.input(rows, 0, m, f), shape_of(m, host.sizes));
        expect_sizes(host.sizes, result.sizes);
        expect_same_arrays(*host.bundle, result);
    }
}

// ------------------------------------------------------------------------------------------------ device collation

TEST(DeviceCollate, HistorySlicesEqualOneEncodeEagerAndCaptured)
{
    SKIP_WITHOUT_GPU();
    const auto ctx = device_context();
    cuda::Stream stream;
    for (const auto& table : tables())
    {
        const HistoryRows rows = make_rows(*table, 17, 4, 41);
        const DeviceRows device_rows(ctx, stream, rows);
        const u64 n = rows.size();
        for (const HistoryOptions& o : kOptionSets)
        {
            SCOPED_TRACE(o.name);
            const auto encoder = encoding::FlatEncoder::create(table, options_of(o));
            const Form form{true, o.actions};
            cuda::DeviceEncoder device(ctx, encoder);
            const Reference host = host_reference(*encoder, host_input(rows, 0, n, form));
            std::vector<cuda::DeviceBuffer> blocks;
            std::vector<cuda::DeviceCollationBatch> inputs;
            u64 start = 0;
            for (const u64 size : {u64{3}, u64{0}, n / 2, n - 3 - n / 2})
            {
                const cuda::BatchShape shape = device.worst_case(size, rows.steps);
                device.reserve(shape, stream);
                const auto part = device.output_layout(shape);
                blocks.emplace_back(ctx, part.bytes, stream);
                const auto out = cuda::output_of(part, shape, blocks.back().data());
                device.encode(device_rows.input(rows, start, start + size, form), out, stream);
                inputs.push_back(cuda::collation_batch(*encoder, out.arrays, out.sizes, size));
                start += size;
            }
            ASSERT_EQ(start, n);
            const cuda::DeviceCollator collator(ctx, inputs, stream);
            cuda::DeviceBuffer scratch(ctx, collator.scratch_bytes(), stream);
            // exact capacities, and room past them with the tails zeroed
            const cuda::BatchShape exact = shape_of(n, host.sizes);
            const cuda::BatchShape roomy{n + 2, host.sizes.entities + 5, host.sizes.args + 7, host.sizes.targets + 3,
                                         host.sizes.history + 4};
            for (const cuda::BatchShape& shape : {exact, roomy})
            {
                const auto layout = device.output_layout(shape);
                cuda::DeviceBuffer block(ctx, layout.bytes, stream);
                cuda::check(cudaMemsetAsync(block.data(), 0xff, block.size(), stream), "fill the output");
                auto out = cuda::output_of(layout, shape, block.data());
                out.zero_unused = true;
                collator.encode(scratch.data(), scratch.size(), out);
                const DeviceResult result = download(stream, layout, block);
                expect_sizes(host.sizes, result.sizes);
                expect_same_arrays(*host.bundle, result);
                const u64 w = o.index == encoding::IndexType::I64 ? 8 : 4;
                for (u64 b = (n + 1) * w; b < (shape.graphs + 1) * w; ++b)
                    EXPECT_EQ(result.block[layout.history_offsets + b], std::byte{0});
                for (u64 b = host.sizes.history * w; b < shape.history * w; ++b)
                    EXPECT_EQ(result.block[layout.history_entity + b], std::byte{0});
            }
            // captured and replayed
            const auto layout = device.output_layout(exact);
            cuda::DeviceBuffer block(ctx, layout.bytes, stream);
            cuda::check(cudaMemsetAsync(block.data(), 0, block.size(), stream), "clear the output");
            const auto out = cuda::output_of(layout, exact, block.data());
            cudaGraph_t graph = nullptr;
            cudaGraphExec_t executable = nullptr;
            cuda::check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "begin capture");
            collator.encode(scratch.data(), scratch.size(), out);
            cuda::check(cudaStreamEndCapture(stream, &graph), "end capture");
            cuda::check(cudaGraphInstantiate(&executable, graph, 0), "instantiate");
            for (int pass = 0; pass < 2; ++pass)
                cuda::check(cudaGraphLaunch(executable, stream), "replay");
            expect_same_arrays(*host.bundle, download(stream, layout, block));
            cuda::check(cudaGraphExecDestroy(executable), "destroy executable");
            cuda::check(cudaGraphDestroy(graph), "destroy graph");
            // too little room for the steps is a capacity overflow
            if (host.sizes.history)
            {
                cuda::BatchShape short_history = exact;
                short_history.history -= 1;
                const auto short_layout = device.output_layout(short_history);
                cuda::DeviceBuffer short_block(ctx, short_layout.bytes, stream);
                collator.encode(scratch.data(), scratch.size(),
                                cuda::output_of(short_layout, short_history, short_block.data()));
                EXPECT_NE(download(stream, short_layout, short_block).sizes.overflow & encoding::k_overflow_capacity,
                          0u);
            }
            // a batch that claims history arrays its schema has not
            auto mixed = inputs;
            mixed.back().history = false;
            EXPECT_THROW((void)cuda::DeviceCollator(ctx, mixed, stream), std::invalid_argument);
        }
    }
}
