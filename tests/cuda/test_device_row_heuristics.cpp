// Device tests of the heuristics of state rows (cuda/row_heuristics.hpp; GPU 0: CUDA_VISIBLE_DEVICES=0; they skip
// without a device). The reference is rl::RowHeuristic on the host, whose values its own tests compare with
// heuristics::make_heuristic; here the values and status of the device equal the host's bit for bit:
//   - every kind, over tables of instances of very different size (axioms, conditional effects, real and zero action
//     costs, numeric tasks) and over goals of every kind, with padding and invalid rows and rows outside the grounding
//     between valid ones, for 0, 1 and more rows than resident blocks;
//   - every variant, group size and scratch place (RowHeuristics::Force);
//   - goals given as masks: per row and one for all, unreachable, negative and empty ones;
//   - whatever the scratch holds and however large it is; an instance beyond max_scratch_bytes is refused;
//   - no call waits, a captured graph reads the new contents of its buffers, and threads with groundings of different
//     size call at once;
//   - the perfect heuristic over host and device state spaces gives the values of the spaces, without waits after its
//     upload, in captured graphs too.

#include "../cpp/rl/row_goal_cases.hpp"
#include "../cpp/support/distance_rows.hpp"
#include "../cpp/support/suite.hpp"
#include "mymyr/core/random.hpp"
#include "mymyr/cuda/row_heuristics.hpp"
#include "mymyr/cuda/runtime.hpp"
#include "mymyr/cuda/waits.hpp"
#include "mymyr/heuristics/grounded.hpp"
#include "mymyr/rl/row_heuristic.hpp"
#include "mymyr/rl/task_suite.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

using namespace mymyr;
namespace H = mymyr::heuristics;

namespace
{
#define SKIP_WITHOUT_GPU()                                                                                              \
    do                                                                                                                 \
    {                                                                                                                  \
        if (cuda::device_count() == 0)                                                                                 \
            GTEST_SKIP() << "no CUDA device";                                                                          \
    } while (0)

constexpr H::Kind k_kinds[] = {H::Kind::Max, H::Kind::Add, H::Kind::FF,
                               H::Kind::SetAdditive, H::Kind::H2, H::Kind::LmCut};

cuda::ContextPtr context()
{
    static const cuda::ContextPtr ctx = []
    {
        cuda::ContextOptions o;
        o.max_bytes = u64{3} << 30;  // the GPU is shared
        return cuda::DeviceContext::create(0, o);
    }();
    return ctx;
}

TaskPtr load(const std::string& name)
{
    TaskOptions o;
    o.atoms = TaskOptions::Atoms::Dense;
    return Task::from_text_file(test::task_path(name), o);
}

TaskPtr numeric(const std::string& name)
{
    return Task::from_text_file(std::string(MYMYR_SOURCE_DIR) + "/tests/data/numeric_tasks/" + name + ".txt");
}

/// Instances of very different size: axioms, conditional effects, real and zero costs, numeric tasks, and groundings
/// that take a warp, a block, the frontier and global scratch.
std::vector<TaskPtr> mixed_tasks()
{
    std::vector<TaskPtr> tasks;
    for (const char* name : {"gripper__prob05", "driverlog__p03", "philosophers__p03-phil4", "miconic-simpleadl__s10-2",
                             "openstacks-opt08-adl__p03", "transport-opt08-strips__p23", "sokoban-opt08-strips__p14",
                             "parcprinter-opt11-strips__p03", "freecell__p02", "snake-opt18-strips__p05",
                             "logistics00__probLOGISTICS-6-1", "folding-opt23-adl__p01"})
        tasks.push_back(load(name));
    tasks.push_back(numeric("cs-delivery"));
    tasks.push_back(numeric("cs-counters"));
    tasks.push_back(load("gripper__prob05"));  // a table may repeat a task
    return tasks;
}

/// The small groundings, for h² and the many forced launches.
std::vector<TaskPtr> small_tasks()
{
    std::vector<TaskPtr> tasks;
    for (const char* name : {"gripper__prob05", "driverlog__p03", "philosophers__p03-phil4",
                             "openstacks-opt08-adl__p03", "parcprinter-opt11-strips__p03", "sokoban-opt08-strips__p14",
                             "logistics00__probLOGISTICS-6-1"})
        tasks.push_back(load(name));
    tasks.push_back(numeric("cs-delivery"));
    return tasks;
}

/// Rows of a batch in host memory.
struct Batch
{
    std::vector<u64> words;
    std::vector<i32> ids;
    u32 W = 0, stride = 0, numeric_words = 0;
    [[nodiscard]] u64 size() const { return ids.size(); }
    [[nodiscard]] rl::StateBatchView view() const { return {words.data(), size(), W, stride, numeric_words}; }
};

/// Rows of random walks over the instances of a suite, in random order. With `spoiled`, some rows are padding or
/// invalid, and some set an atom that the initial state cannot reach, where their instance has one.
Batch rows_of(const rl::TaskSuite& suite, u64 count, bool spoiled = true, u64 seed = 5)
{
    const u32 I = suite.size(), W = suite.words(), NN = suite.numeric_words();
    std::vector<std::vector<std::vector<u64>>> states(I);
    std::vector<i64> outside(I, -1);
    for (u32 g = 0; g < I; ++g)
    {
        const Task& t = *suite.task(g);
        test::goals::walk(t, g + 1, 20,
                          [&](StateView s)
                          {
                              std::vector<u64> row(W + NN, 0);
                              std::copy_n(s.w, s.nw, row.begin());
                              std::copy_n(s.num, s.nnum, row.begin() + W);
                              states[g].push_back(std::move(row));
                          });
        const auto R = H::shared_grounding(suite.task(g), {});
        for (u32 slot = 0; slot < t.atoms().fluent_slots() && outside[g] < 0; ++slot)
            if (R->fluent_props(t.atoms().canonical(AtomKind::Fluent, slot)).first == H::RelaxedTask::k_none)
                outside[g] = slot;
    }
    Batch b{{}, {}, W, W + NN, NN};
    SplitMix64 rng(seed);
    for (u64 i = 0; i < count; ++i)
    {
        const u32 g = static_cast<u32>(rng.bounded(I));
        std::vector<u64> row = states[g][rng.bounded(states[g].size())];
        i32 id = static_cast<i32>(g);
        const u32 slots = suite.task(g)->atoms().fluent_slots();
        if (spoiled && i % 11 == 3)
            id = i % 33 == 3 ? -1 : i % 33 == 14 ? static_cast<i32>(I) : -7;
        else if (spoiled && i % 13 == 4 && slots % 64)
            row[slots / 64] |= u64{1} << (slots % 64);
        else if (spoiled && i % 17 == 5 && outside[g] >= 0)
            row[static_cast<u64>(outside[g]) / 64] |= u64{1} << (outside[g] % 64);
        b.words.insert(b.words.end(), row.begin(), row.end());
        b.ids.push_back(id);
    }
    return b;
}

struct Masks
{
    std::vector<u64> pos, neg;
    u64 rows = 0;
    u32 words = 0;
    [[nodiscard]] rl::RowGoalMasks host() const
    {
        return {{pos.data(), rows, words, words, 0}, {neg.data(), rows, words, words, 0}};
    }
};

struct Values
{
    std::vector<u32> value;  // the bits
    std::vector<u8> status;
    friend bool operator==(const Values&, const Values&) = default;
};

Values on_host(const rl::RowHeuristic& h, const Batch& b, const Masks* goals = nullptr)
{
    std::vector<f32> value(b.size(), 7.f);
    Values v{{}, std::vector<u8>(b.size(), 99)};
    const std::optional<rl::RowGoalMasks> m = goals ? std::optional(goals->host()) : std::nullopt;
    h.evaluate(b.view(), b.ids.data(), m ? &*m : nullptr, value.data(), v.status.data(), rl::Invalid::Mark);
    for (const f32 x : value)
        v.value.push_back(std::bit_cast<u32>(x));
    return v;
}

template<class T>
cuda::DeviceBuffer upload(const std::vector<T>& v)
{
    const cudaStream_t s = context()->stream();
    cuda::DeviceBuffer d(context(), std::max<u64>(v.size(), 1) * sizeof(T), s);
    if (!v.empty())
        cuda::check(cudaMemcpyAsync(d.data(), v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice, s), "H2D");
    cuda::check(cudaStreamSynchronize(s), "sync");
    return d;
}

template<class T>
void download(const cuda::DeviceBuffer& d, std::vector<T>& out, cudaStream_t s)
{
    if (!out.empty())
        cuda::check(cudaMemcpyAsync(out.data(), d.data(), out.size() * sizeof(T), cudaMemcpyDeviceToHost, s), "D2H");
    cuda::check(cudaStreamSynchronize(s), "sync");
}

/// The device copy of a batch, its outputs and a scratch of `scratch_bytes` bytes, every byte of it `fill`.
struct Device
{
    Device(const cuda::RowHeuristics& h, const Batch& b, const Masks* m = nullptr, u64 scratch_bytes = ~u64{0},
           int fill = 0xFF, cudaStream_t on = nullptr)
        : s(on ? on : context()->stream()), rows(b.size()), states(upload(b.words)), ids(upload(b.ids))
    {
        batch = {static_cast<const u64*>(states.data()), rows, b.W, b.stride, static_cast<const i32*>(ids.data())};
        if (m)
        {
            pos = upload(m->pos);
            neg = upload(m->neg);
            masks = {static_cast<const u64*>(pos.data()), static_cast<const u64*>(neg.data()), m->rows, m->words};
            given = true;
        }
        bytes = scratch_bytes == ~u64{0} ? h.scratch_bytes(rows, given) : scratch_bytes;
        scratch = cuda::DeviceBuffer(context(), std::max<u64>(bytes, 16), s);
        value = cuda::DeviceBuffer(context(), std::max<u64>(rows, 1) * sizeof(f32), s);
        status = cuda::DeviceBuffer(context(), std::max<u64>(rows, 1), s);
        cuda::check(cudaMemsetAsync(scratch.data(), fill, std::max<u64>(bytes, 16), s), "memset");
    }
    void run(const cuda::RowHeuristics& h, cudaStream_t on = nullptr) const
    {
        h.run(batch, given ? &masks : nullptr, static_cast<f32*>(value.data()), static_cast<u8*>(status.data()),
              scratch.data(), bytes, on ? on : s);
    }
    [[nodiscard]] Values values() const
    {
        Values v{std::vector<u32>(rows), std::vector<u8>(rows)};
        download(value, v.value, s);
        download(status, v.status, s);
        return v;
    }

    cudaStream_t s;
    u64 rows;
    cuda::DeviceBuffer states, ids, pos, neg, scratch, value, status;
    cuda::RowGoals::Batch batch;
    cuda::RowGoals::Masks masks;
    u64 bytes = 0;
    bool given = false;
};

void expect_equal(const Values& got, const Values& want, const Batch& b)
{
    ASSERT_EQ(got.value.size(), want.value.size());
    for (u64 i = 0; i < want.value.size(); ++i)
        ASSERT_TRUE(got.value[i] == want.value[i] && got.status[i] == want.status[i])
            << "row " << i << " of instance " << b.ids[i] << ": device " << std::bit_cast<f32>(got.value[i])
            << " status " << int{got.status[i]} << ", host " << std::bit_cast<f32>(want.value[i]) << " status "
            << int{want.status[i]};
}

std::shared_ptr<const rl::RowHeuristic> make(const rl::TaskSuitePtr& suite, H::Kind kind,
                                             u64 max_scratch_bytes = u64{512} << 20)
{
    rl::RowHeuristicOptions o;
    o.kind = kind;
    o.max_scratch_bytes = max_scratch_bytes;
    return rl::RowHeuristic::create(suite, o, std::make_shared<ThreadPool>(8));
}

void compare(const cuda::RowHeuristics& d, const rl::RowHeuristic& h, const Batch& b, const Masks* goals = nullptr)
{
    const Device on(d, b, goals);
    on.run(d);
    expect_equal(on.values(), on_host(h, b, goals), b);
}
}  // namespace

TEST(DeviceRowHeuristics, EveryKindEqualsTheHostOverInstancesOfDifferentSize)
{
    SKIP_WITHOUT_GPU();
    const rl::TaskSuitePtr large = rl::TaskSuite::group(mixed_tasks()), small = rl::TaskSuite::group(small_tasks());
    for (const H::Kind kind : k_kinds)
    {
        SCOPED_TRACE(H::to_string(kind));
        const rl::TaskSuitePtr& suite = kind == H::Kind::H2 ? small : large;
        const auto h = make(suite, kind);
        const cuda::RowHeuristics d(context(), h);
        EXPECT_GT(d.launch_classes(), 1u);
        EXPECT_GT(d.device_bytes(), 0u);
        // more rows than resident blocks, one row, none
        for (const u64 rows : {u64{kind == H::Kind::H2 ? 1500u : 5000u}, u64{1}, u64{0}})
        {
            const Batch b = rows_of(*suite, rows);
            compare(d, *h, b);
        }
    }
}

TEST(DeviceRowHeuristics, TheStatusBitsAllOccur)
{
    SKIP_WITHOUT_GPU();
    const rl::TaskSuitePtr suite = rl::TaskSuite::group(mixed_tasks());
    const Batch b = rows_of(*suite, 3000);
    const Values v = on_host(*make(suite, H::Kind::Max), b);
    for (const u8 bit : {u8{0}, u8{rl::k_row_task_id}, u8{rl::k_row_slots}, u8{rl::k_row_outside}})
        EXPECT_NE(std::ranges::find(v.status, bit), v.status.end()) << int{bit};
}

TEST(DeviceRowHeuristics, GoalsOfEveryKind)
{
    SKIP_WITHOUT_GPU();
    const test::goals::Rows cases;
    const rl::StateBatchView view = cases.view();
    const Batch b{cases.words, cases.ids, view.words, static_cast<u32>(view.stride), view.numeric_words};
    for (const H::Kind kind : k_kinds)
    {
        SCOPED_TRACE(H::to_string(kind));
        const auto h = make(cases.suite, kind);
        compare(cuda::RowHeuristics(context(), h), *h, b);
    }
}

TEST(DeviceRowHeuristics, EveryVariantGroupAndScratchPlace)
{
    SKIP_WITHOUT_GPU();
    const rl::TaskSuitePtr suite = rl::TaskSuite::group(mixed_tasks());
    const Batch b = rows_of(*suite, 800);
    Masks goals;  // the instances' own goals
    goals.rows = b.size();
    goals.words = b.W;
    for (const i32 id : b.ids)
    {
        const u32 g = id >= 0 && static_cast<u32>(id) < suite->size() ? static_cast<u32>(id) : 0;
        for (auto [out, from] : {std::pair{&goals.pos, &suite->instance(g).goal_pos},
                                 std::pair{&goals.neg, &suite->instance(g).goal_neg}})
        {
            out->insert(out->end(), from->begin(), from->end());
            out->resize(out->size() + b.W - from->size(), 0);
        }
    }
    for (const H::Kind kind : {H::Kind::Max, H::Kind::Add, H::Kind::FF, H::Kind::SetAdditive})
    {
        SCOPED_TRACE(H::to_string(kind));
        const auto h = make(suite, kind);
        const Values want = on_host(*h, b), given = on_host(*h, b, &goals);
        using V = cuda::HeuristicVariant;
        for (const cuda::RowHeuristics::Force force :
             {cuda::RowHeuristics::Force{V::Sweep, false, false}, {V::Sweep, true, false}, {V::Sweep, true, true},
              {V::Frontier, true, false}, {V::Frontier, true, true}})
        {
            SCOPED_TRACE(std::string(cuda::to_string(force.variant)) + (force.block ? " block" : " warp") +
                         (force.global ? " global" : " shared"));
            const cuda::RowHeuristics d(context(), h, force);
            const Device plain(d, b), masked(d, b, &goals);
            plain.run(d);
            masked.run(d);
            expect_equal(plain.values(), want, b);
            expect_equal(masked.values(), given, b);
        }
    }
}

TEST(DeviceRowHeuristics, GoalsGivenAsMasks)
{
    SKIP_WITHOUT_GPU();
    const rl::TaskSuitePtr suite = rl::TaskSuite::group(small_tasks());
    const Batch b = rows_of(*suite, 1200);
    const u32 W = b.W;
    // random goals over the slots of the row's instance: atoms that are never reachable, negative literals that hold
    // or not, with and without a "false" proposition, and empty goals
    SplitMix64 rng(17);
    const auto random = [&](u64 rows, const auto& instance_of)
    {
        Masks m{std::vector<u64>(rows * W, 0), std::vector<u64>(rows * W, 0), rows, W};
        for (u64 i = 0; i < rows; ++i)
        {
            const u32 slots = instance_of(i);
            const u64 positives = rng.bounded(3), negatives = rng.bounded(3);
            for (u64 k = 0; k < positives + negatives && slots; ++k)
            {
                const u64 slot = rng.bounded(slots);
                auto& mask = k < positives ? m.pos : m.neg;
                mask[i * W + slot / 64] |= u64{1} << (slot % 64);
            }
        }
        return m;
    };
    const auto slots_of = [&](u64 i)
    {
        const i32 g = b.ids[i];
        return g >= 0 && static_cast<u32>(g) < suite->size() ? suite->task(g)->atoms().fluent_slots() : 0u;
    };
    const Masks per_row = random(b.size(), slots_of);
    u32 fewest = ~0u;
    for (u32 g = 0; g < suite->size(); ++g)
        fewest = std::min(fewest, suite->task(g)->atoms().fluent_slots());
    const Masks one = random(1, [&](u64) { return fewest; });
    const Masks empty{std::vector<u64>(W, 0), std::vector<u64>(W, 0), 1, W};
    for (const H::Kind kind : k_kinds)
    {
        SCOPED_TRACE(H::to_string(kind));
        const auto h = make(suite, kind);
        const cuda::RowHeuristics d(context(), h);
        for (const Masks* m : {&per_row, &one, &empty})
            compare(d, *h, b, m);
        // the values are of every sort
        const Values v = on_host(*h, b, &per_row);
        u32 dead = 0, outside = 0, finite = 0;
        for (u64 i = 0; i < b.size(); ++i)
        {
            const f32 x = std::bit_cast<f32>(v.value[i]);
            dead += std::isinf(x);
            finite += std::isfinite(x);
            outside += v.status[i] == rl::k_row_outside;
        }
        EXPECT_GT(dead, 0u);
        EXPECT_GT(outside, 0u);
        EXPECT_GT(finite, 100u);
    }
}

TEST(DeviceRowHeuristics, AnyScratchSizeAndContents)
{
    SKIP_WITHOUT_GPU();
    const rl::TaskSuitePtr suite = rl::TaskSuite::group(small_tasks());
    const Batch b = rows_of(*suite, 2000);
    for (const H::Kind kind : {H::Kind::FF, H::Kind::H2, H::Kind::LmCut})
    {
        SCOPED_TRACE(H::to_string(kind));
        const auto h = make(suite, kind);
        const cuda::RowHeuristics d(context(), h, {cuda::HeuristicVariant::Auto, false, true});
        const Values want = on_host(*h, b);
        const u64 planned = d.scratch_bytes(b.size(), false);
        EXPECT_EQ(cuda::row_heuristic_scratch(*h, 0, b.size(), false),
                  cuda::RowHeuristics(context(), h).scratch_bytes(b.size(), false));
        EXPECT_EQ(d.scratch_bytes(0, false), 0u);
        // the smallest scratch that runs: found from the refusal of a smaller one
        u64 least = 0, step = planned;
        while (step > 16)
        {
            const Device probe(d, b, nullptr, least + step / 2, 0);
            try
            {
                probe.run(d);
                step /= 2;
            }
            catch (const std::invalid_argument&)
            {
                least += step / 2;
                step -= step / 2;
            }
        }
        const u64 one_block = least + step;
        ASSERT_LE(one_block, planned);
        for (const u64 bytes : {one_block, planned, 4 * planned})
            for (const int fill : {0x00, 0xFF, 0x5A})
            {
                const Device on(d, b, nullptr, bytes, fill);
                on.run(d);
                expect_equal(on.values(), want, b);
            }
        // the scratch of a call is the next one's
        const Device on(d, b);
        on.run(d);
        on.run(d);
        expect_equal(on.values(), want, b);
        const Device small(d, b, nullptr, 64);
        EXPECT_THROW(small.run(d), std::invalid_argument);
    }
}

TEST(DeviceRowHeuristics, LmCutEqualsTheHostWithEveryCostAndAnyNumberOfLanes)
{
    SKIP_WITHOUT_GPU();
    const rl::TaskSuitePtr suite = rl::TaskSuite::group(mixed_tasks());
    const Batch b = rows_of(*suite, 1500);
    for (const H::Costs costs : {H::Costs::Unit, H::Costs::Real})
    {
        rl::RowHeuristicOptions o;
        o.kind = H::Kind::LmCut;
        o.costs = costs;
        const auto h = rl::RowHeuristic::create(suite, o, std::make_shared<ThreadPool>(8));
        compare(cuda::RowHeuristics(context(), h), *h, b);
    }
    // scratch for a few states alone, then for fewer than a warp of them
    const rl::TaskSuitePtr small = rl::TaskSuite::group(small_tasks());
    const Batch few = rows_of(*small, 300);
    u64 lane = 0;
    for (u32 g = 0; g < small->size(); ++g)
    {
        const auto R = H::shared_grounding(small->task(g), {});
        const u64 NP = u64{R->num_props()} + 2, O = R->num_ops(), GA = R->num_ground_actions();
        lane = std::max(lane, (7 * NP + 3 * O + 2 + GA + (GA + 31) / 32) * sizeof(u32));
    }
    for (const u64 states : {u64{40}, u64{5}, u64{1}})
    {
        const auto h = make(small, H::Kind::LmCut, states * lane);
        const cuda::RowHeuristics d(context(), h);
        compare(d, *h, few);
        EXPECT_LE(d.scratch_bytes(few.size(), false), states * lane + 4096 * d.launch_classes()) << states;
    }
    EXPECT_THROW((void) cuda::RowHeuristics(context(), make(small, H::Kind::LmCut, 64)), std::invalid_argument);
}

TEST(DeviceRowHeuristics, InstancesBeyondTheScratchLimitAreRefused)
{
    SKIP_WITHOUT_GPU();
    const rl::TaskSuitePtr suite = rl::TaskSuite::group(
        {load("gripper__prob05"), load("folding-opt23-adl__p01"), load("driverlog__p03")});
    const cuda::RowHeuristics::Force global{cuda::HeuristicVariant::Auto, false, true};
    // h² of folding needs a megabyte per row
    u64 need = 0;
    try
    {
        const cuda::RowHeuristics d(context(), make(suite, H::Kind::H2, 1024), global);
        FAIL() << "accepted a limit of 1 KB";
    }
    catch (const std::invalid_argument& e)
    {
        const std::string text = e.what();
        EXPECT_NE(text.find("max_scratch_bytes"), std::string::npos) << text;
        EXPECT_NE(text.find("instance "), std::string::npos) << text;
    }
    {
        const auto R = H::shared_grounding(suite->task(1), {});
        const u64 P = R->num_props();
        need = (4 * P * (P + 1) + 4 * P + 4 * u64{R->num_ops()} + 15) / 16 * 16;
    }
    EXPECT_THROW((void) cuda::RowHeuristics(context(), make(suite, H::Kind::H2, need - 1)), std::invalid_argument);
    const auto h = make(suite, H::Kind::H2, need);
    const cuda::RowHeuristics d(context(), h);
    const Batch b = rows_of(*suite, 64);
    compare(d, *h, b);
    EXPECT_LE(d.scratch_bytes(b.size(), false), need + 4096);
    // goals take more scratch: such a limit runs the instances' goals and refuses given ones
    const Masks empty{std::vector<u64>(b.W, 0), std::vector<u64>(b.W, 0), 1, b.W};
    const Device on(d, b, &empty, need + 4096);
    EXPECT_THROW(on.run(d), std::invalid_argument);
}

TEST(DeviceRowHeuristics, CallsDoNotWaitAndCaptureIntoGraphs)
{
    SKIP_WITHOUT_GPU();
    const rl::TaskSuitePtr suite = rl::TaskSuite::group(mixed_tasks());
    const auto h = make(suite, H::Kind::FF);
    const cuda::RowHeuristics d(context(), h);
    const Batch first = rows_of(*suite, 700), second = rows_of(*suite, 700, true, 99);
    const cudaStream_t s = context()->stream();
    const Device on(d, first);
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    {
        const cuda::SyncModeScope no_waits(cuda::SyncMode::Error);
        cuda::check(cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal), "cudaStreamBeginCapture");
        on.run(d);
        cuda::check(cudaStreamEndCapture(s, &graph), "cudaStreamEndCapture");
    }
    cuda::check(cudaGraphInstantiate(&exec, graph, 0), "cudaGraphInstantiate");
    for (const Batch* b : {&first, &second, &first})
    {
        cuda::check(cudaMemcpyAsync(on.states.data(), b->words.data(), b->words.size() * sizeof(u64),
                                    cudaMemcpyHostToDevice, s),
                    "H2D");
        cuda::check(cudaMemcpyAsync(on.ids.data(), b->ids.data(), b->ids.size() * sizeof(i32), cudaMemcpyHostToDevice,
                                    s),
                    "H2D");
        cuda::check(cudaGraphLaunch(exec, s), "cudaGraphLaunch");
        expect_equal(on.values(), on_host(*h, *b), *b);
    }
    (void) cudaGraphExecDestroy(exec);
    (void) cudaGraphDestroy(graph);
}

TEST(DeviceRowHeuristics, ThreadsWithGroundingsOfDifferentSizeCallAtOnce)
{
    SKIP_WITHOUT_GPU();
    // shared scratch of a few and of tens of kilobytes over the same kernels
    const rl::TaskSuitePtr suites[2] = {rl::TaskSuite::group({load("gripper__prob05"), load("driverlog__p03")}),
                                        rl::TaskSuite::group({load("sokoban-opt08-strips__p14"),
                                                              load("folding-opt23-adl__p01")})};
    std::string failures[2];
    std::vector<std::thread> threads;
    for (u32 t = 0; t < 2; ++t)
        threads.emplace_back(
            [&, t]
            {
                try
                {
                    // made first, destroyed last: the objects below have work on it
                    const std::unique_ptr<CUstream_st, decltype(&cudaStreamDestroy)> s(
                        []
                        {
                            cudaStream_t made = nullptr;
                            cuda::check(cudaStreamCreate(&made), "cudaStreamCreate");
                            return made;
                        }(),
                        &cudaStreamDestroy);
                    const auto h = make(suites[t], H::Kind::Add);
                    const cuda::RowHeuristics d(context(), h);
                    const Batch b = rows_of(*suites[t], 16, false);
                    const Device on(d, b, nullptr, ~u64{0}, 0, s.get());
                    for (u32 k = 0; k < 1000; ++k)
                        on.run(d);
                    if (!(on.values() == on_host(*h, b)))
                        failures[t] = "values differ";
                }
                catch (const std::exception& e)
                {
                    failures[t] = e.what();
                }
            });
    for (std::thread& t : threads)
        t.join();
    EXPECT_EQ(failures[0], "");
    EXPECT_EQ(failures[1], "");
}

TEST(DeviceRowHeuristics, PerfectValuesAreTheGoalDistancesOfHostAndDeviceSpaces)
{
    SKIP_WITHOUT_GPU();
    const test::distances::Rows r = test::distances::rows();
    std::vector<rl::DistanceSpacePtr> host, device;
    u32 on_device = 0;
    for (u32 g = 0; g < r.suite->size(); ++g)
    {
        host.push_back(rl::distance_space(r.spaces[g]));
        const TaskPtr& task = r.suite->task(g);
        if (!cuda::state_space_unsupported(*task).empty())
        {
            device.push_back(host.back());
            continue;
        }
        cuda::DeviceStateSpaceOptions o;
        o.space.remove_if_unsolvable = false;
        const cuda::DeviceStateSpaceResult made = cuda::state_space(context(), task, o);
        ASSERT_TRUE(made.space);
        ASSERT_EQ(made.space->num_states(), r.spaces[g]->num_states());
        device.push_back(cuda::distance_space(made.space));
        ++on_device;
    }
    EXPECT_GE(on_device, 2u);
    std::vector<i32> ids = r.ids;
    for (const auto& [costs, mode] : {std::pair{H::Costs::Auto, 0}, {H::Costs::Unit, 1}, {H::Costs::Real, 2}})
        for (const int source : {0, 1, 2})
        {
            SCOPED_TRACE("costs " + std::to_string(mode) + " source " + std::to_string(source));
            std::vector<rl::DistanceSpacePtr> spaces = source == 0 ? host : device;
            std::vector<datasets::StateSpacePtr> expected = r.spaces;
            if (source == 2)
            {
                spaces[1] = nullptr;
                expected[1] = nullptr;
            }
            const auto h = rl::RowHeuristic::perfect(r.suite, spaces, costs, nullptr);
            const cuda::RowHeuristics d(context(), h);
            EXPECT_EQ(d.launch_classes(), 1u);
            EXPECT_GT(d.device_bytes(), 0u);
            EXPECT_EQ(d.scratch_bytes(r.size(), false), 0u);
            const Batch b{r.words, r.ids, r.W, r.stride, r.NN};
            for (const u64 rows : {r.size(), u64{1}, u64{0}})
            {
                Batch head = b;
                head.ids.resize(rows);
                head.words.resize(rows * r.stride);
                const Device on(d, head, nullptr, 0);
                {
                    const cuda::SyncModeScope no_waits(cuda::SyncMode::Error);
                    on.run(d);
                }
                const Values got = on.values();
                for (u64 i = 0; i < rows; ++i)
                {
                    const auto [value, status] = r.expected(i, expected, mode);
                    ASSERT_EQ(got.value[i], value) << "row " << i << " of instance " << r.ids[i];
                    ASSERT_EQ(got.status[i], status) << "row " << i;
                }
            }
        }
    // a captured graph reads the rows of each replay
    const cuda::RowHeuristics d(context(), rl::RowHeuristic::perfect(r.suite, device, H::Costs::Auto, nullptr));
    const Batch b{r.words, r.ids, r.W, r.stride, r.NN};
    const Device on(d, b, nullptr, 0);
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    cudaStream_t s = context()->stream();
    cuda::check(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal), "begin capture");
    on.run(d);
    cuda::check(cudaStreamEndCapture(s, &graph), "end capture");
    cuda::check(cudaGraphInstantiate(&exec, graph, 0), "instantiate");
    cuda::check(cudaGraphLaunch(exec, s), "launch");
    const Values first = on.values();
    std::vector<i32> rotated(r.ids.begin() + 1, r.ids.end());
    rotated.push_back(r.ids.front());
    std::vector<u64> words(r.words.begin() + r.stride, r.words.end());
    words.insert(words.end(), r.words.begin(), r.words.begin() + r.stride);
    cuda::check(cudaMemcpy(on.states.data(), words.data(), words.size() * sizeof(u64), cudaMemcpyHostToDevice), "H2D");
    cuda::check(cudaMemcpy(on.ids.data(), rotated.data(), rotated.size() * sizeof(i32), cudaMemcpyHostToDevice), "H2D");
    cuda::check(cudaGraphLaunch(exec, s), "launch");
    const Values second = on.values();
    for (u64 i = 0; i < r.size(); ++i)
    {
        ASSERT_EQ(second.value[i], first.value[(i + 1) % r.size()]) << i;
        ASSERT_EQ(second.status[i], first.status[(i + 1) % r.size()]) << i;
    }
    cuda::check(cudaGraphExecDestroy(exec), "destroy");
    cuda::check(cudaGraphDestroy(graph), "destroy");
}

TEST(DeviceRowHeuristics, PerfectDoesNotReadPaddingWords)
{
    SKIP_WITHOUT_GPU();
    const test::distances::Rows clean = test::distances::rows();
    for (const u32 extra : {1u, 3u})
    {
        SCOPED_TRACE(extra);
        const test::distances::Rows r = clean.padded(extra);
        std::vector<rl::DistanceSpacePtr> spaces;
        for (const auto& s : r.spaces)
            spaces.push_back(rl::distance_space(s));
        const auto h = rl::RowHeuristic::perfect(r.suite, spaces, H::Costs::Auto, nullptr);
        const cuda::RowHeuristics d(context(), h);
        const Device on(d, {r.words, r.ids, r.W, r.stride, r.NN}, nullptr, 0);
        on.run(d);
        const Values got = on.values();
        u64 found = 0;
        for (u64 i = 0; i < r.size(); ++i)
        {
            const auto [value, status] = clean.expected(i, clean.spaces);
            ASSERT_EQ(got.value[i], value) << "row " << i << " of instance " << r.ids[i];
            ASSERT_EQ(got.status[i], status) << "row " << i;
            found += status == 0;
        }
        EXPECT_GE(found, r.size() - 300);  // every state of every space
    }
}

TEST(DeviceRowHeuristics, PerfectInstancesOfOneSpaceShareItsArrays)
{
    SKIP_WITHOUT_GPU();
    const TaskPtr task = test::distances::pddl_task("gripper", "p02.pddl");
    cuda::DeviceStateSpaceOptions o;
    o.space.remove_if_unsolvable = false;
    const cuda::DeviceStateSpaceResult made = cuda::state_space(context(), task, o);
    ASSERT_TRUE(made.space);
    const auto bytes = [&](u32 instances)
    {
        const std::vector<TaskPtr> tasks(instances, task);
        std::vector<rl::DistanceSpacePtr> spaces;
        for (u32 g = 0; g < instances; ++g)
            spaces.push_back(cuda::distance_space(made.space));  // a wrapper per instance
        const auto h = rl::RowHeuristic::perfect(rl::TaskSuite::group(tasks), spaces, H::Costs::Auto, nullptr);
        return cuda::RowHeuristics(context(), h).device_bytes();
    };
    const u64 rows = u64{made.space->num_states()} * made.space->row_words() * sizeof(u64);
    EXPECT_GT(bytes(1), rows);
    EXPECT_LT(bytes(8), bytes(1) + 7 * 128);  // each further instance adds its record, no copy of the arrays
}
