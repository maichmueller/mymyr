// Goals of state rows on the device (GPU 0: CUDA_VISIBLE_DEVICES=0; the tests skip without a device) against
// rl::row_goals, bit for bit:
//   - cuda::RowGoals over tables of goals of every kind (tests/cpp/rl/row_goal_cases.hpp), over the table instance sets
//     (tests/cpp/rl/table_instance_sets.hpp) and over a suite of several domains, for batches of every size around the
//     launch's block and more rows than one pass of the axioms takes, with invalid rows between valid ones, rows wider
//     than the states, and scratch that holds something;
//   - goals given as masks, per row and one for all, narrower and wider than the states;
//   - numeric constraints in both storages, and one that fused multiply-adds would decide otherwise;
//   - suites that the device's expansion refuses, and the goals that the device does not evaluate (unsupported());
//   - calls captured into a CUDA graph and replayed over new contents, and calls from several threads at once.

#include "../cpp/rl/row_goal_cases.hpp"
#include "env_harness.hpp"
#include "mymyr/cuda/device_table.hpp"
#include "mymyr/cuda/row_goals.hpp"
#include "mymyr/cuda/waits.hpp"
#include "mymyr/rl/row_goals.hpp"

#include <gtest/gtest.h>

#include <map>
#include <optional>
#include <string>
#include <thread>
#include <vector>

using namespace mymyr;
using namespace mymyr::test;

namespace
{
constexpr auto k_reachable = TaskOptions::Atoms::Reachable;

/// Rows on the host: [rows, stride] with `words` atom words, and their task ids (empty: none are passed).
struct HostRows
{
    std::vector<u64> data;
    u32 words = 0;
    u64 stride = 0;
    std::vector<i32> ids;
    u64 rows = 0;
};

/// Goal masks [rows, words] on the host.
struct HostMasks
{
    std::vector<u64> pos, neg;
    u64 rows = 0;
    u32 words = 0;
};

struct Got
{
    std::vector<u8> holds, status;
    std::vector<i32> count;
};

rl::StateBatchView view_of(const rl::TaskSuite& suite, const HostRows& b)
{
    return {b.data.data(), b.rows, b.words, b.stride, suite.numeric_words()};
}

Got on_host(const rl::TaskSuite& suite, const HostRows& b, const HostMasks* m)
{
    Got g{std::vector<u8>(b.rows), std::vector<u8>(b.rows), std::vector<i32>(b.rows)};
    rl::RowGoalMasks goals;
    if (m)
        goals = {{m->pos.data(), m->rows, m->words, m->words}, {m->neg.data(), m->rows, m->words, m->words}};
    rl::row_goals(suite, view_of(suite, b), b.ids.empty() ? nullptr : b.ids.data(), m ? &goals : nullptr,
                  {g.holds.data(), g.count.data(), g.status.data()}, rl::Invalid::Mark);
    return g;
}

/// Rows, masks, outputs and scratch in device memory.
struct DeviceRows
{
    DeviceRows(const cuda::RowGoals& goals, const HostRows& b, const HostMasks* m)
        : s(goals.context()->stream()), rows(b.rows), states(to_device(goals.context(), b.data, s)),
          ids(to_device(goals.context(), b.ids, s)), holds(goals.context(), rows + 1, s),
          status(goals.context(), rows + 1, s), count(goals.context(), (rows + 1) * sizeof(i32), s),
          scratch(goals.context(), goals.scratch_bytes(rows) + 1, s)
    {
        batch = {static_cast<const u64*>(states.data()), rows, b.words, b.stride,
                 b.ids.empty() ? nullptr : static_cast<const i32*>(ids.data())};
        if (m)
        {
            pos = to_device(goals.context(), m->pos, s);
            neg = to_device(goals.context(), m->neg, s);
            masks = {static_cast<const u64*>(pos.data()), static_cast<const u64*>(neg.data()), m->rows, m->words};
        }
        with_masks = m != nullptr;
        cuda::check(cudaMemsetAsync(scratch.data(), 0xFF, scratch.size(), s), "memset");
        clear();
    }

    void clear() const
    {
        for (const cuda::DeviceBuffer* d : {&holds, &status, &count})
            cuda::check(cudaMemsetAsync(d->data(), 0x5A, d->size(), s), "memset");
    }
    [[nodiscard]] rl::RowGoalOutputs all() const
    {
        return {static_cast<u8*>(holds.data()), static_cast<i32*>(count.data()), static_cast<u8*>(status.data())};
    }
    void run(const cuda::RowGoals& goals, const rl::RowGoalOutputs& out, cudaStream_t on = nullptr) const
    {
        goals.run(batch, with_masks ? &masks : nullptr, out, scratch.data(), on ? on : s);
    }

    cudaStream_t s;
    u64 rows;
    cuda::DeviceBuffer states, ids, holds, status, count, scratch, pos, neg;
    cuda::RowGoals::Batch batch;
    cuda::RowGoals::Masks masks;
    bool with_masks = false;
};

/// The device's outputs equal the host's, together and each alone, and nothing past them is written.
void expect_equal(const cuda::RowGoals& goals, const HostRows& b, const HostMasks* m = nullptr)
{
    const Got want = on_host(*goals.suite(), b, m);
    const DeviceRows d(goals, b, m);
    const u64 n = b.rows;
    const auto padded = [&]<class T>(std::vector<T> v)
    {
        v.push_back(static_cast<T>(0x5A5A5A5A));
        return v;
    };
    const auto holds = [&] { return to_host<u8>(d.holds.data(), n + 1, d.s); };
    const auto status = [&] { return to_host<u8>(d.status.data(), n + 1, d.s); };
    const auto count = [&] { return to_host<i32>(d.count.data(), n + 1, d.s); };
    const std::vector<u8> none(n + 1, 0x5A);
    const rl::RowGoalOutputs all = d.all();
    d.run(goals, all);
    ASSERT_EQ(status(), padded(want.status));
    ASSERT_EQ(count(), padded(want.count));
    ASSERT_EQ(holds(), padded(want.holds));
    d.clear();
    d.run(goals, {.holds = all.holds, .status = all.status});
    ASSERT_EQ(holds(), padded(want.holds));
    ASSERT_EQ(status(), padded(want.status));
    ASSERT_EQ(count(), std::vector<i32>(n + 1, 0x5A5A5A5A));
    d.clear();
    d.run(goals, {.count = all.count});
    ASSERT_EQ(count(), padded(want.count));
    ASSERT_EQ(holds(), none);
    ASSERT_EQ(status(), none);
    d.clear();
    d.run(goals, {.status = all.status});
    ASSERT_EQ(status(), padded(want.status));
    ASSERT_EQ(holds(), none);
}

/// The first `rows` rows of a batch, repeated, at `extra` more atom words and `gap` more words per row than they have,
/// all of them set.
HostRows widened(const HostRows& b, u32 numeric_words, u64 rows, u32 extra, u32 gap)
{
    HostRows w;
    w.words = b.words + extra;
    w.stride = u64{w.words} + numeric_words + gap;
    w.rows = rows;
    w.data.assign(rows * w.stride, ~u64{0});
    for (u64 i = 0; i < rows; ++i)
    {
        const u64* from = b.data.data() + i % b.rows * b.stride;
        std::copy_n(from, b.words, w.data.begin() + static_cast<i64>(i * w.stride));
        std::copy_n(from + b.words, numeric_words, w.data.begin() + static_cast<i64>(i * w.stride + w.words));
        if (!b.ids.empty())
            w.ids.push_back(b.ids[i % b.rows]);
    }
    return w;
}

HostRows rows_of(const goals::Rows& r)
{
    const rl::StateBatchView v = r.view();
    return {r.words, v.words, v.stride, r.ids, v.rows};
}

/// Ids that name no instance in every fifth row and a slot that no instance has in every seventh.
void spoil(HostRows& b, u32 instances, u32 slots)
{
    for (u64 i = 0; i < b.rows; ++i)
    {
        if (i % 5 == 1)
            b.ids[i] = i % 3 == 0 ? -1 : i % 3 == 1 ? static_cast<i32>(instances) : -7;
        if (i % 7 == 2 && slots % 64)
            b.data[i * b.stride + slots / 64] |= u64{1} << (slots % 64 + i % (64 - slots % 64));
    }
}

rl::TaskSuitePtr suite_of(std::vector<TaskPtr> tasks)
{
    return rl::TaskSuite::of(rl::TaskTable::create(std::move(tasks)));
}
}  // namespace

TEST(DeviceRowGoals, GoalsOfEveryKind)
{
    SKIP_WITHOUT_GPU();
    const cuda::ContextPtr ctx = context();
    using Storage = TaskOptions::NumericStorageMode;
    for (const Storage storage : {Storage::I32, Storage::F64})
        for (const bool tolerant : {false, true})
        {
            const goals::Rows r({.atoms = k_reachable, .numeric_storage = storage, .numeric_tolerant = tolerant});
            const u32 NN = r.suite->numeric_words(), slots = r.suite->task(0u)->atoms().fluent_slots();
            ASSERT_EQ(cuda::RowGoals::unsupported(*r.suite), "");
            const cuda::RowGoals goals(ctx, r.suite);
            EXPECT_GT(goals.scratch_bytes(1), 0u);
            EXPECT_EQ(goals.scratch_bytes(0), 0u);
            EXPECT_EQ(goals.scratch_bytes(10), cuda::RowGoals::scratch(*r.suite).bytes(10));
            HostRows b = rows_of(r);
            expect_equal(goals, b);
            for (const u64 n : {0, 1, 2, 255, 256, 257, 1000})
            {
                SCOPED_TRACE(n);
                expect_equal(goals, widened(b, NN, n, 1, 2));
            }
            spoil(b, r.suite->size(), slots);
            expect_equal(goals, b);
            expect_equal(goals, widened(b, NN, b.rows, 2, 0));
            // rows without an atom word are too narrow for every instance
            HostRows narrow = b;
            narrow.words = 0;
            expect_equal(goals, narrow);
        }
}

TEST(DeviceRowGoals, MoreRowsThanAPassOfTheAxioms)
{
    SKIP_WITHOUT_GPU();
    const goals::Rows r;
    const cuda::RowGoals goals(context(), r.suite);
    const HostRows b = rows_of(r);
    const u64 pass = u64{1} << 16;
    EXPECT_EQ(goals.scratch_bytes(pass), goals.scratch_bytes(10 * pass));  // the scratch is bounded
    for (const u64 n : {pass, pass + 1, 3 * pass - 5})
        expect_equal(goals, widened(b, r.suite->numeric_words(), n, 0, 0));
}

TEST(DeviceRowGoals, GoalsGivenAsMasks)
{
    SKIP_WITHOUT_GPU();
    const goals::Rows r;
    const u32 I = r.suite->size(), slots = r.suite->task(0u)->atoms().fluent_slots();
    const cuda::RowGoals goals(context(), r.suite);
    HostRows b = widened(rows_of(r), r.suite->numeric_words(), 1500, 1, 0);
    for (u64 i = 0; i < b.rows; ++i)
        b.data[i * b.stride + 1] = 0;
    for (const bool spoiled : {false, true})
    {
        if (spoiled)
            spoil(b, I, slots);
        for (const u32 words : {0u, 1u, 2u, 3u})
            for (const u64 rows : {b.rows, u64{1}})
            {
                HostMasks m{{}, {}, rows, words};
                SplitMix64 rng(words);
                for (u64 i = 0; i < rows * words; ++i)
                {
                    const u64 in = i % words == 0 ? (u64{1} << slots) - 1 : 0;
                    m.pos.push_back(rng.next() & in);
                    m.neg.push_back(rng.next() & rng.next() & in);
                    // a slot past the instance's in some rows
                    if (spoiled && rows > 1 && i % 11 == 3)
                        (i % 2 ? m.pos : m.neg).back() |= u64{1} << (i % words == 0 ? slots : 5);
                }
                expect_equal(goals, b, &m);
                // the same as one row for all: a mask that no instance has
                if (spoiled && rows == 1 && words)
                {
                    m.neg[words - 1] |= u64{1} << 63;
                    expect_equal(goals, b, &m);
                }
            }
    }
}

TEST(DeviceRowGoals, InstancesOfSeveralWidths)
{
    SKIP_WITHOUT_GPU();
    const cuda::ContextPtr ctx = context();
    for (const auto atoms : {TaskOptions::Atoms::Dense, k_reachable})
    {
        std::vector<rl::TaskTablePtr> tables;
        std::map<std::string, rl::TaskSuitePtr> suites;
        for (Set& s : sets(atoms))
        {
            suites[s.name] = rl::TaskSuite::of(s.table);
            tables.push_back(s.table);
        }
        suites["all"] = rl::TaskSuite::create(tables);
        for (const auto& [name, suite] : suites)
        {
            SCOPED_TRACE(name + atoms_name(atoms));
            ASSERT_EQ(cuda::RowGoals::unsupported(*suite), "");
            const cuda::RowGoals goals(ctx, suite);
            // some states of each instance, the goals of the quantified miconic problems being derived atoms
            HostRows b;
            const u32 W = suite->words();
            b.words = W;
            b.stride = W;
            for (u32 k = 0; k < 30; ++k)
                for (u32 g = 0; g < suite->size(); ++g)
                    b.ids.push_back(static_cast<i32>(g));
            b.rows = b.ids.size();
            b.data.assign(b.rows * W, 0);
            for (u32 g = 0; g < suite->size(); ++g)
            {
                u64 i = g;
                goals::walk(*suite->task(g), g, 29,
                            [&](StateView s)
                            {
                                std::copy_n(s.w, s.nw, b.data.begin() + static_cast<i64>(i * W));
                                i += suite->size();
                            });
            }
            expect_equal(goals, b);
            for (u64 i = 0; i < b.rows; i += 4)
                b.ids[i] = static_cast<i32>((static_cast<u32>(b.ids[i]) + 1) % suite->size());  // the state of another
            expect_equal(goals, b);
            // rows narrower than some instances
            HostRows narrow = b;
            narrow.words = suite->instance(0).words;
            expect_equal(goals, narrow);
        }
    }
}

TEST(DeviceRowGoals, OneInstanceWithADerivedGoal)
{
    SKIP_WITHOUT_GPU();
    // the axioms are evaluated in the rows of this instance alone
    const std::string on = "(and (on a) (on b))", ready = "(and (ready a) (not (ready c)) (on b))";
    const auto suite = suite_of({goals::make(on), goals::make(ready), goals::make("(>= (level a) 1)")});
    const cuda::RowGoals goals(context(), suite);
    const u32 W = suite->words(), NN = suite->numeric_words();
    HostRows b{{}, W, W + NN, {}, 0};
    for (u32 g = 0; g < suite->size(); ++g)
        goals::walk(*suite->task(g), 7 + g, 200,
                    [&](StateView s)
                    {
                        std::vector<u64> row(W + NN);
                        std::copy_n(s.w, s.nw, row.begin());
                        std::copy_n(s.num, s.nnum, row.begin() + W);
                        b.data.insert(b.data.end(), row.begin(), row.end());
                        b.ids.push_back(static_cast<i32>(g));
                        ++b.rows;
                    });
    expect_equal(goals, b);
    // a table of this instance alone needs no ids
    const auto one = suite_of({goals::make(ready)});
    const cuda::RowGoals single(context(), one);
    HostRows of = b;
    of.ids.clear();
    expect_equal(single, of);
    of.ids.assign(of.rows, 0);
    spoil(of, 1, one->task(0u)->atoms().fluent_slots());
    expect_equal(single, of);
}

TEST(DeviceRowGoals, ArithmeticIsTheHosts)
{
    SKIP_WITHOUT_GPU();
    // 0.1 * 0.1 rounds to 0.010000000000000002; a fused multiply-subtract sees the rounding error
    const auto domain = frontend::Domain::from_string(
        "(define (domain d) (:requirements :strips :negative-preconditions :numeric-fluents) (:predicates (p))"
        " (:functions (x) (y))"
        " (:action a :parameters () :precondition (not (p)) :effect (and (p) (assign (x) 0.3) (assign (y) 0.09))))",
        "d.pddl");
    const auto make = [&](const std::string& goal)
    {
        const std::string text = "(define (problem q) (:domain d) (:init (= (x) 0.1) (= (y) 0.010000000000000002))"
                                 " (:goal " + goal + "))";
        return Task::create(*domain->instantiate_string(text, "q.pddl"),
                            {.numeric_storage = TaskOptions::NumericStorageMode::F64});
    };
    const auto suite = suite_of({make("(= (- (* (x) (x)) (y)) 0)"), make("(= (- (y) (* (x) (x))) 0)"),
                                 make("(>= (+ (- (y)) (* (x) (x))) 0)"), make("(> (/ (y) (- (x) (x))) 0)")});
    const cuda::RowGoals goals(context(), suite);
    HostRows b{{}, suite->words(), suite->row_words(), {}, 0};
    for (u32 g = 0; g < suite->size(); ++g)
        goals::walk(*suite->task(g), 0, 1,
                    [&](StateView s)
                    {
                        std::vector<u64> row(suite->row_words());
                        std::copy_n(s.w, s.nw, row.begin());
                        std::copy_n(s.num, s.nnum, row.begin() + suite->words());
                        b.data.insert(b.data.end(), row.begin(), row.end());
                        b.ids.push_back(static_cast<i32>(g));
                        ++b.rows;
                    });
    ASSERT_EQ(b.rows, 2 * suite->size());
    const Got host = on_host(*suite, b, nullptr);
    EXPECT_EQ(host.holds[0], 1);
    expect_equal(goals, b);
}

TEST(DeviceRowGoals, SuitesThatTheDeviceDoesNotExpand)
{
    SKIP_WITHOUT_GPU();
    const cuda::ContextPtr ctx = context();
    const auto domain_of = [](const std::string& many)
    {
        return frontend::Domain::from_string(
            "(define (domain d) (:requirements :strips :typing :negative-preconditions :derived-predicates"
            " :numeric-fluents) (:types t) (:predicates (on ?x - t) (lit ?x - t) (many ?x - t)) (:functions (f) (g))"
            " (:derived (lit ?x - t) (on ?x)) (:derived (many ?x - t) (and (on ?x) " + many + "))"
            " (:action a :parameters (?x - t) :precondition (not (on ?x)) :effect (and (on ?x) (increase (g) 1))))",
            "d.pddl");
    };
    const auto plain = domain_of("(lit ?x)"), counts = domain_of("(>= (g) 1)");
    const auto make = [&](const auto& domain, u32 objects, const std::string& init, const std::string& goal)
    {
        std::string text = "(define (problem q) (:domain d) (:objects";
        for (u32 i = 0; i < objects; ++i)
            text += " o" + std::to_string(i);
        text += " - t) (:init " + init + ") (:goal " + goal + "))";
        return Task::create(*domain->instantiate_string(text, "q.pddl"), {.atoms = TaskOptions::Atoms::Dense});
    };
    const auto states = [&](const rl::TaskSuitePtr& suite)
    {
        HostRows b{{}, suite->words(), suite->row_words(), {}, 0};
        for (u32 g = 0; g < suite->size(); ++g)
            goals::walk(*suite->task(g), g, 3,
                        [&](StateView s)
                        {
                            std::vector<u64> row(suite->row_words());
                            std::copy_n(s.w, s.nw, row.begin());
                            std::copy_n(s.num, s.nnum, row.begin() + suite->words());
                            b.data.insert(b.data.end(), row.begin(), row.end());
                            b.ids.push_back(static_cast<i32>(g));
                            ++b.rows;
                        });
        return b;
    };
    // wide object bitsets, and a constraint over a function that has no value in any state
    const auto wide = suite_of({make(counts, 3000, "(= (g) 0)", "(and (on o2999) (on o1) (not (on o7)))"),
                                make(counts, 3, "(= (g) 0)", "(and (<= (f) 1) (on o1))")});
    EXPECT_NE(cuda::DeviceTaskTable::unsupported(*wide->table(0)), "");
    EXPECT_EQ(cuda::RowGoals::unsupported(*wide), "");
    const HostRows w = states(wide);
    expect_equal(cuda::RowGoals(ctx, wide), w);

    // goals over derived atoms whose axioms the device does not evaluate: the other calls run
    const auto far = suite_of({make(plain, 3, "(= (g) 0)", "(on o1)"), make(plain, 3000, "(= (g) 0)", "(lit o1)")});
    const auto numeric = suite_of({make(counts, 3, "(= (g) 0)", "(many o1)")});
    for (const rl::TaskSuitePtr& suite : {far, numeric})
    {
        const std::string why = cuda::RowGoals::unsupported(*suite);
        EXPECT_TRUE(why.starts_with("the goal of instance " + std::to_string(suite->size() - 1) +
                                    " has derived literals, and the device cannot run "))
            << why;
        EXPECT_TRUE(why.find(suite == far ? "object bitsets of 47 words" : "the axiom of derived predicate many") !=
                    std::string::npos)
            << why;
        const cuda::RowGoals goals(ctx, suite);
        EXPECT_EQ(goals.unsupported(), why);
        EXPECT_EQ(goals.scratch_bytes(100), 0u);
        const HostRows b = states(suite);
        const HostMasks m{{2}, {0}, 1, 1};
        expect_equal(goals, b, &m);
        const DeviceRows d(goals, b, nullptr);
        EXPECT_THROW(d.run(goals, d.all()), std::invalid_argument);
        d.run(goals, {.status = d.all().status});
        EXPECT_EQ(to_host<u8>(d.status.data(), b.rows, d.s), std::vector<u8>(b.rows));

        // their values come from the host, in one announced wait, and never in a capture
        HostRows bad = b;
        bad.ids[0] = 7;
        const Got want = on_host(*suite, bad, nullptr);
        const DeviceRows h(goals, bad, nullptr);
        const u64 waits = cuda::sync_count();
        goals.run_on_host(h.batch, h.all(), h.s, "a test");
        EXPECT_EQ(cuda::sync_count(), waits + 2);
        EXPECT_EQ(to_host<u8>(h.holds.data(), b.rows, h.s), want.holds);
        EXPECT_EQ(to_host<u8>(h.status.data(), b.rows, h.s), want.status);
        EXPECT_EQ(to_host<i32>(h.count.data(), b.rows, h.s), want.count);
        {
            const cuda::SyncModeScope refuse(cuda::SyncMode::Error);
            EXPECT_THROW(goals.run_on_host(h.batch, h.all(), h.s, "a test"), cuda::HostWaitError);
        }
        cudaGraph_t graph = nullptr;
        cuda::check(cudaStreamBeginCapture(h.s, cudaStreamCaptureModeThreadLocal), "cudaStreamBeginCapture");
        EXPECT_THROW(goals.run_on_host(h.batch, h.all(), h.s, "a test"), std::invalid_argument);
        cuda::check(cudaStreamEndCapture(h.s, &graph), "cudaStreamEndCapture");
        cuda::check(cudaGraphDestroy(graph), "cudaGraphDestroy");
    }
}

TEST(DeviceRowGoals, ReplaysOfAGraphReadTheNewContents)
{
    SKIP_WITHOUT_GPU();
    const goals::Rows r;
    const cuda::RowGoals goals(context(), r.suite);
    HostRows b = rows_of(r);
    const DeviceRows d(goals, b, nullptr);
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    const u64 waits = cuda::sync_count();
    cuda::check(cudaStreamBeginCapture(d.s, cudaStreamCaptureModeGlobal), "cudaStreamBeginCapture");
    d.run(goals, d.all());
    cuda::check(cudaStreamEndCapture(d.s, &graph), "cudaStreamEndCapture");
    EXPECT_EQ(cuda::sync_count(), waits);
    cuda::check(cudaGraphInstantiate(&exec, graph, 0), "cudaGraphInstantiate");
    for (u32 k = 0; k < 3; ++k)
    {
        // other rows, some of them invalid, in the same memory
        std::rotate(b.ids.begin(), b.ids.begin() + 1, b.ids.end());
        std::rotate(b.data.begin(), b.data.begin() + static_cast<i64>(b.stride), b.data.end());
        if (k == 2)
            spoil(b, r.suite->size(), r.suite->task(0u)->atoms().fluent_slots());
        upload(d.states.data(), b.data, d.s);
        upload(d.ids.data(), b.ids, d.s);
        d.clear();
        cuda::check(cudaGraphLaunch(exec, d.s), "cudaGraphLaunch");
        const Got want = on_host(*r.suite, b, nullptr);
        EXPECT_EQ(to_host<u8>(d.holds.data(), b.rows, d.s), want.holds);
        EXPECT_EQ(to_host<i32>(d.count.data(), b.rows, d.s), want.count);
        EXPECT_EQ(to_host<u8>(d.status.data(), b.rows, d.s), want.status);
    }
    (void)cudaGraphExecDestroy(exec);
    (void)cudaGraphDestroy(graph);
}

TEST(DeviceRowGoals, CallsOfSeveralThreads)
{
    SKIP_WITHOUT_GPU();
    const goals::Rows r;
    const cuda::ContextPtr ctx = context();
    const cuda::DeviceGuard device(ctx->device());
    const std::vector<cuda::Stream> streams(4);  // the tables' free is ordered after their work: they outlive the goals
    const cuda::RowGoals goals(ctx, r.suite);
    const HostRows b = rows_of(r);
    const Got want = on_host(*r.suite, b, nullptr);
    std::vector<std::thread> threads;
    std::vector<u32> wrong(4);
    for (u32 t = 0; t < 4; ++t)
        threads.emplace_back(
            [&, t]
            {
                const cuda::DeviceGuard g(ctx->device());
                const cudaStream_t stream = streams[t].get();
                const DeviceRows d(goals, b, nullptr);
                cuda::stream_wait(stream, d.s);  // for the uploads
                for (u32 k = 0; k < 20; ++k)
                {
                    d.run(goals, d.all(), stream);
                    wrong[t] += to_host<i32>(d.count.data(), b.rows, stream) != want.count ? 1 : 0;
                }
            });
    for (std::thread& t : threads)
        t.join();
    EXPECT_EQ(wrong, std::vector<u32>(4));
}

TEST(DeviceRowGoals, ArgumentsOfWrongShapes)
{
    SKIP_WITHOUT_GPU();
    const goals::Rows r;
    const cuda::RowGoals goals(context(), r.suite);
    const HostRows b = widened(rows_of(r), r.suite->numeric_words(), 10, 0, 0);
    const DeviceRows d(goals, b, nullptr);
    const auto message = [&](const cuda::RowGoals::Batch& batch, const cuda::RowGoals::Masks* m, void* scratch)
    {
        try
        {
            goals.run(batch, m, d.all(), scratch, d.s);
        }
        catch (const std::invalid_argument& e)
        {
            return std::string(e.what());
        }
        return std::string();
    };
    auto batch = d.batch;
    EXPECT_EQ(message(batch, nullptr, nullptr), "mymyr: row goals: null scratch");
    batch.stride = b.words;
    EXPECT_EQ(message(batch, nullptr, d.scratch.data()), "mymyr: row goals: row stride smaller than the row width");
    batch = d.batch;
    batch.task_ids = nullptr;
    EXPECT_EQ(message(batch, nullptr, d.scratch.data()),
              "mymyr: row goals: a batch of several instances needs task ids");
    const cuda::RowGoals::Masks two{d.batch.states, d.batch.states, 2, 1};
    EXPECT_EQ(message(d.batch, &two, nullptr), "mymyr: row goals: the goal masks need one row, or one per state");
    EXPECT_THROW(cuda::RowGoals(nullptr, r.suite), std::invalid_argument);
}
