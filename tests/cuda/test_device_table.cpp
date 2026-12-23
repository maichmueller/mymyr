// Device task-table tests (GPU 0: CUDA_VISIBLE_DEVICES=0; they skip without a device), on the instance sets of
// tests/cpp/rl/table_instance_sets.hpp (PDDL through the front end, from tests/data), dense and reachable slots:
//   - the device expand of a mixed batch over a table (cuda::DeviceExpander: one pass of the multi-instance kernels,
//     or each instance's rows apart) equals rl::expand byte for byte, flat (with capacity clipping) and padded, for
//     any chunk size and bucket launch (rl::expand's mixed batch equals the single-instance expansions:
//     tests/cpp/rl/test_table.cpp);
//   - an expander moved between streams (alternating, or handed between threads each on its own stream) expands as on
//     the host, its memory bounded by one move's;
//   - the device env over a table (cuda::DeviceEnv, fast and general path) equals rl::HostEnv step by step on a mixed
//     batch: random and given actions (invalid ones too), truncation, autoreset into the rows' instances and into
//     next_task_ids, per-env goals, both dead-end modes; with the bucket launch changing between steps, tiny chunks, a
//     stream switch, and the batch's rows rearranged in the middle (a stale launch order: not a permutation of the
//     rows, or one no longer sorted by key, so the range launches take every position);
//   - task ids outside the table are reported;
//   - instance weights set between the steps (cuda::DeviceEnv::set_instance_weights) or inside a CUDA graph give the
//     host's tables and draws, and invalid ones leave the table and are reported;
//   - tables of wide tasks (rows past 64 words, object bitsets past 8 words, instances past the device kernels' 2048
//     objects: expanded on the host, per instance) expand and step as on the host, on every path.

#include "env_harness.hpp"
#include "mymyr/cuda/env_kernels.hpp"
#include "mymyr/cuda/expand.hpp"
#include "mymyr/cuda/generator.hpp"
#include "mymyr/cuda/lifted.hpp"
#include "mymyr/frontend/domain.hpp"
#include "mymyr/rl/expand.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <condition_variable>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <vector>

using namespace mymyr;
using namespace mymyr::test;

namespace
{
// ------------------------------------------------------------------------------------------------ expand

/// A flat expansion on the host.
struct Flat
{
    std::vector<u64> succ, hashes;
    std::vector<u8> noops;
    std::vector<i32> parent, schema, binding, offsets;
    std::vector<u8> goal;
    u64 total = 0, generated = 0;
    u32 words_needed = 0;
};

Flat host_expand(const rl::TaskTable& T, const std::vector<u64>& rows, const std::vector<i32>& ids, u64 cap, u32 L)
{
    const u32 W = T.words();
    const u64 N = ids.size();
    Flat f;
    f.succ.assign(std::max<u64>(cap, 1) * W, 0x5A5A5A5A5A5A5A5Aull);
    f.parent.assign(std::max<u64>(cap, 1), 0x5A5A5A5A);
    f.schema.assign(std::max<u64>(cap, 1), 0x5A5A5A5A);
    f.binding.assign(std::max<u64>(cap, 1) * L, 0x5A5A5A5A);
    f.goal.assign(std::max<u64>(cap, 1), 0x5A);
    f.offsets.assign(N + 1, 0);
    f.hashes.assign(std::max<u64>(cap, 1), 0x5A5A5A5A5A5A5A5Aull);
    f.noops.assign(std::max<u64>(cap, 1), 0x5A);
    rl::Expansion x;
    x.capacity = cap;
    x.words = W;
    x.label_width = L;
    x.succ = f.succ.data();
    x.parent = f.parent.data();
    x.schema = f.schema.data();
    x.binding = f.binding.data();
    x.goal = f.goal.data();
    x.offsets = f.offsets.data();
    x.succ_hash = f.hashes.data();
    x.noop = f.noops.data();
    rl::expand(T, rl::StateBatchView{rows.data(), N, W, 0}, ids.data(), x);
    f.total = x.total;
    f.generated = x.generated;
    f.words_needed = x.words_needed;
    return f;
}

/// write() of the counted batch into buffers poisoned like host_expand's.
Flat device_write(const cuda::ContextPtr& ctx, cuda::DeviceExpander& ex, u64 N, u32 W, u64 cap, u32 L)
{
    const cudaStream_t s = ex.stream();
    const u64 c = std::max<u64>(cap, 1);
    cuda::DeviceBuffer succ = to_device(ctx, std::vector<u64>(c * W, 0x5A5A5A5A5A5A5A5Aull), s);
    cuda::DeviceBuffer parent = to_device(ctx, std::vector<i32>(c, 0x5A5A5A5A), s);
    cuda::DeviceBuffer schema = to_device(ctx, std::vector<i32>(c, 0x5A5A5A5A), s);
    cuda::DeviceBuffer binding = to_device(ctx, std::vector<i32>(c * L, 0x5A5A5A5A), s);
    cuda::DeviceBuffer goal = to_device(ctx, std::vector<u8>(c, 0x5A), s);
    cuda::DeviceBuffer offsets(ctx, (N + 1) * sizeof(i32), s);
    cuda::DeviceBuffer hashes = to_device(ctx, std::vector<u64>(c, 0x5A5A5A5A5A5A5A5Aull), s);
    cuda::DeviceBuffer noops = to_device(ctx, std::vector<u8>(c, 0x5A), s);
    rl::Expansion x;
    x.capacity = cap;
    x.words = W;
    x.label_width = L;
    x.succ = static_cast<u64*>(succ.data());
    x.succ_hash = static_cast<u64*>(hashes.data());
    x.noop = static_cast<u8*>(noops.data());
    x.parent = static_cast<i32*>(parent.data());
    x.schema = static_cast<i32*>(schema.data());
    x.binding = static_cast<i32*>(binding.data());
    x.goal = static_cast<u8*>(goal.data());
    x.offsets = static_cast<i32*>(offsets.data());
    ex.write(x);
    Flat f;
    f.succ = to_host<u64>(succ.data(), c * W, s);
    f.hashes = to_host<u64>(hashes.data(), c, s);
    f.noops = to_host<u8>(noops.data(), c, s);
    f.parent = to_host<i32>(parent.data(), c, s);
    f.schema = to_host<i32>(schema.data(), c, s);
    f.binding = to_host<i32>(binding.data(), c * L, s);
    f.goal = to_host<u8>(goal.data(), c, s);
    f.offsets = to_host<i32>(offsets.data(), N + 1, s);
    f.total = x.total;
    f.generated = x.generated;
    f.words_needed = x.words_needed;
    return f;
}

/// The same expansion on the device (count(), then write()).
Flat device_expand(const cuda::ContextPtr& ctx, cuda::DeviceExpander& ex, const cuda::DeviceBuffer& d_rows,
                   const cuda::DeviceBuffer& d_ids, u64 N, u32 W, u64 cap, u32 L, u64* total)
{
    *total = ex.count(rl::StateBatchView{static_cast<const u64*>(d_rows.data()), N, W, 0},
                      static_cast<const i32*>(d_ids.data()));
    return device_write(ctx, ex, N, W, cap, L);
}

void expect_flat_equal(const Flat& d, const Flat& h)
{
    ASSERT_EQ(d.total, h.total);
    ASSERT_EQ(d.generated, h.generated);  // every successor before dropping, on every path
    ASSERT_EQ(d.words_needed, h.words_needed);
    ASSERT_EQ(d.offsets, h.offsets);
    ASSERT_EQ(d.parent, h.parent);
    ASSERT_EQ(d.schema, h.schema);
    ASSERT_EQ(d.binding, h.binding);
    ASSERT_EQ(d.succ, h.succ);
    ASSERT_EQ(d.hashes, h.hashes);
    ASSERT_EQ(d.noops, h.noops);
    ASSERT_EQ(d.goal, h.goal);
}

// ------------------------------------------------------------------------------------------------ envs

/// Rows of `width` elements of `v`, in the order `perm` (row k of the result is row perm[k]).
template<class T>
std::vector<T> permuted(const std::vector<T>& v, const std::vector<u64>& perm, u64 width)
{
    std::vector<T> out(v.size());
    for (u64 k = 0; k < perm.size(); ++k)
        std::copy_n(v.begin() + static_cast<std::ptrdiff_t>(perm[k] * width), width,
                    out.begin() + static_cast<std::ptrdiff_t>(k * width));
    return out;
}

/// Rearranges rows of a host vector in place (its storage stays: the batch points into it).
template<class T>
void permute_host(std::vector<T>& v, const std::vector<u64>& perm, u64 width)
{
    const std::vector<T> p = permuted(v, perm, width);
    std::copy(p.begin(), p.end(), v.begin());
}

/// Rearranges a device array of N rows of `width` Ts in place: the first `cols` of each row (the others stay).
template<class T>
void permute_device(cuda::DeviceBuffer& d, u64 N, u64 width, const std::vector<u64>& perm, cudaStream_t s, u64 cols)
{
    if (width == 0)
        return;
    std::vector<T> v = to_host<T>(d.data(), N * width, s);
    const std::vector<T> p = permuted(v, perm, width);
    for (u64 k = 0; k < N; ++k)
        std::copy_n(p.begin() + static_cast<std::ptrdiff_t>(k * width), cols,
                    v.begin() + static_cast<std::ptrdiff_t>(k * width));
    upload(d.data(), v, s);
}

/// Rearranges a device array of N rows of `width` Ts in place.
template<class T>
void permute_device(cuda::DeviceBuffer& d, u64 N, u64 width, const std::vector<u64>& perm, cudaStream_t s)
{
    permute_device<T>(d, N, width, perm, s, width);
}

struct RunOptions
{
    bool goals = false;         // per-env goal masks (custom masks for some rows)
    bool rearrange = false;     // rotate the batch's rows in the middle (both sides; the device's launch order is stale)
    bool keep_order = false;    // and leave the counts' launch-order columns in place: still a permutation of the
                                // rows, no longer sorted by key (several instances)
    bool switch_stream = false;  // move the device env to another stream in the middle
    bool sampling = false;       // reset counters: the resets and autoresets draw their instances; every seventh step is
                                 // followed by new instance weights
    const std::vector<u32>* thresholds = nullptr;  // from this table of the batch instead of the config's
    u64 chunk_rows = 0;
    int steps = 36;
};

/// Steps a mixed batch on the host and on the device side by side and compares every step.
void run_env(const cuda::ContextPtr& ctx, const rl::TaskTablePtr& table, const rl::EnvConfig& cfg,
             cuda::DeviceEnv::Path path, const RunOptions& r)
{
    const rl::TaskTable& T = *table;
    const u32 I = T.size(), W = T.words();
    std::vector<i32> ids;
    for (u32 k = 0; k < 6 * I + 3; ++k)
        ids.push_back(static_cast<i32>((k * 5 + k / I) % I));
    const u64 N = ids.size();
    const cuda::Stream other;  // outlives the env (its scratch may live on this stream)
    cuda::DeviceEnv env(ctx, table, cfg, path);
    rl::HostEnv host(table, cfg);
    for (u32 i = 0; i < I; ++i)
        ASSERT_EQ(env.initial_count(i), host.initial_count(i));
    if (r.chunk_rows)
        env.set_chunk_rows(r.chunk_rows);
    HostEnvs h(T, ids, r.goals);
    DeviceEnvs d(ctx, env, ids, r.goals);
    // with sampling: the reset counters (from a nonzero start, so the counters' wrap is crossed), a sampling reset of
    // every row, and the autoresets of the steps without next ids draw from the env's distribution, or the batch's
    std::vector<u32> resets(N);
    for (u64 i = 0; i < N; ++i)
        resets[i] = 0xFFFFFFF0u + static_cast<u32>(i % 32);
    cuda::DeviceBuffer d_resets = to_device(ctx, resets, d.s);
    std::vector<u32> thresholds;
    cuda::DeviceBuffer d_thresholds;
    if (r.sampling)
    {
        h.b.reset_counts = resets.data();
        d.b.reset_counts = static_cast<u32*>(d_resets.data());
        if (r.thresholds)
        {
            thresholds = *r.thresholds;
            d_thresholds = to_device(ctx, thresholds, d.s);
            h.b.instance_thresholds = thresholds.data();
            d.b.instance_thresholds = static_cast<const u32*>(d_thresholds.data());
        }
    }
    host.reset(h.b, nullptr, h.out.count, false, r.sampling);
    env.reset(d.b, nullptr, d.out.count, false, r.sampling);
    if (r.goals)
    {
        custom_goals(h.v, W);
        upload(d.gpos.data(), h.v.gpos, d.s);
        upload(d.gneg.data(), h.v.gneg, d.s);
        host.refresh(h.b, h.out.count);  // goal masks written directly: the at_goal flags
        env.refresh(d.b, d.out.count);
    }
    for (int t = 0; t < r.steps; ++t)
    {
        env.set_launch(t % 2 ? cuda::BucketLaunch::PerBucket : cuda::BucketLaunch::Widest);
        if (r.switch_stream && t == r.steps / 3)
        {
            env.set_stream(other);
            d.s = other;
        }
        if (r.rearrange && t == r.steps / 2)
        {
            // rotate the rows by one on both sides (the device's cache rows move along: its launch order columns no
            // longer form a permutation, the launches take the rows in batch order)
            std::vector<u64> perm(N);
            for (u64 k = 0; k < N; ++k)
                perm[k] = (k + 1) % N;
            permute_host(h.v.states, perm, W);
            permute_host(h.v.task_ids, perm, 1);
            permute_host(h.v.steps, perm, 1);
            permute_host(h.v.draws, perm, 1);
            permute_host(h.v.count, perm, 1);
            permute_host(h.v.at_goal, perm, 1);
            permute_host(h.v.episode_return, perm, 1);
            permute_host(h.v.episode_over, perm, 1);
            if (r.goals)
            {
                permute_host(h.v.gpos, perm, W);
                permute_host(h.v.gneg, perm, W);
            }
            permute_device<u64>(d.states, N, W, perm, d.s);
            permute_device<i32>(d.task_ids, N, 1, perm, d.s);
            permute_device<i32>(d.steps, N, 1, perm, d.s);
            permute_device<u64>(d.draws, N, 1, perm, d.s);
            permute_device<i32>(d.count, N, 1, perm, d.s);
            permute_device<u8>(d.at_goal, N, 1, perm, d.s);
            permute_device<f32>(d.episode_return, N, 1, perm, d.s);
            permute_device<u8>(d.episode_over, N, 1, perm, d.s);
            permute_host(resets, perm, 1);
            permute_device<u32>(d_resets, N, 1, perm, d.s);
            permute_device<u32>(d.counts, N, d.C, perm, d.s, r.keep_order && I > 1 ? d.C - 2 : d.C);
            permute_device<u64>(d.views, N, d.V, perm, d.s);
            if (r.goals)
            {
                permute_device<u64>(d.gpos, N, W, perm, d.s);
                permute_device<u64>(d.gneg, N, W, perm, d.s);
            }
        }
        // every third step takes given actions (from the counts of the previous step), every fourth restarts finished
        // rows in other instances
        const bool given = t % 3 == 2, curriculum = t % 4 == 1;
        const std::vector<i64> act = actions(h.v.count, t);
        std::vector<i32> next(N);
        for (u64 i = 0; i < N; ++i)
            next[i] = static_cast<i32>((i * 7 + static_cast<u64>(t)) % I);
        if (given)
            upload(d.action.data(), act, d.s);
        if (curriculum)
            upload(d.next.data(), next, d.s);
        env.step(d.b, d.out, rl::Actions{given ? static_cast<const i64*>(d.action.data()) : nullptr},
                 curriculum ? static_cast<const i32*>(d.next.data()) : nullptr);
        host.step(h.b, h.out, rl::Actions{given ? act.data() : nullptr}, curriculum ? next.data() : nullptr);
        if (r.sampling && t % 5 == 3)
        {
            // a sampling reset of every third row
            std::vector<u8> mask(N);
            for (u64 i = 0; i < N; ++i)
                mask[i] = (i + static_cast<u64>(t)) % 3 == 0 ? 1 : 0;
            const cuda::DeviceBuffer d_mask = to_device(ctx, mask, d.s);
            host.reset(h.b, mask.data(), h.out.count, false, true);
            env.reset(d.b, static_cast<const u8*>(d_mask.data()), d.out.count, false, true);
        }
        if (r.sampling && t % 7 == 4)
        {
            std::vector<double> weights(I);
            for (u32 i = 0; i < I; ++i)
                weights[i] = static_cast<double>((i * 5 + static_cast<u32>(t)) % 4) * 0.3;
            weights[static_cast<u32>(t) % I] = 1.7;
            const cuda::DeviceBuffer d_weights = to_device(ctx, weights, d.s);
            host.set_instance_weights(weights.data(), true, r.thresholds ? thresholds.data() : nullptr);
            env.set_instance_weights(d_weights.data(), true,
                                     r.thresholds ? static_cast<u32*>(d_thresholds.data()) : nullptr);
        }
        env.check_errors();
        expect_equal(d.snapshot(), h.v, t);
        ASSERT_EQ(to_host<u32>(d_resets.data(), N, d.s), resets) << "step " << t;
        if (::testing::Test::HasFatalFailure())
            break;
    }
    other.synchronize();
}
}  // namespace

// ------------------------------------------------------------------------------------------------ expand

TEST(DeviceTableExpand, MixedBatchEqualsHost)
{
    SKIP_WITHOUT_GPU();
    auto ctx = context();
    for (const auto atoms : {TaskOptions::Atoms::Dense, TaskOptions::Atoms::Reachable})
        for (const Set& set : sets(atoms))
        {
            SCOPED_TRACE(set.name + atoms_name(atoms));
            const rl::TaskTable& T = *set.table;
            std::vector<u64> rows;
            std::vector<i32> ids;
            table_rows(T, 12, rows, ids);
            const u32 W = T.words(), L = std::max<u32>(1, T.label_width()) + 1;  // one column of -1 padding more
            const u64 N = ids.size();
            const Flat full = host_expand(T, rows, ids, 1, L);
            cuda::Stream other;  // (a stream the expander ran on must outlive its scratch)
            cuda::DeviceExpander ex(ctx, set.table);
            const bool one_pass = set.name != "miconic-simpleadl";
            EXPECT_EQ(ex.mode(), one_pass ? cuda::DeviceExpander::Mode::Multi : cuda::DeviceExpander::Mode::PerInstance);
            const cudaStream_t s = ex.stream();
            const cuda::DeviceBuffer d_rows = to_device(ctx, rows, s);
            const cuda::DeviceBuffer d_ids = to_device(ctx, ids, s);
            for (const u64 chunk : {u64{0}, u64{7}})
                for (const auto launch : {cuda::BucketLaunch::Widest, cuda::BucketLaunch::PerBucket})
                    for (const u64 cap : {full.total, full.total / 2})
                    {
                        SCOPED_TRACE("chunk " + std::to_string(chunk) + (launch == cuda::BucketLaunch::Widest ? " widest" : " per bucket") +
                                     " capacity " + std::to_string(cap));
                        ex.set_chunk_rows(chunk);
                        ex.set_launch(launch);
                        const Flat h = host_expand(T, rows, ids, cap, L);
                        u64 total = 0;
                        const Flat d = device_expand(ctx, ex, d_rows, d_ids, N, W, cap, L, &total);
                        ASSERT_EQ(total, h.total);
                        expect_flat_equal(d, h);
                        if (::testing::Test::HasFatalFailure())
                            return;
                    }
            // several chunks: a second write() of the counted batch, and (one pass) one after a stream switch, equal the
            // first (the per-instance path's parts are scratch: count() again)
            {
                SCOPED_TRACE("rewrite");
                ex.set_chunk_rows(5);
                const Flat h = host_expand(T, rows, ids, full.total, L);
                u64 total = 0;
                expect_flat_equal(device_expand(ctx, ex, d_rows, d_ids, N, W, full.total, L, &total), h);
                expect_flat_equal(device_write(ctx, ex, N, W, full.total, L), h);
                ex.set_stream(other.get());
                if (one_pass)
                    expect_flat_equal(device_write(ctx, ex, N, W, full.total, L), h);
                else
                    EXPECT_THROW((void)device_write(ctx, ex, N, W, full.total, L), std::logic_error);
                ex.set_stream(nullptr);
                ex.set_chunk_rows(0);
                if (::testing::Test::HasFatalFailure())
                    return;
            }
            // the padded view on the device equals rl::pad's
            {
                const Flat h = host_expand(T, rows, ids, full.total, L);
                i32 maxc = 0;
                for (u64 r = 0; r < N; ++r)
                    maxc = std::max(maxc, h.offsets[r + 1] - h.offsets[r]);
                const u32 K = static_cast<u32>(std::max(1, maxc - 1));  // one short: overflow
                rl::Expansion hx;
                hx.capacity = h.total;
                hx.words = W;
                hx.label_width = L;
                hx.succ = const_cast<u64*>(h.succ.data());
                hx.schema = const_cast<i32*>(h.schema.data());
                hx.binding = const_cast<i32*>(h.binding.data());
                hx.goal = const_cast<u8*>(h.goal.data());
                hx.offsets = const_cast<i32*>(h.offsets.data());
                hx.total = h.total;
                hx.generated = h.generated;
                hx.words_needed = h.words_needed;
                std::vector<i32> index(N * K), count(N), schema(N * K), binding(N * K * L);
                std::vector<u8> mask(N * K), goal(N * K);
                std::vector<u64> succ(N * K * W);
                rl::PaddedExpansion hp{K, index.data(), mask.data(), count.data(), W, succ.data(), schema.data(), L,
                                       binding.data(), goal.data(), false, 0};
                rl::pad(hx, N, hp);
                const cuda::DeviceBuffer ds = to_device(ctx, h.succ, s), dsc = to_device(ctx, h.schema, s),
                                         db = to_device(ctx, h.binding, s), dg = to_device(ctx, h.goal, s),
                                         doff = to_device(ctx, h.offsets, s);
                cuda::DeviceBuffer pi(ctx, N * K * 4, s), pm(ctx, N * K, s), pc(ctx, N * 4, s), psc(ctx, N * K * 4, s),
                    pb(ctx, N * K * L * 4, s), pg(ctx, N * K, s), psu(ctx, N * K * W * 8, s);
                rl::Expansion dx = hx;
                dx.succ = static_cast<u64*>(ds.data());
                dx.schema = static_cast<i32*>(dsc.data());
                dx.binding = static_cast<i32*>(db.data());
                dx.goal = static_cast<u8*>(dg.data());
                dx.offsets = static_cast<i32*>(doff.data());
                rl::PaddedExpansion dp{K, static_cast<i32*>(pi.data()), static_cast<u8*>(pm.data()),
                                       static_cast<i32*>(pc.data()), W, static_cast<u64*>(psu.data()),
                                       static_cast<i32*>(psc.data()), L, static_cast<i32*>(pb.data()),
                                       static_cast<u8*>(pg.data()), false, 0};
                ex.pad(dx, N, dp);
                EXPECT_EQ(dp.overflow, hp.overflow);
                EXPECT_EQ(to_host<i32>(pi.data(), N * K, s), index);
                EXPECT_EQ(to_host<u8>(pm.data(), N * K, s), mask);
                EXPECT_EQ(to_host<i32>(pc.data(), N, s), count);
                EXPECT_EQ(to_host<i32>(psc.data(), N * K, s), schema);
                EXPECT_EQ(to_host<i32>(pb.data(), N * K * L, s), binding);
                EXPECT_EQ(to_host<u8>(pg.data(), N * K, s), goal);
                EXPECT_EQ(to_host<u64>(psu.data(), N * K * W, s), succ);
            }
        }
}

/// The tables of one expander per mode: every set's (one pass or per instance) and its first instance alone (single).
std::vector<Set> mode_tables(TaskOptions::Atoms atoms)
{
    std::vector<Set> out;
    for (Set& set : sets(atoms))
    {
        Set one{set.name + " (one instance)", {set.tasks[0]}, rl::TaskTable::create(std::vector<TaskPtr>{set.tasks[0]})};
        out.push_back(std::move(set));
        out.push_back(std::move(one));
    }
    return out;
}

TEST(DeviceTableExpand, StreamChangesKeepTheScratchSize)
{
    SKIP_WITHOUT_GPU();
    for (const Set& set : mode_tables(TaskOptions::Atoms::Dense))
    {
        SCOPED_TRACE(set.name);
        cuda::ContextOptions o;
        o.max_bytes = u64{256} << 20;
        auto ctx = cuda::DeviceContext::create(0, o);  // its own pool: the expander's memory alone
        const rl::TaskTable& T = *set.table;
        std::vector<u64> rows;
        std::vector<i32> ids;
        table_rows(T, 4, rows, ids);
        const u32 W = T.words(), L = std::max<u32>(1, T.label_width());
        const u64 N = ids.size();
        const Flat h = host_expand(T, rows, ids, host_expand(T, rows, ids, 1, L).total, L);
        const cuda::Stream a, b;  // (they outlive the expander's scratch)
        const cuda::DeviceBuffer d_rows = to_device(ctx, rows, a.get());
        const cuda::DeviceBuffer d_ids = to_device(ctx, ids, a.get());
        cuda::DeviceExpander ex(ctx, set.table);
        u64 early = 0;
        for (int i = 0; i < 48; ++i)
        {
            ex.set_stream(i % 2 ? b.get() : a.get());
            u64 total = 0;
            expect_flat_equal(device_expand(ctx, ex, d_rows, d_ids, N, W, h.total, L, &total), h);
            if (::testing::Test::HasFatalFailure())
                return;
            if (i == 3)
                early = ctx->usage().used_high;
        }
        EXPECT_LE(ctx->usage().used_high, early + (u64{1} << 20));
        ex.set_stream(nullptr);
    }
}

TEST(DeviceTableExpand, ExpanderLeasedAcrossThreadsOnTheirStreams)
{
    SKIP_WITHOUT_GPU();
    for (const Set& set : mode_tables(TaskOptions::Atoms::Dense))
    {
        SCOPED_TRACE(set.name);
        cuda::ContextOptions o;
        o.max_bytes = u64{256} << 20;
        auto ctx = cuda::DeviceContext::create(0, o);
        const rl::TaskTable& T = *set.table;
        std::vector<u64> rows;
        std::vector<i32> ids;
        table_rows(T, 4, rows, ids);
        const u32 W = T.words(), L = std::max<u32>(1, T.label_width());
        const u64 N = ids.size();
        const Flat h = host_expand(T, rows, ids, host_expand(T, rows, ids, 1, L).total, L);
        const cuda::DeviceBuffer d_rows = to_device(ctx, rows, ctx->stream());
        const cuda::DeviceBuffer d_ids = to_device(ctx, ids, ctx->stream());
        constexpr int threads = 4;
        std::vector<cuda::Stream> streams(threads);  // (they outlive the expander's scratch)
        cuda::DeviceExpander ex(ctx, set.table);
        // one caller at a time, the threads in turn (every call moves the expander to another stream)
        std::mutex lease;
        std::condition_variable next;
        int turn = 0;
        std::atomic<int> wrong{0};
        std::vector<std::thread> pool;
        for (int t = 0; t < threads; ++t)
            pool.emplace_back([&, t] {
                for (int i = 0; i < 16; ++i)
                {
                    std::unique_lock lock(lease);
                    next.wait(lock, [&] { return turn % threads == t; });
                    try
                    {
                        ex.set_stream(streams[static_cast<usize>(t)].get());
                        u64 total = 0;
                        const Flat d = device_expand(ctx, ex, d_rows, d_ids, N, W, h.total, L, &total);
                        if (d.total != h.total || d.offsets != h.offsets || d.succ != h.succ || d.binding != h.binding)
                            ++wrong;
                    }
                    catch (const std::exception&)
                    {
                        ++wrong;
                    }
                    ++turn;
                    next.notify_all();
                }
            });
        for (std::thread& th : pool)
            th.join();
        EXPECT_EQ(wrong.load(), 0);
        EXPECT_LE(ctx->usage().used_high, u64{64} << 20);
        ex.set_stream(nullptr);
    }
}

TEST(DeviceTableExpand, TaskIdsAreChecked)
{
    SKIP_WITHOUT_GPU();
    auto ctx = context();
    for (const auto atoms : {TaskOptions::Atoms::Dense, TaskOptions::Atoms::Reachable})
    {
        const auto all = sets(atoms);
        ASSERT_FALSE(all.empty());
        const rl::TaskTable& T = *all[0].table;
        std::vector<u64> rows;
        std::vector<i32> ids;
        table_rows(T, 2, rows, ids);
        cuda::DeviceExpander ex(ctx, all[0].table);
        const cudaStream_t s = ex.stream();
        const cuda::DeviceBuffer d_rows = to_device(ctx, rows, s);
        const rl::StateBatchView in{static_cast<const u64*>(d_rows.data()), ids.size(), T.words(), 0};
        EXPECT_THROW((void)ex.count(in, nullptr), std::invalid_argument);  // several instances need task ids
        for (const i32 bad : {static_cast<i32>(T.size()), -1})
        {
            std::vector<i32> b = ids;
            b[3] = bad;
            const cuda::DeviceBuffer d_ids = to_device(ctx, b, s);
            try
            {
                (void)ex.count(in, static_cast<const i32*>(d_ids.data()));
                ADD_FAILURE() << "task id " << bad << " was accepted";
            }
            catch (const std::invalid_argument& e)
            {
                EXPECT_NE(std::string(e.what()).find("task id " + std::to_string(bad) + " of row 3"), std::string::npos)
                    << e.what();
            }
        }
        // a row of another instance's width: bits past its instance's slots
        const cuda::DeviceBuffer d_ids = to_device(ctx, ids, s);
        std::vector<u64> wide = rows;
        u32 small = 0;
        for (u32 i = 1; i < T.size(); ++i)
            if (T.task(i)->atoms().fluent_slots() < T.task(small)->atoms().fluent_slots())
                small = i;
        const u64 r = static_cast<u64>(std::find(ids.begin(), ids.end(), static_cast<i32>(small)) - ids.begin());
        if (T.task(small)->atoms().fluent_slots() < 64 * T.words())
        {
            wide[r * T.words() + T.words() - 1] |= u64{1} << 63;
            const cuda::DeviceBuffer d_wide = to_device(ctx, wide, s);
            EXPECT_THROW((void)ex.count(rl::StateBatchView{static_cast<const u64*>(d_wide.data()), ids.size(), T.words(), 0},
                                        static_cast<const i32*>(d_ids.data())),
                         std::invalid_argument);
        }
    }
}

/// expand_async into buffers poisoned like host_expand's: the expansion and its status word.
Flat device_async(const cuda::ContextPtr& ctx, cuda::DeviceExpander& ex, const cuda::DeviceBuffer& d_rows,
                  const std::vector<i32>& ids, u64 W, u64 cap, u32 L, u32& status, const u32* live = nullptr)
{
    const cudaStream_t s = ex.stream();
    const u64 c = std::max<u64>(cap, 1), N = ids.size();
    const cuda::DeviceBuffer d_ids = to_device(ctx, ids, s);
    cuda::DeviceBuffer succ = to_device(ctx, std::vector<u64>(c * W, 0x5A5A5A5A5A5A5A5Aull), s);
    cuda::DeviceBuffer parent = to_device(ctx, std::vector<i32>(c, 0x5A5A5A5A), s);
    cuda::DeviceBuffer schema = to_device(ctx, std::vector<i32>(c, 0x5A5A5A5A), s);
    cuda::DeviceBuffer binding = to_device(ctx, std::vector<i32>(c * L, 0x5A5A5A5A), s);
    cuda::DeviceBuffer goal = to_device(ctx, std::vector<u8>(c, 0x5A), s);
    cuda::DeviceBuffer offsets(ctx, (N + 1) * sizeof(i32), s), word(ctx, sizeof(u32), s);
    cuda::DeviceBuffer hashes = to_device(ctx, std::vector<u64>(c, 0x5A5A5A5A5A5A5A5Aull), s);
    cuda::DeviceBuffer noops = to_device(ctx, std::vector<u8>(c, 0x5A), s);
    rl::Expansion x;
    x.capacity = cap;
    x.words = static_cast<u32>(W);
    x.succ_hash = static_cast<u64*>(hashes.data());
    x.noop = static_cast<u8*>(noops.data());
    x.label_width = L;
    x.succ = static_cast<u64*>(succ.data());
    x.parent = static_cast<i32*>(parent.data());
    x.schema = static_cast<i32*>(schema.data());
    x.binding = static_cast<i32*>(binding.data());
    x.goal = static_cast<u8*>(goal.data());
    x.offsets = static_cast<i32*>(offsets.data());
    const cuda::DeviceBuffer d_live = to_device(ctx, std::vector<u32>{live ? *live : 0}, s);
    ex.expand_async(rl::StateBatchView{static_cast<const u64*>(d_rows.data()), N, static_cast<u32>(W), 0},
                    static_cast<const i32*>(d_ids.data()), x, static_cast<u32*>(word.data()), {},
                    live ? static_cast<const u32*>(d_live.data()) : nullptr);
    Flat f;
    f.succ = to_host<u64>(succ.data(), c * W, s);
    f.hashes = to_host<u64>(hashes.data(), c, s);
    f.noops = to_host<u8>(noops.data(), c, s);
    f.parent = to_host<i32>(parent.data(), c, s);
    f.schema = to_host<i32>(schema.data(), c, s);
    f.binding = to_host<i32>(binding.data(), c * L, s);
    f.goal = to_host<u8>(goal.data(), c, s);
    f.offsets = to_host<i32>(offsets.data(), N + 1, s);
    status = to_host<u32>(word.data(), 1, s)[0];
    return f;
}

/// The rows below `n` of the asynchronous expansion equal the host's; the rows past them are zero successors.
void expect_async_equal(const Flat& d, const Flat& h, u64 n, u64 cap, u64 W, u32 L)
{
    ASSERT_EQ(d.offsets, h.offsets);
    auto prefix = [](const auto& v, u64 k) { return std::vector(v.begin(), v.begin() + static_cast<i64>(k)); };
    EXPECT_EQ(prefix(d.parent, n), prefix(h.parent, n));
    EXPECT_EQ(prefix(d.schema, n), prefix(h.schema, n));
    EXPECT_EQ(prefix(d.binding, n * L), prefix(h.binding, n * L));
    EXPECT_EQ(prefix(d.goal, n), prefix(h.goal, n));
    EXPECT_EQ(prefix(d.hashes, n), prefix(h.hashes, n));
    EXPECT_EQ(prefix(d.noops, n), prefix(h.noops, n));
    EXPECT_EQ(prefix(d.succ, n * W), prefix(h.succ, n * W));
    EXPECT_TRUE(std::all_of(d.succ.begin() + static_cast<i64>(n * W), d.succ.begin() + static_cast<i64>(cap * W),
                            [](u64 w) { return w == 0; }));
}

TEST(DeviceTableExpand, AsyncExpansionEqualsHostAndKeepsItsStatusOnTheDevice)
{
    SKIP_WITHOUT_GPU();
    auto ctx = context();
    u32 ran = 0;
    for (const Set& set : sets(TaskOptions::Atoms::Dense))
        for (const bool one : {false, true})
        {
            const rl::TaskTablePtr table = one ? rl::TaskTable::create(std::vector<TaskPtr>{set.tasks[0]}) : set.table;
            const rl::TaskTable& T = *table;
            SCOPED_TRACE(set.name + (one ? " (its first instance)" : ""));
            std::vector<u64> rows;
            std::vector<i32> ids;
            table_rows(T, 9, rows, ids);
            const u32 W = T.words(), L = std::max<u32>(1, T.label_width());
            cuda::DeviceExpander ex(ctx, table);
            if (!ex.async_unsupported(ids.size()).empty())
            {
                EXPECT_TRUE(ex.mode() == cuda::DeviceExpander::Mode::PerInstance || !one) << ex.async_unsupported(ids.size());
                continue;
            }
            ++ran;
            const cuda::DeviceBuffer d_rows = to_device(ctx, rows, ex.stream());
            const u64 total = host_expand(T, rows, ids, 1, L).total;
            for (const u64 cap : {total, total / 2})
            {
                const Flat h = host_expand(T, rows, ids, cap, L);
                u32 status = 0xFFFF;
                const Flat d = device_async(ctx, ex, d_rows, ids, W, cap, L, status);
                EXPECT_EQ(status, cap < total ? 1u : 0u);
                expect_async_equal(d, h, std::min(cap, total), cap, W, L);
            }
            for (const u32 count : {0u, static_cast<u32>(ids.size() / 2), static_cast<u32>(ids.size()),
                                    static_cast<u32>(ids.size() + 3)})
            {
                const u32 live = std::min(count, static_cast<u32>(ids.size()));
                const std::vector<u64> prefix(rows.begin(), rows.begin() + live * W);
                const std::vector<i32> prefix_ids(ids.begin(), ids.begin() + live);
                const u64 needed = host_expand(T, prefix, prefix_ids, 1, L).total;
                for (const u64 cap : {needed, needed ? needed - 1 : 0})
                {
                    Flat h = host_expand(T, prefix, prefix_ids, cap, L);
                    h.offsets.resize(ids.size() + 1, static_cast<i32>(needed));
                    std::vector<i32> padded_ids = ids;
                    std::fill(padded_ids.begin() + live, padded_ids.end(), static_cast<i32>(T.size()));
                    u32 status = 0xFFFF;
                    const Flat d = device_async(ctx, ex, d_rows, padded_ids, W, cap, L, status, &count);
                    EXPECT_EQ(status, cap < needed ? 1u : 0u);
                    expect_async_equal(d, h, std::min(cap, needed), cap, W, L);
                }
            }
            // an invalid task id: flagged, nothing written
            std::vector<i32> bad = ids;
            bad[1] = static_cast<i32>(T.size());
            u32 status = 0;
            const Flat d = device_async(ctx, ex, d_rows, bad, W, total, L, status);
            EXPECT_EQ(status & 2u, 2u);
            EXPECT_TRUE(std::all_of(d.succ.begin(), d.succ.end(), [](u64 w) { return w == 0; }));
            EXPECT_TRUE(std::all_of(d.schema.begin(), d.schema.end(), [](i32 v) { return v == 0x5A5A5A5A; }));
            // a count() and write() after it are unchanged
            u64 counted = 0;
            const cuda::DeviceBuffer d_ids = to_device(ctx, ids, ex.stream());
            expect_flat_equal(device_expand(ctx, ex, d_rows, d_ids, ids.size(), W, total, L, &counted),
                              host_expand(T, rows, ids, total, L));
            if (::testing::Test::HasFatalFailure())
                return;
        }
    EXPECT_GT(ran, 0u);
}

TEST(DeviceTableExpand, LivePrefixExcludesValidPaddingWithApplicableActions)
{
    SKIP_WITHOUT_GPU();
    auto ctx = context();
    const auto domain = frontend::Domain::from_string(
        "(define (domain toggle) (:requirements :strips) (:predicates (on ?x) (lit)) "
        "(:action flip :parameters (?x) :precondition (and) :effect (on ?x)) "
        "(:action light :parameters () :precondition (and) :effect (lit)))", "toggle.pddl");
    TaskOptions options;
    options.atoms = TaskOptions::Atoms::Dense;
    std::vector<TaskPtr> tasks;
    for (const std::string objects : {"o0 o1", "o0 o1 o2"})
        tasks.push_back(Task::create(*domain->instantiate_string(
            "(define (problem p) (:domain toggle) (:objects " + objects + ") (:init) (:goal (lit)))", "p.pddl"), options));
    const auto table = rl::TaskTable::create(std::move(tasks));
    const u32 W = table->words(), L = std::max<u32>(1, table->label_width());
    const std::vector<i32> ids{1, 0, 1, 0, 1, 0};
    const u32 N = static_cast<u32>(ids.size());
    const std::vector<u64> rows(N * W, 0);
    cuda::DeviceExpander ex(ctx, table);
    ASSERT_EQ(ex.mode(), cuda::DeviceExpander::Mode::Multi);
    ASSERT_TRUE(ex.async_unsupported(N).empty());
    const cuda::DeviceBuffer d_rows = to_device(ctx, rows, ex.stream());
    ASSERT_GT(host_expand(*table, rows, ids, 1, L).total, N);
    for (const u32 count : {0u, 1u, 2u, N, N + 3})
    {
        SCOPED_TRACE(count);
        const u32 live = std::min(count, N);
        const std::vector<u64> prefix(rows.begin(), rows.begin() + live * W);
        const std::vector<i32> prefix_ids(ids.begin(), ids.begin() + live);
        const u64 needed = host_expand(*table, prefix, prefix_ids, 1, L).total;
        for (const u64 cap : {needed, needed ? needed - 1 : 0})
        {
            Flat expected = host_expand(*table, prefix, prefix_ids, cap, L);
            expected.offsets.resize(N + 1, static_cast<i32>(needed));
            u32 status = 0xFFFF;
            const Flat actual = device_async(ctx, ex, d_rows, ids, W, cap, L, status, &count);
            EXPECT_EQ(status, cap < needed ? 1u : 0u);
            expect_async_equal(actual, expected, std::min(cap, needed), cap, W, L);
        }
    }
}

// ------------------------------------------------------------------------------------------------ envs

TEST(DeviceTableEnv, MixedBatchEqualsHost)
{
    SKIP_WITHOUT_GPU();
    auto ctx = context();
    for (const auto atoms : {TaskOptions::Atoms::Dense, TaskOptions::Atoms::Reachable})
        for (const Set& set : sets(atoms))
            for (const auto path : {cuda::DeviceEnv::Path::Auto, cuda::DeviceEnv::Path::General})
            {
                SCOPED_TRACE(set.name + atoms_name(atoms) + (path == cuda::DeviceEnv::Path::Auto ? " auto" : " general"));
                if (path == cuda::DeviceEnv::Path::Auto)
                {
                    const std::string why = cuda::DeviceEnv::fast_unsupported(*set.table, config(1));
                    const bool fast = set.name != "miconic-simpleadl";
                    EXPECT_EQ(why.empty(), fast) << why;
                }
                RunOptions r;
                r.rearrange = true;
                run_env(ctx, set.table, config(0x5eed + set.table->size()), path, r);
                if (::testing::Test::HasFatalFailure())
                    return;
            }
}

TEST(DeviceTableEnv, SampledInstancesEqualHost)
{
    // the env draws the instances of sampling resets and of the autoresets without next ids on the device
    // as on the host (rl::rng::instance_draw), uniform and weighted, on the fast and the general path, with goal masks
    // and rearranged rows
    SKIP_WITHOUT_GPU();
    auto ctx = context();
    for (const Set& set : sets(TaskOptions::Atoms::Dense))
    {
        const u32 I = set.table->size();
        const std::vector<u32> uniform = rl::uniform_thresholds(I);
        std::vector<double> weights(I, 1.0);  // instance 0 never, instance 1 three times as often as each other one
        weights[0] = 0.0;
        weights[1] = 3.0;
        const std::vector<u32> weighted = rl::instance_thresholds(weights);
        for (const std::vector<u32>* table : {&uniform, &weighted})
            for (const auto path : {cuda::DeviceEnv::Path::Auto, cuda::DeviceEnv::Path::General})
            {
                SCOPED_TRACE(set.name + (table == &uniform ? " uniform" : " weighted") +
                             (path == cuda::DeviceEnv::Path::Auto ? " auto" : " general"));
                rl::EnvConfig cfg = config(0x5a3e + I);
                RunOptions r;
                r.sampling = true;
                if (path == cuda::DeviceEnv::Path::Auto)
                    cfg.instance_thresholds = *table;
                else
                    r.thresholds = table;
                r.rearrange = true;
                r.goals = set.name != "miconic-simpleadl";  // goal axioms: no goal masks
                run_env(ctx, set.table, cfg, path, r);
                if (::testing::Test::HasFatalFailure())
                    return;
            }
    }
}

TEST(DeviceInstanceWeights, GiveTheHostsTables)
{
    // doubles and floats: random, over many orders of magnitude, equal, mostly zeros, subnormal; then invalid ones,
    // which leave the table and set value 32 of the error word
    SKIP_WITHOUT_GPU();
    auto ctx = context();
    const cuda::Stream s;
    const auto equal_tables = [&](const auto& weights)
    {
        using T = typename std::decay_t<decltype(weights)>::value_type;
        const u32 n = static_cast<u32>(weights.size());
        std::vector<u32> expected(n);
        rl::instance_thresholds(weights.data(), sizeof(T) == 8, n, expected.data());
        const cuda::DeviceBuffer w = to_device(ctx, weights, s);
        const cuda::DeviceBuffer table = to_device(ctx, std::vector<u32>(n, 7), s);
        const cuda::DeviceBuffer error = to_device(ctx, std::vector<u32>{0}, s);
        const cuda::DeviceBuffer scratch(ctx, cuda::envk::instance_thresholds_scratch(n), s);
        const auto launch = [&](const cuda::DeviceBuffer& from)
        {
            cuda::check(cuda::envk::launch_instance_thresholds(from.data(), sizeof(T) == 8, n,
                                                               static_cast<u32*>(table.data()), scratch.data(),
                                                               scratch.size(), static_cast<u32*>(error.data()), s),
                        "launch_instance_thresholds");
        };
        launch(w);
        ASSERT_EQ(to_host<u32>(table.data(), n, s), expected) << n << " weights";
        ASSERT_EQ(to_host<u32>(error.data(), 1, s).front(), 0u);
        auto bad = weights;
        for (const T value : {T(-1), std::numeric_limits<T>::infinity(), std::numeric_limits<T>::quiet_NaN(), T(0)})
        {
            if (value == T(0))
                std::fill(bad.begin(), bad.end(), T(0));
            else
                bad[n / 2] = value;
            const cuda::DeviceBuffer b = to_device(ctx, bad, s);
            upload(error.data(), std::vector<u32>{0}, s);
            launch(b);
            ASSERT_EQ(to_host<u32>(table.data(), n, s), expected);
            ASSERT_EQ(to_host<u32>(error.data(), 1, s).front(), 32u);
        }
        upload(error.data(), std::vector<u32>{0}, s);
        launch(w);  // the scratch holds nothing of the calls before
        ASSERT_EQ(to_host<u32>(table.data(), n, s), expected);
        ASSERT_EQ(to_host<u32>(error.data(), 1, s).front(), 0u);
    };
    std::mt19937_64 random(7);
    std::uniform_real_distribution<double> unit(0.0, 1.0);
    for (const u32 n : {1u, 2u, 3u, 64u, 1000u, 4096u, 100'003u})
        for (int kind = 0; kind < 5; ++kind)
        {
            SCOPED_TRACE("kind " + std::to_string(kind));
            std::vector<double> weights(n);
            std::vector<f32> single(n);
            for (u32 i = 0; i < n; ++i)
            {
                const double x = unit(random);
                switch (kind)
                {
                    case 0: weights[i] = x; break;
                    case 1: weights[i] = std::ldexp(x, static_cast<int>(random() % 240) - 120); break;
                    case 2: weights[i] = 1.0 / 3.0; break;
                    case 3: weights[i] = x < 0.2 ? x : 0.0; break;
                    default: weights[i] = static_cast<double>(random() % 9) * 1e-44; break;
                }
                single[i] = static_cast<f32>(weights[i]);
            }
            weights[n / 3] = single[n / 3] = std::max(single[n / 3], 3e-44f);
            equal_tables(weights);
            equal_tables(single);
            if (kind == 4)  // subnormal doubles
            {
                for (double& w : weights)
                    w = std::ldexp(w, -900);
                weights[n / 3] = 5e-324;
                equal_tables(weights);
            }
            if (::testing::Test::HasFatalFailure())
                return;
        }
}

TEST(DeviceTableEnv, InstanceWeightsInACapturedGraph)
{
    // a graph of [new weights, step, step] reads the weights that its replay finds: the host's calls with the same
    // weights; a replay with invalid ones draws from the distribution before
    SKIP_WITHOUT_GPU();
    auto ctx = context();
    for (const Set& set : sets(TaskOptions::Atoms::Dense))
    {
        rl::EnvConfig cfg = config(0x3e16);
        cfg.max_steps = {1};  // every step ends every episode
        const u32 I = set.table->size();
        cfg.instance_thresholds = rl::uniform_thresholds(I);
        if (!cuda::DeviceEnv::fast_unsupported(*set.table, cfg).empty())
            continue;
        SCOPED_TRACE(set.name);
        const std::vector<i32> ids(4 * I, 0);
        const cuda::Stream capture;  // outlives the env and the batch that run on it
        cuda::DeviceEnv env(ctx, set.table, cfg);
        rl::HostEnv host(set.table, cfg);
        HostEnvs h(*set.table, ids, false);
        DeviceEnvs d(ctx, env, ids, false);
        std::vector<u32> resets(ids.size(), 0);
        const cuda::DeviceBuffer d_resets = to_device(ctx, resets, d.s);
        h.b.reset_counts = resets.data();
        d.b.reset_counts = static_cast<u32*>(d_resets.data());
        host.reset(h.b, nullptr, h.out.count, false, true);
        env.reset(d.b, nullptr, d.out.count, false, true);
        const cuda::DeviceBuffer weights = to_device(ctx, std::vector<f32>(I, 1.0f), d.s);
        env.reserve(ids.size());  // the steps' scratch, sized before the capture
        cuda::check(cudaStreamSynchronize(d.s), "sync");
        env.set_stream(capture);
        d.s = capture;
        cudaGraph_t graph = nullptr;
        cuda::check(cudaStreamBeginCapture(capture, cudaStreamCaptureModeThreadLocal), "begin capture");
        env.set_instance_weights(weights.data(), false);
        env.step(d.b, d.out);
        env.step(d.b, d.out);
        cuda::check(cudaStreamEndCapture(capture, &graph), "end capture");
        cudaGraphExec_t exec = nullptr;
        cuda::check(cudaGraphInstantiate(&exec, graph, 0), "instantiate");
        for (u32 replay = 0; replay < 6; ++replay)
        {
            std::vector<f32> w(I, 0.0f);
            const bool invalid = replay == 3;
            w[replay % I] = 1.0f;
            w[(replay + 1) % I] += replay < 2 ? 0.0f : 0.5f;
            if (invalid)
                w[0] = -1.0f;
            upload(weights.data(), w, d.s);
            if (invalid)
            {
                EXPECT_THROW(host.set_instance_weights(w.data(), false), std::invalid_argument);
            }
            else
                host.set_instance_weights(w.data(), false);
            host.step(h.b, h.out);
            host.step(h.b, h.out);
            cuda::check(cudaGraphLaunch(exec, capture), "launch");
            expect_equal(d.snapshot(), h.v, static_cast<int>(replay));
            if (invalid)
            {
                EXPECT_THROW(env.check_errors(), std::invalid_argument);
            }
            EXPECT_NO_THROW(env.check_errors());
            ASSERT_EQ(to_host<u32>(d_resets.data(), ids.size(), d.s), resets);
            if (replay < 2)
            {
                EXPECT_EQ(h.v.task_ids, std::vector<i32>(ids.size(), static_cast<i32>(replay % I)));
            }
            if (::testing::Test::HasFatalFailure())
                break;
        }
        cuda::check(cudaGraphExecDestroy(exec), "destroy");
        cuda::check(cudaGraphDestroy(graph), "destroy");
        if (::testing::Test::HasFatalFailure())
            return;
    }
}

TEST(DeviceTableEnv, OrderNotSortedByKeyIsStale)
{
    // the rows rotated with the launch order left in place: a permutation of the rows whose positions no longer group
    // the instances, so the step's select reports it stale and the range launches take every position
    SKIP_WITHOUT_GPU();
    auto ctx = context();
    for (const Set& set : sets(TaskOptions::Atoms::Dense))
    {
        if (!cuda::DeviceEnv::fast_unsupported(*set.table, config(1)).empty())
            continue;
        SCOPED_TRACE(set.name);
        RunOptions r;
        r.rearrange = true;
        r.keep_order = true;
        r.steps = 20;
        run_env(ctx, set.table, config(0x0de4 + set.table->size()), cuda::DeviceEnv::Path::Auto, r);
        if (::testing::Test::HasFatalFailure())
            return;
    }
}

TEST(DeviceTableEnv, GoalsDeadEndsChunksAndStreams)
{
    SKIP_WITHOUT_GPU();
    auto ctx = context();
    for (const Set& set : sets(TaskOptions::Atoms::Dense))
    {
        if (set.name == "miconic-simpleadl")
            continue;  // goal axioms: per-env goal masks cannot express them
        for (const auto path : {cuda::DeviceEnv::Path::Auto, cuda::DeviceEnv::Path::General})
        {
            SCOPED_TRACE(set.name + (path == cuda::DeviceEnv::Path::Auto ? " auto" : " general"));
            rl::EnvConfig cfg = config(77);
            RunOptions r;
            r.goals = true;
            r.switch_stream = true;
            run_env(ctx, set.table, cfg, path, r);
            if (::testing::Test::HasFatalFailure())
                return;
            cfg.dead_end = rl::DeadEnd::None;
            cfg.autoreset = false;
            cfg.max_steps = instance_limits(set.table->size());
            r.goals = false;
            r.switch_stream = false;
            r.chunk_rows = 5;
            run_env(ctx, set.table, cfg, path, r);
            if (::testing::Test::HasFatalFailure())
                return;
            cfg.dead_end = rl::DeadEnd::NoSuccessors;
            cfg.dead_end_terminal = false;
            cfg.autoreset = true;
            run_env(ctx, set.table, cfg, path, r);
            if (::testing::Test::HasFatalFailure())
                return;
        }
    }
}

TEST(DeviceTableEnv, RankBitmapsOfLongSegmentsEqualHost)
{
    // gripper's pick and drop: sorted segments of up to 2 x 80 bindings, recorded in the count cache by the bitmaps of
    // their canonical ranks, so their picks read the cache: alone (gripper-80) and in the mixed table
    SKIP_WITHOUT_GPU();
    auto ctx = context();
    for (const Set& set : sets(TaskOptions::Atoms::Dense))
    {
        if (set.name != "gripper")
            continue;
        const rl::TaskTablePtr widest = rl::TaskTable::single(set.tasks.back());
        // a rank space of one bitmap word (gripper with 4 balls: 16 ranks) is not recorded: its picks search
        EXPECT_EQ(cuda::DeviceEnv(ctx, rl::TaskTable::single(set.tasks.front()), config(5)).cache_regions(), 0u);
        for (const rl::TaskTablePtr& table : {widest, set.table})
        {
            SCOPED_TRACE(table->size() == 1 ? "gripper-80" : "gripper set");
            {
                const cuda::DeviceEnv env(ctx, table, config(5));
                ASSERT_TRUE(env.fast());
                EXPECT_EQ(env.cache_regions(), 2u);  // pick and drop
            }
            RunOptions r;
            r.steps = 40;
            run_env(ctx, table, config(0xb17 + table->size()), cuda::DeviceEnv::Path::Auto, r);
            if (::testing::Test::HasFatalFailure())
                return;
        }
        // states written without refresh(): the bitmaps belong to other states, which the picks detect
        rl::EnvConfig cfg = config(9);
        cfg.max_steps = {0};
        cuda::DeviceEnv env(ctx, widest, cfg);
        const std::vector<i32> ids(64, 0);
        DeviceEnvs d(ctx, env, ids, false);
        env.reset(d.b, nullptr, static_cast<i32*>(d.count.data()));
        for (int t = 0; t < 6; ++t)
            env.step(d.b, d.out);
        EXPECT_NO_THROW(env.check_errors());
        std::vector<u64> other = to_host<u64>(d.states.data(), d.N * d.W, d.s);
        std::rotate(other.begin(), other.begin() + d.W, other.end());
        upload(d.states.data(), other, d.s);
        for (int t = 0; t < 4; ++t)
            env.step(d.b, d.out);
        EXPECT_THROW(env.check_errors(), std::logic_error);
        env.refresh(d.b, static_cast<i32*>(d.count.data()));
        env.step(d.b, d.out);
        EXPECT_NO_THROW(env.check_errors());
    }
}

TEST(DeviceTableEnv, TaskIdsAreChecked)
{
    SKIP_WITHOUT_GPU();
    auto ctx = context();
    const auto all = sets(TaskOptions::Atoms::Dense);
    ASSERT_FALSE(all.empty());
    const rl::TaskTablePtr& table = all[0].table;
    const u32 I = table->size();
    for (const auto path : {cuda::DeviceEnv::Path::Auto, cuda::DeviceEnv::Path::General})
    {
        cuda::DeviceEnv env(ctx, table, config(3), path);
        std::vector<i32> ids(16);
        for (u64 i = 0; i < ids.size(); ++i)
            ids[i] = static_cast<i32>(i % I);
        DeviceEnvs d(ctx, env, ids, false);
        rl::EnvBatch no_ids = d.b;
        no_ids.task_ids = nullptr;
        EXPECT_THROW(env.reset(no_ids), std::invalid_argument);
        env.reset(d.b);
        env.check_errors();
        // a next task id outside the table: reported, the row keeps its instance
        std::vector<i32> next(ids.size(), static_cast<i32>(I));
        upload(d.next.data(), next, d.s);
        const auto* next_ids = static_cast<const i32*>(d.next.data());
        bool raised = false;
        try
        {
            for (int t = 0; t < 12; ++t)
                env.step(d.b, d.out, {}, next_ids);
        }
        catch (const std::invalid_argument&)
        {
            raised = true;
        }
        EXPECT_EQ(raised, !env.fast());  // the general path synchronizes: a step raises what an earlier one flagged
        if (env.fast())
        {
            EXPECT_THROW(env.check_errors(), std::invalid_argument);
        }
        env.check_errors();  // reported once
        // a task id outside the table in reset
        ids[5] = -2;
        upload(d.task_ids.data(), ids, d.s);
        env.reset(d.b);
        EXPECT_THROW(env.check_errors(), std::invalid_argument);
    }
}

// ------------------------------------------------------------------------------------------------ wide tasks

namespace
{
/// A chain of n lights (with a few cross links): spread lights a linked light next to a lit one, dim darkens a lit
/// light and paint-k marks a lit light with color k (`colors` fluent unary predicates). 2n + colors x n fluent atoms
/// over n objects, so the sizes reach rows past 64 words, object bitsets past 8 words (plan::object_words' classes)
/// and instances past the device kernels' 2048 objects. Goal: light 1 lit (and of color 0).
TaskPtr lights(u32 n, u32 colors)
{
    std::string d = "(define (domain lights) (:requirements :strips :typing) (:types light) (:predicates (on ?x - light) "
                     "(off ?x - light) (linked ?x ?y - light)";
    for (u32 k = 0; k < colors; ++k)
        d += " (c" + std::to_string(k) + " ?x - light)";
    d += ") (:action spread :parameters (?x ?y - light) :precondition (and (on ?x) (linked ?x ?y) (off ?y)) :effect "
         "(and (on ?y) (not (off ?y)))) (:action dim :parameters (?x - light) :precondition (on ?x) :effect (and (off ?x) "
         "(not (on ?x))))";
    for (u32 k = 0; k < colors; ++k)
        d += " (:action paint-" + std::to_string(k) + " :parameters (?x - light) :precondition (on ?x) :effect (c" +
             std::to_string(k) + " ?x))";
    d += ")";
    std::string p = "(define (problem p) (:domain lights) (:objects";
    for (u32 i = 0; i < n; ++i)
        p += " l" + std::to_string(i);
    p += " - light) (:init (on l0)";
    for (u32 i = 1; i < n; ++i)
        p += " (off l" + std::to_string(i) + ")";
    for (u32 i = 0; i + 1 < n; ++i)
        p += " (linked l" + std::to_string(i) + " l" + std::to_string(i + 1) + ")";
    for (u32 i = 0; i < n; i += 5)
        p += " (linked l" + std::to_string(i) + " l" + std::to_string((i * 7 + 3) % n) + ")";
    p += std::string(") (:goal ") + (colors ? "(and (on l1) (c0 l1))" : "(on l1)") + "))";
    TaskOptions o;
    o.atoms = TaskOptions::Atoms::Reachable;
    return Task::create(*frontend::Domain::from_string(d, "lights.pddl")->instantiate_string(p, "p.pddl"), o);
}

struct WideTable
{
    std::string name;
    rl::TaskTablePtr table;
    cuda::DeviceExpander::Mode mode;
    bool fast;  // the env's fast path runs it
};

std::vector<WideTable> wide_tables()
{
    auto table = [](std::initializer_list<std::pair<u32, u32>> sizes)
    {
        std::vector<TaskPtr> tasks;
        for (const auto& [n, colors] : sizes)
            tasks.push_back(lights(n, colors));
        return rl::TaskTable::create(tasks);
    };
    using M = cuda::DeviceExpander::Mode;
    return {
        {"rows of 75 words", table({{300, 14}}), M::Single, true},
        {"object bitsets of 12 words", table({{700, 0}}), M::Single, true},
        {"object bitsets of 24 words, rows of 104", table({{1100, 4}}), M::Single, true},
        {"one pass over every width", table({{40, 4}, {300, 4}, {700, 4}, {1100, 4}}), M::Multi, true},
        {"an instance on the host", table({{40, 4}, {700, 4}, {2200, 4}, {300, 4}}), M::PerInstance, false},
        {"one instance on the host", table({{2200, 0}}), M::Host, false},
    };
}
}  // namespace

TEST(DeviceTableWide, ExpandEqualsHost)
{
    SKIP_WITHOUT_GPU();
    auto ctx = context();
    for (const WideTable& w : wide_tables())
    {
        SCOPED_TRACE(w.name);
        const rl::TaskTable& T = *w.table;
        std::vector<u64> rows;
        std::vector<i32> ids;
        table_rows(T, 4, rows, ids);
        const u32 W = T.words(), L = std::max<u32>(1, T.label_width());
        const u64 N = ids.size();
        const Flat full = host_expand(T, rows, ids, 1, L);
        cuda::DeviceExpander ex(ctx, w.table);
        EXPECT_EQ(ex.mode(), w.mode);
        const cudaStream_t s = ex.stream();
        const cuda::DeviceBuffer d_rows = to_device(ctx, rows, s);
        const cuda::DeviceBuffer d_ids = to_device(ctx, ids, s);
        for (const u64 chunk : {u64{0}, u64{3}})
            for (const auto launch : {cuda::BucketLaunch::Widest, cuda::BucketLaunch::PerBucket})
                for (const u64 cap : {full.total, full.total / 2})
                {
                    SCOPED_TRACE("chunk " + std::to_string(chunk) + (launch == cuda::BucketLaunch::Widest ? " widest" : " per bucket") +
                                 " capacity " + std::to_string(cap));
                    ex.set_chunk_rows(chunk);
                    ex.set_launch(launch);
                    const Flat h = host_expand(T, rows, ids, cap, L);
                    u64 total = 0;
                    const Flat d = device_expand(ctx, ex, d_rows, d_ids, N, W, cap, L, &total);
                    ASSERT_EQ(total, h.total);
                    expect_flat_equal(d, h);
                    if (::testing::Test::HasFatalFailure())
                        return;
                }
    }
}

TEST(DeviceTableWide, EnvEqualsHost)
{
    SKIP_WITHOUT_GPU();
    auto ctx = context();
    for (const WideTable& w : wide_tables())
        for (const auto path : {cuda::DeviceEnv::Path::Auto, cuda::DeviceEnv::Path::General})
        {
            SCOPED_TRACE(w.name + (path == cuda::DeviceEnv::Path::Auto ? " auto" : " general"));
            const std::string why = cuda::DeviceEnv::fast_unsupported(*w.table, config(1));
            EXPECT_EQ(why.empty(), w.fast) << why;
            RunOptions r;
            r.goals = true;
            r.rearrange = true;
            r.steps = 18;
            run_env(ctx, w.table, config(0x71de + w.table->size()), path, r);
            if (::testing::Test::HasFatalFailure())
                return;
        }
}

TEST(DeviceTableExpand, SaturatedScanKeepsCapacityStatusExactPastTheU32Boundary)
{
    SKIP_WITHOUT_GPU();
    const auto ctx = context();
    const auto stream = ctx->stream();
    constexpr u32 max = 0xFFFFFFFFu, capacity = 0x7FFFFFFFu;
    std::vector<std::vector<u32>> counts = {{capacity, 0}, {capacity, 1, 0}, {max, 0}, {max, 1, 0},
                                                 {0x80000000u, 0x80000000u, 7, 0}};
    std::vector<std::vector<u32>> prefixes = {{0, capacity}, {0, capacity, capacity + 1}, {0, max},
                                                   {0, max, max}, {0, 0x80000000u, max, max}};
    counts.emplace_back(2049, 0x200000u);
    counts.back().back() = 0;
    prefixes.emplace_back();
    u64 total = 0;
    for (const u32 count : counts.back())
    {
        prefixes.back().push_back(static_cast<u32>(std::min<u64>(total, max)));
        total += count;
    }
    for (u32 c = 0; c < counts.size(); ++c)
    {
        SCOPED_TRACE(c);
        const auto& input = counts[c];
        cuda::DeviceBuffer in(ctx, input.size() * sizeof(u32)), out(ctx, input.size() * sizeof(u32)),
            control(ctx, 4 * sizeof(u32)), scratch(ctx, cuda::lifted::scan_temp_bytes(input.size()));
        cuda::check(cudaMemcpyAsync(in.data(), input.data(), in.size(), cudaMemcpyHostToDevice, stream), "counts");
        auto* words = static_cast<u32*>(control.data());
        for (const bool valid : {true, false})
        {
            const u32 flags[] = {valid ? max : 0u, max, max, max};
            cuda::check(cudaMemcpyAsync(words, flags, sizeof(flags), cudaMemcpyHostToDevice, stream), "flags");
            cuda::check(cuda::lifted::launch_scan(static_cast<const u32*>(in.data()), static_cast<u32*>(out.data()),
                                                  input.size(), scratch.data(), scratch.size(), stream), "scan");
            cuda::check(cuda::lifted::launch_expansion_status(static_cast<const u32*>(out.data()) + input.size() - 1,
                                                              capacity, words, words + 1, words + 2, words + 3, stream),
                        "status");
            std::vector<u32> scanned(input.size());
            u32 status[4];
            cuda::check(cudaMemcpyAsync(scanned.data(), out.data(), out.size(), cudaMemcpyDeviceToHost, stream), "prefixes");
            cuda::check(cudaMemcpyAsync(status, words, sizeof(status), cudaMemcpyDeviceToHost, stream), "status");
            cuda::check(cudaStreamSynchronize(stream), "scan and status");
            EXPECT_EQ(scanned, prefixes[c]);
            const u32 overflow = c == 0 ? 0u : 1u;
            EXPECT_EQ(status[2], valid ? 1u : 0u);
            EXPECT_EQ(status[3], overflow | (valid ? 0u : 2u));
        }
    }
}

TEST(DeviceTableWide, LabelOnlySuccessorWindowsKeepTheirDigests)
{
    SKIP_WITHOUT_GPU();
    auto ctx = context();
    const cudaStream_t s = ctx->stream();
    for (const auto& task : {lights(20, 0), lights(300, 14)})
    {
        const auto table = rl::TaskTable::single(task);
        const u32 W = table->words(), L = std::max<u32>(table->label_width(), 1);
        std::vector<u64> rows(W, 0);
        const State initial = task->initial_state();
        std::copy(initial.words().begin(), initial.words().end(), rows.begin());
        const u64 total = host_expand(*table, rows, {0}, 0, L).total;
        const Flat expected = host_expand(*table, rows, {0}, total, L);
        const auto states = to_device(ctx, rows, s);
        cuda::ChunkGenerator gen(ctx, task, s);
        gen.begin({static_cast<const u64*>(states.data()), W, W, 1, rows.data(), W}, false, true);
        gen.views();
        gen.count();
        cuda::DeviceBuffer scratch(ctx, std::max<u64>(total * L * sizeof(u32), 1), s);
        cuda::DeviceBuffer error(ctx, sizeof(u32), s);
        for (u64 first = 0; first < total; first += 3)
        {
            const u64 n = std::min<u64>(3, total - first);
            cuda::DeviceBuffer hashes(ctx, n * sizeof(u64), s), noops(ctx, n, s);
            cuda::DeviceBuffer binding(ctx, n * L * sizeof(u32), s);
            cuda::lifted::Labels labels;
            labels.binding = static_cast<u32*>(binding.data());
            labels.capacity = first + n;
            labels.first = first;
            labels.label_width = L;
            labels.scratch = static_cast<u32*>(scratch.data());
            labels.scratch_rows = total;
            labels.scratch_indexed = 1;
            labels.error = static_cast<u32*>(error.data());
            cuda::check(cudaMemsetAsync(error.data(), 0, sizeof(u32), s), "memset");
            gen.write(labels, nullptr, W, nullptr, static_cast<u64*>(hashes.data()), static_cast<u8*>(noops.data()));
            EXPECT_EQ(to_host<u32>(error.data(), 1, s)[0], 0u);
            EXPECT_EQ(to_host<u64>(hashes.data(), n, s),
                      (std::vector<u64>(expected.hashes.begin() + first, expected.hashes.begin() + first + n)));
            EXPECT_EQ(to_host<u8>(noops.data(), n, s),
                      (std::vector<u8>(expected.noops.begin() + first, expected.noops.begin() + first + n)));
        }
    }
}

TEST(DeviceTableExpand, PaddingReportsCapacityOverflowBeforeDropping)
{
    SKIP_WITHOUT_GPU();
    auto ctx = context();
    const auto task = lights(20, 0);
    const u32 W = task->words();
    std::vector<u64> row(W, 0);
    const State initial = task->initial_state();
    std::copy(initial.words().begin(), initial.words().end(), row.begin());
    const auto states = to_device(ctx, row, ctx->stream());
    cuda::DeviceBuffer offsets(ctx, 2 * sizeof(i32), ctx->stream());
    cuda::DeviceExpander ex(ctx, rl::TaskTable::single(task));
    rl::Expansion flat;
    flat.words = W;
    flat.offsets = static_cast<i32*>(offsets.data());
    ex.expand({static_cast<const u64*>(states.data()), 1, W, 0}, nullptr, flat, {.drop_noops = true});
    ASSERT_GT(flat.generated, 0u);
    EXPECT_TRUE(flat.overflow());
    rl::PaddedExpansion padded;
    padded.k = 1;
    ex.pad(flat, 1, padded);
    EXPECT_TRUE(padded.overflow);
}
