// Device task-suite tests (GPU 0: CUDA_VISIBLE_DEVICES=0; they skip without a device): instances of several
// domains in one batch (rl/task_suite.hpp), on device, against the host over the suite (which equals each domain's
// table apart: tests/cpp/rl/test_suite.cpp), on suites of the table instance sets (tests/cpp/rl/table_instance_sets.hpp), dense
// and reachable slots:
//   - the device expand over a suite (cuda::SuiteExpander: one DeviceExpander per domain, in place over one run per
//     domain, or gathered and written at the batch rows: DeviceExpander::write with a RowMap, in each mode) equals
//     rl::expand byte for byte, flat (capacity clipping) and padded, for interleaved batches, batches grouped by
//     domain in either order, batches of one domain, single-instance domains, chunk sizes and bucket launches; task
//     ids outside the suite are reported;
//   - the debug check of launch orders (lifted::launch_check_order_keys) finds orders that are not stable sorts;
//   - the device env over a suite (cuda::DeviceEnv; the fast path: each domain's multi-instance kernels on its rows,
//     on a stream of its own; the general path: SuiteExpander) equals rl::HostEnv step by step: random and given
//     actions, truncation, autoresets into the rows' instances and into next_task_ids of other domains, per-env goals,
//     both dead-end modes, the batch's rows rearranged in the middle (a stale launch order), tiny chunks, a stream
//     switch; interleaved and grouped batches;
//   - the fast path over a suite captured into CUDA graphs and replayed equals the eager calls and the host;
//   - the steps' costs (rl::EnvConfig::costs) equal the host's on every path: constants, static functions, several
//     increases of total-cost, unit costs in another domain of the suite, and costs that depend on the state;
//   - which suites the fast path runs, and why not ("domain d (name): ...");
//   - axioms on the fast path (tests/data/pddl/linking: universal preconditions with implications and quantified goals,
//     compiled into axioms; tests/data/pddl/beacons: a recursive :derived predicate in preconditions of both signs and
//     in goals): the tables, tables of one instance and suites with them run on the fast path, step for step equal to
//     the general path and the host, eagerly and captured; goal queries; axioms beyond the device's evaluator are
//     refused by the name of their derived predicate.

#include "../cpp/support/wide_costs.hpp"
#include "env_harness.hpp"
#include "mymyr/cuda/generator.hpp"
#include "mymyr/cuda/lifted.hpp"
#include "mymyr/cuda/suite_expand.hpp"
#include "mymyr/rl/expand.hpp"
#include "mymyr/rl/row_goals.hpp"
#include "mymyr/rl/task_suite.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <filesystem>
#include <functional>
#include <map>
#include <numeric>
#include <set>
#include <string>
#include <vector>

using namespace mymyr;
using namespace mymyr::test;

namespace
{
struct NamedSuite
{
    std::string name;
    rl::TaskSuitePtr suite;
    bool fast = false;  // the fast path runs it (no domain with conditional effects or axioms beyond the device)
};

/// Suites of two and four domains, and one with conditional effects and goal axioms (the general path).
std::vector<NamedSuite> suites(TaskOptions::Atoms atoms)
{
    std::map<std::string, rl::TaskTablePtr> by;
    for (Set& s : sets(atoms))
        by[s.name] = s.table;
    std::vector<NamedSuite> out;
    for (const std::vector<std::string>& names : std::vector<std::vector<std::string>>{
             {"gripper", "blocks"}, {"miconic", "blocks", "gripper", "logistics"}, {"miconic-simpleadl", "gripper", "blocks"}})
    {
        std::vector<rl::TaskTablePtr> tables;
        std::string name;
        bool fast = true;
        for (const auto& n : names)
        {
            if (!by.count(n))
                return {};
            tables.push_back(by.at(n));
            name += (name.empty() ? "" : "+") + n;
            fast = fast && n != "miconic-simpleadl";
        }
        out.push_back({name + atoms_name(atoms), rl::TaskSuite::create(tables), fast});
    }
    return out;
}

/// Suites whose actions have costs: tolls between places (static function values that differ between the instances,
/// some negative; a sum as one or as two increases of total-cost; a constant), alone and beside a domain of unit costs;
/// with costs that depend on the state, by a condition or as the change of a metric over a fluent (`by_state`). The
/// conditional effects of a classical table leave the general path (`general`); a numeric table stays on the fast one.
struct CostSuite
{
    std::string name;
    rl::TaskSuitePtr suite;
    bool by_state = false;
    bool general = false;
};

std::vector<CostSuite> cost_suites(TaskOptions::Atoms atoms)
{
    TaskOptions options;
    options.atoms = atoms;
    auto table = [&](const std::string& domain, const std::string& facts, const std::string& metric, bool split)
    {
        const auto d = frontend::Domain::from_string(domain, "d.pddl");
        std::vector<TaskPtr> tasks;
        for (const int n : {5, 8, 3})
        {
            std::string objects, init, tolls;
            for (int i = 0; i < n; ++i)
            {
                const std::string a = " l" + std::to_string(i), b = " l" + std::to_string((i + 1) % n);
                objects += a;
                init += " (road" + a + b + ") (road" + b + a + ")";
                tolls += " (= (toll" + a + b + ") " + std::to_string(i * n - 6) + ".3) (= (toll" + b + a + ") 0." +
                         std::to_string(i + n) + ")";
            }
            const formalism::TaskData data = *d->instantiate_string(
                "(define (problem p) (:domain toll) (:objects" + objects + " - place) (:init (at l0)" + init + tolls +
                    " (= (base) " + std::to_string(n) + ") (= (total-cost) 0) " + facts + ") (:goal (at l" +
                    std::to_string(n / 2) + ")) " + metric + ")",
                "p.pddl");
            tasks.push_back(Task::create(split ? split_increases(data) : data, options));
        }
        return rl::TaskTable::create(tasks);
    };
    auto domain = [](const std::string& effect, const std::string& actions)
    {
        return "(define (domain toll) (:requirements :strips :typing :numeric-fluents :conditional-effects :action-costs)"
               " (:types place)"
               " (:predicates (at ?p - place) (road ?a ?b - place) (wet ?p - place))"
               " (:functions (total-cost) (toll ?a ?b - place) (base) (used))"
               " (:action go :parameters (?a ?b - place) :precondition (and (at ?a) (road ?a ?b))"
               "  :effect (and (not (at ?a)) (at ?b) " + effect + "))"
               " (:action wait :parameters (?a - place) :precondition (at ?a)"
               "  :effect (and (at ?a) (increase (total-cost) 0.1)))" + actions + ")";
    };
    const std::string sum = "(increase (total-cost) (+ (toll ?a ?b) (base)))", total = "(:metric minimize (total-cost))";
    const auto one = table(domain(sum, ""), "", total, false), two = table(domain(sum, ""), "", total, true);
    const auto rain = table(domain(sum + " (when (wet ?b) (increase (total-cost) 4))",
                                   " (:action rain :parameters (?p - place) :precondition (at ?p) :effect (wet ?p))"),
                            "", total, false);
    const auto metric = table(domain("(increase (used) (toll ?a ?b))", ""), "(= (used) 1)", "(:metric minimize (* 3 (used)))",
                              false);
    rl::TaskTablePtr unit;
    for (Set& s : sets(atoms))
        if (s.name == "blocks")
            unit = s.table;
    return {{"tolls", rl::TaskSuite::of(one)},
            {"two increases", rl::TaskSuite::of(two)},
            {"tolls+blocks", rl::TaskSuite::create({two, unit})},
            {"rain", rl::TaskSuite::of(rain), true, true},
            {"metric", rl::TaskSuite::of(metric), true},
            {"blocks+rain+tolls", rl::TaskSuite::create({unit, rain, one}), true, true}};
}

// ------------------------------------------------------------------------------------------------ expand

enum class Order
{
    Interleaved,  // round robin over the domains
    Grouped,      // domain by domain
    Reversed,     // domain by domain, the last first
    LastOnly,     // the last domain's rows alone
};

/// A batch over a suite: `per` rows of every instance of the domains (table_rows of each domain's table, at the suite's
/// width), in the order `o`; global ids.
void suite_rows(const rl::TaskSuite& S, u32 per, Order o, std::vector<u64>& out, std::vector<i32>& ids_out)
{
    const u32 D = S.num_domains(), W = S.words();
    std::vector<std::vector<u64>> rows(D);
    std::vector<std::vector<i32>> ids(D);
    for (u32 d = 0; d < D; ++d)
        table_rows(*S.table(d), per, rows[d], ids[d]);
    out.clear();
    ids_out.clear();
    auto put = [&](u32 d, u64 k)
    {
        const u32 Wd = S.table(d)->words();
        std::vector<u64> row(W, 0);
        std::copy_n(rows[d].begin() + static_cast<std::ptrdiff_t>(k * Wd), Wd, row.begin());
        out.insert(out.end(), row.begin(), row.end());
        ids_out.push_back(static_cast<i32>(S.global_id(d, static_cast<u32>(ids[d][k]))));
    };
    switch (o)
    {
        case Order::Interleaved:
        {
            std::vector<u64> next(D, 0);
            for (bool any = true; any;)
            {
                any = false;
                for (u32 d = 0; d < D; ++d)
                    if (next[d] < ids[d].size())
                    {
                        put(d, next[d]++);
                        any = true;
                    }
            }
            break;
        }
        case Order::Grouped:
            for (u32 d = 0; d < D; ++d)
                for (u64 k = 0; k < ids[d].size(); ++k)
                    put(d, k);
            break;
        case Order::Reversed:
            for (u32 d = D; d-- > 0;)
                for (u64 k = 0; k < ids[d].size(); ++k)
                    put(d, k);
            break;
        case Order::LastOnly:
            for (u64 k = 0; k < ids[D - 1].size(); ++k)
                put(D - 1, k);
            break;
    }
}

const char* order_name(Order o)
{
    switch (o)
    {
        case Order::Interleaved: return " interleaved";
        case Order::Grouped: return " grouped";
        case Order::Reversed: return " reversed";
        case Order::LastOnly: return " last domain only";
    }
    return "";
}

struct Flat
{
    std::vector<u64> succ, hashes, derived;
    std::vector<u8> noops;
    std::vector<i32> parent, schema, binding, offsets;
    std::vector<u8> goal;
    u64 total = 0, generated = 0;
    u32 words_needed = 0;
};

/// rl::expand into buffers poisoned past what it writes; DW > 0: with derived rows of DW words.
Flat host_expand(const rl::TaskSuite& S, const std::vector<u64>& rows, const std::vector<i32>& ids, u64 cap, u32 L,
                 u32 DW = 0)
{
    const u32 W = S.words();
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
    f.derived.assign(DW ? std::max<u64>(cap, 1) * DW : 0, 0x5A5A5A5A5A5A5A5Aull);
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
    x.derived = DW ? f.derived.data() : nullptr;
    x.derived_words = DW;
    rl::expand(S, rl::StateBatchView{rows.data(), N, W, 0}, ids.data(), x);
    f.total = x.total;
    f.generated = x.generated;
    f.words_needed = x.words_needed;
    return f;
}

/// write() of the counted batch into buffers poisoned like host_expand's.
Flat device_write(const cuda::ContextPtr& ctx, cuda::SuiteExpander& ex, u64 N, u32 W, u64 cap, u32 L, u32 DW = 0)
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
    cuda::DeviceBuffer derived = to_device(ctx, std::vector<u64>(DW ? c * DW : 1, 0x5A5A5A5A5A5A5A5Aull), s);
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
    x.derived = DW ? static_cast<u64*>(derived.data()) : nullptr;
    x.derived_words = DW;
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
    if (DW)
        f.derived = to_host<u64>(derived.data(), c * DW, s);
    f.total = x.total;
    f.generated = x.generated;
    f.words_needed = x.words_needed;
    return f;
}

void expect_flat_equal(const Flat& d, const Flat& h)
{
    ASSERT_EQ(d.total, h.total);
    ASSERT_EQ(d.generated, h.generated);
    ASSERT_EQ(d.words_needed, h.words_needed);
    ASSERT_EQ(d.offsets, h.offsets);
    ASSERT_EQ(d.parent, h.parent);
    ASSERT_EQ(d.schema, h.schema);
    ASSERT_EQ(d.binding, h.binding);
    ASSERT_EQ(d.succ, h.succ);
    ASSERT_EQ(d.hashes, h.hashes);
    ASSERT_EQ(d.noops, h.noops);
    ASSERT_EQ(d.goal, h.goal);
    ASSERT_EQ(d.derived, h.derived);
}

// ------------------------------------------------------------------------------------------------ envs

template<class T>
std::vector<T> permuted(const std::vector<T>& v, const std::vector<u64>& perm, u64 width)
{
    std::vector<T> out(v.size());
    for (u64 k = 0; k < perm.size(); ++k)
        std::copy_n(v.begin() + static_cast<std::ptrdiff_t>(perm[k] * width), width,
                    out.begin() + static_cast<std::ptrdiff_t>(k * width));
    return out;
}

template<class T>
void permute_host(std::vector<T>& v, const std::vector<u64>& perm, u64 width)
{
    const std::vector<T> p = permuted(v, perm, width);
    std::copy(p.begin(), p.end(), v.begin());
}

template<class T>
void permute_device(cuda::DeviceBuffer& d, u64 N, u64 width, const std::vector<u64>& perm, cudaStream_t s)
{
    if (width == 0)
        return;
    upload(d.data(), permuted(to_host<T>(d.data(), N * width, s), perm, width), s);
}

/// Global ids of a batch of N rows: the domains interleaved (every instance in turn), or grouped by domain.
std::vector<i32> batch_ids(const rl::TaskSuite& S, u64 N, bool grouped)
{
    const u32 I = S.size();
    std::vector<i32> ids(N);
    for (u64 k = 0; k < N; ++k)
        ids[k] = static_cast<i32>((k * 5 + k / I) % I);
    if (grouped)
        std::stable_sort(ids.begin(), ids.end(), [&](i32 a, i32 b)
                         { return S.domain_of(static_cast<u32>(a)) < S.domain_of(static_cast<u32>(b)); });
    return ids;
}

struct RunOptions
{
    bool goals = false;
    bool rearrange = false;
    bool switch_stream = false;
    bool grouped = false;
    u64 chunk_rows = 0;
    int steps = 36;
    bool crosses = true;  // over several domains some row restarts in another one
};

/// Steps a batch over a suite on the host and on the device side by side and compares every step. Every fourth step
/// restarts finished rows in next_task_ids that cross the domains.
void run_env(const cuda::ContextPtr& ctx, const rl::TaskSuitePtr& suite, const rl::EnvConfig& cfg,
             cuda::DeviceEnv::Path path, const RunOptions& r)
{
    const rl::TaskSuite& S = *suite;
    const u32 I = S.size(), W = S.words();
    const std::vector<i32> ids = batch_ids(S, 4 * I + 5, r.grouped);
    const u64 N = ids.size();
    const cuda::Stream other;
    cuda::DeviceEnv env(ctx, suite, cfg, path);
    rl::HostEnv host(suite, cfg);
    for (u32 i = 0; i < I; ++i)
        ASSERT_EQ(env.initial_count(i), host.initial_count(i));
    if (r.chunk_rows)
        env.set_chunk_rows(r.chunk_rows);
    HostEnvs h(S, ids, r.goals, cfg.costs);
    DeviceEnvs d(ctx, env, ids, r.goals);
    host.reset(h.b, nullptr, h.out.count);
    env.reset(d.b, nullptr, d.out.count);
    if (r.goals)
    {
        custom_goals(h.v, W);
        upload(d.gpos.data(), h.v.gpos, d.s);
        upload(d.gneg.data(), h.v.gneg, d.s);
        host.refresh(h.b, h.out.count);  // goal masks written directly: the at_goal flags
        env.refresh(d.b, d.out.count);
    }
    u64 crossed = 0;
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
            std::vector<u64> perm(N);
            for (u64 k = 0; k < N; ++k)
                perm[k] = (k + 3) % N;
            permute_host(h.v.states, perm, W);
            permute_host(h.v.task_ids, perm, 1);
            permute_host(h.v.steps, perm, 1);
            permute_host(h.v.draws, perm, 1);
            permute_host(h.v.count, perm, 1);
            permute_host(h.v.at_goal, perm, 1);
            permute_host(h.v.episode_return, perm, 1);
            permute_host(h.v.episode_over, perm, 1);
            if (cfg.costs)
                permute_host(h.v.episode_cost, perm, 1);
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
            if (cfg.costs)
                permute_device<f32>(d.episode_cost, N, 1, perm, d.s);
            permute_device<u32>(d.counts, N, d.C, perm, d.s);
            permute_device<u64>(d.views, N, d.V, perm, d.s);
            if (r.goals)
            {
                permute_device<u64>(d.gpos, N, W, perm, d.s);
                permute_device<u64>(d.gneg, N, W, perm, d.s);
            }
        }
        const bool given = t % 3 == 2, curriculum = t % 4 == 1;
        const std::vector<i64> act = actions(h.v.count, t);
        std::vector<i32> next(N);
        for (u64 i = 0; i < N; ++i)
            next[i] = static_cast<i32>((i * 7 + static_cast<u64>(t)) % I);
        if (given)
            upload(d.action.data(), act, d.s);
        if (curriculum)
            upload(d.next.data(), next, d.s);
        const std::vector<i32> before = h.v.task_ids;
        env.step(d.b, d.out, rl::Actions{given ? static_cast<const i64*>(d.action.data()) : nullptr},
                 curriculum ? static_cast<const i32*>(d.next.data()) : nullptr);
        host.step(h.b, h.out, rl::Actions{given ? act.data() : nullptr}, curriculum ? next.data() : nullptr);
        env.check_errors();
        expect_equal(d.snapshot(), h.v, t);
        if (::testing::Test::HasFatalFailure())
            break;
        for (u64 i = 0; i < N; ++i)
            crossed += S.domain_of(static_cast<u32>(before[i])) != S.domain_of(static_cast<u32>(h.v.task_ids[i])) ? 1 : 0;
    }
    if (S.num_domains() > 1 && r.crosses)
    {
        EXPECT_GT(crossed, 0u);  // some rows restarted in another domain
    }
    other.synchronize();
}

/// A CUDA graph of the work that `record` enqueues on stream s, captured in global mode.
class Graph
{
public:
    Graph(cudaStream_t s, const std::function<void()>& record)
    {
        cuda::check(cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal), "cudaStreamBeginCapture");
        try
        {
            record();
        }
        catch (...)
        {
            cudaGraph_t g = nullptr;
            (void)cudaStreamEndCapture(s, &g);
            if (g)
                (void)cudaGraphDestroy(g);
            throw;
        }
        cuda::check(cudaStreamEndCapture(s, &m_graph), "cudaStreamEndCapture");
        cuda::check(cudaGraphInstantiate(&m_exec, m_graph, 0), "cudaGraphInstantiate");
    }
    ~Graph()
    {
        if (m_exec)
            (void)cudaGraphExecDestroy(m_exec);
        if (m_graph)
            (void)cudaGraphDestroy(m_graph);
    }
    Graph(const Graph&) = delete;
    Graph& operator=(const Graph&) = delete;

    void launch(cudaStream_t s) const { cuda::check(cudaGraphLaunch(m_exec, s), "cudaGraphLaunch"); }

private:
    cudaGraph_t m_graph = nullptr;
    cudaGraphExec_t m_exec = nullptr;
};

/// Steps a batch over a suite three ways, K steps at a time: a captured graph of K steps replayed (random steps, given
/// actions, autoresets into next_task_ids across the domains at the last step), the same steps on another env eagerly,
/// and rl::HostEnv; compares all three after every replay. Every fifth replay is preceded by a graph of reset and
/// refresh.
void run_graph(const cuda::ContextPtr& ctx, const rl::TaskSuitePtr& suite, const rl::EnvConfig& cfg, bool goals, u32 K,
               bool grouped)
{
    const rl::TaskSuite& S = *suite;
    const u32 I = S.size(), W = S.words();
    const std::vector<i32> ids = batch_ids(S, std::max<u64>(4 * I + 3, 67), grouped);
    const u64 N = ids.size();
    const int replays = 12;
    const cuda::Stream cs, other;
    cuda::DeviceEnv ge(ctx, suite, cfg, cuda::DeviceEnv::Path::Fast), ee(ctx, suite, cfg, cuda::DeviceEnv::Path::Fast);
    rl::HostEnv host(suite, cfg);
    EXPECT_TRUE(ge.capture_unsupported().empty()) << ge.capture_unsupported();
    ge.set_stream(cs);
    HostEnvs h(S, ids, goals, cfg.costs);
    DeviceEnvs g(ctx, ge, ids, goals), e(ctx, ee, ids, goals);
    cuda::DeviceBuffer g_act(ctx, K * N * 8, g.s), g_next(ctx, K * N * 4, g.s), e_act(ctx, K * N * 8, e.s),
        e_next(ctx, K * N * 4, e.s), g_mask(ctx, N, g.s), e_mask(ctx, N, e.s);
    host.reset(h.b, nullptr, h.out.count);
    ge.reset(g.b, nullptr, g.out.count);
    ee.reset(e.b, nullptr, e.out.count);
    if (goals)
    {
        custom_goals(h.v, W);
        upload(g.gpos.data(), h.v.gpos, g.s);
        upload(g.gneg.data(), h.v.gneg, g.s);
        upload(e.gpos.data(), h.v.gpos, e.s);
        upload(e.gneg.data(), h.v.gneg, e.s);
        host.refresh(h.b, h.out.count);  // goal masks written directly: the at_goal flags
        ge.refresh(g.b, g.out.count);
        ee.refresh(e.b, e.out.count);
    }
    ge.reserve(N);
    const auto steps = [&](cuda::DeviceEnv& env, DeviceEnvs& d, const cuda::DeviceBuffer& act,
                           const cuda::DeviceBuffer& next) {
        for (u32 k = 0; k < K; ++k)
            env.step(d.b, d.out,
                     rl::Actions{k % 3 == 1 ? static_cast<const i64*>(act.data()) + u64{k} * N : nullptr},
                     k + 1 == K ? static_cast<const i32*>(next.data()) + u64{k} * N : nullptr);
    };
    const Graph step_graph(cs, [&] { steps(ge, g, g_act, g_next); });
    const Graph reset_graph(cs, [&] {
        ge.reset(g.b, static_cast<const u8*>(g_mask.data()), g.out.count, goals);
        ge.refresh(g.b, g.out.count);
    });
    for (int r = 0; r < replays; ++r)
    {
        SCOPED_TRACE("replay " + std::to_string(r));
        if (r % 5 == 4)
        {
            std::vector<u8> mask(N);
            for (u64 i = 0; i < N; ++i)
                mask[i] = (i + static_cast<u64>(r)) % 2;
            upload(g_mask.data(), mask, g.s);
            upload(e_mask.data(), mask, e.s);
            host.reset(h.b, mask.data(), h.out.count, goals);
            reset_graph.launch(g.s);
            ee.reset(e.b, static_cast<const u8*>(e_mask.data()), e.out.count, goals);
            ee.refresh(e.b, e.out.count);
        }
        std::vector<i64> act(K * N, 0);
        std::vector<i32> next(K * N, 0);
        for (u32 k = 0; k < K; ++k)
        {
            const int t = r * static_cast<int>(K) + static_cast<int>(k);
            const std::vector<i64> a = actions(h.v.count, t);
            std::copy(a.begin(), a.end(), act.begin() + static_cast<std::ptrdiff_t>(u64{k} * N));
            for (u64 i = 0; i < N; ++i)
                next[u64{k} * N + i] = static_cast<i32>((i * 7 + static_cast<u64>(t)) % I);
            host.step(h.b, h.out, rl::Actions{k % 3 == 1 ? act.data() + u64{k} * N : nullptr},
                      k + 1 == K ? next.data() + u64{k} * N : nullptr);
        }
        upload(g_act.data(), act, g.s);
        upload(g_next.data(), next, g.s);
        upload(e_act.data(), act, e.s);
        upload(e_next.data(), next, e.s);
        const cudaStream_t rs = r % 3 == 2 ? other.get() : cs.get();
        if (rs != cs.get())
            cuda::stream_wait(rs, cs);
        step_graph.launch(rs);
        if (rs != cs.get())
            cuda::stream_wait(cs, rs);
        ee.set_launch(r % 2 ? cuda::BucketLaunch::PerBucket : cuda::BucketLaunch::Widest);
        ee.set_chunk_rows(r % 2 ? 7 : 0);
        steps(ee, e, e_act, e_next);
        ge.check_errors();
        ee.check_errors();
        expect_equal(g.snapshot(), h.v, r);
        expect_equal(e.snapshot(), h.v, r);
        if (::testing::Test::HasFatalFailure())
            break;
    }
    cuda::check(cudaStreamSynchronize(cs), "sync");
    cuda::check(cudaStreamSynchronize(other), "sync");
}
}  // namespace

// ------------------------------------------------------------------------------------------------ expand

TEST(DeviceTaskSuiteExpand, SuiteEqualsHost)
{
    SKIP_WITHOUT_GPU();
    auto ctx = context();
    for (const auto atoms : {TaskOptions::Atoms::Dense, TaskOptions::Atoms::Reachable})
    {
        const auto all = suites(atoms);
        ASSERT_EQ(all.size(), 3u);
        for (const NamedSuite& ns : all)
        {
            const rl::TaskSuite& S = *ns.suite;
            cuda::Stream other;  // (a stream the expander ran on must outlive its scratch)
            cuda::SuiteExpander ex(ctx, ns.suite);
            for (const Order o : {Order::Interleaved, Order::Grouped, Order::Reversed, Order::LastOnly})
            {
                SCOPED_TRACE(ns.name + order_name(o));
                std::vector<u64> rows;
                std::vector<i32> ids;
                suite_rows(S, 6, o, rows, ids);
                const u32 W = S.words(), L = std::max<u32>(1, S.label_width()) + 1;  // a column of -1 padding more
                const u64 N = ids.size();
                const Flat full = host_expand(S, rows, ids, 1, L);
                const cudaStream_t s = ex.stream();
                const cuda::DeviceBuffer d_rows = to_device(ctx, rows, s);
                const cuda::DeviceBuffer d_ids = to_device(ctx, ids, s);
                const rl::StateBatchView in{static_cast<const u64*>(d_rows.data()), N, W, 0};
                for (const u64 chunk : {u64{0}, u64{7}})
                    for (const auto launch : {cuda::BucketLaunch::Widest, cuda::BucketLaunch::PerBucket})
                        for (const u64 cap : {full.total, full.total / 2, u64{0}})
                        {
                            SCOPED_TRACE("chunk " + std::to_string(chunk) +
                                         (launch == cuda::BucketLaunch::Widest ? " widest" : " per bucket") +
                                         " capacity " + std::to_string(cap));
                            ex.set_chunk_rows(chunk);
                            ex.set_launch(launch);
                            const Flat h = host_expand(S, rows, ids, cap, L);
                            ASSERT_EQ(ex.count(in, static_cast<const i32*>(d_ids.data())), h.total);
                            expect_flat_equal(device_write(ctx, ex, N, W, cap, L), h);
                            if (::testing::Test::HasFatalFailure())
                                return;
                        }
                // a second write() of the counted batch equals the first; after a stream switch the batch is counted
                // again
                {
                    SCOPED_TRACE("rewrite");
                    const Flat h = host_expand(S, rows, ids, full.total, L);
                    expect_flat_equal(device_write(ctx, ex, N, W, full.total, L), h);
                    ex.set_stream(other.get());
                    EXPECT_THROW((void)device_write(ctx, ex, N, W, full.total, L), std::logic_error);
                    (void)ex.count(in, static_cast<const i32*>(d_ids.data()));
                    expect_flat_equal(device_write(ctx, ex, N, W, full.total, L), h);
                    ex.set_stream(nullptr);
                    ex.set_chunk_rows(0);
                    if (::testing::Test::HasFatalFailure())
                        return;
                }
                // the padded view on the device equals rl::pad's
                {
                    const Flat h = host_expand(S, rows, ids, full.total, L);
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
            other.synchronize();
        }
    }
}

/// Gathered domains write at their batch rows (DeviceExpander::write with a RowMap) in every mode: a Multi table's
/// successor kernel puts the rows there, single-instance domains (Single) and tables with conditional effects
/// (PerInstance) expand into scratch and scatter; each domain's offsets come first (DeviceExpander::offsets). Suites with single-instance
/// domains, interleaved and reversed, against the host.
TEST(DeviceTaskSuiteExpand, MappedWritesOfEveryModeEqualHost)
{
    SKIP_WITHOUT_GPU();
    auto ctx = context();
    for (const auto atoms : {TaskOptions::Atoms::Dense, TaskOptions::Atoms::Reachable})
    {
        std::map<std::string, Set> by;
        for (Set& s : sets(atoms))
            by[s.name] = s;
        ASSERT_TRUE(by.count("gripper") && by.count("blocks") && by.count("miconic") && by.count("miconic-simpleadl"));
        const rl::TaskSuitePtr suite = rl::TaskSuite::create({rl::TaskTable::single(by.at("gripper").tasks[3]),
                                                              by.at("blocks").table,
                                                              rl::TaskTable::single(by.at("miconic").tasks[4]),
                                                              by.at("miconic-simpleadl").table});
        const rl::TaskSuite& S = *suite;
        cuda::SuiteExpander ex(ctx, suite);
        ASSERT_EQ(ex.domain(0).mode(), cuda::DeviceExpander::Mode::Single);
        ASSERT_EQ(ex.domain(1).mode(), cuda::DeviceExpander::Mode::Multi);
        ASSERT_EQ(ex.domain(3).mode(), cuda::DeviceExpander::Mode::PerInstance);
        for (const Order o : {Order::Interleaved, Order::Reversed})
        {
            SCOPED_TRACE(std::string(atoms_name(atoms)) + order_name(o));
            std::vector<u64> rows;
            std::vector<i32> ids;
            suite_rows(S, 7, o, rows, ids);
            const u32 W = S.words(), L = std::max<u32>(1, S.label_width()) + 2;
            const u64 N = ids.size();
            const Flat full = host_expand(S, rows, ids, 1, L);
            const cudaStream_t s = ex.stream();
            const cuda::DeviceBuffer d_rows = to_device(ctx, rows, s);
            const cuda::DeviceBuffer d_ids = to_device(ctx, ids, s);
            const rl::StateBatchView in{static_cast<const u64*>(d_rows.data()), N, W, 0};
            for (const u64 chunk : {u64{0}, u64{5}})
                for (const u64 cap : {full.total, full.total / 3, u64{0}})
                {
                    SCOPED_TRACE("chunk " + std::to_string(chunk) + " capacity " + std::to_string(cap));
                    ex.set_chunk_rows(chunk);
                    const Flat h = host_expand(S, rows, ids, cap, L);
                    ASSERT_EQ(ex.count(in, static_cast<const i32*>(d_ids.data())), h.total);
                    expect_flat_equal(device_write(ctx, ex, N, W, cap, L), h);
                    if (::testing::Test::HasFatalFailure())
                        return;
                }
            ex.set_chunk_rows(0);
        }
    }
}

TEST(DeviceTaskSuiteExpand, TaskIdsAndRowsAreChecked)
{
    SKIP_WITHOUT_GPU();
    auto ctx = context();
    const auto all = suites(TaskOptions::Atoms::Dense);
    ASSERT_FALSE(all.empty());
    const rl::TaskSuite& S = *all[0].suite;
    std::vector<u64> rows;
    std::vector<i32> ids;
    suite_rows(S, 2, Order::Interleaved, rows, ids);
    cuda::SuiteExpander ex(ctx, all[0].suite);
    const cudaStream_t s = ex.stream();
    const cuda::DeviceBuffer d_rows = to_device(ctx, rows, s);
    const rl::StateBatchView in{static_cast<const u64*>(d_rows.data()), ids.size(), S.words(), 0};
    EXPECT_THROW((void)ex.count(in, nullptr), std::invalid_argument);
    for (const i32 bad : {static_cast<i32>(S.size()), -1})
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
            EXPECT_NE(std::string(e.what()).find("outside the suite's"), std::string::npos) << e.what();
        }
    }
    // a row with bits past its instance's slots (a state of another domain's width)
    const cuda::DeviceBuffer d_ids = to_device(ctx, ids, s);
    std::vector<u64> wide = rows;
    u64 r = 0;
    while (S.task(static_cast<u32>(ids[r]))->atoms().fluent_slots() >= 64 * S.words())
        ++r;
    wide[r * S.words() + S.words() - 1] |= u64{1} << 63;
    const cuda::DeviceBuffer d_wide = to_device(ctx, wide, s);
    EXPECT_THROW((void)ex.count(rl::StateBatchView{static_cast<const u64*>(d_wide.data()), ids.size(), S.words(), 0},
                                static_cast<const i32*>(d_ids.data())),
                 std::invalid_argument);
}

// ------------------------------------------------------------------------------------------------ envs

TEST(DeviceTaskSuiteEnv, FastPathPerDomain)
{
    SKIP_WITHOUT_GPU();
    auto ctx = context();
    for (const auto atoms : {TaskOptions::Atoms::Dense, TaskOptions::Atoms::Reachable})
        for (const NamedSuite& ns : suites(atoms))
        {
            SCOPED_TRACE(ns.name);
            const std::string why = cuda::DeviceEnv::fast_unsupported(*ns.suite, config(1));
            EXPECT_EQ(why.empty(), ns.fast) << why;
            if (!ns.fast)
            {
                EXPECT_EQ(why.rfind("domain ", 0), 0u) << why;
                EXPECT_THROW(cuda::DeviceEnv(ctx, ns.suite, config(1), cuda::DeviceEnv::Path::Fast), std::invalid_argument);
                continue;
            }
            cuda::DeviceEnv env(ctx, ns.suite, config(1));
            EXPECT_TRUE(env.fast());
            EXPECT_EQ(env.suite(), ns.suite);
            EXPECT_EQ(env.words(), ns.suite->words());
            EXPECT_EQ(env.label_width(), ns.suite->label_width());
            EXPECT_GE(env.cache_schemas(), ns.suite->max_schemas() + 2);  // the counts, then the launch order
            EXPECT_TRUE(env.capture_unsupported().empty());
        }
}

TEST(DeviceTaskSuiteEnv, SuiteEqualsHost)
{
    SKIP_WITHOUT_GPU();
    auto ctx = context();
    for (const auto atoms : {TaskOptions::Atoms::Dense, TaskOptions::Atoms::Reachable})
        for (const NamedSuite& ns : suites(atoms))
            for (const auto path : {cuda::DeviceEnv::Path::Auto, cuda::DeviceEnv::Path::General})
                for (const bool grouped : {false, true})
                {
                    SCOPED_TRACE(ns.name + (path == cuda::DeviceEnv::Path::Auto ? " auto" : " general") +
                                 (grouped ? " grouped" : " interleaved"));
                    RunOptions r;
                    r.rearrange = true;
                    r.grouped = grouped;
                    run_env(ctx, ns.suite, config(0x5eed + ns.suite->size()), path, r);
                    if (::testing::Test::HasFatalFailure())
                        return;
                }
}

TEST(DeviceTaskSuiteEnv, GoalsDeadEndsChunksAndStreams)
{
    SKIP_WITHOUT_GPU();
    auto ctx = context();
    for (const NamedSuite& ns : suites(TaskOptions::Atoms::Dense))
    {
        if (!ns.fast)
            continue;  // goal axioms: per-env goal masks cannot express them
        for (const auto path : {cuda::DeviceEnv::Path::Auto, cuda::DeviceEnv::Path::General})
        {
            SCOPED_TRACE(ns.name + (path == cuda::DeviceEnv::Path::Auto ? " auto" : " general"));
            rl::EnvConfig cfg = config(77);
            RunOptions r;
            r.goals = true;
            r.switch_stream = true;
            run_env(ctx, ns.suite, cfg, path, r);
            if (::testing::Test::HasFatalFailure())
                return;
            cfg.dead_end = rl::DeadEnd::None;
            cfg.autoreset = false;
            cfg.max_steps = instance_limits(ns.suite->size());
            r.goals = false;
            r.switch_stream = false;
            r.chunk_rows = 5;
            r.steps = 20;
            {
                // without autoresets no row changes its domain
                const rl::TaskSuite& S = *ns.suite;
                const std::vector<i32> ids = batch_ids(S, 4 * S.size() + 5, false);
                cuda::DeviceEnv env(ctx, ns.suite, cfg, path);
                rl::HostEnv host(ns.suite, cfg);
                env.set_chunk_rows(5);
                HostEnvs h(S, ids, false);
                DeviceEnvs d(ctx, env, ids, false);
                host.reset(h.b, nullptr, h.out.count);
                env.reset(d.b, nullptr, d.out.count);
                for (int t = 0; t < 20; ++t)
                {
                    host.step(h.b, h.out);
                    env.step(d.b, d.out);
                    env.check_errors();
                    expect_equal(d.snapshot(), h.v, t);
                    if (::testing::Test::HasFatalFailure())
                        return;
                }
            }
            cfg.dead_end = rl::DeadEnd::NoSuccessors;
            cfg.dead_end_terminal = false;
            cfg.autoreset = true;
            run_env(ctx, ns.suite, cfg, path, r);
            if (::testing::Test::HasFatalFailure())
                return;
        }
    }
}

namespace
{
/// The fast path's cached launch order of a batch over a suite (the count cache's last two columns: the row at each
/// position, the position of each row) is a permutation of the rows with its inverse, grouped by domain, each
/// instance's rows one run in batch order.
void expect_launch_order(const rl::TaskSuite& S, const DeviceEnvs& d)
{
    const u64 N = d.N, C = d.C, col = C - 2;
    const std::vector<u32> counts = to_host<u32>(d.counts.data(), N * C, d.s);
    const std::vector<i32> ids = to_host<i32>(d.task_ids.data(), N, d.s);
    std::vector<u8> placed(N, 0), closed(S.size(), 0);
    u32 domain = 0, inst = ~u32{0}, prev = 0;
    for (u64 j = 0; j < N; ++j)
    {
        const u32 r = counts[j * C + col];
        ASSERT_LT(r, N) << "position " << j;
        ASSERT_FALSE(placed[r]) << "row " << r << " at two positions";
        placed[r] = 1;
        ASSERT_EQ(counts[u64{r} * C + col + 1], j) << "row " << r;
        const auto g = static_cast<u32>(ids[r]);
        ASSERT_GE(S.domain_of(g), domain) << "position " << j << ": the rows are not grouped by domain";
        domain = S.domain_of(g);
        if (g != inst)
        {
            ASSERT_FALSE(closed[g]) << "position " << j << ": instance " << g << "'s rows are not one run";
            if (inst != ~u32{0})
                closed[inst] = 1;
            inst = g;
        }
        else
            ASSERT_GT(r, prev) << "position " << j << ": instance " << g << "'s rows out of batch order";
        prev = r;
    }
}
}  // namespace

/// lifted::launch_check_order_keys (the debug builds' check after every launch order) passes launch_order's orders
/// and finds orders that are not a stable sort by key: two rows of one key swapped, rows of two keys swapped, a stale
/// inverse.
TEST(DeviceTaskSuiteLaunchOrder, CheckFindsOrdersThatAreNotStableSorts)
{
    SKIP_WITHOUT_GPU();
    auto ctx = context();
    const cuda::Stream st;
    const cudaStream_t s = st.get();
    namespace lifted = cuda::lifted;
    const u32 I = 7, K = 4;
    const std::vector<u32> key{3, 0, 2, 3, 1, 0, 9};  // instance 6's key past the count: sorts as K - 1
    for (const u64 n : {u64{300}, u64{5000}})
    {
        SCOPED_TRACE("n " + std::to_string(n));
        std::vector<u32> inst(n);
        for (u64 i = 0; i < n; ++i)  // every 11th row's task id outside [0, I): key 0
            inst[i] = i % 11 == 4 ? I + 2 : static_cast<u32>((i * 3 + i / 5) % I);
        const auto key_of = [&](u32 r) { return inst[r] < I ? std::min(key[inst[r]], K - 1) : 0u; };
        const cuda::DeviceBuffer dinst = to_device(ctx, inst, s), dkey = to_device(ctx, key, s);
        const lifted::OrderKeys keys{static_cast<const u32*>(dkey.data()), K};
        const u64 tb = lifted::order_temp_bytes(n);
        cuda::DeviceBuffer temp(ctx, tb, s), order(ctx, n * 4, s), pos(ctx, n * 4, s), bad(ctx, 4, s);
        const auto* di = static_cast<const u32*>(dinst.data());
        ASSERT_EQ(lifted::launch_order(di, I, keys, n, temp.data(), tb, static_cast<u32*>(order.data()),
                                       static_cast<u32*>(pos.data()), 1, s),
                  cudaSuccess);
        std::vector<u32> o = to_host<u32>(order.data(), n, s), p = to_host<u32>(pos.data(), n, s);
        std::vector<u32> want(n);
        std::iota(want.begin(), want.end(), 0u);
        std::stable_sort(want.begin(), want.end(), [&](u32 a, u32 b) { return key_of(a) < key_of(b); });
        ASSERT_EQ(o, want);
        const auto checked = [&](const std::vector<u32>& ord, const std::vector<u32>& ps)
        {
            upload(order.data(), ord, s);
            upload(pos.data(), ps, s);
            cuda::check(cudaMemsetAsync(bad.data(), 0, 4, s), "memset");
            cuda::check(lifted::launch_check_order_keys(di, I, keys, n, static_cast<const u32*>(order.data()),
                                                        static_cast<const u32*>(pos.data()), 1,
                                                        static_cast<u32*>(bad.data()), s),
                        "launch_check_order_keys");
            return to_host<u32>(bad.data(), 1, s)[0];
        };
        EXPECT_EQ(checked(o, p), 0u);
        // two positions swapped (and the inverse with them): of one key (not stable), of two keys (not sorted)
        for (const bool same : {true, false})
        {
            u64 j = 0;
            while (j + 1 < n && (key_of(o[j]) == key_of(o[j + 1])) != same)
                ++j;
            ASSERT_LT(j + 1, n);
            std::vector<u32> o2 = o, p2 = p;
            std::swap(o2[j], o2[j + 1]);
            p2[o2[j]] = static_cast<u32>(j);
            p2[o2[j + 1]] = static_cast<u32>(j + 1);
            EXPECT_EQ(checked(o2, p2), 1u) << (same ? "one key" : "two keys");
        }
        std::vector<u32> p3 = p;  // a stale inverse
        p3[o[n / 2]] = static_cast<u32>(n / 2 + 1);
        EXPECT_EQ(checked(o, p3), 1u);
    }
}

TEST(DeviceTaskSuiteEnv, LaunchOrderGroupsTheRowsByDomain)
{
    SKIP_WITHOUT_GPU();
    auto ctx = context();
    for (const NamedSuite& ns : suites(TaskOptions::Atoms::Dense))
    {
        if (!ns.fast)
            continue;
        const rl::TaskSuite& S = *ns.suite;
        const u32 I = S.size();
        // one tile of the counting sort, and several (lifted::launch_order)
        for (const u64 n : {u64{67}, u64{1500}})
            for (const bool grouped : {false, true})
            {
                SCOPED_TRACE(ns.name + " " + std::to_string(n) + (grouped ? " grouped" : " interleaved"));
                const std::vector<i32> ids = batch_ids(S, n, grouped);
                cuda::DeviceEnv env(ctx, ns.suite, config(5), cuda::DeviceEnv::Path::Fast);
                DeviceEnvs d(ctx, env, ids, false);
                ASSERT_GE(d.C, S.max_schemas() + 2);  // the counts (and recorded keys), then the launch order's two
                env.reset(d.b, nullptr, d.out.count);
                {
                    SCOPED_TRACE("reset");
                    expect_launch_order(S, d);
                }
                env.refresh(d.b, d.out.count);
                {
                    SCOPED_TRACE("refresh");
                    expect_launch_order(S, d);
                }
                // autoresets (truncation after 9 steps) into next task ids of other domains regroup the rows
                std::vector<i32> next(n);
                for (u64 i = 0; i < n; ++i)
                    next[i] = static_cast<i32>((i * 7 + 3) % I);
                upload(d.next.data(), next, d.s);
                for (int t = 0; t < 10; ++t)
                    env.step(d.b, d.out, {}, static_cast<const i32*>(d.next.data()));
                env.check_errors();
                {
                    SCOPED_TRACE("steps with next_task_ids");
                    expect_launch_order(S, d);
                }
                if (::testing::Test::HasFatalFailure())
                    return;
            }
    }
}

/// The costs of the steps on every path equal the host's (tests/cpp/rl/test_env.cpp: the host's equal the sums of the
/// effects), and never decide the path; suites of the label mode, which reads the costs from the given labels, are in
/// tests/python/test_rl_costs.py.
TEST(DeviceTaskSuiteEnv, StepCostsEqualHost)
{
    SKIP_WITHOUT_GPU();
    const auto ctx = context();
    for (const auto atoms : {TaskOptions::Atoms::Dense, TaskOptions::Atoms::Reachable})
        for (const CostSuite& c : cost_suites(atoms))
        {
            rl::EnvConfig cfg = config(0xc057);
            cfg.max_steps = instance_limits(c.suite->size());
            const std::string why = cuda::DeviceEnv::fast_unsupported(*c.suite, cfg);
            cfg.costs = true;
            EXPECT_EQ(cuda::DeviceEnv::fast_unsupported(*c.suite, cfg), why) << c.name;
            EXPECT_EQ(why.empty(), !c.general) << c.name << ": " << why;
            EXPECT_EQ(rl::StepCosts(c.suite).needs_state(), c.by_state) << c.name;
            for (const auto path : {cuda::DeviceEnv::Path::Auto, cuda::DeviceEnv::Path::General})
                for (const bool autoreset : {true, false})
                {
                    SCOPED_TRACE(c.name + atoms_name(atoms) + (path == cuda::DeviceEnv::Path::Auto ? " auto" : " general") +
                                 (autoreset ? "" : " manual"));
                    cfg.autoreset = autoreset;
                    RunOptions r;
                    r.steps = 24;
                    r.rearrange = autoreset && !c.suite->numeric_words();
                    r.crosses = autoreset;
                    run_env(ctx, c.suite, cfg, path, r);
                    if (::testing::Test::HasFatalFailure())
                        return;
                }
            if (!c.general)
            {
                cfg.autoreset = true;
                run_graph(ctx, c.suite, cfg, false, 3, false);
            }
        }
}

TEST(DeviceTaskSuiteEnv, TaskIdsAreChecked)
{
    SKIP_WITHOUT_GPU();
    auto ctx = context();
    const auto all = suites(TaskOptions::Atoms::Dense);
    ASSERT_FALSE(all.empty());
    const rl::TaskSuitePtr& suite = all[0].suite;
    const u32 I = suite->size();
    for (const auto path : {cuda::DeviceEnv::Path::Auto, cuda::DeviceEnv::Path::General})
    {
        cuda::DeviceEnv env(ctx, suite, config(3), path);
        std::vector<i32> ids(16);
        for (u64 i = 0; i < ids.size(); ++i)
            ids[i] = static_cast<i32>(i % I);
        DeviceEnvs d(ctx, env, ids, false);
        env.reset(d.b);
        env.check_errors();
        std::vector<i32> next(ids.size(), static_cast<i32>(I));
        upload(d.next.data(), next, d.s);
        const auto* next_ids = static_cast<const i32*>(d.next.data());
        try
        {
            // the general path synchronizes in its steps: a step raises what an earlier one flagged
            for (int t = 0; t < 12; ++t)
                env.step(d.b, d.out, {}, next_ids);
            env.check_errors();
            ADD_FAILURE() << "a next task id outside the suite was not reported";
        }
        catch (const std::invalid_argument& e)
        {
            EXPECT_NE(std::string(e.what()).find("outside the suite's"), std::string::npos) << e.what();
        }
        env.check_errors();
        ids[5] = -2;
        upload(d.task_ids.data(), ids, d.s);
        env.reset(d.b);
        EXPECT_THROW(env.check_errors(), std::invalid_argument);
    }
}

TEST(DeviceTaskSuiteEnv, CapturedStepsEqualEagerAndHost)
{
    SKIP_WITHOUT_GPU();
    auto ctx = context();
    for (const NamedSuite& ns : suites(TaskOptions::Atoms::Dense))
    {
        if (!ns.fast)
            continue;
        for (const bool grouped : {false, true})
        {
            SCOPED_TRACE(ns.name + (grouped ? " grouped" : " interleaved"));
            run_graph(ctx, ns.suite, config(0x9a + ns.suite->size()), false, 3, grouped);
            if (::testing::Test::HasFatalFailure())
                return;
            rl::EnvConfig cfg = config(31);
            cfg.dead_end = rl::DeadEnd::NoSuccessors;
            cfg.dead_end_terminal = false;
            run_graph(ctx, ns.suite, cfg, true, 4, grouped);
            if (::testing::Test::HasFatalFailure())
                return;
        }
    }
}

// ------------------------------------------------------------------------------------------------ axioms

namespace
{
/// The table of the problems p*.pddl (sorted) of fixture domain tests/data/pddl/<dir>.
rl::TaskTablePtr fixture_table(const std::string& dir, TaskOptions::Atoms atoms)
{
    const std::filesystem::path d = std::filesystem::path(MYMYR_TEST_DATA_DIR) / "pddl" / dir;
    std::vector<std::filesystem::path> problems;
    for (const auto& e : std::filesystem::directory_iterator(d))
        if (e.path().filename().string().rfind('p', 0) == 0 && e.path().extension() == ".pddl")
            problems.push_back(e.path());
    std::sort(problems.begin(), problems.end());
    TaskOptions o;
    o.atoms = atoms;
    const auto domain = frontend::Domain::from_file(d / "domain.pddl");
    std::vector<TaskPtr> tasks;
    for (const auto& p : problems)
        tasks.push_back(Task::create(*domain->instantiate_file(p), o));
    return rl::TaskTable::create(std::move(tasks));
}

/// Rows of the first `cap` states of each instance of the suite in breadth-first order (every state of the fixtures'
/// instances: goal states among them), at the suite's width; ids[r] is row r's instance (global id).
void reachable_rows(const rl::TaskSuite& S, u32 cap, std::vector<u64>& rows, std::vector<i32>& ids)
{
    const u32 W = S.words();
    for (u32 d = 0; d < S.num_domains(); ++d)
    {
        const rl::TaskTable& T = *S.table(d);
        const u32 Wd = T.words();
        for (u32 i = 0; i < T.size(); ++i)
        {
            const Task& task = *T.task(i);
            const WorkspaceLease lease = task.workspace();
            Successors& succ = lease->successors();
            std::vector<std::vector<u64>> queue{T.instance(i).init};
            std::set<std::vector<u64>> seen{queue[0]};
            std::vector<u64> tmp;
            for (u64 k = 0; k < queue.size() && queue.size() < cap; ++k)
            {
                const std::vector<u64> cur = queue[k];
                succ.prepare(StateView{cur.data(), Wd, nullptr, 0});
                succ.generate<false>(
                    [&](u32, const ObjectId*, const Delta& delta) -> bool
                    {
                        const u32 n = apply_delta(cur.data(), Wd, delta, tmp);
                        std::vector<u64> row(Wd, 0);
                        std::copy_n(tmp.begin(), std::min(n, Wd), row.begin());
                        if (queue.size() < cap && seen.insert(row).second)
                            queue.push_back(std::move(row));
                        return true;
                    },
                    false, true);
            }
            for (const auto& q : queue)
            {
                rows.insert(rows.end(), q.begin(), q.end());
                rows.insert(rows.end(), W - Wd, u64{0});
                ids.push_back(static_cast<i32>(S.global_id(d, i)));
            }
        }
    }
}

/// Suites with axioms: the linking and beacons tables, a table of one instance of each, the suite of both, and a suite
/// with a domain without axioms.
std::vector<NamedSuite> axiom_suites(TaskOptions::Atoms atoms)
{
    const rl::TaskTablePtr linking = fixture_table("linking", atoms), beacons = fixture_table("beacons", atoms);
    std::vector<NamedSuite> out;
    const std::string an = atoms_name(atoms);
    out.push_back({"linking" + an, rl::TaskSuite::of(linking), true});
    out.push_back({"beacons" + an, rl::TaskSuite::of(beacons), true});
    out.push_back({"linking #2" + an, rl::TaskSuite::of(rl::TaskTable::create({linking->task(2)})), true});
    out.push_back({"beacons #1" + an, rl::TaskSuite::of(rl::TaskTable::create({beacons->task(1)})), true});
    out.push_back({"linking+beacons" + an, rl::TaskSuite::create({linking, beacons}), true});
    std::map<std::string, rl::TaskTablePtr> by;
    for (Set& s : sets(atoms))
        by[s.name] = s.table;
    if (by.count("gripper"))
        out.push_back({"beacons+gripper+linking" + an, rl::TaskSuite::create({beacons, by.at("gripper"), linking}), true});
    return out;
}
}  // namespace

TEST(DeviceTaskSuiteEnv, AxiomsRunOnTheFastPath)
{
    SKIP_WITHOUT_GPU();
    auto ctx = context();
    for (const auto atoms : {TaskOptions::Atoms::Dense, TaskOptions::Atoms::Reachable})
        for (const NamedSuite& ns : axiom_suites(atoms))
        {
            SCOPED_TRACE(ns.name);
            bool axioms = false, derived_goal = false;
            for (u32 g = 0; g < ns.suite->size(); ++g)
            {
                axioms = axioms || ns.suite->task(g)->has_axioms();
                derived_goal = derived_goal || ns.suite->task(g)->compiled().goal.uses_derived;
            }
            EXPECT_TRUE(axioms);
            EXPECT_TRUE(derived_goal);
            const std::string why = cuda::DeviceEnv::fast_unsupported(*ns.suite, config(1));
            EXPECT_TRUE(why.empty()) << why;
            cuda::DeviceEnv env(ctx, ns.suite, config(1));
            EXPECT_TRUE(env.fast());
            EXPECT_TRUE(env.capture_unsupported().empty()) << env.capture_unsupported();
            for (u32 g = 0; g < ns.suite->size(); ++g)
                EXPECT_EQ(env.initial_count(g), rl::HostEnv(ns.suite, config(1)).initial_count(g));
        }
}

TEST(DeviceTaskSuiteEnv, AxiomsEqualGeneralPathAndHost)
{
    SKIP_WITHOUT_GPU();
    auto ctx = context();
    for (const auto atoms : {TaskOptions::Atoms::Dense, TaskOptions::Atoms::Reachable})
        for (const NamedSuite& ns : axiom_suites(atoms))
            for (const auto path : {cuda::DeviceEnv::Path::Fast, cuda::DeviceEnv::Path::General})
            {
                SCOPED_TRACE(ns.name + (path == cuda::DeviceEnv::Path::Fast ? " fast" : " general"));
                RunOptions r;
                r.rearrange = true;
                r.steps = 40;
                run_env(ctx, ns.suite, config(0xa1 + ns.suite->size()), path, r);
                if (::testing::Test::HasFatalFailure())
                    return;
                r.rearrange = false;
                r.switch_stream = true;
                r.grouped = true;
                r.chunk_rows = 5;
                rl::EnvConfig cfg = config(0xa2);
                cfg.dead_end_terminal = false;
                run_env(ctx, ns.suite, cfg, path, r);
                if (::testing::Test::HasFatalFailure())
                    return;
            }
}

TEST(DeviceTaskSuiteEnv, AxiomsCapturedStepsEqualEagerAndHost)
{
    SKIP_WITHOUT_GPU();
    auto ctx = context();
    for (const NamedSuite& ns : axiom_suites(TaskOptions::Atoms::Dense))
        for (const bool grouped : {false, true})
        {
            SCOPED_TRACE(ns.name + (grouped ? " grouped" : " interleaved"));
            run_graph(ctx, ns.suite, config(0x9b + ns.suite->size()), false, 3, grouped);
            if (::testing::Test::HasFatalFailure())
                return;
            rl::EnvConfig cfg = config(37);
            cfg.dead_end = rl::DeadEnd::NoSuccessors;
            cfg.dead_end_terminal = false;
            run_graph(ctx, ns.suite, cfg, false, 4, grouped);
            if (::testing::Test::HasFatalFailure())
                return;
        }
}

// The goal query of the fast path closes the rows' derived atoms on the device: equal to the host's goal test on
// the reachable states of every instance (up to 256 each), and to the at_goal flags of refresh().
TEST(DeviceTaskSuiteEnv, AxiomGoalQueriesEqualHost)
{
    SKIP_WITHOUT_GPU();
    auto ctx = context();
    for (const NamedSuite& ns : axiom_suites(TaskOptions::Atoms::Dense))
    {
        SCOPED_TRACE(ns.name);
        const rl::TaskSuite& S = *ns.suite;
        std::vector<u64> rows;
        std::vector<i32> ids;
        reachable_rows(S, 256, rows, ids);
        const u64 N = ids.size();
        std::vector<u8> want(N);
        rl::row_goals(S, rl::StateBatchView{rows.data(), N, S.words(), S.words(), 0}, ids.data(), nullptr,
                      {.holds = want.data()});
        EXPECT_GT(std::count(want.begin(), want.end(), u8{1}), 0);
        cuda::DeviceEnv env(ctx, ns.suite, config(3), cuda::DeviceEnv::Path::Fast);
        DeviceEnvs d(ctx, env, ids, false);
        upload(d.states.data(), rows, d.s);
        cuda::DeviceBuffer got(ctx, N, d.s);
        env.goal(d.b, static_cast<u8*>(got.data()));
        EXPECT_EQ(to_host<u8>(got.data(), N, d.s), want);
        env.refresh(d.b, d.out.count);
        env.check_errors();
        EXPECT_EQ(to_host<u8>(d.at_goal.data(), N, d.s), want);
    }
}

// Tables of several instances with axioms within the device's evaluator expand in Multi mode (mapped at their batch
// rows in a suite): the successors, labels, digests, derived words and goal flags (goals over derived atoms) equal the
// host's on the reachable states of every instance, in chunks, clipped at a capacity and, for a table, without waiting
// (expand_async: rows past the total zero).
TEST(DeviceTaskSuiteExpand, AxiomTablesExpandInMultiModeEqualHost)
{
    SKIP_WITHOUT_GPU();
    auto ctx = context();
    for (const auto atoms : {TaskOptions::Atoms::Dense, TaskOptions::Atoms::Reachable})
        for (const NamedSuite& ns : axiom_suites(atoms))
        {
            SCOPED_TRACE(ns.name);
            const rl::TaskSuite& S = *ns.suite;
            cuda::SuiteExpander ex(ctx, ns.suite);
            for (u32 d = 0; d < S.num_domains(); ++d)
            {
                if (S.table(d)->size() > 1)
                {
                    EXPECT_EQ(ex.domain(d).mode(), cuda::DeviceExpander::Mode::Multi) << S.domain_name(d);
                }
            }
            std::vector<u64> rows;
            std::vector<i32> ids;
            reachable_rows(S, 48, rows, ids);
            const u32 W = S.words(), L = std::max<u32>(1, S.label_width()) + 1, DW = S.derived_words() + 1;
            const u64 N = ids.size();
            const cudaStream_t s = ex.stream();
            const cuda::DeviceBuffer d_rows = to_device(ctx, rows, s);
            const cuda::DeviceBuffer d_ids = to_device(ctx, ids, s);
            const rl::StateBatchView in{static_cast<const u64*>(d_rows.data()), N, W, 0};
            const Flat full = host_expand(S, rows, ids, 1, L, DW);
            ASSERT_GT(full.total, 0u);
            for (const u64 chunk : {u64{0}, u64{7}})
                for (const u64 cap : {full.total, full.total / 3})
                {
                    SCOPED_TRACE("chunk " + std::to_string(chunk) + " capacity " + std::to_string(cap));
                    ex.set_chunk_rows(chunk);
                    const Flat h = host_expand(S, rows, ids, cap, L, DW);
                    if (cap == full.total)
                    {
                        EXPECT_GT(std::count(h.goal.begin(), h.goal.end(), u8{1}), 0);
                    }
                    ASSERT_EQ(ex.count(in, static_cast<const i32*>(d_ids.data())), h.total);
                    expect_flat_equal(device_write(ctx, ex, N, W, cap, L, DW), h);
                    if (::testing::Test::HasFatalFailure())
                        return;
                }
            ex.set_chunk_rows(0);
            if (S.num_domains() != 1 || S.table(0)->size() == 1)
                continue;
            // without waiting: the capacity past the total
            ASSERT_TRUE(ex.async_unsupported(N).empty()) << ex.async_unsupported(N);
            const Flat h = host_expand(S, rows, ids, full.total, L, DW);
            const u64 cap = full.total + 5;
            cuda::DeviceBuffer succ(ctx, cap * W * 8, s), parent(ctx, cap * 4, s), schema(ctx, cap * 4, s),
                binding(ctx, cap * L * 4, s), goal = to_device(ctx, std::vector<u8>(cap, 0x5A), s), offsets(ctx, (N + 1) * 4, s),
                hashes(ctx, cap * 8, s), noops(ctx, cap, s),
                derived = to_device(ctx, std::vector<u64>(cap * DW, 0x5A5A5A5A5A5A5A5Aull), s), status(ctx, 4, s);
            rl::Expansion x;
            x.capacity = cap;
            x.words = W;
            x.label_width = L;
            x.succ = static_cast<u64*>(succ.data());
            x.parent = static_cast<i32*>(parent.data());
            x.schema = static_cast<i32*>(schema.data());
            x.binding = static_cast<i32*>(binding.data());
            x.goal = static_cast<u8*>(goal.data());
            x.offsets = static_cast<i32*>(offsets.data());
            x.succ_hash = static_cast<u64*>(hashes.data());
            x.noop = static_cast<u8*>(noops.data());
            x.derived = static_cast<u64*>(derived.data());
            x.derived_words = DW;
            ex.expand_async(in, static_cast<const i32*>(d_ids.data()), x, static_cast<u32*>(status.data()));
            EXPECT_EQ(to_host<u32>(status.data(), 1, s)[0], 0u);
            const u64 T = h.total;
            auto head = []<class T>(std::vector<T> v, u64 n) { v.resize(n); return v; };
            EXPECT_EQ(to_host<i32>(offsets.data(), N + 1, s), h.offsets);
            const std::vector<u64> ds = to_host<u64>(succ.data(), cap * W, s), dd = to_host<u64>(derived.data(), cap * DW, s);
            const std::vector<u8> dg = to_host<u8>(goal.data(), cap, s);
            EXPECT_EQ(head(ds, T * W), h.succ);
            EXPECT_EQ(head(dd, T * DW), h.derived);
            EXPECT_EQ(head(dg, T), h.goal);
            EXPECT_EQ(head(to_host<i32>(parent.data(), cap, s), T), h.parent);
            EXPECT_EQ(head(to_host<i32>(schema.data(), cap, s), T), h.schema);
            EXPECT_EQ(head(to_host<i32>(binding.data(), cap * L, s), T * L), h.binding);
            EXPECT_EQ(head(to_host<u64>(hashes.data(), cap, s), T), h.hashes);
            EXPECT_EQ(head(to_host<u8>(noops.data(), cap, s), T), h.noops);
            EXPECT_TRUE(std::all_of(ds.begin() + static_cast<std::ptrdiff_t>(T * W), ds.end(), [](u64 w) { return w == 0; }));
            EXPECT_TRUE(std::all_of(dd.begin() + static_cast<std::ptrdiff_t>(T * DW), dd.end(), [](u64 w) { return w == 0; }));
            EXPECT_TRUE(std::all_of(dg.begin() + static_cast<std::ptrdiff_t>(T), dg.end(), [](u8 g) { return g == 0; }));
        }
}

// Axioms the device does not evaluate (a body beyond the kernels' matcher depth) keep the general path, and the
// reason names the derived predicate.
TEST(DeviceTaskSuiteEnv, AxiomsBeyondTheDeviceAreRefusedByName)
{
    SKIP_WITHOUT_GPU();
    const std::string domain = R"((define (domain chain)
  (:requirements :strips :derived-predicates :existential-preconditions :negative-preconditions)
  (:predicates (step ?a ?b) (marked ?a) (long-chain))
  (:derived (long-chain)
    (exists (?a ?b ?c ?d ?e ?f ?g ?h ?i ?j ?k ?l ?m ?n ?o ?p ?q)
      (and (step ?a ?b) (step ?b ?c) (step ?c ?d) (step ?d ?e) (step ?e ?f) (step ?f ?g) (step ?g ?h) (step ?h ?i)
           (step ?i ?j) (step ?j ?k) (step ?k ?l) (step ?l ?m) (step ?m ?n) (step ?n ?o) (step ?o ?p) (step ?p ?q)
           (marked ?a) (marked ?q))))
  (:action mark :parameters (?x) :precondition (not (marked ?x)) :effect (marked ?x))))";
    const std::string problem = R"((define (problem p) (:domain chain) (:objects x y)
  (:init (step x y) (step y x)) (:goal (long-chain))))";
    TaskOptions o;
    o.atoms = TaskOptions::Atoms::Dense;
    const auto task = Task::create(*frontend::Domain::from_string(domain)->instantiate_string(problem), o);
    ASSERT_TRUE(task->has_axioms());
    const std::string why = cuda::ChunkGenerator::axioms_unsupported(*task);
    EXPECT_NE(why.find("the axiom of derived predicate long-chain"), std::string::npos) << why;
    EXPECT_NE(why.find("parameters (the device kernels take at most " + std::to_string(cuda::lifted::k_max_depth) + ")"),
              std::string::npos)
        << why;
    const auto table = rl::TaskTable::create({task});
    EXPECT_EQ(cuda::DeviceEnv::fast_unsupported(*table, config(1)), why);
    auto ctx = context();
    cuda::DeviceEnv env(ctx, table, config(1));
    EXPECT_FALSE(env.fast());
    EXPECT_NE(env.capture_unsupported().find(why), std::string::npos) << env.capture_unsupported();
    EXPECT_THROW(cuda::DeviceEnv(ctx, table, config(1), cuda::DeviceEnv::Path::Fast), std::invalid_argument);
    // in a suite: "domain d (name): instance i: ..."
    const auto suite = rl::TaskSuite::create({fixture_table("linking", TaskOptions::Atoms::Dense), table});
    const std::string swhy = cuda::DeviceEnv::fast_unsupported(*suite, config(1));
    EXPECT_EQ(swhy.rfind("domain 1 (chain): ", 0), 0u) << swhy;
    EXPECT_NE(swhy.find("the axiom of derived predicate long-chain"), std::string::npos) << swhy;
}
