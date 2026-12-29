// Device heuristics tests (run on GPU 0: CUDA_VISIBLE_DEVICES=0; they skip without a device):
//   - heuristics: the device h_max, h_add and h² equal heuristics::make_heuristic's on the states of random walks
//     and of CPU A* / GBFS frontiers of every suite task whose grounding fits the budget, frozen and lazy, unit and
//     real costs; the device h_FF and set-additive equal heuristics::make_heuristic's (one rule for ties); no value depends on the variant, the
//     group size, the grid, the scratch placement or how the states are split into launches; states outside the
//     grounding use CPU evaluation; numeric tails are ignored, and unsupported kinds and groundings are refused;
//   - searches: device A* and GBFS at batch 1 are search::astar_eager and gbfs_eager (every statistic, the
//     plan); device A* (h_max, blind) finds the CPU's optimal cost with a valid plan on every suite task the CPU A*
//     solves within the budget ("ASTAR" lines: expansions of both), device GBFS (h_FF, h_add) valid plans
//     ("GBFS"); results do not depend on the chunking, the heuristic's launch configuration or the run; budgets,
//     start states and refusals; on Linux, a failed pool allocation; cancellation of the anytime search and of
//     enforced hill-climbing;
//   - with the PDDL front end: heuristics and device A* on PDDL tasks with real action costs.
// MYMYR_TEST_SANITIZER=1 shrinks the tests for compute-sanitizer.
// MYMYR_TEST_FULL_SUITE=1 runs the larger samples and search budgets.

#include "../cpp/support/device_ref.hpp"
#include "../cpp/support/suite.hpp"
#include "../cpp/support/heuristic_task.hpp"
#include "../cpp/support/wide_costs.hpp"
#include "mymyr/cuda/anytime.hpp"
#include "mymyr/cuda/astar.hpp"
#include "mymyr/cuda/ehc.hpp"
#include "mymyr/cuda/gbfs.hpp"
#include "mymyr/cuda/heuristics.hpp"
#include "mymyr/cuda/runtime.hpp"
#include "mymyr/heuristics/action_costs.hpp"
#include "mymyr/heuristics/heuristic.hpp"
#include "mymyr/search/best_first.hpp"
#include "mymyr/successor/successors.hpp"
#include "mymyr/task/workspace.hpp"

#if defined(MYMYR_DEVICE_HEURISTICS_FRONTEND)
#include "../cpp/support/benchmarks.hpp"
#include "mymyr/frontend/domain.hpp"
#endif

#include <gtest/gtest.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <future>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
#include <vector>

using namespace mymyr;
using namespace mymyr::test;

#if defined(__linux__)
namespace
{
/// Fails the last allocation of one growth of a wide-key open list's run list, and its retry. A growth is eight
/// allocations in a row: keys, begins and counts, those of the merge, and the two sub-key arrays.
struct RunListFault
{
    int growth = -1;  // the growths still to let through (-1: none fails)
    bool fired = false;
    size_t retry = 0;  // the size of the allocation that failed and is tried again
    size_t last[8] = {};

    bool fails(size_t bytes)
    {
        if (retry != 0 && bytes == retry)
        {
            retry = 0;
            return true;
        }
        std::copy(last + 1, last + 8, last);
        last[7] = bytes;
        const size_t n = bytes / 4;
        const size_t pattern[8] = {8 * n, 8 * n, 4 * n, 8 * n, 8 * n, 4 * n, 4 * n, 4 * n};
        if (growth < 0 || n == 0 || !std::equal(last, last + 8, pattern) || growth-- != 0)
            return false;
        fired = true;
        retry = bytes;
        return true;
    }
} run_list_fault;
}  // namespace

extern "C" cudaError_t __real_cudaMallocFromPoolAsync(void** p, size_t bytes, cudaMemPool_t pool, cudaStream_t s);
extern "C" cudaError_t __wrap_cudaMallocFromPoolAsync(void** p, size_t bytes, cudaMemPool_t pool, cudaStream_t s);
extern "C" cudaError_t __wrap_cudaMallocFromPoolAsync(void** p, size_t bytes, cudaMemPool_t pool, cudaStream_t s)
{
    return run_list_fault.fails(bytes) ? cudaErrorMemoryAllocation
                                       : __real_cudaMallocFromPoolAsync(p, bytes, pool, s);
}
#endif

namespace
{
#define SKIP_WITHOUT_GPU()                                                                                              \
    do                                                                                                                  \
    {                                                                                                                   \
        if (cuda::device_count() == 0)                                                                                  \
            GTEST_SKIP() << "no CUDA device";                                                                           \
    } while (0)

cuda::ContextPtr context()
{
    cuda::ContextOptions o;
    o.max_bytes = u64{3} << 30;  // GPU 0 may be shared: cap this process at 4 GB
    return cuda::DeviceContext::create(0, o);
}

TaskPtr load(const std::string& name, bool frozen)
{
    TaskOptions o;
    o.atoms = frozen ? TaskOptions::Atoms::Dense : TaskOptions::Atoms::Lazy;
    return Task::from_text_file(task_path(name), o);
}

bool env_flag(const char* name)
{
    const char* e = std::getenv(name);
    return e && std::string(e) == "1";
}

bool full_suite() { return env_flag("MYMYR_TEST_FULL_SUITE"); }
bool sanitizer_size() { return env_flag("MYMYR_TEST_SANITIZER"); }

std::vector<std::tuple<std::string, bool>> params()
{
    std::vector<std::tuple<std::string, bool>> out;
    for (const SuiteTask& t : suite())
        for (bool frozen : {true, false})
            out.emplace_back(t.name, frozen);
    return out;
}

std::string param_name(const ::testing::TestParamInfo<std::tuple<std::string, bool>>& info)
{
    std::string n = std::get<0>(info.param) + (std::get<1>(info.param) ? "_frozen" : "_lazy");
    std::replace_if(n.begin(), n.end(), [](char c) { return !std::isalnum(static_cast<unsigned char>(c)); }, '_');
    return n;
}

/// The grounding of a task, or nullptr beyond the budget.
std::shared_ptr<const heuristics::RelaxedTask> grounding(const Task& task)
{
    return heuristics::RelaxedTask::build(task, {}, nullptr);
}

/// Whether the grounding of a suite task is beyond the budget (organic-synthesis), found once per process: it takes as
/// long as grounding up to the budget.
bool beyond_budget(const std::string& name, bool frozen)
{
    static std::map<std::pair<std::string, bool>, bool> found;
    const auto [it, first] = found.try_emplace({name, frozen}, false);
    if (first)
        it->second = !grounding(*load(name, frozen));
    return it->second;
}

/// Whether the device refuses the heuristics `kinds` of a task whose grounding is beyond the budget. Each one grounds
/// it, at the same time.
bool refused(const std::string& name, bool frozen, const std::vector<heuristics::Kind>& kinds)
{
    const cuda::ContextPtr ctx = context();
    std::vector<std::future<bool>> refusals;
    for (const heuristics::Kind k : kinds)
        refusals.push_back(std::async(std::launch::async, [&, k]
        {
            cuda::DeviceHeuristicOptions o;
            o.kind = k;
            try
            {
                (void)cuda::DeviceHeuristic(ctx, load(name, frozen), o);
            }
            catch (const std::invalid_argument&)
            {
                return true;
            }
            return false;
        }));
    bool all = true;
    for (auto& f : refusals)
        all = f.get() && all;
    return all;
}

/// Collects the new states a CPU search generates (its frontier and closed states), at most `cap`.
struct Collect final : search::SearchObserver
{
    std::vector<State>* out = nullptr;
    usize cap = 0;
    void on_generate(u64, const Action&, u64, StateView s, bool is_new) override
    {
        if (is_new && out->size() < cap)
            out->emplace_back(s);
    }
};

/// States from real searches: random walks, then what CPU A* (h_max) and GBFS (h_FF) generate within a budget.
std::vector<State> sample_states(const Task& task, u64 seed)
{
    const u32 walks = sanitizer_size() ? 2 : full_suite() ? 16 : 6;
    const u32 steps = sanitizer_size() ? 8 : full_suite() ? 60 : 30;
    const u64 expand = sanitizer_size() ? 10 : full_suite() ? 1500 : 150;
    std::vector<State> out = device_ref_walks(task, walks, steps, seed);
    for (heuristics::Kind k : {heuristics::Kind::Max, heuristics::Kind::FF})
    {
        search::BestFirstOptions o;
        o.heuristic.kind = k;
        o.control.budget.max_expanded = expand;
        Collect c;
        c.out = &out;
        c.cap = out.size() + expand * 8;
        o.control.observer = &c;
        (void)(k == heuristics::Kind::Max ? search::astar_eager(task, o) : search::gbfs_eager(task, o));
    }
    return out;
}

/// Rows of `states` on the device, `W` words each (at least the task's width).
struct DeviceRows
{
    cuda::DeviceBuffer buf;
    u32 W = 1;
    u64 n = 0;
    [[nodiscard]] const u64* data() const { return static_cast<const u64*>(buf.data()); }
};

DeviceRows upload(const cuda::ContextPtr& ctx, const Task& task, const std::vector<State>& states, u32 extra_words = 0)
{
    DeviceRows r;
    r.W = std::max<u32>(1, task.words());
    for (const State& s : states)
        r.W = std::max(r.W, s.size_words());
    r.W += extra_words;
    r.n = states.size();
    std::vector<u64> rows(std::max<u64>(1, r.n * r.W), 0);
    for (usize i = 0; i < states.size(); ++i)
        std::copy_n(states[i].data(), states[i].size_words(), rows.begin() + static_cast<std::ptrdiff_t>(i * r.W));
    r.buf = cuda::DeviceBuffer(ctx, rows.size() * sizeof(u64));
    cuda::check(cudaMemcpyAsync(r.buf.data(), rows.data(), rows.size() * sizeof(u64), cudaMemcpyHostToDevice, ctx->stream()),
                "cudaMemcpyAsync");
    cuda::check(cudaStreamSynchronize(ctx->stream()), "cudaStreamSynchronize");
    return r;
}

/// u32 values of rows [first, first + n) of `r`.
std::vector<u32> eval_u32(cuda::DeviceHeuristic& h, const DeviceRows& r, u64 first = 0, u64 n = ~u64{0})
{
    n = std::min(n, r.n - first);
    cuda::DeviceBuffer out(h.context(), std::max<u64>(n, 1) * sizeof(u32));
    h.evaluate(r.data() + first * r.W, r.W, r.W, n, static_cast<u32*>(out.data()));
    std::vector<u32> v(n);
    const cudaStream_t s = h.context()->stream();
    cuda::check(cudaMemcpyAsync(v.data(), out.data(), n * sizeof(u32), cudaMemcpyDeviceToHost, s), "cudaMemcpyAsync");
    cuda::check(cudaStreamSynchronize(s), "cudaStreamSynchronize");
    return v;
}

std::vector<f64> eval_f64(cuda::DeviceHeuristic& h, const DeviceRows& r)
{
    cuda::DeviceBuffer out(h.context(), std::max<u64>(r.n, 1) * sizeof(f64));
    h.evaluate(r.data(), r.W, r.W, r.n, static_cast<f64*>(out.data()));  // stream-ordered: not synchronized
    std::vector<f64> v(r.n);
    const cudaStream_t s = h.context()->stream();
    cuda::check(cudaMemcpyAsync(v.data(), out.data(), r.n * sizeof(f64), cudaMemcpyDeviceToHost, s), "cudaMemcpyAsync");
    cuda::check(cudaStreamSynchronize(s), "cudaStreamSynchronize");
    return v;
}

/// heuristics::make_heuristic with the grounding R (Evaluation::Auto: its lifted fallback outside the grounding).
std::unique_ptr<heuristics::Heuristic> cpu_heuristic(const Task& task, heuristics::Kind k, heuristics::Costs c,
                                                     std::shared_ptr<const heuristics::RelaxedTask> R)
{
    heuristics::Options o;
    o.kind = k;
    o.costs = c;
    o.relaxed = std::move(R);
    return heuristics::make_heuristic(task, o);
}

/// make_heuristic's value of `s` with the kind, costs and grounding of the device heuristic's options.
f64 cpu_value(const Task& task, const cuda::DeviceHeuristicOptions& o, StateView s)
{
    return cpu_heuristic(task, o.kind, o.costs, o.relaxed)->evaluate(s);
}

u32 as_u32(f64 v) { return v == heuristics::k_dead_end ? cuda::DeviceHeuristic::k_dead_end : static_cast<u32>(v); }

/// Every operator of R an action of one positive cost (h_FF on the device then has no levels phase).
const char* kind_name(heuristics::Kind k) { return heuristics::to_string(k); }

// ------------------------------------------------------------------------------------------------ equality

class CudaHeuristicSuite : public ::testing::TestWithParam<std::tuple<std::string, bool>>
{
};

TEST_P(CudaHeuristicSuite, EqualsTheCpu)
{
    SKIP_WITHOUT_GPU();
    const auto& [name, frozen] = GetParam();
    if (beyond_budget(name, frozen))
    {
        // refused, as the CPU's Evaluation::Grounded
        EXPECT_TRUE(refused(name, frozen, {heuristics::Kind::Max}));
        GTEST_SKIP() << "grounding beyond the budget";
    }
    const TaskPtr task = load(name, frozen);
    const auto R = grounding(*task);
    const std::vector<State> states = sample_states(*task, 0x6b4 + (frozen ? 1 : 0));
    const cuda::ContextPtr ctx = context();
    std::vector<heuristics::Costs> costs{heuristics::Costs::Unit};
    if (!heuristics::ActionCosts(*task).unit() && R->real_costs_available())
        costs.push_back(heuristics::Costs::Real);
    for (heuristics::Costs c : costs)
        for (heuristics::Kind k : {heuristics::Kind::Max, heuristics::Kind::Add, heuristics::Kind::FF})
        {
            SCOPED_TRACE(std::string(kind_name(k)) + (c == heuristics::Costs::Real ? " real" : " unit"));
            cuda::DeviceHeuristicOptions o;
            o.kind = k;
            o.costs = c;
            o.relaxed = R;
            cuda::DeviceHeuristic d(ctx, task, o);
            // the rows are packed after the heuristic exists: lazy slots of the samples are all assigned by now
            const DeviceRows rows = upload(ctx, *task, states);
            const std::vector<u32> got = eval_u32(d, rows);
            const std::vector<f64> got64 = eval_f64(d, rows);
            auto cpu = cpu_heuristic(*task, k, c, R);
            u64 failures = 0;
            for (usize i = 0; i < states.size() && failures < 5; ++i)
            {
                const f64 want = cpu->evaluate(states[i].view());
                if (got[i] != as_u32(want) || got64[i] != want)
                {
                    ADD_FAILURE() << "state " << i << ": device " << got[i] << " / " << got64[i] << ", expected " << want;
                    ++failures;
                }
            }
            EXPECT_EQ(d.stats().evaluations, 2 * states.size());
            EXPECT_EQ(d.stats().supporter_levels, k == heuristics::Kind::FF && !heuristics::uniform_cost(*R, c == heuristics::Costs::Real));
            // host states
            if (!sanitizer_size())
            {
                const std::vector<f64> host = d.evaluate(states);
                EXPECT_TRUE(host == got64);
            }
            if (HasFailure())
                return;
        }
}

INSTANTIATE_TEST_SUITE_P(Suite, CudaHeuristicSuite, ::testing::ValuesIn(params()), param_name);

// ------------------------------------------------------------------------------------------------ launch configurations

TEST(CudaHeuristic, DoesNotDependOnTheLaunchConfigurationOrTheBatch)
{
    SKIP_WITHOUT_GPU();
    const cuda::ContextPtr ctx = context();
    std::vector<std::string> names;
    for (const SuiteTask& t : suite())
        names.push_back(t.name);
    if (sanitizer_size())
        names = {"depot__p02", "philosophers__p03-phil4", "freecell__p02"};
    struct Config
    {
        cuda::HeuristicVariant variant;
        int warp;
        u32 threads, max_blocks;
        bool global;
    };
    const std::vector<Config> configs = {
        {cuda::HeuristicVariant::Sweep, 0, 128, 0, false},     {cuda::HeuristicVariant::Frontier, 0, 128, 0, false},
        {cuda::HeuristicVariant::Sweep, 1, 32, 0, false},      {cuda::HeuristicVariant::Frontier, 1, 64, 3, false},
        {cuda::HeuristicVariant::Frontier, 0, 512, 2, true},   {cuda::HeuristicVariant::Sweep, 0, 32, 1, true},
        {cuda::HeuristicVariant::Frontier, 1, 256, 0, true},   {cuda::HeuristicVariant::Sweep, 1, 96, 5, false},
    };
    for (const std::string& name : names)
    {
        SCOPED_TRACE(name);
        if (beyond_budget(name, true))
            continue;
        const TaskPtr task = load(name, true);
        const auto R = grounding(*task);
        const std::vector<State> states = device_ref_walks(*task, sanitizer_size() ? 2 : 4, sanitizer_size() ? 6 : 25, 99);
        const DeviceRows rows = upload(ctx, *task, states);
        for (heuristics::Kind k : {heuristics::Kind::Max, heuristics::Kind::Add, heuristics::Kind::FF})
        {
            SCOPED_TRACE(kind_name(k));
            cuda::DeviceHeuristicOptions o;
            o.kind = k;
            o.relaxed = R;
            cuda::DeviceHeuristic base(ctx, task, o);
            const std::vector<u32> want = eval_u32(base, rows);
            // twice (the scratch is reused), and split into launches of 1, 5 and 64 states
            EXPECT_EQ(eval_u32(base, rows), want);
            for (u64 chunk : {u64{1}, u64{5}, u64{64}})
            {
                std::vector<u32> parts;
                for (u64 first = 0; first < rows.n; first += chunk)
                {
                    const std::vector<u32> p = eval_u32(base, rows, first, chunk);
                    parts.insert(parts.end(), p.begin(), p.end());
                }
                EXPECT_EQ(parts, want) << "chunks of " << chunk;
            }
            for (const Config& c : configs)
            {
                cuda::DeviceHeuristicOptions v = o;
                v.variant = c.variant;
                v.warp_groups = c.warp;
                v.threads = c.threads;
                v.max_blocks = c.max_blocks;
                v.force_global = c.global;
                cuda::DeviceHeuristic d(ctx, task, v);
                EXPECT_EQ(eval_u32(d, rows), want)
                    << to_string(c.variant) << " warp " << c.warp << " threads " << c.threads << " blocks " << c.max_blocks
                    << (c.global ? " global" : " shared") << " -> resolved: shared " << d.stats().shared << " blocks "
                    << d.stats().blocks;
                EXPECT_EQ(eval_u32(d, rows), want);
            }
            if (HasFailure())
                return;
        }
    }
}

// ------------------------------------------------------------------------------------------------ fallbacks and refusals

TEST(CudaHeuristic, StatesOutsideTheGroundingUseCpuEvaluation)
{
    SKIP_WITHOUT_GPU();
    const cuda::ContextPtr ctx = context();
    u32 found = 0;
    for (const SuiteTask& t : suite())
    {
        if (beyond_budget(t.name, true))
            continue;
        const TaskPtr task = load(t.name, true);
        const auto R = grounding(*task);
        const AtomIndex& A = task->atoms();
        u32 outside = ~u32{0};
        for (u32 slot = 0; slot < A.fluent_slots() && outside == ~u32{0}; ++slot)
            if (R->fluent_props(A.canonical(AtomKind::Fluent, slot)).first == heuristics::RelaxedTask::k_none)
                outside = slot;
        if (outside == ~u32{0})
            continue;
        SCOPED_TRACE(t.name + " slot " + std::to_string(outside));
        const State s0 = task->initial_state();
        std::vector<u64> w(std::max<u32>(s0.size_words(), bits::words_for(outside + 1)), 0);
        std::copy_n(s0.data(), s0.size_words(), w.begin());
        w[outside / 64] |= u64{1} << (outside % 64);
        const std::vector<State> states{s0, State(w.data(), static_cast<u32>(w.size())), s0};
        const DeviceRows rows = upload(ctx, *task, states);
        for (heuristics::Kind k : {heuristics::Kind::Max, heuristics::Kind::Add, heuristics::Kind::FF,
                                   heuristics::Kind::H2, heuristics::Kind::SetAdditive, heuristics::Kind::LmCut})
        {
            cuda::DeviceHeuristicOptions o;
            o.kind = k;
            o.relaxed = R;
            cuda::DeviceHeuristic d(ctx, task, o);
            // h², set-additive and LM-cut have no lifted evaluation
            if (k == heuristics::Kind::H2 || k == heuristics::Kind::SetAdditive || k == heuristics::Kind::LmCut)
            {
                EXPECT_THROW((void)eval_u32(d, rows), std::runtime_error);
                EXPECT_THROW((void)cpu_value(*task, o, states[1].view()), std::runtime_error);
                const std::vector<State> good{s0};
                EXPECT_EQ(d.evaluate(good)[0], cpu_value(*task, o, s0.view()));
                continue;
            }
            auto cpu = cpu_heuristic(*task, k, heuristics::Costs::Unit, R);
            const std::vector<u32> got = eval_u32(d, rows);
            EXPECT_EQ(d.stats().fallbacks, 1u);
            EXPECT_EQ(got[1], as_u32(cpu->evaluate(states[1].view())));
            EXPECT_EQ(got[1], as_u32(cpu_value(*task, o, states[1].view())));
            EXPECT_EQ(got[0], got[2]);
        }
        if (++found == 3 || sanitizer_size())
            break;
    }
    if (found == 0)
        GTEST_SKIP() << "no suite task has an atom outside its grounding";
}

TEST(CudaHeuristic, IgnoresNumericValuesAndRefusesOtherKindsAndLargeGroundings)
{
    SKIP_WITHOUT_GPU();
    const cuda::ContextPtr ctx = context();
    const auto numeric = Task::from_text_file(std::string(MYMYR_TEST_DATA_DIR) + "/numeric_tasks/cs-counters.txt");
    EXPECT_TRUE(cuda::DeviceHeuristic::unsupported(*numeric, {}).empty());
    cuda::DeviceHeuristic nh(ctx, numeric);
    const std::vector<State> starts{numeric->initial_state()};
    EXPECT_EQ(nh.evaluate(starts)[0], cpu_value(*numeric, {}, starts[0].view()));
    const TaskPtr task = load("depot__p02", true);
    for (heuristics::Kind k : {heuristics::Kind::Blind, heuristics::Kind::GoalCount, heuristics::Kind::Perfect,
                               heuristics::Kind::LmCount})
    {
        cuda::DeviceHeuristicOptions o;
        o.kind = k;
        const std::string why = cuda::DeviceHeuristic::unsupported(*task, o);
        EXPECT_NE(why.find(std::string("'") + heuristics::to_string(k) + "'"), std::string::npos) << why;
        EXPECT_THROW((void)cuda::DeviceHeuristic(ctx, task, o), std::invalid_argument);
    }
    cuda::DeviceHeuristicOptions small;
    small.budget.max_operators = 10;
    EXPECT_TRUE(cuda::DeviceHeuristic::unsupported(*task, small).empty());  // unsupported() does not ground
    try
    {
        (void)cuda::DeviceHeuristic(ctx, task, small);
        ADD_FAILURE() << "a grounding beyond the budget was accepted";
    }
    catch (const std::invalid_argument& e)
    {
        EXPECT_EQ(std::string(e.what()).rfind("mymyr: ", 0), 0u) << e.what();
    }
    // a grounding of another task
    const TaskPtr twin = load("depot__p02", true);
    cuda::DeviceHeuristicOptions other;
    other.relaxed = grounding(*twin);
    EXPECT_THROW((void)cuda::DeviceHeuristic(ctx, task, other), std::invalid_argument);
    // a row that sets a slot the task has not assigned
    cuda::DeviceHeuristicOptions add;
    add.kind = heuristics::Kind::Add;
    cuda::DeviceHeuristic d(ctx, task, add);
    const u32 slots = task->atoms().fluent_slots();
    std::vector<u64> w(bits::words_for(slots + 1), 0);
    w[slots / 64] |= u64{1} << (slots % 64);
    const std::vector<State> bad{State(w.data(), static_cast<u32>(w.size()))};
    const DeviceRows rows = upload(ctx, *task, bad);
    EXPECT_THROW((void)eval_u32(d, rows), std::invalid_argument);
    // and the heuristic still works afterwards
    const std::vector<State> good{task->initial_state()};
    EXPECT_EQ(eval_u32(d, upload(ctx, *task, good))[0], as_u32(cpu_value(*task, add, good[0].view())));
}

// ------------------------------------------------------------------------------------------------ A* and GBFS

/// Replays `plan` from `start` on the CPU: every action applicable and the end a goal state. Returns the plan's cost
/// (g0 plus the action costs), or -1 when the plan is not valid.
f64 replay(const Task& task, const State& start, const std::vector<Action>& plan)
{
    const WorkspaceLease lease = task.workspace();
    Successors& succ = lease->successors();
    const heuristics::ActionCosts costs(task);
    f64 g = costs.initial();
    State s = start;
    for (const Action& a : plan)
    {
        const ActionLabel label = a.label();
        if (!succ.is_applicable(s.view(), label))
            return -1;
        g += costs.unit() ? 1.0 : costs.cost(a.schema.v, a.binding.data());
        s = succ.apply(s.view(), label);
    }
    return succ.is_goal(s.view()) ? g : -1;
}

search::BestFirstOptions cpu_search(heuristics::Kind k, u64 max_expanded)
{
    search::BestFirstOptions o;
    o.heuristic.kind = k;
    o.control.budget.max_expanded = max_expanded;
    return o;
}

cuda::DeviceBestFirstOptions device_search(heuristics::Kind k, u32 batch, u64 max_expanded = ~u64{0})
{
    cuda::DeviceBestFirstOptions o;
    o.search.heuristic.kind = k;
    o.search.control.budget.max_expanded = max_expanded;
    o.batch = batch;
    return o;
}

/// Everything the device search reproduces of the CPU search at batch 1.
void expect_same_search(const search::BestFirstResult& d, const search::BestFirstResult& c, bool evaluations, const std::string& what)
{
    SCOPED_TRACE(what);
    EXPECT_EQ(d.status, c.status);
    EXPECT_EQ(d.stats.expanded, c.stats.expanded);
    EXPECT_EQ(d.stats.generated, c.stats.generated);
    EXPECT_EQ(d.stats.states, c.stats.states);
    EXPECT_EQ(d.stats.pruned, c.stats.pruned);
    EXPECT_EQ(d.reopened, c.reopened);
    EXPECT_EQ(d.dead_ends, c.dead_ends);
    if (evaluations)
    {
        EXPECT_EQ(d.evaluations, c.evaluations);
    }
    EXPECT_EQ(d.initial_h, c.initial_h);
    EXPECT_EQ(d.cost, c.cost);
    EXPECT_TRUE(d.plan == c.plan) << "plans differ: " << d.plan.size() << " vs " << c.plan.size() << " steps";
    ASSERT_EQ(d.goal_state.has_value(), c.goal_state.has_value());
    if (c.goal_state)
    {
        EXPECT_TRUE(d.goal_state->view() == c.goal_state->view());
    }
}

void expect_same_device(const cuda::DeviceBestFirstResult& a, const cuda::DeviceBestFirstResult& b, const std::string& what)
{
    SCOPED_TRACE(what);
    expect_same_search(a.result, b.result, true, what);
    EXPECT_EQ(a.device.steps, b.device.steps);
    EXPECT_EQ(a.device.max_batch, b.device.max_batch);
}

const char* status_name(search::SearchStatus s) { return search::to_string(s); }

TEST(CudaBestFirst, BatchOfOneIsTheCpuSearch)
{
    SKIP_WITHOUT_GPU();
    const cuda::ContextPtr ctx = context();
    std::vector<std::string> names = {"depot__p02",        "philosophers__p03-phil4", "blocks__probBLOCKS-8-0", "gripper__prob05",
                                      "rovers__p02",       "miconic__s7-4",           "caldera-split-opt18-adl__p04",
                                      "openstacks-opt08-adl__p03", "parcprinter-opt11-strips__p03", "visitall__visitall_x-6_y-3_r-100"};
    if (sanitizer_size())
        names = {"depot__p02", "philosophers__p03-phil4"};
    const u64 budget = sanitizer_size() ? 12 : full_suite() ? 3000 : 300;
    for (const std::string& name : names)
        for (heuristics::Kind k :
             {heuristics::Kind::Max, heuristics::Kind::Add, heuristics::Kind::Blind, heuristics::Kind::LmCut})
        {
            const std::string what = name + " " + kind_name(k);
            const TaskPtr task = load(name, true);
            const search::BestFirstResult c = search::astar_eager(*task, cpu_search(k, budget));
            const cuda::DeviceBestFirstResult d = cuda::astar(ctx, task, device_search(k, 1, budget));
            expect_same_search(d.result, c, true, "A* " + what);
            if (k == heuristics::Kind::Blind)
                continue;
            const search::BestFirstResult cg = search::gbfs_eager(*task, cpu_search(k, budget));
            const cuda::DeviceBestFirstResult dg = cuda::gbfs(ctx, task, device_search(k, 1, budget));
            expect_same_search(dg.result, cg, false, "GBFS " + what);
            if (HasFailure())
                return;
        }
}

class CudaBestFirstSuite : public ::testing::TestWithParam<std::tuple<std::string, bool>>
{
};

TEST_P(CudaBestFirstSuite, OptimalCostsAndValidPlans)
{
    SKIP_WITHOUT_GPU();
    const auto& [name, frozen] = GetParam();
    if (beyond_budget(name, frozen))
        GTEST_SKIP() << "grounding beyond the budget";
    const TaskPtr task = load(name, frozen);
    const cuda::ContextPtr ctx = context();
    const u64 cpu_budget = sanitizer_size() ? 200 : full_suite() ? 2000000 : 20000;
    const u32 batch = sanitizer_size() ? 16 : full_suite() ? 10000 : 1000;
    const State s0 = task->initial_state();
    for (heuristics::Kind k : {heuristics::Kind::Max, heuristics::Kind::Blind})
    {
        search::BestFirstOptions co = cpu_search(k, cpu_budget);
        co.control.budget.max_seconds = 300;
        const search::BestFirstResult c = search::astar_eager(*task, co);
        std::printf("ASTAR %s %s %s cpu %s expanded %llu cost %g", name.c_str(), frozen ? "frozen" : "lazy", kind_name(k),
                    status_name(c.status), static_cast<unsigned long long>(c.stats.expanded), c.cost);
        if (c.status != search::SearchStatus::Solved)
        {
            std::printf("\n");
            continue;
        }
        const cuda::DeviceBestFirstResult d = cuda::astar(ctx, task, device_search(k, batch));
        std::printf(" device %s expanded %llu steps %llu cost %g\n", status_name(d.result.status),
                    static_cast<unsigned long long>(d.result.stats.expanded), static_cast<unsigned long long>(d.device.steps),
                    d.result.cost);
        SCOPED_TRACE(kind_name(k));
        ASSERT_EQ(d.result.status, search::SearchStatus::Solved);
        EXPECT_EQ(d.result.cost, c.cost);
        EXPECT_EQ(replay(*task, s0, d.result.plan), c.cost);
    }
    for (heuristics::Kind k : {heuristics::Kind::FF, heuristics::Kind::Add})
    {
        search::BestFirstOptions co = cpu_search(k, cpu_budget);
        co.control.budget.max_seconds = 300;
        const search::BestFirstResult c = search::gbfs_eager(*task, co);
        const cuda::DeviceBestFirstResult d = cuda::gbfs(ctx, task, device_search(k, batch, sanitizer_size() ? 2000 : ~u64{0}));
        std::printf("GBFS %s %s %s cpu %s expanded %llu cost %g device %s expanded %llu steps %llu cost %g\n", name.c_str(),
                    frozen ? "frozen" : "lazy", kind_name(k), status_name(c.status), static_cast<unsigned long long>(c.stats.expanded),
                    c.cost, status_name(d.result.status), static_cast<unsigned long long>(d.result.stats.expanded),
                    static_cast<unsigned long long>(d.device.steps), d.result.cost);
        SCOPED_TRACE(std::string("gbfs ") + kind_name(k));
        if (c.status == search::SearchStatus::Solved && !sanitizer_size())
        {
            EXPECT_EQ(d.result.status, search::SearchStatus::Solved);
        }
        if (d.result.status == search::SearchStatus::Solved)
        {
            EXPECT_EQ(replay(*task, s0, d.result.plan), d.result.cost);
        }
    }
}

INSTANTIATE_TEST_SUITE_P(Suite, CudaBestFirstSuite, ::testing::ValuesIn(params()), param_name);

TEST(CudaBestFirst, DoesNotDependOnTheChunkingOrTheRun)
{
    SKIP_WITHOUT_GPU();
    const cuda::ContextPtr ctx = context();
    std::vector<std::string> names = {"depot__p02", "caldera-split-opt18-adl__p04", "blocks__probBLOCKS-8-0", "snake-opt18-strips__p05"};
    if (sanitizer_size())
        names = {"depot__p02"};
    u64 graph_steps = 0;
    for (const std::string& name : names)
        for (bool greedy : {false, true})
        {
            const std::string what = name + (greedy ? " gbfs" : " astar");
            const TaskPtr task = load(name, false);
            cuda::DeviceBestFirstOptions o = device_search(greedy ? heuristics::Kind::FF : heuristics::Kind::Max, sanitizer_size() ? 8 : 200,
                                                           sanitizer_size() ? 40 : 20000);
            auto run = [&](const cuda::DeviceBestFirstOptions& x) { return greedy ? cuda::gbfs(ctx, task, x) : cuda::astar(ctx, task, x); };
            const cuda::DeviceBestFirstResult ref = run(o);
            expect_same_device(run(o), ref, what + " second run");
            for (u64 chunk : {u64{1}, u64{7}, u64{64}})
            {
                cuda::DeviceBestFirstOptions v = o;
                v.chunk_states = chunk;
                expect_same_device(run(v), ref, what + " chunk " + std::to_string(chunk));
            }
            cuda::DeviceBestFirstOptions v = o;
            v.heuristic.variant = cuda::HeuristicVariant::Frontier;
            v.heuristic.force_global = true;
            expect_same_device(run(v), ref, what + " heuristic launch");
            // Steps in device loops of 1 and 3 steps, and every step launched from the host
            graph_steps += ref.device.graph_steps;
            for (u32 steps : {1u, 3u})
            {
                v = o;
                v.loop_steps = steps;
                expect_same_device(run(v), ref, what + " loops of " + std::to_string(steps) + " steps");
            }
            v = o;
            v.graphs = false;
            const cuda::DeviceBestFirstResult host = run(v);
            expect_same_device(host, ref, what + " host-driven steps");
            EXPECT_EQ(host.device.graph_steps, 0u) << what;
            if (HasFailure())
                return;
        }
    if (!sanitizer_size() && cuda::GraphExec::enabled())
    {
        EXPECT_GT(graph_steps, 0u) << "no step ran in a device loop or graph";
    }
}

#if defined(__linux__)
// After one allocation of the run list failed, the search runs on as before (or refuses with the bytes it needs).
TEST(CudaBestFirst, ARunListThatCannotGrowLeavesTheSearchAsItWas)
{
    SKIP_WITHOUT_GPU();
    const TaskPtr task = Task::from_text_file(task_path("freecell__p02"));
    cuda::DeviceBestFirstOptions o = device_search(heuristics::Kind::Blind, 2, 60000);
    o.search.weight = 1.37;  // wide keys: the run list has sub-keys
    const search::BestFirstResult want = cuda::astar(context(), task, o).result;
    u32 ran_on_the_host = 0;
    for (int growth = 0; growth < 32; ++growth)
    {
        const cuda::ContextPtr ctx = context();
        run_list_fault = RunListFault{};
        run_list_fault.growth = growth;
        try
        {
            const cuda::DeviceBestFirstResult d = cuda::astar(ctx, task, o);
            expect_same_search(d.result, want, true, "after growth " + std::to_string(growth) + " failed");
            ran_on_the_host += run_list_fault.fired && d.device.host_rounds > 0;
        }
        catch (const std::length_error& e)
        {
            EXPECT_TRUE(run_list_fault.fired) << e.what();
            EXPECT_NE(std::string(e.what()).find("max_bytes"), std::string::npos) << e.what();
        }
        if (!run_list_fault.fired)
            break;
    }
    run_list_fault = RunListFault{};
    EXPECT_GT(ran_on_the_host, 0u) << "no failed growth left a step to the host";
}
#endif

TEST(CudaBestFirst, BudgetsStartsAndRefusals)
{
    SKIP_WITHOUT_GPU();
    const cuda::ContextPtr ctx = context();
    const TaskPtr task = load("blocks__probBLOCKS-8-0", true);
    // max_expanded: exact
    {
        const cuda::DeviceBestFirstResult d = cuda::astar(ctx, task, device_search(heuristics::Kind::Blind, 100, 250));
        EXPECT_EQ(d.result.status, search::SearchStatus::OutOfStates);
        EXPECT_EQ(d.result.stats.expanded, 250u);
    }
    // max_states, max_seconds, cancellation
    {
        cuda::DeviceBestFirstOptions o = device_search(heuristics::Kind::Blind, 100);
        o.search.control.budget.max_states = 1000;
        const cuda::DeviceBestFirstResult d = cuda::astar(ctx, task, o);
        EXPECT_EQ(d.result.status, search::SearchStatus::OutOfStates);
        EXPECT_GT(d.result.stats.states, 1000u);
        o = device_search(heuristics::Kind::Blind, 100);
        o.search.control.budget.max_seconds = 0;
        EXPECT_EQ(cuda::astar(ctx, task, o).result.status, search::SearchStatus::OutOfTime);
        o = device_search(heuristics::Kind::Blind, 100);
        o.search.control.cancel.request();
        EXPECT_EQ(cuda::gbfs(ctx, task, o).result.status, search::SearchStatus::Cancelled);
    }
    // max_depth: pruned at the depth, as the CPU
    {
        search::BestFirstOptions co = cpu_search(heuristics::Kind::Max, 400);
        co.control.budget.max_depth = 3;
        cuda::DeviceBestFirstOptions o = device_search(heuristics::Kind::Max, 1, 400);
        o.search.control.budget.max_depth = 3;
        expect_same_search(cuda::astar(ctx, task, o).result, search::astar_eager(*task, co), true, "max_depth");
    }
    // a start state: the CPU's optimal cost from it
    if (!sanitizer_size())
    {
        const std::vector<State> walk = device_ref_walks(*task, 1, 12, 5);
        search::BestFirstOptions co = cpu_search(heuristics::Kind::Max, ~u64{0});
        co.start = walk.back();
        cuda::DeviceBestFirstOptions o = device_search(heuristics::Kind::Max, 500);
        o.search.start = walk.back();
        const search::BestFirstResult c = search::astar_eager(*task, co);
        const cuda::DeviceBestFirstResult d = cuda::astar(ctx, task, o);
        ASSERT_EQ(d.result.status, search::SearchStatus::Solved);
        EXPECT_EQ(d.result.cost, c.cost);
        EXPECT_EQ(replay(*task, walk.back(), d.result.plan), c.cost);
        // the goal as the start: solved without a step
        o.search.start = *d.result.goal_state;
        const cuda::DeviceBestFirstResult z = cuda::astar(ctx, task, o);
        EXPECT_EQ(z.result.status, search::SearchStatus::Solved);
        EXPECT_TRUE(z.result.plan.empty());
    }
    // numeric tasks run; refusals
    const auto numeric = Task::from_text_file(std::string(MYMYR_TEST_DATA_DIR) + "/numeric_tasks/cs-counters.txt");
    EXPECT_TRUE(cuda::best_first_unsupported(*numeric, {}).empty());
    cuda::DeviceBestFirstOptions numeric_options;
    numeric_options.search.control.budget.max_expanded = 10;
    EXPECT_EQ(cuda::astar(ctx, numeric, numeric_options).result.status,
              search::astar_eager(*numeric, numeric_options.search).status);
    EXPECT_EQ(cuda::gbfs(ctx, numeric, numeric_options).result.status,
              search::gbfs_eager(*numeric, numeric_options.search).status);
    cuda::DeviceBestFirstOptions o = device_search(heuristics::Kind::GoalCount, 10);
    EXPECT_THROW((void)cuda::astar(ctx, task, o), std::invalid_argument);
    o = device_search(heuristics::Kind::LmCount, 10);
    EXPECT_THROW((void)cuda::astar(ctx, task, o), std::invalid_argument);
    EXPECT_THROW((void)cuda::gbfs(ctx, task, o), std::invalid_argument);
    o = device_search(heuristics::Kind::Max, 0);
    EXPECT_THROW((void)cuda::astar(ctx, task, o), std::invalid_argument);
    o = device_search(heuristics::Kind::Max, 10);
    o.search.control.goal.kind = search::GoalSpec::Kind::Custom;
    o.search.control.goal.test = [](StateView) { return false; };
    EXPECT_THROW((void)cuda::gbfs(ctx, task, o), std::invalid_argument);
    search::SearchObserver observer;
    o = device_search(heuristics::Kind::Max, 10);
    o.search.control.observer = &observer;
    EXPECT_THROW((void)cuda::astar(ctx, task, o), std::invalid_argument);
    o = device_search(heuristics::Kind::Max, 10);
    o.search.heuristic.budget.max_operators = 10;
    EXPECT_THROW((void)cuda::astar(ctx, task, o), std::invalid_argument);
    // a weight and a cost bound are A*'s, as on the CPU
    o = device_search(heuristics::Kind::Max, 10);
    o.search.weight = 2;
    EXPECT_TRUE(cuda::best_first_unsupported(*task, o).empty());
    EXPECT_NO_THROW((void)cuda::astar(ctx, task, o));
    EXPECT_THROW((void)cuda::gbfs(ctx, task, o), std::invalid_argument);
    o.search.weight = 0.5;
    EXPECT_THROW((void)cuda::astar(ctx, task, o), std::invalid_argument);
    o = device_search(heuristics::Kind::Max, 10);
    o.search.cost_bound = 100;
    EXPECT_TRUE(cuda::best_first_unsupported(*task, o).empty());
    EXPECT_NO_THROW((void)cuda::astar(ctx, task, o));
    EXPECT_THROW((void)cuda::gbfs(ctx, task, o), std::invalid_argument);
    o.search.cost_bound = std::numeric_limits<double>::quiet_NaN();
    EXPECT_THROW((void)cuda::astar(ctx, task, o), std::invalid_argument);
}
#if defined(MYMYR_DEVICE_HEURISTICS_FRONTEND)
// ------------------------------------------------------------------------------------------------ PDDL tasks

/// The heuristics on sampled states with unit and real costs, device A* at the gate's batch ("DEVICE_VS_CPU" lines).
TEST(DeviceHeuristicsPddl, RealActionCosts)
{
    SKIP_WITHOUT_GPU();
    struct Row
    {
        const char* dir;
        const char* problem;
        heuristics::Kind kind;
        double cost;
    };
    const Row rows[] = {
        {"strips/blocks", "probBLOCKS-8-0", heuristics::Kind::Blind, 18},
        {"strips/driverlog", "p03", heuristics::Kind::Blind, 12},
        {"strips/miconic", "s7-4", heuristics::Kind::Blind, 25},
        {"strips/zenotravel", "p05", heuristics::Kind::Blind, 11},
        {"strips/blocks", "probBLOCKS-8-0", heuristics::Kind::Max, 18},
        {"strips/freecell", "p02", heuristics::Kind::Max, 14},
        {"strips/gripper", "prob05", heuristics::Kind::Max, 35},
        {"strips/miconic", "s7-4", heuristics::Kind::Max, 25},
        {"data/sokoban", "p68", heuristics::Kind::Max, 34},
        {"strips/transport-opt08-strips", "p23", heuristics::Kind::Max, 630},
        {"strips/zenotravel", "p05", heuristics::Kind::Max, 11},
    };
    const cuda::ContextPtr ctx = context();
    const u32 batch = full_suite() ? 10000 : 1000;
    std::vector<std::string> checked;  // tasks whose heuristics were compared
    u64 run = 0;
    for (const Row& row : rows)
    {
        const std::string name = std::string(row.dir) + "/" + row.problem;
        if (sanitizer_size() && (name != "strips/zenotravel/p05" || row.kind != heuristics::Kind::Max))
            continue;  // 12,135 expansions
        const std::filesystem::path base = std::string(row.dir) == "data/sokoban" ? test::domains_dir() / "sokoban"
                                                                                  : test::classic_dir() / row.dir;
        const std::filesystem::path dom = base / "domain.pddl", prob = base / (std::string(row.problem) + ".pddl");
        ASSERT_TRUE(std::filesystem::exists(dom) && std::filesystem::exists(prob)) << name;
        SCOPED_TRACE(name + " " + kind_name(row.kind));
        const TaskPtr task = Task::create(*frontend::load_task(dom, prob));
        const auto R = grounding(*task);
        ASSERT_TRUE(R);
        const bool real = !heuristics::ActionCosts(*task).unit() && R->real_costs_available();
        std::vector<heuristics::Costs> costs{heuristics::Costs::Unit};
        if (real)
            costs.push_back(heuristics::Costs::Real);
        if (std::find(checked.begin(), checked.end(), name) == checked.end())
        {
            checked.push_back(name);
            const std::vector<State> states = sample_states(*task, 0x4b + checked.size());
            for (heuristics::Costs c : costs)
                for (heuristics::Kind k : {heuristics::Kind::Max, heuristics::Kind::Add, heuristics::Kind::FF})
                {
                    SCOPED_TRACE(std::string(kind_name(k)) + (c == heuristics::Costs::Real ? " real" : " unit"));
                    cuda::DeviceHeuristicOptions o;
                    o.kind = k;
                    o.costs = c;
                    o.relaxed = R;
                    cuda::DeviceHeuristic d(ctx, task, o);
                    const DeviceRows r = upload(ctx, *task, states);
                    const std::vector<u32> got = eval_u32(d, r);
                    auto cpu = cpu_heuristic(*task, k, c, R);
                    u64 failures = 0;
                    for (usize i = 0; i < states.size() && failures < 5; ++i)
                    {
                        const f64 want = cpu->evaluate(states[i].view());
                        if (got[i] != as_u32(want))
                        {
                            ADD_FAILURE() << "state " << i << ": device " << got[i] << ", expected " << want;
                            ++failures;
                        }
                    }
                }
        }
        // A*: unit heuristic costs, and real ones where the task has them (the plan cost is the task's either way)
        for (heuristics::Costs c : costs)
        {
            if (row.kind == heuristics::Kind::Blind && c == heuristics::Costs::Real)
                continue;
            search::BestFirstOptions co = cpu_search(row.kind, ~u64{0});
            co.heuristic.costs = c;
            const search::BestFirstResult cr = search::astar_eager(*task, co);
            ASSERT_EQ(cr.status, search::SearchStatus::Solved) << cr.message;
            EXPECT_EQ(cr.cost, row.cost);
            cuda::DeviceBestFirstOptions o = device_search(row.kind, batch);
            o.search.heuristic.costs = c;
            const cuda::DeviceBestFirstResult d = cuda::astar(ctx, task, o);
            std::printf("DEVICE_VS_CPU %s %s %s cpu expanded %llu cost %g device B=%u expanded %llu steps %llu cost %g overhead %.3f\n",
                        name.c_str(), kind_name(row.kind), c == heuristics::Costs::Real ? "real" : "unit",
                        static_cast<unsigned long long>(cr.stats.expanded), cr.cost, batch,
                        static_cast<unsigned long long>(d.result.stats.expanded), static_cast<unsigned long long>(d.device.steps),
                        d.result.cost, static_cast<double>(d.result.stats.expanded) / static_cast<double>(std::max<u64>(1, cr.stats.expanded)));
            ASSERT_EQ(d.result.status, search::SearchStatus::Solved) << d.result.message;
            EXPECT_EQ(d.result.cost, cr.cost);
            EXPECT_EQ(replay(*task, task->initial_state(), d.result.plan), cr.cost);
            ++run;
        }
    }
    EXPECT_GT(run, 0u);
}

/// Costs on the device from cost programs (five cost parameters, a static function of more than 2^24 keys; as one
/// increase of total-cost and as two): the CPU's search at batch 1, its optimal cost at larger batches; non-integral
/// costs are refused.
TEST(DeviceHeuristicsPddl, CostProgramsEqualTheCpu)
{
    SKIP_WITHOUT_GPU();
    const cuda::ContextPtr ctx = context();
    const auto make = [](const std::string& hop, u32 n)
    {
        return Task::create(*frontend::Domain::from_string(test::wide_domain(hop), "d.pddl")->instantiate_string(test::wide_problem(n), "p.pddl"));
    };
    for (const auto& [n, split] : {std::pair{30u, false}, std::pair{31u, false}, std::pair{30u, true}})
    {
        TaskPtr task = make(test::k_wide_integral, n);
        if (split)
        {
            task = Task::create(test::split_increases(task->data()));
            ASSERT_EQ(heuristics::ActionCosts(*task).cost_terms(0).size(), 2u);
        }
        ASSERT_EQ(heuristics::ActionCosts(*task).cost_parameters(0).size(), 5u);
        ASSERT_TRUE(cuda::best_first_unsupported(*task, {}).empty()) << cuda::best_first_unsupported(*task, {});
        for (heuristics::Kind k : {heuristics::Kind::Blind, heuristics::Kind::Max})
        {
            const std::string what = "wide " + std::to_string(n) + (split ? " split " : " ") + kind_name(k);
            const search::BestFirstResult c = search::astar_eager(*task, cpu_search(k, ~u64{0}));
            ASSERT_EQ(c.status, search::SearchStatus::Solved) << what;
            expect_same_search(cuda::astar(ctx, task, device_search(k, 1)).result, c, true, "A* " + what);
            const cuda::DeviceBestFirstResult d = cuda::astar(ctx, task, device_search(k, 64));
            ASSERT_EQ(d.result.status, search::SearchStatus::Solved) << what;
            EXPECT_EQ(d.result.cost, c.cost) << what;
            EXPECT_EQ(replay(*task, task->initial_state(), d.result.plan), c.cost) << what;
            if (k == heuristics::Kind::Max)
                expect_same_search(cuda::gbfs(ctx, task, device_search(k, 1)).result, search::gbfs_eager(*task, cpu_search(k, ~u64{0})),
                                   false, "GBFS " + what);
        }
    }
    // real costs: refused (u32 g values), as before
    const TaskPtr real = make(test::k_wide_real, 30);
    EXPECT_FALSE(cuda::best_first_unsupported(*real, {}).empty());
    EXPECT_THROW((void)cuda::astar(ctx, real, device_search(heuristics::Kind::Blind, 8)), std::invalid_argument);
}
#endif
}  // namespace
TEST_P(CudaHeuristicSuite, H2AndSetAdditiveEqualTheirReferences)
{
    SKIP_WITHOUT_GPU();
    const auto& [name, frozen] = GetParam();
    if (beyond_budget(name, frozen))
    {
        EXPECT_TRUE(refused(name, frozen, {heuristics::Kind::H2, heuristics::Kind::SetAdditive}));
        GTEST_SKIP() << "grounding beyond the budget";
    }
    const TaskPtr task = load(name, frozen);
    const auto R = grounding(*task);
    const auto ctx = context();
    // Fixed seeded samples keep the quadratic evaluation bounded even for large groundings.
    const auto states = device_ref_walks(*task, sanitizer_size() ? 1 : 4, sanitizer_size() ? 3 : 15, 1701);
    const auto rows = upload(ctx, *task, states);
    std::vector<heuristics::Costs> costs{heuristics::Costs::Unit};
    if (!heuristics::ActionCosts(*task).unit() && R->real_costs_available())
        costs.push_back(heuristics::Costs::Real);
    for (auto k : {heuristics::Kind::H2, heuristics::Kind::SetAdditive})
        for (auto c : costs)
        {
            SCOPED_TRACE(std::string(kind_name(k)) + (c == heuristics::Costs::Real ? " real" : " unit"));
            cuda::DeviceHeuristicOptions o;
            o.kind = k;
            o.costs = c;
            o.relaxed = R;
            if (k == heuristics::Kind::H2 && R->num_props() > cuda::DeviceHeuristic::k_h2_max_props)
            {
                EXPECT_THROW((void)cuda::DeviceHeuristic(ctx, task, o), std::invalid_argument);
                std::printf("PAIR_LIMIT %s %u propositions limit %u\n", name.c_str(), R->num_props(),
                            cuda::DeviceHeuristic::k_h2_max_props);
                continue;
            }
            cuda::DeviceHeuristic h(ctx, task, o);
            auto cpu = cpu_heuristic(*task, k, c, R);
            const auto got = eval_u32(h, rows);
            const auto got64 = eval_f64(h, rows);
            u64 mismatches = 0, dead = 0;
            for (usize i = 0; i < states.size(); ++i)
            {
                const f64 v = cpu->evaluate(states[i].view());
                mismatches += got[i] != as_u32(v) || got64[i] != v;
                dead += v == heuristics::k_dead_end;
                EXPECT_EQ(got[i], as_u32(v)) << i;
                EXPECT_EQ(got64[i], v) << i;
            }
            std::printf("PAIR_EQUAL %s %s %s %s P %u O %u states %zu mismatches %llu dead %llu\n",
                        name.c_str(), frozen ? "frozen" : "lazy", kind_name(k),
                        c == heuristics::Costs::Real ? "real" : "unit", R->num_props(), R->num_ops(), states.size(),
                        static_cast<unsigned long long>(mismatches), static_cast<unsigned long long>(dead));
            EXPECT_EQ(h.evaluate(states), got64);
            if (name == "folding-opt23-adl__p01" && k == heuristics::Kind::H2)
                for (u32 repeat = 0; repeat < 8; ++repeat)
                {
                    EXPECT_EQ(eval_u32(h, rows), got);
                }
        }
}

TEST_P(CudaHeuristicSuite, LmCutEqualsTheCpu)
{
    SKIP_WITHOUT_GPU();
    const auto& [name, frozen] = GetParam();
    if (beyond_budget(name, frozen))
    {
        EXPECT_TRUE(refused(name, frozen, {heuristics::Kind::LmCut}));
        GTEST_SKIP() << "grounding beyond the budget";
    }
    const TaskPtr task = load(name, frozen);
    const auto R = grounding(*task);
    const auto ctx = context();
    // (the CPU's LM-cut bounds the sample: it takes many passes per state on large groundings)
    const auto states = device_ref_walks(*task, sanitizer_size() ? 1 : 4, sanitizer_size() ? 3 : 20, 2207);
    const auto rows = upload(ctx, *task, states);
    std::vector<heuristics::Costs> costs{heuristics::Costs::Unit};
    if (!heuristics::ActionCosts(*task).unit() && R->real_costs_available())
        costs.push_back(heuristics::Costs::Real);
    for (auto c : costs)
    {
        SCOPED_TRACE(c == heuristics::Costs::Real ? "real" : "unit");
        cuda::DeviceHeuristicOptions o;
        o.kind = heuristics::Kind::LmCut;
        o.costs = c;
        o.relaxed = R;
        cuda::DeviceHeuristic h(ctx, task, o);
        auto cpu = cpu_heuristic(*task, o.kind, c, R);
        const auto got = eval_u32(h, rows);
        const auto got64 = eval_f64(h, rows);
        u64 failures = 0;
        for (usize i = 0; i < states.size() && failures < 5; ++i)
        {
            const f64 want = cpu->evaluate(states[i].view());
            if (got[i] != as_u32(want) || got64[i] != want)
            {
                ADD_FAILURE() << "state " << i << ": device " << got[i] << " / " << got64[i] << ", expected " << want;
                ++failures;
            }
        }
        EXPECT_EQ(h.stats().fallbacks, 0u);
    }
}

TEST(CudaHeuristic, LmCutScratchBudgetBoundsResidentStates)
{
    SKIP_WITHOUT_GPU();
    const auto ctx = context();
    const auto task = load("depot__p02", true);
    cuda::DeviceHeuristicOptions o;
    o.kind = heuristics::Kind::LmCut;
    o.relaxed = grounding(*task);
    cuda::DeviceHeuristic base(ctx, task, o);
    const u64 NP = u64{o.relaxed->num_props()} + 2, O = o.relaxed->num_ops(), GA = o.relaxed->num_ground_actions();
    const u64 lane = (7 * NP + 3 * O + 2 + GA + (GA + 31) / 32) * sizeof(u32);
    o.max_scratch_bytes = lane - 1;
    try
    {
        (void)cuda::DeviceHeuristic(ctx, task, o);
        FAIL() << "accepted a state beyond the scratch budget";
    }
    catch (const std::invalid_argument& e)
    {
        const std::string msg = e.what();
        EXPECT_NE(msg.find("max_scratch_bytes"), std::string::npos) << msg;
        EXPECT_NE(msg.find(std::to_string(lane - 1)), std::string::npos) << msg;
    }
    const auto states = device_ref_walks(*task, 4, 30, 19);
    const auto want = base.evaluate(states);
    // one state at a time, then a few lanes, then one warp
    for (const u64 lanes : {u64{1}, u64{5}, u64{32}})
    {
        SCOPED_TRACE(lanes);
        o.max_scratch_bytes = lanes * lane;
        cuda::DeviceHeuristic few(ctx, task, o);
        EXPECT_EQ(few.stats().threads, lanes);
        EXPECT_EQ(few.stats().blocks, 1u);
        EXPECT_EQ(few.evaluate(states), want);
    }
}

TEST(CudaBestFirst, LmCutBatchesFindOptimalPlans)
{
    SKIP_WITHOUT_GPU();
    const auto ctx = context();
    const std::vector<std::string> names = {"depot__p02", "blocks__probBLOCKS-8-0", "gripper__prob05"};
    for (const std::string& name : names)
    {
        SCOPED_TRACE(name);
        const TaskPtr task = load(name, true);
        auto co = cpu_search(heuristics::Kind::LmCut, sanitizer_size() ? 40 : 100000);
        const search::BestFirstResult c = search::astar_eager(*task, co);
        const cuda::DeviceBestFirstResult d =
            cuda::astar(ctx, task, device_search(heuristics::Kind::LmCut, sanitizer_size() ? 8 : 64,
                                                 sanitizer_size() ? 40 : 100000));
        if (c.status == search::SearchStatus::Solved && !sanitizer_size())
        {
            ASSERT_EQ(d.result.status, search::SearchStatus::Solved);
            EXPECT_EQ(d.result.cost, c.cost);
            EXPECT_EQ(replay(*task, task->initial_state(), d.result.plan), c.cost);
        }
        if (sanitizer_size())
            break;
    }
}

TEST(CudaHeuristic, H2ScratchBudgetBoundsResidentStates)
{
    SKIP_WITHOUT_GPU();
    const auto ctx = context();
    const auto task = load("depot__p02", true);
    cuda::DeviceHeuristicOptions o;
    o.kind = heuristics::Kind::H2;
    o.relaxed = grounding(*task);
    cuda::DeviceHeuristic base(ctx, task, o);
    const u64 bytes = base.stats().group_bytes;
    o.max_scratch_bytes = bytes - 1;
    try
    {
        (void)cuda::DeviceHeuristic(ctx, task, o);
        FAIL() << "accepted a table beyond the scratch budget";
    }
    catch (const std::invalid_argument& e)
    {
        const std::string msg = e.what();
        EXPECT_NE(msg.find(std::to_string(o.relaxed->num_props()) + " propositions"), std::string::npos);
        EXPECT_NE(msg.find(std::to_string(bytes - 1)), std::string::npos);
    }
    o.max_scratch_bytes = bytes;
    cuda::DeviceHeuristic one(ctx, task, o);
    EXPECT_EQ(one.stats().blocks, 1u);
    EXPECT_FALSE(one.stats().shared);
    EXPECT_FALSE(one.stats().warp_groups);
    const auto states = device_ref_walks(*task, 3, 6, 19);
    EXPECT_EQ(one.evaluate(states), base.evaluate(states));
    o.threads = 64;
    o.warp_groups = 1;
    o.variant = cuda::HeuristicVariant::Frontier;
    cuda::DeviceHeuristic other(ctx, task, o);
    EXPECT_EQ(other.evaluate(states), base.evaluate(states));
}

class CudaPairSearch : public ::testing::TestWithParam<std::tuple<const char*, heuristics::Kind, bool, bool>>
{
};

std::string pair_search_name(const ::testing::TestParamInfo<CudaPairSearch::ParamType>& info)
{
    const auto [name, k, greedy, single] = info.param;
    std::string n = std::string(name) + "_" + kind_name(k) + (greedy ? "_gbfs" : "_astar") + (single ? "_one" : "_batch");
    std::replace_if(n.begin(), n.end(), [](char c) { return !std::isalnum(static_cast<unsigned char>(c)); }, '_');
    return n;
}

TEST_P(CudaPairSearch, ReturnsValidPlansAndH2OptimalCosts)
{
    SKIP_WITHOUT_GPU();
    const auto ctx = context();
    const auto [name, k, greedy, single] = GetParam();
    const u32 batch = single ? 1u : sanitizer_size() ? 8u : 64u;
    const u64 budget = sanitizer_size() ? 40 : 100000;
    const auto task = load(name, false);
    const auto R = grounding(*task);
    auto o = device_search(k, batch, budget);
    o.search.heuristic.relaxed = R;
    const auto r = greedy ? cuda::gbfs(ctx, task, o) : cuda::astar(ctx, task, o);
    if (r.result.status == search::SearchStatus::Solved)
    {
        EXPECT_EQ(replay(*task, task->initial_state(), r.result.plan), r.result.cost);
        if (!greedy && k == heuristics::Kind::H2)
        {
            auto co = cpu_search(heuristics::Kind::H2, budget);
            co.heuristic.relaxed = R;
            const auto optimal = search::astar_eager(*task, co);
            EXPECT_EQ(optimal.status, search::SearchStatus::Solved);
            EXPECT_EQ(r.result.cost, optimal.cost);
        }
    }
    if (!sanitizer_size())
    {
        EXPECT_EQ(r.result.status, search::SearchStatus::Solved);
    }
    std::printf("PAIR_SEARCH %s %s %s batch %u solved %d cost %g\n", name, kind_name(k), greedy ? "gbfs" : "astar", batch,
                r.result.status == search::SearchStatus::Solved, r.result.cost);
}

INSTANTIATE_TEST_SUITE_P(
    Tasks, CudaPairSearch,
    ::testing::Combine(::testing::Values("depot__p02", "blocks__probBLOCKS-8-0", "pegsol-08-strips__p22"),
                       ::testing::Values(heuristics::Kind::H2, heuristics::Kind::SetAdditive), ::testing::Bool(),
                       ::testing::Bool()),
    pair_search_name);

TEST(CudaHeuristic, H2RefusesTooManyPropositions)
{
    SKIP_WITHOUT_GPU();
    const auto task = initial_proposition_task(cuda::DeviceHeuristic::k_h2_max_props + 1);
    cuda::DeviceHeuristicOptions o;
    o.kind = heuristics::Kind::H2;
    try
    {
        (void)cuda::DeviceHeuristic(context(), task, o);
        FAIL() << "accepted too many propositions";
    }
    catch (const std::invalid_argument& e)
    {
        const std::string msg = e.what();
        EXPECT_NE(msg.find("8192 propositions"), std::string::npos);
        EXPECT_NE(msg.find("8191"), std::string::npos);
    }
}

#if defined(MYMYR_DEVICE_HEURISTICS_FRONTEND)
TEST(CudaHeuristic, H2MutexesConditionalEffectsAndSetAdditiveAxiomUnions)
{
    SKIP_WITHOUT_GPU();
    const auto ctx = context();
    const auto domain = frontend::Domain::from_string(R"(
(define (domain pairs)
 (:requirements :strips :negative-preconditions :conditional-effects :derived-predicates :action-costs)
 (:predicates (p) (q) (r) (s) (both))
 (:functions (total-cost))
 (:derived (both) (and (r) (s)))
 (:action flip :parameters () :precondition (p)
  :effect (and (q) (not (p)) (increase (total-cost) 2)))
 (:action flop :parameters () :precondition (q)
  :effect (and (p) (not (q)) (increase (total-cost) 0)))
 (:action together :parameters () :precondition (p)
  :effect (and (when (q) (r)) (when (p) (s)) (not (q)) (increase (total-cost) 3)))
 (:action reach :parameters () :precondition (q)
  :effect (and (r) (s) (increase (total-cost) 1))))
)");
    for (const char* goal : {"(and (p) (q))", "(both)", "(and (r) (s))", "(and (not (p)) (q))", "(and)"})
    {
        const auto task = Task::create(*domain->instantiate_string(std::string("(define (problem pair) (:domain pairs) ") +
                "(:init (p) (= (total-cost) 0)) (:goal " + goal + ") (:metric minimize (total-cost)))"));
        const auto states = device_ref_walks(*task, 5, 8, 1337);
        const auto R = grounding(*task);
        for (auto k : {heuristics::Kind::H2, heuristics::Kind::SetAdditive})
            for (auto c : {heuristics::Costs::Unit, heuristics::Costs::Real})
            {
                SCOPED_TRACE(std::string(goal) + " " + kind_name(k));
                auto cpu = cpu_heuristic(*task, k, c, R);
                std::vector<f64> expected;
                cuda::DeviceHeuristicOptions o;
                o.kind = k;
                o.costs = c;
                o.relaxed = R;
                cuda::DeviceHeuristic h(ctx, task, o);
                for (const auto& state : states)
                    expected.push_back(cpu->evaluate(state.view()));
                for (auto variant : {cuda::HeuristicVariant::Sweep, cuda::HeuristicVariant::Frontier})
                    for (bool global : {false, true})
                    {
                        o.variant = variant;
                        o.force_global = global;
                        cuda::DeviceHeuristic other(ctx, task, o);
                        EXPECT_EQ(other.evaluate(states), expected);
                    }
                if (std::string(goal) == "(and (p) (q))" && k == heuristics::Kind::H2)
                {
                    EXPECT_EQ(expected[0], heuristics::k_dead_end);
                }
            }
    }
}
#endif

TEST(CudaHeuristic, H2AndSetAdditiveHandleEmptyGroundings)
{
    SKIP_WITHOUT_GPU();
    const auto ctx = context();
    const auto task = initial_proposition_task(0);
    const std::vector<State> states{task->initial_state()};
    for (auto k : {heuristics::Kind::H2, heuristics::Kind::SetAdditive})
    {
        cuda::DeviceHeuristicOptions o;
        o.kind = k;
        cuda::DeviceHeuristic h(ctx, task, o);
        EXPECT_EQ(h.evaluate(states), std::vector<f64>{0});
        EXPECT_EQ(cpu_value(*task, o, states[0].view()), 0);
        if (k == heuristics::Kind::H2)
        {
            EXPECT_GE(h.stats().group_bytes, 16u);
        }
    }
}

TEST(CudaHeuristic, H2AndSetAdditiveRejectInvalidSlotsAndIgnoreNumericTails)
{
    SKIP_WITHOUT_GPU();
    const auto ctx = context();
    const auto task = load("depot__p02", true);
    const u32 slots = task->atoms().fluent_slots();
    std::vector<u64> words(bits::words_for(slots + 1), 0);
    words[slots / 64] |= u64{1} << (slots % 64);
    const std::vector<State> bad{State(words.data(), static_cast<u32>(words.size()))};
    const auto rows = upload(ctx, *task, bad);
    const auto numeric = Task::from_text_file(std::string(MYMYR_TEST_DATA_DIR) + "/numeric_tasks/cs-counters.txt");
    for (auto k : {heuristics::Kind::H2, heuristics::Kind::SetAdditive})
    {
        cuda::DeviceHeuristicOptions o;
        o.kind = k;
        cuda::DeviceHeuristic h(ctx, task, o);
        EXPECT_THROW((void)eval_u32(h, rows), std::invalid_argument);
        const std::vector<State> good{task->initial_state()};
        EXPECT_EQ(h.evaluate(good)[0], cpu_value(*task, o, good[0].view()));
        EXPECT_TRUE(cuda::DeviceHeuristic::unsupported(*numeric, o).empty());
        cuda::DeviceHeuristic nh(ctx, numeric, o);
        const std::vector<State> initial{numeric->initial_state()};
        EXPECT_EQ(nh.evaluate(initial)[0], cpu_value(*numeric, o, initial[0].view()));
    }
}

#if defined(MYMYR_DEVICE_HEURISTICS_FRONTEND)
TEST(CudaHeuristic, SetAdditiveMatchesCpuWithoutSupporterTies)
{
    SKIP_WITHOUT_GPU();
    const auto domain = frontend::Domain::from_string(R"(
(define (domain union)
 (:requirements :strips :derived-predicates :action-costs)
 (:predicates (p) (r) (s) (both)) (:functions (total-cost))
 (:derived (both) (and (r) (s)))
 (:action together :parameters () :precondition (p)
  :effect (and (r) (s) (increase (total-cost) 3))))
)");
    const auto task = Task::create(*domain->instantiate_string(R"(
(define (problem union) (:domain union)
 (:init (p) (= (total-cost) 0)) (:goal (both)) (:metric minimize (total-cost)))
)"));
    const auto R = grounding(*task);
    const auto ctx = context();
    const std::vector<State> states{task->initial_state()};
    for (auto c : {heuristics::Costs::Unit, heuristics::Costs::Real})
    {
        cuda::DeviceHeuristicOptions o;
        o.kind = heuristics::Kind::SetAdditive;
        o.costs = c;
        o.relaxed = R;
        cuda::DeviceHeuristic h(ctx, task, o);
        auto cpu = cpu_heuristic(*task, o.kind, c, R);
        EXPECT_EQ(h.evaluate(states)[0], cpu->evaluate(states[0].view()));
        EXPECT_EQ(cpu_value(*task, o, states[0].view()), c == heuristics::Costs::Unit ? 2 : 6);
    }
    for (auto k : {heuristics::Kind::H2, heuristics::Kind::SetAdditive})
        for (bool greedy : {false, true})
        {
            auto o = device_search(k, 8, 64);
            o.search.heuristic.costs = heuristics::Costs::Real;
            o.search.heuristic.relaxed = R;
            const auto r = greedy ? cuda::gbfs(ctx, task, o) : cuda::astar(ctx, task, o);
            ASSERT_EQ(r.result.status, search::SearchStatus::Solved);
            EXPECT_EQ(replay(*task, states[0], r.result.plan), 3);
            auto co = cpu_search(heuristics::Kind::H2, 64);
            co.heuristic.costs = heuristics::Costs::Real;
            co.heuristic.relaxed = R;
            EXPECT_EQ(r.result.cost, search::astar_eager(*task, co).cost);
        }
}
#endif

#if defined(MYMYR_DEVICE_HEURISTICS_FRONTEND)
/// Zero and fractional action costs: the device heuristics follow the task's objective by default (h_max and h² are
/// 0.75 where the cheapest plan costs 0.75 and the shortest one 1), and device A* on the numeric variant is optimal.
TEST(DeviceHeuristicsPddl, ZeroAndFractionalCostsByDefault)
{
    SKIP_WITHOUT_GPU();
    auto make = [](const char* fluent)
    {
        const std::string domain = std::string(R"((define (domain d) (:requirements :strips :action-costs :numeric-fluents)
 (:predicates (a) (b) (goal)) (:functions (total-cost) (price) (n))
 (:action direct :parameters () :precondition (and) :effect (and (goal) (increase (total-cost) 1)))
 (:action s1 :parameters () :precondition (and) :effect (and (a) (increase (total-cost) 0)))
 (:action s2 :parameters () :precondition (a) :effect (and (b) (increase (total-cost) 0.25)))
 (:action s3 :parameters () :precondition (b) :effect (and (goal) (increase (total-cost) (price)) )") +
                                   fluent + ")))";
        const auto d = frontend::Domain::from_string(domain, "d.pddl");
        return Task::create(*d->instantiate_string("(define (problem p) (:domain d) (:init (= (total-cost) 0) (= (price) 0.5) "
                                                   "(= (n) 0)) (:goal (goal)) (:metric minimize (total-cost)))",
                                                   "p.pddl"));
    };
    const cuda::ContextPtr ctx = context();
    const TaskPtr classical = make("");
    for (heuristics::Kind k : {heuristics::Kind::Max, heuristics::Kind::H2})
    {
        cuda::DeviceHeuristicOptions o;
        o.kind = k;
        cuda::DeviceHeuristic h(ctx, classical, o);
        EXPECT_EQ(h.cost_scale(), 100);
        const std::vector<State> states{classical->initial_state()};
        EXPECT_EQ(h.evaluate(states).at(0), 0.75) << kind_name(k);
        EXPECT_EQ(cpu_value(*classical, o, states[0].view()), 0.75) << kind_name(k);
        o.costs = heuristics::Costs::Unit;
        cuda::DeviceHeuristic unit(ctx, classical, o);
        EXPECT_EQ(unit.evaluate(states).at(0), 1) << kind_name(k);
    }
    const TaskPtr numeric = make("(increase (n) 1)");
    ASSERT_GT(numeric->numeric_slots(), 0u);
    for (heuristics::Kind k : {heuristics::Kind::Blind, heuristics::Kind::Max, heuristics::Kind::H2})
    {
        const cuda::DeviceBestFirstResult r = cuda::astar(ctx, numeric, device_search(k, 16));
        ASSERT_EQ(r.result.status, search::SearchStatus::Solved) << r.result.message;
        EXPECT_EQ(r.result.cost, 0.75) << kind_name(k);
        EXPECT_EQ(r.result.plan.size(), 3u) << kind_name(k);
    }
}

/// A metric that is undefined in a reached state stops device A* with the error that names it.
TEST(DeviceHeuristicsPddl, UndefinedMetricIsAnError)
{
    SKIP_WITHOUT_GPU();
    const auto d = frontend::Domain::from_string(R"((define (domain d) (:requirements :strips :numeric-fluents)
 (:predicates (done)) (:functions (x) (y))
 (:action zero :parameters () :precondition (and) :effect (assign (y) 0))
 (:action finish :parameters () :precondition (and) :effect (and (done) (increase (x) 1)))))",
                                                 "d.pddl");
    const TaskPtr task = Task::create(*d->instantiate_string(
        "(define (problem p) (:domain d) (:init (= (x) 1) (= (y) 1)) (:goal (done)) (:metric minimize (/ (x) (y))))", "p.pddl"));
    try
    {
        (void) cuda::astar(context(), task, device_search(heuristics::Kind::Blind, 4));
        ADD_FAILURE() << "an undefined metric value";
    }
    catch (const std::domain_error& e)
    {
        EXPECT_NE(std::string(e.what()).find("is undefined in a reached state"), std::string::npos) << e.what();
    }
}

namespace
{
/// An unsolvable task with 3 * 2^21 reachable states that h_FF takes for solvable: p and q each use up the key. The
/// preferred operators lead straight into the two dead ends; the switches span the rest of the space.
TaskPtr trap_task()
{
    std::string objects, init = "(key)";
    for (int i = 0; i < 21; ++i)
    {
        const std::string x = "o" + std::to_string(i);
        objects += ' ' + x;
        init += " (off " + x + ')';
    }
    const auto d = frontend::Domain::from_string(R"((define (domain trap) (:requirements :strips)
 (:predicates (key) (p) (q) (on ?x) (off ?x))
 (:action p :parameters () :precondition (key) :effect (and (p) (not (key))))
 (:action q :parameters () :precondition (key) :effect (and (q) (not (key))))
 (:action set :parameters (?x) :precondition (off ?x) :effect (and (on ?x) (not (off ?x))))
 (:action unset :parameters (?x) :precondition (on ?x) :effect (and (off ?x) (not (on ?x))))))",
                                                 "d.pddl");
    return Task::create(*d->instantiate_string("(define (problem p) (:domain trap) (:objects" + objects +
                                                   ") (:init " + init + ") (:goal (and (p) (q))))",
                                               "p.pddl"));
}

/// Requests `token` after a moment, from another thread, until the returned thread is joined.
std::jthread cancel_soon(const search::CancelToken& token)
{
    return std::jthread(
        [token]
        {
            std::this_thread::sleep_for(std::chrono::milliseconds(300));
            token.request();
        });
}
}  // namespace

TEST(DeviceHeuristicsPddl, AnytimeSearchIsCancelled)
{
    SKIP_WITHOUT_GPU();
    const cuda::ContextPtr ctx = context();
    const TaskPtr task = trap_task();
    for (const bool before : {true, false})
    {
        SCOPED_TRACE(before ? "requested before the call" : "requested during the search");
        cuda::DeviceAnytimeOptions o;
        o.search.heuristic.kind = heuristics::Kind::Blind;
        o.batch = 1000;
        std::jthread canceller;
        if (before)
            o.search.control.cancel.request();
        else
            canceller = cancel_soon(o.search.control.cancel);
        const cuda::DeviceAnytimeResult r = cuda::anytime_astar(ctx, task, o);
        EXPECT_EQ(r.result.status, search::SearchStatus::Cancelled) << status_name(r.result.status);
        ASSERT_EQ(r.result.iterations.size(), 1u);
        EXPECT_EQ(r.result.iterations[0].status, search::SearchStatus::Cancelled);
        EXPECT_EQ(r.result.stats.expanded > 0, !before);
    }
}

TEST(DeviceHeuristicsPddl, EnforcedHillClimbingIsCancelled)
{
    SKIP_WITHOUT_GPU();
    const cuda::ContextPtr ctx = context();
    const TaskPtr task = trap_task();
    struct Case
    {
        const char* what;
        heuristics::Kind kind;
        search::EhcOptions::Helpful helpful;
        bool before, fallback;
    };
    using Helpful = search::EhcOptions::Helpful;
    const Case cases[] = {
        {"requested before the call", heuristics::Kind::FF, Helpful::Only, true, false},
        {"requested during a lookahead", heuristics::Kind::Blind, Helpful::Auto, false, false},
        // (the helpful lookahead fails within a few states)
        {"requested during the fallback", heuristics::Kind::FF, Helpful::Only, false, true},
    };
    for (const Case& c : cases)
    {
        SCOPED_TRACE(c.what);
        cuda::DeviceEhcOptions o;
        o.search.heuristic.kind = c.kind;
        o.search.helpful_actions = c.helpful;
        std::jthread canceller;
        if (c.before)
            o.search.control.cancel.request();
        else
            canceller = cancel_soon(o.search.control.cancel);
        const cuda::DeviceEhcResult r = cuda::ehc(ctx, task, o);
        EXPECT_EQ(r.result.status, search::SearchStatus::Cancelled) << status_name(r.result.status);
        EXPECT_EQ(r.result.ehc.fallback, c.fallback);
        EXPECT_EQ(r.result.stats.expanded > 0, !c.before);
    }
}
#endif
