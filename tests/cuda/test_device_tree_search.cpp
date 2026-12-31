// Tree searches of a batch on the device (cuda::DeviceBatchSearch with Algorithm::Tree; GPU 0: CUDA_VISIBLE_DEVICES=0,
// the tests skip without a device) against the host engine (rl::HostBatchSearch): after init, every advance and every
// supply_tree, every array of the searches is equal byte for byte, and at the end the results and the paths.
//   - goals of the instances and goals given as masks, noise on and off, revisits masked and kept, max_depth;
//   - too few edges and too few successor rows, logits and values that are NaN, costs of actions;
//   - numeric tasks, instances of several sizes, arrays that a search used before;
//   - results into fewer rows than the starts have successors.

#include "../cpp/support/distance_rows.hpp"
#include "mymyr/core/hash.hpp"
#include "mymyr/cuda/batch_search.hpp"
#include "mymyr/cuda/runtime.hpp"
#include "mymyr/rl/task_suite.hpp"
#include "mymyr/rl/tree_search.hpp"
#include "mymyr/task/task.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cstring>
#include <limits>
#include <map>
#include <string>
#include <vector>

using namespace mymyr;
namespace bs = mymyr::rl::batch_search;

#define SKIP_WITHOUT_GPU()                        \
    do                                            \
    {                                             \
        if (cuda::device_count() == 0)            \
            GTEST_SKIP() << "no CUDA device";     \
    } while (0)

namespace
{
cuda::ContextPtr context()
{
    static const cuda::ContextPtr c = []
    {
        cuda::ContextOptions o;
        o.max_bytes = u64{3} << 30;  // the GPU is shared
        return cuda::DeviceContext::create(0, o);
    }();
    return c;
}

u64 bytes_of(const rl::BatchSearchArray& s)
{
    u64 size = rl::dtype_bytes(s.dtype);
    for (const i64 d : s.shape)
        size *= static_cast<u64>(d);
    return size;
}

void copy(void* to, const void* from, u64 bytes, cudaMemcpyKind kind)
{
    if (!bytes)
        return;
    cuda::check(cudaMemcpyAsync(to, from, bytes, kind, context()->stream()), "cudaMemcpyAsync");
    cuda::check(cudaStreamSynchronize(context()->stream()), "cudaStreamSynchronize");
}

u64 hash_of(const u64* row, u32 words, u64 salt)
{
    u64 h = salt;
    for (u32 w = 0; w < words; ++w)
        h = hash::mix64(h ^ row[w]);
    return h;
}

struct Options
{
    bool goals = false;  // goals are given: one atom each
    bool noise = true;
    bool bad = false;    // some logits and values are NaN
    u32 again = 1;       // how often the searches start in the same arrays
};

/// What the runs did (to check that they cover what they are meant to).
struct Seen
{
    u64 steps = 0, simulations = 0, goals = 0, clipped = 0;
    std::map<u32, u32> status, reason;
};

/// The host engine and the device engine with their arrays.
class Pair
{
public:
    Pair(const std::vector<TaskPtr>& tasks, const rl::BatchSearchConfig& config)
        : m_suite(rl::TaskSuite::group(tasks)), m_host(m_suite, config), m_device(context(), m_suite, 0, config)
    {
        m_a.searches = m_d.searches = config.searches;
        for (const rl::BatchSearchArray& s : m_host.layout())
        {
            auto& h = m_buffers[s.name];
            h.assign(bytes_of(s) / 8 + 1, 0);
            rl::HostBatchSearch::assign(m_a, s.name, h.data());
            rl::HostBatchSearch::assign(m_d, s.name, zeros(s));
        }
        for (const rl::BatchSearchArray& s : m_device.scratch_layout())
            EXPECT_TRUE(cuda::DeviceBatchSearch::assign_scratch(m_scratch, s.name, zeros(s))) << s.name;
        EXPECT_TRUE(m_device.async_unsupported(m_host.config().parents).empty());
    }

    void run(const std::vector<i32>& ids, const Options& o, Seen& seen, const std::string& what)
    {
        const rl::BatchSearchConfig& c = m_host.config();
        const u32 n = static_cast<u32>(ids.size()), W = m_suite->words(), R = W + m_suite->numeric_words();
        const cudaStream_t s = context()->stream();
        std::vector<u64> starts(usize{n} * R), pos(usize{n} * W), neg(usize{n} * W), env(n), draws(n);
        std::vector<f32> logits(c.successors), values(c.parents);
        const cuda::DeviceBuffer dlogits(context(), logits.size() * sizeof(f32), s),
            dvalues(context(), values.size() * sizeof(f32), s);
        for (u32 b = 0; b < n; ++b)
        {
            m_suite->initial_row(static_cast<u32>(ids[b]), starts.data() + usize{b} * R, W, m_suite->numeric_words());
            const u32 slots = std::min(m_suite->task(static_cast<u32>(ids[b]))->atoms().fluent_slots(), 64u);
            pos[usize{b} * W] = u64{1} << (b % slots);
            env[b] = b * 7 + 1;
        }
        const rl::RowGoalMasks goals{{pos.data(), n, W, W}, {neg.data(), n, W, W}};
        const rl::StateBatchView from{starts.data(), n, W, R, m_suite->numeric_words()};
        for (u32 again = 0; again < o.again; ++again)
        {
            std::ranges::fill(draws, u64{again});
            m_host.init(m_a, ids.data(), from, o.goals ? &goals : nullptr);
            m_device.init(m_d, m_scratch, ids.data(), from, o.goals ? &goals : nullptr, s);
            m_host.draws(m_a, 0x9e3779b97f4a7c15ull, env.data(), draws.data(), o.noise);
            for (const char* name : {"seeds", "env_ids", "draws", "noise"})
                upload(name);
            ASSERT_NO_FATAL_FAILURE(compare(what + " after init " + std::to_string(again)));
            for (u32 step = 0; m_a.batch_control[bs::k_running]; ++step, ++seen.steps)
            {
                ASSERT_LT(step, 10'000u) << what;
                const std::string at = what + " step " + std::to_string(step) + " again " + std::to_string(again);
                m_host.advance(m_a);
                m_device.advance(m_d, m_scratch, o.goals, s);
                ASSERT_NO_FATAL_FAILURE(compare(at + " after advance"));
                // from the states and the rows alone; NaN past the live ones, which no search reads
                std::ranges::fill(logits, std::numeric_limits<f32>::quiet_NaN());
                std::ranges::fill(values, std::numeric_limits<f32>::quiet_NaN());
                const u32 parents = static_cast<u32>(m_a.count[0]);
                for (u32 p = 0; p < parents; ++p)
                {
                    const u64 h = hash_of(m_a.parent_states + usize{p} * R, R, 17);
                    values[p] = o.bad && h % 11 == 3 ? std::numeric_limits<f32>::quiet_NaN()
                                                     : static_cast<f32>(h % 128) / 128;
                }
                const u32 rows = parents ? static_cast<u32>(m_a.offsets[parents]) : 0;
                for (u32 i = 0; i < rows; ++i)
                {
                    const u64 h = hash_of(m_a.succ + usize{i} * R, R, 5);
                    logits[i] = h % 7 == 3 ? -std::numeric_limits<f32>::infinity() : static_cast<f32>(h % 9) / 4 - 1;
                    if (o.bad && h % 97 == 1)
                        logits[i] = std::numeric_limits<f32>::quiet_NaN();
                }
                copy(dlogits.data(), logits.data(), logits.size() * sizeof(f32), cudaMemcpyHostToDevice);
                copy(dvalues.data(), values.data(), values.size() * sizeof(f32), cudaMemcpyHostToDevice);
                m_host.supply_tree(m_a, logits.data(), values.data(), 16, false);
                m_device.supply_tree(m_d, m_scratch, static_cast<const f32*>(dlogits.data()),
                                     static_cast<const f32*>(dvalues.data()), 16, nullptr, s);
                ASSERT_NO_FATAL_FAILURE(compare(at + " after supply_tree"));
            }
            for (u32 b = 0; b < n; ++b)
            {
                const u32* c_b = m_a.control + usize{b} * bs::k_control_words;
                ++seen.status[c_b[bs::k_status]];
                ++seen.reason[c_b[bs::k_reason]];
                seen.simulations += c_b[rl::tree_search::control::k_simulations];
                seen.goals += static_cast<i32>(c_b[bs::k_goal_node]) >= 0;
            }
            ASSERT_NO_FATAL_FAILURE(compare_results(what, 0, seen));
            ASSERT_NO_FATAL_FAILURE(compare_results(what, 3, seen));
            ASSERT_NO_FATAL_FAILURE(compare_paths(what));
        }
    }

private:
    void* zeros(const rl::BatchSearchArray& s)
    {
        const u64 size = std::max<u64>(bytes_of(s), 8);
        cuda::DeviceBuffer& b = m_device_buffers.emplace_back(context(), size, context()->stream());
        cuda::check(cudaMemsetAsync(b.data(), 0, size, context()->stream()), "cudaMemsetAsync");
        m_of[s.name] = b.data();
        return b.data();
    }

    void upload(const std::string& name)
    {
        for (const rl::BatchSearchArray& s : m_host.layout())
            if (name == s.name)
                copy(m_of.at(name), m_buffers.at(name).data(), bytes_of(s), cudaMemcpyHostToDevice);
    }

    /// Every array but the hash tables and, past what the step wrote, the rows of the expansion.
    void compare(const std::string& what)
    {
        const u32 used = static_cast<u32>(m_a.count[0]);
        const u32 total = used ? static_cast<u32>(m_a.offsets[used]) : 0;
        for (const rl::BatchSearchArray& s : m_host.layout())
        {
            const std::string name = s.name;
            if (name == "table")
                continue;
            u64 size = bytes_of(s);
            if (s.scope == rl::BatchSearchArray::Scope::Scratch && !s.shape.empty())
            {
                const u64 row = size / static_cast<u64>(std::max<i64>(s.shape[0], 1));
                if (name.starts_with("parent_"))
                    size = row * used;
                else if (name == "offsets")
                    size = row * (used + 1);
                else if (name.starts_with("succ"))
                    size = row * total;
            }
            std::vector<u8> got(size);
            copy(got.data(), m_of.at(name), size, cudaMemcpyDeviceToHost);
            const u8* want = reinterpret_cast<const u8*>(m_buffers.at(name).data());
            if (size && std::memcmp(got.data(), want, size) != 0)
            {
                u64 first = 0;
                while (got[first] == want[first])
                    ++first;
                FAIL() << what << ": array " << name << " differs first at item "
                       << first / rl::dtype_bytes(s.dtype) << " (device byte " << int(got[first]) << ", host "
                       << int(want[first]) << ")";
            }
        }
    }

    /// The results, into all the rows that the starts need, or `short_by` rows fewer on the device.
    void compare_results(const std::string& what, u64 short_by, Seen& seen)
    {
        const u32 n = m_a.searches, L = m_suite->label_width(), N = m_host.config().max_states;
        std::vector<i64> begin(n);
        u64 total = 0;
        for (u32 b = 0; b < n; ++b)
        {
            begin[b] = static_cast<i64>(total);
            total += static_cast<u64>(m_a.num_edges[usize{b} * N]);
        }
        const u64 rows = total > short_by ? total - short_by : 0;
        seen.clipped += rows < total;
        std::vector<i32> action(n), schema(n), binding(usize{n} * std::max(L, 1u)), visits(total + 1);
        std::vector<f32> value(n), raw(n), policy(total + 1), q(total + 1);
        rl::TreeSearchOutputs h{begin.data(), action.data(), schema.data(), binding.data(), value.data(),
                                raw.data(), policy.data(), visits.data(), q.data()};
        m_host.result(m_a, h);
        const cudaStream_t s = context()->stream();
        const cuda::DeviceBuffer dbegin(context(), n * 8, s), daction(context(), n * 4, s), dschema(context(), n * 4, s),
            dbinding(context(), binding.size() * 4, s), dvalue(context(), n * 4, s), draw(context(), n * 4, s),
            dpolicy(context(), (total + 1) * 4, s), dvisits(context(), (total + 1) * 4, s),
            dq(context(), (total + 1) * 4, s);
        copy(dbegin.data(), begin.data(), n * 8, cudaMemcpyHostToDevice);
        for (const cuda::DeviceBuffer* b : {&dpolicy, &dvisits, &dq})  // past `rows`: untouched
            cuda::check(cudaMemsetAsync(b->data(), 0, (total + 1) * 4, s), "cudaMemsetAsync");
        rl::TreeSearchOutputs d{static_cast<const i64*>(dbegin.data()), static_cast<i32*>(daction.data()),
                                static_cast<i32*>(dschema.data()),      static_cast<i32*>(dbinding.data()),
                                static_cast<f32*>(dvalue.data()),       static_cast<f32*>(draw.data()),
                                static_cast<f32*>(dpolicy.data()),      static_cast<i32*>(dvisits.data()),
                                static_cast<f32*>(dq.data())};
        m_device.tree_result(m_d, m_scratch, d, rows, s);
        auto same = [&](const cuda::DeviceBuffer& dev, const void* want, u64 items, u64 of, const char* name)
        {
            std::vector<u32> got(of), expected(of, 0);
            copy(got.data(), dev.data(), of * 4, cudaMemcpyDeviceToHost);
            if (items)
                std::memcpy(expected.data(), want, items * 4);
            EXPECT_TRUE(got == expected) << what << ": result " << name << " with " << rows << " of " << total
                                         << " rows";
        };
        same(daction, action.data(), n, n, "action");
        same(dschema, schema.data(), n, n, "schema");
        same(dbinding, binding.data(), usize{n} * L, usize{n} * L, "binding");
        same(dvalue, value.data(), n, n, "value");
        same(draw, raw.data(), n, n, "raw_value");
        same(dpolicy, policy.data(), rows, total, "policy");
        same(dvisits, visits.data(), rows, total, "visits");
        same(dq, q.data(), rows, total, "q");
    }

    void compare_paths(const std::string& what)
    {
        const u32 n = m_a.searches, L = m_suite->label_width(), steps = 12;
        std::vector<i32> node(n);
        for (u32 b = 0; b < n; ++b)  // the goal, else the last node
        {
            const u32* c_b = m_a.control + usize{b} * bs::k_control_words;
            const i32 goal = static_cast<i32>(c_b[bs::k_goal_node]);
            node[b] = goal >= 0 ? goal : static_cast<i32>(c_b[bs::k_nodes]) - 1;
        }
        std::vector<i32> schema(usize{n} * steps), binding(usize{n} * steps * std::max(L, 1u)), index(schema.size()),
            length(n), replaced(schema.size());
        m_host.paths(m_a, node.data(), steps, schema.data(), binding.data(), index.data(), length.data(),
                     replaced.data());
        const cudaStream_t s = context()->stream();
        const cuda::DeviceBuffer dnode(context(), n * 4, s), dschema(context(), schema.size() * 4, s),
            dbinding(context(), binding.size() * 4, s), dindex(context(), index.size() * 4, s),
            dlength(context(), n * 4, s), dreplaced(context(), replaced.size() * 4, s);
        copy(dnode.data(), node.data(), n * 4, cudaMemcpyHostToDevice);
        m_device.paths(m_d, m_scratch, static_cast<const i32*>(dnode.data()), steps, static_cast<i32*>(dschema.data()),
                       static_cast<i32*>(dbinding.data()), static_cast<i32*>(dindex.data()),
                       static_cast<i32*>(dlength.data()), static_cast<i32*>(dreplaced.data()), s);
        auto same = [&](const cuda::DeviceBuffer& d, const std::vector<i32>& h, u64 items, const char* name)
        {
            std::vector<i32> got(items);
            copy(got.data(), d.data(), items * 4, cudaMemcpyDeviceToHost);
            EXPECT_TRUE(std::equal(got.begin(), got.end(), h.begin())) << what << ": paths " << name;
        };
        same(dschema, schema, schema.size(), "schema");
        same(dbinding, binding, usize{n} * steps * L, "binding");
        same(dindex, index, index.size(), "index");
        same(dlength, length, n, "length");
    }

    rl::TaskSuitePtr m_suite;
    rl::HostBatchSearch m_host;
    cuda::DeviceBatchSearch m_device;
    rl::BatchSearchArrays m_a, m_d;
    cuda::BatchSearchScratch m_scratch;
    std::map<std::string, std::vector<u64>> m_buffers;
    std::map<std::string, void*> m_of;
    std::vector<cuda::DeviceBuffer> m_device_buffers;
};

rl::BatchSearchConfig config(u32 simulations, u32 searches = 6)
{
    rl::BatchSearchConfig c;
    c.algorithm = bs::Algorithm::Tree;
    c.scores = bs::Scores::Policy;
    c.searches = searches;
    c.simulations = simulations;
    c.considered = 4;
    c.max_edges = 4096;
    c.successors = 2048;
    c.gamma = 0.97;
    c.step_reward = -0.01;
    c.dead_end_reward = -1;
    return c;
}

/// The searches of `c` over instances of one domain: search b is of instance b % tasks.
void check_pair(const std::vector<TaskPtr>& tasks, const rl::BatchSearchConfig& c, const Options& o, Seen& seen,
                const std::string& what)
{
    Pair pair(tasks, c);
    std::vector<i32> ids(c.searches);
    for (u32 b = 0; b < c.searches; ++b)
        ids[b] = static_cast<i32>(b % tasks.size());
    pair.run(ids, o, seen, what);
}

std::vector<TaskPtr> instances(const std::string& domain, std::initializer_list<const char*> problems)
{
    std::vector<TaskPtr> out;
    for (const char* p : problems)
        out.push_back(test::distances::pddl_task(domain, p));
    return out;
}

struct Domain
{
    const char* name;
    std::vector<TaskPtr> tasks;
};
std::vector<Domain> domains()
{
    return {{"blocks", instances("blocks", {"probBLOCKS-8-0.pddl", "smedium.pddl"})},
            {"rollout", instances("rollout", {"p02.pddl"})},
            {"gripper", instances("gripper", {"p02.pddl"})},
            {"counters", instances("counters", {"p02.pddl"})},
            {"triage", instances("triage", {"p01.pddl"})},
            {"linking", instances("linking", {"p03.pddl"})}};
}

constexpr u32 solved = bs::status_code(search::SearchStatus::Solved);
constexpr u32 out_of_states = bs::status_code(search::SearchStatus::OutOfStates);
constexpr u32 failed = bs::status_code(search::SearchStatus::Failed);
}  // namespace

TEST(DeviceTreeSearch, TreesOfEveryDomainAsTheHost)
{
    SKIP_WITHOUT_GPU();
    Seen seen;
    for (const Domain& d : domains())
    {
        check_pair(d.tasks, config(24), {.again = 2}, seen, d.name);
        rl::BatchSearchConfig c = config(24);
        c.mask_revisits = false;
        c.max_depth = 3;
        check_pair(d.tasks, c, {.noise = false}, seen, std::string(d.name) + " revisits kept, max_depth");
    }
    EXPECT_GT(seen.simulations, 1000u);
    EXPECT_GT(seen.clipped, 0u);
}

TEST(DeviceTreeSearch, GoalsGivenAsMasksAsTheHost)
{
    SKIP_WITHOUT_GPU();
    Seen seen;
    for (const Domain& d : domains())
        check_pair(d.tasks, config(16), {.goals = true}, seen, d.name);
    EXPECT_GT(seen.status[solved], 0u);
    EXPECT_GT(seen.goals, 0u);
}

TEST(DeviceTreeSearch, CapacitiesThatAreTooSmallAndBadOutputsAsTheHost)
{
    SKIP_WITHOUT_GPU();
    Seen seen;
    const auto tasks = instances("gripper", {"p02.pddl"});
    for (const u32 edges : {2u, 20u, 60u})
    {
        rl::BatchSearchConfig c = config(16);
        c.max_edges = edges;
        check_pair(tasks, c, {}, seen, "max_edges " + std::to_string(edges));
    }
    for (const u32 successors : {3u, 13u})
    {
        rl::BatchSearchConfig c = config(12);
        c.successors = successors;
        check_pair(tasks, c, {}, seen, "successors " + std::to_string(successors));
    }
    check_pair(tasks, config(32), {.bad = true}, seen, "bad outputs");
    EXPECT_GT(seen.status[out_of_states], 0u);
    EXPECT_GT(seen.status[failed], 0u);
}

TEST(DeviceTreeSearch, CostsOfActionsAsTheHost)
{
    SKIP_WITHOUT_GPU();
    Seen seen;
    rl::BatchSearchConfig c = config(32);
    c.cost_weight = 0.125;
    check_pair(instances("delivery", {"test_problem.pddl"}), c, {}, seen, "delivery");
    check_pair(instances("gripper", {"p02.pddl"}), c, {}, seen, "gripper");
    EXPECT_GT(seen.simulations, 100u);
}
