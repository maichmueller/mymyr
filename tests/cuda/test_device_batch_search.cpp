// Searches of a batch on the device (cuda::DeviceBatchSearch; GPU 0: CUDA_VISIBLE_DEVICES=0, the tests skip without a
// device) against the host engine (rl::HostBatchSearch): after every step and every supply, every array of the searches
// is equal byte for byte, but for the hash tables (and, with state scores, the rows of the expansion past its total).
//   - weighted A* with and without reopening with rounds of several states, states of another parent within a step
//     included, and every state budget that stops a search within a round;
//   - every expansion budget, the replaced open-list entries of A* too;
//   - beam search, GBFS and A* with values of states, of actions and policies, unit and action costs;
//   - failing values, too few successors, table room, parents and evaluations; goals given as masks;
//   - tasks whose expansion needs the host (advance_sync); arrays that a search used before; the plans;
//   - IW lookaheads: the sequential novelty rule under parallel insertion (steps of many parents whose rows share atoms
//     that no node has, over random parents and successor capacities), and starts from device memory, invalid ones too.

#include "../cpp/support/distance_rows.hpp"
#include "mymyr/core/hash.hpp"
#include "mymyr/core/random.hpp"
#include "mymyr/cuda/batch_search.hpp"
#include "mymyr/cuda/runtime.hpp"
#include "mymyr/rl/task_suite.hpp"
#include "mymyr/task/task.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <optional>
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

/// A value of a state with many ties that says nothing about the distance to a goal; now and then a dead end.
f32 value_of(const u64* row, u32 words, u32 modulus)
{
    u64 h = 17;
    for (u32 w = 0; w < words; ++w)
        h = hash::mix64(h ^ row[w]);
    if (modulus == 0 || h % 13 == 7)
        return modulus == 0 ? 0.0f : std::numeric_limits<f32>::infinity();
    return static_cast<f32>((h >> 20) % modulus);
}

struct Options
{
    u32 modulus = 5;
    bool bad = false;     // some values are NaN
    bool goals = false;   // goals are given: the atoms of the instance's goal, in another order of the searches
    u32 again = 1;        // how often the searches start in the same arrays
    bool walk = false;    // IW: later starts are states of the trees of the run before
    bool on_device = false;  // IW: the starts are read from device memory (DeviceBatchSearch::start)
    bool invalid = false;    // IW, on_device: some task ids and rows are invalid
};

/// What the runs of a test did (to check that they cover what they are meant to).
struct Seen
{
    u64 steps = 0, reopened = 0, stale = 0, sync = 0, nodes = 0, generated = 0;
    std::map<u32, u32> status, reason;
};

/// The host engine and the device engine with their arrays.
class Pair
{
public:
    Pair(const std::vector<TaskPtr>& tasks, const rl::BatchSearchConfig& config)
        : m_suite(rl::TaskSuite::group(tasks)), m_host(m_suite, config), m_device(context(), m_suite, 0, config)
    {
        const u32 searches = config.searches;
        m_a.searches = m_d.searches = searches;
        for (const rl::BatchSearchArray& s : m_host.layout())
        {
            auto& h = m_buffers[s.name];
            h.assign(bytes_of(s) / 8 + 1, 0);
            rl::HostBatchSearch::assign(m_a, s.name, h.data());
            rl::HostBatchSearch::assign(m_d, s.name, zeros(s));
        }
        for (const rl::BatchSearchArray& s : m_device.scratch_layout())
            EXPECT_TRUE(cuda::DeviceBatchSearch::assign_scratch(m_scratch, s.name, zeros(s))) << s.name;
        m_sync = !m_device.async_unsupported(config.parents).empty();
    }

    [[nodiscard]] u32 word(u32 b, bs::Control w) const { return m_a.control[usize{b} * bs::k_control_words + w]; }

    void run(const std::vector<i32>& ids, const Options& o, Seen& seen, const std::string& what)
    {
        const rl::BatchSearchConfig& c = m_host.config();
        const u32 n = static_cast<u32>(ids.size()), W = m_suite->words(), NN = m_suite->numeric_words(), R = W + NN;
        const bool per_state = c.scores == bs::Scores::State;
        const bool policy = c.scores == bs::Scores::Policy;
        std::vector<u64> starts(usize{n} * R), pos(usize{n} * W), neg(usize{n} * W);
        for (u32 b = 0; b < n; ++b)
        {
            suite_row(static_cast<u32>(ids[b]), starts.data() + usize{b} * R);
            // goals of one atom (every third search: and not another), atoms of the instance's first word
            const u32 slots = std::min(m_suite->task(static_cast<u32>(ids[b]))->atoms().fluent_slots(), 64u);
            pos[usize{b} * W] = u64{1} << (b % slots);
            neg[usize{b} * W] = b % 3 ? 0 : u64{1} << ((b + 5) % slots);
        }
        rl::RowGoalMasks goals{{pos.data(), n, W, W}, {neg.data(), n, W, W}};
        const i64 count_values = per_state ? c.evaluations : c.successors;
        std::vector<f32> values(static_cast<usize>(count_values));
        const cuda::DeviceBuffer dvalues(context(), values.size() * sizeof(f32), context()->stream());
        const cudaStream_t s = context()->stream();

        const bool iw = c.algorithm == bs::Algorithm::Iw;
        SplitMix64 rng(n + c.parents);
        for (u32 again = 0; again < o.again; ++again)
        {
            if (o.walk && again)
                for (u32 b = 0; b < n; ++b)  // any node of the search's tree
                {
                    const u64 node = rng.bounded(word(b, bs::k_nodes));
                    std::copy_n(m_a.states + (usize{b} * c.max_states + node) * R, R, starts.data() + usize{b} * R);
                }
            std::vector<i32> given = ids;
            std::vector<u64> rows = starts;
            if (o.invalid)
                for (u32 b = 0; b < n; ++b)
                    switch (rng.bounded(5))
                    {
                        case 0: given[b] = -1; break;
                        case 1: given[b] = static_cast<i32>(m_suite->size() + rng.bounded(3)); break;
                        case 2: rows[usize{b} * R + W - 1] |= u64{1} << 63; break;  // past the instance's atoms
                        default: break;
                    }
            const rl::StateBatchView from{rows.data(), n, W, R, NN};
            m_host.init(m_a, given.data(), from, o.goals ? &goals : nullptr,
                        o.invalid ? rl::Invalid::Mark : rl::Invalid::Throw);
            const cuda::DeviceBuffer dids(context(), n * sizeof(i32), s), drows(context(), rows.size() * 8, s),
                dpos(context(), pos.size() * 8, s), dneg(context(), neg.size() * 8, s);
            if (o.on_device)
            {
                copy(dids.data(), given.data(), n * sizeof(i32), cudaMemcpyHostToDevice);
                copy(drows.data(), rows.data(), rows.size() * 8, cudaMemcpyHostToDevice);
                copy(dpos.data(), pos.data(), pos.size() * 8, cudaMemcpyHostToDevice);
                copy(dneg.data(), neg.data(), neg.size() * 8, cudaMemcpyHostToDevice);
                cuda::searchk::StartRows in;
                in.task_ids = static_cast<const i32*>(dids.data());
                in.states = static_cast<const u64*>(drows.data());
                in.words = W;
                if (o.goals)
                {
                    in.goal_pos = static_cast<const u64*>(dpos.data());
                    in.goal_neg = static_cast<const u64*>(dneg.data());
                    in.goal_words = W;
                }
                ASSERT_EQ(m_device.start_unsupported(o.goals), "") << what;
                m_device.start(m_d, m_scratch, in, s);
                cuda::check(cudaStreamSynchronize(s), "cudaStreamSynchronize");
            }
            else
                m_device.init(m_d, m_scratch, ids.data(), from, o.goals ? &goals : nullptr, s);
            ASSERT_NO_FATAL_FAILURE(compare(what + " after init " + std::to_string(again), per_state));
            for (u32 step = 0; m_a.batch_control[bs::k_running]; ++step, ++seen.steps)
            {
                ASSERT_LT(step, 100'000u) << what;
                const std::string at = what + " step " + std::to_string(step) + " again " + std::to_string(again);
                m_host.advance(m_a);
                if (m_sync)
                {
                    m_device.advance_sync(m_d, m_scratch, o.goals, s);
                    ++seen.sync;
                }
                else
                    m_device.advance(m_d, m_scratch, o.goals, s);
                ASSERT_NO_FATAL_FAILURE(compare(at + " after advance", per_state));
                if (iw)
                    continue;

                std::ranges::fill(values, std::numeric_limits<f32>::quiet_NaN());  // past the live rows: never read
                const u32 rows = static_cast<u32>(m_a.count[0]);
                const u64* batch = per_state ? m_a.batch_states : m_a.succ;
                const u32 live = per_state ? rows : static_cast<u32>(m_a.offsets[rows]);
                for (u32 i = 0; i < live; ++i)
                {
                    const u64* row = batch + usize{i} * R;
                    f32 v = value_of(row, R, o.modulus);
                    if (policy)
                        v = std::isinf(v) ? -v : -v / 4;
                    if (o.bad && hash::mix64(value_of(row, R, 1u << 30) > 0 ? static_cast<u64>(value_of(row, R, 101)) : i) % 61 == 3)
                        v = std::numeric_limits<f32>::quiet_NaN();
                    values[i] = v;
                }
                copy(dvalues.data(), values.data(), values.size() * sizeof(f32), cudaMemcpyHostToDevice);
                m_host.supply(m_a, values.data(), false);
                m_device.supply(m_d, m_scratch, static_cast<const f32*>(dvalues.data()), nullptr, s);
                ASSERT_NO_FATAL_FAILURE(compare(at + " after supply", per_state));
            }
            for (u32 b = 0; b < n; ++b)
            {
                ++seen.status[word(b, bs::k_status)];
                ++seen.reason[word(b, bs::k_reason)];
                seen.reopened += word(b, bs::k_reopened);
                seen.stale += word(b, bs::k_stale);
                seen.nodes += word(b, bs::k_nodes);
                seen.generated += word(b, bs::k_generated);
            }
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
    void suite_row(u32 instance, u64* row) const
    {
        m_suite->initial_row(instance, row, m_suite->words(), m_suite->numeric_words());
    }

    /// `live_only` (state scores): the rows of the expansion past its total are not compared.
    void compare(const std::string& what, bool live_only)
    {
        u32 used = 0;
        if (live_only)
            copy(&used, m_scratch.d.words + cuda::searchk::k_used, sizeof(u32), cudaMemcpyDeviceToHost);
        const u32 total = used ? std::min<u32>(static_cast<u32>(m_a.offsets[used]), m_host.config().successors) : 0;
        for (const rl::BatchSearchArray& s : m_host.layout())
        {
            const std::string name = s.name;
            if (name == "table")
                continue;
            u64 size = bytes_of(s);
            if (live_only && s.scope == rl::BatchSearchArray::Scope::Scratch && !s.shape.empty())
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
                const u64 item = first / rl::dtype_bytes(s.dtype);
                FAIL() << what << ": array " << name << " differs first at item " << item << " (device byte "
                       << int(got[first]) << ", host " << int(want[first]) << ")";
            }
        }
    }

    void compare_paths(const std::string& what)
    {
        const u32 n = m_a.searches, L = m_suite->label_width(), steps = 40;
        std::vector<i32> node(n);
        for (u32 b = 0; b < n; ++b)  // the goal, else the last state
            node[b] = static_cast<i32>(word(b, bs::k_goal_node)) >= 0 ? static_cast<i32>(word(b, bs::k_goal_node))
                                                                     : static_cast<i32>(word(b, bs::k_nodes)) - 1;
        std::vector<i32> schema(usize{n} * steps), binding(usize{n} * steps * std::max(L, 1u)), index(schema.size()),
            length(n), replaced(schema.size());
        m_host.paths(m_a, node.data(), steps, schema.data(), binding.data(), index.data(), length.data(),
                     replaced.data());
        const cudaStream_t s = context()->stream();
        const cuda::DeviceBuffer dnode(context(), n * sizeof(i32), s), dschema(context(), schema.size() * sizeof(i32), s),
            dbinding(context(), binding.size() * sizeof(i32), s), dindex(context(), index.size() * sizeof(i32), s),
            dlength(context(), n * sizeof(i32), s), dreplaced(context(), replaced.size() * sizeof(i32), s);
        copy(dnode.data(), node.data(), n * sizeof(i32), cudaMemcpyHostToDevice);
        m_device.paths(m_d, m_scratch, static_cast<const i32*>(dnode.data()), steps, static_cast<i32*>(dschema.data()),
                       static_cast<i32*>(dbinding.data()), static_cast<i32*>(dindex.data()),
                       static_cast<i32*>(dlength.data()), static_cast<i32*>(dreplaced.data()), s);
        auto same = [&](const cuda::DeviceBuffer& d, const std::vector<i32>& h, u64 items, const char* name)
        {
            std::vector<i32> got(items);
            copy(got.data(), d.data(), items * sizeof(i32), cudaMemcpyDeviceToHost);
            EXPECT_TRUE(std::equal(got.begin(), got.end(), h.begin())) << what << ": paths " << name;
        };
        same(dschema, schema, schema.size(), "schema");
        same(dbinding, binding, usize{n} * steps * L, "binding");
        same(dindex, index, index.size(), "index");
        same(dlength, length, n, "length");
        same(dreplaced, replaced, replaced.size(), "replaced");
    }

    rl::TaskSuitePtr m_suite;
    rl::HostBatchSearch m_host;
    cuda::DeviceBatchSearch m_device;
    rl::BatchSearchArrays m_a, m_d;
    cuda::BatchSearchScratch m_scratch;
    std::map<std::string, std::vector<u64>> m_buffers;
    std::map<std::string, void*> m_of;
    std::vector<cuda::DeviceBuffer> m_device_buffers;
    bool m_sync = false;
};

rl::BatchSearchConfig config(bs::Algorithm algorithm, u32 width, u32 max_states, u32 searches = 5)
{
    rl::BatchSearchConfig c;
    c.algorithm = algorithm;
    c.searches = searches;
    c.width = width;
    c.max_states = max_states;
    c.parents = searches * width;
    c.successors = 1u << 14;
    c.evaluations = 1u << 10;
    c.unit_costs = true;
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
    pair.run(ids, o, seen,
             what + " algorithm " + std::to_string(static_cast<int>(c.algorithm)) + " scores " +
                 std::to_string(static_cast<int>(c.scores)) + " width " + std::to_string(c.width) + " max_states " +
                 std::to_string(c.max_states) + " parents " + std::to_string(c.parents) + " successors " +
                 std::to_string(c.successors) + " evaluations " + std::to_string(c.evaluations) + " modulus " +
                 std::to_string(o.modulus));
}

std::vector<TaskPtr> instances(const std::string& domain, std::initializer_list<const char*> problems)
{
    std::vector<TaskPtr> out;
    for (const char* p : problems)
        out.push_back(test::distances::pddl_task(domain, p));
    return out;
}

constexpr bs::Algorithm k_algorithms[] = {bs::Algorithm::Beam, bs::Algorithm::Gbfs, bs::Algorithm::Astar};
constexpr bs::Scores k_scores[] = {bs::Scores::State, bs::Scores::Action, bs::Scores::Policy};
constexpr u32 solved = bs::status_code(search::SearchStatus::Solved);
constexpr u32 out_of_states = bs::status_code(search::SearchStatus::OutOfStates);
constexpr u32 failed = bs::status_code(search::SearchStatus::Failed);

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
}  // namespace

TEST(DeviceBatchSearch, AStarWithReopeningAndRoundsOfSeveralStatesAsTheHost)
{
    SKIP_WITHOUT_GPU();
    Seen seen;
    for (const Domain& k : domains())
        for (const u32 modulus : {5u, 40u})
            for (const u32 width : {2u, 7u, 64u})
                for (const f64 weight : {1.0, 2.5})
                    for (const bool reopen : {true, false})
                    {
                        rl::BatchSearchConfig c = config(bs::Algorithm::Astar, width, 400);
                        c.weight = weight;
                        c.reopen = reopen;
                        ASSERT_NO_FATAL_FAILURE(check_pair(k.tasks, c, {.modulus = modulus}, seen, k.name));
                    }
    EXPECT_GT(seen.reopened, 0u);
}

TEST(DeviceBatchSearch, AStarWithActionCostsAndReopeningAsTheHost)
{
    SKIP_WITHOUT_GPU();
    Seen seen;
    for (const Domain& k : domains())
        for (const u32 width : {3u, 64u})
            for (const bs::Scores scores : {bs::Scores::State, bs::Scores::Action})
            {
                rl::BatchSearchConfig c = config(bs::Algorithm::Astar, width, 400);
                c.unit_costs = false;
                c.scores = scores;
                ASSERT_NO_FATAL_FAILURE(check_pair(k.tasks, c, {.modulus = 40}, seen, k.name));
            }
    EXPECT_GT(seen.reopened, 0u);
}

TEST(DeviceBatchSearch, StateBudgetsThatStopWithinARoundEndAsTheHost)
{
    SKIP_WITHOUT_GPU();
    Seen seen;
    const std::vector<TaskPtr> tasks = instances("rollout", {"p02.pddl"});
    for (const bs::Algorithm algorithm : k_algorithms)
        for (const u32 width : {3u, 64u})
            for (u32 max_states = 1; max_states < 90; max_states += max_states < 24 ? 1 : 5)
            {
                ASSERT_NO_FATAL_FAILURE(
                    check_pair(tasks, config(algorithm, width, max_states), {.modulus = 0}, seen, "rollout"));
                rl::BatchSearchConfig c = config(algorithm, width, max_states);
                c.scores = bs::Scores::Action;
                ASSERT_NO_FATAL_FAILURE(check_pair(tasks, c, {.modulus = 5}, seen, "rollout"));
            }
    EXPECT_GT(seen.status[out_of_states], 0u);
}

TEST(DeviceBatchSearch, ExpansionBudgetsEndAsTheHost)
{
    SKIP_WITHOUT_GPU();
    Seen seen;
    const std::vector<TaskPtr> tasks = instances("counters", {"p02.pddl"});
    for (const bs::Algorithm algorithm : k_algorithms)
        for (const u32 width : {1u, 3u, 64u})
            for (u64 max_expanded = 0; max_expanded < 90; max_expanded += max_expanded < 16 ? 1 : 7)
            {
                rl::BatchSearchConfig c = config(algorithm, width, 500);
                c.max_expanded = max_expanded;
                ASSERT_NO_FATAL_FAILURE(check_pair(tasks, c, {.modulus = 5}, seen, "counters"));
            }
    EXPECT_GT(seen.status[out_of_states], 0u);
}

TEST(DeviceBatchSearch, ReplacedOpenEntriesOfAStarWithAnExpansionBudgetAsTheHost)
{
    SKIP_WITHOUT_GPU();
    Seen seen;
    for (const Domain& k : domains())
        for (const u32 width : {2u, 7u})
            for (const u64 max_expanded : {9u, 30u, 100u, 1000u})
                for (const u32 max_states : {40u, 400u})
                {
                    rl::BatchSearchConfig c = config(bs::Algorithm::Astar, width, max_states);
                    c.max_expanded = max_expanded;
                    ASSERT_NO_FATAL_FAILURE(check_pair(k.tasks, c, {.modulus = 40}, seen, k.name));
                    c.scores = bs::Scores::Action;
                    c.unit_costs = false;
                    ASSERT_NO_FATAL_FAILURE(check_pair(k.tasks, c, {.modulus = 40}, seen, k.name));
                }
    EXPECT_GT(seen.stale, 0u);
}

TEST(DeviceBatchSearch, EveryAlgorithmAndScoreKindSearchesAsTheHost)
{
    SKIP_WITHOUT_GPU();
    Seen seen;
    for (const Domain& k : domains())
        for (const bs::Algorithm algorithm : k_algorithms)
            for (const bs::Scores scores : k_scores)
                for (const u32 width : {1u, 3u, 64u, 300u})
                    for (const bool unit : {true, false})
                    {
                        if (scores == bs::Scores::Policy && algorithm == bs::Algorithm::Astar)
                            continue;
                        rl::BatchSearchConfig c = config(algorithm, width, 600);
                        c.scores = scores;
                        c.unit_costs = unit;
                        c.parents = std::min(c.parents, 256u);
                        if (width == 64)
                            c.max_depth = algorithm == bs::Algorithm::Astar ? c.max_depth : 6;
                        ASSERT_NO_FATAL_FAILURE(
                            check_pair(k.tasks, c, {.modulus = width == 1 ? 0u : 7u, .again = 2}, seen, k.name));
                    }
    EXPECT_GT(seen.status[solved], 0u);
}

TEST(DeviceBatchSearch, FailuresAndSmallCapacitiesEndAsTheHost)
{
    SKIP_WITHOUT_GPU();
    Seen seen;
    SplitMix64 rng(11);
    for (const Domain& k : domains())
        for (const bs::Algorithm algorithm : k_algorithms)
            for (const bs::Scores scores : k_scores)
                for (u32 round = 0; round < 6; ++round)
                {
                    if (scores == bs::Scores::Policy && algorithm == bs::Algorithm::Astar)
                        continue;
                    rl::BatchSearchConfig c = config(algorithm, 5, round % 3 == 2 ? 3 : 200, 11);
                    c.scores = scores;
                    c.parents = 1 + static_cast<u32>(rng.bounded(40));
                    c.successors = round % 2 ? 2 + static_cast<u32>(rng.bounded(14)) : 6 + static_cast<u32>(rng.bounded(400));
                    c.evaluations = 1 + static_cast<u32>(rng.bounded(60));
                    ASSERT_NO_FATAL_FAILURE(
                        check_pair(k.tasks, c, {.modulus = 5, .bad = round % 2 == 0}, seen, k.name));
                }
    EXPECT_GT(seen.status[failed], 0u);
    EXPECT_GT(seen.reason[static_cast<u32>(bs::Failure::Value)], 0u);
    EXPECT_GT(seen.reason[static_cast<u32>(bs::Failure::Successors)], 0u);
}

TEST(DeviceBatchSearch, GoalsGivenAsMasksAsTheHost)
{
    SKIP_WITHOUT_GPU();
    Seen seen;
    for (const Domain& k : domains())
        for (const bs::Algorithm algorithm : k_algorithms)
            for (const bs::Scores scores : {bs::Scores::State, bs::Scores::Action})
            {
                rl::BatchSearchConfig c = config(algorithm, 5, 200, 23);
                c.scores = scores;
                ASSERT_NO_FATAL_FAILURE(check_pair(k.tasks, c, {.modulus = 5, .goals = true, .again = 2}, seen, k.name));
            }
    EXPECT_GT(seen.status[solved], 0u);
}

TEST(DeviceBatchSearch, TablesThatWaitForTheHostAndOthersAsTheHost)
{
    SKIP_WITHOUT_GPU();
    Seen seen;
    const std::vector<Domain> tables{{"counters", instances("counters", {"p02.pddl"})},
                                     {"forall", instances("forall", {"p01.pddl", "p02.pddl"})},
                                     {"features", instances("features", {"p01.pddl", "p02.pddl"})},
                                     {"beacons", instances("beacons", {"p01.pddl", "p02.pddl"})},
                                     {"philosophers", instances("philosophers", {"p03-phil4.pddl"})}};
    for (const Domain& k : tables)
        for (const bs::Algorithm algorithm : k_algorithms)
            for (const bs::Scores scores : k_scores)
                for (const u32 width : {3u, 64u})
                {
                    if (scores == bs::Scores::Policy && algorithm == bs::Algorithm::Astar)
                        continue;
                    rl::BatchSearchConfig c = config(algorithm, width, 300);
                    c.scores = scores;
                    c.unit_costs = scores == bs::Scores::State;
                    ASSERT_NO_FATAL_FAILURE(check_pair(k.tasks, c, {.modulus = 9}, seen, k.name));
                }
    EXPECT_GT(seen.sync, 0u);
}

TEST(DeviceBatchSearch, LookaheadsKeepTheSequentialNoveltyRuleUnderParallelInsertion)
{
    SKIP_WITHOUT_GPU();
    Seen seen;
    SplitMix64 rng(5);
    const std::vector<Domain> tables{
        {"blocks", instances("blocks", {"probBLOCKS-8-0.pddl", "smedium.pddl"})},
        {"gripper", instances("gripper", {"p02.pddl"})},
        {"logistics00", instances("logistics00", {"probLOGISTICS-6-1.pddl"})},
        {"visitall", instances("visitall", {"test_problem.pddl"})},
        {"counters", instances("counters", {"p02.pddl"})},
        {"philosophers", instances("philosophers", {"p03-phil4.pddl"})}};
    for (const Domain& k : tables)
        for (const bool root_successors : {true, false})
            for (u32 round = 0; round < 10; ++round)
            {
                const u32 searches = 1 + static_cast<u32>(rng.bounded(40));
                const u32 max_states = round % 4 == 0 ? 1 + static_cast<u32>(rng.bounded(8))
                                                      : 2 + static_cast<u32>(rng.bounded(700));
                rl::BatchSearchConfig c =
                    config(bs::Algorithm::Iw, 1 + static_cast<u32>(rng.bounded(200)), max_states, searches);
                c.root_successors = root_successors;
                // rounds 0 to 4: whole trees in few steps; else parents and successor rows that cut steps anywhere
                c.parents = round < 5 ? searches * c.width : 1 + static_cast<u32>(rng.bounded(searches * 8));
                c.successors = round < 3 ? 1u << 16 : 40 + static_cast<u32>(rng.bounded(4000));
                c.evaluations = 1;
                c.stop_at_goal = round % 3 != 0;
                if (round % 5 == 4)
                    c.max_depth = static_cast<u32>(rng.bounded(5));
                ASSERT_NO_FATAL_FAILURE(check_pair(
                    k.tasks, c, {.goals = round % 4 == 1, .again = 3, .walk = true, .on_device = round % 2 == 1},
                    seen, k.name));
            }
    // most generated states are not novel: the steps' rows share their atoms
    EXPECT_GT(seen.generated, 3 * seen.nodes);
    EXPECT_GT(seen.status[out_of_states], 0u);
    EXPECT_GT(seen.status[solved], 0u);
}

TEST(DeviceBatchSearch, LookaheadsMarkInvalidStartsFromDeviceMemoryAsTheHost)
{
    SKIP_WITHOUT_GPU();
    Seen seen;
    for (const Domain& k : domains())
        for (const bool root_successors : {true, false})
            for (const bool goals : {false, true})
            {
                rl::BatchSearchConfig c = config(bs::Algorithm::Iw, 7, 50, 40);
                c.root_successors = root_successors;
                c.evaluations = 1;
                ASSERT_NO_FATAL_FAILURE(check_pair(
                    k.tasks, c, {.goals = goals, .again = 2, .on_device = true, .invalid = true}, seen, k.name));
            }
    EXPECT_GT(seen.reason[static_cast<u32>(bs::Failure::Start)], 0u);
}
