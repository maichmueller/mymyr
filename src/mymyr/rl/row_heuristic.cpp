#include "mymyr/rl/row_heuristic.hpp"

#include "mymyr/heuristics/action_costs.hpp"
#include "mymyr/heuristics/grounded.hpp"
#include "mymyr/rl/task_suite.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <limits>
#include <list>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace mymyr::rl
{
namespace
{
constexpr u32 k_chunk = 64;  // rows of one instance that a member evaluates at a time
constexpr u64 k_idle_bytes = u64{64} << 20;  // of the evaluators that stay between calls

using Evaluator = std::unique_ptr<heuristics::GroundedEvaluator>;

class HostSpace final : public DistanceSpace
{
public:
    explicit HostSpace(datasets::StateSpacePtr space) : m_space(std::move(space)) {}
    [[nodiscard]] const TaskPtr& task() const noexcept override { return m_space->task(); }
    [[nodiscard]] const void* source() const noexcept override { return m_space.get(); }
    [[nodiscard]] bool unit_costs() const noexcept override { return m_space->unit_costs(); }
    [[nodiscard]] datasets::StateSpacePtr host() const override { return m_space; }

private:
    datasets::StateSpacePtr m_space;
};

/// Whether a state space of `space` holds the states of `task` in the rows of `task`: the same task, or an equal one
/// with the same atom encoding.
bool same_rows(const Task& task, const Task& space)
{
    return &task == &space ||
           (task.fingerprint() == space.fingerprint() && task.encoding_fingerprint() == space.encoding_fingerprint());
}
}  // namespace

DistanceSpacePtr distance_space(datasets::StateSpacePtr space)
{
    return space ? std::make_shared<const HostSpace>(std::move(space)) : nullptr;
}

struct RowHeuristic::Impl
{
    TaskSuitePtr suite;
    RowHeuristicOptions options;
    std::shared_ptr<ThreadPool> pool;
    std::vector<std::shared_ptr<const heuristics::RelaxedTask>> relaxed;  // [I]
    std::vector<f64> scale;                                               // [I]
    std::vector<DistanceSpacePtr> spaces;                                 // [I] (the perfect heuristic)
    Counters counters;

    /// An evaluator that no call uses, a node of `idle` and of its instance's chain from the most recently used down.
    struct Idle
    {
        u32 g = 0;
        Evaluator e;
        u64 bytes = 0;                           // of e when it was made
        std::list<Idle>::iterator newer, older;  // of the same instance; idle.end(): none
    };

    // the evaluators that are not in use, the most recently used first. Making one costs as much as some evaluations,
    // so those of k_idle_bytes stay, and always one for each member of the pool
    mutable std::mutex lock;
    mutable std::list<Idle> idle;
    mutable std::vector<std::list<Idle>::iterator> newest;  // [I]; idle.end(): none of the instance
    mutable u64 idle_bytes = 0;
    u64 min_idle = 1;

    /// Takes the node out of its instance's chain (under the lock); it leaves `idle` next.
    void unchain(std::list<Idle>::iterator it) const noexcept
    {
        idle_bytes -= it->bytes;
        if (it->newer != idle.end())
            it->newer->older = it->older;
        else
            newest[it->g] = it->older;
        if (it->older != idle.end())
            it->older->newer = it->newer;
    }

    /// A new evaluator of instance g, the only one of a list.
    [[nodiscard]] std::list<Idle> make(u32 g) const
    {
        std::list<Idle> node;
        node.push_back({g, heuristics::make_grounded_evaluator(*suite->task(g), heuristic_options(g)), 0, {}, {}});
        node.front().bytes = node.front().e->bytes();
        return node;
    }

    /// Takes over the node, the only one of `node`, as the most recently used one. The least recently used ones beyond
    /// the bound move to `evicted`, for the caller to destroy without the lock. Allocates nothing.
    void keep(std::list<Idle>& node, std::list<Idle>& evicted) const noexcept
    {
        std::lock_guard guard(lock);
        const auto it = node.begin();
        idle.splice(idle.begin(), node);
        it->newer = idle.end();
        it->older = newest[it->g];
        if (it->older != idle.end())
            it->older->newer = it;
        newest[it->g] = it;
        idle_bytes += it->bytes;
        while (idle_bytes > k_idle_bytes && idle.size() > min_idle)
        {
            const auto last = std::prev(idle.end());
            unchain(last);
            evicted.splice(evicted.begin(), idle, last);
        }
    }

    [[nodiscard]] heuristics::Options heuristic_options(u32 g) const
    {
        heuristics::Options o;
        o.kind = options.kind;
        o.costs = options.costs;
        o.evaluation = heuristics::Evaluation::Grounded;
        o.budget = options.budget;
        o.relaxed = relaxed[g];
        return o;
    }

    /// Runs f(k) for k in [0, count) on the pool's members, or on the calling thread.
    template<class F>
    void each(u64 count, F&& f) const
    {
        if (!pool || pool->size() == 1 || count <= 1)
        {
            for (u64 k = 0; k < count; ++k)
                f(k);
            return;
        }
        std::atomic<u64> next{0};
        pool->run(
            [&](u32)
            {
                for (u64 k; (k = next.fetch_add(1, std::memory_order_relaxed)) < count;)
                    f(k);
            });
    }

    /// An evaluator of instance g in use: the most recently used idle one, else a new one over the shared grounding.
    class Lease
    {
    public:
        Lease(const Impl& impl, u32 g) : m_impl(impl)
        {
            {
                std::lock_guard guard(impl.lock);
                if (const auto it = impl.newest[g]; it != impl.idle.end())
                {
                    impl.unchain(it);
                    m_node.splice(m_node.begin(), impl.idle, it);
                }
            }
            if (m_node.empty())
                m_node = impl.make(g);
        }
        Lease(const Lease&) = delete;
        Lease& operator=(const Lease&) = delete;
        ~Lease()
        {
            std::list<Idle> evicted;
            m_impl.keep(m_node, evicted);
        }
        heuristics::GroundedEvaluator& operator*() const noexcept { return *m_node.front().e; }

    private:
        const Impl& m_impl;
        std::list<Idle> m_node;  // the leased evaluator
    };
};

RowHeuristic::RowHeuristic(std::unique_ptr<Impl> impl) : m(std::move(impl)) {}
RowHeuristic::~RowHeuristic() = default;

std::shared_ptr<const RowHeuristic> RowHeuristic::create(TaskSuitePtr suite, const RowHeuristicOptions& options,
                                                         std::shared_ptr<ThreadPool> pool)
{
    using heuristics::Kind;
    if (!suite)
        throw std::invalid_argument("mymyr: RowHeuristic: null table");
    const Kind k = options.kind;
    if (k == Kind::LmCount)
        throw std::invalid_argument("mymyr: RowHeuristic: the landmark count depends on the path to a state, so rows "
                                    "have no value of it; use search.Heuristic for it");
    if (k != Kind::Max && k != Kind::Add && k != Kind::FF && k != Kind::SetAdditive && k != Kind::H2 &&
        k != Kind::LmCut)
        throw std::invalid_argument(std::string("mymyr: RowHeuristic: kind '") + heuristics::to_string(k) +
                                    "' has no values of rows; use search.Heuristic for it");
    const auto t0 = std::chrono::steady_clock::now();
    auto impl = std::make_unique<Impl>();
    impl->suite = std::move(suite);
    impl->options = options;
    impl->pool = std::move(pool);
    const u32 I = impl->suite->size();
    impl->relaxed.resize(I);
    impl->scale.assign(I, 1);
    impl->newest.assign(I, impl->idle.end());
    impl->min_idle = impl->pool ? impl->pool->size() : 1;
    std::vector<std::string> errors(I);
    std::vector<u8> invalid(I, 0);
    impl->each(I,
               [&](u64 k0)
               {
                   const u32 g = static_cast<u32>(k0);
                   try
                   {
                       const TaskPtr& task = impl->suite->task(g);
                       heuristics::GroundingStats stats;
                       auto R = heuristics::shared_grounding(task, options.budget, &stats);
                       if (!R)
                           throw std::invalid_argument("the grounding of the relaxation exceeds the budget (" +
                                                       stats.reason + "); raise max_operators");
                       impl->relaxed[g] = std::move(R);
                       if (heuristics::resolve_costs(*task, options.costs) == heuristics::Costs::Real)
                           impl->scale[g] = heuristics::ActionCosts(*task).relaxed_scale();
                       // one evaluator checks that the kind runs on the grounding (costs, h2's size) and stays idle
                       std::list<Impl::Idle> node = impl->make(g), evicted;
                       impl->keep(node, evicted);
                   }
                   catch (const std::invalid_argument& e)
                   {
                       errors[g] = e.what();
                       invalid[g] = 1;
                   }
                   catch (const std::exception& e)
                   {
                       errors[g] = e.what();
                   }
               });
    for (u32 g = 0; g < I; ++g)
        if (!errors[g].empty())
        {
            std::string text = errors[g];
            if (text.rfind("mymyr: ", 0) == 0)
                text.erase(0, 7);
            text = "mymyr: RowHeuristic: instance " + std::to_string(g) + ": " + text;
            if (invalid[g])
                throw std::invalid_argument(text);
            throw std::runtime_error(text);
        }
    for (u32 g = 0; g < I; ++g)
    {
        const heuristics::RelaxedTask& R = *impl->relaxed[g];
        impl->counters.propositions += R.num_props();
        impl->counters.operators += R.num_ops();
        impl->counters.ground_actions += R.num_ground_actions();
    }
    impl->counters.grounding_seconds = std::chrono::duration<f64>(std::chrono::steady_clock::now() - t0).count();
    return std::shared_ptr<const RowHeuristic>(new RowHeuristic(std::move(impl)));
}

std::shared_ptr<const RowHeuristic> RowHeuristic::perfect(TaskSuitePtr suite, std::vector<DistanceSpacePtr> spaces,
                                                          heuristics::Costs costs, std::shared_ptr<ThreadPool> pool)
{
    if (!suite)
        throw std::invalid_argument("mymyr: RowHeuristic: null table");
    const u32 I = suite->size();
    if (spaces.size() != I)
        throw std::invalid_argument("mymyr: RowHeuristic: the perfect heuristic needs one state space (or none) per "
                                    "instance: " +
                                    std::to_string(I) + " instances, " + std::to_string(spaces.size()) + " spaces");
    std::string others;
    u32 count = 0;
    for (u32 g = 0; g < I; ++g)
        if (spaces[g] && !same_rows(*suite->task(g), *spaces[g]->task()))
            others += (count++ ? ", " : "") + std::to_string(g);
    if (count)
        throw std::invalid_argument("mymyr: RowHeuristic: the state space of instance" +
                                    std::string(count > 1 ? "s " : " ") + others + (count > 1 ? " is each" : " is") +
                                    " of another task, or of another atom encoding of it");
    // one object per space, which downloads and uploads it once
    std::unordered_map<const void*, DistanceSpacePtr> kept;
    for (DistanceSpacePtr& space : spaces)
        if (space)
            space = kept.try_emplace(space->source(), space).first->second;
    auto impl = std::make_unique<Impl>();
    impl->suite = std::move(suite);
    impl->options.kind = heuristics::Kind::Perfect;
    impl->options.costs = costs;
    impl->pool = std::move(pool);
    impl->spaces = std::move(spaces);
    impl->scale.assign(I, 1);
    return std::shared_ptr<const RowHeuristic>(new RowHeuristic(std::move(impl)));
}

std::shared_ptr<const RowHeuristic> RowHeuristic::perfect(TaskSuitePtr suite, const datasets::KnowledgeBase& spaces,
                                                          heuristics::Costs costs, std::shared_ptr<ThreadPool> pool)
{
    if (!suite)
        throw std::invalid_argument("mymyr: RowHeuristic: null table");
    std::vector<DistanceSpacePtr> found(suite->size());
    bool any = false;
    for (u32 g = 0; g < suite->size(); ++g)
        for (const auto& space : spaces.state_spaces())
            if (same_rows(*suite->task(g), *space->task()))
            {
                found[g] = distance_space(space);
                any = true;
                break;
            }
    if (!any)
        throw std::invalid_argument("mymyr: RowHeuristic: the knowledge base has no state space of any instance's task "
                                    "(with the same atom encoding)");
    return perfect(std::move(suite), std::move(found), costs, std::move(pool));
}

const DistanceSpacePtr& RowHeuristic::space(u32 instance) const noexcept { return m->spaces[instance]; }
bool RowHeuristic::real_distances(u32 instance) const noexcept
{
    return m->options.costs == heuristics::Costs::Real ||
           (m->options.costs == heuristics::Costs::Auto && !m->spaces[instance]->unit_costs());
}
const TaskSuitePtr& RowHeuristic::suite() const noexcept { return m->suite; }
const RowHeuristicOptions& RowHeuristic::options() const noexcept { return m->options; }
const std::shared_ptr<ThreadPool>& RowHeuristic::pool() const noexcept { return m->pool; }
const heuristics::RelaxedTask& RowHeuristic::grounding(u32 instance) const noexcept { return *m->relaxed[instance]; }
f64 RowHeuristic::scale(u32 instance) const noexcept { return m->scale[instance]; }
const RowHeuristic::Counters& RowHeuristic::counters() const noexcept { return m->counters; }

void RowHeuristic::evaluate(StateBatchView in, const i32* task_ids, const RowGoalMasks* goals, f32* value, u8* status,
                            Invalid invalid, const char* what) const
{
    const Impl& I = *m;
    if (in.rows > std::numeric_limits<u32>::max())
        throw std::invalid_argument(std::string("mymyr: ") + what + ": more than 2^32 - 1 rows in one call");
    const bool perfect = I.options.kind == heuristics::Kind::Perfect;
    if (perfect && goals)
        throw std::invalid_argument(std::string("mymyr: ") + what +
                                    ": the perfect heuristic knows the distances to the goals of the instances' tasks "
                                    "only; it takes no goal masks");
    std::vector<u8> own;
    if (!status)
    {
        own.resize(in.rows);
        status = own.data();
    }
    // the status of every row, and the refusal of invalid ones
    row_goals(*I.suite, in, task_ids, goals, {.status = status}, invalid, I.pool.get(), what);
    const u32 rows = static_cast<u32>(in.rows), instances = I.suite->size();
    // the valid rows by instance: a counting sort
    std::vector<u32> begin(u64{instances} + 1, 0), order;
    const auto id = [&](u32 i) { return task_ids ? static_cast<u32>(task_ids[i]) : 0u; };
    if (perfect)
    {
        // the host spaces first, on this thread: a device space downloads itself
        std::vector<datasets::StateSpacePtr> spaces(instances);
        std::vector<u8> asked(instances, 0);
        for (u32 i = 0; i < rows; ++i)
            if (!status[i] && !asked[id(i)])
            {
                asked[id(i)] = 1;
                if (I.spaces[id(i)])
                    spaces[id(i)] = I.spaces[id(i)]->host();
            }
        I.each((u64{rows} + k_chunk - 1) / k_chunk,
               [&](u64 c)
               {
                   for (u64 i = c * k_chunk; i < std::min<u64>(rows, (c + 1) * k_chunk); ++i)
                   {
                       value[i] = row_nan();
                       if (status[i])
                           continue;
                       const u32 g = id(static_cast<u32>(i));
                       const datasets::StateSpace* S = spaces[g].get();
                       const Task& task = *I.suite->task(g);
                       const u64* row = in.row(i);
                       const StateView s{row, task.words(), in.numeric_words ? row + in.words : nullptr,
                                         task.numeric_words()};
                       const i64 found = S ? S->find(s) : -1;
                       if (found < 0)
                           status[i] = k_row_outside;
                       else if (real_distances(g))
                           value[i] = static_cast<f32>(S->cost_goal_distances()[static_cast<u64>(found)]);
                       else
                       {
                           const i32 d = S->unit_goal_distances()[static_cast<u64>(found)];
                           value[i] = d == datasets::k_unsolvable_distance ? __builtin_huge_valf()
                                                                           : static_cast<f32>(d);
                       }
                   }
               });
        return;
    }
    for (u32 i = 0; i < rows; ++i)
        if (!status[i])
            ++begin[id(i) + 1];
        else
            value[i] = row_nan();
    for (u32 g = 0; g < instances; ++g)
        begin[g + 1] += begin[g];
    order.resize(begin[instances]);
    {
        std::vector<u32> fill(begin.begin(), begin.end() - 1);
        for (u32 i = 0; i < rows; ++i)
            if (!status[i])
                order[fill[id(i)]++] = i;
    }
    // chunks of at most k_chunk rows of one instance
    std::vector<std::pair<u32, u32>> chunks;  // [first, last) in `order`
    std::vector<u32> chunk_instance;
    for (u32 g = 0; g < instances; ++g)
        for (u32 first = begin[g]; first < begin[g + 1]; first += k_chunk)
        {
            chunks.emplace_back(first, std::min(begin[g + 1], first + k_chunk));
            chunk_instance.push_back(g);
        }
    I.each(chunks.size(),
           [&](u64 c)
           {
               const u32 g = chunk_instance[c];
               const TaskPtr& task = I.suite->task(g);
               const u32 words = task->words(), numeric = task->numeric_words();
               const f64 scale = I.scale[g];
               Impl::Lease lease(I, g);
               heuristics::GroundedEvaluator& e = *lease;
               for (u32 k = chunks[c].first; k < chunks[c].second; ++k)
               {
                   const u32 i = order[k];
                   const u64* row = in.row(i);
                   const StateView s{row, words, in.numeric_words ? row + in.words : nullptr, numeric};
                   std::optional<u32> h;
                   if (goals)
                   {
                       const u64 r = goals->pos.rows == 1 ? 0 : i;
                       const heuristics::SlotGoal goal{goals->pos.row(r), goals->neg.row(r), goals->pos.words};
                       h = e.evaluate_grounded(s, &goal);
                   }
                   else
                       h = e.evaluate_grounded(s, nullptr);
                   if (h)
                       value[i] = row_value(*h, scale);
                   else
                   {
                       value[i] = row_nan();
                       status[i] = k_row_outside;
                   }
               }
           });
}
}  // namespace mymyr::rl
