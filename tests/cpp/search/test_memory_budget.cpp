// The memory budget (Budget::max_bytes, SearchStatus::OutOfMemory):
//   - every search that takes a Budget stops with OutOfMemory when the bytes it holds reach max_bytes: the IW ladder
//     (optimized IW(1), IW(2), layer orderings on a thread team, the transition-ordered pass), LIW with landmarks,
//     abstracted and projective IW, SIW, rollout IW, parallel rollouts, the atomic-goal portfolio, eager and lazy A*
//     and GBFS, batched A*, beam search, anytime A*, EHC and A*-IW, BrFS on the flat, chunked and compact stores (also
//     a beam on a thread team), while BrFS on the concurrent store refuses a set max_bytes;
//   - a budget of half the bytes an unbudgeted run ends with stops the search with at least that many bytes held and
//     fewer expansions;
//   - a budget far above what a search needs leaves its result unchanged;
//   - the bytes held include the candidates the members of a relaxed beam buffer, which they check against the budget
//     while they buffer; the dense size a recorded tree's export needs (the plain, transition-ordered and LIW passes);
//     the trees earlier passes of a ladder kept; and the most a best-first expansion has buffered, which clearing the
//     buffer for the next one keeps resident.

#include "../support/suite.hpp"
#include "mymyr/formalism/text_format.hpp"
#include "mymyr/landmarks/approximate.hpp"
#include "mymyr/search/aiw.hpp"
#include "mymyr/search/anytime.hpp"
#include "mymyr/search/astar_iw.hpp"
#include "mymyr/search/best_first.hpp"
#include "mymyr/search/brfs.hpp"
#include "mymyr/search/ehc.hpp"
#include "mymyr/search/iw.hpp"
#include "mymyr/search/liw.hpp"
#include "mymyr/search/parallel_rollouts.hpp"
#include "mymyr/search/portfolio.hpp"
#include "mymyr/search/rollout_iw.hpp"
#include "mymyr/search/siw.hpp"
#include "mymyr/search/transition_ordering.hpp"
#include "mymyr/task/task.hpp"

#include <gtest/gtest.h>

#include <memory>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>

using namespace mymyr;
using namespace mymyr::search;
using namespace mymyr::test;

namespace
{
constexpr const char* k_task = "blocks__probBLOCKS-8-0";

std::shared_ptr<const Task> load(const char* name = k_task) { return Task::from_text_file(task_path(name)); }

template<class Options>
Options one_byte()
{
    Options o;
    o.control.budget.max_bytes = 1;
    return o;
}

LandmarkNovelty landmarks_of(const Task& task)
{
    LandmarkNovelty ln;
    ln.graph = std::make_shared<const landmarks::FactLandmarkGraph>(landmarks::approximate_fact_landmarks(task));
    return ln;
}

bool ran_to_its_end(SearchStatus s) { return s == SearchStatus::Solved || s == SearchStatus::Exhausted; }

TaskPtr from_text(const std::string& text, TaskOptions::Atoms atoms = TaskOptions::Atoms::Auto)
{
    std::istringstream input(text);
    TaskOptions options;
    options.atoms = atoms;
    return Task::create(formalism::read_task_text(input), options);
}

/// n objects; touch(x, y) needs free and adds trip(x, y): the start state has n * n successors, and the goal
/// trip(n - 1, n - 1) is the last of them. With `spend`, touch deletes free and the goal is trip(0, 0) and trip(1, 1):
/// every successor is a dead end and the task is unsolvable.
TaskPtr fan_task(u32 n, bool spend = false)
{
    std::ostringstream text;
    text << "O " << n << "\nP 2\nF 0 free\nF 2 trip\nSI 0\nFI 1\n0\n";
    if (spend)
        text << "G 2\n1 1 0 0\n1 1 1 1\n";
    else
        text << "G 1\n1 1 " << n - 1 << ' ' << n - 1 << '\n';
    text << "A 1\ntouch 2\nL 1\n0 1\nE 1\n0\nL 0\n" << (spend ? "F 2\n1 1 0 1\n0 0\n" : "F 1\n1 1 0 1\n");
    return from_text(text.str());
}

/// 448 objects and one binary predicate in dense slots (200,704 of them: set(x, y) adds cell(x, y)): the start state
/// holds only the last slot's atom, which is the goal. The search stores the state in a few words; a tree export pads
/// it to 3,136.
TaskPtr wide_goal_task()
{
    return from_text("O 448\nP 1\nF 2 cell\nSI 0\nFI 1\n0 447 447\nG 1\n0 1 447 447\nA 1\nset 2\nL 0\nE 1\n0\nL 0\nF 1\n"
                     "0 1 0 1\n",
                     TaskOptions::Atoms::Dense);
}

/// n objects and one binary predicate in dense slots (set(x, y) adds cell(x, y)): the start state holds cell(n - 1,
/// n - 1) and the goal is cell(0, 0) and cell(1, 1), which no state at depth one holds.
TaskPtr cells_task(u32 n)
{
    std::ostringstream text;
    text << "O " << n << "\nP 1\nF 2 cell\nSI 0\nFI 1\n0 " << n - 1 << ' ' << n - 1
         << "\nG 2\n0 1 0 0\n0 1 1 1\nA 1\nset 2\nL 0\nE 1\n0\nL 0\nF 1\n0 1 0 1\n";
    return from_text(text.str(), TaskOptions::Atoms::Dense);
}

LayerOrdering relaxed_beam()
{
    LayerOrdering l;
    l.kind = LayerOrdering::Kind::GoalCount;
    l.beam_width = 1;
    l.beam_novelty = LayerOrdering::BeamNovelty::RelaxedSurvivorsOnly;
    return l;
}

struct KeepOrder : TransitionOrdering
{
    void order(const Task&, std::span<const LayerTransition>, std::vector<u32>&) const override {}
};
}  // namespace

TEST(MemoryBudget, OutOfMemoryIsItsOwnStatus)
{
    EXPECT_STREQ(to_string(SearchStatus::OutOfMemory), "out_of_memory");
    const std::set<std::string> others = {to_string(SearchStatus::OutOfTime), to_string(SearchStatus::OutOfStates),
                                          to_string(SearchStatus::Exhausted), to_string(SearchStatus::Unsolvable),
                                          to_string(SearchStatus::Cancelled)};
    EXPECT_FALSE(others.contains(to_string(SearchStatus::OutOfMemory)));
    EXPECT_EQ(Budget{}.max_bytes, std::numeric_limits<u64>::max());
}

TEST(MemoryBudget, IwFamilyStopsWithOutOfMemory)
{
    const auto task = load();
    auto check = [](const IwResult& r, const char* what)
    {
        EXPECT_EQ(r.status, SearchStatus::OutOfMemory) << what << ": " << to_string(r.status) << " " << r.message;
        ASSERT_FALSE(r.passes.empty()) << what;
        EXPECT_EQ(r.passes.back().status, SearchStatus::OutOfMemory) << what;
        EXPECT_GT(r.stats.memory_bytes, 0u) << what;
    };
    {
        auto o = one_byte<IwOptions>();
        o.max_width = 1;
        check(iw(*task, o), "optimized IW(1)");
        o.max_width = 2;
        check(iw(*task, o), "IW(2)");
        o.optimize_iw1 = false;
        check(iw_pass(*task, 2, o), "iw_pass(2)");
    }
    {
        auto o = one_byte<IwOptions>();
        o.transition_ordering = std::make_shared<KeepOrder>();
        check(iw_pass(*task, 1, o), "transition-ordered IW(1)");
    }
    {
        auto o = one_byte<IwOptions>();
        o.max_width = 2;
        o.layers.kind = LayerOrdering::Kind::GoalCount;
        o.layers.beam_width = 8;
        o.threads = 4;
        check(iw(*task, o), "GoalCount beam on a team");
    }
    {
        auto o = one_byte<LiwOptions>();
        o.max_width = 2;
        o.landmarks = landmarks_of(*task);
        check(liw(*task, o), "LIW");
    }
    check(abstracted_iw(*task, one_byte<AbstractedIwOptions>()), "abstracted IW");
    check(projective_iw(*task, one_byte<ProjectiveIwOptions>()), "projective IW");
    {
        const SiwResult r = siw(*task, one_byte<SiwOptions>());
        EXPECT_EQ(r.status, SearchStatus::OutOfMemory) << r.message;
        ASSERT_FALSE(r.subproblems.empty());
        EXPECT_EQ(r.subproblems.back().status, SearchStatus::OutOfMemory);
    }
}

TEST(MemoryBudget, RolloutsAndPortfolioStopWithOutOfMemory)
{
    const auto task = load();
    {
        const RolloutIwResult r = rollout_iw(*task, one_byte<RolloutIwOptions>());
        EXPECT_EQ(r.status, SearchStatus::OutOfMemory) << r.message;
        EXPECT_EQ(r.message, "memory budget expired");
        EXPECT_GT(r.rollout.memory_bytes, 0u);
        EXPECT_EQ(r.rollout.stats().memory_bytes, r.rollout.memory_bytes);
    }
    {
        ParallelRolloutOptions o;
        o.iw.control.budget.max_bytes = 1;
        o.seeds = {1, 2, 3};
        o.threads = 2;
        const ParallelRolloutsResult r = find_rollouts_parallel(*task, o);
        ASSERT_EQ(r.rollouts.size(), 3u);
        for (const RolloutResult& x : r.rollouts)
            EXPECT_EQ(x.search.status, SearchStatus::OutOfMemory) << x.search.message;
    }
    {
        auto o = one_byte<PortfolioOptions>();
        o.num_rollout_workers = 2;
        o.threads = 2;
        const PortfolioResult r = atomic_goal_portfolio(*task, o);
        EXPECT_EQ(r.status, SearchStatus::OutOfMemory) << r.message;
        EXPECT_TRUE(r.certifier_ran);
        EXPECT_EQ(r.certifier_status, SearchStatus::OutOfMemory);
        for (u32 k = 0; k < r.rollout_statuses.size(); ++k)
        {
            if (r.rollout_rounds[k] > 0)
            {
                EXPECT_EQ(r.rollout_statuses[k], SearchStatus::OutOfMemory) << "worker " << k;
            }
        }
    }
}

TEST(MemoryBudget, BestFirstFamilyStopsWithOutOfMemory)
{
    const auto task = load();
    auto check = [](const BestFirstResult& r, const char* what)
    {
        EXPECT_EQ(r.status, SearchStatus::OutOfMemory) << what << ": " << to_string(r.status) << " " << r.message;
        EXPECT_GT(r.stats.memory_bytes, 0u) << what;
    };
    const auto o = one_byte<BestFirstOptions>();
    check(astar_eager(*task, o), "eager A*");
    check(astar_lazy(*task, o), "lazy A*");
    check(gbfs_eager(*task, o), "eager GBFS");
    check(gbfs_lazy(*task, o), "lazy GBFS");
    check(beam(*task, o), "beam");
    {
        auto b = o;
        b.expansion_batch = 4;
        check(astar_eager(*task, b), "batched A*");
        check(gbfs_eager(*task, b), "batched GBFS");
    }
    check(anytime_astar(*task, one_byte<AnytimeOptions>()), "anytime A*");
    check(ehc(*task, one_byte<EhcOptions>()), "EHC");
    check(astar_iw(*task, one_byte<AStarIwOptions>()), "A*-IW");
}

TEST(MemoryBudget, BrfsStopsWithOutOfMemoryOnTheStoresThatMeasureIt)
{
    const auto task = load();
    using Store = BrfsOptions::Store;
    for (Store store : {Store::Flat, Store::Chunked, Store::Compact})
    {
        BrfsOptions o;
        o.store = store;
        o.max_bytes = 1;
        const BrfsResult r = brfs(*task, o);
        EXPECT_EQ(r.status, SearchStatus::OutOfMemory) << r.store << ": " << to_string(r.status) << " " << r.message;
        EXPECT_GT(r.memory_bytes, 0u) << r.store;
    }
    {
        BrfsOptions o;  // a beam's layer step on two threads (the calling thread stores)
        o.threads = 2;
        o.store = Store::Chunked;
        o.layers.kind = LayerOrdering::Kind::GoalCount;
        o.layers.beam_width = 8;
        o.max_bytes = 1;
        EXPECT_EQ(brfs(*task, o).status, SearchStatus::OutOfMemory);
    }
    for (Store store : {Store::Concurrent, Store::Auto})
    {
        BrfsOptions o;
        o.threads = 2;  // Auto picks the concurrent store
        o.store = store;
        o.max_bytes = u64{1} << 40;
        EXPECT_THROW((void) brfs(*task, o), std::invalid_argument);
    }
}

TEST(MemoryBudget, BrfsStopsWhenTheHeldBytesReachTheBudget)
{
    const auto task = load();
    for (BrfsOptions::Store store : {BrfsOptions::Store::Flat, BrfsOptions::Store::Chunked})
    {
        BrfsOptions o;
        o.store = store;
        o.stop_at_goal = false;
        o.max_expanded = 20000;
        const BrfsResult free_run = brfs(*task, o);
        ASSERT_EQ(free_run.status, SearchStatus::OutOfStates) << to_string(free_run.status);
        o.max_bytes = free_run.memory_bytes / 2;
        const BrfsResult r = brfs(*task, o);
        EXPECT_EQ(r.status, SearchStatus::OutOfMemory) << r.store;
        EXPECT_GE(r.memory_bytes, o.max_bytes) << r.store;
        EXPECT_LT(r.expanded, free_run.expanded) << r.store;
        o.max_bytes = u64{1} << 40;  // ample: the same search
        const BrfsResult same = brfs(*task, o);
        EXPECT_EQ(same.status, free_run.status);
        EXPECT_EQ(same.expanded, free_run.expanded);
        EXPECT_EQ(same.states, free_run.states);
        EXPECT_EQ(same.memory_bytes, free_run.memory_bytes);
    }
}

TEST(MemoryBudget, StopsWhenTheHeldBytesReachTheBudget)
{
    const auto task = load();
    auto halve = [](u64 bytes) { return bytes / 2; };
    {
        IwOptions o;
        o.max_width = 2;
        const IwResult free_run = iw(*task, o);
        ASSERT_TRUE(ran_to_its_end(free_run.status)) << to_string(free_run.status);
        o.control.budget.max_bytes = halve(free_run.stats.memory_bytes);
        const IwResult r = iw(*task, o);
        EXPECT_EQ(r.status, SearchStatus::OutOfMemory);
        EXPECT_GE(r.stats.memory_bytes, o.control.budget.max_bytes);
        EXPECT_LT(r.stats.expanded, free_run.stats.expanded);
    }
    {
        LiwOptions o;
        o.max_width = 2;
        o.landmarks = landmarks_of(*task);
        const IwResult free_run = liw(*task, o);
        ASSERT_TRUE(ran_to_its_end(free_run.status)) << to_string(free_run.status);
        o.control.budget.max_bytes = halve(free_run.stats.memory_bytes);
        const IwResult r = liw(*task, o);
        EXPECT_EQ(r.status, SearchStatus::OutOfMemory);
        EXPECT_GE(r.stats.memory_bytes, o.control.budget.max_bytes);
        EXPECT_LT(r.stats.expanded, free_run.stats.expanded);
    }
    {
        BestFirstOptions o;
        o.heuristic.kind = heuristics::Kind::Max;
        const BestFirstResult free_run = astar_eager(*task, o);
        ASSERT_TRUE(ran_to_its_end(free_run.status)) << to_string(free_run.status);
        o.control.budget.max_bytes = halve(free_run.stats.memory_bytes);
        const BestFirstResult r = astar_eager(*task, o);
        EXPECT_EQ(r.status, SearchStatus::OutOfMemory);
        EXPECT_GE(r.stats.memory_bytes, o.control.budget.max_bytes);
        EXPECT_LT(r.stats.expanded, free_run.stats.expanded);
    }
}

TEST(MemoryBudget, AmpleBudgetChangesNothing)
{
    const auto task = load();
    constexpr u64 ample = u64{1} << 40;
    {
        IwOptions o;
        o.max_width = 2;
        const IwResult a = iw(*task, o);
        o.control.budget.max_bytes = ample;
        const IwResult b = iw(*task, o);
        EXPECT_EQ(a.status, b.status);
        EXPECT_EQ(a.plan, b.plan);
        EXPECT_EQ(a.stats.expanded, b.stats.expanded);
        EXPECT_EQ(a.stats.memory_bytes, b.stats.memory_bytes);
    }
    {
        RolloutIwOptions o;
        o.max_rollouts = 50;
        const RolloutIwResult a = rollout_iw(*task, o);
        o.control.budget.max_bytes = ample;
        const RolloutIwResult b = rollout_iw(*task, o);
        EXPECT_EQ(a.status, b.status);
        EXPECT_EQ(a.plan, b.plan);
        EXPECT_EQ(a.rollout.generated, b.rollout.generated);
    }
    {
        BestFirstOptions o;
        const BestFirstResult a = gbfs_lazy(*task, o);
        o.control.budget.max_bytes = ample;
        const BestFirstResult b = gbfs_lazy(*task, o);
        EXPECT_EQ(a.status, b.status);
        EXPECT_EQ(a.plan, b.plan);
        EXPECT_EQ(a.stats.expanded, b.stats.expanded);
    }
}

TEST(MemoryBudget, BeamMembersCountTheCandidatesTheyBuffer)
{
    // the members of a relaxed beam buffer the start state's 16,384 successors (each with its 257 words, about 33 MB
    // together) before the layer is ranked: the bytes they buffer are held, and the members stop on a budget far below
    // them while they buffer, so each search ends holding the budget and what one member buffers between two checks,
    // well under twice the budget (what each search holds besides the candidates stays below it)
    const auto task = fan_task(128);
    constexpr u64 budget = u64{4} << 20;
    {
        IwOptions o;
        o.layers = relaxed_beam();
        o.threads = 2;
        ASSERT_EQ(iw_pass(*task, 1, o).status, SearchStatus::Solved);
        o.control.budget.max_bytes = budget;
        const IwResult r = iw_pass(*task, 1, o);
        EXPECT_EQ(r.status, SearchStatus::OutOfMemory) << to_string(r.status);
        EXPECT_GE(r.stats.memory_bytes, budget);
        EXPECT_LT(r.stats.memory_bytes, 2 * budget);
    }
    {
        AbstractedIwOptions o;
        o.layers = relaxed_beam();
        o.threads = 2;
        ASSERT_EQ(abstracted_iw(*task, o).status, SearchStatus::Solved);
        o.control.budget.max_bytes = budget;
        const IwResult r = abstracted_iw(*task, o);
        EXPECT_EQ(r.status, SearchStatus::OutOfMemory) << to_string(r.status);
        EXPECT_GE(r.stats.memory_bytes, budget);
        EXPECT_LT(r.stats.memory_bytes, 2 * budget);
    }
    {
        BrfsOptions o;
        o.store = BrfsOptions::Store::Chunked;
        o.layers = relaxed_beam();
        o.threads = 2;
        ASSERT_EQ(brfs(*task, o).status, SearchStatus::Solved);
        o.max_bytes = budget;
        const BrfsResult r = brfs(*task, o);
        EXPECT_EQ(r.status, SearchStatus::OutOfMemory) << to_string(r.status);
        EXPECT_GE(r.memory_bytes, budget);
        EXPECT_LT(r.memory_bytes, 2 * budget);
    }
}

TEST(MemoryBudget, RecordedTreeHoldsTheBytesItsExportNeeds)
{
    // the search stores the start state in a few words and its tree export pads the row to 3,136: a pass that records
    // a tree holds the export's dense size, so a budget below it stops the pass before it hands out the tree
    const auto task = wide_goal_task();
    constexpr u64 budget = 4096;
    IwOptions o;
    for (TreeRecord record : {TreeRecord::Nodes, TreeRecord::Transitions})
    {
        o.tree = record;
        o.control.budget.max_bytes = std::numeric_limits<u64>::max();
        const IwResult free_run = iw_pass(*task, 0, o);
        ASSERT_EQ(free_run.status, SearchStatus::Solved);
        ASSERT_TRUE(free_run.passes.back().tree);
        EXPECT_GE(free_run.stats.memory_bytes, u64{3136} * sizeof(u64));
        o.control.budget.max_bytes = budget;
        const IwResult r = iw_pass(*task, 0, o);
        EXPECT_EQ(r.status, SearchStatus::OutOfMemory) << to_string(r.status);
    }
    o.tree = TreeRecord::None;  // without a record the same budget suffices
    EXPECT_EQ(iw_pass(*task, 0, o).status, SearchStatus::Solved);
}

TEST(MemoryBudget, OrderedAndLandmarkPassesHoldTheBytesTheirTreeExportsNeed)
{
    // as for the plain pass: the transition-ordered pass and the passes of LIW that record a tree hold its export's
    // dense size, so a budget the pass fits in without a record stops it before it hands out the root's row of 3,136
    // words
    const auto task = wide_goal_task();
    auto check = [&](auto search, auto o, const char* what)
    {
        o.tree = TreeRecord::None;
        const IwResult free_run = search(*task, o);
        ASSERT_EQ(free_run.status, SearchStatus::Solved) << what << ": " << to_string(free_run.status);
        o.control.budget.max_bytes = free_run.stats.memory_bytes + u64{3136} * sizeof(u64) / 2;
        EXPECT_EQ(search(*task, o).status, SearchStatus::Solved) << what;
        for (TreeRecord record : {TreeRecord::Nodes, TreeRecord::Transitions})
        {
            o.tree = record;
            const IwResult r = search(*task, o);
            EXPECT_EQ(r.status, SearchStatus::OutOfMemory) << what << ": " << to_string(r.status);
        }
    };
    IwOptions o;
    o.transition_ordering = std::make_shared<KeepOrder>();
    check([](const Task& t, const IwOptions& x) { return iw_pass(t, 1, x); }, o, "transition-ordered IW(1)");
    LiwOptions l;
    l.max_width = 1;
    l.landmarks = landmarks_of(*task);
    check([](const Task& t, const LiwOptions& x) { return liw(t, x); }, l, "LIW");
}

TEST(MemoryBudget, LaterPassesHoldTheTreesEarlierPassesKept)
{
    // pass 1 of a ladder holds, besides its own memory, the trees of the passes before it, which the result keeps.
    // Both passes record the root's 4,096 successors in rows of 64 words (2 MB a tree), and what pass 1 holds besides
    // its own export is far less than that: a budget of its own tree and half of the kept one stops pass 1 once pass 0
    // has ended
    const auto task = cells_task(64);
    auto check = [&](auto search, auto o, const char* what)
    {
        o.tree = TreeRecord::Nodes;
        o.width_zero = WidthZero::RootOnly;
        o.max_width = 0;
        const IwResult width_zero = search(*task, o);
        ASSERT_EQ(width_zero.status, SearchStatus::Exhausted) << what << ": " << to_string(width_zero.status);
        o.max_width = 1;
        o.control.budget.max_expanded = width_zero.stats.expanded + 2;  // pass 1 expands the root and one successor
        const IwResult free_run = search(*task, o);
        ASSERT_EQ(free_run.passes.size(), 2u) << what;
        ASSERT_TRUE(free_run.passes[0].tree && free_run.passes[1].tree) << what;
        const u64 kept = free_run.passes[0].tree->rows.size() * sizeof(u64);
        const u64 own = free_run.passes[1].tree->rows.size() * sizeof(u64);
        ASSERT_GE(kept, u64{4096} * 64 * sizeof(u64)) << what;
        EXPECT_GE(free_run.stats.memory_bytes, kept + own) << what;
        o.control.budget.max_bytes = own + kept / 2;
        const IwResult r = search(*task, o);
        EXPECT_EQ(r.status, SearchStatus::OutOfMemory) << what << ": " << to_string(r.status);
        ASSERT_EQ(r.passes.size(), 2u) << what;
        EXPECT_EQ(r.passes[0].status, free_run.passes[0].status) << what;
        EXPECT_EQ(r.passes[1].status, SearchStatus::OutOfMemory) << what;
    };
    IwOptions o;
    o.optimize_iw1 = false;
    check([](const Task& t, const IwOptions& x) { return iw(t, x); }, o, "IW");
    LiwOptions l;
    l.landmarks = landmarks_of(*task);
    check([](const Task& t, const LiwOptions& x) { return liw(t, x); }, l, "LIW");
}

TEST(MemoryBudget, BestFirstHoldsTheLargestExpansionItBuffered)
{
    // the start state's 4,096 transitions are buffered, then every child expands to none: clearing the buffer keeps
    // its pages, so the bytes the search reports cover them, and a budget just above that report changes nothing
    const auto task = fan_task(64, true);
    BestFirstOptions o;
    o.heuristic.kind = heuristics::Kind::Blind;
    auto check = [&](auto search, const char* what)
    {
        o.control.budget.max_bytes = std::numeric_limits<u64>::max();
        const BestFirstResult free_run = search(*task, o);
        ASSERT_EQ(free_run.stats.expanded, 4097u) << what;
        o.control.budget.max_bytes = free_run.stats.memory_bytes + 1;
        const BestFirstResult r = search(*task, o);
        EXPECT_EQ(r.status, free_run.status) << what << ": " << to_string(r.status);
        EXPECT_EQ(r.stats.expanded, free_run.stats.expanded) << what;
        EXPECT_EQ(r.stats.memory_bytes, free_run.stats.memory_bytes) << what;
    };
    check([](const Task& t, const BestFirstOptions& x) { return gbfs_eager(t, x); }, "eager GBFS");
    check([](const Task& t, const BestFirstOptions& x) { return astar_eager(t, x); }, "eager A*");
}
