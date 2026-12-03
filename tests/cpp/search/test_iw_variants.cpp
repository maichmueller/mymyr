// The IW family variants (search/aiw.hpp, liw.hpp, rollout_iw.hpp, parallel_rollouts.hpp, portfolio.hpp) and
// their shared BrFS engine (src/mymyr/search/novelty_brfs.hpp):
//   - the engine's classic IW ladder equals search::iw() pass for pass on the suite, on the fast path, on the slow
//     (tracked) path and with in-order layers;
//   - further sections test each variant (parity of the counts is in tests/parity).

#include "../../../src/mymyr/search/novelty_brfs.hpp"
#include "../support/suite.hpp"
#include "../support/search_tree.hpp"
#include "mymyr/formalism/task_data.hpp"
#include "mymyr/formalism/text_format.hpp"
#include "mymyr/landmarks/fact_landmark_graph.hpp"
#include "mymyr/novelty/landmark_table.hpp"
#include "mymyr/search/aiw.hpp"
#include "mymyr/search/iw.hpp"
#include "mymyr/search/liw.hpp"
#include "mymyr/task/task.hpp"
#include "mymyr/task/workspace.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <chrono>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_set>

using namespace mymyr;
using namespace mymyr::search;
using namespace mymyr::test;
namespace sd = mymyr::search::detail;

namespace
{
std::string param_name(std::string n)
{
    for (char& c : n)
        if (!std::isalnum(static_cast<unsigned char>(c)))
            c = '_';
    return n;
}

struct EngineRun
{
    bool tracked = false;
    LayerOrdering layers;
};

IwResult run_classic(const Task& task, u32 k, EngineRun how, u32* num_states = nullptr, const SearchControl& control = {})
{
    const WorkspaceLease lease = task.workspace();
    Successors& succ = lease->successors();
    const sd::GoalTest goal = sd::GoalTest::from_spec(task, control.goal);
    const sd::BlockedSet blocked(control.blocked_states);
    sd::Env env(task, succ, goal, blocked, control);
    sd::StateTracker tracker(task, true, true);
    if (how.tracked)
        env.tracker = &tracker;
    sd::LayerOrderer layers(task, how.layers);
    if (how.layers.kind != LayerOrdering::Kind::Queue)
        env.layers = &layers;
    const State root = task.initial_state();
    IwResult r = sd::classic_ladder(env, root, k, true, WidthZero::ExpandDepthOne, {});
    sd::finish_result(env, root, r);
    if (num_states)
        *num_states = tracker.num_states();
    return r;
}

void expect_same_passes(const IwResult& a, const IwResult& b, const std::string& what)
{
    EXPECT_EQ(a.status, b.status) << what;
    EXPECT_EQ(a.plan, b.plan) << what;
    EXPECT_EQ(a.cost, b.cost) << what;
    ASSERT_EQ(a.passes.size(), b.passes.size()) << what;
    for (usize i = 0; i < a.passes.size(); ++i)
    {
        EXPECT_EQ(a.passes[i].width, b.passes[i].width) << what << " pass " << i;
        EXPECT_EQ(a.passes[i].status, b.passes[i].status) << what << " pass " << i;
        EXPECT_EQ(a.passes[i].expanded, b.passes[i].expanded) << what << " pass " << i;
        EXPECT_EQ(a.passes[i].generated, b.passes[i].generated) << what << " pass " << i;
        EXPECT_EQ(a.passes[i].generated_in_tree, b.passes[i].generated_in_tree) << what << " pass " << i;
        EXPECT_EQ(a.passes[i].skipped, b.passes[i].skipped) << what << " pass " << i;
        EXPECT_EQ(a.passes[i].placeholder, b.passes[i].placeholder) << what << " pass " << i;
    }
}

class EngineOnSuite : public ::testing::TestWithParam<SuiteTask>
{
};

TEST_P(EngineOnSuite, ClassicLadderEqualsIw)
{
    const SuiteTask& t = GetParam();
    const auto task = Task::from_text_file(task_path(t.name));
    for (u32 k : {0u, 1u, 2u})
    {
        IwOptions o;
        o.max_width = k;
        const IwResult ref = iw(*task, o);
        expect_same_passes(run_classic(*task, k, {}), ref, t.name + " fast k=" + std::to_string(k));
        u32 states = 0;
        expect_same_passes(run_classic(*task, k, {.tracked = true, .layers = {}}, &states), ref, t.name + " tracked k=" + std::to_string(k));
        for (const IwPassStatistics& p : ref.passes)
            EXPECT_GE(states, p.expanded) << "every expanded state is a distinct created state";
        expect_same_passes(run_classic(*task, k, {.layers = {.kind = LayerOrdering::Kind::InOrder}}), ref,
                           t.name + " in order k=" + std::to_string(k));
    }
}

TEST_P(EngineOnSuite, LayerOrderingsOfIwEqualTheClassicLadders)
{
    // search::iw and the engine of the IW family variants implement the orderings independently
    const SuiteTask& t = GetParam();
    const auto task = Task::from_text_file(task_path(t.name));
    using K = LayerOrdering::Kind;
    const std::vector<LayerOrdering> orderings{
        {.kind = K::InOrder},
        {.kind = K::Reverse},
        {.kind = K::Randomized, .seed = 3},
        {.kind = K::GoalCount},
        {.kind = K::GoalCount, .prefer_more_satisfied_goals = false},
        {.kind = K::Reverse, .max_next_layer_states = 7},
        {.kind = K::Randomized, .seed = 5, .max_next_layer_states = 3},
        {.kind = K::GoalCount, .max_next_layer_states = 2},
    };
    for (u32 k : {0u, 1u, 2u})
        for (usize i = 0; i < orderings.size(); ++i)
        {
            IwOptions o;
            o.max_width = k;
            o.layers = orderings[i];
            o.control.budget.max_expanded = 20000;
            const IwResult ref = iw(*task, o);
            ASSERT_NE(ref.status, SearchStatus::Failed) << ref.message;
            SearchControl control;
            control.budget.max_expanded = 20000;
            expect_same_passes(run_classic(*task, k, {.layers = orderings[i]}, nullptr, control), ref,
                               t.name + " ordering " + std::to_string(i) + " k=" + std::to_string(k));
            if (i == 0)
            {
                IwOptions q;
                q.max_width = k;
                q.control.budget.max_expanded = 20000;
                expect_same_passes(iw(*task, q), ref, t.name + " in order = queue k=" + std::to_string(k));
            }
        }
}

INSTANTIATE_TEST_SUITE_P(Suite, EngineOnSuite, ::testing::ValuesIn(suite()), [](const auto& i) { return param_name(i.param.name); });

// ================================================================================================ oracle
// A literal re-implementation of the documented pass semantics (BrFS with its pruning strategies):
// every successor materialized with Successors::apply, a duplicate check on admitted states ("is new"),
// novelty over std::set features computed from scratch. Shares no code with the engine or the pruners.
using Atoms = std::vector<u32>;  // ascending slots

Atoms atoms_of(const State& s)
{
    Atoms out;
    for (SlotId x : s.slots())
        out.push_back(x.v);
    return out;
}

bool has(const Atoms& a, u32 x) { return std::binary_search(a.begin(), a.end(), x); }

/// Calls f(subset) for every subset of `a` of size lo..hi (ascending elements).
template<class F>
void subsets(const Atoms& a, u32 lo, u32 hi, F&& f)
{
    std::vector<u32> t;
    auto rec = [&](auto& self, usize from) -> void
    {
        if (t.size() >= lo)
            f(t);
        if (t.size() == hi)
            return;
        for (usize i = from; i < a.size(); ++i)
        {
            t.push_back(a[i]);
            self(self, i + 1);
            t.pop_back();
        }
    };
    rec(rec, 0);
}

struct OracleNovelty
{
    virtual ~OracleNovelty() = default;
    virtual bool init(const Atoms& s) = 0;
    virtual bool test(const Atoms& parent, const Atoms& child) = 0;
};

enum class ORoot
{
    Normal,
    ArityZero,
    Continuation,
};

struct OPass
{
    SearchStatus status = SearchStatus::Exhausted;
    u64 expanded = 0, generated = 0, in_tree = 0, skipped = 0;
    u32 plan_length = 0;
};

OPass oracle_pass(const Task& task, const State& root, OracleNovelty* nov, ORoot rule, bool keep_depth_one)
{
    const WorkspaceLease lease = task.workspace();
    Successors& succ = lease->successors();
    const bool w0 = succ.witness_pruning(), c0 = succ.canonical_order();
    succ.set_witness_pruning(false);
    succ.set_canonical_order(true);
    OPass r;
    struct Node
    {
        State s;
        u32 depth;
        bool skip;
    };
    std::vector<Node> q;
    std::set<Atoms> in_tree;
    if (!nov || nov->init(atoms_of(root)))
    {
        q.push_back({root, 0, false});
        in_tree.insert(atoms_of(root));
    }
    for (usize i = 0; i < q.size(); ++i)
    {
        const Node nd = q[i];
        if (task.is_goal(nd.s))
        {
            r.status = SearchStatus::Solved;
            r.plan_length = nd.depth;
            break;
        }
        ++r.expanded;
        if (nd.skip)
        {
            ++r.skipped;
            continue;
        }
        const bool is_root = i == 0;
        const Atoms pa = atoms_of(nd.s);
        for (const Action& a : succ.applicable_actions(nd.s))
        {
            ++r.generated;
            const State t = succ.apply(nd.s, a.label());
            const Atoms ta = atoms_of(t);
            if (ta == pa)
                continue;  // self loop
            if (rule == ORoot::ArityZero)
            {
                if (!is_root)
                    continue;
                ++r.in_tree;
                if (in_tree.insert(ta).second)
                    q.push_back({t, 1, false});
                continue;
            }
            if (in_tree.count(ta))
                continue;  // not new
            const bool novel = nov->test(pa, ta);
            if (rule == ORoot::Continuation && is_root)
            {
                ++r.in_tree;
                in_tree.insert(ta);
                q.push_back({t, 1, !novel && !keep_depth_one});
                continue;
            }
            if (!novel)
                continue;
            ++r.in_tree;
            in_tree.insert(ta);
            q.push_back({t, nd.depth + 1, false});
        }
    }
    succ.set_witness_pruning(w0);
    succ.set_canonical_order(c0);
    return r;
}

/// Coordinates: the ranks of the groups with a true member, or BOT (= groups.size()).
struct OracleRanks
{
    std::vector<Atoms> groups;
    [[nodiscard]] std::set<u32> of(const Atoms& s) const
    {
        std::set<u32> r;
        for (u32 g = 0; g < groups.size(); ++g)
            for (u32 x : groups[g])
                if (has(s, x))
                    r.insert(g);
        if (r.empty())
            r.insert(static_cast<u32>(groups.size()));
        return r;
    }
    void split(const Atoms& p, const Atoms& c, std::vector<u32>& flipped, std::vector<u32>& kept) const
    {
        const std::set<u32> rp = of(p), rc = of(c);
        flipped.clear();
        kept.clear();
        for (u32 r : rc)
            (rp.count(r) ? kept : flipped).push_back(r);
    }
};

struct LiwOracle : OracleNovelty
{
    OracleRanks ranks;
    u32 k = 1;
    std::set<std::pair<u32, std::vector<u32>>> seen;

    bool mark(u32 r, const Atoms& s, const Atoms* parent)
    {
        bool novel = false;
        if (s.size() + 1 < k)
            return false;
        subsets(s, parent ? 1 : 0, k,
                [&](const std::vector<u32>& t)
                {
                    if (parent && std::all_of(t.begin(), t.end(), [&](u32 x) { return has(*parent, x); }))
                        return;  // no added atom
                    novel = seen.insert({r, t}).second || novel;
                });
        return novel;
    }
    bool init(const Atoms& s) override
    {
        bool novel = false;
        for (u32 r : ranks.of(s))
            novel = mark(r, s, nullptr) || novel;
        return novel;
    }
    bool test(const Atoms& p, const Atoms& c) override
    {
        std::vector<u32> flipped, kept;
        ranks.split(p, c, flipped, kept);
        bool novel = false;
        for (u32 r : flipped)
            novel = mark(r, c, nullptr) || novel;
        for (u32 r : kept)
            novel = mark(r, c, &p) || novel;
        return novel;
    }
};

std::vector<CanonicalAtom> goal_atoms(const Task& task)
{
    const formalism::TaskData& t = task.data();
    const CanonicalLayout& L = task.atoms().layout();
    std::vector<CanonicalAtom> out;
    for (const formalism::Literal& l : t.literals_of(t.goal))
    {
        if (!l.positive || t.predicate(l.pred).kind != formalism::PredKind::Fluent)
            continue;
        std::vector<u32> args;
        for (formalism::Term x : t.terms_of(l))
            args.push_back(formalism::term_object(x).v);
        const CanonicalAtom c = L.encode(l.pred.v, args.data());
        if (c < L.fluent_count)
            out.push_back(c);
    }
    return out;
}

Atoms slots_of(const Task& task, std::span<const CanonicalAtom> atoms)
{
    Atoms out;
    for (CanonicalAtom c : atoms)
        out.push_back(task.atoms().intern(c));
    std::sort(out.begin(), out.end());
    out.erase(std::unique(out.begin(), out.end()), out.end());
    return out;
}

/// The oracle's grouping, written from the rules independently of LandmarkCoordinates::make.
OracleRanks oracle_ranks(const Task& task, const LandmarkNovelty& ln)
{
    OracleRanks r;
    if (!ln.graph)
        return r;
    const Atoms facts = slots_of(task, ln.graph->landmarks());
    if (!ln.disjunctive || ln.graph->disjunctive().empty())
    {
        for (u32 x : facts)
            r.groups.push_back({x});
        return r;
    }
    if (ln.all_private)
    {
        std::set<u32> all(facts.begin(), facts.end());
        for (const auto& d : ln.graph->disjunctive())
            for (u32 x : slots_of(task, d))
                all.insert(x);
        for (u32 x : all)
            r.groups.push_back({x});
        return r;
    }
    const Atoms un = slots_of(task, ln.unshared_atoms);
    std::set<u32> singles(facts.begin(), facts.end());
    for (const auto& d : ln.graph->disjunctive())
    {
        Atoms kept;
        for (u32 x : slots_of(task, d))
        {
            if (has(un, x))
                singles.insert(x);
            else
                kept.push_back(x);
        }
        if (!kept.empty())
            r.groups.push_back(kept);
    }
    for (u32 x : singles)
        r.groups.push_back({x});
    return r;
}

/// Landmark settings for the tests: the goal atoms, split into fact landmarks (the first half) and disjunctive pairs
/// of the rest (fact and disjunctive atoms are disjoint, as the graph requires).
struct LmCase
{
    std::string name;
    bool disjunctive = false, all_private = false, unshared = false;
};

LandmarkNovelty make_landmarks(const Task& task, const LmCase& c)
{
    const std::vector<CanonicalAtom> goals = goal_atoms(task);
    std::vector<CanonicalAtom> facts(goals.begin(), goals.begin() + static_cast<std::ptrdiff_t>(goals.size() / 2));
    std::vector<std::vector<CanonicalAtom>> disj;
    for (usize i = goals.size() / 2; i + 1 < goals.size(); i += 2)
        disj.push_back({goals[i], goals[i + 1]});
    LandmarkNovelty ln;
    ln.graph = std::make_shared<const landmarks::FactLandmarkGraph>(landmarks::FactLandmarkGraph::create(facts, disj));
    ln.disjunctive = c.disjunctive;
    ln.all_private = c.all_private;
    if (c.unshared && !disj.empty())
        ln.unshared_atoms = {disj.front().front()};
    return ln;
}

const std::vector<const char*>& oracle_tasks()
{
    static const std::vector<const char*> t = {"gripper__prob05", "blocks__probBLOCKS-8-0", "depot__p02", "freecell__p02",
                                               "philosophers__p03-phil4", "pegsol-08-strips__p22", "visitall__visitall_x-6_y-3_r-100",
                                               "miconic__s7-4", "parcprinter-opt11-strips__p03", "driverlog__p03"};
    return t;
}

void expect_pass(const IwPassStatistics& p, const OPass& o, const std::string& what)
{
    EXPECT_EQ(p.status, o.status) << what;
    EXPECT_EQ(p.expanded, o.expanded) << what;
    EXPECT_EQ(p.generated, o.generated) << what;
    EXPECT_EQ(p.generated_in_tree, o.in_tree) << what;
    EXPECT_EQ(p.skipped, o.skipped) << what;
}
}  // namespace

// ================================================================================================ LIW
TEST(Liw, NoLandmarksEqualsPlainIw)
{
    for (const SuiteTask& t : suite())
    {
        const auto task = Task::from_text_file(task_path(t.name));
        for (u32 k : {1u, 2u})
        {
            IwOptions io;
            io.max_width = k;
            io.optimize_iw1 = false;
            const IwResult ref = iw(*task, io);
            LiwOptions lo;
            lo.max_width = k;
            expect_same_passes(liw(*task, lo), ref, t.name + " k=" + std::to_string(k));
        }
    }
}

TEST(Liw, EqualsTheOracle)
{
    const std::vector<LmCase> cases = {{"facts"}, {"shared", true}, {"private", true, true}, {"unshared", true, false, true}};
    u32 differs = 0;  // cases whose LIW passes differ from plain IW (the landmark path is exercised)
    for (const char* name : oracle_tasks())
    {
        const auto task = Task::from_text_file(task_path(name));
        for (const LmCase& c : cases)
            for (u32 k : {1u, 2u})
            {
                const std::string what = std::string(name) + " " + c.name + " k=" + std::to_string(k);
                LiwOptions lo;
                lo.max_width = k;
                lo.landmarks = make_landmarks(*task, c);
                const IwResult r = liw(*task, lo);
                IwOptions io;
                io.max_width = k;
                io.optimize_iw1 = false;
                const IwResult plain = iw(*task, io);
                differs += plain.stats.expanded != r.stats.expanded || plain.passes.size() != r.passes.size() ? 1 : 0;
                ASSERT_NE(r.status, SearchStatus::Failed) << what << ": " << r.message;
                const State root = task->initial_state();
                for (usize i = 0; i < r.passes.size(); ++i)
                {
                    OPass o;
                    if (i == 0)
                        o = oracle_pass(*task, root, nullptr, ORoot::ArityZero, false);
                    else
                    {
                        LiwOracle nov;
                        nov.k = static_cast<u32>(i);
                        nov.ranks = oracle_ranks(*task, lo.landmarks);
                        o = oracle_pass(*task, root, &nov, ORoot::Normal, false);
                    }
                    expect_pass(r.passes[i], o, what + " pass " + std::to_string(i));
                    if (o.status == SearchStatus::Solved) {
                        EXPECT_EQ(r.plan.size(), o.plan_length) << what;
                    }
                }
            }
    }
    EXPECT_GT(differs, 4u) << "LIW should prune differently from IW on some cases";
    std::printf("LIW cases differing from IW: %u\n", differs);
}

TEST(Liw, AllPrivateWithUnsharedFails)
{
    const auto task = Task::from_text_file(task_path("gripper__prob05"));
    LiwOptions lo;
    lo.max_width = 1;
    lo.landmarks = make_landmarks(*task, {"bad", true, true, true});
    const IwResult r = liw(*task, lo);
    EXPECT_EQ(r.status, SearchStatus::Failed);
    EXPECT_FALSE(r.message.empty());
}

// ================================================================================================ abstracted IW
namespace
{
/// The abstracted features and tuples, written from the definition of the features and tuples.
struct AiwOracle : OracleNovelty
{
    const Task* task = nullptr;
    u32 width = 1;
    bool base = false;
    Atoms preserved;
    std::optional<OracleRanks> ranks;
    std::map<std::vector<u32>, u32> ids;
    std::set<std::pair<u32, std::vector<u32>>> seen;

    u32 id(const std::vector<u32>& key) { return ids.emplace(key, static_cast<u32>(ids.size())).first->second; }
    std::vector<u32> features(u32 slot)
    {
        const formalism::TaskData& t = task->data();
        const u32 pred = task->atoms().predicate(SlotId{slot}).v;
        const std::vector<u32> args(task->atoms().arguments(SlotId{slot}).begin(), task->atoms().arguments(SlotId{slot}).end());
        std::vector<u32> full{1, pred};
        full.insert(full.end(), args.begin(), args.end());
        std::vector<u32> out;
        if (has(preserved, slot))
        {
            out.push_back(id(full));
            if (args.size() <= 1)
                return out;
        }
        if (args.empty())
            return {id(full)};
        for (u32 i = 0; i < args.size(); ++i)
        {
            std::vector<u32> key{0, pred, i, args[i]};
            if (!base)
                for (u32 j = 0; j < args.size(); ++j)
                {
                    if (j == i)
                        continue;
                    const formalism::Range r = t.objects[args[j]].types;
                    if (r.count == 0)
                    {
                        key.push_back(1);
                        key.push_back(~u32{0});
                        continue;
                    }
                    key.push_back(r.count);
                    for (u32 x = 0; x < r.count; ++x)
                        key.push_back(t.type_ids[r.begin + x].v);
                }
            out.push_back(id(key));
        }
        return out;
    }
    /// Marks the tuples of s (atoms of `parent` are not added; null: all added) under rank r.
    bool mark(u32 r, const Atoms& s, const Atoms* parent)
    {
        std::vector<std::vector<u32>> f;
        std::vector<bool> added;
        for (u32 a : s)
        {
            f.push_back(features(a));
            added.push_back(!parent || !has(*parent, a));
        }
        bool novel = false;
        auto put = [&](std::vector<u32> t)
        {
            std::sort(t.begin(), t.end());
            if (std::adjacent_find(t.begin(), t.end()) != t.end())
                return;  // repeated feature
            novel = seen.insert({r, t}).second || novel;
        };
        const usize G = s.size();
        for (usize i = 0; i < G; ++i)
            if (added[i])
                for (u32 x : f[i])
                    put({x});
        if (width >= 2)
            for (usize i = 0; i < G; ++i)
                for (usize j = i + 1; j < G; ++j)
                    if (added[i] || added[j])
                        for (u32 x : f[i])
                            for (u32 y : f[j])
                                put({x, y});
        if (width >= 3)
            for (usize i = 0; i < G; ++i)
                for (usize j = i + 1; j < G; ++j)
                    for (usize l = j + 1; l < G; ++l)
                        if (added[i] || added[j] || added[l])
                            for (u32 x : f[i])
                                for (u32 y : f[j])
                                    for (u32 z : f[l])
                                        put({x, y, z});
        return novel;
    }
    bool init(const Atoms& s) override
    {
        if (ranks)
            for (u32 r : ranks->of(s))
                mark(r, s, nullptr);
        else
            mark(0, s, nullptr);
        return true;
    }
    bool test(const Atoms& p, const Atoms& c) override
    {
        if (!ranks)
            return mark(0, c, &p);
        std::vector<u32> flipped, kept;
        ranks->split(p, c, flipped, kept);
        bool novel = false;
        for (u32 r : flipped)
            novel = mark(r, c, nullptr) || novel;
        for (u32 r : kept)
            novel = mark(r, c, &p) || novel;
        return novel;
    }
};

struct AiwCase
{
    u32 width;
    bool base, preserve_goals, keep_depth_one, landmarks;
};
}  // namespace

TEST(AbstractedIw, EqualsTheOracle)
{
    const std::vector<AiwCase> cases = {{1, false, true, false, false}, {1, true, false, false, false}, {1, false, false, true, false},
                                        {2, false, true, false, false}, {2, true, true, false, false},  {3, false, true, false, false},
                                        {1, false, true, false, true},  {2, false, true, false, true}};
    u32 differs = 0;
    for (const char* name : oracle_tasks())
    {
        const auto task = Task::from_text_file(task_path(name));
        for (const AiwCase& c : cases)
        {
            if (c.width == 3 && std::string(name) != "gripper__prob05" && std::string(name) != "pegsol-08-strips__p22")
                continue;  // the oracle's width-3 sets are slow
            const std::string what = std::string(name) + " w=" + std::to_string(c.width) + (c.base ? " base" : "") +
                                     (c.preserve_goals ? " goals" : "") + (c.keep_depth_one ? " keep1" : "") + (c.landmarks ? " lm" : "");
            AbstractedIwOptions o;
            o.width = c.width;
            o.base_abstracted = c.base;
            o.preserve_goal_atoms = c.preserve_goals;
            o.keep_depth_one_novel = c.keep_depth_one;
            if (c.landmarks)
                o.landmarks = make_landmarks(*task, {"shared", true});
            const IwResult r = abstracted_iw(*task, o);
            differs += iw_pass(*task, c.width).passes[0].expanded != r.passes[0].expanded ? 1 : 0;
            ASSERT_EQ(r.passes.size(), 1u) << what << ": " << r.message;
            AiwOracle nov;
            nov.task = task.get();
            nov.width = c.width;
            nov.base = c.base;
            if (c.preserve_goals)
                nov.preserved = slots_of(*task, goal_atoms(*task));
            if (c.landmarks)
            {
                nov.ranks = oracle_ranks(*task, o.landmarks);
                for (const Atoms& g : nov.ranks->groups)
                    nov.preserved.insert(nov.preserved.end(), g.begin(), g.end());
                std::sort(nov.preserved.begin(), nov.preserved.end());
                nov.preserved.erase(std::unique(nov.preserved.begin(), nov.preserved.end()), nov.preserved.end());
            }
            const OPass op = oracle_pass(*task, task->initial_state(), &nov, ORoot::Continuation, c.keep_depth_one);
            expect_pass(r.passes[0], op, what);
            EXPECT_EQ(r.status, op.status) << what;
            if (op.status == SearchStatus::Solved) {
                EXPECT_EQ(r.plan.size(), op.plan_length) << what;
            }
        }
    }
    EXPECT_GT(differs, 4u) << "abstracted novelty should prune differently from IW(k) on some cases";
    std::printf("AIW cases differing from IW: %u\n", differs);
}

TEST(AbstractedIw, ProjectiveAliasAndErrors)
{
    const auto task = Task::from_text_file(task_path("blocks__probBLOCKS-8-0"));
    ProjectiveIwOptions p;
    AbstractedIwOptions a;
    a.width = 1;
    a.base_abstracted = true;
    a.preserve_goal_atoms = false;
    expect_same_passes(projective_iw(*task, p), abstracted_iw(*task, a), "projective = BAIW(1) without goal atoms");
    p.typed_projection = true;
    p.keep_goal_nonunary_atoms = true;
    a.base_abstracted = false;
    a.preserve_goal_atoms = true;
    expect_same_passes(projective_iw(*task, p), abstracted_iw(*task, a), "typed projective = AIW(1) with goal atoms");
    a.width = 4;
    EXPECT_EQ(abstracted_iw(*task, a).status, SearchStatus::Failed);
}

// ================================================================================================ landmark table layouts
namespace
{
std::vector<u64> words_of(const std::vector<u32>& atoms)
{
    std::vector<u64> w;
    for (u32 a : atoms)
    {
        if (bits::word_of(a) >= w.size())
            w.resize(bits::word_of(a) + 1, 0);
        bits::set(w.data(), a);
    }
    return w;
}

std::vector<u32> random_atoms(SplitMix64& rng, const std::vector<u32>& pool, u32 max_size)
{
    std::vector<u32> out;
    const u64 n = rng.bounded(max_size + 1);
    for (u64 i = 0; i < n; ++i)
        out.push_back(pool[rng.bounded(pool.size())]);
    std::sort(out.begin(), out.end());
    out.erase(std::unique(out.begin(), out.end()), out.end());
    return out;
}
}  // namespace

TEST(LandmarkTable, ChildMaskEqualsMask)
{
    SplitMix64 rng(7);
    const std::vector<std::vector<std::vector<u32>>> groupings = {{{3}, {5}, {9}, {70}}, {{3}, {5, 7}, {7, 9}, {}, {11}, {70, 3}}};
    std::vector<u32> pool;
    for (u32 a = 0; a < 16; ++a)
        pool.push_back(a);
    pool.push_back(70);
    pool.push_back(71);
    for (const auto& groups : groupings)
    {
        const novelty::LandmarkCoordinates coords(groups);
        const u32 mw = coords.mask_words();
        std::vector<u64> pm(mw), cm(mw), inc(mw), f1(mw), k1(mw);
        std::vector<u32> flipped, kept;
        for (int it = 0; it < 4000; ++it)
        {
            const std::vector<u32> p = random_atoms(rng, pool, 8), add = random_atoms(rng, pool, 3), del = random_atoms(rng, pool, 3);
            std::vector<u32> c;
            for (u32 a : p)
                if (!std::binary_search(del.begin(), del.end(), a))
                    c.push_back(a);
            c.insert(c.end(), add.begin(), add.end());
            std::sort(c.begin(), c.end());
            c.erase(std::unique(c.begin(), c.end()), c.end());
            std::vector<u32> added;  // the engine's add list: added atoms false in the parent
            for (u32 a : add)
                if (!std::binary_search(p.begin(), p.end(), a))
                    added.push_back(a);
            std::vector<SlotId> dels;
            for (u32 a : del)
                dels.push_back(SlotId{a});
            const std::vector<u64> pw = words_of(p), cw = words_of(c);
            const bool pany = coords.mask(pw.data(), static_cast<u32>(pw.size()), pm.data());
            const bool cany = coords.mask(cw.data(), static_cast<u32>(cw.size()), cm.data());
            const bool iany = coords.child_mask(pm.data(), cw.data(), static_cast<u32>(cw.size()), added, dels, inc.data());
            ASSERT_EQ(cany, iany);
            ASSERT_EQ(cm, inc);
            coords.split(pm.data(), pany, cm.data(), cany, flipped, kept);
            coords.split_masks(pm.data(), pany, cm.data(), cany, f1.data(), k1.data());
            std::vector<u32> f2, k2;
            bits::for_each(f1.data(), mw, [&](u64 r) { f2.push_back(static_cast<u32>(r)); });
            bits::for_each(k1.data(), mw, [&](u64 r) { k2.push_back(static_cast<u32>(r)); });
            ASSERT_EQ(flipped, f2);
            ASSERT_EQ(kept, k2);
        }
    }
}

TEST(LandmarkTable, LayoutsAgree)
{
    // rank-major (default budget), sparse (budget 0) and a table that leaves the rank-major layout for tuple-major rows
    // when the atoms grow past 64, over random operations: every call must agree
    constexpr u32 groups = 100;  // num_ranks 101 (BOT = 100)
    const std::vector<u32> rank_pool = {0, 1, 2, 50, 99, 100};
    for (u32 k : {1u, 2u})
    {
        novelty::LandmarkTableOptions fast, sparse, switching;
        sparse.max_dense_bytes = 0;
        switching.max_dense_bytes = k == 1 ? 3000 : 150000;
        novelty::LandmarkNoveltyTable a(k, groups + 1, 200, fast), b(k, groups + 1, 200, sparse), c(k, groups + 1, 200, switching);
        novelty::LandmarkNoveltyTable* tables[3] = {&a, &b, &c};
        for (auto* t : tables)
            t->reserve(20);
        EXPECT_TRUE(a.dense());
        EXPECT_FALSE(b.dense());
        EXPECT_TRUE(c.dense());
        const u64 c_bytes = c.bytes();
        SplitMix64 rng(11 + k);
        std::vector<u32> pool = {0, 1, 2, 3, 5, 8, 13, 21, 34, 40, 55, 63};
        u32 novel = 0, calls = 0;
        const u32 mw = bits::words_for(groups + 1);
        for (int it = 0; it < 6000; ++it)
        {
            if (it == 3000)
                for (u32 x : {64u, 65u, 90u, 100u, 127u})
                    pool.push_back(x);
            const std::vector<u32> p = random_atoms(rng, pool, 5), w = random_atoms(rng, pool, 5);
            const std::vector<u32> ranks = random_atoms(rng, rank_pool, 3);
            const std::vector<u64> pw = words_of(p), ww = words_of(w);
            const u32 pn = static_cast<u32>(pw.size()), wn = static_cast<u32>(ww.size());
            std::vector<u32> add;
            for (u32 x : w)
                if (!std::binary_search(p.begin(), p.end(), x))
                    add.push_back(x);
            const u64 op = rng.bounded(3);
            bool r[3] = {false, false, false};
            if (op == 0)
                for (int i = 0; i < 3; ++i)
                    r[i] = tables[i]->mark_state(ww.data(), wn, ranks);
            else if (op == 1)
                for (int i = 0; i < 3; ++i)
                    r[i] = tables[i]->mark_transition(pw.data(), pn, ww.data(), wn, ranks);
            else
            {
                std::vector<u64> fm(mw, 0), km(mw, 0);
                for (u32 x : ranks)
                    bits::set(rng.bounded(2) ? fm.data() : km.data(), x);
                for (int i = 0; i < 3; ++i)
                    r[i] = tables[i]->mark_successor(pw.data(), pn, ww.data(), wn, add, fm.data(), km.data());
            }
            ASSERT_EQ(r[0], r[1]) << "k=" << k << " op " << op << " at " << it;
            ASSERT_EQ(r[0], r[2]) << "k=" << k << " op " << op << " at " << it;
            novel += r[0] ? 1 : 0;
            ++calls;
        }
        EXPECT_TRUE(a.dense());
        EXPECT_FALSE(b.dense());
        EXPECT_TRUE(c.dense()) << "the switching table should end tuple-major dense";
        EXPECT_NE(c.bytes(), c_bytes);
        EXPECT_GT(novel, 30u) << "k=" << k;  // the small universe saturates (k = 1: 48 novel calls)
        EXPECT_LT(novel + 500, calls) << "k=" << k;
        std::printf("k=%u: %u of %u calls novel\n", k, novel, calls);
    }
}

TEST(Liw, TableLayoutsAgree)
{
    const std::vector<LmCase> cases = {{"facts"}, {"shared", true}, {"private", true, true}};
    for (const char* name : oracle_tasks())
    {
        const auto task = Task::from_text_file(task_path(name));
        for (const LmCase& c : cases)
            for (u32 k : {1u, 2u})
            {
                LiwOptions lo;
                lo.max_width = k;
                lo.landmarks = make_landmarks(*task, c);
                const IwResult fast = liw(*task, lo);
                lo.landmarks.tables.max_dense_bytes = 0;
                expect_same_passes(fast, liw(*task, lo), std::string(name) + " " + c.name + " k=" + std::to_string(k) + " sparse");
            }
    }
}

// ================================================================================================ state tracker
TEST(StateTracker, SuccessorRecordingEqualsFullRecording)
{
    // record_successor (the parent's rows and reached atoms reused) equals record over a breadth-first exploration
    // that creates every successor of every expanded state, as the IW family's tracked searches do
    for (const SuiteTask& t : suite())
    {
        const auto task = Task::from_text_file(task_path(t.name));
        const WorkspaceLease lease = task->workspace();
        Successors& succ = lease->successors();
        sd::StateTracker full(*task, true, true), incremental(*task, true, true);
        const State root = task->initial_state();
        full.record(root.data(), root.size_words());
        incremental.record(root.data(), root.size_words());
        std::vector<State> queue{root};
        std::unordered_set<State> seen{root};
        for (usize q = 0; q < queue.size() && q < 300; ++q)
        {
            const State parent = queue[q];
            for (const Action& a : succ.applicable_actions(parent))
            {
                const State child = succ.apply(parent, a.label());
                std::vector<u32> add;
                bits::for_each(child.data(), child.size_words(),
                               [&](u64 x)
                               {
                                   if (!bits::test(parent.data(), parent.size_words(), static_cast<u32>(x)))
                                       add.push_back(static_cast<u32>(x));
                               });
                const bool fresh = full.record(child.data(), child.size_words());
                ASSERT_EQ(incremental.record_successor(child.data(), child.size_words(), add), fresh) << t.name;
                if (seen.insert(child).second)
                    queue.push_back(child);
            }
        }
        auto trimmed = [](std::span<const u64> w) { return std::vector<u64>(w.begin(), w.begin() + bits::trimmed_size(w.data(), static_cast<u32>(w.size()))); };
        EXPECT_EQ(incremental.num_states(), full.num_states()) << t.name;
        EXPECT_EQ(trimmed(incremental.reached()), trimmed(full.reached())) << t.name;
        EXPECT_TRUE(std::ranges::equal(incremental.first_achievers(), full.first_achievers())) << t.name;
        const auto& a = incremental.co_occurrence();
        const auto& b = full.co_occurrence();
        ASSERT_EQ(a.size(), b.size()) << t.name;
        for (usize i = 0; i < a.size(); ++i)
            ASSERT_EQ(trimmed(a[i]), trimmed(b[i])) << t.name << " row " << i;
    }
}

TEST(AbstractedIw, PairLayoutsAgree)
{
    // width 2: the dense pair tables, the pair set (max_dense_bytes 0) and a switch from one to the other mid-search
    // give the same passes, with and without landmark ranks
    u32 switched = 0;
    for (const SuiteTask& t : suite())
    {
        const auto task = Task::from_text_file(task_path(t.name));
        for (bool lm : {false, true})
        {
            AbstractedIwOptions o;
            o.width = 2;
            o.control.budget.max_expanded = 3000;
            if (lm)
                o.landmarks = make_landmarks(*task, {"shared", true});
            const IwResult dense = abstracted_iw(*task, o);
            o.landmarks.tables.max_dense_bytes = 0;
            const IwResult set = abstracted_iw(*task, o);
            o.landmarks.tables.max_dense_bytes = 4096;
            const IwResult mixed = abstracted_iw(*task, o);
            const std::string what = t.name + (lm ? " lm" : "");
            expect_same_passes(dense, set, what + " dense = set");
            expect_same_passes(mixed, set, what + " switch = set");
            switched += dense.passes[0].expanded > 50 ? 1 : 0;
        }
    }
    EXPECT_GT(switched, 10u) << "most cases should grow past the small dense budget";
}

TEST(IwVariantSearchTree, MatchesObserverForLandmarkAndAbstractedNovelty)
{
    const auto task = Task::from_text_file(task_path("philosophers__p03-phil4"));
    for (bool abstracted : {false, true})
    {
        TreeObserver obs;
        IwResult r;
        if (abstracted)
        {
            AbstractedIwOptions o;
            o.tree = TreeRecord::Transitions;
            o.control.observer = &obs;
            o.control.budget.max_states = 100;
            r = abstracted_iw(*task, o);
        }
        else
        {
            LiwOptions o;
            o.max_width = 1;
            o.tree = TreeRecord::Transitions;
            o.control.observer = &obs;
            o.control.budget.max_states = 100;
            r = liw(*task, o);
        }
        ASSERT_EQ(r.passes.size(), obs.passes.size());
        for (usize i = 0; i < r.passes.size(); ++i)
            expect_tree_events(*task, r.passes[i], obs.passes[i]);
    }
}

namespace
{
struct ExpansionProgress : SearchObserver
{
    std::vector<std::pair<u64, State>> expanded;
    std::vector<u64> entered;
    bool pending = false;
    void on_expand(u64 id, StateView state) override
    {
        EXPECT_FALSE(pending);
        pending = true;
        expanded.emplace_back(id, State(state));
    }
    bool on_progress(const SearchStatistics& stats) override
    {
        EXPECT_TRUE(pending);
        pending = false;
        entered.push_back(stats.states);
        return true;
    }
    void on_generate(u64, const Action&, u64, StateView, bool) override { EXPECT_FALSE(pending); }
};

void expect_same_nodes(const IwResult& a, const IwResult& b)
{
    ASSERT_EQ(a.status, b.status);
    ASSERT_EQ(a.passes.size(), b.passes.size());
    for (usize i = 0; i < a.passes.size(); ++i)
    {
        ASSERT_EQ(static_cast<bool>(a.passes[i].tree), static_cast<bool>(b.passes[i].tree));
        if (a.passes[i].tree)
        {
            const SearchTree& x = *a.passes[i].tree;
            const SearchTree& y = *b.passes[i].tree;
            ASSERT_EQ(x.num_nodes(), y.num_nodes());
            ASSERT_EQ(x.numeric_words, y.numeric_words);
            EXPECT_EQ(x.parent, y.parent);
            EXPECT_EQ(x.depth, y.depth);
            EXPECT_EQ(x.schema, y.schema);
            EXPECT_EQ(x.binding, y.binding);
            EXPECT_EQ(x.node_flags, y.node_flags);
            EXPECT_EQ(x.expansion_order, y.expansion_order);
            ASSERT_EQ(x.words, y.words);
            const usize count = x.num_nodes() * (x.words + x.numeric_words);
            EXPECT_TRUE(std::equal(x.rows.begin(), x.rows.begin() + count, y.rows.begin(), y.rows.begin() + count));
        }
    }
}

/// The node ids of the expansions an observer heard, in order.
std::vector<i32> expansion_ids(const ExpansionProgress& obs)
{
    std::vector<i32> ids;
    for (const auto& [id, state] : obs.expanded)
        ids.push_back(static_cast<i32>(id));
    return ids;
}
}

TEST(Iw1Actions, TreesAndProgressWithSuccessorOrdering)
{
    for (const char* name : {"gripper__prob05", "rovers__p02", "logistics00__probLOGISTICS-6-1"})
    {
        const auto task = Task::from_text_file(task_path(name));
        for (bool abstracted : {false, true})
            for (bool reordered : {false, true})
                for (TreeRecord record : {TreeRecord::Nodes, TreeRecord::Transitions})
                {
                    auto run = [&](u32 flags, ExpansionProgress& obs)
                    {
                        IwOptions o;
                        o.max_width = 1;
                        o.optimize_iw1 = false;
                        o.tree = record;
                        o.control.observer = &obs;
                        o.control.progress_interval = 1;
                        o.control.goal.kind = GoalSpec::Kind::Custom;
                        o.control.goal.test = [](StateView) { return false; };
                        o.incremental_first_applicability = (flags & 1) != 0;
                        o.precheck_add_effects = (flags & 2) != 0;
                        if (reordered)
                            o.successor_order = [](StateView, std::span<const Action> a, std::vector<u32>& order)
                            {
                                for (u32 i = static_cast<u32>(a.size()); i-- > 0;)
                                    order.push_back(i);
                            };
                        if (!abstracted)
                            return iw(*task, o);
                        AbstractedIwOptions a;
                        a.control = o.control;
                        a.tree = o.tree;
                        a.successor_order = o.successor_order;
                        a.keep_depth_one_novel = true;
                        a.incremental_first_applicability = o.incremental_first_applicability;
                        a.precheck_add_effects = o.precheck_add_effects;
                        return abstracted_iw(*task, a);
                    };
                    ExpansionProgress baseline_obs;
                    const auto baseline = run(0, baseline_obs);
                    for (u32 flags : {1u, 2u, 3u})
                    {
                        SCOPED_TRACE(std::string(name) + " flags=" + std::to_string(flags));
                        ExpansionProgress obs;
                        const auto result = run(flags, obs);
                        expect_same_nodes(baseline, result);
                        EXPECT_EQ(baseline_obs.expanded, obs.expanded);
                        EXPECT_EQ(baseline_obs.entered, obs.entered);
                    }
                }
    }
}

TEST(Iw1Actions, AllTestedBeamsKeepTreesAndExpansionOrder)
{
    const std::string childsnack = std::string(MYMYR_TEST_DATA_DIR) + "/tasks_iw/ipc__childsnack-ipc__p01-medium.txt";
    for (const std::string& path : {task_path("gripper__prob05"), task_path("rovers__p02"), task_path("logistics00__probLOGISTICS-6-1"), childsnack})
    {
        const auto task = Task::from_text_file(path);
        bool skipped_actions = false;
        std::array<bool, 3> skipped_transitions{};  // per flags 1..3
        for (int kind = 0; kind < 4; ++kind)  // optimized IW(1), the IW(0)/IW(1) ladder, typed abstracted IW, projective IW
            for (u32 width : {4u, 64u})
                for (bool ties : {false, true})
                {
                    // target: the goal state (null: a goal never met)
                    auto run = [&](u32 flags, SearchObserver* obs, TreeRecord record, const State* target = nullptr)
                    {
                        IwOptions o;
                        o.max_width = 1;
                        o.optimize_iw1 = kind == 0;
                        o.tree = record;
                        o.control.observer = obs;
                        o.control.progress_interval = 1;
                        o.control.goal.kind = GoalSpec::Kind::Custom;
                        o.control.goal.test = [target](StateView s) { return target && State(s) == *target; };
                        o.layers.kind = LayerOrdering::Kind::GoalCount;
                        o.layers.beam_width = width;
                        o.layers.beam_novelty = LayerOrdering::BeamNovelty::AllTested;
                        o.layers.randomize_ties = ties;
                        o.layers.seed = 11;
                        o.incremental_first_applicability = (flags & 1) != 0;
                        o.precheck_add_effects = (flags & 2) != 0;
                        if (kind < 2)
                            return iw(*task, o);
                        AbstractedIwOptions a;
                        a.control = o.control;
                        a.tree = o.tree;
                        a.layers = o.layers;
                        a.preserve_goal_atoms = kind == 2;
                        a.keep_depth_one_novel = kind == 3;
                        a.incremental_first_applicability = o.incremental_first_applicability;
                        a.precheck_add_effects = o.precheck_add_effects;
                        return abstracted_iw(*task, a);
                    };
                    const std::string what = path + " kind " + std::to_string(kind) + " beam " + std::to_string(width) + (ties ? " ties" : "");
                    const IwResult baseline = run(0, nullptr, TreeRecord::Nodes);
                    ExpansionProgress baseline_obs;
                    const IwResult observed = run(0, &baseline_obs, TreeRecord::Transitions);
                    ASSERT_EQ(baseline.status, SearchStatus::Exhausted) << what;
                    // expansion_order lists the expansions in the order the observer hears them
                    std::vector<i32> order;
                    for (const IwPassStatistics& p : observed.passes)
                        if (p.tree)
                        {
                            EXPECT_EQ(p.tree->expansion_order.size(), p.expanded) << what;
                            order.insert(order.end(), p.tree->expansion_order.begin(), p.tree->expansion_order.end());
                        }
                    EXPECT_EQ(order, expansion_ids(baseline_obs)) << what;
                    for (u32 flags : {1u, 2u, 3u})
                    {
                        SCOPED_TRACE(what + " flags=" + std::to_string(flags));
                        const IwResult result = run(flags, nullptr, TreeRecord::Nodes);
                        expect_same_nodes(baseline, result);
                        ASSERT_EQ(result.passes.size(), baseline.passes.size());
                        for (usize i = 0; i < result.passes.size(); ++i)
                        {
                            const IwPassStatistics& x = result.passes[i];
                            const IwPassStatistics& y = baseline.passes[i];
                            EXPECT_EQ(x.expanded, y.expanded);
                            EXPECT_EQ(x.skipped, y.skipped);
                            EXPECT_EQ(x.generated_in_tree, y.generated_in_tree);
                            // incremental discovery skips the actions tested before; the unobserved path prechecks
                            // add effects with or without the option
                            if (x.width != 1)
                                continue;
                            if (flags & 1)
                            {
                                EXPECT_LE(x.generated, y.generated);
                                skipped_actions = skipped_actions || x.generated < y.generated;
                            }
                            else
                            {
                                EXPECT_EQ(x.generated, y.generated);
                            }
                        }
                        // observed: the same expansions; the precheck drops the transitions it rejects from the tree
                        ExpansionProgress obs;
                        const IwResult traced = run(flags, &obs, TreeRecord::Transitions);
                        expect_same_nodes(observed, traced);
                        EXPECT_EQ(obs.expanded, baseline_obs.expanded);
                        EXPECT_EQ(obs.entered, baseline_obs.entered);
                        const usize rows = traced.passes.back().tree->num_transitions();
                        EXPECT_LE(rows, observed.passes.back().tree->num_transitions());
                        skipped_transitions[flags - 1] = skipped_transitions[flags - 1] || rows < observed.passes.back().tree->num_transitions();
                    }
                    // a goal met in the middle of the last expanded layer (these beams do not reach the task's goal):
                    // the same status, plan and trees up to the goal
                    const SearchTree& full = *baseline.passes.back().tree;
                    const auto& expanded_nodes = full.expansion_order;
                    i32 deepest = 0;
                    for (i32 id : expanded_nodes)
                        deepest = std::max(deepest, full.depth[id]);
                    std::vector<i32> last;
                    for (i32 id : expanded_nodes)
                        if (full.depth[id] == deepest)
                            last.push_back(id);
                    const i32 goal_node = last[last.size() / 2];
                    const State target(full.rows.data() + usize(goal_node) * (full.words + full.numeric_words), full.words);
                    const IwResult goal_baseline = run(0, nullptr, TreeRecord::Nodes, &target);
                    ASSERT_EQ(goal_baseline.status, SearchStatus::Solved) << what;
                    ASSERT_EQ(goal_baseline.goal_state, target) << what;
                    for (u32 flags : {1u, 2u, 3u})
                    {
                        SCOPED_TRACE(what + " goal flags=" + std::to_string(flags));
                        const IwResult result = run(flags, nullptr, TreeRecord::Nodes, &target);
                        expect_same_nodes(goal_baseline, result);
                        EXPECT_EQ(result.plan, goal_baseline.plan);
                    }
                }
        // every task has beams where the filters skip work
        EXPECT_TRUE(skipped_actions) << path;
        for (bool skipped : skipped_transitions)
            EXPECT_TRUE(skipped) << path;
    }
}

TEST(Iw1Actions, IncrementalRefusesCapsSurvivorsOnlyBeamsAndThreads)
{
    const auto task = Task::from_text_file(task_path("gripper__prob05"));
    auto refused = [&](const LayerOrdering& lo, u32 threads, const char* reason)
    {
        AbstractedIwOptions a;
        a.layers = lo;
        a.threads = threads;
        a.incremental_first_applicability = true;
        try
        {
            (void) abstracted_iw(*task, a);
            ADD_FAILURE() << "not refused: " << reason;
        }
        catch (const std::invalid_argument& e)
        {
            EXPECT_NE(std::string(e.what()).find(reason), std::string::npos) << e.what();
        }
    };
    LayerOrdering lo;
    lo.kind = LayerOrdering::Kind::GoalCount;
    lo.max_next_layer_states = 3;
    refused(lo, 1, "max_next_layer_states");
    lo.max_next_layer_states = ~u32{0};
    lo.beam_width = 3;
    for (auto mode : {LayerOrdering::BeamNovelty::SurvivorsOnly, LayerOrdering::BeamNovelty::RelaxedSurvivorsOnly})
    {
        lo.beam_novelty = mode;
        refused(lo, 1, "all-tested novelty in a beam");
    }
    lo.beam_novelty = LayerOrdering::BeamNovelty::AllTested;
    refused(lo, 2, "one thread");
}

TEST(EngineOnSparseStates, ClassicLadderEqualsIwInDenseAtomMode)
{
    // dense atom mode leaves most words of a state zero: both engines store such rows as atom lists (iw() is checked
    // against the reference pass on these tasks in test_iw.cpp), including the goal-count layer keys and a beam
    for (const char* name : {"freecell__p02", "organic-synthesis-opt18-strips__p20"})
    {
        TaskOptions to;
        to.atoms = TaskOptions::Atoms::Dense;
        const auto task = Task::from_text_file(task_path(name), to);
        const std::vector<LayerOrdering> orderings{LayerOrdering{}, LayerOrdering{.kind = LayerOrdering::Kind::GoalCount},
                                                   LayerOrdering{.kind = LayerOrdering::Kind::GoalCount, .beam_width = 50}};
        for (u32 k : {1u, 2u})
            for (usize i = 0; i < orderings.size(); ++i)
            {
                const LayerOrdering& lo = orderings[i];
                SearchControl control;
                control.budget.max_expanded = 1500;
                IwOptions o;
                o.max_width = k;
                o.layers = lo;
                o.control = control;
                const IwResult ref = iw(*task, o);
                ASSERT_NE(ref.status, SearchStatus::Failed) << ref.message;
                expect_same_passes(run_classic(*task, k, {.layers = lo}, nullptr, control), ref,
                                   std::string(name) + " k=" + std::to_string(k) + " ordering " + std::to_string(i));
            }
    }
}

// ================================================================================================ stops inside a pass
namespace
{
/// One schema with objects^3 applicable bindings in the initial state, all distinct successors. With the
/// forward-checking matcher its bindings are buffered and sorted for the canonical order before the first one is
/// emitted.
TaskPtr cube_task(u32 objects)
{
    std::ostringstream text;
    text << "O " << objects << "\nP 2\nF 0 free\nF 3 trip\nSI 0\nFI 1\n0\nG 1\n1 1 0 0 0\nA 1\n"
         << "touch 3\nL 1\n0 1\nE 1\n0\nL 0\nF 1\n1 1 0 1 2\n";
    std::istringstream input(text.str());
    TaskOptions options;
    options.matching = TaskOptions::Matching::ForwardChecking;
    return Task::create(formalism::read_task_text(input), options);
}

/// A pruner whose tables hold a terabyte once the start state is marked; it records what the stop it was handed said.
struct HeavyRootPruner : sd::NullPruner
{
    u64 held = 0;
    bool said_stop = false;
    bool init(const u64*, u32, const std::function<bool()>& stop)
    {
        held = u64{1} << 40;
        said_stop = stop();
        return true;
    }
    [[nodiscard]] u64 bytes() const { return held; }
};

/// A pruner whose root marking was cut short by the search's stop: it requests the token and reports the root as not
/// entering (a partly marked root need not count as novel).
struct StoppedRootPruner : sd::NullPruner
{
    CancelToken token;
    bool init(const u64*, u32, const std::function<bool()>&)
    {
        token.request();
        return false;
    }
};
}  // namespace

TEST(LandmarkTable, MarkStateGivesUpOnItsStop)
{
    constexpr u32 ranks = 200;
    std::vector<u32> rank_list(ranks);
    for (u32 r = 0; r < ranks; ++r)
        rank_list[r] = r;
    for (u32 k : {1u, 2u})
        for (u64 budget : {u64{256} << 20, u64{0}})  // rank-major dense, sparse
        {
            const std::string what = "k=" + std::to_string(k) + (budget ? " dense" : " sparse");
            novelty::LandmarkTableOptions options;
            options.max_dense_bytes = budget;
            const u32 atoms = k == 1 ? 500 : 60;
            std::vector<u32> state(atoms);
            for (u32 a = 0; a < atoms; ++a)
                state[a] = a;
            const std::vector<u64> w = words_of(state);
            const u32 n = static_cast<u32>(w.size());
            novelty::LandmarkNoveltyTable plain(k, ranks + 1, atoms, options), polled(k, ranks + 1, atoms, options),
                stopped(k, ranks + 1, atoms, options), late(k, ranks + 1, atoms, options);
            for (auto* t : {&plain, &polled, &stopped, &late})
                t->reserve(atoms);
            ASSERT_EQ(plain.dense(), budget != 0) << what;
            u32 asked = 0;
            EXPECT_TRUE(plain.mark_state(w.data(), n, rank_list)) << what;
            EXPECT_TRUE(polled.mark_state(w.data(), n, rank_list, [&] { return ++asked, false; })) << what;
            EXPECT_GT(asked, 1u) << what;
            EXPECT_FALSE(polled.stopped()) << what;
            EXPECT_FALSE(plain.mark_state(w.data(), n, rank_list)) << what << ": every pair is marked";
            EXPECT_FALSE(polled.mark_state(w.data(), n, rank_list)) << what << ": a stop that never says yes changes nothing";
            EXPECT_EQ(plain.bytes(), polled.bytes()) << what;

            u32 asked_stop = 0;
            stopped.mark_state(w.data(), n, rank_list, [&] { return ++asked_stop, true; });
            EXPECT_TRUE(stopped.stopped()) << what;
            EXPECT_EQ(asked_stop, 1u) << what << ": the first yes ends the marking";
            u32 asked_late = 0;
            late.mark_state(w.data(), n, rank_list, [&] { return ++asked_late == 2; });
            EXPECT_TRUE(late.stopped()) << what;
            EXPECT_EQ(asked_late, 2u) << what;
            // a stopped marking holds only some pairs, so marking the state again finds unmarked ones
            EXPECT_TRUE(stopped.mark_state(w.data(), n, rank_list)) << what;
            EXPECT_FALSE(stopped.stopped()) << what << ": stopped() describes the last marking";
            EXPECT_TRUE(late.mark_state(w.data(), n, rank_list)) << what;
        }
}

TEST(NoveltyPass, AStoppedRootMarkingEndsThePassWithTheStopsStatus)
{
    const auto task = Task::from_text_file(task_path("gripper__prob05"));
    const State root = task->initial_state();
    for (bool deadline : {false, true})
    {
        SearchControl control;
        StoppedRootPruner pruner;
        control.cancel = pruner.token;
        if (deadline)
            control.budget.max_seconds = 0;  // due at once
        const WorkspaceLease lease = task->workspace();
        Successors& succ = lease->successors();
        const sd::GoalTest goal = sd::GoalTest::from_spec(*task, control.goal);
        const sd::BlockedSet blocked(control.blocked_states);
        sd::Env env(*task, succ, goal, blocked, control);
        sd::PassOut out;
        sd::novelty_pass(env, root.view(), pruner, sd::PassConfig{.arity = 1}, out);
        // the root did not enter, yet the pass is not exhausted: it was stopped
        EXPECT_EQ(out.st.status, deadline ? SearchStatus::OutOfTime : SearchStatus::Cancelled);
        EXPECT_EQ(out.st.expanded, 0u);
    }
}

TEST(NoveltyPass, ARootMarkingPastTheMemoryBudgetEndsThePassOutOfMemory)
{
    const auto task = Task::from_text_file(task_path("gripper__prob05"));
    const State root = task->initial_state();
    for (bool budget : {true, false})
    {
        SearchControl control;
        if (budget)
            control.budget.max_bytes = u64{1} << 30;
        HeavyRootPruner pruner;
        const WorkspaceLease lease = task->workspace();
        Successors& succ = lease->successors();
        const sd::GoalTest goal = sd::GoalTest::from_spec(*task, control.goal);
        const sd::BlockedSet blocked(control.blocked_states);
        sd::Env env(*task, succ, goal, blocked, control);
        sd::PassOut out;
        sd::novelty_pass(env, root.view(), pruner, sd::PassConfig{.arity = 1}, out);
        // the marking's stop says so as soon as the tables pass the budget, and the root is never expanded
        EXPECT_EQ(pruner.said_stop, budget);
        if (budget)
        {
            EXPECT_EQ(out.st.status, SearchStatus::OutOfMemory);
            EXPECT_EQ(out.st.expanded, 0u);
        }
        else
            EXPECT_GT(out.st.expanded, 0u);
    }
}

TEST(Liw, ACancellationStopsWhileTheRootsActionsAreSorted)
{
    // 41^3 = 68921 bindings of one schema, buffered and sorted before any is emitted: the search asks the token while
    // it buffers, so it stops before the first transition (it used to wait for the first check of an emitted one)
    const auto task = cube_task(41);
    for (bool deadline : {false, true})
    {
        LiwOptions o;
        o.max_width = 1;
        CancelToken token = o.control.cancel;
        o.control.goal.kind = GoalSpec::Kind::Custom;
        o.control.goal.test = [&](StateView) {
            if (deadline)
                std::this_thread::sleep_for(std::chrono::milliseconds(60));
            else
                token.request();
            return false;
        };
        if (deadline)
            o.control.budget.max_seconds = 0.05;
        const IwResult r = liw(*task, o);
        EXPECT_EQ(r.status, deadline ? SearchStatus::OutOfTime : SearchStatus::Cancelled);
        ASSERT_EQ(r.passes.size(), 1u);
        EXPECT_EQ(r.passes[0].expanded, 1u);
        EXPECT_LT(r.passes[0].generated, k_check_transitions);
        EXPECT_EQ(r.passes[0].generated, 0u);
    }
    // unstopped, the same pass sees every binding
    LiwOptions o;
    o.max_width = 0;
    o.width_zero = WidthZero::RootOnly;
    o.control.goal.kind = GoalSpec::Kind::Custom;
    o.control.goal.test = [](StateView) { return false; };
    const IwResult r = liw(*task, o);
    ASSERT_EQ(r.passes.size(), 1u);
    EXPECT_EQ(r.passes[0].generated, u64{41} * 41 * 41);
}

TEST(SeenStates, FindsStatesByContentAcrossGrowthAndWidths)
{
    sd::NodeStore tree(2, 64, 0, 0);
    sd::SeenStates seen;
    SplitMix64 rng(5);
    std::vector<std::vector<u64>> rows;
    for (u32 i = 0; i < 5000; ++i)
    {
        std::vector<u64> w(1 + rng.bounded(6), 0);
        for (u64& x : w)
            x = rng.next();
        w.back() |= 1;  // no trailing zero word: rows of different lengths differ
        w[0] = i;       // distinct
        const u32 n = static_cast<u32>(w.size());
        ASSERT_EQ(seen.find(tree, w.data(), n), sd::SeenStates::k_none);
        seen.insert(w.data(), n, tree.size());
        tree.push(w.data(), n, sd::k_no_node, sd::k_no_node, nullptr, 0, 0, false);
        rows.push_back(std::move(w));
    }
    EXPECT_EQ(seen.size(), rows.size());
    for (u32 i = 0; i < rows.size(); ++i)
    {
        ASSERT_EQ(seen.find(tree, rows[i].data(), static_cast<u32>(rows[i].size())), i);
        std::vector<u64> padded = rows[i];
        padded.resize(padded.size() + 3, 0);  // equal up to trailing zero words
        ASSERT_EQ(seen.find(tree, StateView{padded.data(), static_cast<u32>(padded.size()), nullptr, 0}), i);
    }
    std::vector<u64> absent = rows[7];
    absent[0] = 999999;
    EXPECT_EQ(seen.find(tree, absent.data(), static_cast<u32>(absent.size())), sd::SeenStates::k_none);

    // sparse rows are stored as atom lists: found by content without decoding, and not confused with a row of as many
    // atoms elsewhere
    const u32 first_sparse = tree.size();
    for (u32 i = 0; i < 2000; ++i)
    {
        std::vector<u64> w(64, 0);
        for (u32 a : {i, 2000 + (i * 7) % 1000, 3000 + static_cast<u32>(rng.bounded(1000))})
            w[a >> 6] |= u64{1} << (a & 63);
        if (seen.find(tree, w.data(), 64) != sd::SeenStates::k_none)
            continue;  // the random atom repeated an earlier row
        seen.insert(w.data(), 64, tree.size());
        tree.push(w.data(), 64, sd::k_no_node, sd::k_no_node, nullptr, 0, 0, false);
        ASSERT_TRUE(tree.compact(tree.size() - 1));
        rows.push_back(std::move(w));
    }
    for (u32 i = first_sparse; i < rows.size(); ++i)
    {
        ASSERT_EQ(seen.find(tree, rows[i].data(), 64), i);
        const u32 n = bits::trimmed_size(rows[i].data(), 64);  // the same state, trimmed
        ASSERT_EQ(seen.find(tree, rows[i].data(), n), i);
        std::vector<u64> moved = rows[i];  // its lowest atom moved to atom 4095, which no row holds
        for (u64& x : moved)
            if (x)
            {
                x &= x - 1;
                break;
            }
        moved[63] |= u64{1} << 63;
        ASSERT_EQ(seen.find(tree, moved.data(), 64), sd::SeenStates::k_none);
    }
}
