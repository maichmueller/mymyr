#pragma once
// The breadth-first engine of the IW family variants: one BrFS pass with a pluggable novelty pruner, the
// root rules, optional ordered (and randomized, truncated) layers, search coordination and state tracking, with
// the conventions of the IW pass (search/iw.cpp, run_pass): goal test on pop, blocked states before the novelty
// test, expanded = popped non-goal states, generated = every transition of an expanded state, generated_in_tree =
// admitted successors.
//
// A pruner decides novelty. Its interface (duck-typed):
//   bool init(const u64* w, u32 n, const std::function<bool()>& stop);
//                                                          marks the start state; false: it is pruned (the pass
//                                                          then ends at once). A long marking asks stop() (the
//                                                          deadline, the token, the memory budget) and gives up once
//                                                          it says so; the pass then ends with the stop's status
//   void begin(const u64* w, u32 n);                       once per expanded state, before its transitions
//   bool test(const u64* pw, u32 pn, const u64* cw, u32 cn, std::span<const u32> add, const Delta& d);
//                                                          novelty of parent -> child, marking what is new
//   u64 bytes() const;
// and optionally
//   bool quick_reject(std::span<const u32> add, const Delta& d);  true: certainly not novel (nothing is marked), so
//                                                          the successor need not be materialized
//   bool peek(const u64* pw, u32 pn, const u64* cw, u32 cn, std::span<const u32> add, const Delta& d);
//                                                          test() without marking (a beam with
//                                                          BeamNovelty::SurvivorsOnly needs it)
//   bool prechecks() const;                                whether quick_reject() rejects exactly the transitions
//                                                          whose added atoms are all marked() (and those adding none)
//   bool marked(u32 atom) const;                           every feature of the atom is marked; reads only, so the
//                                                          members of a beam's layer step call it concurrently while
//                                                          nothing marks
// `add` holds the atoms the transition adds (true in the child, false in the parent), each once, in effect order.
//
// Root rules: Normal (the novelty test applies at the root too); ArityZero (the
// width-0 pass: every successor of the start state other than itself enters, duplicates once per action as queue
// entries, and every successor below the root is pruned); Continuation (optimized IW(1) and abstracted IW: every
// distinct root successor enters; one that is not novel is goal-tested and counted as expanded but not expanded,
// unless keep_depth_one is set).
//
// Every state admitted to the tree is never novel again for the pruners of this family (all of its features are
// marked when it enters), so, as in the IW pass, no duplicate-detection table is needed: the "is new" test is
// implied. Width-0 duplicates are queue entries that point to the node of their first occurrence; popping a closed
// node is skipped.
//
// Beam (LayerOrdering::beam_width): candidates enter the tree and the next layer as they are generated; at the
// boundary the layer is ordered and cut, and generated_in_tree counts only the kept entries. With
// BeamNovelty::SurvivorsOnly the candidates are tested with peek() (nothing is marked, so a set of the candidates
// stands in for the "is new" test) and the kept ones are replayed in rank order through test(): one that adds
// nothing beyond the better ranked ones leaves the layer (a Continuation root successor stays, marked as not to be
// expanded unless keep_depth_one). Observers see the transitions as they are generated: a successor reported as
// Opened can be dropped by the beam or the replay and is then never expanded.

#include "beam_detail.hpp"
#include "iw_detail.hpp"
#include "iw1_actions.hpp"
#include "layer_order_detail.hpp"
#include "node_store.hpp"
#include "seen_states.hpp"
#include "tree_sink.hpp"

#include "mymyr/core/random.hpp"
#include "mymyr/search/control.hpp"
#include "mymyr/state/flat_store.hpp"
#include "mymyr/task/task.hpp"

#include <algorithm>
#include <array>
#include <concepts>
#include <cstring>
#include <functional>
#include <span>
#include <stdexcept>
#include <vector>

namespace mymyr::search::detail
{
inline constexpr u32 k_no_node = ~u32{0};

using SuccessorOrder = std::function<void(StateView, std::span<const Action>, std::vector<u32>&)>;

/// Records every distinct state a search creates, with first-achiever and
/// co-occurrence tracking. Indexed by fluent
/// slots; convert with the task's atom index before comparing across tasks or runs.
class StateTracker
{
public:
    StateTracker(const Task& task, bool first_achievers, bool co_occurrence)
        : m_store(std::max<u32>(task.words(), 1), 10), m_first(first_achievers), m_co(co_occurrence), m_derived(task.has_axioms())
    {
    }

    /// Records a created state; true if it is new.
    bool record(const u64* w, u32 n)
    {
        const auto [id, fresh] = m_store.insert(w, n);
        if (!fresh)
            return false;
        n = bits::trimmed_size(w, n);
        if (m_reached.size() < n)
            m_reached.resize(n, 0);
        bits::for_each(w, n,
                       [&](u64 a)
                       {
                           if (!bits::test(m_reached.data(), static_cast<u32>(m_reached.size()), a))
                           {
                               bits::set(m_reached.data(), a);
                               if (m_first)
                               {
                                   if (m_first_achiever.size() <= a)
                                       m_first_achiever.resize(a + 1, k_no_node);
                                   m_first_achiever[a] = id.v;
                               }
                           }
                           if (m_co)
                           {
                               std::vector<u64>& row = co_row(static_cast<u32>(a), n);
                               for (u32 i = 0; i < n; ++i)
                                   row[i] |= w[i];
                           }
                       });
        if (m_derived)
            m_pending.push_back(id.v);
        return true;
    }

    /// record(w, n) for a successor of a recorded state, where `add` holds the atoms true in w and false in that
    /// parent (each once). The same result, cheaper: the parent's atoms are reached already and their rows hold the
    /// parent's atoms, so a kept atom's row only gains the added atoms, and only an added atom can be newly reached
    /// or gain a whole row.
    bool record_successor(const u64* w, u32 n, std::span<const u32> add)
    {
        const auto [id, fresh] = m_store.insert(w, n);
        if (!fresh)
            return false;
        n = bits::trimmed_size(w, n);
        if (m_reached.size() < n)
            m_reached.resize(n, 0);
        for (u32 a : add)
            if (!bits::test(m_reached.data(), static_cast<u32>(m_reached.size()), a))
            {
                bits::set(m_reached.data(), a);
                if (m_first)
                {
                    if (m_first_achiever.size() <= a)
                        m_first_achiever.resize(a + 1, k_no_node);
                    m_first_achiever[a] = id.v;
                }
            }
        if (m_co && !add.empty())
        {
            for (u32 a : add)
            {
                std::vector<u64>& row = co_row(a, n);
                for (u32 i = 0; i < n; ++i)
                    row[i] |= w[i];
            }
            bits::for_each(w, n,
                           [&](u64 a)
                           {
                               std::vector<u64>& row = co_row(static_cast<u32>(a), n);
                               for (u32 x : add)
                                   bits::set(row.data(), x);
                           });
        }
        if (m_derived)
            m_pending.push_back(id.v);
        return true;
    }

    /// Evaluates the derived atoms of the states recorded since the last call (the axioms of every
    /// new state are evaluated). Must not run inside a successor enumeration of `succ`.
    void flush_derived(Successors& succ)
    {
        for (u32 id : m_pending)
        {
            succ.prepare(m_store[StateId{id}]);
            const mymyr::detail::Engine& e = succ.engine();
            const u32 dn = e.derived_words();
            if (m_reached_derived.size() < dn)
                m_reached_derived.resize(dn, 0);
            for (u32 i = 0; i < dn; ++i)
                m_reached_derived[i] |= e.derived()[i];
        }
        m_pending.clear();
    }
    [[nodiscard]] bool pending() const noexcept { return !m_pending.empty(); }

    [[nodiscard]] u32 num_states() const noexcept { return m_store.size(); }
    [[nodiscard]] const FlatStateStore& store() const noexcept { return m_store; }
    [[nodiscard]] std::span<const u64> reached() const noexcept { return m_reached; }
    [[nodiscard]] std::span<const u64> reached_derived() const noexcept { return m_reached_derived; }
    /// Per fluent slot: the id (in store()) of the first created state holding it, or k_no_node.
    [[nodiscard]] std::span<const u32> first_achievers() const noexcept { return m_first_achiever; }
    /// Per fluent slot: the union of the created states holding it.
    [[nodiscard]] const std::vector<std::vector<u64>>& co_occurrence() const noexcept { return m_rows; }
    [[nodiscard]] u64 bytes() const noexcept
    {
        return m_store.bytes() + m_reached.capacity() * 8 + m_first_achiever.capacity() * 4 +
               m_rows.capacity() * sizeof(std::vector<u64>) + m_row_bytes;
    }

private:
    /// The co-occurrence row of atom a, at least n words long.
    std::vector<u64>& co_row(u32 a, u32 n)
    {
        if (m_rows.size() <= a)
            m_rows.resize(a + 1);
        std::vector<u64>& row = m_rows[a];
        if (row.size() < n)
        {
            m_row_bytes -= row.capacity() * 8;
            row.resize(n, 0);
            m_row_bytes += row.capacity() * 8;
        }
        return row;
    }

    FlatStateStore m_store;
    bool m_first, m_co, m_derived;
    std::vector<u64> m_reached, m_reached_derived;
    std::vector<u32> m_first_achiever;
    std::vector<std::vector<u64>> m_rows;
    u64 m_row_bytes = 0;  // the capacities of m_rows' rows
    std::vector<u32> m_pending;
};

/// Everything the passes of one search share.
struct Env
{
    const Task& task;
    Successors& succ;
    const GoalTest& goal;
    const BlockedSet& blocked;
    const SearchControl& control;
    TreeRecord tree = TreeRecord::None;
    bool witness = false;
    bool canonical = true;
    const SuccessorOrder* successor_order = nullptr;  // null or empty: generation order
    bool incremental_first_applicability = false;
    bool precheck_add_effects = false;
    Clock::time_point deadline{};
    bool timed = false;
    SearchObserver* obs = nullptr;   // hot events (expand, generate, prune, transition, progress): a worker observer
    SearchObserver* root = nullptr;  // lifecycle events (pass, solution, end); null inside parallel workers
    SearchCoordination* coord = nullptr;
    StateTracker* tracker = nullptr;
    LayerOrderer* layers = nullptr;  // ordered layers; null: the queued BrFS
    BeamTeam* team = nullptr;        // the beam's layer step (threads > 1 or a relaxed beam; fast path only)
    u64 max_expanded_local = ~u64{0};  // the expansions of each pass of a ladder
    Budget budget;                     // the running pass's budget (pass_budget; novelty_ladder sets it per pass)
    u64 kept_tree_bytes = 0;           // the trees the passes so far recorded, which the result keeps

    Env(const Task& t, Successors& s, const GoalTest& g, const BlockedSet& b, const SearchControl& c)
        : task(t), succ(s), goal(g), blocked(b), control(c), obs(c.observer), root(c.observer), coord(c.coordination),
          budget(c.budget)
    {
        const double secs = c.budget.max_seconds;
        timed = secs < 1e15;
        if (timed)
            deadline = Clock::now() + std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(std::max(secs, 0.0)));
    }
    [[nodiscard]] bool out_of_time() const { return timed && Clock::now() >= deadline; }
    [[nodiscard]] bool cancelled() const { return control.cancel.requested() || (coord && coord->is_cancelled()); }
    /// The slow path materializes and reports every transition.
    [[nodiscard]] bool slow() const { return obs || tree == TreeRecord::Transitions || !blocked.empty() || tracker || (successor_order && *successor_order); }
};

enum class RootRule : u8
{
    Normal,
    ArityZero,
    Continuation,
};

struct PassConfig
{
    u32 arity = 0;                  // reported in the pass statistics
    RootRule root = RootRule::Normal;
    bool root_only = false;         // ArityZero: depth-1 states are goal-tested, not expanded (WidthZero::RootOnly)
    bool keep_depth_one = false;    // Continuation: non-novel root successors are expanded too
};

struct PassOut
{
    IwPassStatistics st;
    std::vector<Action> plan;
    std::optional<State> goal_state;
    u32 goal_node = k_no_node;
    u64 table_bytes = 0;
    u64 node_bytes = 0;
};

/// The pruner of the width-0 pass (and a placeholder type): never novel.
struct NullPruner
{
    bool init(const u64*, u32, const std::function<bool()>&) { return true; }
    void begin(const u64*, u32) {}
    bool test(const u64*, u32, const u64*, u32, std::span<const u32>, const Delta&) { return false; }
    bool peek(const u64*, u32, const u64*, u32, std::span<const u32>, const Delta&) { return false; }
    [[nodiscard]] u64 bytes() const { return 0; }
};

/// Runs process(schema, binding, delta) -> bool over the transitions of the prepared state `cv`: in generation order,
/// or, with a successor order hook, buffered and reordered by it (IwOptions::successor_order semantics). stop() -> bool
/// (the deadline, the token, the memory budget) is asked while bindings are buffered and sorted, by the IW(1) action
/// filter, and every k_check_transitions transitions the successor order buffers; once it answers true the expansion
/// ends (the pass reads the stop).
class Driver
{
public:
    template<bool Filtering = false, class Process, class Stop>
    void run(Env& env, StateView cv, Process&& process, Stop&& stop, Iw1Actions* actions = nullptr, StateView parent = {},
             bool root = true)
    {
        Successors& succ = env.succ;
        if (env.successor_order && *env.successor_order)
        {
            m_actions.clear();
            m_binding_bytes = 0;
            m_slots.clear();
            m_ranges.clear();
            m_nums.clear();
            const u32 NN = env.task.numeric_words();
            const bool whole = succ.generate_polled<true>(
                [&](u32 s, const ObjectId* b, const Delta& d) -> bool
                {
                    if ((m_actions.size() + 1) % k_check_transitions == 0 && stop())
                        return false;
                    m_actions.emplace_back(SchemaId{s}, std::vector<ObjectId>(b, b + succ.arity(s)));
                    m_binding_bytes += m_actions.back().binding.capacity() * sizeof(ObjectId);
                    m_ranges.push_back({static_cast<u32>(m_slots.size()), static_cast<u32>(d.add.size()), static_cast<u32>(d.del.size())});
                    m_slots.insert(m_slots.end(), d.add.begin(), d.add.end());
                    m_slots.insert(m_slots.end(), d.del.begin(), d.del.end());
                    if (NN)
                        m_nums.insert(m_nums.end(), d.num, d.num + NN);
                    return true;
                },
                stop, env.witness, env.canonical);
            if (!whole)
                return;
            m_order.clear();
            (*env.successor_order)(cv, m_actions, m_order);
            const u32 m = static_cast<u32>(m_actions.size());
            m_taken.assign(m, 0);
            m_perm.clear();
            for (u32 i : m_order)
                if (i < m && !m_taken[i])
                {
                    m_taken[i] = 1;
                    m_perm.push_back(i);
                }
            for (u32 i = 0; i < m; ++i)
                if (!m_taken[i])
                    m_perm.push_back(i);
            for (u32 i : m_perm)
            {
                if constexpr (Filtering)
                    if (actions && actions->contains(m_actions[i].schema.v, m_actions[i].binding.data()))
                        continue;
                const std::array<u32, 3>& r = m_ranges[i];
                const Delta d{{m_slots.data() + r[0], r[1]},
                              {m_slots.data() + r[0] + r[1], r[2]},
                              NN ? m_nums.data() + usize{i} * NN : nullptr,
                              NN};
                if (!process(m_actions[i].schema.v, static_cast<const ObjectId*>(m_actions[i].binding.data()), d))
                    return;
            }
            return;
        }
        if constexpr (Filtering)
            if (actions)
            {
                actions->run(parent, cv, root, env.witness, env.canonical, !env.blocked.empty(), process, stop);
                return;
            }
        succ.generate_polled<true>(process, stop, env.witness, env.canonical);
    }

    /// Bytes the successor order's buffer holds.
    [[nodiscard]] u64 bytes() const noexcept
    {
        return m_actions.capacity() * sizeof(Action) + m_binding_bytes + m_slots.capacity() * sizeof(SlotId) +
               m_nums.capacity() * sizeof(u64) + m_ranges.capacity() * sizeof(std::array<u32, 3>) +
               (m_order.capacity() + m_perm.capacity()) * sizeof(u32) +
               m_taken.capacity();
    }

private:
    std::vector<Action> m_actions;
    u64 m_binding_bytes = 0;  // the bindings of m_actions, each in an allocation of its own
    std::vector<SlotId> m_slots;
    std::vector<u64> m_nums;  // numeric tasks: the successors' numeric words
    std::vector<std::array<u32, 3>> m_ranges;
    std::vector<u32> m_order, m_perm;
    std::vector<u8> m_taken;
};

template<class P>
concept Peeking = requires(P& p, const u64* w, u32 n, std::span<const u32> add, const Delta& d) {
    { p.peek(w, n, w, n, add, d) } -> std::convertible_to<bool>;
};

template<class P>
concept QuickRejecting = requires(P& p, std::span<const u32> add, const Delta& d) {
    { p.quick_reject(add, d) } -> std::convertible_to<bool>;
};

template<class P>
concept AtomPrechecking = requires(const P& p, u32 atom) {
    { p.prechecks() } -> std::convertible_to<bool>;
    { p.marked(atom) } -> std::convertible_to<bool>;
};

/// One BrFS pass from `root` with `pruner`. Numeric tasks: states are distinct by their numeric values too; the pruner
/// sees the atoms only.
template<class Pruner, bool Filtering = false>
void novelty_pass(Env& env, StateView root, Pruner& pruner, const PassConfig& pc, PassOut& out)
{
    const auto t0 = Clock::now();
    const Task& task = env.task;
    const Budget& budget = env.budget;
    SearchObserver* const obs = env.obs;
    Successors& succ = env.succ;
    IwPassStatistics& st = out.st;
    st.width = pc.arity;
    const bool slow = env.slow();
    std::unique_ptr<Iw1Actions> actions;
    if constexpr (Filtering)
        if (env.incremental_first_applicability && pc.arity == 1)
            actions = std::make_unique<Iw1Actions>(succ);
    const bool ordered = env.layers && env.layers->ordered();
    const bool limit_layer = ordered && env.layers->limited();
    const bool beam = ordered && env.layers->beam();
    const bool survivors = ordered && env.layers->survivors_only();
    if (survivors && !Peeking<Pruner>)
        throw std::invalid_argument("mymyr: the survivors-only beam novelty needs a novelty pruner with a read-only test");

    std::optional<TreeSink> sink;
    if (env.tree != TreeRecord::None)
        sink.emplace(env.tree, task, pc.arity);
    const u32 NN = task.numeric_words();
    NodeStore tree = NodeStore::for_task(task, root.nw, NN);
    const u32 rn = bits::trimmed_size(root.w, root.nw);
    tree.push(root.w, rn, root.num, k_no_node, k_no_node, nullptr, 0, 0, false);
    // the state of n atom words and, on numeric tasks, the numeric words num
    auto state_of = [NN](const u64* w, u32 n, const u64* num) { return StateView{w, n, NN ? num : nullptr, NN}; };
    if (env.tracker)
    {
        env.tracker->record(root.w, rn);
        env.tracker->flush_derived(succ);
    }
    SeenStates seen;
    const mymyr::detail::DisposeOnExit drop(tree, seen);  // however the pass ends
    Driver driver;

    std::vector<u32> cur, next;
    std::vector<u32>* target = ordered ? &next : &cur;
    usize pos = 0;
    std::vector<u64> words, child, view_scratch;
    std::vector<u32> add;
    bool stop = false, status_set = false, truncated = false;

    // The beam's layer step on env.team (beam_detail.hpp, step_layer below): the members' expansions and the ranking
    // of a relaxed beam's candidates.
    BeamTeam* const team = slow ? nullptr : env.team;
    const bool relaxed = team && env.layers->relaxed();
    const u32 members = team ? team->size() : 0;
    std::vector<Expansion> exps;
    struct Ref
    {
        u32 member, cand, parent;
    };
    std::vector<LayerOrderer::Ranked> ranked;
    std::vector<Ref> refs;
    std::vector<u32> keys;

    // what the pass holds (Budget::max_bytes, the pass's memory_bytes): the pruner's tables (and the IW(1) action
    // filter); the nodes: the tree, the seen states, the layers and their ordering's buffers, and the state tracker;
    // the buffers of an expansion and of the layer step (the successor order's buffer, the members' candidates and
    // their ranking); and a recorded tree, with the dense rows and columns its export will allocate
    // (TreeSink::export_bytes)
    auto table_bytes = [&]() -> u64
    {
        u64 b = pruner.bytes();
        if constexpr (Filtering)
            b += actions ? actions->bytes() : 0;
        return b;
    };
    auto node_bytes = [&]() -> u64
    {
        u64 b = tree.bytes() + seen.bytes() + (cur.capacity() + next.capacity()) * sizeof(u32) +
                (env.layers ? env.layers->bytes() : 0) + (env.tracker ? env.tracker->bytes() : 0) + driver.bytes();
        if (team)
            b += team->bytes() + exps.capacity() * sizeof(Expansion) + ranked.capacity() * sizeof(LayerOrderer::Ranked) +
                 refs.capacity() * sizeof(Ref) + keys.capacity() * sizeof(u32);
        if (sink)
            b += sink->bytes() + sink->export_bytes(tree.size(), tree.stride()) + env.kept_tree_bytes;
        return b;
    };
    auto held = [&] { return table_bytes() + node_bytes(); };
    const bool limited_memory = budget.max_bytes != std::numeric_limits<u64>::max();
    // the stop of a generation (Driver::run); memory_stop: it stopped on the memory budget
    bool memory_stop = false;
    auto stopped = [&]() -> bool
    {
        if (env.out_of_time() || env.cancelled())
            return true;
        memory_stop = out_of_memory(budget, held);
        return memory_stop;
    };
    auto finish = [&](SearchStatus s)
    {
        st.status = s;
        status_set = true;
    };
    // marking the root can take seconds (LIW) and fill the pruner's tables; it gives up on the deadline, the token or
    // the memory budget, and the pass ends here then
    // false: the pass is FAILED (the ladder goes on)
    const bool root_enters =
        pruner.init(root.w, rn, [&] { return env.out_of_time() || env.cancelled() || out_of_memory(budget, held); });
    if (env.out_of_time())
        finish(SearchStatus::OutOfTime);
    else if (env.cancelled())
        finish(SearchStatus::Cancelled);
    else if (out_of_memory(budget, held))
        finish(SearchStatus::OutOfMemory);
    else if (root_enters)
        cur.push_back(0);
    const u64 interval = std::max<u64>(env.control.progress_interval, 1);
    u64 progress_next = interval;
    u32 g = 0;  // the layer being popped (coordination)

    auto action_of = [&](u32 s, const ObjectId* b) { return Action(SchemaId{s}, std::vector<ObjectId>(b, b + succ.arity(s))); };

    // SurvivorsOnly: the kept entries of `next` in rank order through the marking test (marking as it goes is the same as a
    // delta set committed at the end).
    std::vector<u64> rparent, rchild;
    std::vector<u32> radd;
    std::vector<SlotId> rslots;
    auto replay = [&]()
    {
        usize kept = 0;
        for (u32 e : next)
        {
            const u32 p = tree.parent(e);
            const u32 W = tree.stride();
            tree.copy_words(p, rparent);
            tree.copy_words(e, rchild);
            const u32 pn = bits::trimmed_size(rparent.data(), W), cn = bits::trimmed_size(rchild.data(), W);
            radd.clear();
            rslots.clear();
            for (u32 i = 0; i < W; ++i)
                for (u64 x = rchild[i] & ~rparent[i]; x; x &= x - 1)
                    radd.push_back(i * 64 + static_cast<u32>(bits::ctz64(x)));
            for (u32 a : radd)
                rslots.push_back(SlotId{a});
            const usize nadd = rslots.size();
            for (u32 i = 0; i < W; ++i)
                for (u64 x = rparent[i] & ~rchild[i]; x; x &= x - 1)
                    rslots.push_back(SlotId{i * 64 + static_cast<u32>(bits::ctz64(x))});
            const Delta d{{rslots.data(), nadd}, {rslots.data() + nadd, rslots.size() - nadd}};
            pruner.begin(rparent.data(), pn);
            const bool novel = !radd.empty() && pruner.test(rparent.data(), pn, rchild.data(), cn, radd, d);
            if (p == 0 && pc.root == RootRule::Continuation)
                tree.set_skip(e, !novel && !pc.keep_depth_one);
            else if (!novel)
            {
                --st.generated_in_tree;
                continue;
            }
            next[kept++] = e;
        }
        next.resize(kept);
    };
    // the novelty of a candidate: read-only with SurvivorsOnly
    auto novelty = [&](const u64* pw, u32 pn, const u64* w, u32 nn, std::span<const u32> a, const Delta& d) -> bool
    {
        if constexpr (Peeking<Pruner>)
            if (survivors)
                return pruner.peek(pw, pn, w, nn, a, d);
        return pruner.test(pw, pn, w, nn, a, d);
    };

    // The beam's layer step on env.team (beam_detail.hpp), as in the IW pass (iw.cpp): exact below the root layer of
    // passes without the width-0 rule, the members generating the successors and the pruner deciding on this thread
    // in the serial order; relaxed on every layer (the pruner's read-only test, on this thread).
    // a member's scratch, on cache lines of its own: the member writes it for every transition
    struct alignas(64) Scratch
    {
        std::vector<u64> words, next, covered, view;
        std::vector<u32> add, covered_atoms;
    };
    std::vector<Scratch> mscratch(members);
    // The members' add-effect precheck (below the root). A successor is not recorded when each atom it adds is
    // marked as the batch starts or was added by a successor this expansion recorded before: the table only grows,
    // and with all-tested novelty the merge marks every feature of a recorded successor's added atoms (or finds
    // them marked) before it reaches the next one, so the merge's quick_reject() would reject it.
    bool member_precheck = false;
    if constexpr (AtomPrechecking<Pruner>)
        member_precheck = pruner.prechecks();
    const bool member_marks = member_precheck && !survivors && !relaxed;
    u64 layer_transitions = 0;
    bool preselected = false;

    auto expand_one = [&](u32 t, usize i)
    {
        Expansion& x = exps[i];
        x = Expansion{};
        x.member = t;
        Candidates& cs = team->candidates(t);
        x.first = cs.size();
        const u32 e = cur[i];
        Successors& sc = team->succ(t);
        Scratch& scr = mscratch[t];
        std::vector<u64>& pw = scr.words;
        std::vector<u64>& nx = scr.next;
        std::vector<u32>& ad = scr.add;
        std::vector<u64>& covered = scr.covered;
        std::vector<u32>& covered_atoms = scr.covered_atoms;
        for (u32 a : covered_atoms)
            covered[a >> 6] = 0;
        covered_atoms.clear();
        tree.copy_row(e, pw);
        const u32 n = bits::trimmed_size(pw.data(), tree.stride());
        const StateView cv = state_of(pw.data(), n, pw.data() + tree.stride());
        bool prepared = false;
        if (env.goal.concurrent())
        {
            if (env.goal.needs_view())
            {
                sc.prepare(cv);
                prepared = true;
            }
            x.goal = env.goal.test(sc, cv, prepared) ? 1 : 0;
            if (x.goal)
                return;
        }
        if (tree.skip(e) || tree.depth(e) >= budget.max_depth)
            return;
        if (!prepared)
            sc.prepare(cv);
        x.expanded = 1;
        const bool width0 = pc.root == RootRule::ArityZero && e != 0;
        u32 transitions = 0;  // counted on this thread's stack: the members' Expansions share cache lines
        sc.generate<true>(
            [&](u32 s, const ObjectId* b, const Delta& d) -> bool
            {
                // the time, the token and the memory: the pop of this entry then stops the pass (each stays set once
                // set: the candidates only grow until then)
                if (team->check_due(t) && (env.out_of_time() || env.cancelled() || team->out_of_memory(t)))
                {
                    x.interrupted = 1;
                    return false;
                }
                const u32 seq = transitions++;
                if (width0)
                    return true;  // width 0 below the root: pruned
                ad.clear();
                for (SlotId a : d.add)
                    if (!bits::test(pw.data(), n, a.v) && std::find(ad.begin(), ad.end(), a.v) == ad.end())
                        ad.push_back(a.v);
                if constexpr (AtomPrechecking<Pruner>)
                    if (member_precheck && e != 0)
                    {
                        bool fresh = false;
                        for (u32 a : ad)
                            if (!((a >> 6) < covered.size() && ((covered[a >> 6] >> (a & 63)) & 1)) && !pruner.marked(a))
                            {
                                fresh = true;
                                break;
                            }
                        if (!fresh)
                            return true;
                        if (member_marks)
                            for (u32 a : ad)
                            {
                                if ((a >> 6) >= covered.size())
                                    covered.resize(std::max<usize>((a >> 6) + 1, covered.size() * 2), 0);
                                covered[a >> 6] |= u64{1} << (a & 63);
                                covered_atoms.push_back(a);
                            }
                    }
                const u32 nn = apply_delta(pw.data(), n, d, nx);
                cs.push(seq, s, b, sc.arity(s), ad, &d, nx.data(), nn, d.num, NN);
                return true;
            },
            env.witness, env.canonical);
        x.transitions = transitions;
        x.count = cs.size() - x.first;
        if (relaxed)
            for (u32 j = x.first; j < cs.size(); ++j)
                cs.set_value(j, env.layers->key(sc, state_of(cs.words(j), cs.nwords(j), cs.num(j, NN))));
    };
    // the pop of cur[i] on this thread (as the serial loop); false stops the pass; expanded: its successors follow
    auto pop_one = [&](usize i, bool& expanded) -> bool
    {
        expanded = false;
        const Expansion& x = exps[i];
        const u32 e = cur[i];
        if (env.out_of_time())
        {
            finish(SearchStatus::OutOfTime);
            return false;
        }
        if (env.cancelled())
        {
            finish(SearchStatus::Cancelled);
            return false;
        }
        if (out_of_memory(budget, held))
        {
            finish(SearchStatus::OutOfMemory);
            return false;
        }
        if (tree.closed(e))
            return true;
        tree.close(e);
        const u32 depth = tree.depth(e);
        if (depth > g)
            g = depth;  // no coordination with ordered layers (apply_layers)
        const u32 W = tree.stride();
        tree.copy_row(e, words);
        const u32 n = bits::trimmed_size(words.data(), W);
        const StateView cv = state_of(words.data(), n, words.data() + W);
        bool is_goal;
        if (env.goal.concurrent())
            is_goal = x.goal != 0;
        else
        {
            bool prepared = false;
            if (env.goal.needs_view())
            {
                succ.prepare(cv);
                prepared = true;
            }
            is_goal = env.goal.test(succ, cv, prepared);
        }
        if (sink)
            sink->goal(e, is_goal);
        if (is_goal)
        {
            finish(SearchStatus::Solved);
            out.plan = tree.plan(e);
            out.goal_state = State(cv);
            out.goal_node = e;
            return false;
        }
        if (st.expanded >= budget.max_expanded)
        {
            finish(SearchStatus::OutOfStates);
            return false;
        }
        ++st.expanded;
        if (!x.expanded)
        {
            ++st.skipped;
            if (sink)
                sink->expanded(e, true);
            return true;
        }
        if (sink)
            sink->expanded(e, false);
        pruner.begin(words.data(), n);
        expanded = true;
        return true;
    };
    auto admit_at = [&](u32 parent, u32 s, const ObjectId* b, StateView c, bool skip) -> bool
    {
        if (tree.size() >= budget.max_states)  // the root alone fills the tree
        {
            finish(SearchStatus::OutOfStates);
            stop = true;
            return false;
        }
        tree.push(c.w, c.nw, c.num, parent, s, b, succ.arity(s), tree.depth(parent) + 1, skip);
        ++st.generated_in_tree;
        target->push_back(tree.size() - 1);
        if (tree.size() >= budget.max_states)
        {
            finish(SearchStatus::OutOfStates);
            stop = true;
            return false;
        }
        return true;
    };
    // exact: the serial step over the transitions of cur[i] (words: its state; begin() ran)
    auto merge_exact = [&](usize i) -> bool
    {
        const Expansion& x = exps[i];
        const u32 e = cur[i];
        const u32 W = static_cast<u32>(words.size()) - NN;  // the stride at the copy (admissions may widen it)
        const u32 n = bits::trimmed_size(words.data(), W);
        const StateView cv = state_of(words.data(), n, words.data() + W);
        const Candidates& cs = team->candidates(x.member);
        for (u32 j = x.first; j < x.first + x.count; ++j)
        {
            const std::span<const u32> a = cs.add(j);
            const Delta d = cs.delta(j, NN);
            if constexpr (QuickRejecting<Pruner>)
                if (pruner.quick_reject(a, d))
                    continue;
            const u64* w = cs.words(j);
            const u32 nn = cs.nwords(j);
            const StateView c = state_of(w, nn, cs.num(j, NN));
            if (a.empty() && c == cv)
                continue;  // self loop
            if (!novelty(words.data(), n, w, nn, a, d))
                continue;
            if (survivors)
            {
                if (seen.find(tree, c) != k_no_node)
                    continue;
                seen.insert(c, tree.size());
            }
            if (!admit_at(e, cs.schema(j), cs.binding(j), c, false))
            {
                st.generated += cs.seq(j) + 1;
                return false;
            }
        }
        st.generated += x.transitions;
        return true;
    };
    // relaxed: the candidates of cur[i] (the pruner's read-only test) join the layer's ranking
    auto collect_relaxed = [&](usize i)
    {
        const Expansion& x = exps[i];
        const u32 e = cur[i];
        const u32 W = static_cast<u32>(words.size()) - NN;
        const u32 n = bits::trimmed_size(words.data(), W);
        const StateView cv = state_of(words.data(), n, words.data() + W);
        const RootRule rule = e == 0 ? pc.root : RootRule::Normal;
        const Candidates& cs = team->candidates(x.member);
        for (u32 j = x.first; j < x.first + x.count; ++j)
        {
            const std::span<const u32> a = cs.add(j);
            const Delta d = cs.delta(j, NN);
            if constexpr (QuickRejecting<Pruner>)
                if (rule == RootRule::Normal && pruner.quick_reject(a, d))
                    continue;
            const u64* w = cs.words(j);
            const u32 nn = cs.nwords(j);
            if (a.empty() && state_of(w, nn, cs.num(j, NN)) == cv)
                continue;  // self loop
            u8 flag = 0;
            if (rule == RootRule::Continuation)
                flag = novelty(words.data(), n, w, nn, a, d) ? 1 : 0;
            else if (rule == RootRule::Normal && !novelty(words.data(), n, w, nn, a, d))
                continue;
            ranked.push_back({cs.value(j), 0, layer_transitions + cs.seq(j), static_cast<u32>(refs.size())});
            refs.push_back({x.member, j, e});
            if (flag)
                ranked.back().entry |= 0x80000000u;
        }
        layer_transitions += x.transitions;
        st.generated += x.transitions;
    };
    auto select_relaxed = [&]() -> bool
    {
        const SplitMix64 ties = env.layers->draw_ties(layer_transitions);
        if (env.layers->random_ties())
            for (LayerOrderer::Ranked& r : ranked)
                r.tie = ties.output_at(r.pos);
        relaxed_rank(ranked, layer_transitions, members, env.layers->beam_chunk(), env.layers->beam_width());
        bool go = true;
        for (const LayerOrderer::Ranked& r : ranked)
        {
            if (next.size() >= env.layers->beam_width())
                break;
            const bool novel = (r.entry & 0x80000000u) != 0;
            const Ref& f = refs[r.entry & 0x7fffffffu];
            const Candidates& cs = team->candidates(f.member);
            const StateView c = state_of(cs.words(f.cand), cs.nwords(f.cand), cs.num(f.cand, NN));
            if (seen.find(tree, c) != k_no_node)
                continue;
            seen.insert(c, tree.size());
            bool skip = false;
            if (f.parent == 0 && pc.root == RootRule::Continuation)
                skip = !novel && !pc.keep_depth_one;
            else if (f.parent == 0 && pc.root == RootRule::ArityZero)
                skip = pc.root_only;
            if (!admit_at(f.parent, cs.schema(f.cand), cs.binding(f.cand), c, skip))
            {
                go = false;
                break;
            }
        }
        ranked.clear();
        refs.clear();
        layer_transitions = 0;
        preselected = true;
        return go;
    };
    auto step_layer = [&]() -> bool
    {
        const usize L = cur.size();
        exps.resize(L);
        const usize B = relaxed ? L : std::max<usize>(64, usize{16} * members);
        for (usize a = 0; a < L; a += B)
        {
            const usize bend = std::min(L, a + B);
            team->budget(limited_memory ? held() - team->bytes() : 0, budget.max_bytes);
            team->for_each(bend - a, 1, [&](u32 t, usize i) { expand_one(t, a + i); });
            for (usize i = a; i < bend; ++i)
            {
                bool expanded = false;
                if (!pop_one(i, expanded))
                    return false;
                if (!expanded)
                    continue;
                if (relaxed)
                    collect_relaxed(i);
                else if (!merge_exact(i))
                    return false;
            }
        }
        return !relaxed || select_relaxed();
    };

    bool layer_start = ordered && root_enters;
    bool root_layer = true;
    while (!stop)
    {
        if (pos == cur.size())
        {
            if (!ordered || next.empty())
                break;
            const std::vector<u32> candidates = sink ? next : std::vector<u32>{};
            if (preselected)
                preselected = false;
            else if (team && env.layers->scored())
            {
                keys.resize(next.size());
                team->for_each(next.size(), 64,
                               [&](u32 t, usize i)
                               { keys[i] = env.layers->key(team->succ(t), tree.view(next[i], mscratch[t].view)); });
                st.generated_in_tree -= env.layers->select_keyed(next, keys);
            }
            else
                st.generated_in_tree -= env.layers->select(next, succ, [&](u32 e) { return tree.view(e, view_scratch); });
            if (survivors && pc.root != RootRule::ArityZero)
            {
                replay();
            }
            if (sink)
                sink->selected(candidates, next);
            if (next.empty())
                break;
            cur.swap(next);
            next.clear();
            pos = 0;
            truncated = false;
            layer_start = true;
            root_layer = false;
        }
        if (layer_start)
        {
            layer_start = false;
            if (team && (relaxed || (pc.root != RootRule::ArityZero && !root_layer)))
            {
                const bool go = step_layer();
                pos = cur.size();
                if (!go)
                    break;
                continue;
            }
        }
        const u32 id = cur[pos++];
        if (env.out_of_time())
        {
            finish(SearchStatus::OutOfTime);
            break;
        }
        if (env.cancelled())
        {
            finish(SearchStatus::Cancelled);
            break;
        }
        if (out_of_memory(budget, held))
        {
            finish(SearchStatus::OutOfMemory);
            break;
        }
        if (tree.closed(id))
            continue;
        tree.close(id);
        const u32 depth = tree.depth(id);
        if (depth > g)
        {
            if (env.coord)
            {
                env.coord->publish_completed_depth(g);
                if (env.coord->is_incumbent_certified(env.coord->get_incumbent_length()))
                {
                    finish(SearchStatus::Cancelled);
                    break;
                }
            }
            g = depth;
        }
        const u32 W = tree.stride();
        tree.copy_row(id, words);  // a working copy, padded to the stride
        const u32 n = bits::trimmed_size(words.data(), W);
        const u64* cw = words.data();
        const StateView cv = state_of(cw, n, cw + W);
        bool prepared = false;
        if (env.goal.needs_view())
        {
            succ.prepare(cv);
            prepared = true;
        }
        const bool is_goal = env.goal.test(succ, cv, prepared);
        if (sink)
            sink->goal(id, is_goal);
        if (is_goal)
        {
            finish(SearchStatus::Solved);
            out.plan = tree.plan(id);
            out.goal_state = State(cv);
            out.goal_node = id;
            break;
        }
        if (st.expanded >= budget.max_expanded)
        {
            finish(SearchStatus::OutOfStates);
            break;
        }
        ++st.expanded;
        if (env.coord)
            env.coord->add_expansions(1);
        if (obs)
        {
            obs->on_expand(id, cv);
            if (st.expanded >= progress_next)
            {
                progress_next += interval;
                if (!obs->on_progress(st.stats()))
                {
                    finish(SearchStatus::Cancelled);
                    break;
                }
            }
        }
        if (tree.skip(id) || depth >= budget.max_depth)
        {
            ++st.skipped;
            if (sink)
                sink->expanded(id, true);
            continue;
        }
        if (!prepared)
            succ.prepare(cv);
        if (sink)
            sink->expanded(id, false);
        pruner.begin(cw, n);
        const u32 cdepth = depth + 1;
        const bool at_root = id == 0;
        const RootRule rule = at_root ? pc.root : (pc.root == RootRule::ArityZero ? RootRule::ArityZero : RootRule::Normal);

        // admits a successor (a new node, or a width-0 duplicate entry); false stops the enumeration
        auto admit_node = [&](u32 s, const ObjectId* b, StateView c, bool skip) -> bool
        {
            if (tree.size() >= budget.max_states)  // the root alone fills the tree
            {
                finish(SearchStatus::OutOfStates);
                stop = true;
                return false;
            }
            const u32 nid = tree.size();
            tree.push(c.w, c.nw, c.num, id, s, b, succ.arity(s), cdepth, skip);
            ++st.generated_in_tree;
            target->push_back(nid);
            if (tree.size() >= budget.max_states)
            {
                finish(SearchStatus::OutOfStates);
                stop = true;
                return false;
            }
            if (limit_layer && next.size() >= env.layers->limit())
            {
                truncated = true;
                return false;
            }
            return true;
        };
        auto reject = [&](u32 s, const ObjectId* b, StateView c,
                          TransitionOutcome outcome = TransitionOutcome::Pruned) -> bool
        {
            if (sink)
                sink->transition(id, s, b, succ.arity(s), c, k_no_node, outcome);
            if (obs)
            {
                const Action a = action_of(s, b);
                obs->on_generate(id, a, ~u64{0}, c, false);
                obs->on_prune(id, a, c);
                obs->on_transition(id, a, ~u64{0}, c, outcome);
            }
            return true;
        };
        // on_generate + on_transition of a successor that enters the tree (Opened) or is a width-0 duplicate entry
        auto report = [&](u32 s, const ObjectId* b, StateView c, u32 child_id, TransitionOutcome outcome)
        {
            const bool admitted = child_id < tree.size() || tree.size() < budget.max_states;
            if (!admitted)
            {
                reject(s, b, c);
                return;
            }
            if (sink)
            {
                if (outcome == TransitionOutcome::Duplicate)
                    sink->flag(child_id, TreeNodeFlag::DuplicateEntry);
                sink->transition(id, s, b, succ.arity(s), c, child_id, outcome);
            }
            if (obs)
            {
                const Action a = action_of(s, b);
                obs->on_generate(id, a, child_id, c, true);
                obs->on_transition(id, a, child_id, c, outcome);
            }
        };
        auto process = [&](u32 s, const ObjectId* b, const Delta& d) -> bool
        {
            ++st.generated;
            if (rule == RootRule::ArityZero && !at_root && !slow)
                return true;  // width 0 below the root: pruned, nothing to report
            add.clear();
            for (SlotId x : d.add)
                if (!bits::test(cw, n, x.v) && std::find(add.begin(), add.end(), x.v) == add.end())
                    add.push_back(x.v);
            if constexpr (QuickRejecting<Pruner>)
                if ((!slow || (Filtering && env.precheck_add_effects)) && rule == RootRule::Normal && pruner.quick_reject(add, d))
                {
                    if constexpr (Filtering)
                        if (actions)
                            actions->tested(s, b);
                    return true;
                }
            const u32 nn = apply_delta(cw, n, d, child);
            const u64* w = child.data();
            const StateView c = state_of(w, nn, d.num);
            if (env.tracker)
                env.tracker->record_successor(w, nn, add);  // the parent (expanded) is recorded
            if (!env.blocked.empty() && env.blocked.contains(c))
            {
                ++st.blocked;  // checked first: a blocked state marks nothing
                return reject(s, b, c, TransitionOutcome::Blocked);
            }
            if constexpr (Filtering)
                if (actions)
                    actions->tested(s, b);
            if (add.empty() && c == cv)
                return reject(s, b, c, TransitionOutcome::SelfLoop);
            if (rule == RootRule::ArityZero && !at_root)
                return reject(s, b, c);
            if (rule == RootRule::ArityZero)
            {
                const u32 dup = seen.find(tree, c);
                if (dup != k_no_node && survivors)
                    return reject(s, b, c, TransitionOutcome::Duplicate);  // the arity-zero beam selection: not new
                if (dup != k_no_node)
                {
                    // it is admitted again (a queue entry) and skipped when popped: it is closed by then
                    ++st.generated_in_tree;
                    report(s, b, c, dup, TransitionOutcome::Duplicate);
                    target->push_back(dup);
                    if (limit_layer && next.size() >= env.layers->limit())
                    {
                        truncated = true;
                        return false;
                    }
                    return true;
                }
                seen.insert(c, tree.size());
                report(s, b, c, tree.size(), TransitionOutcome::Opened);
                return admit_node(s, b, c, pc.root_only);
            }
            if (rule == RootRule::Continuation)
            {
                if (seen.find(tree, c) != k_no_node)
                    return reject(s, b, c, TransitionOutcome::Duplicate);  // not new
                const bool novel = novelty(cw, n, w, nn, add, d);
                seen.insert(c, tree.size());
                report(s, b, c, tree.size(), TransitionOutcome::Opened);
                return admit_node(s, b, c, !novel && !pc.keep_depth_one);
            }
            if (!novelty(cw, n, w, nn, add, d))
                return reject(s, b, c);
            if (survivors)
            {
                if (seen.find(tree, c) != k_no_node)
                    return reject(s, b, c, TransitionOutcome::Duplicate);  // a candidate before
                seen.insert(c, tree.size());
            }
            report(s, b, c, tree.size(), TransitionOutcome::Opened);
            return admit_node(s, b, c, false);
        };
        // inside the expansion: the time and the token every k_check_transitions transitions (process counts each in
        // st.generated)
        auto emit = [&](u32 s, const ObjectId* b, const Delta& d) -> bool
        {
            if (!process(s, b, d))
                return false;
            if (st.generated % k_check_transitions != 0) [[likely]]
                return true;
            if (!env.out_of_time() && !env.cancelled() && !out_of_memory(budget, held))
                return true;
            finish(env.out_of_time() ? SearchStatus::OutOfTime : env.cancelled() ? SearchStatus::Cancelled : SearchStatus::OutOfMemory);
            stop = true;
            return false;
        };
        if constexpr (Filtering)
        {
            const StateView parent = actions && !at_root ? tree.view(tree.parent(id), view_scratch) : StateView{};
            if (!(rule == RootRule::ArityZero && !at_root && (env.incremental_first_applicability || env.precheck_add_effects)))
                driver.run<true>(env, cv, emit, stopped, actions.get(), parent, at_root);
        }
        else
            driver.run(env, cv, emit, stopped);
        // a generation the deadline, the token or the memory budget stopped outside emit (bindings buffered or sorted,
        // the IW(1) action filter, the successor order's buffer)
        if (!stop && (env.out_of_time() || env.cancelled() || memory_stop))
        {
            finish(env.out_of_time() ? SearchStatus::OutOfTime : env.cancelled() ? SearchStatus::Cancelled : SearchStatus::OutOfMemory);
            stop = true;
        }
        if (env.tracker && env.tracker->pending())
            env.tracker->flush_derived(succ);
        if (truncated)
            pos = cur.size();  // the rest of the layer is dropped once the next one is full
    }
    if (!status_set)
    {
        st.status = SearchStatus::Exhausted;
        if (env.coord)
            env.coord->invalidate_lower_bound();
    }
    if (beam)
        st.generated_in_tree -= next.size();  // candidates of a next layer that was never selected
    out.table_bytes = table_bytes();
    out.node_bytes = node_bytes();
    if (sink)
    {
        if (beam)
            sink->selected(next, {});
        tree.release(*sink);
        st.tree = sink->finish(succ, env.goal);
        out.node_bytes = std::max(out.node_bytes, tree_bytes(*st.tree) + env.kept_tree_bytes);
    }
    st.seconds = std::chrono::duration<double>(Clock::now() - t0).count();
}

/// An IW-style ladder over passes: run_pass(k, PassOut&) for k = first..top (after an optional placeholder entry
/// for arity 0). Fills status, plan, goal_state, passes, total, effective_width, message and peaks (as run_ladder).
template<class RunPass>
IwResult novelty_ladder(Env& env, StateView root, u32 first, u32 top, bool placeholder, RunPass&& run_pass)
{
    IwResult r;
    auto push = [&](const IwPassStatistics& p)
    {
        r.passes.push_back(p);
        add_pass(r.stats, p);
        if (p.tree)
            env.kept_tree_bytes += tree_bytes(*p.tree);
        if (env.root)
            env.root->on_pass(p.width, p.stats());
    };
    if (placeholder)
    {
        IwPassStatistics p;
        p.width = 0;
        p.placeholder = true;
        push(p);
    }
    if (env.goal.statically_false())
    {
        IwPassStatistics p;
        p.width = first;
        p.status = SearchStatus::Unsolvable;
        p.tree = record_root(env.tree, env.task, root, first, env.succ, env.goal);
        push(p);
        r.status = SearchStatus::Unsolvable;
        return r;
    }
    for (u32 k = first; k <= top; ++k)
    {
        if (env.out_of_time())
        {
            r.status = SearchStatus::OutOfTime;
            return r;
        }
        if (env.cancelled())
        {
            r.status = SearchStatus::Cancelled;
            return r;
        }
        PassOut po;
        env.budget = pass_budget(env.control.budget, env.max_expanded_local, r.stats.expanded, r.stats.states);
        if (r.stats.states > 0 && (env.budget.max_states == 0 || env.budget.max_expanded == 0))
        {
            // the earlier passes used up the budget: a pass would only store its root again
            r.status = SearchStatus::OutOfStates;
            return r;
        }
        try
        {
            run_pass(k, po);
        }
        catch (const std::length_error& e)
        {
            r.status = SearchStatus::Failed;
            r.message = e.what();
            return r;
        }
        r.stats.memory_bytes = std::max(r.stats.memory_bytes, po.table_bytes + po.node_bytes);
        push(po.st);
        if (po.st.status == SearchStatus::Solved)
        {
            r.status = SearchStatus::Solved;
            r.plan = std::move(po.plan);
            r.goal_state = std::move(po.goal_state);
            r.effective_width = k;
            return r;
        }
        if (po.st.status != SearchStatus::Exhausted)
        {
            r.status = po.st.status;
            return r;
        }
    }
    r.status = SearchStatus::Exhausted;
    return r;
}

/// Plan cost, slot count and the solution/end events of a finished search.
inline void finish_result(Env& env, const State& root, IwResult& r)
{
    if (r.status == SearchStatus::Solved)
    {
        const PlanCost pc(env.task);
        r.cost = pc.apply(env.succ, root, r.plan);
    }
    normalize_trees(r.passes, env.task.words());
    r.fluent_slots = env.task.atoms().fluent_slots();
    if (env.root)
    {
        if (r.status == SearchStatus::Solved)
            env.root->on_solution(r.plan, r.cost);
        env.root->on_end(r.status, r.stats);
    }
}

/// The plain IW(k) pruner (novelty/novelty_table.hpp), for ladders that run on this engine (rollouts, certifier).
class ClassicPruner
{
public:
    ClassicPruner(const Task& task, u32 k, const novelty::TableOptions& options)
        : m_task(task), m_table(k, std::max<u32>(task.atoms().max_fluent_slots(), 1), options)
    {
        m_table.reserve(std::max<u32>(task.atoms().fluent_slots(), 1));
    }
    /// Marks the start state's tuples; it gives up when `stop` says so, and the pass then ends.
    bool init(const u64* w, u32 n, const std::function<bool()>& stop)
    {
        reserve_words(n);
        m_table.mark_state(w, n, stop);
        return true;  // as search::iw(): the start state always enters
    }
    void begin(const u64*, u32) {}
    bool quick_reject(std::span<const u32> add, const Delta&)
    {
        if (add.empty())
            return true;
        if (m_table.arity() != 1)
            return false;
        reserve(add);
        return !m_table.any_new1(add);
    }
    [[nodiscard]] bool prechecks() const { return m_table.arity() == 1; }
    [[nodiscard]] bool marked(u32 atom) const { return atom < m_table.capacity() && !m_table.any_new1({&atom, 1}); }
    bool test(const u64* pw, u32 pn, const u64* cw, u32 cn, std::span<const u32> add, const Delta&)
    {
        if (add.empty())
            return false;
        reserve(add);
        return m_table.test<true>(pw, pn, cw, cn, add);
    }
    bool peek(const u64* pw, u32 pn, const u64* cw, u32 cn, std::span<const u32> add, const Delta&)
    {
        if (add.empty())
            return false;
        reserve(add);
        return m_table.test<false>(pw, pn, cw, cn, add);
    }
    [[nodiscard]] u64 bytes() const { return m_table.bytes(); }

private:
    void reserve(std::span<const u32> add)
    {
        u32 mx = 0;
        for (u32 a : add)
            mx = std::max(mx, a);
        if (mx >= m_table.capacity()) [[unlikely]]
            m_table.reserve(std::max<u32>(m_task.atoms().fluent_slots(), mx + 1));
    }
    void reserve_words(u32 n)
    {
        if (n * 64 > m_table.capacity())
            m_table.reserve(std::max<u32>(m_task.atoms().fluent_slots(), n * 64));
    }

    const Task& m_task;
    novelty::NoveltyTable m_table;
};

/// The classic IW ladder on this engine: arity 0 (or the optimized IW(1) placeholder), then IW(1..max_width).
/// Equal to search::iw() pass for pass (tests/cpp/search/test_iw_variants.cpp); additionally supports ordered
/// layers, coordination and state tracking.
inline IwResult classic_ladder(Env& env, StateView root, u32 max_width, bool optimize_iw1, WidthZero width_zero, const novelty::TableOptions& tables)
{
    if (max_width > novelty::k_max_arity)
    {
        IwResult r;
        r.status = SearchStatus::Failed;
        r.message = "IW arity " + std::to_string(max_width) + " exceeds the maximum " + std::to_string(novelty::k_max_arity);
        return r;
    }
    const bool optimize = optimize_iw1 && max_width == 1;
    return novelty_ladder(env, root, optimize ? 1 : 0, max_width, optimize,
                          [&](u32 k, PassOut& po)
                          {
                              if (k == 0)
                              {
                                  NullPruner p;
                                  novelty_pass(env, root, p,
                                               PassConfig{.arity = 0, .root = RootRule::ArityZero, .root_only = width_zero == WidthZero::RootOnly},
                                               po);
                                  return;
                              }
                              ClassicPruner p(env.task, k, tables);
                              novelty_pass(env, root, p,
                                           PassConfig{.arity = k, .root = optimize && k == 1 ? RootRule::Continuation : RootRule::Normal}, po);
                          });
}
}  // namespace mymyr::search::detail
