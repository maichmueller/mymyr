// Breadth-first search. The single-threaded loop runs over a flat, chunked or compact store; the multi-threaded one
// is a layer-synchronous search with a choice of successor id scheme (dedup "cas", deterministic "det" or per-thread
// "ranges" ids).

#include "mymyr/search/brfs.hpp"

#include "beam_detail.hpp"
#include "iw_detail.hpp"
#include "layer_order_detail.hpp"

#include "../core/background_free.hpp"

#include "mymyr/core/team.hpp"
#include "mymyr/search/goal.hpp"
#include "mymyr/state/chunked_store.hpp"
#include "mymyr/state/compact_store.hpp"
#include "mymyr/state/concurrent_store.hpp"
#include "mymyr/state/flat_store.hpp"
#include "mymyr/successor/successors.hpp"
#include "mymyr/task/task.hpp"
#include "mymyr/task/workspace.hpp"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <functional>
#include <memory>
#include <numeric>
#include <optional>
#include <span>
#include <stdexcept>
#include <thread>
#include <type_traits>

namespace mymyr
{
u64 brfs_fingerprint_term(u64 id, u64 canonical_state_hash)
{
    return hash::mix64(id * 0x9E3779B97F4A7C15ULL ^ canonical_state_hash);
}

namespace
{
using Clock = std::chrono::steady_clock;

/// BrfsOptions::goal other than the task's goal, in a state `succ` was prepared on.
[[gnu::noinline]] bool other_goal(const search::GoalSpec& g, Successors& succ, StateView s)
{
    if (g.kind == search::GoalSpec::Kind::Custom)
        return g.test(s);
    for (const search::GoalSpec::AtomGoal& a : g.goals)
        if (search::holds(a, succ, s))
            return true;
    return false;
}

/// Goal test of a state `succ` was prepared on: the task's goal, or BrfsOptions::goal.
inline bool is_goal(const search::GoalSpec& g, Successors& succ, StateView s)
{
    if (g.kind == search::GoalSpec::Kind::Task) [[likely]]
        return succ.goal_holds();
    return other_goal(g, succ, s);
}
double seconds_since(Clock::time_point t0) { return std::chrono::duration<double>(Clock::now() - t0).count(); }

/// Per-layer counts (BrfsOptions::layer_stats) and the observer's on_pass: open() at the start of a layer, close() at
/// its end.
struct LayerLog
{
    std::vector<std::array<u64, 3>>* out = nullptr;
    search::SearchObserver* obs = nullptr;
    u64 e0 = 0, g0 = 0, end = 0;
    u32 depth = 0;
    Clock::time_point t0{};
    bool open_ = false;

    void open(u64 expanded, u64 generated, u64 stored)
    {
        e0 = expanded;
        g0 = generated;
        end = stored;
        open_ = true;
        if (obs)
            t0 = Clock::now();
    }
    void close(u64 expanded, u64 generated, u64 stored)
    {
        if (!open_)
            return;
        if (out)
            out->push_back({expanded - e0, generated - g0, stored - end});
        if (obs)
            obs->on_pass(depth, {.expanded = expanded - e0, .generated = generated - g0, .states = stored - end,
                                 .seconds = seconds_since(t0)});
        ++depth;
        open_ = false;
    }
};

/// No goal state expanded yet.
constexpr u32 k_no_goal = ~u32{0};

/// The stop conditions of BrfsOptions (max_seconds, cancel, max_bytes, on_progress) and the lifecycle events of the
/// observer, for a single-threaded search and the calling thread of the multi-threaded one.
class Control
{
public:
    /// Points the memory check at a search's memory while the search runs (hold()).
    class Holding
    {
    public:
        Holding(Control& c, std::function<u64()> held) : m_c(c) { m_c.m_held = std::move(held); }
        ~Holding() { m_c.m_held = nullptr; }
        Holding(const Holding&) = delete;
        Holding& operator=(const Holding&) = delete;

    private:
        Control& m_c;
    };

    Control(const Task& task, const BrfsOptions& o, search::SearchObserver* obs)
        : m_o(o), m_obs(obs), m_timed(o.max_seconds < std::numeric_limits<double>::infinity()),
          m_next_progress(std::max<u64>(1, o.progress_interval)), m_blocked(o.blocked_states),
          m_start(o.start ? *o.start : task.initial_state())
    {
        if (o.start && o.start->numeric_words() != task.numeric_words())
            throw std::invalid_argument("mymyr brfs: the start state has no numeric values of this task");
        for (const State& b : o.blocked_states)
            if (b.numeric_words() != task.numeric_words())
                throw std::invalid_argument("mymyr brfs: a blocked state has no numeric values of this task");
        if (m_timed)
            m_deadline = m_t0 + std::chrono::duration_cast<Clock::duration>(
                                    std::chrono::duration<double>(std::max(0.0, o.max_seconds)));
    }

    [[nodiscard]] search::SearchObserver* observer() const { return m_obs; }
    /// The search's start state (BrfsOptions::start, else the task's initial state).
    [[nodiscard]] const State& start_state() const { return m_start; }
    /// Whether a successor is a blocked state (compared by content). Read-only: safe from every thread.
    [[nodiscard]] bool blocked(const u64* w, u32 n, const u64* num, u32 nn) const
    {
        return !m_blocked.empty() && m_blocked.contains(StateView{w, n, num, nn});
    }
    [[nodiscard]] Clock::time_point deadline() const { return m_deadline; }
    [[nodiscard]] bool timed() const { return m_timed; }
    /// max_bytes measures `held` (the bytes the search holds: what it reports as memory_bytes) until the returned
    /// scope ends.
    [[nodiscard]] Holding hold(std::function<u64()> held) { return Holding(*this, std::move(held)); }

    void start(StateView initial) const
    {
        if (m_obs)
            m_obs->on_start(initial);
    }

    /// Before an expansion: false once max_seconds, the token or on_progress stops the search.
    bool keep_going(const BrfsResult& r, u64 states)
    {
        if (r.expanded >= m_o.max_expanded)
        {
            stop(search::SearchStatus::OutOfStates);
            return false;
        }
        if (--m_countdown != 0) [[likely]]
            return true;
        m_countdown = k_check_every;
        if (!check())
            return false;
        if (m_obs && r.expanded >= m_next_progress)
        {
            m_next_progress = r.expanded + std::max<u64>(1, m_o.progress_interval);
            if (!m_obs->on_progress(statistics(r.expanded, r.generated, states)))
            {
                stop(search::SearchStatus::Cancelled);
                return false;
            }
        }
        return true;
    }

    /// Inside an expansion, before a transition: check() every search::k_check_transitions transitions, so that a
    /// state with many successors cannot run past the deadline or a cancellation.
    bool keep_generating()
    {
        if (--m_transitions != 0) [[likely]]
            return true;
        m_transitions = search::k_check_transitions;
        return check();
    }
    [[nodiscard]] bool stopped() const { return m_stopped.has_value(); }

    /// The time, the token and the memory: false (and the reason recorded) once one of them stops the search.
    bool check()
    {
        if (m_timed && Clock::now() >= m_deadline)
            stop(search::SearchStatus::OutOfTime);
        else if (m_o.cancel.requested())
            stop(search::SearchStatus::Cancelled);
        else if (m_o.max_bytes != ~u64{0} && m_held && m_held() >= m_o.max_bytes)
            stop(search::SearchStatus::OutOfMemory);
        return !m_stopped;
    }
    void stop(search::SearchStatus why)
    {
        if (!m_stopped)
            m_stopped = why;
    }

    [[nodiscard]] search::SearchStatistics statistics(u64 expanded, u64 generated, u64 states) const
    {
        return {.expanded = expanded, .generated = generated, .states = states, .seconds = seconds_since(m_t0)};
    }

    /// Sets r.status and sends on_solution (when solved) and on_end.
    void finish(BrfsResult& r) const
    {
        if (r.solved)
            r.status = search::SearchStatus::Solved;
        else if (m_stopped)
            r.status = *m_stopped;
        else
            // a search max_depth cut ran out of states as well (as the other searches report it)
            r.status = r.exhausted || r.layers >= m_o.max_depth ? search::SearchStatus::Exhausted
                                                                : search::SearchStatus::OutOfStates;
        if (!m_obs)
            return;
        if (r.solved)
            m_obs->on_solution(r.plan, r.cost);
        search::SearchStatistics st = statistics(r.expanded, r.generated, r.states);
        st.pruned = r.pruned;
        m_obs->on_end(r.status, st);
    }

private:
    const BrfsOptions& m_o;
    search::SearchObserver* m_obs;
    Clock::time_point m_t0 = Clock::now();
    Clock::time_point m_deadline{};
    bool m_timed;
    u64 m_next_progress;
    static constexpr u32 k_check_every = 8;  // expansions between checks of the time, the token and on_progress
    u32 m_countdown = 1;
    u32 m_transitions = search::k_check_transitions;
    std::optional<search::SearchStatus> m_stopped;
    search::detail::BlockedSet m_blocked;
    State m_start;
    std::function<u64()> m_held;  // hold()
};

/// The action of a successor as the observer gets it.
inline Action action_of(Successors& succ, u32 schema, const ObjectId* binding)
{
    return {SchemaId{schema}, std::vector<ObjectId>(binding, binding + succ.arity(schema))};
}

/// SoA search nodes of the single-threaded searches: parent, schema and binding of each state's first discovery.
struct Nodes
{
    std::vector<u32> parent, schema;
    std::vector<u64> offset;
    std::vector<ObjectId> binding;

    void root()
    {
        parent.push_back(~u32{0});
        schema.push_back(~u32{0});
        offset.push_back(0);
    }
    void push(u32 p, u32 s, const ObjectId* b, u32 arity)
    {
        parent.push_back(p);
        schema.push_back(s);
        offset.push_back(binding.size());
        binding.insert(binding.end(), b, b + arity);
    }
    std::vector<Action> plan(u32 id, const Successors& succ) const
    {
        std::vector<Action> out;
        for (u32 v = id; parent[v] != ~u32{0}; v = parent[v])
        {
            const u32 s = schema[v];
            const ObjectId* b = binding.data() + offset[v];
            out.emplace_back(SchemaId{s}, std::vector<ObjectId>(b, b + const_cast<Successors&>(succ).arity(s)));
        }
        std::reverse(out.begin(), out.end());
        return out;
    }
    [[nodiscard]] u64 bytes() const
    {
        return parent.capacity() * 4 + schema.capacity() * 4 + offset.capacity() * 8 + binding.capacity() * 4;
    }
};

// ------------------------------------------------------------------------------------------------- flat
template<bool Ordered, bool Observed>
BrfsResult run_flat(const Task& task, const BrfsOptions& o, Successors& succ, Control& ctl)
{
    BrfsResult r;
    r.store = "flat";
    const bool witness = o.witness_pruning, canonical = o.canonical_order;
    const u32 NN = task.numeric_words();
    FlatStateStore store(std::max<u32>(1, task.words()), 16, NN);
    Nodes nodes;
    const detail::DisposeOnExit drop(store, nodes);  // however the search ends
    const State& s0 = ctl.start_state();
    store.insert(s0.view());
    nodes.root();
    std::vector<u64> cur, next;
    search::SearchObserver* const obs = Observed ? ctl.observer() : nullptr;
    ctl.start(s0.view());
    const auto t0 = Clock::now();
    u32 layer_end = 0;
    u32 pos = 0;
    u32 first_goal = k_no_goal;  // the first goal state expanded (a shortest plan reaches it)
    LayerLog log{o.layer_stats ? &r.layer_counts : nullptr, obs};
    // Ordered layers (BrfsOptions::layers): the layer [layer_begin, layer_end) of ids is expanded in the order `order`
    // (with a beam, only its first beam_width ids; the others stay stored and are never expanded)
    [[maybe_unused]] search::detail::LayerOrderer lo;
    [[maybe_unused]] std::vector<u32> order;
    [[maybe_unused]] u32 layer_begin = 0;
    [[maybe_unused]] bool truncated = false;
    if constexpr (Ordered)
        lo = search::detail::LayerOrderer(task, o.layers);
    // what the search holds (max_bytes, memory_bytes): the store and the nodes, and an ordered layer with its
    // ordering's buffers
    auto held = [&] { return store.bytes() + nodes.bytes() + order.capacity() * sizeof(u32) + lo.bytes(); };
    const auto holding = ctl.hold(held);
    for (; pos < store.size() && store.size() < o.max_states; ++pos)
    {
        if (!ctl.keep_going(r, store.size()))
            break;
        if (pos == layer_end)
        {
            log.close(r.expanded, r.generated, store.size());
            if (r.layers == o.max_depth)
                break;
            ++r.layers;
            layer_begin = pos;
            layer_end = store.size();
            log.open(r.expanded, r.generated, layer_end);
            if constexpr (Ordered)
            {
                order.resize(layer_end - layer_begin);
                std::iota(order.begin(), order.end(), layer_begin);
                if (layer_begin > 0)
                    lo.select(order, succ, [&](u32 e) {
                        const u64* w = store.words(StateId{e});
                        return StateView{w, store.stride(), NN ? w + store.stride() : nullptr, NN};
                    });
                truncated = false;
            }
        }
        const u32 id = Ordered ? order[pos - layer_begin] : pos;
        const u32 W = store.stride();
        const u64* rec = store.words(StateId{id});
        cur.assign(rec, rec + store.record_words());  // [bits | numeric]: the arena may move during the expansion
        const u32 n = bits::trimmed_size(cur.data(), W);
        const StateView sv{cur.data(), n, NN ? cur.data() + W : nullptr, NN};
        succ.prepare(sv);
        const bool goal = is_goal(o.goal, succ, sv);
        r.num_goal_states += goal;
        if (goal && first_goal == k_no_goal)
            first_goal = id;
        if (goal && o.stop_at_goal)
            break;
        ++r.expanded;
        if constexpr (Observed)
            obs->on_expand(id, sv);
        bool full = false;
        succ.generate_polled<true>(
            [&](u32 s, const ObjectId* b, const Delta& d)
            {
                if (!ctl.keep_generating())
                    return false;
                ++r.generated;
                const u32 nn = apply_delta(cur.data(), n, d, next);
                if (ctl.blocked(next.data(), nn, d.num, NN))
                {
                    ++r.pruned;
                    if constexpr (Observed)
                    {
                        const Action a = action_of(succ, s, b);
                        const StateView v{next.data(), nn, d.num, NN};
                        obs->on_generate(id, a, ~u64{0}, v, false);
                        obs->on_prune(id, a, v);
                    }
                    return true;
                }
                const auto [child, fresh] = store.insert(next.data(), nn, d.num);
                if constexpr (Observed)
                    obs->on_generate(id, action_of(succ, s, b), child.v, {next.data(), nn, d.num, NN}, fresh);
                if (fresh)
                {
                    nodes.push(id, s, b, succ.arity(s));
                    if (store.size() >= o.max_states)
                    {
                        full = true;
                        return false;
                    }
                    if constexpr (Ordered)
                        if (lo.limited() && store.size() - layer_end >= lo.limit())
                        {
                            truncated = true;
                            return false;
                        }
                }
                return true;
            },
            [&ctl] { return !ctl.check(); }, witness, canonical);  // also while a schema's bindings are sorted
        if (full || ctl.stopped())
            break;  // max_states, the time or the token, inside the expansion
        if constexpr (Ordered)
            if (truncated || pos + 1 - layer_begin == order.size())
                pos = layer_end - 1;  // a full next layer drops the rest of this one; the beam's last entry ends it
    }
    log.close(r.expanded, r.generated, store.size());
    r.search_s = seconds_since(t0);
    r.exhausted = pos == store.size();  // every stored state expanded (stop_at_goal stops before)
    r.states = store.size();
    r.words = store.stride();
    r.memory_bytes = held();
    if (o.fingerprint)
        for (u32 i = 0; i < store.size(); ++i)
            r.fingerprint ^= brfs_fingerprint_term(i, task.canonical_hash(store[StateId{i}]));
    if (first_goal != k_no_goal)
    {
        r.solved = true;
        r.plan = nodes.plan(first_goal, succ);
    }
    return r;
}

// ------------------------------------------------------------------------------------------------- chunked
template<bool Ordered, bool Observed>
BrfsResult run_chunked(const Task& task, const BrfsOptions& o, Successors& succ, Control& ctl)
{
    BrfsResult r;
    r.store = "chunked";
    const bool witness = o.witness_pruning, canonical = o.canonical_order;
    const u32 NN = task.numeric_words();
    ChunkedStateStore store(std::max<u32>(1, task.words()), NN);
    Nodes nodes;
    const detail::DisposeOnExit drop(store, nodes);  // however the search ends
    const State& s0 = ctl.start_state();
    store.insert(s0.view());
    nodes.root();
    std::vector<u64> cur, next, curnum(NN), scratch;
    search::SearchObserver* const obs = Observed ? ctl.observer() : nullptr;
    ctl.start(s0.view());
    const auto t0 = Clock::now();
    u32 layer_end = 0;
    u32 pos = 0;
    u32 first_goal = k_no_goal;  // the first goal state expanded (a shortest plan reaches it)
    LayerLog log{o.layer_stats ? &r.layer_counts : nullptr, obs};
    // Ordered layers (BrfsOptions::layers): the layer [layer_begin, layer_end) of ids is expanded in the order `order`
    // (with a beam, only its first beam_width ids; the others stay stored and are never expanded)
    [[maybe_unused]] search::detail::LayerOrderer lo;
    [[maybe_unused]] std::vector<u32> order;
    [[maybe_unused]] u32 layer_begin = 0;
    [[maybe_unused]] bool truncated = false;
    if constexpr (Ordered)
        lo = search::detail::LayerOrderer(task, o.layers);
    // what the search holds (max_bytes, memory_bytes): the store and the nodes, and an ordered layer with its
    // ordering's buffers
    auto held = [&] { return store.bytes() + nodes.bytes() + order.capacity() * sizeof(u32) + lo.bytes(); };
    const auto holding = ctl.hold(held);
    for (; pos < store.size() && store.size() < o.max_states; ++pos)
    {
        if (!ctl.keep_going(r, store.size()))
            break;
        if (pos == layer_end)
        {
            log.close(r.expanded, r.generated, store.size());
            if (r.layers == o.max_depth)
                break;
            ++r.layers;
            layer_begin = pos;
            layer_end = store.size();
            log.open(r.expanded, r.generated, layer_end);
            if constexpr (Ordered)
            {
                order.resize(layer_end - layer_begin);
                std::iota(order.begin(), order.end(), layer_begin);
                if (layer_begin > 0)
                    lo.select(order, succ, [&](u32 e) {
                        scratch.resize(store.words());
                        store.decode(StateId{e}, scratch.data(), curnum.data());
                        return StateView{scratch.data(), store.words(), NN ? curnum.data() : nullptr, NN};
                    });
                truncated = false;
            }
        }
        const u32 id = Ordered ? order[pos - layer_begin] : pos;
        u32 W = store.words();
        cur.resize(W);
        next.resize(W);
        store.decode(StateId{id}, cur.data(), curnum.data());
        const u32 n = bits::trimmed_size(cur.data(), W);
        const StateView sv{cur.data(), n, NN ? curnum.data() : nullptr, NN};
        succ.prepare(sv);
        const bool goal = is_goal(o.goal, succ, sv);
        r.num_goal_states += goal;
        if (goal && first_goal == k_no_goal)
            first_goal = id;
        if (goal && o.stop_at_goal)
            break;
        ++r.expanded;
        if constexpr (Observed)
            obs->on_expand(id, sv);
        bool full = false;
        succ.generate_polled<true>(
            [&](u32 s, const ObjectId* b, const Delta& d)
            {
                if (!ctl.keep_generating())
                    return false;
                ++r.generated;
                u32 need = 0;
                MYMYR_NOVECTOR
                for (SlotId a : d.add)
                    need = std::max<u32>(need, bits::word_of(a.v) + 1);
                if (need > W)
                {
                    // more atoms were interned (lazy slots): extend every state with zero chunks
                    store.widen(std::max(W * 2, need));
                    W = store.words();
                    cur.resize(W, 0);
                    next.resize(W, 0);
                    succ.engine().set_state(cur.data(), n);  // cur may have moved; the view is unchanged
                }
                std::memcpy(next.data(), cur.data(), W * sizeof(u64));
                for (SlotId x : d.del)
                    if (bits::word_of(x.v) < W)
                        bits::reset(next.data(), x.v);
                for (SlotId x : d.add)
                    bits::set(next.data(), x.v);
                if (ctl.blocked(next.data(), bits::trimmed_size(next.data(), W), d.num, NN))
                {
                    ++r.pruned;
                    if constexpr (Observed)
                    {
                        const Action a = action_of(succ, s, b);
                        const StateView v{next.data(), bits::trimmed_size(next.data(), W), d.num, NN};
                        obs->on_generate(id, a, ~u64{0}, v, false);
                        obs->on_prune(id, a, v);
                    }
                    return true;
                }
                const auto [child, fresh] = store.insert_successor(StateId{id}, cur.data(), next.data(), d);
                if constexpr (Observed)
                    obs->on_generate(id, action_of(succ, s, b), child.v,
                                     {next.data(), bits::trimmed_size(next.data(), W), d.num, NN}, fresh);
                if (fresh)
                {
                    nodes.push(id, s, b, succ.arity(s));
                    if (store.size() >= o.max_states)
                    {
                        full = true;
                        return false;
                    }
                    if constexpr (Ordered)
                        if (lo.limited() && store.size() - layer_end >= lo.limit())
                        {
                            truncated = true;
                            return false;
                        }
                }
                return true;
            },
            [&ctl] { return !ctl.check(); }, witness, canonical);  // also while a schema's bindings are sorted
        if (full || ctl.stopped())
            break;  // max_states, the time or the token, inside the expansion
        if constexpr (Ordered)
            if (truncated || pos + 1 - layer_begin == order.size())
                pos = layer_end - 1;  // a full next layer drops the rest of this one; the beam's last entry ends it
    }
    log.close(r.expanded, r.generated, store.size());
    r.search_s = seconds_since(t0);
    r.exhausted = pos == store.size();  // every stored state expanded (stop_at_goal stops before)
    r.states = store.size();
    r.words = store.words();
    r.memory_bytes = held();
    if (o.fingerprint)
    {
        std::vector<u64> w(store.words());
        for (u32 i = 0; i < store.size(); ++i)
        {
            store.decode(StateId{i}, w.data(), curnum.data());
            r.fingerprint ^= brfs_fingerprint_term(i, task.canonical_hash({w.data(), store.words(), NN ? curnum.data() : nullptr, NN}));
        }
    }
    if (first_goal != k_no_goal)
    {
        r.solved = true;
        r.plan = nodes.plan(first_goal, succ);
    }
    return r;
}

// ------------------------------------------------------------------------------------------------- beam layer step
/// A beam over the flat or chunked store with the layer step of beam_detail.hpp: threads > 1, or
/// LayerOrdering::BeamNovelty::RelaxedSurvivorsOnly. Exact (threads > 1): the members generate every transition of a
/// batch of the layer's states and the calling thread stores them in the serial order, so ids, counts and plans are
/// the serial search's. Relaxed: the members score the successors, and only the parts' best ones are stored, in rank
/// order, until beam_width new states are stored (they are the next layer).
template<class Store>
BrfsResult run_beam(const Task& task, const BrfsOptions& o, u32 T, Control& ctl)
{
    constexpr bool flat = std::is_same_v<Store, FlatStateStore>;
    using search::detail::Candidates;
    using search::detail::Expansion;
    using search::detail::LayerOrderer;
    BrfsResult r;
    r.store = flat ? "flat" : "chunked";
    const bool witness = o.witness_pruning, canonical = o.canonical_order;
    const u32 NN = task.numeric_words();
    Store store = [&]
    {
        if constexpr (flat)
            return Store(std::max<u32>(1, task.words()), 16, NN);
        else
            return Store(std::max<u32>(1, task.words()), NN);
    }();
    Nodes nodes;
    const detail::DisposeOnExit drop(store, nodes);  // however the search ends
    const State& s0 = ctl.start_state();
    store.insert(s0.view());
    nodes.root();
    ctl.start(s0.view());
    const auto t0 = Clock::now();
    LayerLog log{o.layer_stats ? &r.layer_counts : nullptr, nullptr};
    LayerOrderer lo(task, o.layers);
    search::detail::BeamTeam team(task, T);
    r.threads_used = team.size();
    Successors& succ = team.succ(0);  // the calling thread's
    const bool relaxed = lo.relaxed();
    const bool concurrent_goal = o.goal.kind != search::GoalSpec::Kind::Custom;
    const u32 members = team.size();

    // a stored state's words (store width, zero-padded) and numeric words
    auto decode = [&](u32 id, std::vector<u64>& w, std::vector<u64>& num) -> StateView
    {
        if constexpr (flat)
        {
            const u64* rec = store.words(StateId{id});
            w.assign(rec, rec + store.stride());
            num.assign(rec + store.stride(), rec + store.stride() + NN);
        }
        else
        {
            w.resize(store.words());
            num.resize(NN);
            store.decode(StateId{id}, w.data(), num.data());
        }
        return {w.data(), bits::trimmed_size(w.data(), static_cast<u32>(w.size())), NN ? num.data() : nullptr, NN};
    };

    std::vector<u32> order, keys;
    std::vector<Expansion> exps;
    // a member's scratch, on cache lines of its own: the member writes it for every transition
    struct alignas(64) Scratch
    {
        std::vector<u64> words, num, next;
        u64 pruned = 0;        // blocked successors
        std::vector<u32> ids;  // chunked: find_successor's scratch
    };
    std::vector<Scratch> mscratch(members);
    struct Ref
    {
        u32 member, cand, parent;
    };
    std::vector<LayerOrderer::Ranked> ranked;
    std::vector<Ref> refs;
    u64 layer_transitions = 0;
    std::vector<u64> cur, curnum, next;
    // what the search holds (max_bytes, memory_bytes): the store and the nodes, the layer with its keys and its
    // ordering's buffers, and the members' candidates with their ranking
    auto held = [&]
    {
        return store.bytes() + nodes.bytes() + (order.capacity() + keys.capacity()) * sizeof(u32) + lo.bytes() +
               team.bytes() + exps.capacity() * sizeof(Expansion) + ranked.capacity() * sizeof(LayerOrderer::Ranked) +
               refs.capacity() * sizeof(Ref);
    };
    const auto holding = ctl.hold(held);
    const bool limited_memory = o.max_bytes != ~u64{0};

    // phase 1, on member t: the expansion of order[i]
    auto expand_one = [&](u32 t, usize i)
    {
        Expansion& x = exps[i];
        x = Expansion{};
        x.member = t;
        Candidates& cs = team.candidates(t);
        x.first = cs.size();
        const u32 id = order[i];
        Successors& sc = team.succ(t);
        const StateView cv = decode(id, mscratch[t].words, mscratch[t].num);
        sc.prepare(cv);
        if (concurrent_goal)
        {
            x.goal = is_goal(o.goal, sc, cv) ? 1 : 0;
            if (x.goal && o.stop_at_goal)
                return;
        }
        x.expanded = 1;
        std::vector<u64>& nx = mscratch[t].next;
        if constexpr (!flat)
            mscratch[t].ids.resize(store.chunks_per_state());
        u32 transitions = 0;  // counted on this thread's stack: the members' Expansions share cache lines
        auto due = [&]
        {
            return (ctl.timed() && Clock::now() >= ctl.deadline()) || o.cancel.requested() || team.out_of_memory(t);
        };
        const bool whole = sc.generate_polled<true>(
            [&](u32 s, const ObjectId* b, const Delta& d) -> bool
            {
                if (team.check_due(t) && due())
                    return false;
                const u32 seq = transitions++;
                const u32 nn = apply_delta(cv.w, cv.nw, d, nx);
                if (ctl.blocked(nx.data(), nn, d.num, NN))
                {
                    ++mscratch[t].pruned;
                    return true;
                }
                if (!relaxed)
                {
                    // stored before the batch (the store is only read meanwhile): its insert would find it
                    if constexpr (flat)
                    {
                        if (store.find(StateView{nx.data(), nn, d.num, NN}).valid())
                            return true;
                    }
                    else if (store.find_successor(StateId{id}, cv.w, nx.data(), nn, d, mscratch[t].ids.data()).valid())
                        return true;
                }
                cs.push(seq, s, b, sc.arity(s), {}, flat ? nullptr : &d, nx.data(), nn, d.num, NN);
                return true;
            },
            due, witness, canonical);  // also while a schema's bindings are sorted
        x.interrupted = whole ? 0 : 1;  // the time, the token or the memory
        x.transitions = transitions;
        x.count = cs.size() - x.first;
        if (relaxed)
            for (u32 j = x.first; j < cs.size(); ++j)
                cs.set_value(j, lo.key(sc, StateView{cs.words(j), cs.nwords(j), cs.num(j, NN), NN}));
    };
    // phase 2, on this thread: the pop of order[i] (as the serial loop); false stops the search
    u32 first_goal = k_no_goal;  // the first goal state popped
    auto pop_one = [&](usize i) -> bool
    {
        const Expansion& x = exps[i];
        const u32 id = order[i];
        bool goal;
        if (concurrent_goal)
            goal = x.goal != 0;
        else
        {
            const StateView cv = decode(id, cur, curnum);
            succ.prepare(cv);
            goal = is_goal(o.goal, succ, cv);
        }
        r.num_goal_states += goal;
        if (goal && first_goal == k_no_goal)
            first_goal = id;
        if (goal && o.stop_at_goal)
            return false;
        ++r.expanded;
        return true;
    };
    // exact: the transitions of order[i] stored in their order; false when a new state fills the store (max_states),
    // where the serial search stops too (its generated count then ends at that transition)
    auto merge_exact = [&](usize i) -> bool
    {
        const Expansion& x = exps[i];
        const u32 id = order[i];
        const Candidates& cs = team.candidates(x.member);
        auto full = [&](u32 j)
        {
            if (store.size() < o.max_states)
                return false;
            r.generated += cs.seq(j) + 1;
            return true;
        };
        if constexpr (flat)
        {
            for (u32 j = x.first; j < x.first + x.count; ++j)
                if (store.insert(cs.words(j), cs.nwords(j), cs.num(j, NN)).second)
                {
                    nodes.push(id, cs.schema(j), cs.binding(j), succ.arity(cs.schema(j)));
                    if (full(j))
                        return false;
                }
        }
        else
        {
            // as run_chunked: only the chunks a delta touches are re-interned
            u32 W = store.words();
            cur.resize(W);
            next.resize(W);
            curnum.resize(NN);
            store.decode(StateId{id}, cur.data(), curnum.data());
            for (u32 j = x.first; j < x.first + x.count; ++j)
            {
                const Delta d = cs.delta(j, NN);
                u32 need = 0;
                for (SlotId a : d.add)
                    need = std::max<u32>(need, bits::word_of(a.v) + 1);
                if (need > W)
                {
                    store.widen(std::max(W * 2, need));
                    W = store.words();
                    cur.resize(W, 0);
                    next.resize(W, 0);
                }
                std::memcpy(next.data(), cur.data(), W * sizeof(u64));
                for (SlotId s : d.del)
                    if (bits::word_of(s.v) < W)
                        bits::reset(next.data(), s.v);
                for (SlotId s : d.add)
                    bits::set(next.data(), s.v);
                if (store.insert_successor(StateId{id}, cur.data(), next.data(), d).second)
                {
                    nodes.push(id, cs.schema(j), cs.binding(j), succ.arity(cs.schema(j)));
                    if (full(j))
                        return false;
                }
            }
        }
        r.generated += x.transitions;
        return true;
    };
    // relaxed: the transitions of order[i] join the layer's ranking
    auto collect_relaxed = [&](usize i)
    {
        const Expansion& x = exps[i];
        const Candidates& cs = team.candidates(x.member);
        for (u32 j = x.first; j < x.first + x.count; ++j)
        {
            ranked.push_back({cs.value(j), 0, layer_transitions + cs.seq(j), static_cast<u32>(refs.size())});
            refs.push_back({x.member, j, order[i]});
        }
        layer_transitions += x.transitions;
        r.generated += x.transitions;
    };
    // relaxed: the parts' best transitions in rank order, stored until beam_width new states are; false when a new
    // state fills the store (max_states)
    auto select_relaxed = [&]() -> bool
    {
        const SplitMix64 ties = lo.draw_ties(layer_transitions);
        if (lo.random_ties())
            for (LayerOrderer::Ranked& e : ranked)
                e.tie = ties.output_at(e.pos);
        search::detail::relaxed_rank(ranked, layer_transitions, members, lo.beam_chunk(), lo.beam_width());
        u32 kept = 0;
        for (const LayerOrderer::Ranked& e : ranked)
        {
            if (kept >= lo.beam_width())
                break;
            const Ref& f = refs[e.entry];
            const Candidates& cs = team.candidates(f.member);
            if (store.insert(cs.words(f.cand), cs.nwords(f.cand), cs.num(f.cand, NN)).second)
            {
                nodes.push(f.parent, cs.schema(f.cand), cs.binding(f.cand), succ.arity(cs.schema(f.cand)));
                ++kept;
                if (store.size() >= o.max_states)
                    return false;
            }
        }
        ranked.clear();
        refs.clear();
        layer_transitions = 0;
        return true;
    };

    u32 layer_begin = 0, layer_end = 0;
    bool exhausted = false;
    for (;;)
    {
        // the serial loop's head at the first state of a layer
        if (layer_end >= store.size())
        {
            exhausted = true;
            break;
        }
        if (store.size() >= o.max_states || !ctl.keep_going(r, store.size()))
            break;
        log.close(r.expanded, r.generated, store.size());
        if (r.layers == o.max_depth)
            break;
        ++r.layers;
        layer_begin = layer_end;
        layer_end = store.size();
        log.open(r.expanded, r.generated, layer_end);
        order.resize(layer_end - layer_begin);
        std::iota(order.begin(), order.end(), layer_begin);
        if (layer_begin > 0 && !relaxed)
        {
            if (lo.scored())
            {
                keys.resize(order.size());
                team.for_each(order.size(), 64,
                              [&](u32 t, usize i)
                              { keys[i] = lo.key(team.succ(t), decode(order[i], mscratch[t].words, mscratch[t].num)); });
                lo.select_keyed(order, keys);
            }
            else
                lo.select(order, succ, [&](u32 e) { return decode(e, cur, curnum); });
        }
        const usize L = order.size();
        exps.resize(L);
        const usize B = relaxed ? L : std::max<usize>(64, usize{16} * members);
        bool stop = false;
        for (usize a = 0; a < L && !stop; a += B)
        {
            const usize bend = std::min(L, a + B);
            team.budget(limited_memory ? held() - team.bytes() : 0, o.max_bytes);
            team.for_each(bend - a, 1, [&](u32 t, usize i) { expand_one(t, a + i); });
            for (usize i = a; i < bend; ++i)
            {
                if (i > 0 && (store.size() >= o.max_states || !ctl.keep_going(r, store.size())))
                {
                    stop = true;
                    break;
                }
                if (exps[i].interrupted)
                {
                    ctl.check();  // records OutOfTime or Cancelled
                    stop = true;
                    break;
                }
                if (!pop_one(i))
                {
                    stop = true;
                    break;
                }
                if (relaxed)
                    collect_relaxed(i);
                else if (!merge_exact(i))
                {
                    stop = true;
                    break;
                }
            }
        }
        if (stop)
            break;
        if (relaxed && !select_relaxed())
            break;
    }
    log.close(r.expanded, r.generated, store.size());
    r.search_s = seconds_since(t0);
    r.exhausted = exhausted;
    r.states = store.size();
    for (const Scratch& m : mscratch)
        r.pruned += m.pruned;
    if constexpr (flat)
        r.words = store.stride();
    else
        r.words = store.words();
    r.memory_bytes = held();
    if (o.fingerprint)
    {
        std::vector<u64> w, num;
        for (u32 i = 0; i < store.size(); ++i)
        {
            const StateView v = decode(i, w, num);
            r.fingerprint ^= brfs_fingerprint_term(i, task.canonical_hash({w.data(), static_cast<u32>(w.size()), v.num, NN}));
        }
    }
    if (first_goal != k_no_goal)
    {
        r.solved = true;
        r.plan = nodes.plan(first_goal, succ);
    }
    return r;
}

// ------------------------------------------------------------------------------------------------- compact
template<bool Observed>
BrfsResult run_compact(const Task& task, const BrfsOptions& o, Successors& succ, Control& ctl)
{
    BrfsResult r;
    r.store = "compact";
    const bool witness = o.witness_pruning, canonical = o.canonical_order;
    const AtomIndex& atoms = task.atoms();
    std::vector<Fingerprint128> keys;  // per fluent slot, from its canonical id
    auto ensure_keys = [&](u32 slots)
    {
        while (keys.size() < slots)
        {
            const u64 c = atoms.canonical(AtomKind::Fluent, static_cast<u32>(keys.size()));
            keys.push_back({hash::mix64(2 * c + 1 + 0x9E3779B97F4A7C15ULL), hash::mix64(2 * c + 2 + 0x9E3779B97F4A7C15ULL)});
        }
    };
    const State& s0 = ctl.start_state();
    const u32 NN = task.numeric_words();
    // numeric tasks: the stored fingerprint also covers the numeric words (the layer keeps the atom part for updates)
    auto key_of = [&](Fingerprint128 f, const u64* num)
    {
        if (NN)
        {
            f.a ^= hash::words(num, NN, 0x3c6ef372fe94f82bULL);
            f.b ^= hash::words(num, NN, 0xa54ff53a5f1d36f1ULL);
        }
        return f;
    };
    u32 W = std::max<u32>(1, std::max(task.words(), s0.size_words()));
    std::vector<u64> layer, next_layer, cur(W, 0), next(W, 0), tog(W, 0);
    std::vector<u64> layer_num, next_layer_num, curnum(NN);
    std::vector<u32> changed;
    std::vector<Fingerprint128> layer_f, next_f;
    Nodes nodes;
    CompactStateSet closed;
    auto held = [&]
    {
        const usize layer_words = layer.capacity() + next_layer.capacity() + layer_num.capacity() + next_layer_num.capacity();
        return closed.bytes() + nodes.bytes() + layer_words * sizeof(u64);
    };
    const auto holding = ctl.hold(held);
    const detail::DisposeOnExit drop(closed, nodes, layer, next_layer);  // however the search ends
    Fingerprint128 f0;
    ensure_keys(task.atoms().fluent_slots());
    bits::for_each(s0.data(), s0.size_words(), [&](u64 slot) { f0.toggle(keys[slot]); });
    layer.assign(W, 0);
    std::copy(s0.data(), s0.data() + s0.size_words(), layer.begin());
    layer_num.assign(s0.numeric().begin(), s0.numeric().end());
    layer_f.push_back(f0);
    closed.insert(key_of(f0, s0.numeric().data()));
    nodes.root();
    u32 layer_first = 0;
    u32 first_goal = k_no_goal;  // the first goal state expanded
    search::SearchObserver* const obs = Observed ? ctl.observer() : nullptr;
    ctl.start(s0.view());
    const auto t0 = Clock::now();
    bool stopped = false;
    LayerLog log{o.layer_stats ? &r.layer_counts : nullptr, obs};
    while (!layer_f.empty() && closed.size() < o.max_states && !stopped && r.layers < o.max_depth)
    {
        ++r.layers;
        log.open(r.expanded, r.generated, closed.size());
        next_layer.clear();
        next_layer_num.clear();
        next_f.clear();
        for (usize li = 0; li < layer_f.size() && !stopped; ++li)
        {
            if (!ctl.keep_going(r, closed.size()))
            {
                stopped = true;
                break;
            }
            std::memcpy(cur.data(), layer.data() + li * W, W * sizeof(u64));
            if (NN)
                std::memcpy(curnum.data(), layer_num.data() + li * NN, NN * sizeof(u64));
            const Fingerprint128 cf = layer_f[li];
            const u32 pid = layer_first + static_cast<u32>(li);
            const u32 n = bits::trimmed_size(cur.data(), W);
            const StateView sv{cur.data(), n, NN ? curnum.data() : nullptr, NN};
            succ.prepare(sv);
            const bool goal = is_goal(o.goal, succ, sv);
            r.num_goal_states += goal;
            if (goal && first_goal == k_no_goal)
                first_goal = pid;
            if (goal && o.stop_at_goal)
            {
                stopped = true;
                break;
            }
            ++r.expanded;
            if constexpr (Observed)
                obs->on_expand(pid, sv);
            bool full = false;
            succ.generate_polled<true>(
                [&](u32 s, const ObjectId* b, const Delta& d)
                {
                    if (!ctl.keep_generating())
                        return false;
                    ++r.generated;
                    u32 need = 0;
                    MYMYR_NOVECTOR
                    for (SlotId a : d.add)
                        need = std::max<u32>(need, bits::word_of(a.v) + 1);
                    if (need > W)
                    {
                        const u32 nw = std::max(W * 2, need);
                        auto rewiden = [&](std::vector<u64>& v, usize rows)
                        {
                            std::vector<u64> nv(rows * nw, 0);
                            for (usize i = 0; i < rows; ++i)
                                std::memcpy(nv.data() + i * nw, v.data() + i * W, W * sizeof(u64));
                            v.swap(nv);
                        };
                        rewiden(layer, layer_f.size());
                        rewiden(next_layer, next_f.size());
                        W = nw;
                        cur.resize(W, 0);
                        next.resize(W, 0);
                        succ.engine().set_state(cur.data(), n);
                    }
                    ensure_keys(atoms.fluent_slots());
                    // delete first, then add; toggle exactly the atoms whose truth value changes
                    std::memcpy(next.data(), cur.data(), W * sizeof(u64));
                    for (SlotId x : d.del)
                        if (bits::word_of(x.v) < W)
                            bits::reset(next.data(), x.v);
                    for (SlotId x : d.add)
                        bits::set(next.data(), x.v);
                    if (ctl.blocked(next.data(), bits::trimmed_size(next.data(), W), d.num, NN))
                    {
                        ++r.pruned;
                        if constexpr (Observed)
                        {
                            const Action a = action_of(succ, s, b);
                            const StateView v{next.data(), bits::trimmed_size(next.data(), W), d.num, NN};
                            obs->on_generate(pid, a, ~u64{0}, v, false);
                            obs->on_prune(pid, a, v);
                        }
                        return true;
                    }
                    Fingerprint128 f = cf;
                    if (tog.size() < W)
                        tog.resize(W, 0);
                    auto toggle = [&](u32 slot)
                    {
                        // each atom whose truth value changes, once (the lists may repeat slots)
                        if (bits::test(cur.data(), W, slot) != bits::test(next.data(), W, slot) && !bits::test(tog.data(), W, slot))
                        {
                            bits::set(tog.data(), slot);
                            f.toggle(keys[slot]);
                            changed.push_back(slot);
                        }
                    };
                    changed.clear();
                    for (SlotId x : d.del)
                        if (bits::word_of(x.v) < W)
                            toggle(x.v);
                    for (SlotId x : d.add)
                        toggle(x.v);
                    for (u32 slot : changed)
                        bits::reset(tog.data(), slot);
                    const bool fresh = closed.insert(key_of(f, d.num));
                    if constexpr (Observed)  // a duplicate's id is not kept (closed states are fingerprints)
                        obs->on_generate(pid, action_of(succ, s, b), fresh ? closed.size() - 1 : ~u64{0},
                                         {next.data(), bits::trimmed_size(next.data(), W), d.num, NN}, fresh);
                    if (!fresh)
                        return true;
                    next_layer.insert(next_layer.end(), next.begin(), next.end());
                    if (NN)
                        next_layer_num.insert(next_layer_num.end(), d.num, d.num + NN);
                    next_f.push_back(f);
                    nodes.push(pid, s, b, succ.arity(s));
                    if (closed.size() >= o.max_states)
                    {
                        full = true;
                        return false;
                    }
                    return true;
                },
                [&ctl] { return !ctl.check(); }, witness, canonical);  // also while a schema's bindings are sorted
            if (full || ctl.stopped())
            {
                stopped = true;  // max_states, the time or the token, inside the expansion
                break;
            }
        }
        log.close(r.expanded, r.generated, closed.size());
        layer_first += static_cast<u32>(layer_f.size());
        layer.swap(next_layer);
        layer_num.swap(next_layer_num);
        layer_f.swap(next_f);
    }
    r.search_s = seconds_since(t0);
    r.exhausted = !stopped && layer_f.empty();
    r.states = closed.size();
    r.words = W;
    r.memory_bytes = held();
    if (o.fingerprint)
        r.fingerprint = 0;  // closed states are not kept: no per-id fingerprint
    if (first_goal != k_no_goal)
    {
        r.solved = true;
        r.plan = nodes.plan(first_goal, succ);
    }
    return r;
}

// ------------------------------------------------------------------------------------------------- parallel
struct alignas(64) ThreadState
{
    WorkspaceLease lease;
    Successors* succ = nullptr;
    search::SearchObserver* obs = nullptr;  // the thread's observer (BrfsOptions::observer, make_worker)
    std::vector<u64> next;
    u64 generated = 0, goals = 0, expanded = 0, pruned = 0;
    u64 next_progress = 0;
    u32 tick = 0;
    u32 transitions = 0;  // since the last check of the time and the token inside an expansion
    // an expansion stopped for a rehash: it resumes at successor `resume_at` (counted from the state's first
    // successor), of schema `resume_schema`, whose first successor has index `resume_first`
    bool paused = false;
    u32 resume_schema = 0, resume_first = 0, resume_at = 0;
    std::atomic<u64> cur{0};  // the state this thread expands (or last expanded) in the current layer
};

/// Counts of a parallel BrFS (ParallelBrfs::settle).
struct Counts
{
    u64 expanded = 0, generated = 0, pruned = 0, goals = 0, states = 0;
    bool out_of_states = false, exhausted = false;
};

class ParallelBrfs
{
public:
    /// workers: thread t's observer (empty without an observer; with one thread, the root observer)
    ParallelBrfs(const Task& task, const BrfsOptions& o, u32 threads, Control& ctl,
                 std::span<search::SearchObserver* const> workers)
        : m_task(task), m_o(o), m_ctl(ctl), m_T(threads), m_team(threads), m_store(threads, task.numeric_words()),
          m_ws(threads)
    {
        m_team.run(
            [&](u32 t)
            {
                m_ws[t].lease = task.workspace();
                m_ws[t].succ = &m_ws[t].lease->successors();
            });
        for (u32 t = 0; t < m_T && !workers.empty(); ++t)
        {
            m_ws[t].obs = workers[t];
            m_ws[t].next_progress = std::max<u64>(1, o.progress_interval);
        }
        m_partial.assign(m_T + 1, 0);
        m_pend_lo.assign(m_T, 0);
        m_pend_hi.assign(m_T, 0);
    }

    BrfsResult run()
    {
        BrfsResult r;
        r.store = "concurrent";
        r.threads_used = m_T;
        const auto t0 = Clock::now();
        const State& s0 = m_ctl.start_state();
        m_loc.push_back(m_store.insert(0, s0.data(), s0.size_words(), ~u64{0}, s0.numeric().data()).first);
        m_ctl.start(s0.view());
        m_store.begin_layer();
        m_layer_lo = 0;
        m_layer_hi = 1;
        auto totals = [&]
        {
            Counts x;
            for (const ThreadState& w : m_ws)
                x.expanded += w.expanded, x.generated += w.generated, x.pruned += w.pruned, x.goals += w.goals;
            return x;
        };
        search::SearchObserver* const obs = m_ctl.observer();
        const bool log_layers = m_o.layer_stats || obs;
        std::optional<Counts> settled;  // the counts of a search an event stopped (settle)
        while (m_layer_lo < m_layer_hi && m_layer_hi < m_o.max_states && !m_stop.load(std::memory_order_relaxed) &&
               !m_halt.load(std::memory_order_relaxed) && r.layers < m_o.max_depth && m_ctl.check())
        {
            ++r.layers;
            const Counts before = totals();
            const auto layer_t0 = Clock::now();
            const u64 stored = m_layer_hi;
            const u64 L = m_layer_hi - m_layer_lo;
            m_chunk = std::clamp<u64>(L / (static_cast<u64>(m_T) * 32), 1, 256);
            m_chunk_ctr.store(0, std::memory_order_relaxed);
            m_layer_new.store(0, std::memory_order_relaxed);
            m_bound.store(~u64{0}, std::memory_order_relaxed);
            for (ThreadState& w : m_ws)
                w.cur.store(m_layer_lo, std::memory_order_relaxed);
            m_gen.assign(L, 0);
            m_pruned.assign(L, 0);
            m_goalf.assign(L, 0);
            std::fill(m_pend_lo.begin(), m_pend_lo.end(), 0);
            std::fill(m_pend_hi.begin(), m_pend_hi.end(), 0);
            for (;;)
            {
                m_team.run([&](u32 t) { work(t); });
                // a halted search does not grow; after an event (m_stop) only for expansions the result can need
                if (m_halt.load(std::memory_order_relaxed) || !m_store.wants_rehash() ||
                    (m_stop.load(std::memory_order_relaxed) && !needed_work()))
                    break;
                m_store.rehash(m_team);
            }
            if (m_halt.load(std::memory_order_relaxed))
            {
                if (obs)  // the partly expanded last layer (its new states get no ids)
                {
                    const Counts after = totals();
                    obs->on_pass(r.layers - 1, {.expanded = after.expanded - before.expanded,
                                                .generated = after.generated - before.generated,
                                                .seconds = seconds_since(layer_t0)});
                }
                break;
            }
            if (m_stop.load(std::memory_order_relaxed))
            {
                settled = settle(before, stored);
                if (obs)
                    obs->on_pass(r.layers - 1, {.expanded = settled->expanded - before.expanded,
                                                .generated = settled->generated - before.generated,
                                                .states = settled->states - stored, .seconds = seconds_since(layer_t0)});
                break;
            }
            finalize_layer(m_o.deterministic_ids);
            if (m_goal_settled == ~u64{0})
                m_goal_settled = m_goal.load(std::memory_order_relaxed);  // a goal expanded in this complete layer
            if (log_layers)
            {
                const Counts after = totals();
                if (m_o.layer_stats)
                    r.layer_counts.push_back({after.expanded - before.expanded, after.generated - before.generated,
                                              m_layer_hi - stored});
                if (obs)
                    obs->on_pass(r.layers - 1, {.expanded = after.expanded - before.expanded,
                                                .generated = after.generated - before.generated,
                                                .states = m_layer_hi - stored, .seconds = seconds_since(layer_t0)});
            }
        }
        if (const u8 why = m_halt.load(std::memory_order_relaxed); why != 0)
            m_ctl.stop(static_cast<search::SearchStatus>(why - 1));
        else if (settled && settled->out_of_states)
            m_ctl.stop(search::SearchStatus::OutOfStates);
        r.search_s = seconds_since(t0);
        // stopped by the time or the token: the smallest goal id the threads reached; else the settled first goal
        const u64 goal = m_halt.load(std::memory_order_relaxed) ? m_goal.load(std::memory_order_relaxed) : m_goal_settled;
        r.solved = goal != ~u64{0};
        if (r.solved)
            r.plan = plan_to(goal);
        r.exhausted = settled ? settled->exhausted : !m_stop.load(std::memory_order_relaxed) && m_layer_lo == m_layer_hi;
        if (settled)
        {
            r.states = settled->states;
            r.generated = settled->generated;
            r.num_goal_states = settled->goals;
            r.expanded = settled->expanded;
            r.pruned = settled->pruned;
        }
        else
        {
            r.states = m_layer_hi;  // with ids; a layer the search stopped inside also stored states
            for (u32 t = 0; t < m_T; ++t)
                r.states += m_store.local_size(t) - m_store.layer_start(t);
            const Counts c = totals();
            r.generated = c.generated;
            r.num_goal_states = c.goals;
            r.expanded = c.expanded;
            r.pruned = c.pruned;
        }
        r.memory_bytes = m_store.bytes() + m_loc.capacity() * sizeof(u32);
        if (m_o.fingerprint)
        {
            std::vector<u64> fps(m_T, 0);
            const u64 N = m_layer_hi;
            m_team.run(
                [&](u32 t)
                {
                    auto [a, b] = Team::slice(N, t, m_T);
                    u64 x = 0;
                    for (u64 id = a; id < b; ++id)
                        x ^= brfs_fingerprint_term(id, m_task.canonical_hash(m_store.record(m_loc[id])));
                    fps[t] = x;
                });
            for (u64 x : fps)
                r.fingerprint ^= x;
        }
        u32 maxw = 0;
        for (u64 id = m_layer_hi > 64 ? m_layer_hi - 64 : 0; id < m_layer_hi; ++id)
            maxw = std::max(maxw, m_store.record(m_loc[id]).nw);
        r.words = maxw;
        return r;
    }

private:
    void work(u32 t)
    {
        u64 lo = m_pend_lo[t], hi = m_pend_hi[t];
        for (;;)
        {
            if (lo >= hi)
            {
                if (m_store.wants_rehash() || m_stop.load(std::memory_order_relaxed) ||
                    m_halt.load(std::memory_order_relaxed))
                    break;
                const u64 c = m_chunk_ctr.fetch_add(1, std::memory_order_relaxed);
                lo = m_layer_lo + c * m_chunk;
                if (lo >= m_layer_hi)
                    break;
                hi = std::min(m_layer_hi, lo + m_chunk);
            }
            if (!m_ws[t].paused)
            {
                if (lo > m_bound.load(std::memory_order_relaxed))  // past the settled stop: the chunk's rest is not needed
                {
                    lo = hi;
                    continue;
                }
                m_ws[t].cur.store(lo, std::memory_order_seq_cst);
            }
            if (m_ws[t].paused ? m_halt.load(std::memory_order_relaxed) != 0 : !keep_going(t))
                break;
            if (!expand(t, lo))
                break;  // paused for a rehash: state lo resumes after it, then the rest of [lo, hi)
            ++lo;
            if (m_store.wants_rehash())
                break;
        }
        m_pend_lo[t] = lo;
        m_pend_hi[t] = hi;
    }

    /// The plan to state `goal`, on the calling thread: every state's discoverer key names its parent and the index of
    /// the transition among the parent's successors, which are generated again in the same order.
    std::vector<Action> plan_to(u64 goal)
    {
        Successors& succ = *m_ws[0].succ;  // member 0 is the calling thread
        std::vector<Action> plan;
        for (u64 v = goal; v != 0;)
        {
            const u64 key = m_store.key(m_loc[v]);
            const u64 parent = key >> 24;
            const u32 k = static_cast<u32>(key & 0xFFFFFFULL);
            succ.prepare(m_store.record(m_loc[parent]));
            u32 i = 0;
            succ.generate<false>(
                [&](u32 s, const ObjectId* b, const Delta&)
                {
                    if (i++ != k)
                        return true;
                    plan.push_back(action_of(succ, s, b));
                    return false;
                },
                m_o.witness_pruning, m_o.canonical_order);
            v = parent;
        }
        std::reverse(plan.begin(), plan.end());
        return plan;
    }

    /// Thread t, before an expansion: the time, the token and its observer's on_progress (checked every few
    /// expansions); false once one of them, or another thread, stopped the search.
    bool keep_going(u32 t)
    {
        ThreadState& w = m_ws[t];
        if (m_halt.load(std::memory_order_relaxed))
            return false;
        // the max_expanded-th expansion ends the claims; the chunks claimed run to their end and settle() stops the
        // result where the single-threaded search stops
        if (m_o.max_expanded != ~u64{0} && m_expansions.fetch_add(1, std::memory_order_seq_cst) + 1 >= m_o.max_expanded)
            stop_at_frontier();
        if ((w.tick++ & 7) == 0)
        {
            if (m_ctl.timed() && Clock::now() >= m_ctl.deadline())
                return halt(search::SearchStatus::OutOfTime);
            if (m_o.cancel.requested())
                return halt(search::SearchStatus::Cancelled);
        }
        if (w.obs && w.expanded >= w.next_progress)
        {
            w.next_progress = w.expanded + std::max<u64>(1, m_o.progress_interval);
            if (!w.obs->on_progress(m_ctl.statistics(w.expanded, w.generated, 0)))
                return halt(search::SearchStatus::Cancelled);
        }
        return true;
    }

    /// After an event: whether a thread still has an expansion the result can need (a paused one, or a claimed
    /// state up to m_bound).
    [[nodiscard]] bool needed_work() const
    {
        const u64 bound = m_bound.load(std::memory_order_relaxed);
        for (u32 t = 0; t < m_T; ++t)
            if (m_ws[t].paused || (m_pend_lo[t] < m_pend_hi[t] && m_pend_lo[t] <= bound))
                return true;
        return false;
    }

    /// No state past id needs an expansion (the stop of the single-threaded order is at or before it).
    void lower_bound(u64 id)
    {
        u64 b = m_bound.load(std::memory_order_relaxed);
        while (id < b && !m_bound.compare_exchange_weak(b, id, std::memory_order_relaxed))
        {
        }
    }

    /// A budget event (max_states, max_expanded): the claims end, and no state past the largest one a thread is
    /// expanding is needed. Every state a thread expanded or began is at most its `cur` (published before its
    /// expansions are counted, both sequentially consistent), so the states up to that bound hold the
    /// single-threaded stop.
    void stop_at_frontier()
    {
        u64 frontier = 0;
        for (const ThreadState& w : m_ws)
            frontier = std::max(frontier, w.cur.load(std::memory_order_seq_cst));
        lower_bound(frontier);
        m_stop.store(true, std::memory_order_relaxed);
    }

    bool halt(search::SearchStatus why)
    {
        u8 none = 0;
        m_halt.compare_exchange_strong(none, static_cast<u8>(static_cast<u8>(why) + 1), std::memory_order_relaxed);
        return false;
    }

    /// Expands state `id`, or resumes its paused expansion; false if it paused (again) because the store wants a
    /// rehash.
    bool expand(u32 t, u64 id)
    {
        ThreadState& w = m_ws[t];
        Successors& succ = *w.succ;
        const StateView rec = m_store.record(m_loc[id]);  // records never move
        succ.prepare(rec);
        const u64 i = id - m_layer_lo;
        const u64 generated = w.generated, pruned = w.pruned;
        bool done;
        if (w.paused)
            done = generate(t, id, rec, w.resume_schema, w.resume_first, w.resume_at);
        else
        {
            const bool goal = is_goal(m_o.goal, succ, rec);
            w.goals += goal;
            m_goalf[i] = goal;
            if (goal)
            {
                u64 g = m_goal.load(std::memory_order_relaxed);
                while (id < g && !m_goal.compare_exchange_weak(g, id, std::memory_order_relaxed))
                {
                }
                if (m_o.stop_at_goal)
                {
                    lower_bound(id);
                    m_stop.store(true, std::memory_order_relaxed);
                    return true;
                }
            }
            ++w.expanded;
            if (w.obs)
                w.obs->on_expand(id, rec);
            done = generate(t, id, rec, 0, 0, 0);
        }
        m_gen[i] += static_cast<u32>(w.generated - generated);
        m_pruned[i] += static_cast<u32>(w.pruned - pruned);
        return done;
    }

    /// The counts of a layer an event stopped (a goal under stop_at_goal, max_states, max_expanded): the states the
    /// threads claimed form a prefix of the layer [m_layer_lo, ...) whose every expansion ran to its end, so the
    /// prefix holds every state the single-threaded search reaches before it stops. Walks it in id order as that
    /// search does (the budget, the goal test, the expansion, the new states in successor order) and returns its
    /// counts; m_goal_settled is the first goal state it expands. `before`: the counts at the layer's start,
    /// `stored`: the states then.
    Counts settle(const Counts& before, u64 stored)
    {
        const u64 lo = m_layer_lo, L = stored - lo;
        finalize_layer(true, false);  // the new states of each parent, in successor order (m_offv, m_tmp)
        Counts c = before;
        c.states = stored;
        const u64 claimed = std::min(L, m_chunk_ctr.load(std::memory_order_relaxed) * m_chunk);
        const bool bounded = m_o.max_states != ~u64{0};
        bool stopped = false;
        for (u64 i = 0; i < claimed && !stopped; ++i)
        {
            const u64 id = lo + i;
            if (c.expanded >= m_o.max_expanded)
            {
                c.out_of_states = stopped = true;
                break;
            }
            if (m_goalf[i])
            {
                ++c.goals;
                if (m_goal_settled == ~u64{0})
                    m_goal_settled = id;
                if (m_o.stop_at_goal)
                    break;
            }
            ++c.expanded;
            const u64 fresh = m_offv[i + 1] - m_offv[i];
            if (bounded && c.states + fresh >= m_o.max_states)
            {
                // the state that fills the store ends the expansion at its transition
                const u32 last = static_cast<u32>(m_tmp[m_offv[i] + (m_o.max_states - c.states) - 1] >> 32);
                const auto [generated, pruned] = transitions_until(id, last);
                c.generated += generated;
                c.pruned += pruned;
                c.states = m_o.max_states;
                c.out_of_states = stopped = true;
                break;
            }
            c.generated += m_gen[i];
            c.pruned += m_pruned[i];
            c.states += fresh;
        }
        if (!stopped && !(m_o.stop_at_goal && m_goal_settled != ~u64{0}))
        {
            // the claimed states ended with the budget (max_expanded): the next expansion, if there is a state left,
            // is the one the budget refuses
            const bool more = claimed < L || c.states > stored;
            c.out_of_states = more && c.expanded >= m_o.max_expanded;
            c.exhausted = !more;
        }
        return c;
    }

    /// The transitions of state `id` up to and including transition `last` (its index among the state's
    /// successors), and the blocked ones among them, on the calling thread.
    std::pair<u64, u64> transitions_until(u64 id, u32 last)
    {
        Successors& succ = *m_ws[0].succ;  // member 0 is the calling thread
        const StateView rec = m_store.record(m_loc[id]);
        succ.prepare(rec);
        std::vector<u64>& next = m_ws[0].next;
        u64 k = 0, pruned = 0;
        succ.generate<true>(
            [&](u32, const ObjectId*, const Delta& d)
            {
                const u32 nn = apply_delta(rec.w, rec.nw, d, next);
                pruned += m_ctl.blocked(next.data(), nn, d.num, m_task.numeric_words());
                return k++ != last;
            },
            m_o.witness_pruning, m_o.canonical_order);
        return {k, pruned};
    }

    /// The successors of the prepared state `id` from successor `next` on (of schema `first_schema`, whose first
    /// successor has index `k`): every successor gets the discoverer key (id, its index), whatever the pauses. False
    /// if the store wants a rehash before all of them are inserted: the expansion pauses at the next one.
    bool generate(u32 t, u64 id, const StateView& rec, u32 first_schema, u32 k, u32 next)
    {
        ThreadState& w = m_ws[t];
        Successors& succ = *w.succ;
        w.paused = false;
        u32 schema = ~u32{0};
        const bool bounded = m_o.max_states != ~u64{0};
        succ.generate<true>(
            [&](u32 s, const ObjectId* b, const Delta& d)
            {
                if (s != schema)
                {
                    schema = s;
                    w.resume_first = k;
                }
                if (k < next)  // inserted before the pause
                {
                    ++k;
                    return true;
                }
                if (m_halt.load(std::memory_order_relaxed))
                    return false;
                if (m_store.wants_rehash())
                {
                    w.paused = true;
                    w.resume_schema = s;
                    w.resume_at = k;
                    return false;
                }
                if (++w.transitions == search::k_check_transitions)
                {
                    w.transitions = 0;
                    if (m_ctl.timed() && Clock::now() >= m_ctl.deadline())
                        return halt(search::SearchStatus::OutOfTime);
                    if (m_o.cancel.requested())
                        return halt(search::SearchStatus::Cancelled);
                }
                const u32 kk = k++;
                const u32 nn = apply_delta(rec.w, rec.nw, d, w.next);
                if (m_ctl.blocked(w.next.data(), nn, d.num, m_task.numeric_words()))
                {
                    ++w.generated;
                    ++w.pruned;
                    if (w.obs)
                    {
                        const Action a = action_of(succ, s, b);
                        const StateView v{w.next.data(), nn, d.num, m_task.numeric_words()};
                        w.obs->on_generate(id, a, ~u64{0}, v, false);
                        w.obs->on_prune(id, a, v);
                    }
                    return true;
                }
                const bool fresh = m_store.insert(t, w.next.data(), nn, (id << 24) | kk, d.num).second;
                ++w.generated;
                if (w.obs)  // ids are assigned when the layer ends
                    w.obs->on_generate(id, action_of(succ, s, b), ~u64{0},
                                       {w.next.data(), nn, d.num, m_task.numeric_words()}, fresh);
                // the layer's new states reach max_states: the claims end, the expansions claimed run to their end
                // (settle() stops the result at the state that fills the store in the single-threaded order)
                if (fresh && bounded &&
                    m_layer_hi + m_layer_new.fetch_add(1, std::memory_order_seq_cst) + 1 >= m_o.max_states)
                {
                    stop_at_frontier();
                    if (m_T == 1)
                        return false;  // one thread expands in id order: this is the state that fills the store
                }
                return true;
            },
            m_o.witness_pruning, m_o.canonical_order, first_schema);
        if (k >= (u32{1} << 24))
            throw std::length_error("mymyr brfs: more than 2^24 successors of one state");
        return !w.paused;
    }

    /// Gives the layer's new states their ids: in (parent id, successor index) order when `by_key`, else in (thread,
    /// local index) order. Without `assign` only the order by key (m_offv, m_tmp; settle) is computed: the layer stays
    /// the current one.
    void finalize_layer(bool by_key, bool assign = true)
    {
        u64 total = 0;
        const u32 T = m_T;
        if (!by_key)
        {
            // per-thread ranges: ids in (thread, local index) order; independent of nothing
            for (u32 t = 0; t < T; ++t)
            {
                m_partial[t] = total;
                total += m_store.local_size(t) - m_store.layer_start(t);
            }
            m_loc.resize(m_layer_hi + total);
            m_team.run(
                [&](u32 t)
                {
                    u64 base = m_layer_hi + m_partial[t];
                    for (u32 li = m_store.layer_start(t); li < m_store.local_size(t); ++li)
                        m_loc[base++] = m_store.make_handle(t, li);
                });
        }
        else
        {
            // deterministic: counting sort by discoverer (parent id), then by successor index within a parent
            const u64 L = m_layer_hi - m_layer_lo;
            if (m_cursor_cap < L + 1)
            {
                m_cursor_cap = std::max<u64>(L + 1, m_cursor_cap * 2);
                m_cursor.reset(new std::atomic<u32>[m_cursor_cap]);
                m_offv.resize(m_cursor_cap + 1);
            }
            m_team.run(
                [&](u32 t)
                {
                    auto [a, b] = Team::slice(L, t, T);
                    for (u64 i = a; i < b; ++i)
                        m_cursor[i].store(0, std::memory_order_relaxed);
                });
            m_team.run(
                [&](u32 t)
                {
                    for (u32 li = m_store.layer_start(t); li < m_store.local_size(t); ++li)
                        m_cursor[(m_store.key(m_store.make_handle(t, li)) >> 24) - m_layer_lo].fetch_add(1, std::memory_order_relaxed);
                });
            m_team.run(
                [&](u32 t)
                {
                    auto [a, b] = Team::slice(L, t, T);
                    u64 s = 0;
                    for (u64 i = a; i < b; ++i)
                        s += m_cursor[i].load(std::memory_order_relaxed);
                    m_partial[t] = s;
                });
            for (u32 t = 0; t < T; ++t)
            {
                const u64 s = m_partial[t];
                m_partial[t] = total;
                total += s;
            }
            if (m_tmp.size() < total)
                m_tmp.resize(total + total / 2);
            if (assign)
                m_loc.resize(m_layer_hi + total);
            m_team.run(
                [&](u32 t)
                {
                    auto [a, b] = Team::slice(L, t, T);
                    u64 run = m_partial[t];
                    for (u64 i = a; i < b; ++i)
                    {
                        const u32 c = m_cursor[i].load(std::memory_order_relaxed);
                        m_offv[i] = static_cast<u32>(run);
                        m_cursor[i].store(static_cast<u32>(run), std::memory_order_relaxed);
                        run += c;
                    }
                    if (t == T - 1)
                        m_offv[L] = static_cast<u32>(run);
                });
            m_team.run(
                [&](u32 t)
                {
                    for (u32 li = m_store.layer_start(t); li < m_store.local_size(t); ++li)
                    {
                        const ConcurrentStateStore::Handle h = m_store.make_handle(t, li);
                        const u64 key = m_store.key(h);
                        const u32 pos = m_cursor[(key >> 24) - m_layer_lo].fetch_add(1, std::memory_order_relaxed);
                        m_tmp[pos] = ((key & 0xFFFFFFULL) << 32) | h;
                    }
                });
            m_team.run(
                [&](u32 t)
                {
                    auto [a, b] = Team::slice(L, t, T);
                    for (u64 i = a; i < b; ++i)
                    {
                        u64* lo = m_tmp.data() + m_offv[i];
                        u64* hi = m_tmp.data() + m_offv[i + 1];
                        for (u64* x = lo + 1; x < hi; ++x)  // insertion sort: segments are tiny
                        {
                            const u64 v = *x;
                            u64* y = x;
                            while (y > lo && *(y - 1) > v)
                            {
                                *y = *(y - 1);
                                --y;
                            }
                            *y = v;
                        }
                        if (assign)
                            for (u64* x = lo; x < hi; ++x)
                                m_loc[m_layer_hi + static_cast<u64>(x - m_tmp.data())] = static_cast<u32>(*x);
                    }
                });
        }
        if (!assign)
            return;
        m_store.begin_layer();
        m_layer_lo = m_layer_hi;
        m_layer_hi += total;
        if (m_layer_hi >= (u64{1} << 40))
            throw std::length_error("mymyr brfs: more than 2^40 states");
    }

    const Task& m_task;
    const BrfsOptions& m_o;
    Control& m_ctl;
    u32 m_T;
    Team m_team;
    ConcurrentStateStore m_store;
    std::vector<ThreadState> m_ws;
    std::vector<u32> m_loc;  // id -> handle
    u64 m_layer_lo = 0, m_layer_hi = 0;
    std::atomic<u64> m_chunk_ctr{0};
    u64 m_chunk = 1;
    std::atomic<bool> m_stop{false};
    std::atomic<u64> m_goal{~u64{0}};  // the smallest id of a goal state expanded
    std::atomic<u8> m_halt{0};  // 0, or 1 + the SearchStatus that stopped the search (time, token, on_progress, states)
    std::atomic<u64> m_expansions{0};  // expansions begun, when max_expanded is finite
    std::atomic<u64> m_layer_new{0};   // new states of the layer, when max_states is finite
    std::atomic<u64> m_bound{~u64{0}};  // after an event: the last state of the layer the result can need
    u64 m_goal_settled = ~u64{0};      // the first goal state expanded, in the single-threaded order
    // per state of the layer (index id - m_layer_lo): transitions, blocked successors, goal test
    std::vector<u32> m_gen, m_pruned;
    std::vector<u8> m_goalf;
    std::vector<u64> m_pend_lo, m_pend_hi, m_partial;
    std::unique_ptr<std::atomic<u32>[]> m_cursor;
    u64 m_cursor_cap = 0;
    std::vector<u32> m_offv;
    std::vector<u64> m_tmp;
};
}  // namespace

BrfsResult brfs(const Task& task, const BrfsOptions& options)
{
    task.require_deterministic("brfs");
    u32 T = resolve_threads(options.threads);
    // a beam runs on the flat or chunked store, with the layer step for threads > 1 or a relaxed selection
    const bool ordered = options.layers.kind != search::LayerOrdering::Kind::Queue;
    const bool beam = ordered && options.layers.beam();
    const bool relaxed = beam && options.layers.beam_novelty == search::LayerOrdering::BeamNovelty::RelaxedSurvivorsOnly;
    // why a search asked for several threads runs on the calling thread alone (BrfsResult::message)
    std::string serial;
    if (beam && options.observer)
    {
        if (relaxed)
            throw std::invalid_argument("mymyr brfs: the relaxed survivors-only beam novelty cannot be combined with an observer");
        if (T > 1)
            serial = "a beam with an observer runs on the calling thread";
        T = 1;
    }
    if (ordered && !beam && T > 1)
        throw std::invalid_argument("mymyr brfs: ordered layers without a beam are single-threaded (threads == 1)");
    BrfsOptions::Store store = options.store;
    if (store == BrfsOptions::Store::Auto)
    {
        if (T > 1 && !ordered)
            store = BrfsOptions::Store::Concurrent;
        else
        {
            // Flat for W <= 8 words, Chunked above (the width: frozen W, else the width lazy slots may grow to;
            // numeric tasks count the whole row [bits | slots])
            const u32 w = task.atoms().frozen() ? task.words() : task.max_words();
            store = w + task.numeric_words() <= 8 ? BrfsOptions::Store::Flat : BrfsOptions::Store::Chunked;
        }
    }
    if (store != BrfsOptions::Store::Concurrent && T > 1 && !beam)
        throw std::invalid_argument("mymyr brfs: the flat, chunked and compact stores are single-threaded (but for a beam)");
    if (store == BrfsOptions::Store::Concurrent && options.max_bytes != ~u64{0})
        throw std::invalid_argument(
            "mymyr brfs: max_bytes needs the flat, chunked or compact store (threads == 1, or a beam)");
    if (options.goal.kind == search::GoalSpec::Kind::Custom && (T > 1 || !options.goal.test))
        throw std::invalid_argument("mymyr brfs: a custom goal test needs threads == 1 and a test function");
    if (std::string e = search::check_layers(options.layers); !e.empty())
        throw std::invalid_argument("mymyr brfs: " + e);
    if (ordered && store != BrfsOptions::Store::Flat && store != BrfsOptions::Store::Chunked)
        throw std::invalid_argument("mymyr brfs: ordered layers need the flat or chunked store");
    BrfsResult r;
    Control ctl(task, options, options.observer);
    if (options.stop_at_goal && options.goal.kind == search::GoalSpec::Kind::Task && task.compiled().goal.unsatisfiable)
    {
        // no state is a goal (as for every search): the start state alone, nothing expanded; without stop_at_goal the
        // search still expands the whole space
        ctl.start(ctl.start_state().view());
        ctl.stop(search::SearchStatus::Unsolvable);
        r.states = 1;
        r.store = "none";
        r.fluent_slots = task.atoms().fluent_slots();
        ctl.finish(r);
        return r;
    }
    if (beam && (T > 1 || relaxed))
        r = store == BrfsOptions::Store::Flat ? run_beam<FlatStateStore>(task, options, T, ctl)
                                              : run_beam<ChunkedStateStore>(task, options, T, ctl);
    else if (store == BrfsOptions::Store::Concurrent)
    {
        // the make_worker protocol (search/control.hpp): one observer per thread, else one thread
        std::vector<std::shared_ptr<search::SearchObserver>> owned;
        std::vector<search::SearchObserver*> workers;
        if (options.observer && T > 1)
        {
            for (u32 t = 0; t < T; ++t)
            {
                owned.push_back(options.observer->make_worker(t));
                if (!owned.back())
                {
                    T = 1;
                    serial = "the observer is not parallel-safe (make_worker returned null): ran on the calling thread";
                    break;
                }
                workers.push_back(owned.back().get());
            }
        }
        if (options.observer && T == 1)
            workers.assign(1, options.observer);
        ParallelBrfs search(task, options, T, ctl, workers);
        r = search.run();
    }
    else
    {
        const WorkspaceLease lease = task.workspace();
        Successors& succ = lease->successors();
        switch (store)
        {
            case BrfsOptions::Store::Flat:
                r = ordered ? (options.observer ? run_flat<true, true>(task, options, succ, ctl)
                                                : run_flat<true, false>(task, options, succ, ctl))
                            : (options.observer ? run_flat<false, true>(task, options, succ, ctl)
                                                : run_flat<false, false>(task, options, succ, ctl));
                break;
            case BrfsOptions::Store::Chunked:
                r = ordered ? (options.observer ? run_chunked<true, true>(task, options, succ, ctl)
                                                : run_chunked<true, false>(task, options, succ, ctl))
                            : (options.observer ? run_chunked<false, true>(task, options, succ, ctl)
                                                : run_chunked<false, false>(task, options, succ, ctl));
                break;
            default:
                r = options.observer ? run_compact<true>(task, options, succ, ctl)
                                     : run_compact<false>(task, options, succ, ctl);
                break;
        }
    }
    if (r.solved)
    {
        // the cost under the task's metric and the goal state, by replaying the plan from the start state
        const WorkspaceLease lease = task.workspace();
        Successors& succ = lease->successors();
        r.cost = search::detail::PlanCost(task).apply(succ, ctl.start_state(), r.plan);
        State s = ctl.start_state();
        for (const Action& a : r.plan)
            s = succ.apply(s.view(), a.label());
        r.goal_state = std::move(s);
    }
    r.fluent_slots = task.atoms().fluent_slots();
    if (!serial.empty())
        r.message = r.message.empty() ? serial : serial + "; " + r.message;
    ctl.finish(r);
    return r;
}
}  // namespace mymyr
