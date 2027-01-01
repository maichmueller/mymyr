// Searches of a batch on the host (include/mymyr/rl/batch_search.hpp). The searches of a step share the expansion; the
// rows of one search are handled one after the other in row order, the searches in parallel.

#include "mymyr/rl/batch_search.hpp"

#include "mymyr/rl/row_status.hpp"
#include "mymyr/rl/tree_search.hpp"
#include "mymyr/search/search_tree.hpp"
#include "mymyr/successor/successors.hpp"
#include "mymyr/task/task.hpp"
#include "mymyr/task/workspace.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <functional>
#include <limits>
#include <stdexcept>
#include <utility>

namespace mymyr::rl
{
using namespace batch_search;
using search::SearchStatus;
using search::TreeNodeFlag;

static_assert(k_node_expanded == static_cast<u8>(TreeNodeFlag::Expanded) &&
              k_node_goal == static_cast<u8>(TreeNodeFlag::Goal) &&
              k_node_skipped == static_cast<u8>(TreeNodeFlag::Skipped));

namespace
{
constexpr u64 k_no_limit = ~u64{0};

[[noreturn]] void refuse(const std::string& what) { throw std::invalid_argument("mymyr: BatchSearch: " + what); }
[[noreturn]] void refuse_tree(const std::string& what) { throw std::invalid_argument("mymyr: TreeSearch: " + what); }

/// An entry of the order that a selection walks.
struct Entry
{
    enum class Kind : u8
    {
        State,  // a state that the selection can take
        Deep,   // a state of the depth limit: passed, not expanded
        Stale,  // an open-list entry that a cheaper path replaced: passed
    };
    Key key;
    u32 node = 0;
    u32 stale = 0;  // Kind::Stale: its place in the stale arrays
    Kind kind = Kind::State;
};
[[nodiscard]] bool before(const Entry& a, const Entry& b) noexcept { return a.key < b.key; }

/// The buffers of one thread's selections.
struct Selection
{
    std::vector<Entry> states, passed;
    std::vector<u32> removed;
};
}  // namespace

struct HostBatchSearch::Impl
{
    TaskSuitePtr suite;
    BatchSearchConfig c;
    std::shared_ptr<ThreadPool> pool;
    std::unique_ptr<StepCosts> costs;  // null: unit costs
    ExpandScratch scratch;
    std::vector<Selection> selections;  // per thread of the pool
    u32 W = 0, NN = 0, R = 0, L = 0;
    u64 H = 0;
    bool path_costs = false, cheaper = false, stale = false, iw = false;
    bool tree = false;
    tree_search::Params params;  // tree search

    /// The arrays of search b.
    struct Search
    {
        const Impl& m;
        const BatchSearchArrays& a;
        u32 b;

        [[nodiscard]] u32& word(u32 w) const noexcept { return a.control[usize{b} * k_control_words + w]; }
        [[nodiscard]] bool running() const noexcept { return word(k_status) == k_running_status; }
        [[nodiscard]] usize at(u32 node) const noexcept { return usize{b} * m.c.max_states + node; }
        [[nodiscard]] u64* row(u32 node) const noexcept { return a.states + at(node) * m.R; }
        [[nodiscard]] usize slot(u32 k) const noexcept { return usize{b} * m.c.width + k; }
        [[nodiscard]] u32 instance() const noexcept { return static_cast<u32>(a.task_ids[b]); }
        void finish(SearchStatus s) const noexcept
        {
            // the host searches drop the transitions of a round that a budget stops, so its reopenings do not count
            if (s == SearchStatus::OutOfStates)
                word(k_reopened) = word(k_round_reopened);
            word(k_status) = status_code(s);
        }
        void solve(u32 node) const noexcept
        {
            word(k_goal_node) = node;
            finish(SearchStatus::Solved);
        }
        void fail(Failure why) const noexcept
        {
            word(k_reason) = static_cast<u32>(why);
            finish(SearchStatus::Failed);
        }
    };

    /// f(b, thread) for every b in [0, n), on the pool.
    template<class F>
    void each(u32 n, F&& f)
    {
        if (!pool || pool->size() == 1 || n < 2)
        {
            for (u32 b = 0; b < n; ++b)
                f(b, 0u);
            return;
        }
        std::atomic<u32> next{0};
        pool->run(
            [&](u32 t)
            {
                for (u32 b; (b = next.fetch_add(1, std::memory_order_relaxed)) < n;)
                    f(b, t);
            });
    }

    [[nodiscard]] f64 step_cost(u32 instance, i32 schema, const i32* binding) const noexcept
    {
        if (!costs)
            return 1;
        return costs->of(instance).step_cost(static_cast<u32>(schema), reinterpret_cast<const ObjectId*>(binding));
    }

    /// The end of the states that a round of state scores values: GBFS with a goal ends at it, so it values only the
    /// states before the goal, as search::gbfs does.
    [[nodiscard]] u32 valued_end(const Search& s) const noexcept
    {
        const u32 goal = s.word(k_goal_node);
        return c.algorithm == Algorithm::Gbfs && static_cast<i32>(goal) >= 0 ? goal : s.word(k_nodes);
    }

    /// The slot of `row` (of hash h) in the table of a search: the one that holds it, else the empty one that takes it.
    [[nodiscard]] u64 find_slot(const Search& s, const u64* row, u64 h) const noexcept
    {
        const u64* table = s.a.table + usize{s.b} * H;
        u64 slot = h & (H - 1);
        for (; table[slot]; slot = (slot + 1) & (H - 1))
        {
            if ((table[slot] ^ h) >> 32)
                continue;
            if (std::memcmp(s.row(static_cast<u32>(table[slot]) - 1), row, usize{R} * sizeof(u64)) == 0)
                break;
        }
        return slot;
    }

    /// Counts the searches that run into batch_control.
    void count_running(const BatchSearchArrays& a) const noexcept
    {
        u32 n = 0;
        for (u32 b = 0; b < a.searches; ++b)
            n += a.control[usize{b} * k_control_words + k_status] == k_running_status;
        a.batch_control[k_running] = n;
    }

    /// Whether row r of the expansion satisfies the goal of the search (its masks, else its instance's).
    [[nodiscard]] bool goal_of(const Search& s, u32 r) const noexcept
    {
        if (!s.a.has_goals[s.b])
            return s.a.succ_goal[r] != 0;
        const u64* row = s.a.succ + usize{r} * R;
        const u64* pos = s.a.goal_pos + usize{s.b} * W;
        const u64* neg = s.a.goal_neg + usize{s.b} * W;
        for (u32 w = 0; w < W; ++w)
            if ((row[w] & pos[w]) != pos[w] || (row[w] & neg[w]))
                return false;
        return true;
    }

    // IW
    [[nodiscard]] bool expandable(const Search& s, u32 node) const noexcept
    {
        const usize n = s.at(node);
        return !(s.a.pruned && s.a.pruned[n]) && static_cast<u32>(s.a.depth[n]) < c.max_depth;
    }
    /// Pops the nodes before `end` that are not popped: none of them is expanded.
    void skip_to(const Search& s, u32 end) const noexcept
    {
        u32& popped = s.word(k_pending);
        for (u32 node = popped; node < end; ++node)
            s.a.flags[s.at(node)] |= k_node_skipped;
        s.word(k_expanded) += end - std::min(popped, end);
        popped = std::max(popped, end);
    }
    // tree search
    [[nodiscard]] tree_search::Tree tree_of(const BatchSearchArrays& a, u32 b) const noexcept { return {params, a, b}; }
    void init_tree(const Search& s, const BatchSearchStart& start, const u64* row) const noexcept;
    void advance_tree(const BatchSearchArrays& a);

    /// The rows of an expansion as tree_search::Tree::insert takes them.
    struct TreeRows
    {
        const Impl& m;
        const Search& s;

        [[nodiscard]] const u64* row(u32 r) const noexcept { return s.a.succ + usize{r} * m.R; }
        [[nodiscard]] i32 schema(u32 r) const noexcept { return s.a.succ_schema[r]; }
        [[nodiscard]] const i32* binding(u32 r) const noexcept { return s.a.succ_binding + usize{r} * m.L; }
        [[nodiscard]] bool goal(u32 r) const noexcept { return m.goal_of(s, r); }
        [[nodiscard]] f64 cost(u32 r) const noexcept { return m.step_cost(s.instance(), schema(r), binding(r)); }
    };

    /// Expands the `used` parent rows of the batch into the successor arrays.
    void expand_batch(const BatchSearchArrays& a, u32 used, bool goals);
    /// The batch of parents of the first `fit` of the `used` expanded rows: everything past them is zero.
    void close_parents(const BatchSearchArrays& a, u32 used, u32 fit) const;

    void select_nodes(const Search& s) const noexcept;
    void expand_node(const Search& s, u32 p) const noexcept;

    void push_stale(const Search& s, u32 node) const noexcept;
    void select(const Search& s, Selection& buf) const;
    void commit(const Search& s, Selection& buf) const;
    void expand_parent(const Search& s, u32 p, const f32* values) const noexcept;
    void cheapest_actions(const Search& s, u32 p, u32 first, u32 done, const f32* values) const noexcept;
    /// Row `at` of the batch of valued states or of parents, of which `rows` are live: pads the rest.
    void pad_batch(const BatchSearchArrays& a, u64* states, i32* ids, i32* search, u32 rows, u32 capacity) const
    {
        if (rows >= capacity)
            return;
        u64* pad = states + usize{rows} * R;
        suite->initial_row(a.pad_instance, pad, W, NN);
        for (u32 i = rows; i < capacity; ++i)
        {
            if (i > rows)
                std::copy_n(pad, R, states + usize{i} * R);
            ids[i] = static_cast<i32>(a.pad_instance);
            search[i] = -1;
        }
    }
};

/// Keeps the entry that node had before the relaxation that is about to replace it. When the array is full, the entry
/// with the largest g is given up.
void HostBatchSearch::Impl::push_stale(const Search& s, u32 node) const noexcept
{
    const u32 N = c.max_states;
    const usize first = usize{s.b} * N;
    u32 i = s.word(k_stale);
    if (i == N)
    {
        i = 0;
        for (u32 j = 1; j < N; ++j)
            if (s.a.stale_g[first + j] > s.a.stale_g[first + i])
                i = j;
        if (s.a.g[s.at(node)] >= s.a.stale_g[first + i])
            return;
    }
    else
        ++s.word(k_stale);
    s.a.stale_g[first + i] = s.a.g[s.at(node)];
    s.a.stale_seq[first + i] = s.a.seq[s.at(node)];
    s.a.stale_node[first + i] = static_cast<i32>(node);
}

/// The next frontier of a search whose round is complete, or its end.
void HostBatchSearch::Impl::select(const Search& s, Selection& buf) const
{
    const BatchSearchArrays& a = s.a;
    const u32 K = c.width, nodes = s.word(k_nodes), expanded = s.word(k_expanded);
    s.word(k_round_reopened) = s.word(k_reopened);
    // the expansions that max_expanded leaves
    const u64 left = c.max_expanded > expanded ? c.max_expanded - expanded : 0;
    buf.states.clear();
    buf.passed.clear();
    buf.removed.clear();
    u32 taken = 0;
    bool cut = false;
    auto take = [&](u32 node)
    {
        const usize n = s.at(node);
        a.frontier[s.slot(taken)] = static_cast<i32>(node);
        a.frontier_g[s.slot(taken)] = a.g[n];
        a.frontier_depth[s.slot(taken)] = a.depth[n];
        ++taken;
    };
    auto close = [&](u32 node)
    {
        u8& f = a.flags[s.at(node)];
        f = static_cast<u8>((f & ~k_status_mask) | k_closed);
    };

    if (c.algorithm == Algorithm::Beam)
    {
        for (u32 node = 0; node < nodes; ++node)
        {
            const usize n = s.at(node);
            if (!(a.flags[n] & k_candidate))
                continue;
            a.flags[n] = static_cast<u8>(a.flags[n] & ~k_candidate);
            buf.states.push_back({h_key(a.h[n], a.g[n], a.seq[n]), node});
        }
        const usize keep = std::min<usize>(K, buf.states.size());
        std::partial_sort(buf.states.begin(), buf.states.begin() + static_cast<std::ptrdiff_t>(keep), buf.states.end(),
                          before);
        // max_expanded is checked before every state of the layer, one at the depth limit too
        u64 counted = 0;
        for (usize i = 0; i < keep; ++i)
        {
            const u32 node = buf.states[i].node;
            if (counted >= left)
            {
                cut = true;
                break;
            }
            close(node);
            if (static_cast<u32>(a.depth[s.at(node)]) >= c.max_depth)
                continue;
            take(node);
            ++counted;
        }
    }
    else
    {
        const bool astar = c.algorithm == Algorithm::Astar;
        const f64 g0 = a.g[s.at(0)];
        Entry goal;
        bool has_goal = false;
        for (u32 node = 0; node < nodes; ++node)
        {
            const usize n = s.at(node);
            if ((a.flags[n] & k_status_mask) != k_open)
                continue;
            if (astar)
            {
                const bool is_goal = a.flags[n] & k_goal_flag;
                const Entry e{f_key(a.g[n], g0, c.weight, a.h[n], is_goal, a.seq[n]), node};
                if (!is_goal)
                    buf.states.push_back(e);
                else if (!has_goal || before(e, goal))
                {
                    goal = e;
                    has_goal = true;
                }
                continue;
            }
            const Entry e{h_key(a.h[n], a.g[n] - g0, a.seq[n]), node, 0,
                          static_cast<u32>(a.depth[n]) >= c.max_depth ? Entry::Kind::Deep : Entry::Kind::State};
            (e.kind == Entry::Kind::State ? buf.states : buf.passed).push_back(e);
        }
        if (astar && stale)
        {
            const usize first = usize{s.b} * c.max_states;
            for (u32 i = 0; i < s.word(k_stale); ++i)
            {
                const u32 node = static_cast<u32>(a.stale_node[first + i]);
                const usize n = s.at(node);
                if ((a.flags[n] & k_status_mask) == k_dead_end)  // a dead end was never in the open list
                {
                    buf.removed.push_back(i);
                    continue;
                }
                buf.passed.push_back({f_key(a.stale_g[first + i], g0, c.weight, a.h[n], false, a.stale_seq[first + i]),
                                      node, i, Entry::Kind::Stale});
            }
        }
        if (has_goal)  // a goal ends the round: only what comes before it counts
        {
            const auto after = [&](const Entry& e) { return !before(e, goal); };
            std::erase_if(buf.states, after);
            std::erase_if(buf.passed, after);
        }
        const usize sorted = std::min<usize>(K, buf.states.size());
        std::partial_sort(buf.states.begin(), buf.states.begin() + static_cast<std::ptrdiff_t>(sorted),
                          buf.states.end(), before);
        std::sort(buf.passed.begin(), buf.passed.end(), before);
        usize i = 0, p = 0;
        while (taken < K)
        {
            const bool more = i < sorted, pass = p < buf.passed.size();
            if (!more && !pass)
            {
                if (has_goal && taken == 0)
                {
                    s.solve(goal.node);
                    return;
                }
                break;
            }
            if (taken >= left)
            {
                cut = true;
                break;
            }
            if (pass && (!more || before(buf.passed[p], buf.states[i])))
            {
                const Entry& e = buf.passed[p++];
                if (e.kind == Entry::Kind::Deep)
                    close(e.node);
                else
                    buf.removed.push_back(e.stale);
                continue;
            }
            const u32 node = buf.states[i++].node;
            close(node);
            take(node);
        }
        // the passed entries leave the array, from the back so that the places of the others stay valid
        std::sort(buf.removed.begin(), buf.removed.end(), std::greater<>());
        const usize first = usize{s.b} * c.max_states;
        for (const u32 gone : buf.removed)
        {
            const u32 last = --s.word(k_stale);
            a.stale_g[first + gone] = a.stale_g[first + last];
            a.stale_seq[first + gone] = a.stale_seq[first + last];
            a.stale_node[first + gone] = a.stale_node[first + last];
        }
    }
    s.word(k_frontier_count) = taken;
    s.word(k_frontier_next) = 0;
    s.word(k_cut) = cut;
    if (taken == 0)
        s.finish(cut ? SearchStatus::OutOfStates : SearchStatus::Exhausted);
}

/// Closes the finished round of a search and opens the next one.
void HostBatchSearch::Impl::commit(const Search& s, Selection& buf) const
{
    if (s.word(k_cut))  // max_expanded ended the round: its goal, if it has one, does not count
        return s.finish(SearchStatus::OutOfStates);
    if (c.algorithm == Algorithm::Gbfs && static_cast<i32>(s.word(k_goal_node)) >= 0)
        return s.finish(SearchStatus::Solved);
    select(s, buf);
}

/// Expands parent p of the expansion batch, the next state of the search's frontier. `values`: the values of the
/// successor rows (action and policy scores), else null.
void HostBatchSearch::Impl::expand_parent(const Search& s, u32 p, const f32* values) const noexcept
{
    const BatchSearchArrays& a = s.a;
    const u32 N = c.max_states;
    const u32 next = s.word(k_frontier_next)++;
    const u32 pid = static_cast<u32>(a.frontier[s.slot(next)]);
    const f64 gp = a.frontier_g[s.slot(next)];
    const i32 child_depth = a.frontier_depth[s.slot(next)] + 1;
    ++s.word(k_expanded);
    if (s.word(k_nodes) >= N)  // the start state alone fills the store
        return s.finish(SearchStatus::OutOfStates);

    const bool beam = c.algorithm == Algorithm::Beam, astar = c.algorithm == Algorithm::Astar;
    const bool policy = c.scores == Scores::Policy, action = c.scores == Scores::Action;
    const u32 instance = s.instance();
    u64* table = a.table + usize{s.b} * H;
    // A state with more successors than the table has room for gets its first rows only, which can still fill the
    // store; the search fails after them otherwise.
    const u32 first = static_cast<u32>(a.offsets[p]), all = static_cast<u32>(a.offsets[p + 1]);
    const u32 end = static_cast<u32>(std::min<u64>(all, first + (H - N)));
    i32 beam_goal = -1;
    bool full = false, moved = false;  // the store is full; a stored state got another parent
    u32 done = first;                  // the rows [first, done) are applied
    for (u32 r = first; r < end; ++r)
    {
        const u32 seq = ++s.word(k_generated);
        if (policy && std::isinf(values[r]))  // an action of probability 0 is never taken
        {
            done = r + 1;
            continue;
        }
        const i32 schema = a.succ_schema[r];
        const i32* binding = a.succ_binding + usize{r} * L;
        const f64 cost = step_cost(instance, schema, binding);
        const f32 value = values ? values[r] : 0.0f;
        const f64 g = policy ? gp + std::max(0.0, -static_cast<f64>(value)) : gp + cost;
        if (astar && g < gp)
            return s.fail(Failure::NegativeCost);

        done = r + 1;
        const u64* row = a.succ + usize{r} * R;
        const u64 h = row_hash(row, R);
        const u64 slot = find_slot(s, row, h);
        const u32 found = static_cast<u32>(table[slot]);  // node + 1

        const u32 node = found ? found - 1 : s.word(k_nodes)++;
        const usize n = s.at(node);
        auto link = [&]
        {
            if (a.path_cost && (!found || a.parent[n] != static_cast<i32>(pid)))
                a.path_cost[n] = a.path_cost[s.at(pid)] + cost;
            a.parent[n] = static_cast<i32>(pid);
            a.schema[n] = schema;
            std::copy_n(binding, L, a.binding + n * L);
            a.index[n] = static_cast<i32>(r - first);
            a.depth[n] = child_depth;
            a.g[n] = g;
            a.seq[n] = seq;
        };

        if (!found)
        {
            std::memcpy(s.row(node), row, usize{R} * sizeof(u64));
            link();
            table[slot] = table_slot(h, node);
            if (s.word(k_nodes) >= N)  // the state that fills the store ends the search, before any goal test
            {
                full = true;
                break;
            }
            const bool goal = goal_of(s, r);
            const u8 in_order = beam ? u8{k_new | k_candidate} : k_open;
            u8 flags = goal ? k_goal_flag : u8{0};
            f32 hv = 0;
            if (policy)
                flags |= k_evaluated | in_order;
            else if (action)
            {
                hv = value;
                flags |= k_evaluated | (std::isinf(value) ? k_dead_end : in_order);
            }
            else
                flags |= in_order;  // waits for its value
            a.h[n] = hv;
            a.flags[n] = flags;
            if (goal && beam && beam_goal < 0)
                beam_goal = static_cast<i32>(node);
            if (goal && c.algorithm == Algorithm::Gbfs && static_cast<i32>(s.word(k_goal_node)) < 0)
                s.word(k_goal_node) = node;
            continue;
        }

        if (a.path_cost && a.parent[n] == static_cast<i32>(pid))
            a.path_cost[n] = std::min(a.path_cost[n], a.path_cost[s.at(pid)] + cost);
        const bool other = a.parent[n] != static_cast<i32>(pid);
        const u8 flags = a.flags[n];
        const u8 st = flags & k_status_mask;
        if (beam)
        {
            if (st != k_new || (!policy && (flags & k_candidate)))
                continue;
            if (g < a.g[n])
            {
                link();
                moved = moved || other;
            }
            else if (flags & k_candidate)
                continue;
            else
                a.seq[n] = seq;
            a.flags[n] = static_cast<u8>(flags | k_candidate);
        }
        else if (!astar)
        {
            if (!policy || (st != k_new && st != k_open) || !(g < a.g[n]))
                continue;  // GBFS does not reopen
            link();
            moved = moved || other;
            a.flags[n] = static_cast<u8>((flags & ~k_status_mask) | k_open);
        }
        else if (g < a.g[n] && (st == k_open || (st == k_closed && c.reopen)))
        {
            if (st == k_closed)
                ++s.word(k_reopened);
            else if (stale && !(flags & k_goal_flag))
                push_stale(s, node);
            link();
            a.flags[n] = static_cast<u8>((flags & ~k_status_mask) | k_open);
        }
    }
    // path_cost is what the plan costs, which takes the cheapest action between two states: a state that a later row
    // linked to this parent also takes the cost of an earlier row that did not link it
    if (moved && a.path_cost && costs)
        for (u32 r = first; r < done; ++r)
        {
            if (policy && std::isinf(values[r]))
                continue;
            const u64* row = a.succ + usize{r} * R;
            const usize n = s.at(static_cast<u32>(table[find_slot(s, row, row_hash(row, R))]) - 1);
            if (a.parent[n] == static_cast<i32>(pid))
                a.path_cost[n] = std::min(a.path_cost[n], a.path_cost[s.at(pid)] +
                                                              step_cost(instance, a.succ_schema[r],
                                                                        a.succ_binding + usize{r} * L));
        }
    if (cheaper)
        cheapest_actions(s, p, first, done, values);
    if (full)
        return s.finish(SearchStatus::OutOfStates);
    if (beam_goal >= 0 && end == all)
        s.solve(static_cast<u32>(beam_goal));
}

void HostBatchSearch::Impl::expand_batch(const BatchSearchArrays& a, u32 used, bool goals)
{
    a.offsets[0] = 0;
    if (!used)
        return;
    const StateBatchView in{a.parent_states, used, W, 0, NN};
    Expansion out;
    out.capacity = c.successors;
    out.words = W;
    out.numeric_words = NN;
    out.label_width = L;
    out.succ = a.succ;
    out.parent = a.succ_parent;
    out.schema = a.succ_schema;
    out.binding = a.succ_binding;
    out.goal = goals ? a.succ_goal : nullptr;
    out.offsets = a.offsets;
    const ExpandOptions options{.canonical_order = true, .witness_pruning = false, .validate = false};
    if (pool)
        expand(*suite, in, a.parent_ids, out, options, *pool, scratch);
    else
        expand(*suite, in, a.parent_ids, out, options);
}

void HostBatchSearch::Impl::close_parents(const BatchSearchArrays& a, u32 used, u32 fit) const
{
    const u32 written = used ? std::min(static_cast<u32>(a.offsets[used]), c.successors) : 0;
    const u32 total = static_cast<u32>(a.offsets[fit]);
    for (u32 p = fit + 1; p <= c.parents; ++p)
        a.offsets[p] = static_cast<i32>(total);
    const u32 dirty = std::max(written, a.scratch_control[0]);
    if (dirty > total)
    {
        const usize from = total, rows = dirty - total;
        std::memset(a.succ + from * R, 0, rows * R * sizeof(u64));
        std::memset(a.succ_schema + from, 0, rows * sizeof(i32));
        std::memset(a.succ_binding + from * L, 0, rows * L * sizeof(i32));
        std::memset(a.succ_parent + from, 0, rows * sizeof(i32));
        std::memset(a.succ_goal + from, 0, rows);
    }
    a.scratch_control[0] = total;
    pad_batch(a, a.parent_states, a.parent_ids, a.parent_search, fit, c.parents);
    a.count[0] = static_cast<i32>(fit);
    a.batch_control[k_rows] = fit;
    count_running(a);
}

/// Tree search: the root alone, waiting for its expansion.
void HostBatchSearch::Impl::init_tree(const Search& s, const BatchSearchStart& start, const u64* row) const noexcept
{
    const BatchSearchArrays& a = s.a;
    const tree_search::Tree t = tree_of(a, s.b);
    const usize first = t.node_at(0), used = s.word(k_nodes);
    const usize edge = t.edge_at(0), edges = s.word(tree_search::control::k_edges);
    auto clear = [](auto* array, usize from, usize rows, usize per)
    {
        if (rows)
            std::memset(array + from * per, 0, rows * per * sizeof(*array));
    };
    clear(a.states, first, used, R);
    clear(a.parent, first, used, 1);
    clear(a.index, first, used, 1);
    clear(a.schema, first, used, 1);
    clear(a.binding, first, used, L);
    clear(a.depth, first, used, 1);
    clear(a.flags, first, used, 1);
    clear(a.node_hash, first, used, 1);
    clear(a.node_edge, first, used, 1);
    clear(a.reward, first, used, 1);
    clear(a.visits, first, used, 1);
    clear(a.returns, first, used, 1);
    clear(a.raw_value, first, used, 1);
    clear(a.first_edge, first, used, 1);
    clear(a.num_edges, first, used, 1);
    clear(a.edge_states, edge, edges, R);
    clear(a.edge_schema, edge, edges, 1);
    clear(a.edge_binding, edge, edges, L);
    clear(a.edge_logit, edge, edges, 1);
    clear(a.edge_reward, edge, edges, 1);
    clear(a.edge_child, edge, edges, 1);
    clear(a.edge_flags, edge, edges, 1);
    clear(a.edge_gumbel, edge, edges, 1);
    std::memset(&s.word(k_status), 0, k_control_words * sizeof(u32));
    a.seeds[s.b] = a.env_ids[s.b] = a.draws[s.b] = 0;
    a.noise[s.b] = 0;

    std::copy_n(row, R, t.node_row(0));
    a.node_hash[first] = start.hash;
    a.parent[first] = a.index[first] = a.schema[first] = a.node_edge[first] = -1;
    std::fill_n(a.binding + first * L, L, -1);
    a.flags[first] = static_cast<u8>(start.flags);
    s.word(k_nodes) = 1;
    s.word(k_goal_node) = static_cast<u32>(start.goal_node);
    s.word(tree_search::control::k_flat) = tree_search::k_flat_exponent;
    s.word(k_status) = start.status;
    t.set_leaf(start.status == k_running_status ? tree_search::k_root_leaf : tree_search::k_no_leaf);
}

void HostBatchSearch::Impl::advance_tree(const BatchSearchArrays& a)
{
    const u32 n = a.searches;
    each(n,
         [&](u32 b, u32)
         {
             const tree_search::Tree t = tree_of(a, b);
             if (t.running() && t.leaf() == tree_search::k_no_leaf)
                 t.select();
         });

    // one row per search that waits for an expansion, in the order of the searches
    u32 used = 0;
    bool own_goals = false;
    for (u32 b = 0; b < n; ++b)
    {
        const Search s{*this, a, b};
        const bool waits = s.running() && tree_of(a, b).leaf() != tree_search::k_no_leaf;
        s.word(k_batch_begin) = used;
        s.word(k_batch_take) = waits;
        used += waits;
        own_goals = own_goals || (waits && !a.has_goals[b]);
    }
    each(n,
         [&](u32 b, u32)
         {
             const Search s{*this, a, b};
             if (!s.word(k_batch_take))
                 return;
             const tree_search::Tree t = tree_of(a, b);
             const u32 p = s.word(k_batch_begin);
             const i32 leaf = t.leaf();
             const u64* row = leaf == tree_search::k_root_leaf ? t.node_row(0) : t.edge_row(static_cast<u32>(leaf));
             std::memcpy(a.parent_states + usize{p} * R, row, usize{R} * sizeof(u64));
             a.parent_ids[p] = a.task_ids[b];
             a.parent_search[p] = static_cast<i32>(b);
         });

    expand_batch(a, used, own_goals);
    u32 fit = 0;
    while (fit < used && static_cast<u32>(a.offsets[fit + 1]) <= c.successors)
        ++fit;
    for (u32 b = 0; b < n; ++b)
    {
        const Search s{*this, a, b};
        const u32 p = s.word(k_batch_begin);
        if (!s.word(k_batch_take) || p < fit)
            continue;
        s.word(k_batch_take) = 0;
        // alone, a state whose successors do not fit never will; else it waits for the next step
        if (p != 0 || static_cast<u32>(a.offsets[1]) <= c.successors)
            continue;
        const tree_search::Tree t = tree_of(a, b);
        if (t.leaf() == tree_search::k_root_leaf && (a.flags[t.node_at(0)] & tree_search::k_root_goal))
            t.end_goal_start(static_cast<u32>(a.offsets[1]));
        else
            t.fail(Failure::Successors);
    }
    close_parents(a, used, fit);
}

/// IW: the next nodes of a search that runs and whose selected nodes are all expanded, or its end.
void HostBatchSearch::Impl::select_nodes(const Search& s) const noexcept
{
    const i32 goal = static_cast<i32>(s.word(k_goal_node));
    const bool cut_at_goal = c.stop_at_goal && goal >= 0;
    const u32 cut = cut_at_goal ? static_cast<u32>(goal) : s.word(k_nodes);
    u32 taken = 0;
    for (u32 node = s.word(k_pending); node < cut && taken < c.width; ++node)
        if (expandable(s, node))
            s.a.frontier[s.slot(taken++)] = static_cast<i32>(node);
    s.word(k_frontier_count) = taken;
    s.word(k_frontier_next) = 0;
    if (taken)
        return;
    skip_to(s, cut);
    s.finish(cut_at_goal ? SearchStatus::Solved : SearchStatus::Exhausted);
}

/// IW: expands parent p of the expansion batch, the next selected node of the search.
void HostBatchSearch::Impl::expand_node(const Search& s, u32 p) const noexcept
{
    const BatchSearchArrays& a = s.a;
    const u32 N = c.max_states;
    const u32 v = static_cast<u32>(a.frontier[s.slot(s.word(k_frontier_next)++)]);
    skip_to(s, v);
    s.word(k_pending) = v + 1;
    ++s.word(k_expanded);
    a.flags[s.at(v)] |= k_node_expanded;
    const bool root = v == 0 && c.root_successors;
    u64* seen = a.seen + usize{s.b} * W;
    u64* table = root ? a.table + usize{s.b} * H : nullptr;
    // a start with more successors than the table has room for gets its first rows only (expand_parent)
    const u32 first = static_cast<u32>(a.offsets[p]), all = static_cast<u32>(a.offsets[p + 1]);
    const u32 end = root ? static_cast<u32>(std::min<u64>(all, first + (H - N))) : all;
    for (u32 r = first; r < end; ++r)
    {
        ++s.word(k_generated);
        const u64* row = a.succ + usize{r} * R;
        bool novel = false;
        for (u32 w = 0; w < W && !novel; ++w)
            novel = (row[w] & ~seen[w]) != 0;
        u64 h = 0, slot = 0;
        if (root)
        {
            h = row_hash(row, R);
            slot = find_slot(s, row, h);
            if (table[slot])
                continue;
        }
        else if (!novel)
            continue;
        if (s.word(k_nodes) >= N)  // the start fills the store
            return s.finish(SearchStatus::OutOfStates);
        const u32 node = s.word(k_nodes)++;
        const usize n = s.at(node);
        std::memcpy(s.row(node), row, usize{R} * sizeof(u64));
        a.parent[n] = static_cast<i32>(v);
        a.schema[n] = a.succ_schema[r];
        std::copy_n(a.succ_binding + usize{r} * L, L, a.binding + n * L);
        a.index[n] = static_cast<i32>(r - first);
        a.depth[n] = a.depth[s.at(v)] + 1;
        if (root)
        {
            table[slot] = table_slot(h, node);
            a.pruned[n] = !novel;
        }
        for (u32 w = 0; w < W; ++w)
            seen[w] |= row[w];
        const bool goal = goal_of(s, r);
        a.flags[n] = goal ? k_node_goal : u8{0};
        if (goal && static_cast<i32>(s.word(k_goal_node)) < 0)
            s.word(k_goal_node) = node;
        if (s.word(k_nodes) >= N)  // the node that fills the store ends the search
            return s.finish(SearchStatus::OutOfStates);
    }
}

/// `cheaper` of the nodes that parent p (rows [first, done)) is the parent of: 0 where the recorded action has their
/// path_cost, else 1 + the position of the first row that has it.
void HostBatchSearch::Impl::cheapest_actions(const Search& s, u32 p, u32 first, u32 done,
                                             const f32* values) const noexcept
{
    const BatchSearchArrays& a = s.a;
    const i32 pid = a.frontier[s.slot(s.word(k_frontier_next) - 1)];
    const u64* table = a.table + usize{s.b} * H;
    // every row of nonzero probability of the parent, with the node that it leads to
    auto each_row = [&](auto&& f)
    {
        for (u32 r = first; r < done; ++r)
        {
            if (std::isinf(values[r]))
                continue;
            const u64* row = a.succ + usize{r} * R;
            const u32 found = static_cast<u32>(table[find_slot(s, row, row_hash(row, R))]);
            if (found && a.parent[s.at(found - 1)] == pid)
                f(r, s.at(found - 1));
        }
    };
    each_row([&](u32, usize n) { a.cheaper[n] = std::numeric_limits<i32>::max(); });
    each_row(
        [&](u32 r, usize n)
        {
            const f64 cost = step_cost(s.instance(), a.succ_schema[r], a.succ_binding + usize{r} * L);
            if (a.path_cost[s.at(static_cast<u32>(pid))] + cost != a.path_cost[n])
                return;
            const i32 position = static_cast<i32>(r) - a.offsets[p];
            a.cheaper[n] = std::min(a.cheaper[n], position == a.index[n] ? 0 : position + 1);
        });
}

f64 tree_exp(f64 x) noexcept { return tree_search::det_exp(x); }
f64 tree_log(f64 x) noexcept { return tree_search::det_log(x); }

HostBatchSearch::HostBatchSearch(TaskSuitePtr suite, const BatchSearchConfig& config, std::shared_ptr<ThreadPool> pool)
    : m(std::make_unique<Impl>())
{
    if (!suite)
        refuse("no table");
    suite->require_deterministic("batch and tree searches");
    BatchSearchConfig own = config;
    const bool tree = own.algorithm == Algorithm::Tree;
    if (tree)
    {
        if (own.scores != Scores::Policy)
            refuse_tree("a tree search takes a log-probability per action (Scores::Policy)");
        if (own.searches < 1)
            refuse_tree("searches must be at least 1");
        if (own.simulations >= k_max_rows)
            refuse_tree("simulations must be below 2^31 - 1");
        if (u64{own.searches} * (u64{own.simulations} + 1) > k_max_rows)
            refuse_tree("searches * (simulations + 1) must be at most 2^31 - 1");
        if (own.considered < 1)
            refuse_tree("considered must be at least 1");
        if (own.max_edges < 1 || own.max_edges > tree_search::k_max_edges)
            refuse_tree("max_edges must be in [1, 2^23]");
        if (u64{own.searches} * own.max_edges > k_max_rows)
            refuse_tree("searches * max_edges must be at most 2^31 - 1");
        if (own.successors < 1 || own.successors > k_max_rows)
            refuse_tree("successors must be in [1, 2^31 - 1]");
        if (own.max_depth < 1)
            refuse_tree("max_depth must be at least 1");
        if (!(own.gamma >= 0 && own.gamma <= 1))
            refuse_tree("gamma must be in [0, 1]");
        for (const f64 reward : {own.step_reward, own.goal_reward, own.dead_end_reward})
            if (!std::isfinite(reward))
                refuse_tree("the rewards must be finite");
        if (!(own.cost_weight >= 0 && std::isfinite(own.cost_weight)))
            refuse_tree("cost_weight must be finite and at least 0");
        for (const f64 scale : {own.visit_offset, own.value_scale})
            if (!(scale >= 0 && std::isfinite(scale)))
                refuse_tree("visit_offset and value_scale must be finite and at least 0");
        if (own.mask_revisits && own.step_reward > 0)
            refuse_tree("with a positive step_reward a loop pays, so actions back to a state of the path cannot be "
                        "masked; use revisits=\"keep\"");
        own.max_states = own.simulations + 1;
        own.parents = own.evaluations = own.searches;
        own.width = 1;
        own.unit_costs = own.cost_weight == 0;
    }
    const BatchSearchConfig& c = own;
    constexpr u64 most = k_max_rows;
    if (c.searches < 1)
        refuse("searches must be at least 1");
    if (c.width < 1 || c.width > 1024)
        refuse("width must be in [1, 1024]");
    if (c.max_states < 1 || c.max_states > most)
        refuse("max_states must be in [1, 2^31 - 1]");
    if (u64{c.searches} * c.max_states > most)
        refuse("searches * max_states must be at most 2^31 - 1");
    if (c.parents < 1 || c.parents > most)
        refuse("parents must be in [1, 2^31 - 1]");
    if (c.successors < 1 || c.successors > most)
        refuse("successors must be in [1, 2^31 - 1]");
    if (c.evaluations < 1 || c.evaluations > most)
        refuse("evaluations must be in [1, 2^31 - 1]");
    if (!(std::isfinite(c.weight) && c.weight >= 1))
        refuse("weight must be finite and at least 1");
    if (c.algorithm != Algorithm::Astar && (c.weight != 1 || !c.reopen))
        refuse("weight and reopen apply to \"astar\" only");
    if (c.algorithm == Algorithm::Astar && c.max_depth != ~u32{0})
        refuse("max_depth applies to \"beam\" and \"gbfs\" only");
    if (c.algorithm == Algorithm::Astar && c.scores == Scores::Policy)
        refuse("a policy gives no cost-to-go; use \"gbfs\", or \"beam\", or scores=\"action\"");
    if (c.algorithm == Algorithm::Iw &&
        (c.scores != Scores::State || !c.unit_costs || c.max_expanded != k_no_limit))
        refuse("an IW lookahead takes no values, costs or max_expanded");
    m->iw = c.algorithm == Algorithm::Iw;
    m->tree = tree;
    m->suite = std::move(suite);
    m->c = own;
    m->pool = std::move(pool);
    const TaskSuite& s = *m->suite;
    if (!c.unit_costs)
    {
        try
        {
            m->costs = std::make_unique<StepCosts>(m->suite);
        }
        catch (const std::invalid_argument& e)
        {
            std::string_view why = e.what();
            if (why.starts_with("mymyr: "))
                why.remove_prefix(7);
            if (tree)
                refuse_tree(std::string(why) + "; or leave cost_weight 0");
            refuse(std::string(why) + "; or use costs=\"unit\"");
        }
        for (u32 i = 0; i < s.size() && m->costs->needs_state(); ++i)
            if (m->costs->of(i).step_needs_state() && tree)
                refuse_tree("the action costs of instance " + std::to_string(i) +
                            " depend on the state; leave cost_weight 0");
            else if (m->costs->of(i).step_needs_state())
                refuse("the action costs of instance " + std::to_string(i) +
                       " depend on the state; use costs=\"unit\", or search.astar");
    }
    m->W = s.words();
    m->NN = s.numeric_words();
    m->R = m->W + m->NN;
    m->L = s.label_width();
    m->H = table_capacity(c.max_states);
    m->path_costs = !tree && (c.scores == Scores::Policy || (c.algorithm != Algorithm::Astar && m->costs));
    m->cheaper = !tree && c.scores == Scores::Policy && m->costs;
    if (tree)
        m->params = {.simulations = c.simulations,
                     .considered = c.considered,
                     .max_depth = c.max_depth,
                     .max_nodes = c.max_states,
                     .max_edges = c.max_edges,
                     .row_words = m->R,
                     .label_width = m->L,
                     .gamma = c.gamma,
                     .step_reward = c.step_reward,
                     .goal_reward = c.goal_reward,
                     .dead_end_reward = c.dead_end_reward,
                     .cost_weight = c.cost_weight,
                     .visit_offset = c.visit_offset,
                     .value_scale = c.value_scale,
                     .mask_revisits = c.mask_revisits};
    m->stale = c.algorithm == Algorithm::Astar && c.max_expanded != k_no_limit;
    m->selections.resize(m->pool ? m->pool->size() : 1);
}

HostBatchSearch::~HostBatchSearch() = default;

const BatchSearchConfig& HostBatchSearch::config() const noexcept { return m->c; }
const TaskSuitePtr& HostBatchSearch::suite() const noexcept { return m->suite; }
const tree_search::Params& HostBatchSearch::tree_params() const noexcept { return m->params; }

std::vector<BatchSearchArray> HostBatchSearch::layout() const
{
    using enum DType;
    using Scope = BatchSearchArray::Scope;
    const i64 B = m->c.searches, N = m->c.max_states, K = m->c.width, P = m->c.parents, M = m->c.successors,
              E = m->c.evaluations, W = m->W, R = m->R, L = m->L, H = static_cast<i64>(m->H);
    std::vector<BatchSearchArray> out;
    auto add = [&](const char* name, DType d, std::vector<i64> shape, Scope scope)
    { out.push_back({name, d, std::move(shape), scope}); };
    const bool iw = m->iw, tree = m->tree, table = !tree && (!iw || m->c.root_successors);
    add("states", U64, {B, N, R}, Scope::Search);
    add("parent", I32, {B, N}, Scope::Search);
    add("index", I32, {B, N}, Scope::Search);
    add("schema", I32, {B, N}, Scope::Search);
    add("binding", I32, {B, N, L}, Scope::Search);
    add("depth", I32, {B, N}, Scope::Search);
    if (tree)
    {
        const i64 A = m->c.max_edges;
        add("node_hash", U64, {B, N}, Scope::Search);
        add("node_edge", I32, {B, N}, Scope::Search);
        add("reward", F64, {B, N}, Scope::Search);
        add("visits", I32, {B, N}, Scope::Search);
        add("returns", F64, {B, N}, Scope::Search);
        add("raw_value", F32, {B, N}, Scope::Search);
        add("first_edge", I32, {B, N}, Scope::Search);
        add("num_edges", I32, {B, N}, Scope::Search);
        add("edge_states", U64, {B, A, R}, Scope::Search);
        add("edge_schema", I32, {B, A}, Scope::Search);
        add("edge_binding", I32, {B, A, L}, Scope::Search);
        add("edge_logit", F32, {B, A}, Scope::Search);
        add("edge_reward", F64, {B, A}, Scope::Search);
        add("edge_child", I32, {B, A}, Scope::Search);
        add("edge_flags", U8, {B, A}, Scope::Search);
        add("edge_gumbel", F64, {B, A}, Scope::Search);
        add("seeds", U64, {B}, Scope::Search);
        add("env_ids", U64, {B}, Scope::Search);
        add("draws", U64, {B}, Scope::Search);
        add("noise", U32, {B}, Scope::Search);
    }
    if (!iw && !tree)
    {
        add("g", F64, {B, N}, Scope::Search);
        add("h", F32, {B, N}, Scope::Search);
        add("seq", U32, {B, N}, Scope::Search);
    }
    add("flags", U8, {B, N}, Scope::Search);
    if (m->path_costs)
        add("path_cost", F64, {B, N}, Scope::Search);
    if (m->cheaper)
        add("cheaper", I32, {B, N}, Scope::Search);
    if (table)
        add("table", U64, {B, H}, Scope::Search);
    add("control", U32, {B, k_control_words}, Scope::Search);
    if (!tree)
        add("frontier", I32, {B, K}, Scope::Search);
    if (!iw && !tree)
    {
        add("frontier_g", F64, {B, K}, Scope::Search);
        add("frontier_depth", I32, {B, K}, Scope::Search);
    }
    add("task_ids", I32, {B}, Scope::Search);
    add("goal_pos", U64, {B, W}, Scope::Search);
    add("goal_neg", U64, {B, W}, Scope::Search);
    add("has_goals", U32, {B}, Scope::Search);
    if (iw)
    {
        add("seen", U64, {B, W}, Scope::Search);
        if (m->c.root_successors)
            add("pruned", U8, {B, N}, Scope::Search);
    }
    if (m->stale)
    {
        add("stale_g", F64, {B, N}, Scope::Search);
        add("stale_seq", U32, {B, N}, Scope::Search);
        add("stale_node", I32, {B, N}, Scope::Search);
    }
    add("batch_control", U32, {k_batch_words}, Scope::Set);
    add("count", I32, {1}, Scope::Set);
    if (!iw && m->c.scores == Scores::State)
    {
        add("batch_states", U64, {E, R}, Scope::Set);
        add("batch_task_ids", I32, {E}, Scope::Set);
        add("batch_search", I32, {E}, Scope::Set);
    }
    add("parent_states", U64, {P, R}, Scope::Scratch);
    add("parent_ids", I32, {P}, Scope::Scratch);
    add("parent_search", I32, {P}, Scope::Scratch);
    add("offsets", I32, {P + 1}, Scope::Scratch);
    add("succ", U64, {M, R}, Scope::Scratch);
    add("succ_schema", I32, {M}, Scope::Scratch);
    add("succ_binding", I32, {M, L}, Scope::Scratch);
    add("succ_parent", I32, {M}, Scope::Scratch);
    add("succ_goal", U8, {M}, Scope::Scratch);
    add("scratch_control", U32, {1}, Scope::Scratch);
    return out;
}

void HostBatchSearch::assign(BatchSearchArrays& a, std::string_view name, void* data)
{
#define MYMYR_ARRAY(field)                                  \
    if (name == #field)                                     \
    {                                                       \
        a.field = static_cast<decltype(a.field)>(data);     \
        return;                                             \
    }
    MYMYR_ARRAY(states)
    MYMYR_ARRAY(parent)
    MYMYR_ARRAY(index)
    MYMYR_ARRAY(schema)
    MYMYR_ARRAY(binding)
    MYMYR_ARRAY(depth)
    MYMYR_ARRAY(g)
    MYMYR_ARRAY(h)
    MYMYR_ARRAY(seq)
    MYMYR_ARRAY(flags)
    MYMYR_ARRAY(path_cost)
    MYMYR_ARRAY(cheaper)
    MYMYR_ARRAY(table)
    MYMYR_ARRAY(control)
    MYMYR_ARRAY(frontier)
    MYMYR_ARRAY(frontier_g)
    MYMYR_ARRAY(frontier_depth)
    MYMYR_ARRAY(task_ids)
    MYMYR_ARRAY(goal_pos)
    MYMYR_ARRAY(goal_neg)
    MYMYR_ARRAY(has_goals)
    MYMYR_ARRAY(seen)
    MYMYR_ARRAY(pruned)
    MYMYR_ARRAY(stale_g)
    MYMYR_ARRAY(stale_seq)
    MYMYR_ARRAY(stale_node)
    MYMYR_ARRAY(node_hash)
    MYMYR_ARRAY(node_edge)
    MYMYR_ARRAY(reward)
    MYMYR_ARRAY(visits)
    MYMYR_ARRAY(returns)
    MYMYR_ARRAY(raw_value)
    MYMYR_ARRAY(first_edge)
    MYMYR_ARRAY(num_edges)
    MYMYR_ARRAY(edge_states)
    MYMYR_ARRAY(edge_schema)
    MYMYR_ARRAY(edge_binding)
    MYMYR_ARRAY(edge_logit)
    MYMYR_ARRAY(edge_reward)
    MYMYR_ARRAY(edge_child)
    MYMYR_ARRAY(edge_flags)
    MYMYR_ARRAY(edge_gumbel)
    MYMYR_ARRAY(seeds)
    MYMYR_ARRAY(env_ids)
    MYMYR_ARRAY(draws)
    MYMYR_ARRAY(noise)
    MYMYR_ARRAY(batch_control)
    MYMYR_ARRAY(count)
    MYMYR_ARRAY(batch_states)
    MYMYR_ARRAY(batch_task_ids)
    MYMYR_ARRAY(batch_search)
    MYMYR_ARRAY(parent_states)
    MYMYR_ARRAY(parent_ids)
    MYMYR_ARRAY(parent_search)
    MYMYR_ARRAY(offsets)
    MYMYR_ARRAY(succ)
    MYMYR_ARRAY(succ_schema)
    MYMYR_ARRAY(succ_binding)
    MYMYR_ARRAY(succ_parent)
    MYMYR_ARRAY(succ_goal)
    MYMYR_ARRAY(scratch_control)
#undef MYMYR_ARRAY
    refuse("there is no array '" + std::string(name) + "'");
}

BatchSearchStarts HostBatchSearch::starts(u32 n, const i32* task_ids, StateBatchView starts,
                                          const RowGoalMasks* goals, u32 pad_instance, Invalid invalid) const
{
    const TaskSuite& suite = *m->suite;
    const BatchSearchConfig& c = m->c;
    const u32 W = m->W, NN = m->NN, R = m->R;
    if (n > c.searches)
        refuse("more searches than the arrays hold");
    if (pad_instance >= suite.size())
        refuse("pad_instance is not an instance of the table");
    if (starts.rows != n)
        refuse("one start state per search is needed");
    // checks the task ids, the rows and the goal masks, and tells which starts are goals
    const bool marks = m->iw && invalid == Invalid::Mark;
    std::vector<u8> holds(n), status(n);
    RowGoalOutputs outputs;
    outputs.holds = holds.data();
    outputs.status = status.data();
    row_goals(suite, starts, task_ids, goals, outputs, marks ? Invalid::Mark : Invalid::Throw, m->pool.get(),
              m->iw ? "IwLookahead" : m->tree ? "TreeSearch" : "BatchSearch");
    for (u32 b = 0; b < n && !marks; ++b)
        if (task_ids[b] < 0)
            refuse("task id -1 names no instance");

    BatchSearchStarts out;
    out.searches.resize(n);
    out.rows.assign(usize{n} * R, 0);
    out.goal_pos.assign(usize{n} * W, 0);
    out.goal_neg.assign(usize{n} * W, 0);
    out.has_goals = goals != nullptr;
    m->each(
        n,
        [&](u32 b, u32)
        {
            BatchSearchStart& s = out.searches[b];
            u64* row = out.rows.data() + usize{b} * R;
            if (marks && status[b])
            {
                suite.initial_row(pad_instance, row, W, NN);
                s.instance = static_cast<i32>(pad_instance);
                s.status = status_code(SearchStatus::Failed);
                s.reason = static_cast<u32>(Failure::Start);
                s.goal_node = -1;
                s.hash = row_hash(row, R);
                return;
            }
            const u32 instance = static_cast<u32>(task_ids[b]);
            s.instance = task_ids[b];
            auto mask = [&](const StateBatchView& from, u64* to)
            { std::copy_n(from.row(b), std::min(from.words, W), to); };
            if (goals)
            {
                mask(goals->pos, out.goal_pos.data() + usize{b} * W);
                mask(goals->neg, out.goal_neg.data() + usize{b} * W);
            }

            std::copy_n(starts.row(b), std::min(starts.words, W), row);
            std::copy_n(starts.row(b) + starts.words, std::min(starts.numeric_words, NN), row + W);
            const Task& task = *suite.task(instance);
            const f64 g0 = m->costs ? m->costs->of(instance).initial(
                                          StateView{row, W, task.numeric_words() ? row + W : nullptr,
                                                    task.numeric_words()})
                                    : 0.0;
            s.g = c.scores == Scores::Policy ? 0.0 : g0;
            s.path_cost = g0;
            s.hash = row_hash(row, R);
            if (m->iw)  // the first selection ends a search whose start satisfies the goal
            {
                if (!goals && task.compiled().goal.unsatisfiable && c.stop_at_goal)
                    s.status = status_code(SearchStatus::Unsolvable);
                else if (holds[b])
                {
                    s.flags = k_node_goal;
                    s.goal_node = 0;
                }
                return;
            }
            if (m->tree)  // the start is expanded before it ends a search: its successors are part of the result
            {
                if (holds[b])
                {
                    s.flags = tree_search::k_root_goal;
                    s.goal_node = 0;
                }
                return;
            }
            s.flags = c.algorithm == Algorithm::Beam ? u8{k_new | k_candidate} : k_open;
            if (!goals && task.compiled().goal.unsatisfiable)
            {
                s.flags = k_new;
                s.status = status_code(SearchStatus::Unsolvable);
            }
            else if (holds[b])
            {
                s.flags = k_goal_flag;
                s.status = status_code(SearchStatus::Solved);
                s.goal_node = 0;
            }
            else if (c.scores != Scores::State)
            {
                s.flags |= k_evaluated;
                s.pending = 1;
            }
        });
    return out;
}

void HostBatchSearch::init(const BatchSearchArrays& a, const i32* task_ids, StateBatchView starts,
                           const RowGoalMasks* goals, Invalid invalid)
{
    const BatchSearchConfig& c = m->c;
    const u32 n = a.searches, W = m->W, R = m->R, L = m->L;
    const BatchSearchStarts from = this->starts(n, task_ids, starts, goals, a.pad_instance, invalid);

    m->each(
        n,
        [&](u32 b, u32)
        {
            const Impl::Search s{*m, a, b};
            if (m->tree)
            {
                a.task_ids[b] = from.searches[b].instance;
                a.has_goals[b] = from.has_goals;
                std::copy_n(from.goal_pos.data() + usize{b} * W, W, a.goal_pos + usize{b} * W);
                std::copy_n(from.goal_neg.data() + usize{b} * W, W, a.goal_neg + usize{b} * W);
                m->init_tree(s, from.searches[b], from.rows.data() + usize{b} * R);
                return;
            }
            const usize first = s.at(0), used = s.word(k_nodes);
            if (used)
            {
                auto clear = [&](auto* array, usize per)
                {
                    if (array)
                        std::memset(array + first * per, 0, used * per * sizeof(*array));
                };
                clear(a.states, R);
                clear(a.parent, 1);
                clear(a.index, 1);
                clear(a.schema, 1);
                clear(a.binding, L);
                clear(a.depth, 1);
                clear(a.g, 1);
                clear(a.h, 1);
                clear(a.seq, 1);
                clear(a.flags, 1);
                clear(a.path_cost, 1);
                clear(a.cheaper, 1);
                clear(a.pruned, 1);
                if (a.table)
                    std::memset(a.table + usize{b} * m->H, 0, m->H * sizeof(u64));
                if (a.stale_g)
                {
                    std::memset(a.stale_g + first, 0, usize{c.max_states} * sizeof(f64));
                    std::memset(a.stale_seq + first, 0, usize{c.max_states} * sizeof(u32));
                    std::memset(a.stale_node + first, 0, usize{c.max_states} * sizeof(i32));
                }
            }
            // IW: the parents of the nodes that are not stored are -1 (arrays of their first call hold zeros)
            if (m->iw)
                std::fill_n(a.parent + first, used ? used : c.max_states, -1);
            std::memset(&s.word(k_status), 0, k_control_words * sizeof(u32));
            std::memset(a.frontier + s.slot(0), 0, usize{c.width} * sizeof(i32));
            if (!m->iw)
            {
                std::memset(a.frontier_g + s.slot(0), 0, usize{c.width} * sizeof(f64));
                std::memset(a.frontier_depth + s.slot(0), 0, usize{c.width} * sizeof(i32));
            }

            const BatchSearchStart& start = from.searches[b];
            a.task_ids[b] = start.instance;
            a.has_goals[b] = from.has_goals;
            std::copy_n(from.goal_pos.data() + usize{b} * W, W, a.goal_pos + usize{b} * W);
            std::copy_n(from.goal_neg.data() + usize{b} * W, W, a.goal_neg + usize{b} * W);
            std::copy_n(from.rows.data() + usize{b} * R, R, s.row(0));
            a.parent[first] = a.index[first] = a.schema[first] = -1;
            std::fill_n(a.binding + first * L, L, -1);
            a.depth[first] = 0;
            if (!m->iw)
            {
                a.g[first] = start.g;
                a.h[first] = 0;
                a.seq[first] = 0;
            }
            if (a.path_cost)
                a.path_cost[first] = start.path_cost;
            if (a.table)
                a.table[usize{b} * m->H + (start.hash & (m->H - 1))] = table_slot(start.hash, 0);
            a.flags[first] = static_cast<u8>(start.flags);
            s.word(k_nodes) = 1;
            s.word(k_goal_node) = static_cast<u32>(start.goal_node);
            s.word(k_status) = start.status;
            s.word(k_pending) = start.pending;
            s.word(k_reason) = start.reason;
            if (m->iw)
            {
                std::copy_n(s.row(0), W, a.seen + usize{b} * W);
                if (s.running())
                    m->select_nodes(s);
            }
        });
    std::memset(a.batch_control, 0, k_batch_words * sizeof(u32));
    a.count[0] = 0;
    m->count_running(a);
}

void HostBatchSearch::advance(const BatchSearchArrays& a)
{
    a.batch_control[k_rows] = 0;
    a.count[0] = 0;
    if (a.batch_control[k_halted])
        return;
    if (m->tree)
        return m->advance_tree(a);
    const BatchSearchConfig& c = m->c;
    const u32 n = a.searches, R = m->R;
    const bool state_scores = c.scores == Scores::State;

    m->each(n,
            [&](u32 b, u32 t)
            {
                const Impl::Search s{*m, a, b};
                // a round is finished once it is expanded and valued; one that max_expanded cuts needs no values
                if (!m->iw && s.running() && s.word(k_frontier_next) == s.word(k_frontier_count) &&
                    (s.word(k_cut) || s.word(k_pending) >= m->valued_end(s)))
                    m->commit(s, m->selections[t]);
            });

    // the waiting states of the frontiers, search after search
    u32 used = 0;
    for (u32 b = 0; b < n; ++b)
    {
        const Impl::Search s{*m, a, b};
        const u32 waiting = s.word(k_frontier_count) - s.word(k_frontier_next);
        const u32 take = s.running() ? std::min(waiting, c.parents - used) : 0;
        s.word(k_batch_begin) = used;
        s.word(k_batch_take) = take;
        s.word(k_fail_next) = 0;
        used += take;
    }
    bool own_goals = false;  // some search has the goal of its instance, which the expansion tests
    for (u32 b = 0; b < n; ++b)
        own_goals = own_goals || (a.control[usize{b} * k_control_words + k_batch_take] && !a.has_goals[b]);
    m->each(n,
            [&](u32 b, u32)
            {
                const Impl::Search s{*m, a, b};
                const u32 begin = s.word(k_batch_begin), take = s.word(k_batch_take);
                for (u32 i = 0; i < take; ++i)
                {
                    const u32 node = static_cast<u32>(a.frontier[s.slot(s.word(k_frontier_next) + i)]);
                    std::memcpy(a.parent_states + usize{begin + i} * R, s.row(node), usize{R} * sizeof(u64));
                    a.parent_ids[begin + i] = a.task_ids[b];
                    a.parent_search[begin + i] = static_cast<i32>(b);
                }
            });

    m->expand_batch(a, used, own_goals);

    // the parents whose rows fit entirely, a prefix of the batch
    u32 fit = 0;
    while (fit < used && static_cast<u32>(a.offsets[fit + 1]) <= c.successors)
        ++fit;
    const u64 room = m->H - c.max_states;
    for (u32 b = 0; b < n; ++b)
    {
        const Impl::Search s{*m, a, b};
        const u32 begin = s.word(k_batch_begin), take = s.word(k_batch_take);
        // IW: only the successors of the start go into the table (the start is the only node of its first step)
        const bool table = !m->iw || (c.root_successors && take && a.frontier[s.slot(s.word(k_frontier_next))] == 0);
        const u64 most = table ? room : k_no_limit;
        u64 rows = 0;
        u32 accepted = 0;
        Failure why = Failure::None;
        for (u32 p = begin; p < begin + take; ++p)
        {
            const u64 mine = static_cast<u64>(a.offsets[p + 1] - a.offsets[p]);
            if (p == 0 && mine > c.successors)
                why = Failure::Successors;
            if (why != Failure::None || p >= fit)
                break;
            if (mine > most && accepted == 0)  // taken alone, see expand_parent
            {
                why = Failure::Table;
                accepted = 1;
                break;
            }
            if (rows + mine > most)
                break;
            rows += mine;
            ++accepted;
        }
        s.word(k_batch_take) = accepted;
        if (why != Failure::None)
        {
            if (accepted)
                s.word(k_fail_next) = static_cast<u32>(why);
            else
                s.fail(why);
        }
    }

    if (!state_scores)
    {
        m->close_parents(a, used, fit);
        return;
    }

    a.scratch_control[0] = std::max(a.scratch_control[0],
                                    used ? std::min(static_cast<u32>(a.offsets[used]), c.successors) : 0u);
    m->each(n,
            [&](u32 b, u32)
            {
                const Impl::Search s{*m, a, b};
                const u32 begin = s.word(k_batch_begin), take = s.word(k_batch_take);
                for (u32 p = begin; p < begin + take && s.running(); ++p)
                {
                    if (m->iw)
                        m->expand_node(s, p);
                    else
                        m->expand_parent(s, p, nullptr);
                }
                if (s.running() && s.word(k_fail_next))
                    s.fail(static_cast<Failure>(s.word(k_fail_next)));
                if (m->iw && s.running() && s.word(k_frontier_next) == s.word(k_frontier_count))
                    m->select_nodes(s);
            });
    if (m->iw)
        return m->count_running(a);

    // The states that wait for their value, search after search. A round is valued once all its parents are expanded,
    // as the host searches do it: a goal of beam search, a full store and max_expanded end a search before that, so
    // what a search asks to value, and which value can fail it, depend on nothing but the search.
    u32 rows = 0;
    for (u32 b = 0; b < n; ++b)
    {
        const Impl::Search s{*m, a, b};
        const bool whole = s.running() && s.word(k_frontier_next) == s.word(k_frontier_count);
        const u32 take = whole && !s.word(k_cut)
                             ? std::min(m->valued_end(s) - s.word(k_pending), c.evaluations - rows)
                             : 0;
        s.word(k_batch_begin) = rows;
        s.word(k_batch_take) = take;
        rows += take;
    }
    m->each(n,
            [&](u32 b, u32)
            {
                const Impl::Search s{*m, a, b};
                const u32 begin = s.word(k_batch_begin), take = s.word(k_batch_take);
                for (u32 i = 0; i < take; ++i)
                {
                    std::memcpy(a.batch_states + usize{begin + i} * R, s.row(s.word(k_pending) + i),
                                usize{R} * sizeof(u64));
                    a.batch_task_ids[begin + i] = a.task_ids[b];
                    a.batch_search[begin + i] = static_cast<i32>(b);
                }
            });
    m->pad_batch(a, a.batch_states, a.batch_task_ids, a.batch_search, rows, c.evaluations);
    a.count[0] = static_cast<i32>(rows);
    a.batch_control[k_rows] = rows;
    m->count_running(a);
}

void HostBatchSearch::supply(const BatchSearchArrays& a, const f32* values, bool overflow)
{
    if (m->iw)
        refuse("an IW lookahead takes no values");
    if (m->tree)
        refuse_tree("a tree search takes a logit per action and a value per state: supply_tree");
    if (a.batch_control[k_halted])
        return;
    if (overflow)
    {
        a.batch_control[k_halted] = 1;
        return;
    }
    const BatchSearchConfig& c = m->c;
    const u32 n = a.searches;
    if (c.scores == Scores::State)
    {
        m->each(n,
                [&](u32 b, u32)
                {
                    const Impl::Search s{*m, a, b};
                    const u32 begin = s.word(k_batch_begin), take = s.word(k_batch_take);
                    s.word(k_batch_take) = 0;
                    if (!take || !s.running())
                        return;
                    const u32 first = s.word(k_pending);
                    for (u32 i = 0; i < take; ++i)
                    {
                        const f32 v = values[begin + i];
                        if (!(v >= 0))
                            return s.fail(Failure::Value);
                        const usize node = s.at(first + i);
                        a.h[node] = v;
                        a.flags[node] |= k_evaluated;
                        ++s.word(k_evaluations);
                        if (std::isinf(v))
                        {
                            const u8 kept = static_cast<u8>(a.flags[node] & ~(k_status_mask | k_candidate));
                            a.flags[node] = static_cast<u8>(kept | k_dead_end);
                        }
                    }
                    s.word(k_pending) += take;
                    if (first == 0 && (a.flags[s.at(0)] & k_status_mask) == k_dead_end)
                        s.finish(SearchStatus::Unsolvable);
                });
    }
    else
    {
        const f32 most = c.scores == Scores::Policy ? 1e-5f : std::numeric_limits<f32>::infinity();
        const f32 least = c.scores == Scores::Policy ? -std::numeric_limits<f32>::infinity() : 0.0f;
        m->each(n,
                [&](u32 b, u32)
                {
                    const Impl::Search s{*m, a, b};
                    const u32 begin = s.word(k_batch_begin), take = s.word(k_batch_take);
                    s.word(k_batch_take) = 0;
                    const bool active = take && s.running();  // only its parents change a search
                    for (u32 p = begin; p < begin + take && s.running(); ++p)
                    {
                        for (i32 r = a.offsets[p]; r < a.offsets[p + 1]; ++r)
                            if (!(values[r] >= least && values[r] <= most))
                                return s.fail(Failure::Value);
                        ++s.word(k_evaluations);
                        m->expand_parent(s, p, values);
                    }
                    if (s.running() && s.word(k_fail_next))
                        s.fail(static_cast<Failure>(s.word(k_fail_next)));
                    s.word(k_fail_next) = 0;
                    if (active)
                        s.word(k_pending) = s.word(k_nodes);
                });
    }
    m->count_running(a);
}

void HostBatchSearch::draws(const BatchSearchArrays& a, u64 seed, const u64* env_ids, const u64* draws,
                            bool noise) const
{
    if (!m->tree)
        refuse("only a tree search draws");
    for (u32 b = 0; b < a.searches; ++b)
    {
        a.seeds[b] = seed;
        a.env_ids[b] = env_ids[b];
        a.draws[b] = draws[b];
        a.noise[b] = noise;
    }
}

void HostBatchSearch::supply_tree(const BatchSearchArrays& a, const f32* logits, const f32* values, u32 flat_exponent,
                                  bool overflow)
{
    if (!m->tree)
        refuse("supply_tree is a tree search's");
    if (flat_exponent < 1 || flat_exponent > tree_search::k_flat_exponent)
        refuse_tree("the flat exponent must be in [1, 16]");
    if (a.batch_control[k_halted])
        return;
    if (overflow)
    {
        a.batch_control[k_halted] = 1;
        return;
    }
    m->each(a.searches,
            [&](u32 b, u32)
            {
                const Impl::Search s{*m, a, b};
                const u32 take = s.word(k_batch_take), p = s.word(k_batch_begin);
                s.word(k_batch_take) = 0;
                if (!take || !s.running())
                    return;
                u32& flat = s.word(tree_search::control::k_flat);
                flat = std::min(flat, flat_exponent);
                const u32 first = static_cast<u32>(a.offsets[p]);
                const u32 count = static_cast<u32>(a.offsets[p + 1]) - first;
                m->tree_of(a, b).insert(first, count, logits, values[p], Impl::TreeRows{*m, s});
            });
    m->count_running(a);
}

void HostBatchSearch::result(const BatchSearchArrays& a, const TreeSearchOutputs& out)
{
    if (!m->tree)
        refuse("result is a tree search's");
    const u32 L = m->L;
    m->each(a.searches,
            [&](u32 b, u32)
            {
                const tree_search::Tree t = m->tree_of(a, b);
                const i64 at = out.begin[b];
                t.result(out.action[b], out.value[b], out.raw_value[b], out.policy + at, out.visits + at, out.q + at);
                out.schema[b] = -1;
                std::fill_n(out.binding + usize{b} * L, L, -1);
                if (out.action[b] < 0)
                    return;
                const usize e = t.edge_at(static_cast<u32>(a.first_edge[t.node_at(0)] + out.action[b]));
                out.schema[b] = a.edge_schema[e];
                std::copy_n(a.edge_binding + e * L, L, out.binding + usize{b} * L);
            });
}

void HostBatchSearch::paths(const BatchSearchArrays& a, const i32* node, u32 steps, i32* schema, i32* binding,
                            i32* index, i32* length, i32* replaced) const
{
    const u32 L = m->L;
    std::vector<u32> chain;
    for (u32 b = 0; b < a.searches; ++b)
    {
        const Impl::Search s{*m, a, b};
        chain.clear();
        if (node[b] >= 0 && static_cast<u32>(node[b]) < s.word(k_nodes))
            // (a path has at most N nodes: the walk ends also over arrays that hold no tree)
            for (i32 v = node[b]; chain.size() < m->c.max_states && a.parent[s.at(static_cast<u32>(v))] >= 0;
                 v = a.parent[s.at(static_cast<u32>(v))])
                chain.push_back(static_cast<u32>(v));
        length[b] = static_cast<i32>(chain.size());
        std::reverse(chain.begin(), chain.end());
        const usize out = usize{b} * steps;
        std::fill_n(schema + out, steps, -1);
        std::fill_n(index + out, steps, -1);
        if (replaced)
            std::fill_n(replaced + out, steps, -1);
        std::fill_n(binding + out * L, usize{steps} * L, -1);
        for (u32 k = 0; k < std::min<usize>(steps, chain.size()); ++k)
        {
            const usize n = s.at(chain[k]);
            schema[out + k] = a.schema[n];
            index[out + k] = a.index[n];
            std::copy_n(a.binding + n * L, L, binding + (out + k) * L);
            if (replaced && a.cheaper)
                replaced[out + k] = a.cheaper[n] - 1;
        }
    }
}

std::vector<Action> HostBatchSearch::plan(const BatchSearchArrays& a, u32 b) const
{
    const Impl::Search s{*m, a, b};
    std::vector<Action> out;
    const i32 goal = static_cast<i32>(s.word(k_goal_node));
    if (goal < 0)
        return out;
    const u32 instance = s.instance();
    const std::vector<u32>& arities = m->suite->table_of(instance).schema_arities();
    const u32 L = m->L;
    std::vector<i32> replaced;
    for (i32 v = goal; a.parent[s.at(static_cast<u32>(v))] >= 0; v = a.parent[s.at(static_cast<u32>(v))])
    {
        const usize n = s.at(static_cast<u32>(v));
        const u32 schema = static_cast<u32>(a.schema[n]);
        const ObjectId* binding = reinterpret_cast<const ObjectId*>(a.binding + n * L);
        out.emplace_back(SchemaId{schema}, std::vector<ObjectId>(binding, binding + arities[schema]));
        if (a.cheaper)
            replaced.push_back(a.cheaper[n] - 1);
    }
    std::reverse(out.begin(), out.end());
    std::reverse(replaced.begin(), replaced.end());
    return finish_plan(instance, s.row(0), a.path_cost ? a.path_cost[s.at(0)] : 0.0, std::move(out), replaced);
}

std::vector<Action> HostBatchSearch::finish_plan(u32 instance, const u64* row, f64 start_cost,
                                                 std::vector<Action> out, std::span<const i32> replaced) const
{
    const Task& task = *m->suite->task(instance);
    if (m->c.scores == Scores::Policy)
    {
        // the recorded actions, but for those that a cheaper action of nonzero probability replaces
        if (std::ranges::none_of(replaced, [](i32 position) { return position >= 0; }))
            return out;
        const u32 W = m->W, NN = m->NN, R = m->R, L = m->L;
        const State start(row, W, task.numeric_words() ? row + W : nullptr, task.numeric_words());
        const WorkspaceLease lease = task.workspace();
        State state = start;
        StateBuilder next;
        const i32 id = static_cast<i32>(instance);
        for (usize i = 0; i < out.size() && i < replaced.size(); ++i)
        {
            if (replaced[i] >= 0)
            {
                std::vector<u64> in(R, 0);
                std::copy_n(state.data(), std::min<usize>(state.size_words(), W), in.data());
                std::copy_n(state.numeric().data(), std::min<usize>(state.numeric().size(), NN), in.data() + W);
                const usize rows = static_cast<usize>(replaced[i]) + 1;
                std::vector<i32> schema(rows), binding(rows * L);
                Expansion expansion;
                expansion.capacity = rows;
                expansion.words = W;
                expansion.numeric_words = NN;
                expansion.label_width = L;
                expansion.schema = schema.data();
                expansion.binding = binding.data();
                const ExpandOptions options{.canonical_order = true, .witness_pruning = false, .validate = false};
                expand(*m->suite, StateBatchView{in.data(), 1, W, 0, NN}, &id, expansion, options);
                const u32 k = static_cast<u32>(schema[rows - 1]);
                const ObjectId* objects = reinterpret_cast<const ObjectId*>(binding.data() + (rows - 1) * L);
                const u32 arity = m->suite->table_of(instance).schema_arities()[k];
                out[i] = Action(SchemaId{k}, std::vector<ObjectId>(objects, objects + arity));
            }
            (void)lease->successors().apply_with_delta(state, out[i].label(), next);
            state = next.build();
        }
        return out;
    }
    if (m->c.algorithm != Algorithm::Astar && m->costs && !m->costs->of(instance).unit())
    {
        // the plan of a beam search or GBFS takes the cheapest action between its states, as the host searches do
        const State start(row, m->W, task.numeric_words() ? row + m->W : nullptr, task.numeric_words());
        const WorkspaceLease lease = task.workspace();
        (void)heuristics::plan_metric(lease->successors(), m->costs->of(instance), start, start_cost, out);
    }
    return out;
}
}  // namespace mymyr::rl
