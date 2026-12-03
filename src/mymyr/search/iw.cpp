// IW(k) passes and the IW ladder (search/iw.hpp), (breadth-first passes with the arity-zero and
// arity-k novelty pruning strategies): goal test on pop, blocked states before the novelty test, the width-0 and optimized-IW(1) root rules.

#include "iw_detail.hpp"
#include "iw1_actions.hpp"
#include "beam_detail.hpp"
#include "layer_order_detail.hpp"
#include "node_store.hpp"
#include "seen_states.hpp"
#include "tree_sink.hpp"

#include "mymyr/search/goal.hpp"
#include "mymyr/task/task.hpp"
#include "mymyr/task/workspace.hpp"

#include <algorithm>
#include <array>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace mymyr::search
{
namespace detail
{
// ------------------------------------------------------------------------------------------------- GoalTest
GoalTest GoalTest::from_spec(const Task& task, const GoalSpec& spec)
{
    GoalTest g;
    switch (spec.kind)
    {
        case GoalSpec::Kind::Task:
        {
            g = counter(task, 0);
            g.m_kind = Kind::Task;
            break;
        }
        case GoalSpec::Kind::AnyOf:
            g.m_kind = Kind::AnyOf;
            g.m_view = std::ranges::any_of(spec.goals, &GoalSpec::AtomGoal::needs_view);
            break;
        case GoalSpec::Kind::Custom:
            if (!spec.test)
                throw std::invalid_argument("a custom goal needs a test function");
            g.m_kind = Kind::Custom;
            break;
    }
    g.m_spec = &spec;
    return g;
}

GoalTest GoalTest::counter(const Task& task, u32 threshold)
{
    GoalTest g;
    g.m_kind = Kind::Counter;
    g.m_threshold = threshold;
    const plan::Goal& goal = task.compiled().goal;
    g.m_static_false = goal.unsatisfiable;
    g.m_view = goal.uses_derived;
    // each distinct literal once
    for (const plan::Check& c : goal.lits)
    {
        const bool dup = std::any_of(g.m_lits.begin(), g.m_lits.end(),
                                     [&](const plan::Check& d)
                                     { return d.pos == c.pos && d.pat.kind == c.pat.kind && d.pat.pred == c.pat.pred && d.pat.base == c.pat.base; });
        if (!dup)
            g.m_lits.push_back(c);
    }
    return g;
}

void GoalTest::point(Successors& succ, StateView s, bool prepared) const
{
    if (prepared)
        return;
    if (m_view)
        succ.prepare(s);
    else
    {
        succ.engine().set_state(s.w, s.nw);
        succ.engine().set_numeric(s.num);
    }
}

bool GoalTest::test(Successors& succ, StateView s, bool prepared) const
{
    switch (m_kind)
    {
        case Kind::Task:
        {
            if (m_static_false)
                return false;
            point(succ, s, prepared);
            for (const plan::Check& c : m_lits)
                if (!succ.engine().holds(c))
                    return false;
            for (const plan::NumCheck& c : succ.engine().compiled().num.goal)
                if (!succ.engine().holds(c))
                    return false;
            return true;
        }
        case Kind::AnyOf:
            if (m_view)
                point(succ, s, prepared);
            for (const GoalSpec::AtomGoal& g : m_spec->goals)
                if (holds(g, succ, s))
                    return true;
            return false;
        case Kind::Custom: return m_spec->test(s);
        case Kind::Counter: return unsatisfied(succ, s, prepared) < m_threshold;
    }
    return false;
}

u32 GoalTest::unsatisfied(Successors& succ, StateView s, bool prepared) const
{
    point(succ, s, prepared);
    u32 c = 0;
    for (const plan::Check& l : m_lits)
        c += succ.engine().holds(l) ? 0 : 1;
    return c;
}

// ------------------------------------------------------------------------------------------------- BlockedSet
BlockedSet::BlockedSet(const std::vector<State>& states) : m_states(&states)
{
    m_index.reserve(states.size());
    for (u32 i = 0; i < states.size(); ++i)
        m_index.emplace_back(states[i].hash(), i);
    std::sort(m_index.begin(), m_index.end());
}

bool BlockedSet::contains(StateView v) const
{
    const u64 h = v.hash();
    auto it = std::lower_bound(m_index.begin(), m_index.end(), std::pair<u64, u32>{h, 0});
    for (; it != m_index.end() && it->first == h; ++it)
        if ((*m_states)[it->second].view() == v)
            return true;
    return false;
}

Context::Context(const Task& t, const IwOptions& o, Successors& s)
    : task(t), options(o), succ(s), blocked(o.control.blocked_states), observer(o.control.observer)
{
    const double secs = o.control.budget.max_seconds;
    timed = secs < 1e15;  // finite
    if (timed)
        deadline = Clock::now() + std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(std::max(secs, 0.0)));
    if (std::string error = check_layers(o.layers); !error.empty())
        throw std::invalid_argument(error);
    if (o.layers.kind != LayerOrdering::Kind::Queue)
    {
        if (o.transition_ordering)
            throw std::invalid_argument("an ordered layer order cannot be combined with a transition ordering");
        else
            layers = std::make_unique<LayerOrderer>(t, o.layers);
    }
    const u32 T = resolve_threads(o.threads);
    const bool slow = observer != nullptr || !blocked.empty() || static_cast<bool>(o.successor_order) || o.tree == TreeRecord::Transitions;
    if (T > 1 && !o.layers.beam())
        throw std::invalid_argument("threads > 1 needs a beam (beam_width)");
    else if (layers && layers->relaxed() && slow)
        throw std::invalid_argument("the relaxed survivors-only beam novelty cannot be combined with an observer, blocked states, a "
                                    "successor order or a transition tree (tree='transitions')");
    else if (layers && layers->beam() && !slow && (T > 1 || layers->relaxed()) &&
             (o.tree == TreeRecord::None || layers->relaxed()))
        team = std::make_unique<BeamTeam>(t, o.tree == TreeRecord::None ? T : 1);
}

Context::~Context() = default;

void add_pass(SearchStatistics& total, const IwPassStatistics& p)
{
    const SearchStatistics s = p.stats();
    total.expanded += s.expanded;
    total.generated += s.generated;
    total.states += s.states;
    total.pruned += s.pruned;
    total.seconds += s.seconds;
}

void normalize_trees(std::span<IwPassStatistics> passes, u32 words)
{
    for (auto& p : passes)
        if (p.tree && p.tree->words < words)
        {
            auto t = std::make_shared<SearchTree>(*p.tree);
            const usize R = usize{words} + t->numeric_words;
            std::vector<u64> rows(t->row_goal.size() * R, 0);
            for (usize i = 0; i < t->row_goal.size(); ++i)
            {
                const u64* src = t->rows.empty() ? nullptr : t->rows.data() + i * (t->words + t->numeric_words);
                u64* dst = rows.data() + i * R;
                if (t->words)
                    std::copy_n(src, t->words, dst);
                if (t->numeric_words)
                    std::copy_n(src + t->words, t->numeric_words, dst + words);
            }
            t->rows = std::move(rows);
            t->words = words;
            p.tree = std::move(t);
        }
}

namespace
{
constexpr u32 k_none = ~u32{0};

double seconds_since(Clock::time_point t0) { return std::chrono::duration<double>(Clock::now() - t0).count(); }

struct PassSpec
{
    u32 arity = 0;
    bool root_continuation = false;  // the optimized IW(1): admit every distinct root successor
};

struct PassOut
{
    IwPassStatistics st;
    std::vector<Action> plan;
    std::optional<State> goal_state;
    u64 table_bytes = 0;
    u64 node_bytes = 0;
};

/// One IW pass. Slow: an observer or blocked states are set (every successor is materialized).
template<bool Slow, bool Filtering = false>
void run_pass(Context& c, StateView root, const GoalTest& goal, const PassSpec& ps, PassOut& out)
{
    const auto t0 = Clock::now();
    const Task& task = c.task;
    const IwOptions& o = c.options;
    const Budget& budget = c.pass;
    const CancelToken& cancel = o.control.cancel;
    SearchObserver* const obs = c.observer;
    Successors& succ = c.succ;
    IwPassStatistics& st = out.st;
    st.width = ps.arity;
    const u32 k = ps.arity;
    const bool witness = o.witness_pruning, canonical = o.canonical_order;
    const bool root_only = o.width_zero == WidthZero::RootOnly;
    std::unique_ptr<Iw1Actions> actions;
    if constexpr (Filtering)
        if (o.incremental_first_applicability && k == 1)
            actions = std::make_unique<Iw1Actions>(succ);

    std::optional<TreeSink> sink;
    if (o.tree != TreeRecord::None)
        sink.emplace(o.tree, task, k);
    const u32 NN = task.numeric_words();
    NodeStore tree = NodeStore::for_task(task, root.nw, NN);
    tree.push(root.w, bits::trimmed_size(root.w, root.nw), root.num, k_none, k_none, nullptr, 0, 0, false);
    std::optional<novelty::NoveltyTable> table;
    if (k >= 1)
    {
        table.emplace(k, std::max<u32>(task.atoms().max_fluent_slots(), 1), o.tables);
        table->reserve(std::max<u32>(task.atoms().fluent_slots(), 1));
    }
    SeenStates seen;
    const mymyr::detail::DisposeOnExit drop(tree, seen);  // however the pass ends

    std::vector<u64> cur, next, view_scratch;
    std::vector<u32> add;
    bool stop = false;
    bool status_set = false;
    auto finish = [&](SearchStatus s)
    {
        st.status = s;
        status_set = true;
    };
    const u64 interval = std::max<u64>(o.control.progress_interval, 1);
    u64 progress_next = interval;

    // Ordered layers (IwOptions::layers): `layer` holds the entries of the current layer in expansion order, `next`
    // those of the next one in generation order (width-0 duplicates are entries of their first node,
    // and are skipped once their node is closed). Otherwise the tree itself is the queue.
    LayerOrderer* const lo = c.layers.get();
    const bool limit_layer = lo && lo->limited();
    // A beam (LayerOrdering::beam_width): candidates enter the tree and the next layer as they are generated; at the
    // boundary the layer is ordered and cut, generated_in_tree then counts only the kept entries. SurvivorsOnly:
    // the novelty test only reads the table during generation (`seen` stands in for the "is new" test) and the
    // kept entries are replayed through the marking test (replay below).
    const bool beam = lo && lo->beam();
    const bool survivors = lo && lo->survivors_only();
    std::vector<u32> layer{0}, next_layer;
    std::vector<u8> closed;
    usize lpos = 0;
    bool truncated = false;

    // the successor order's buffer (drive below): the transitions of one expansion
    std::vector<Action> buf_actions;
    u64 buf_binding_bytes = 0;  // the bindings of buf_actions, each in an allocation of its own
    std::vector<SlotId> buf_slots;
    std::vector<u64> buf_num;
    std::vector<std::array<u32, 3>> buf_ranges;  // (first slot, adds, dels)
    std::vector<u32> order, perm;
    std::vector<u8> taken;

    // The beam's layer step on c.team (beam_detail.hpp, step_layer below): the members' expansions and the ranking
    // of a relaxed beam's candidates.
    BeamTeam* const team = c.team.get();  // null on the slow path (Context)
    const bool relaxed = team && lo->relaxed();
    std::vector<Expansion> exps;
    const u32 members = team ? team->size() : 0;
    struct Ref
    {
        u32 member, cand, parent;
    };
    std::vector<LayerOrderer::Ranked> ranked;
    std::vector<Ref> refs;
    std::vector<u32> keys;

    // what the pass holds (Budget::max_bytes, the pass's memory_bytes): the novelty table (and the IW(1) action
    // filter); the nodes: the tree, the seen states, the layers and their ordering's buffers; the buffers of an
    // expansion and of the layer step (the successor order's buffer, the members' candidates and their ranking); and
    // a recorded tree, with the dense rows and columns its export will allocate (TreeSink::export_bytes)
    auto table_bytes = [&]() -> u64
    {
        u64 b = table ? table->bytes() : 0;
        if constexpr (Filtering)
            b += actions ? actions->bytes() : 0;
        return b;
    };
    auto node_bytes = [&]() -> u64
    {
        u64 b = tree.bytes() + seen.bytes() + (layer.capacity() + next_layer.capacity()) * sizeof(u32) + closed.capacity() +
                (lo ? lo->bytes() : 0);
        if constexpr (Slow)
            b += buf_actions.capacity() * sizeof(Action) + buf_binding_bytes + buf_slots.capacity() * sizeof(SlotId) +
                 buf_num.capacity() * sizeof(u64) + buf_ranges.capacity() * sizeof(std::array<u32, 3>) +
                 (order.capacity() + perm.capacity()) * sizeof(u32) + taken.capacity();
        if (team)
            b += team->bytes() + exps.capacity() * sizeof(Expansion) + ranked.capacity() * sizeof(LayerOrderer::Ranked) +
                 refs.capacity() * sizeof(Ref) + keys.capacity() * sizeof(u32);
        if (sink)
            b += sink->bytes() + sink->export_bytes(tree.size(), tree.stride()) + c.kept_tree_bytes;
        return b;
    };
    auto held = [&] { return table_bytes() + node_bytes(); };
    const bool limited_memory = budget.max_bytes != std::numeric_limits<u64>::max();
    // an entry of the next layer; false stops the expansion (the next layer is full)
    auto enter = [&](u32 node) -> bool
    {
        next_layer.push_back(node);
        if (limit_layer && next_layer.size() >= lo->limit())
        {
            truncated = true;
            return false;
        }
        return true;
    };

    // admit a successor into the tree; false stops the expansion (max_states, or a full next layer)
    auto admit = [&](const u64* w, u32 nn, const u64* num, u32 parent, u32 schema, const ObjectId* b, u32 depth, bool skip) -> bool
    {
        if (tree.size() >= budget.max_states)  // the root alone fills the tree
        {
            finish(SearchStatus::OutOfStates);
            stop = true;
            return false;
        }
        tree.push(w, nn, num, parent, schema, b, succ.arity(schema), depth, skip);
        ++st.generated_in_tree;
        if (tree.size() >= budget.max_states)
        {
            finish(SearchStatus::OutOfStates);
            stop = true;
            return false;
        }
        return !lo || enter(tree.size() - 1);
    };
    auto action_of = [&](u32 s, const ObjectId* b) { return Action(SchemaId{s}, std::vector<ObjectId>(b, b + succ.arity(s))); };
    // the add set: effect adds that are false in the parent, each once
    auto compute_add = [&](const Delta& d, u32 n)
    {
        add.clear();
        for (SlotId x : d.add)
            if (!bits::test(cur.data(), n, x.v) && std::find(add.begin(), add.end(), x.v) == add.end())
                add.push_back(x.v);
    };
    auto reserve_for_add = [&]()
    {
        u32 mx = 0;
        for (u32 a : add)
            mx = std::max(mx, a);
        if (mx >= table->capacity()) [[unlikely]]
            table->reserve(std::max<u32>(task.atoms().fluent_slots(), mx + 1));
    };

    // Runs process(schema, binding, delta) -> bool over the transitions of the prepared state: in generation order,
    // or (IwOptions::successor_order, slow path only) buffered and reordered by the hook.
    // inside an expansion: the time and the token (true stops the pass)
    auto interrupted = [&]() -> bool
    {
        if (c.out_of_time())
            finish(SearchStatus::OutOfTime);
        else if (cancel.requested())
            finish(SearchStatus::Cancelled);
        else if (out_of_memory(budget, held))
            finish(SearchStatus::OutOfMemory);
        else
            return false;
        stop = true;
        return true;
    };
    auto drive = [&](StateView cv, u32 id, auto&& process)
    {
        // every process counts its transition in st.generated: the check every k_check_transitions of them
        auto checked = [&](u32 s, const ObjectId* b, const Delta& d) -> bool
        {
            if constexpr (Filtering)
                if (actions && actions->contains(s, b))
                    return true;
            return process(s, b, d) && (st.generated % k_check_transitions != 0 || !interrupted());
        };
        if constexpr (Slow)
        {
            if (o.successor_order)
            {
                buf_actions.clear();
                buf_binding_bytes = 0;
                buf_slots.clear();
                buf_num.clear();
                buf_ranges.clear();
                u32 buffered = 0;
                succ.generate_polled<true>(
                    [&](u32 s, const ObjectId* b, const Delta& d) -> bool
                    {
                        if (++buffered % k_check_transitions == 0 && interrupted())
                            return false;
                        buf_actions.emplace_back(SchemaId{s}, std::vector<ObjectId>(b, b + succ.arity(s)));
                        buf_binding_bytes += buf_actions.back().binding.capacity() * sizeof(ObjectId);
                        if (NN)
                            buf_num.insert(buf_num.end(), d.num, d.num + NN);
                        buf_ranges.push_back({static_cast<u32>(buf_slots.size()), static_cast<u32>(d.add.size()), static_cast<u32>(d.del.size())});
                        buf_slots.insert(buf_slots.end(), d.add.begin(), d.add.end());
                        buf_slots.insert(buf_slots.end(), d.del.begin(), d.del.end());
                        return true;
                    },
                    interrupted, witness, canonical);  // also while a schema's bindings are sorted
                if (stop)
                    return;
                order.clear();
                o.successor_order(cv, buf_actions, order);
                // complete to a permutation: invalid and repeated indices are dropped, missing ones appended
                const u32 m = static_cast<u32>(buf_actions.size());
                taken.assign(m, 0);
                perm.clear();
                for (u32 i : order)
                    if (i < m && !taken[i])
                    {
                        taken[i] = 1;
                        perm.push_back(i);
                    }
                for (u32 i = 0; i < m; ++i)
                    if (!taken[i])
                        perm.push_back(i);
                for (u32 i : perm)
                {
                    const std::array<u32, 3>& r = buf_ranges[i];
                    const Delta d{{buf_slots.data() + r[0], r[1]},
                                  {buf_slots.data() + r[0] + r[1], r[2]},
                                  NN ? buf_num.data() + static_cast<usize>(i) * NN : nullptr,
                                  NN,
                                  {},
                                  {}};
                    if (!checked(buf_actions[i].schema.v, static_cast<const ObjectId*>(buf_actions[i].binding.data()), d))
                        return;
                }
                if constexpr (Filtering)
                    if (actions && !stop)
                        (void) interrupted();
                return;
            }
        }
        if constexpr (Filtering)
            if (actions)
            {
                const StateView parent = id == 0 ? StateView{} : tree.view(tree.parent(id), view_scratch);
                actions->run(parent, cv, id == 0, witness, canonical, !c.blocked.empty(), checked, interrupted);
                if (!stop)
                    (void) interrupted();
                return;
            }
        succ.generate_polled<true>(checked, interrupted, witness, canonical);  // also while bindings are sorted
    };

    // SurvivorsOnly: the kept entries in rank order, each tested and marked against the table plus the tuples of the
    // better ranked ones (marking as it goes is the same as a
    // delta set committed at the end). One that adds no tuple leaves the layer; a root successor of the optimized
    // IW(1) pass stays and is only marked as not to be expanded.
    std::vector<u64> rparent, rchild;
    auto replay = [&]()
    {
        usize kept = 0;
        for (u32 e : next_layer)
        {
            const u32 p = tree.parent(e);
            const u32 W = tree.stride();
            tree.copy_words(p, rparent);
            tree.copy_words(e, rchild);
            const u32 pn = bits::trimmed_size(rparent.data(), W), cn = bits::trimmed_size(rchild.data(), W);
            add.clear();
            for (u32 i = 0; i < cn; ++i)
                for (u64 x = rchild[i] & ~(i < pn ? rparent[i] : u64{0}); x; x &= x - 1)
                    add.push_back(i * 64 + static_cast<u32>(bits::ctz64(x)));
            bool novel = false;
            if (!add.empty())
            {
                reserve_for_add();
                novel = table->test<true>(rparent.data(), pn, rchild.data(), cn, add);
            }
            if (p == 0 && ps.root_continuation)
                tree.set_skip(e, !novel);
            else if (!novel)
            {
                --st.generated_in_tree;
                continue;
            }
            next_layer[kept++] = e;
        }
        next_layer.resize(kept);
    };

    // The beam's layer step on c.team (beam_detail.hpp): a whole layer at once, its successors generated by the
    // members, then merged on this thread. Exact (every mode but RelaxedSurvivorsOnly; passes of arity >= 1, layers
    // below the root): a member records the transitions that pass the read-only novelty test against the table as
    // the batch starts (one that fails it fails the marking test too, as the table only grows), and the serial step
    // is replayed over them. Relaxed: every layer, with the selection of RelaxedSurvivorsOnly over the scored
    // candidates of the whole layer.
    // a member's scratch, on cache lines of its own: the member writes it for every transition
    struct alignas(64) Scratch
    {
        novelty::NoveltyTable::Scratch table;
        std::vector<u64> words, next, view;
        std::vector<u32> add;
    };
    std::vector<Scratch> mscratch(members);
    u64 layer_transitions = 0;  // relaxed: transitions of the layer so far (the generation positions)
    bool preselected = false;   // relaxed: next_layer was selected while it was built

    // phase 1, on member t: the expansion of layer[i]
    auto expand_one = [&](u32 t, usize i)
    {
        Expansion& x = exps[i];
        x = Expansion{};
        x.member = t;
        Candidates& cs = team->candidates(t);
        x.first = cs.size();
        const u32 e = layer[i];
        Successors& sc = team->succ(t);
        std::vector<u64>& pc = mscratch[t].words;
        std::vector<u64>& nx = mscratch[t].next;
        std::vector<u32>& ad = mscratch[t].add;
        novelty::NoveltyTable::Scratch& scr = mscratch[t].table;
        const u32 W = tree.stride();
        tree.copy_row(e, pc);
        const u32 n = bits::trimmed_size(pc.data(), W);
        const StateView cv{pc.data(), n, NN ? pc.data() + W : nullptr, NN};
        bool prepared = false;
        if (goal.concurrent())
        {
            if (goal.needs_view())
            {
                sc.prepare(cv);
                prepared = true;
            }
            x.goal = goal.test(sc, cv, prepared) ? 1 : 0;
            if (x.goal)
                return;
        }
        if (tree.skip(e) || tree.depth(e) >= budget.max_depth)
            return;
        if (!prepared)
            sc.prepare(cv);
        x.expanded = 1;
        const bool root_rule = e == 0 && (k == 0 || ps.root_continuation);
        u32 transitions = 0;  // counted on this thread's stack: the members' Expansions share cache lines
        sc.generate<true>(
            [&](u32 s, const ObjectId* b, const Delta& d) -> bool
            {
                // the time, the token and the memory: the pop of this entry then stops the pass (each stays set once
                // set: the candidates only grow until then)
                if (team->check_due(t) && (c.out_of_time() || cancel.requested() || team->out_of_memory(t)))
                {
                    x.interrupted = 1;
                    return false;
                }
                const u32 seq = transitions++;
                if (k == 0 && !root_rule)
                    return true;  // width 0 below the root: pruned
                ad.clear();
                for (SlotId a : d.add)
                    if (!bits::test(pc.data(), n, a.v) && std::find(ad.begin(), ad.end(), a.v) == ad.end())
                        ad.push_back(a.v);
                if (root_rule)
                {
                    // the width-0 root and the optimized IW(1) root: every successor but a self loop is a candidate
                    // (flag: novel against the table)
                    const u32 nn = apply_delta(pc.data(), n, d, nx);
                    if (StateView{nx.data(), nn, d.num, NN} == cv)
                        return true;
                    const bool novel = k >= 1 && !ad.empty() && table->peek(pc.data(), n, nx.data(), nn, ad, scr);
                    cs.push(seq, s, b, sc.arity(s), ad, nullptr, nx.data(), nn, d.num, NN, 0, novel ? 1 : 0);
                    return true;
                }
                if (ad.empty())
                    return true;  // no added atom: no new tuple
                u32 nn;
                if (k == 1)
                {
                    if (!table->peek(pc.data(), n, nullptr, 0, ad, scr))
                        return true;
                    nn = apply_delta(pc.data(), n, d, nx);
                }
                else
                {
                    nn = apply_delta(pc.data(), n, d, nx);
                    if (!table->peek(pc.data(), n, nx.data(), nn, ad, scr))
                        return true;
                }
                cs.push(seq, s, b, sc.arity(s), ad, nullptr, nx.data(), nn, d.num, NN);
                return true;
            },
            witness, canonical);
        x.transitions = transitions;
        x.count = cs.size() - x.first;
        if (relaxed)
            for (u32 j = x.first; j < cs.size(); ++j)
                cs.set_value(j, lo->key(sc, StateView{cs.words(j), cs.nwords(j), cs.num(j, NN), NN}));
    };
    // phase 2, on this thread, in layer order: the pop of layer[i] (as the serial loop); false stops the pass.
    // expanded: whether the successors of layer[i] are to be merged.
    auto pop_one = [&](usize i, bool& expanded) -> bool
    {
        expanded = false;
        const Expansion& x = exps[i];
        const u32 e = layer[i];
        closed.resize(tree.size(), 0);
        if (closed[e])
            return true;
        closed[e] = 1;
        if (c.out_of_time())
        {
            finish(SearchStatus::OutOfTime);
            return false;
        }
        if (cancel.requested())
        {
            finish(SearchStatus::Cancelled);
            return false;
        }
        if (out_of_memory(budget, held))
        {
            finish(SearchStatus::OutOfMemory);
            return false;
        }
        const u32 W = tree.stride();
        tree.copy_row(e, cur);
        const u32 n = bits::trimmed_size(cur.data(), W);
        const StateView cv{cur.data(), n, NN ? cur.data() + W : nullptr, NN};
        bool is_goal;
        if (goal.concurrent())
            is_goal = x.goal != 0;
        else
        {
            bool prepared = false;
            if (goal.needs_view())
            {
                succ.prepare(cv);
                prepared = true;
            }
            is_goal = goal.test(succ, cv, prepared);
        }
        if (sink)
            sink->goal(e, is_goal);
        if (is_goal)
        {
            finish(SearchStatus::Solved);
            out.plan = tree.plan(e);
            out.goal_state = State(cv);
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
        expanded = true;
        return true;
    };
    // exact: the serial step over the recorded transitions of layer[i] (cur holds its state)
    auto merge_exact = [&](usize i) -> bool
    {
        const Expansion& x = exps[i];
        const u32 e = layer[i];
        const u32 n = bits::trimmed_size(cur.data(), tree.stride());
        const u32 cdepth = tree.depth(e) + 1;
        const Candidates& cs = team->candidates(x.member);
        for (u32 j = x.first; j < x.first + x.count; ++j)
        {
            const std::span<const u32> ad = cs.add(j);
            const u64* w = cs.words(j);
            const u32 nn = cs.nwords(j);
            const u64* num = cs.num(j, NN);
            if (!survivors)
            {
                u32 mx = 0;
                for (u32 a : ad)
                    mx = std::max(mx, a);
                if (mx >= table->capacity()) [[unlikely]]
                    table->reserve(std::max<u32>(task.atoms().fluent_slots(), mx + 1));
                if (!table->test<true>(cur.data(), n, w, nn, ad))
                    continue;
            }
            else
            {
                const StateView child{w, nn, num, NN};
                if (seen.find(tree, child) != k_none)
                    continue;
                seen.insert(child, tree.size());
            }
            if (!admit(w, nn, num, e, cs.schema(j), cs.binding(j), cdepth, false))
            {
                st.generated += cs.seq(j) + 1;
                return false;
            }
        }
        st.generated += x.transitions;
        return true;
    };
    // relaxed: the candidates of layer[i] join the layer's ranking
    auto collect_relaxed = [&](usize i)
    {
        const Expansion& x = exps[i];
        const Candidates& cs = team->candidates(x.member);
        for (u32 j = x.first; j < x.first + x.count; ++j)
        {
            ranked.push_back({cs.value(j), 0, layer_transitions + cs.seq(j), static_cast<u32>(refs.size())});
            refs.push_back({x.member, j, layer[i]});
        }
        layer_transitions += x.transitions;
        st.generated += x.transitions;
    };
    // relaxed: the parts' best candidates in rank order, each entering unless seen before, until beam_width entered
    auto select_relaxed = [&]() -> bool
    {
        const SplitMix64 ties = lo->draw_ties(layer_transitions);
        if (lo->random_ties())
            for (LayerOrderer::Ranked& r : ranked)
                r.tie = ties.output_at(r.pos);
        relaxed_rank(ranked, layer_transitions, members, lo->beam_chunk(), lo->beam_width());
        bool go = true;
        for (const LayerOrderer::Ranked& r : ranked)
        {
            if (next_layer.size() >= lo->beam_width())
                break;
            const Ref& f = refs[r.entry];
            const Candidates& cs = team->candidates(f.member);
            const u64* w = cs.words(f.cand);
            const u32 nn = cs.nwords(f.cand);
            const u64* num = cs.num(f.cand, NN);
            const StateView child{w, nn, num, NN};
            if (seen.find(tree, child) != k_none)
                continue;
            seen.insert(child, tree.size());
            bool skip = false;
            if (f.parent == 0 && ps.root_continuation)
                skip = cs.flag(f.cand) == 0;
            else if (f.parent == 0 && k == 0)
                skip = root_only;
            if (!admit(w, nn, num, f.parent, cs.schema(f.cand), cs.binding(f.cand), tree.depth(f.parent) + 1, skip))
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
        const usize L = layer.size();
        exps.resize(L);
        // exact: batches of states, so the read-only test sees the marks of the batches before; relaxed: the whole
        // layer (the ranking needs every candidate)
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

    // the root's tuples (seconds for a large root at a high arity): the time, the token and the memory budget end the
    // pass meanwhile
    if (table)
        table->mark_state(root.w, root.nw, interrupted);

    bool layer_start = true;  // the root's layer, then each layer after the boundary
    bool root_layer = true;
    for (u32 step = 0; !stop; ++step)
    {
        u32 id = step;
        if (lo)
        {
            if (lpos == layer.size())
            {
                if (next_layer.empty())
                    break;
                const std::vector<u32> candidates = sink ? next_layer : std::vector<u32>{};
                if (preselected)
                    preselected = false;
                else if (team && lo->scored())
                {
                    // the scores on the members (the tree does not change meanwhile)
                    keys.resize(next_layer.size());
                    team->for_each(next_layer.size(), 64,
                                   [&](u32 t, usize i)
                                   { keys[i] = lo->key(team->succ(t), tree.view(next_layer[i], mscratch[t].view)); });
                    st.generated_in_tree -= lo->select_keyed(next_layer, keys);
                }
                else
                    st.generated_in_tree -= lo->select(next_layer, succ, [&](u32 e) { return tree.view(e, view_scratch); });
                if (survivors && k >= 1)
                {
                    replay();
                }
                if (sink)
                    sink->selected(candidates, next_layer);
                if (next_layer.empty())
                    break;
                layer.swap(next_layer);
                next_layer.clear();
                lpos = 0;
                truncated = false;
                layer_start = true;
                root_layer = false;
            }
            if (layer_start)
            {
                layer_start = false;
                if (team && (relaxed || (k >= 1 && !root_layer)))
                {
                    const bool go = step_layer();
                    lpos = layer.size();
                    if (!go)
                        break;
                    continue;
                }
            }
            id = layer[lpos++];
            closed.resize(tree.size(), 0);
            if (closed[id])
                continue;
            closed[id] = 1;
        }
        else if (id >= tree.size())
            break;
        if (c.out_of_time())
        {
            finish(SearchStatus::OutOfTime);
            break;
        }
        if (cancel.requested())
        {
            finish(SearchStatus::Cancelled);
            break;
        }
        if (out_of_memory(budget, held))
        {
            finish(SearchStatus::OutOfMemory);
            break;
        }
        const u32 W = tree.stride();
        tree.copy_row(id, cur);  // a working copy, padded to the stride
        const u32 n = bits::trimmed_size(cur.data(), W);
        const StateView cv{cur.data(), n, NN ? cur.data() + W : nullptr, NN};
        bool prepared = false;
        if (goal.needs_view())
        {
            succ.prepare(cv);
            prepared = true;
        }
        const bool is_goal = goal.test(succ, cv, prepared);
        if (sink)
            sink->goal(id, is_goal);
        if (is_goal)
        {
            finish(SearchStatus::Solved);
            out.plan = tree.plan(id);
            out.goal_state = State(cv);
            break;
        }
        if (st.expanded >= budget.max_expanded)
        {
            finish(SearchStatus::OutOfStates);
            break;
        }
        ++st.expanded;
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
        const u32 depth = tree.depth(id);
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
        const u32 cdepth = depth + 1;

        auto report = [&](u32 s, const ObjectId* b, StateView child, u32 nid, TransitionOutcome outcome, bool admitted)
        {
            if (sink)
                sink->transition(id, s, b, succ.arity(s), child, nid, outcome);
            if (obs)
            {
                const Action a = action_of(s, b);
                obs->on_generate(id, a, nid == k_none ? ~u64{0} : nid, child, admitted);
                if (!admitted)
                    obs->on_prune(id, a, child);
                obs->on_transition(id, a, nid == k_none ? ~u64{0} : nid, child, outcome);
            }
        };
        if (id == 0 && (k == 0 || ps.root_continuation))
        {
            // the root of a width-0 pass or of an optimized IW(1) pass
            drive(cv, id,
                [&](u32 s, const ObjectId* b, const Delta& d) -> bool
                {
                    ++st.generated;
                    const u32 nn = apply_delta(cur.data(), n, d, next);
                    const StateView child{next.data(), nn, d.num, NN};
                    auto reject = [&](TransitionOutcome outcome)
                    {
                        if constexpr (Slow)
                            report(s, b, child, k_none, outcome, false);
                        return true;
                    };
                    if constexpr (Slow)
                        if (!c.blocked.empty() && c.blocked.contains(child))
                        {
                            ++st.blocked;
                            return reject(TransitionOutcome::Blocked);
                        }
                    if (child == cv)
                    {
                        if constexpr (Filtering)
                            if (actions)
                                actions->tested(s, b);
                        return reject(TransitionOutcome::SelfLoop);
                    }
                    if constexpr (Filtering)
                        if (actions)
                            actions->tested(s, b);
                    const u32 dup = seen.find(tree, child);
                    if (k == 0)
                    {
                        if (dup != k_none && survivors)
                            return reject(TransitionOutcome::Duplicate);  // the arity-zero beam selection: not new
                        if (dup != k_none)
                        {
                            // it is admitted again (counted in the tree) but popped as closed: no second node
                            ++st.generated_in_tree;
                            if (sink)
                                sink->flag(dup, TreeNodeFlag::DuplicateEntry);
                            if constexpr (Slow)
                                report(s, b, child, dup, TransitionOutcome::Duplicate, true);
                            return !lo || enter(dup);
                        }
                        const u32 nid = tree.size();
                        seen.insert(child, nid);
                        if constexpr (Slow)
                            report(s, b, child, tree.size() < budget.max_states ? nid : k_none,
                                   tree.size() < budget.max_states ? TransitionOutcome::Opened : TransitionOutcome::Pruned,
                                   tree.size() < budget.max_states);
                        return admit(next.data(), nn, d.num, id, s, b, cdepth, root_only);
                    }
                    // optimized IW(1): every new root successor enters; the non-novel ones are not expanded
                    if (dup != k_none)
                        return reject(TransitionOutcome::Duplicate);
                    compute_add(d, n);
                    bool novel = false;
                    if (!add.empty())
                    {
                        reserve_for_add();
                        novel = survivors ? table->test<false>(cur.data(), n, next.data(), nn, add)
                                          : table->test<true>(cur.data(), n, next.data(), nn, add);
                    }
                    const u32 nid = tree.size();
                    seen.insert(child, nid);
                    if constexpr (Slow)
                        report(s, b, child, tree.size() < budget.max_states ? nid : k_none,
                               tree.size() < budget.max_states ? TransitionOutcome::Opened : TransitionOutcome::Pruned,
                               tree.size() < budget.max_states);
                    return admit(next.data(), nn, d.num, id, s, b, cdepth, !novel);
                });
        }
        else if (k == 0)
        {
            // width 0 below the root: every successor is pruned
            if constexpr (Filtering)
                if (o.incremental_first_applicability || o.precheck_add_effects)
                    continue;
            drive(cv, id,
                [&](u32 s, const ObjectId* b, const Delta& d) -> bool
                {
                    ++st.generated;
                    if constexpr (Slow)
                    {
                        const u32 nn = apply_delta(cur.data(), n, d, next);
                        const StateView child{next.data(), nn, d.num, NN};
                        TransitionOutcome outcome = child == cv ? TransitionOutcome::SelfLoop : TransitionOutcome::Pruned;
                        if (!c.blocked.empty() && c.blocked.contains(child))
                        {
                            ++st.blocked;
                            outcome = TransitionOutcome::Blocked;
                        }
                        report(s, b, child, k_none, outcome, false);
                    }
                    return true;
                });
        }
        else
        {
            drive(cv, id,
                [&](u32 s, const ObjectId* b, const Delta& d) -> bool
                {
                    ++st.generated;
                    compute_add(d, n);
                    if constexpr (Slow && Filtering)
                        if (o.precheck_add_effects)
                        {
                            reserve_for_add();
                            if (!table->any_new1(add))
                            {
                                if (actions)
                                    actions->tested(s, b);
                                return true;
                            }
                        }
                    if constexpr (!Slow)
                    {
                        if constexpr (Filtering)
                            if (actions)
                                actions->tested(s, b);
                        if (add.empty())
                            return true;  // no added atom: no new tuple
                        reserve_for_add();
                        u32 nn;
                        if (k == 1)
                        {
                            if (!table->any_new1(add))
                                return true;  // add-effect precheck: the successor is never materialized
                            if (!survivors) [[likely]]
                                table->mark1(add);
                            nn = apply_delta(cur.data(), n, d, next);
                        }
                        else
                        {
                            nn = apply_delta(cur.data(), n, d, next);
                            if (!(survivors ? table->test<false>(cur.data(), n, next.data(), nn, add)
                                            : table->test<true>(cur.data(), n, next.data(), nn, add)))
                                return true;
                        }
                        if (survivors) [[unlikely]]
                        {
                            const StateView child{next.data(), nn, d.num, NN};
                            if (seen.find(tree, child) != k_none)
                                return true;
                            seen.insert(child, tree.size());
                        }
                        return admit(next.data(), nn, d.num, id, s, b, cdepth, false);
                    }
                    else
                    {
                        const u32 nn = apply_delta(cur.data(), n, d, next);
                        const StateView child{next.data(), nn, d.num, NN};
                        bool admitted = false;
                        TransitionOutcome outcome = TransitionOutcome::Pruned;
                        if (!c.blocked.empty() && c.blocked.contains(child))
                        {
                            ++st.blocked;  // checked first: a blocked state marks no tuple
                            outcome = TransitionOutcome::Blocked;
                        }
                        else if (add.empty())
                        {
                            if constexpr (Filtering)
                                if (actions)
                                    actions->tested(s, b);
                            if (child == cv)
                                outcome = TransitionOutcome::SelfLoop;  // a self loop adds no atom
                        }
                        else
                        {
                            if constexpr (Filtering)
                                if (actions)
                                    actions->tested(s, b);
                            reserve_for_add();
                            admitted = survivors ? table->test<false>(cur.data(), n, next.data(), nn, add)
                                                 : table->test<true>(cur.data(), n, next.data(), nn, add);
                            if (admitted && survivors)
                            {
                                admitted = seen.find(tree, child) == k_none;
                                if (admitted)
                                    seen.insert(child, tree.size());
                                else
                                    outcome = TransitionOutcome::Duplicate;  // a candidate before
                            }
                        }
                        if (!admitted)
                        {
                            report(s, b, child, k_none, outcome, false);
                            return true;
                        }
                        report(s, b, child, tree.size() < budget.max_states ? tree.size() : k_none,
                               tree.size() < budget.max_states ? TransitionOutcome::Opened : TransitionOutcome::Pruned,
                               tree.size() < budget.max_states);
                        return admit(next.data(), nn, d.num, id, s, b, cdepth, false);
                    }
                });
        }
        if (stop)
            break;
        if (truncated)
            lpos = layer.size();  // the rest of the layer is dropped once the next one is full
    }
    if (!status_set)
        st.status = SearchStatus::Exhausted;
    if (beam)
        st.generated_in_tree -= next_layer.size();  // candidates of a next layer that was never selected
    out.table_bytes = table_bytes();
    out.node_bytes = node_bytes();
    if (sink)
    {
        if (beam)
            sink->selected(next_layer, {});
        tree.release(*sink);
        st.tree = sink->finish(succ, goal);
        out.node_bytes = std::max(out.node_bytes, tree_bytes(*st.tree) + c.kept_tree_bytes);
    }
    st.seconds = seconds_since(t0);
}
}  // namespace

IwResult run_ladder(Context& c, StateView root, const GoalTest& goal, u32 max_width, int only_arity)
{
    IwResult r;
    const IwOptions& o = c.options;
    const u32 top = only_arity >= 0 ? static_cast<u32>(only_arity) : max_width;
    check_iw1_actions(c.task, o.incremental_first_applicability, o.precheck_add_effects, top,
                     false, static_cast<bool>(o.transition_ordering), o.layers, o.threads);
    if (top > novelty::k_max_arity)
    {
        r.status = SearchStatus::Failed;
        r.message = "IW arity " + std::to_string(top) + " exceeds the maximum " + std::to_string(novelty::k_max_arity);
        return r;
    }
    const bool optimize = only_arity < 0 && o.optimize_iw1 && max_width == 1;
    const u32 first = only_arity >= 0 ? top : optimize ? 1 : 0;
    auto push = [&](const IwPassStatistics& p)
    {
        r.passes.push_back(p);
        add_pass(r.stats, p);
        c.spent_expanded += p.expanded;
        c.spent_states += p.stats().states;
        if (p.tree)
            c.kept_tree_bytes += tree_bytes(*p.tree);
        if (c.observer)
            c.observer->on_pass(p.width, p.stats());
    };
    if (optimize)
    {
        IwPassStatistics p;
        p.width = 0;
        p.placeholder = true;
        push(p);
    }
    if (goal.statically_false())
    {
        // a statically false goal ends the first pass as UNSOLVABLE before anything is expanded
        IwPassStatistics p;
        p.width = first;
        p.status = SearchStatus::Unsolvable;
        p.tree = record_root(o.tree, c.task, root, first, c.succ, goal);
        push(p);
        r.status = SearchStatus::Unsolvable;
        return r;
    }
    const bool slow = c.observer != nullptr || !c.blocked.empty() || static_cast<bool>(o.successor_order) || o.tree == TreeRecord::Transitions;
    for (u32 k = first; k <= top; ++k)
    {
        if (c.out_of_time())
        {
            r.status = SearchStatus::OutOfTime;
            return r;
        }
        if (o.control.cancel.requested())
        {
            r.status = SearchStatus::Cancelled;
            return r;
        }
        PassOut po;
        const PassSpec ps{.arity = k, .root_continuation = optimize && k == 1};
        c.pass = pass_budget(o.control.budget, o.max_expanded_local, c.spent_expanded, c.spent_states);
        if (c.spent_states > 0 && (c.pass.max_states == 0 || c.pass.max_expanded == 0))
        {
            // the earlier passes used up the budget: a pass would only store its root again
            r.status = SearchStatus::OutOfStates;
            return r;
        }
        try
        {
            if (k == 1 && o.transition_ordering)
            {
                OrderedPassOut oo;
                run_ordered_pass(c, root, goal, ps.root_continuation, oo);
                po = {std::move(oo.st), std::move(oo.plan), std::move(oo.goal_state), oo.table_bytes, oo.node_bytes};
            }
            else if (slow)
            {
                if (o.incremental_first_applicability || o.precheck_add_effects)
                    run_pass<true, true>(c, root, goal, ps, po);
                else
                    run_pass<true>(c, root, goal, ps, po);
            }
            else
            {
                if (o.incremental_first_applicability || o.precheck_add_effects)
                    run_pass<false, true>(c, root, goal, ps, po);
                else
                    run_pass<false>(c, root, goal, ps, po);
            }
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
}  // namespace detail

namespace
{
IwResult run_iw(const Task& task, const IwOptions& options, int only_arity)
{
    const WorkspaceLease lease = task.workspace();
    Successors& succ = lease->successors();
    detail::Context c(task, options, succ);
    const State root = options.start ? *options.start : task.initial_state();
    if (c.observer)
        c.observer->on_start(root);
    const detail::GoalTest goal = detail::GoalTest::from_spec(task, options.control.goal);
    IwResult r = detail::run_ladder(c, root, goal, options.max_width, only_arity);
    if (r.status == SearchStatus::Solved)
    {
        const detail::PlanCost pc(task);
        r.cost = pc.apply(succ, root, r.plan);
    }
    detail::normalize_trees(r.passes, task.words());
    r.fluent_slots = task.atoms().fluent_slots();
    if (c.observer)
    {
        if (r.status == SearchStatus::Solved)
            c.observer->on_solution(r.plan, r.cost);
        c.observer->on_end(r.status, r.stats);
    }
    return r;
}
}  // namespace

IwResult iw(const Task& task, const IwOptions& options) { return run_iw(task, options, -1); }

IwResult iw_pass(const Task& task, u32 arity, const IwOptions& options) { return run_iw(task, options, static_cast<int>(arity)); }
}  // namespace mymyr::search
