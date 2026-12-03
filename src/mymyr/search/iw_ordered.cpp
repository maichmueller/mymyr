// The width-1 IW pass under a layer transition ordering (search/transition_ordering.hpp), with the
// arity-k novelty pruning strategy of width 1, including the optimized-IW(1) root rule. The
// pop, budget and observer conventions are those of the queued pass in iw.cpp.

#include "iw_detail.hpp"
#include "node_store.hpp"
#include "seen_states.hpp"
#include "tree_sink.hpp"

#include "mymyr/core/bitset.hpp"
#include "mymyr/novelty/novelty_table.hpp"
#include "mymyr/search/transition_ordering.hpp"
#include "mymyr/task/task.hpp"

#include <algorithm>
#include <stdexcept>

namespace mymyr::search::detail
{
namespace
{
constexpr u32 k_none = ~u32{0};

/// One generated transition of the current layer.
struct Candidate
{
    u32 parent;
    u32 schema;
    u64 boff;     // into binding
    u64 woff;     // child words, into words
    u32 wlen;
    u64 aoff;     // add slots false in the parent, into adds
    u32 alen;
    bool reported = false;
};
}  // namespace

void run_ordered_pass(Context& c, StateView root, const GoalTest& goal, bool root_continuation, OrderedPassOut& out)
{
    const auto t0 = Clock::now();
    const Task& task = c.task;
    const IwOptions& o = c.options;
    const Budget& budget = c.pass;
    const CancelToken& cancel = o.control.cancel;
    SearchObserver* const obs = c.observer;
    Successors& succ = c.succ;
    IwPassStatistics& st = out.st;
    st.width = 1;

    // the ordered pass stores atom words only; numeric states would lose their values
    if (task.numeric_slots() > 0)
        throw std::invalid_argument("mymyr: IW transition ordering does not support tasks with numeric fluents");

    std::optional<TreeSink> sink;
    if (o.tree != TreeRecord::None)
        sink.emplace(o.tree, task, 1);
    const u32 rn = bits::trimmed_size(root.w, root.nw);
    NodeStore nodes = NodeStore::for_task(task, rn);
    nodes.push(root.w, rn, k_none, k_none, nullptr, 0, 0, false);
    novelty::NoveltyTable table(1, std::max<u32>(task.atoms().max_fluent_slots(), 1), o.tables);
    table.reserve(std::max<u32>(task.atoms().fluent_slots(), 1));
    table.mark_state(root.w, root.nw);
    SeenStates root_seen;  // the optimized-IW(1) root admits each distinct successor once
    const mymyr::detail::DisposeOnExit drop(nodes, root_seen);  // however the pass ends

    bool status_set = false;
    auto finish = [&](SearchStatus s)
    {
        st.status = s;
        status_set = true;
    };
    const u64 interval = std::max<u64>(o.control.progress_interval, 1);
    u64 progress_next = interval;

    std::vector<Candidate> cands;
    std::vector<u64> words, adds_buf;
    std::vector<ObjectId> binding;
    std::vector<u32> adds;
    std::vector<u64> cur, next, scratch, parent_words;
    std::vector<StateView> parent_view;  // per node of the layer being expanded
    std::vector<u8> parent_seen;
    std::vector<LayerTransition> views;
    std::vector<u32> order, perm;
    std::vector<u8> taken;
    u32 layer_begin = 0, layer_end = 1;
    bool stop = false;
    // what the pass holds (Budget::max_bytes, the pass's memory_bytes): the novelty table, and the nodes: the tree,
    // the root's seen successors, the transitions of the layer being ordered with their order, and a recorded tree,
    // with the dense rows and columns its export will allocate (TreeSink::export_bytes)
    auto node_bytes = [&]() -> u64
    {
        u64 b = nodes.bytes() + root_seen.bytes() + cands.capacity() * sizeof(Candidate) +
                (words.capacity() + adds_buf.capacity() + parent_words.capacity()) * sizeof(u64) +
                binding.capacity() * sizeof(ObjectId) + views.capacity() * sizeof(LayerTransition) +
                parent_view.capacity() * sizeof(StateView) + (order.capacity() + perm.capacity()) * sizeof(u32) +
                parent_seen.capacity() + taken.capacity();
        if (sink)
            b += sink->bytes() + sink->export_bytes(nodes.size(), nodes.stride()) + c.kept_tree_bytes;
        return b;
    };
    auto held = [&] { return table.bytes() + node_bytes(); };

    auto discard_pending = [&]()
    {
        if (!sink && !obs)
            return;
        for (const Candidate& x : cands)
            if (!x.reported)
            {
                const StateView child{words.data() + x.woff, x.wlen, nullptr, 0};
                const ObjectId* b = binding.data() + x.boff;
                if (sink)
                    sink->transition(x.parent, x.schema, b, succ.arity(x.schema), child, k_none, TransitionOutcome::Pruned);
                if (obs)
                {
                    const Action a(SchemaId{x.schema}, std::vector<ObjectId>(b, b + succ.arity(x.schema)));
                    obs->on_generate(x.parent, a, ~u64{0}, child, false);
                    obs->on_prune(x.parent, a, child);
                    obs->on_transition(x.parent, a, ~u64{0}, child, TransitionOutcome::Pruned);
                }
            }
    };

    while (!stop && layer_begin < layer_end)
    {
        cands.clear();
        words.clear();
        adds_buf.clear();
        binding.clear();

        // 1. pop and generate
        for (u32 id = layer_begin; id < layer_end; ++id)
        {
            if (c.out_of_time())
            {
                finish(SearchStatus::OutOfTime);
                stop = true;
                break;
            }
            if (cancel.requested())
            {
                finish(SearchStatus::Cancelled);
                stop = true;
                break;
            }
            if (out_of_memory(budget, held))
            {
                finish(SearchStatus::OutOfMemory);
                stop = true;
                break;
            }
            const StateView sv = nodes.view(id, scratch);
            cur.assign(sv.w, sv.w + sv.nw);
            const u32 n = sv.nw;
            const StateView cv{cur.data(), n, nullptr, 0};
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
                out.plan = nodes.plan(id);
                out.goal_state = State(cur.data(), n);
                stop = true;
                break;
            }
            if (st.expanded >= budget.max_expanded)
            {
                finish(SearchStatus::OutOfStates);
                stop = true;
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
                        stop = true;
                        break;
                    }
                }
            }
            if (nodes.skip(id) || nodes.depth(id) >= budget.max_depth)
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
            succ.generate<true>(
                [&](u32 s, const ObjectId* b, const Delta& d) -> bool
                {
                    // the time and the token inside the expansion, every k_check_transitions transitions
                    if (st.generated % k_check_transitions == k_check_transitions - 1 &&
                        (c.out_of_time() || cancel.requested() || out_of_memory(budget, held)))
                    {
                        finish(c.out_of_time()      ? SearchStatus::OutOfTime
                               : cancel.requested() ? SearchStatus::Cancelled
                                                    : SearchStatus::OutOfMemory);
                        stop = true;
                        return false;
                    }
                    ++st.generated;
                    const u32 nn = apply_delta(cur.data(), n, d, next);
                    Candidate x{id, s, binding.size(), words.size(), nn, adds_buf.size(), 0};
                    binding.insert(binding.end(), b, b + succ.arity(s));
                    words.insert(words.end(), next.data(), next.data() + nn);
                    for (SlotId a : d.add)
                        if (!bits::test(cur.data(), n, a.v) &&
                            std::find(adds_buf.begin() + static_cast<std::ptrdiff_t>(x.aoff), adds_buf.end(), a.v) == adds_buf.end())
                            adds_buf.push_back(a.v);
                    x.alen = static_cast<u32>(adds_buf.size() - x.aoff);
                    cands.push_back(x);
                    return true;
                },
                o.witness_pruning, o.canonical_order);
            if (stop)
                break;
        }
        if (stop)
        {
            discard_pending();
            break;
        }

        // 2. order the layer, with the parents' states at hand (compact ones decoded into parent_words)
        const u32 m = static_cast<u32>(cands.size());
        const u32 L = layer_end - layer_begin;
        parent_view.assign(L, StateView{});
        parent_seen.assign(L, 0);
        usize decoded = 0;
        for (const Candidate& x : cands)
            if (!parent_seen[x.parent - layer_begin])
            {
                parent_seen[x.parent - layer_begin] = 1;
                if (nodes.compact(x.parent))
                    decoded += nodes.width(x.parent);
            }
        parent_words.assign(decoded, 0);
        decoded = 0;
        for (u32 i = 0; i < L; ++i)
            if (parent_seen[i])
            {
                const u32 p = layer_begin + i;
                const StateView v = nodes.view(p, scratch);
                if (!nodes.compact(p))
                {
                    parent_view[i] = v;
                    continue;
                }
                std::copy_n(v.w, v.nw, parent_words.data() + decoded);
                parent_view[i] = {parent_words.data() + decoded, v.nw, nullptr, 0};
                decoded += v.nw;
            }
        views.clear();
        views.reserve(m);
        for (const Candidate& x : cands)
            views.push_back({parent_view[x.parent - layer_begin],
                             ActionLabel{SchemaId{x.schema}, std::span<const ObjectId>(binding.data() + x.boff, succ.arity(x.schema))},
                             StateView{words.data() + x.woff, x.wlen, nullptr, 0}});
        order.clear();
        o.transition_ordering->order(task, views, order);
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

        // 3. admit in that order
        const u32 next_begin = nodes.size();
        for (u32 i : perm)
        {
            Candidate& x = cands[i];
            const StateView pv = parent_view[x.parent - layer_begin];
            const StateView child{words.data() + x.woff, x.wlen, nullptr, 0};
            const std::span<const ObjectId> b(binding.data() + x.boff, succ.arity(x.schema));
            auto reject = [&](TransitionOutcome outcome = TransitionOutcome::Pruned)
            {
                x.reported = true;
                if (sink)
                    sink->transition(x.parent, x.schema, b.data(), static_cast<u32>(b.size()), child, k_none, outcome);
                if (obs)
                {
                    const Action a(SchemaId{x.schema}, std::vector<ObjectId>(b.begin(), b.end()));
                    obs->on_generate(x.parent, a, ~u64{0}, child, false);
                    obs->on_prune(x.parent, a, child);
                    obs->on_transition(x.parent, a, ~u64{0}, child, outcome);
                }
            };
            if (!c.blocked.empty() && c.blocked.contains(child))
            {
                ++st.blocked;  // checked first: a blocked state marks no tuple
                reject(TransitionOutcome::Blocked);
                continue;
            }
            if (bits::equal(child.w, child.nw, pv.w, pv.nw))
            {
                reject(TransitionOutcome::SelfLoop);
                continue;
            }
            adds.assign(adds_buf.begin() + static_cast<std::ptrdiff_t>(x.aoff), adds_buf.begin() + static_cast<std::ptrdiff_t>(x.aoff + x.alen));
            u32 mx = 0;
            for (u32 a : adds)
                mx = std::max(mx, a);
            if (!adds.empty() && mx >= table.capacity()) [[unlikely]]
                table.reserve(std::max<u32>(task.atoms().fluent_slots(), mx + 1));
            bool skip = false;
            if (root_continuation && x.parent == 0)
            {
                // the optimized IW(1) root: every new successor other than the root enters, the non-novel ones
                // are not expanded
                if (root_seen.find(nodes, child.w, child.nw) != SeenStates::k_none)
                {
                    reject(TransitionOutcome::Duplicate);
                    continue;
                }
                skip = adds.empty() || !table.test<true>(pv.w, pv.nw, child.w, child.nw, adds);
                root_seen.insert(child.w, child.nw, nodes.size());
            }
            else if (adds.empty() || !table.test<true>(pv.w, pv.nw, child.w, child.nw, adds))
            {
                reject();
                continue;
            }
            if (nodes.size() >= budget.max_states)  // the root alone fills the tree
            {
                finish(SearchStatus::OutOfStates);
                stop = true;
                break;
            }
            x.reported = true;
            if (sink)
                sink->transition(x.parent, x.schema, b.data(), static_cast<u32>(b.size()), child, nodes.size(), TransitionOutcome::Opened);
            if (obs)
            {
                const Action a(SchemaId{x.schema}, std::vector<ObjectId>(b.begin(), b.end()));
                obs->on_generate(x.parent, a, nodes.size(), child, true);
                obs->on_transition(x.parent, a, nodes.size(), child, TransitionOutcome::Opened);
            }
            nodes.push(child.w, child.nw, x.parent, x.schema, b.data(), static_cast<u32>(b.size()), nodes.depth(x.parent) + 1, skip);
            ++st.generated_in_tree;
            if (nodes.size() >= budget.max_states)
            {
                finish(SearchStatus::OutOfStates);
                stop = true;
                break;
            }
        }
        if (stop)
            discard_pending();
        layer_begin = next_begin;
        layer_end = nodes.size();
    }
    if (!status_set)
        st.status = SearchStatus::Exhausted;
    out.table_bytes = table.bytes();
    out.node_bytes = node_bytes();
    if (sink)
    {
        nodes.release(*sink);
        st.tree = sink->finish(succ, goal);
        out.node_bytes = std::max(out.node_bytes, tree_bytes(*st.tree) + c.kept_tree_bytes);
    }
    st.seconds = std::chrono::duration<double>(Clock::now() - t0).count();
}
}  // namespace mymyr::search::detail
