// Device enforced hill-climbing (include/mymyr/cuda/ehc.hpp). The queue and the bookkeeping of a lookahead are on the
// host, as in search::ehc; the device keeps the states, evaluates the next states of the queue in one batch (with their
// relaxed plans) and expands those the CPU search would expand before it reaches a better one. The host then replays
// the CPU's expansion over the successors in candidate order, so that what the search counts and finds is the CPU's.

#include "mymyr/cuda/ehc.hpp"

#include "best_first_run.hpp"
#include "row_layout.hpp"

#include "mymyr/cuda/astar_kernels.hpp"
#include "mymyr/cuda/gbfs.hpp"
#include "mymyr/cuda/generator.hpp"
#include "mymyr/cuda/numeric.hpp"
#include "mymyr/cuda/numeric_kernels.hpp"
#include "mymyr/cuda/state_set.hpp"
#include "mymyr/cuda/waits.hpp"
#include "mymyr/heuristics/action_costs.hpp"
#include "mymyr/heuristics/heuristic.hpp"
#include "mymyr/heuristics/relaxed_task.hpp"
#include "mymyr/successor/successors.hpp"
#include "mymyr/task/workspace.hpp"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace mymyr::cuda
{
namespace
{
using Clock = std::chrono::steady_clock;
using Helpful = search::EhcOptions::Helpful;
using Fallback = search::EhcOptions::Fallback;
using search::SearchStatus;
constexpr u32 k_none = ~u32{0};
/// The first batch of a lookahead (it doubles up to DeviceEhcOptions::batch: most lookaheads find a better state among
/// their first states).
constexpr u32 k_first_batch = 8;
/// The most parents of one expansion launch.
constexpr u32 k_chunk = 4096;

double s_since(Clock::time_point t0) { return std::chrono::duration<double>(Clock::now() - t0).count(); }

template<class T>
T* allocate(Scratch& scratch, const ContextPtr& ctx, u64 n, cudaStream_t s)
{
    return static_cast<T*>(scratch.ensure(ctx, std::max<u64>(n, 1) * sizeof(T), s));
}
template<class T>
void download(T* dst, const T* src, u64 n, cudaStream_t s)
{
    if (n)
        HostWait("the search's progress").copy(dst, src, n * sizeof(T), cudaMemcpyDeviceToHost, s);
}

/// A state entered by the current lookahead: the path to it from the lookahead's start.
struct Visit
{
    u32 parent;  // visit index (k_none: the lookahead's start)
    u32 id;      // state id in the device store
    u32 schema;
    u64 boff;    // binding in Climb::bind
    u32 depth;   // actions below the lookahead's start
};

/// The successors of a chunk of parents, on the host: segment i belongs to the i-th parent.
struct Successes
{
    std::vector<u32> begin;    // [parents + 1] candidates of parent i
    std::vector<u32> schema, binding;
    std::vector<u8> kept;      // the candidate is generated (helpful actions: a preferred operator)
    std::vector<u32> row;      // kept candidates: its index among them
    std::vector<u32> id;       // by kept index: the state's id
    std::vector<u8> goal;      // by kept index
    std::vector<f64> metric;   // by kept index, with a state metric: its value (NaN: undefined), else empty
};

class Climb
{
public:
    Climb(ContextPtr context, TaskPtr of, const DeviceEhcOptions& options, search::EhcResult& result,
          DeviceEhcStats& stats)
        : ctx(std::move(context)), task(std::move(of)), o(options), so(options.search), r(result), st(stats),
          s(ctx->stream()),
          gen(ctx, task, s), costs(*task)
    {
    }

    /// Grounds and uploads the heuristic.
    void prepare()
    {
        if (so.heuristic.kind != heuristics::Kind::Blind)
        {
            DeviceHeuristicOptions ho = o.heuristic;
            ho.kind = so.heuristic.kind;
            ho.costs = so.heuristic.costs;
            ho.budget = so.heuristic.budget;
            if (so.heuristic.relaxed)
                ho.relaxed = so.heuristic.relaxed;
            heuristic = std::make_unique<DeviceHeuristic>(ctx, task, ho);
            plan_words = heuristic->plan_words();
        }
    }

    /// Resolves the helpful-actions mode (false: the search fails, status and message set).
    bool resolve_helpful()
    {
        mode = so.helpful_actions;
        // by the kind: a grounding without ground actions has plans of no words, and preferred operators all the same
        const bool has = so.heuristic.kind == heuristics::Kind::FF || so.heuristic.kind == heuristics::Kind::SetAdditive;
        if (mode == Helpful::Auto)
            mode = has ? Helpful::First : Helpful::Off;
        else if (mode != Helpful::Off && !has)
        {
            r.status = SearchStatus::Failed;
            r.message =
                std::string("mymyr ehc: helpful actions need a heuristic with preferred operators (ff, set_additive, "
                                    "lmcount, or a heuristic that provides them); '") +
                        heuristics::to_string(so.heuristic.kind) + "' has none";
            return false;
        }
        return true;
    }

    /// Hill-climbing from the start state; false when it failed (a lookahead found no better state).
    bool run(Clock::time_point t0);

    [[nodiscard]] u64 state_count() const { return states; }
    [[nodiscard]] u64 device_memory() const { return arena.size() + table.size(); }
    [[nodiscard]] const std::shared_ptr<const heuristics::RelaxedTask>* grounding() const
    {
        return heuristic ? &heuristic->grounding() : nullptr;
    }
    void finish_stats()
    {
        // the heuristic's statistics are hill-climbing's: what the CPU search's evaluations would be
        r.heuristic.evaluations = r.ehc.evaluations;
        r.heuristic.dead_ends = r.dead_ends;
        if (heuristic)
        {
            st.heuristic = heuristic->stats();
            r.heuristic.lifted = std::min(st.heuristic.fallbacks, r.ehc.evaluations);
            r.heuristic.grounded = r.ehc.evaluations - r.heuristic.lifted;
            r.heuristic.grounding_seconds = st.heuristic.grounding_seconds;
        }
        st.uploads = gen.uploads();
        st.table_slots = table_capacity;
        st.device_bytes = ctx->usage().used_high;
        gen.mark_last_use();
    }
    [[noreturn]] void refuse_memory_failure(u64 bytes) const
    {
        refuse_allocation_failure(*ctx, "device EHC", "the lookahead's states and buffers", bytes,
                                  held_text(*ctx, {{"state rows", arena.size()}, {"state table", table.size()}}),
                                  "Lower batch, raise the Context's max_bytes, or use the CPU search.");
    }

private:
    enum class Step : u8
    {
        Improved,  // committed to a better state
        Failed,    // no better state below the current one
        Stop,      // solved, or stopped by a budget (the status is set)
    };

    /// The budgets the CPU search checks before it takes a state.
    bool keep_going()
    {
        if (so.control.cancel.requested())
            r.status = SearchStatus::Cancelled;
        else if (timed && Clock::now() >= deadline)
            r.status = SearchStatus::OutOfTime;
        else if (r.stats.expanded >= so.control.budget.max_expanded)
            r.status = SearchStatus::OutOfStates;
        else
            return true;
        return false;
    }

    /// Room for `n` states of rows of `width` words (re-laid and rehashed as needed).
    void ensure(u64 n, u32 width)
    {
        if (slots)
            check_numeric_row(width);
        if (n > state_set::k_max_states)
            throw std::length_error("mymyr: device EHC exceeds the state id limit");
        bool rehash = false;
        if (n > arena_capacity || width != W)
        {
            const u64 cap = std::max<u64>({n, arena_capacity + arena_capacity / 2, 64});
            DeviceBuffer next(ctx, cap * width * sizeof(u64), s);
            if (arena.data())
            {
                if (width == W)
                    check(cudaMemcpyAsync(next.data(), arena.data(), u64{stored} * W * sizeof(u64),
                                          cudaMemcpyDeviceToDevice, s),
                          "cudaMemcpyAsync (EHC states)");
                else
                {
                    if (slots)
                    {
                        auto view = gen.view();
                        view.numeric.storage = 0;
                        check(numeric::launch_convert(view, static_cast<const u64*>(arena.data()), W, W - slots,
                                                      static_cast<u64*>(next.data()), width, width - slots, stored,
                                                      true, s),
                              "numeric::launch_convert");
                    }
                    else
                        check(state_set::launch_relayout(static_cast<const u64*>(arena.data()), W,
                                                         static_cast<u64*>(next.data()),
                                                         width, stored, s),
                              "launch_relayout");
                    ++st.widenings;
                    rehash = true;
                }
            }
            arena = std::move(next);
            arena_capacity = cap;
            W = width;
        }
        const u64 table_need = std::bit_ceil(std::max<u64>(1024, n * 2));
        if (table_need > table_capacity)
        {
            table = DeviceBuffer(ctx, table_need * sizeof(u64), s);
            table_capacity = table_need;
            rehash = true;
        }
        if (rehash)
        {
            check(cudaMemsetAsync(table.data(), 0, table_capacity * sizeof(u64), s),
                  "cudaMemsetAsync (EHC state table)");
            if (stored)
                check(state_set::launch_rehash(tab(), rows_of_states(), stored, s), "state_set::launch_rehash");
            ++st.rehashes;
        }
    }
    [[nodiscard]] state_set::Table tab() const { return {static_cast<u64*>(table.data()), table_capacity - 1}; }
    [[nodiscard]] state_set::Rows rows_of_states() const { return {static_cast<const u64*>(arena.data()), W}; }

    [[nodiscard]] State load(u32 id)
    {
        std::vector<u64> row(W);
        download(row.data(), static_cast<const u64*>(arena.data()) + u64{id} * W, W, s);
        wait(s, "the search's progress");
        return numeric::decode(*task, row.data(), W);
    }

    /// The rows of the states `states_ids` into `out`.
    u64* gather(const std::vector<u32>& ids, Scratch& id_scratch, Scratch& out)
    {
        const u64 n = ids.size();
        auto* d_ids = allocate<u32>(id_scratch, ctx, n, s);
        enqueue_upload(d_ids, ids.data(), n * sizeof(u32), s);
        auto* rows = allocate<u64>(out, ctx, n * W, s);
        check(bfk::launch_gather_rows(static_cast<const u64*>(arena.data()), W, d_ids, static_cast<u32>(n), nullptr,
                                      rows, s),
              "bfk::launch_gather_rows");
        return rows;
    }

    /// h of the states `ids` into h; with plans, their relaxed plans [n * plan_words] into plans.
    void evaluate(const std::vector<u32>& ids, std::vector<f64>& h, std::vector<u32>* plans)
    {
        const u32 n = static_cast<u32>(ids.size());
        h.assign(n, 0);
        if (plans)
            plans->assign(u64{n} * plan_words, 0);
        if (!heuristic || n == 0)
            return;
        const u64* rows = gather(ids, eval_ids, eval_rows);
        auto* dh = allocate<f64>(eval_h, ctx, n, s);
        u32* dp = plans ? allocate<u32>(eval_plans, ctx, u64{n} * plan_words, s) : nullptr;
        heuristic->evaluate(rows, W, W - slots, n, dh, dp, s);
        download(h.data(), dh, n, s);
        if (plans)
            download(plans->data(), dp, plans->size(), s);
        wait(s, "the search's progress");
        st.evaluated += n;
    }

    /// The successors of `parents` (state ids), those of a preferred operator of plans row plan_row[i] when helpful,
    /// deduplicated into the store, with their goal flags.
    void expand(const std::vector<u32>& parents, const std::vector<u32>& plan_row, const std::vector<u32>& plans,
                bool helpful,
                Successes& out);

    [[nodiscard]] std::vector<Action> plan_to(u32 v) const
    {
        std::vector<Action> out = plan;
        const usize at = out.size();
        for (u32 x = v; visits[x].parent != k_none; x = visits[x].parent)
        {
            const Visit& vx = visits[x];
            out.push_back(action(vx.schema, bind.data() + vx.boff));
        }
        std::reverse(out.begin() + static_cast<std::ptrdiff_t>(at), out.end());
        return out;
    }
    [[nodiscard]] Action action(u32 schema, const u32* b) const
    {
        const u32 arity = task->compiled().schemas[schema].arity;
        std::vector<ObjectId> binding(arity);
        for (u32 j = 0; j < arity; ++j)
            binding[j] = ObjectId{b[j]};
        return Action(SchemaId{schema}, std::move(binding));
    }

    void solved(std::vector<Action> actions, State goal, const State& start)
    {
        r.status = SearchStatus::Solved;
        r.plan = std::move(actions);
        r.cost = g0 + static_cast<f64>(r.plan.size());
        r.goal_state = std::move(goal);
        if (!costs.unit())
        {
            const WorkspaceLease lease = task->workspace();
            r.cost = heuristics::plan_metric(lease->successors(), costs, start, g0, r.plan);
        }
    }

    void mark(u32 id)
    {
        if (id >= seen.size())
            seen.resize(std::max<usize>(id + 1, seen.size() * 2), 0);
        seen[id] = epoch;
    }
    [[nodiscard]] bool was_seen(u32 id) const noexcept { return id < seen.size() && seen[id] == epoch; }

    Step lookahead(bool helpful, const State& start);

    ContextPtr ctx;
    TaskPtr task;
    const DeviceEhcOptions& o;
    const search::EhcOptions& so;
    search::EhcResult& r;
    DeviceEhcStats& st;
    cudaStream_t s;
    ChunkGenerator gen;
    heuristics::ActionCosts costs;
    std::unique_ptr<DeviceHeuristic> heuristic;  // null: blind
    u32 plan_words = 0;
    Helpful mode = Helpful::Off;
    Clock::time_point deadline;
    bool timed = false;
    f64 g0 = 0;
    // the store: state rows [atoms | numeric values] and the state set
    u32 W = 1, slots = 0;
    u64 arena_capacity = 0, table_capacity = 0;
    DeviceBuffer arena, table;
    u32 stored = 0;   // states the device store holds (a chunk may be ahead of the replay)
    u32 states = 0;   // states the search counts
    Scratch eval_ids, eval_rows, eval_h, eval_plans;
    Scratch p_ids, p_rows, candidates, labels_binding, labels_schema, labels_parent, control, k_ids, kept, flags;
    Scratch slots_of, ranks, scan, id_of;  // the state set's
    Scratch metrics;
    // the current state, its relaxed plan and the plan to it
    u32 root = 0;
    f64 root_h = 0;
    std::vector<u32> root_plan;
    std::vector<Action> plan;
    // the current lookahead
    u32 epoch = 0;
    std::vector<u32> seen;  // per state id: the lookahead that entered it last
    std::vector<Visit> visits;
    std::vector<u32> bind;
    std::vector<u32> queue;
};

void Climb::expand(const std::vector<u32>& parents, const std::vector<u32>& plan_row, const std::vector<u32>& plans,
                   bool helpful,
                   Successes& out)
{
    const u32 n = static_cast<u32>(parents.size()), S = gen.num_schemas(), L = gen.label_width();
    const bool witness = so.witness_pruning, canonical = so.canonical_order;
    ++st.chunks;
    st.expanded += n;
    std::vector<u64> host_rows;
    ChunkInput input;
    auto begin_chunk = [&]
    {
        input.states = gather(parents, p_ids, p_rows);
        input.words = W;
        input.stride = input.host_stride = W;
        input.rows = n;
        if (gen.needs_host(witness))
        {
            host_rows.resize(u64{n} * W);
            download(host_rows.data(), input.states, host_rows.size(), s);
            wait(s, "the search's progress");
            input.host_states = host_rows.data();
        }
        gen.begin(input, witness, canonical);
        gen.views();
        gen.count();
    };
    begin_chunk();
    std::vector<u32> offsets(u64{n} * S + 1);
    download(offsets.data(), gen.seg_offsets(), offsets.size(), s);
    wait(s, "the search's progress");
    const u32 T = offsets.back();
    out.begin.resize(u64{n} + 1);
    for (u32 i = 0; i <= n; ++i)
        out.begin[i] = offsets[u64{i} * S];
    out.kept.assign(T, 0);
    out.row.assign(T, 0);
    out.id.clear();
    out.goal.clear();
    out.metric.clear();
    out.schema.assign(T, 0);
    out.binding.assign(u64{T} * L, 0);
    if (!T)
        return;
    st.candidates += T;

    auto* d_binding = allocate<u32>(labels_binding, ctx, u64{T} * L, s);
    auto* d_schema = allocate<u32>(labels_schema, ctx, T, s);
    auto* d_parent = allocate<u32>(labels_parent, ctx, T, s);
    auto* d_control = allocate<u32>(control, ctx, 3, s);
    lifted::Labels labels{d_binding, d_schema, d_parent, T, L};
    labels.error = d_control + 1;
    u64* cand = nullptr;
    for (;;)
    {
        cand = allocate<u64>(candidates, ctx, u64{T} * W, s);
        check(cudaMemsetAsync(d_control, 0, 3 * sizeof(u32), s), "cudaMemsetAsync (EHC control)");
        gen.write(labels, cand, W, d_control);
        const bool missing = gen.resolve_missing();
        u32 need = 0;
        download(&need, d_control, 1, s);
        wait(s, "the search's progress");
        need = std::max(need, gen.host_words_needed(W));
        if (need <= W - slots && !missing)
            break;
        // room for the task's atoms, then the chunk again
        ensure(u64{stored} + T, std::max({W, search_row_words(need, slots), search_row_words(task->words(), slots)}));
        begin_chunk();
    }
    download(out.schema.data(), d_schema, T, s);
    download(out.binding.data(), d_binding, u64{T} * L, s);
    std::vector<u32> of(T);
    download(of.data(), d_parent, T, s);
    wait(s, "the search's progress");

    // the generated candidates: all, or those of a preferred operator of their parent
    std::vector<u32> keep;
    keep.reserve(T);
    std::vector<ObjectId> b;
    for (u32 c = 0; c < T; ++c)
    {
        if (helpful)
        {
            const u32 schema = out.schema[c], arity = task->compiled().schemas[schema].arity;
            b.assign(arity, ObjectId{0});
            for (u32 j = 0; j < arity; ++j)
                b[j] = ObjectId{out.binding[u64{c} * L + j]};
            const u32 a = heuristic->relaxed().find_ground_action(ActionLabel{SchemaId{schema}, b});
            const u64 first = u64{plan_row[of[c]]} * plan_words;  // the parent's relaxed plan
            if (a == heuristics::RelaxedTask::k_none || !(plans[first + a / 32] >> (a % 32) & 1u))
                continue;
        }
        out.kept[c] = 1;
        out.row[c] = static_cast<u32>(keep.size());
        keep.push_back(c);
    }
    const u32 K = static_cast<u32>(keep.size());
    out.id.assign(K, 0);
    out.goal.assign(K, 0);
    if (!K)
        return;
    ensure(u64{stored} + K, W);
    u64* rows = cand;
    if (K < T)
    {
        auto* d_keep = allocate<u32>(k_ids, ctx, K, s);
        enqueue_upload(d_keep, keep.data(), K * sizeof(u32), s);
        rows = allocate<u64>(kept, ctx, u64{K} * W, s);
        check(bfk::launch_gather_rows(cand, W, d_keep, K, nullptr, rows, s), "bfk::launch_gather_rows");
    }
    const bool host_goals = task->has_axioms() && !gen.device_axioms();
    auto* d_goal = allocate<u8>(flags, ctx, K, s);
    if (host_goals)
    {
        std::vector<u64> h_rows(u64{K} * W);
        download(h_rows.data(), rows, h_rows.size(), s);
        wait(s, "the search's progress");
        for (u32 i = 0; i < K; ++i)
            out.goal[i] = task->is_goal(numeric::decode(*task, h_rows.data() + u64{i} * W, W).view());
    }
    else
        gen.goal_flags(rows, W, W, K, nullptr, K, d_goal);
    f64* d_metric = nullptr;
    if (costs.kind() == heuristics::ActionCosts::Kind::StateMetric)
    {
        // (the search stops at a generated successor whose metric is undefined, as search::ehc: the replay raises it)
        const numeric::Metric metric{static_cast<u32>(costs.kind()), task->compiled().num.metric.begin,
                                     task->compiled().num.metric.end};
        d_metric = allocate<f64>(metrics, ctx, K, s);
        check(numeric::launch_metric(gen.view(), metric, rows, W, W - slots, K, d_metric, s), "numeric::launch_metric");
        out.metric.resize(K);
    }
    const state_set::Table table_view = tab();
    const state_set::Rows old = rows_of_states(), added{rows, W};
    auto* d_result = allocate<u32>(slots_of, ctx, K, s);
    auto* d_rank = allocate<u32>(ranks, ctx, u64{K} + 1, s);
    check(state_set::launch_insert(table_view, old, added, K, d_result, s), "state_set::launch_insert");
    const u64 scan_bytes = state_set::rank_temp_bytes(K);
    check(state_set::launch_rank(table_view, d_result, K, d_rank, scan.ensure(ctx, scan_bytes, s), scan_bytes, s),
          "state_set::launch_rank");
    state_set::Compact compact;
    compact.result = d_result;
    compact.rank = d_rank;
    compact.cand = rows;
    compact.arena_tail = static_cast<u64*>(arena.data()) + u64{stored} * W;
    compact.base = stored;
    compact.words = W;
    check(state_set::launch_compact(table_view, compact, K, s), "state_set::launch_compact");
    auto* d_id = allocate<u32>(id_of, ctx, K, s);
    check(state_set::launch_lookup(table_view, old, added, K, d_id, s), "state_set::launch_lookup");
    u32 fresh = 0;
    download(out.id.data(), d_id, K, s);
    download(&fresh, d_rank + K, 1, s);
    if (!host_goals)
        download(out.goal.data(), d_goal, K, s);
    if (d_metric)
        download(out.metric.data(), d_metric, K, s);
    wait(s, "the search's progress");
    stored += fresh;
}

Climb::Step Climb::lookahead(bool helpful, const State& start)
{
    ++r.ehc.lookaheads;
    ++epoch;
    visits.clear();
    bind.clear();
    queue.clear();
    visits.push_back({k_none, root, 0, 0, 0});
    mark(root);
    queue.push_back(0);
    const u32 max_depth = so.control.budget.max_depth;
    u32 head = 0, ahead = std::min(k_first_batch, o.batch);
    // whether the states' relaxed plans are needed: for this lookahead's expansions and the next one's start
    const bool want_plans = mode != Helpful::Off;
    Successes next;
    std::vector<u32> batch_ids, eval_at, parents, plan_rows, plans, row_of;
    std::vector<f64> h, hb;
    while (head < queue.size())
    {
        if (!keep_going())
            return Step::Stop;
        const u32 n = head == 0 ? 1u : static_cast<u32>(std::min<u64>(ahead, queue.size() - head));
        st.max_batch = std::max<u64>(st.max_batch, n);
        // the batch's states (the lookahead's start is not evaluated again)
        batch_ids.clear();
        eval_at.assign(n, k_none);
        for (u32 j = 0; j < n; ++j)
        {
            const u32 v = queue[head + j];
            if (v == 0)
                continue;
            eval_at[j] = static_cast<u32>(batch_ids.size());
            batch_ids.push_back(visits[v].id);
        }
        if (!batch_ids.empty())
        {
            ++st.batches;
            evaluate(batch_ids, hb, want_plans ? &plans : nullptr);
        }
        // the first better state of the batch; the states before it that are expanded
        u32 better = n;
        for (u32 j = 0; j < n; ++j)
            if (eval_at[j] != k_none && !std::isinf(hb[eval_at[j]]) && hb[eval_at[j]] < root_h)
            {
                better = j;
                break;
            }
        parents.clear();
        plan_rows.clear();
        row_of.assign(n, k_none);
        const u64 left = so.control.budget.max_expanded - r.stats.expanded;
        for (u32 j = 0; j < better && parents.size() < left; ++j)
        {
            const u32 v = queue[head + j];
            if (v != 0 && std::isinf(hb[eval_at[j]]))
                continue;
            if (plan.size() + visits[v].depth >= max_depth)
                continue;
            row_of[j] = static_cast<u32>(parents.size());
            parents.push_back(visits[v].id);
            plan_rows.push_back(v == 0 ? 0 : eval_at[j]);
        }
        const std::vector<u32>& of_plans = head == 0 ? root_plan : plans;
        // replay in queue order; the parents' successors are expanded in chunks, when the replay reaches them
        u32 chunk_first = 0, chunk_size = 0;
        for (u32 j = 0; j < std::min(n, better + 1); ++j)
        {
            if (!keep_going())
                return Step::Stop;
            const u32 v = queue[head + j];
            if (v != 0)
            {
                ++r.evaluations;
                const f64 hv = hb[eval_at[j]];
                if (std::isinf(hv))
                {
                    ++r.dead_ends;
                    ++r.stats.pruned;
                    continue;
                }
                if (hv < root_h)
                {
                    // commit: the path joins the plan, the state is the current one
                    plan = plan_to(v);
                    r.ehc.max_depth = std::max<u64>(r.ehc.max_depth, visits[v].depth);
                    ++r.ehc.improvements;
                    root = visits[v].id;
                    root_h = hv;
                    if (want_plans)
                        root_plan.assign(plans.begin() + static_cast<std::ptrdiff_t>(u64{eval_at[j]} * plan_words),
                                         plans.begin() + static_cast<std::ptrdiff_t>(u64{eval_at[j] + 1} * plan_words));
                    return Step::Improved;
                }
            }
            if (plan.size() + visits[v].depth >= max_depth)
            {
                ++r.stats.pruned;
                continue;
            }
            ++r.stats.expanded;
            if (states >= so.control.budget.max_states)
            {
                r.status = SearchStatus::OutOfStates;
                return Step::Stop;
            }
            const u32 p = row_of[j];
            if (p >= chunk_first + chunk_size)
            {
                chunk_first = p;
                chunk_size = static_cast<u32>(std::min<u64>(k_chunk, parents.size() - p));
                const std::vector<u32> chunk(parents.begin() + chunk_first, parents.begin() + chunk_first + chunk_size);
                const std::vector<u32> rows_of_chunk(plan_rows.begin() + chunk_first,
                                                     plan_rows.begin() + chunk_first + chunk_size);
                expand(chunk, rows_of_chunk, of_plans, helpful, next);
            }
            const u32 i = p - chunk_first, L = gen.label_width(), depth = visits[v].depth + 1;
            // the CPU's expansion: the successors in order into the store, then the goal tests of the new ones
            std::vector<std::pair<u32, bool>> fresh;  // (candidate, new to this lookahead)
            for (u32 c = next.begin[i]; c < next.begin[i + 1]; ++c)
            {
                if (!next.kept[c])
                    continue;
                ++r.stats.generated;
                if (!next.metric.empty() && std::isnan(next.metric[next.row[c]]))
                    costs.undefined_metric("a reached state");
                const u32 id = next.id[next.row[c]];
                const bool stored_now = id >= states;
                if (stored_now)
                    states = id + 1;
                const bool is_new = !was_seen(id);
                if (is_new)
                    mark(id);
                fresh.emplace_back(c, is_new);
                if (stored_now && states >= so.control.budget.max_states)
                {
                    r.status = SearchStatus::OutOfStates;
                    return Step::Stop;
                }
            }
            for (const auto& [c, is_new] : fresh)
            {
                if (!is_new)
                    continue;
                const u32 k = next.row[c], id = next.id[k];
                if (next.goal[k])
                {
                    r.ehc.max_depth = std::max<u64>(r.ehc.max_depth, depth);
                    std::vector<Action> actions = plan_to(v);
                    actions.push_back(action(next.schema[c], next.binding.data() + u64{c} * L));
                    solved(std::move(actions), load(id), start);
                    return Step::Stop;
                }
                visits.push_back({v, id, next.schema[c], bind.size(), depth});
                const u32* b = next.binding.data() + u64{c} * L;
                bind.insert(bind.end(), b, b + L);
                queue.push_back(static_cast<u32>(visits.size() - 1));
            }
        }
        head += n;
        ahead = static_cast<u32>(std::min<u64>(u64{ahead} * 2, o.batch));
    }
    return Step::Failed;
}

bool Climb::run(Clock::time_point t0)
{
    const search::Budget& b = so.control.budget;
    timed = std::isfinite(b.max_seconds);
    if (timed)
        deadline = t0 + std::chrono::duration_cast<Clock::duration>(
                            std::chrono::duration<double>(std::max(0.0, b.max_seconds)));
    const State start = so.start ? *so.start : task->initial_state();
    g0 = costs.initial(start.view());
    if (task->compiled().goal.unsatisfiable)
    {
        r.status = SearchStatus::Unsolvable;
        return true;
    }
    slots = task->numeric_slots();
    const u32 words = std::max<u32>(1, search_row_words(std::max(task->words(), start.size_words()), slots));
    ensure(1024, words);
    std::vector<u64> row(W);
    numeric::encode(*task, start.view(), row.data(), W);
    enqueue_upload(arena.data(), row.data(), W * sizeof(u64), s);
    stored = states = 1;
    check(state_set::launch_rehash(tab(), rows_of_states(), 1, s), "state_set::launch_rehash");
    if (task->is_goal(start.view()))
    {
        solved({}, start, start);
        return true;
    }
    {
        std::vector<f64> h;
        evaluate({0}, h, mode != Helpful::Off ? &root_plan : nullptr);
        ++r.evaluations;
        root_h = r.initial_h = h[0];
    }
    if (std::isinf(root_h))
    {
        ++r.dead_ends;
        r.status = SearchStatus::Unsolvable;
        return true;
    }
    bool helpful = mode != Helpful::Off;
    for (;;)
    {
        const Step step = lookahead(helpful, start);
        if (step == Step::Stop)
            return true;
        if (step == Step::Improved)
        {
            helpful = mode != Helpful::Off;
            continue;
        }
        if (helpful && mode == Helpful::First)
        {
            ++r.ehc.retries;
            helpful = false;
            continue;
        }
        r.ehc.failed = true;
        return false;
    }
}

/// The options of the device searches that decide what EHC refuses and what its fallback runs with.
DeviceBestFirstOptions best_first_options(const DeviceEhcOptions& o)
{
    DeviceBestFirstOptions g;
    const search::EhcOptions& so = o.search;
    g.search.control = so.control;
    g.search.heuristic = so.heuristic;
    g.search.evaluator = so.evaluator;
    g.search.start = so.start;
    g.search.witness_pruning = so.witness_pruning;
    g.search.canonical_order = so.canonical_order;
    g.batch = o.batch;
    g.heuristic = o.heuristic;
    return g;
}

/// Hill-climbing and the fallback into `out`.
void climb_and_fall_back(ContextPtr ctx, TaskPtr task, const DeviceEhcOptions& o, DeviceEhcResult& out)
{
    search::EhcResult& r = out.result;
    const DeviceGuard guard(ctx->device());
    const auto t0 = Clock::now();
    try
    {
        (void)heuristics::ActionCosts(*task);
    }
    catch (const std::invalid_argument& e)
    {
        r.status = SearchStatus::Failed;
        r.message = e.what();
        return;
    }
    // a task with numeric values fails on an undefined metric value with status Failed, as search::ehc
    const auto failed = [&](const std::domain_error& error)
    {
        if (!task->numeric_slots())
            throw;
        r.status = SearchStatus::Failed;
        r.message = error.what();
        r.plan.clear();
        r.cost = 0;
        r.goal_state.reset();
    };
    Climb climb(ctx, task, o, r, out.device);
    bool done = false;
    const auto search_t0 = Clock::now();
    try
    {
        climb.prepare();
        r.setup_seconds = s_since(t0);
        if (!climb.resolve_helpful())
            return;
        r.store = "device";
        r.queue = "fifo";
        done = climb.run(t0);
        r.stats.seconds = s_since(search_t0);
    }
    catch (const std::domain_error& e)
    {
        failed(e);
        done = true;  // no fallback
        r.stats.seconds = s_since(t0) - r.setup_seconds;
    }
    catch (const CudaError& e)
    {
        if (!out_of_memory(e))
            throw;
        climb.refuse_memory_failure(e.bytes());
    }
    r.ehc.expanded = r.stats.expanded;
    r.ehc.evaluations = r.evaluations;
    r.stats.states = climb.state_count();
    r.stats.memory_bytes = climb.device_memory();
    climb.finish_stats();
    if (!done && o.search.fallback == Fallback::None)
        r.status = SearchStatus::Exhausted;  // hill-climbing failed
    if (!done && o.search.fallback == Fallback::Gbfs)
    {
        // greedy best-first search from the start state with the same heuristic and the rest of the budget
        r.ehc.fallback = true;
        DeviceBestFirstOptions g = best_first_options(o);
        if (const auto* grounding = climb.grounding())
            g.search.heuristic.relaxed = *grounding;
        search::Budget& b = g.search.control.budget;
        if (std::isfinite(b.max_seconds))
            b.max_seconds = std::max(0.0, b.max_seconds - s_since(t0));
        if (b.max_expanded != std::numeric_limits<u64>::max())
            b.max_expanded -= std::min(b.max_expanded, r.stats.expanded);
        if (b.max_states != std::numeric_limits<u64>::max())
            b.max_states -= std::min<u64>(b.max_states, climb.state_count());
        DeviceBestFirstResult f;
        try
        {
            f = detail::best_first(ctx, task, g, true);
        }
        catch (const std::domain_error& e)
        {
            failed(e);
            r.stats.seconds = s_since(t0) - r.setup_seconds;
            return;
        }
        search::BestFirstResult& x = f.result;
        out.device.fallback = f.device;
        r.status = x.status;
        r.plan = std::move(x.plan);
        r.cost = x.cost;
        r.goal_state = std::move(x.goal_state);
        r.message = std::move(x.message);
        r.stats.expanded += x.stats.expanded;
        r.stats.generated += x.stats.generated;
        r.stats.pruned += x.stats.pruned;
        r.stats.states += x.stats.states;
        r.stats.memory_bytes = std::max(r.stats.memory_bytes, x.stats.memory_bytes);
        r.stats.seconds = s_since(t0) - r.setup_seconds;
        r.evaluations += x.evaluations;
        r.dead_ends += x.dead_ends;
        r.heuristic.evaluations += x.heuristic.evaluations;
        r.heuristic.grounded += x.heuristic.grounded;
        r.heuristic.lifted += x.heuristic.lifted;
        r.heuristic.dead_ends += x.heuristic.dead_ends;
        r.store = x.store;
        r.queue = x.queue;
    }
}
}  // namespace

DeviceEhcResult ehc(ContextPtr ctx, TaskPtr task, const DeviceEhcOptions& options)
{
    if (task)
        task->require_deterministic("ehc");
    const WaitScope scope("ehc", "the search's progress");
    if (!ctx || !task)
        throw std::invalid_argument("mymyr: device EHC: null context or task");
    const Fallback f = options.search.fallback;
    if (f != Fallback::Gbfs && f != Fallback::None)
        throw std::invalid_argument("mymyr ehc: unknown fallback");
    const Helpful h = options.search.helpful_actions;
    if (h != Helpful::Auto && h != Helpful::Off && h != Helpful::Only && h != Helpful::First)
        throw std::invalid_argument("mymyr ehc: unknown helpful_actions mode");
    if (const std::string why = best_first_unsupported(*task, best_first_options(options)); !why.empty())
        throw std::invalid_argument("mymyr: the CUDA backend cannot run this search: " + why);
    DeviceEhcResult out;
    out.result.algorithm = "ehc (device)";
    climb_and_fall_back(std::move(ctx), task, options, out);
    out.result.fluent_slots = task->atoms().fluent_slots();
    return out;
}
}  // namespace mymyr::cuda
