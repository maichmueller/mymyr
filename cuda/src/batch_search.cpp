// The host side of the searches of a batch on the device (include/mymyr/cuda/batch_search.hpp).

#include "mymyr/cuda/batch_search.hpp"

#include "cost_program_build.hpp"
#include "mymyr/cuda/expand.hpp"
#include "mymyr/cuda/row_goals.hpp"
#include "mymyr/cuda/tree_search_kernels.hpp"
#include "mymyr/cuda/waits.hpp"

#include "mymyr/rl/step_costs.hpp"
#include "mymyr/rl/tree_search.hpp"  // k_flat_exponent
#include "mymyr/task/task.hpp"

#include <algorithm>
#include <cstring>
#include <stdexcept>

namespace mymyr::cuda
{
namespace bs = rl::batch_search;

struct DeviceBatchSearch::Impl
{
    ContextPtr ctx;
    rl::TaskSuitePtr suite;
    u32 domain = 0;
    std::unique_ptr<rl::HostBatchSearch> host;
    std::unique_ptr<DeviceExpander> expander;
    std::unique_ptr<RowGoals> row_goals;  // IW: the goals of the starts
    costs::Programs programs;
    DeviceBuffer initial_rows, local_ids, bits;
    searchk::Config c;
    rl::tree_search::Params tree_params;  // tree search
    u32 numeric = 0;  // the numeric words of the domain's table

    [[nodiscard]] searchk::Args args(const rl::BatchSearchArrays& a, const BatchSearchScratch& d) const
    {
        searchk::Args x;
        x.c = c;
        x.t.initial_rows = static_cast<const u64*>(initial_rows.data());
        x.t.local_ids = static_cast<const i32*>(local_ids.data());
        x.t.bits = static_cast<const u8*>(bits.data());
        x.t.program = programs.view;
        x.t.instances = suite->size();
        x.a = a;
        x.d = d.d;
        x.d.scan_bytes = scan_size;
        return x;
    }
    u64 scan_size = 0;

    [[nodiscard]] bool lookahead() const noexcept { return c.algorithm == static_cast<u32>(bs::Algorithm::Iw); }
    [[nodiscard]] bool tree() const noexcept { return c.algorithm == static_cast<u32>(bs::Algorithm::Tree); }

    static void ran(cudaError_t e) { check(e, "BatchSearch"); }

    /// The expansion of the gathered parents into the successor arrays.
    [[nodiscard]] rl::Expansion successors(const searchk::Args& x, const BatchSearchScratch& d, bool goals) const
    {
        const bool widened = numeric != 0 && numeric < c.NN;
        rl::Expansion out;
        out.capacity = c.M;
        out.words = numeric ? c.W : c.R;
        out.numeric_words = numeric;
        out.label_width = c.L;
        out.succ = widened ? d.wide : x.a.succ;
        out.parent = x.a.succ_parent;
        out.schema = x.a.succ_schema;
        out.binding = c.L ? x.a.succ_binding : nullptr;
        out.goal = goals ? nullptr : x.a.succ_goal;
        out.offsets = x.a.offsets;
        return out;
    }
    [[nodiscard]] rl::StateBatchView parents(const searchk::Args& x, u64 rows) const
    {
        return {x.a.parent_states, rows, c.W, c.R, numeric};
    }
    static constexpr rl::ExpandOptions k_options{.canonical_order = true, .witness_pruning = false, .validate = false};

    void before(const searchk::Args& x, cudaStream_t s) const
    {
        ran(searchk::launch_begin(x, s));
        if (tree())
        {
            ran(searchk::launch_tree_select(x, tree_params, s));
            ran(searchk::launch_tree_gather(x, tree_params, s));
            return;
        }
        if (!lookahead())  // (IW selects its next parents at the end of a step)
            ran(searchk::launch_select(x, s));
        if (c.stale)
            ran(searchk::launch_compact_stale(x, s));
        ran(searchk::launch_gather(x, s));
    }

    void after(const searchk::Args& x, const BatchSearchScratch& d, cudaStream_t s) const
    {
        if (numeric != 0 && numeric < c.NN)
            ran(searchk::launch_widen(x, d.wide, numeric, s));
        if (tree())
        {
            ran(searchk::launch_tree_accept(x, tree_params, s));
            ran(searchk::launch_action_batch(x, s));
            ran(searchk::launch_count_running(x, s));
            return;
        }
        ran(searchk::launch_accept(x, s));
        if (lookahead())
            ran(searchk::launch_iw_apply(x, s));
        else if (c.scores != static_cast<u32>(bs::Scores::State))
            ran(searchk::launch_action_batch(x, s));
        else
        {
            ran(searchk::launch_apply(x, nullptr, s));
            ran(searchk::launch_collect(x, s));
        }
        ran(searchk::launch_count_running(x, s));
    }
};

DeviceBatchSearch::DeviceBatchSearch(ContextPtr ctx, rl::TaskSuitePtr suite, u32 domain,
                                     const rl::BatchSearchConfig& config)
    : m(std::make_unique<Impl>())
{
    if (!ctx || !suite)
        throw std::invalid_argument("mymyr: BatchSearch: null context or table");
    Impl& I = *m;
    I.ctx = std::move(ctx);
    I.suite = std::move(suite);
    I.domain = domain;
    if (domain >= I.suite->num_domains())
        throw std::invalid_argument("mymyr: BatchSearch: no such domain");
    I.host = std::make_unique<rl::HostBatchSearch>(I.suite, config, nullptr);
    DeviceGuard guard(I.ctx->device());
    const PassiveWaits constructing;
    const cudaStream_t s = I.ctx->stream();
    const rl::TaskSuite& t = *I.suite;

    // (the host fills in the sizes and costs that a tree search's options imply)
    const bool tree = config.algorithm == bs::Algorithm::Tree;
    const rl::BatchSearchConfig& set = I.host->config();
    searchk::Config& c = I.c;
    if (tree)
        I.tree_params = I.host->tree_params();
    const bool astar = config.algorithm == bs::Algorithm::Astar;
    c.K = set.width;
    c.N = set.max_states;
    c.P = set.parents;
    c.M = set.successors;
    c.E = set.evaluations;
    c.W = t.words();
    c.NN = t.numeric_words();
    c.R = c.W + c.NN;
    c.L = t.label_width();
    c.algorithm = static_cast<u32>(config.algorithm);
    c.scores = static_cast<u32>(config.scores);
    c.reopen = config.reopen;
    c.stale = astar && config.max_expanded != ~u64{0};
    c.path_costs = !tree && (config.scores == bs::Scores::Policy || (!astar && !set.unit_costs));
    c.unit_costs = set.unit_costs;
    c.cheaper = !tree && config.scores == bs::Scores::Policy && !set.unit_costs;
    c.root_successors = config.root_successors;
    c.stop_at_goal = config.stop_at_goal;
    c.max_depth = config.max_depth;
    c.max_expanded = config.max_expanded;
    c.weight = config.weight;
    c.H = bs::table_capacity(c.N);

    const rl::TaskTablePtr table = t.table(domain);
    I.numeric = table->numeric_words();
    I.expander = std::make_unique<DeviceExpander>(I.ctx, table, s);

    std::vector<u64> rows(usize{t.size()} * c.R, 0);
    std::vector<i32> local(t.size());
    std::vector<const Task*> tasks(table->size());
    std::vector<u8> own(t.size(), 0);  // Tables::bits
    for (u32 g = 0; g < t.size(); ++g)
    {
        t.initial_row(g, rows.data() + usize{g} * c.R, c.W, c.NN);
        local[g] = static_cast<i32>(t.local_id(g));
        if (t.domain_of(g) == domain)
        {
            tasks[t.local_id(g)] = t.task(g).get();
            own[g] = t.task(g)->compiled().goal.unsatisfiable ? 3 : 1;
        }
    }
    if (config.algorithm == bs::Algorithm::Iw)
        I.row_goals = std::make_unique<RowGoals>(I.ctx, I.suite);
    const HostWait wait("the upload of the searches' tables");  // (pageable sources)
    I.initial_rows = DeviceBuffer(I.ctx, rows.size() * sizeof(u64), s);
    wait.copy(I.initial_rows.data(), rows.data(), rows.size() * sizeof(u64), cudaMemcpyHostToDevice, s);
    I.local_ids = DeviceBuffer(I.ctx, local.size() * sizeof(i32), s);
    wait.copy(I.local_ids.data(), local.data(), local.size() * sizeof(i32), cudaMemcpyHostToDevice, s);
    I.bits = DeviceBuffer(I.ctx, own.size(), s);
    wait.copy(I.bits.data(), own.data(), own.size(), cudaMemcpyHostToDevice, s);
    if (!set.unit_costs)
    {
        const rl::StepCosts costs(I.suite);
        std::vector<const heuristics::ActionCosts*> priced(table->size());
        for (u32 g = 0; g < t.size(); ++g)
            if (t.domain_of(g) == domain)
                priced[t.local_id(g)] = &costs.of(g);
        I.programs = costs::build(I.ctx, tasks, priced, s);
        if (!I.programs.why.empty())
            throw std::invalid_argument(tree ? "mymyr: TreeSearch: " + I.programs.why + "; leave cost_weight 0"
                                             : "mymyr: BatchSearch: " + I.programs.why + "; use costs=\"unit\"");
    }
    wait.stream(s);
    I.scan_size = searchk::scan_bytes(std::max<u64>(u64{c.M} + 1, u64{config.searches} + 1));
    if (!I.scan_size)
        check(cudaErrorUnknown, "cub::DeviceScan");
}

DeviceBatchSearch::~DeviceBatchSearch() = default;

const ContextPtr& DeviceBatchSearch::context() const noexcept { return m->ctx; }
const rl::HostBatchSearch& DeviceBatchSearch::host() const noexcept { return *m->host; }
u32 DeviceBatchSearch::domain() const noexcept { return m->domain; }

std::vector<rl::BatchSearchArray> DeviceBatchSearch::scratch_layout() const
{
    using enum rl::DType;
    const searchk::Config& c = m->c;
    const i64 B = m->host->config().searches, N = c.N, M = c.M, P = c.P;
    const bool astar = c.algorithm == static_cast<u32>(bs::Algorithm::Astar);
    const bool gbfs = c.algorithm == static_cast<u32>(bs::Algorithm::Gbfs);
    const bool policy = c.scores == static_cast<u32>(bs::Scores::Policy);
    const bool reduced = !(c.stale || (astar && c.path_costs)) && (!gbfs || policy);
    std::vector<rl::BatchSearchArray> out;
    auto add = [&](const char* name, rl::DType d, std::vector<i64> shape)
    { out.push_back({name, d, std::move(shape), rl::BatchSearchArray::Scope::Scratch}); };
    add("dev_words", U32, {searchk::k_words});
    if (!m->tree())
        add("dev_steps", U32, {B, searchk::k_step_words});
    add("dev_want", U32, {B + 1});
    add("dev_begins", U32, {B + 1});
    if (!m->tree())
    {
        add("dev_flags", U32, {M + 1});
        add("dev_rank", U32, {M + 1});
        add("dev_slot", U32, {M});
        add("dev_node", U32, {M});
    }
    if (m->tree())
    {
        add("dev_ids", I32, {P});
        add("dev_status", U32, {1});
        add("dev_scan", U8, {static_cast<i64>(m->scan_size)});
        if (m->numeric != 0 && m->numeric < c.NN)
            add("dev_wide", U64, {M, static_cast<i64>(c.W + m->numeric)});
        return out;
    }
    if (m->lookahead())
    {
        add("dev_goal", U8, {M});
        add("dev_atoms", U32, {B, 64 * static_cast<i64>(c.W)});
        add("dev_holds", U8, {B});
        add("dev_invalid", U8, {B});
        add("dev_row_status", U8, {B});
        add("dev_goals", U8, {static_cast<i64>(m->row_goals->scratch_bytes(static_cast<u64>(B)))});
        add("dev_ids", I32, {P});
        add("dev_status", U32, {1});
        add("dev_scan", U8, {static_cast<i64>(m->scan_size)});
        if (m->numeric != 0 && m->numeric < c.NN)
            add("dev_wide", U64, {M, static_cast<i64>(c.W + m->numeric)});
        return out;
    }
    add("dev_g", F64, {M});
    if (c.path_costs)
        add("dev_cost", F64, {M});
    add("dev_goal", U8, {M});
    if (reduced)
    {
        add("dev_first", U32, {B, N});
        add("dev_least", U64, {M});
        add("dev_arg", U32, {M});
    }
    add("dev_ids", I32, {P});
    add("dev_status", U32, {1});
    add("dev_scan", U8, {static_cast<i64>(m->scan_size)});
    if (m->numeric != 0 && m->numeric < c.NN)
        add("dev_wide", U64, {M, static_cast<i64>(c.W + m->numeric)});
    return out;
}

bool DeviceBatchSearch::assign_scratch(BatchSearchScratch& d, std::string_view name, void* data)
{
#define MYMYR_SCRATCH(field)                                         \
    if (name == "dev_" #field)                                       \
    {                                                                \
        d.d.field = static_cast<decltype(d.d.field)>(data);          \
        return true;                                                 \
    }
    MYMYR_SCRATCH(words)
    MYMYR_SCRATCH(steps)
    MYMYR_SCRATCH(want)
    MYMYR_SCRATCH(begins)
    MYMYR_SCRATCH(flags)
    MYMYR_SCRATCH(rank)
    MYMYR_SCRATCH(slot)
    MYMYR_SCRATCH(node)
    MYMYR_SCRATCH(g)
    MYMYR_SCRATCH(cost)
    MYMYR_SCRATCH(goal)
    MYMYR_SCRATCH(first)
    MYMYR_SCRATCH(least)
    MYMYR_SCRATCH(arg)
    MYMYR_SCRATCH(ids)
    MYMYR_SCRATCH(status)
    MYMYR_SCRATCH(atoms)
    MYMYR_SCRATCH(holds)
    MYMYR_SCRATCH(invalid)
    MYMYR_SCRATCH(row_status)
    MYMYR_SCRATCH(goals)
    MYMYR_SCRATCH(scan)
#undef MYMYR_SCRATCH
    if (name == "dev_wide")
    {
        d.wide = static_cast<u64*>(data);
        return true;
    }
    return false;
}

std::string DeviceBatchSearch::async_unsupported(u64 rows) const
{
    return m->expander->async_unsupported(rows, Impl::k_options);
}

u32 DeviceBatchSearch::chunk_rows(u32 rows) const
{
    // a reason that no number of parents removes leaves `rows`; else the largest number of one chunk of views
    if (rows <= 1 || async_unsupported(rows).empty() || !async_unsupported(1).empty())
        return rows;
    u32 lo = 1, hi = rows;  // lo runs, hi does not
    while (hi - lo > 1)
    {
        const u32 mid = lo + (hi - lo) / 2;
        (async_unsupported(mid).empty() ? lo : hi) = mid;
    }
    return lo;
}

void DeviceBatchSearch::init(const rl::BatchSearchArrays& a, const BatchSearchScratch& d, const i32* task_ids,
                             rl::StateBatchView starts, const rl::RowGoalMasks* goals, cudaStream_t s,
                             rl::Invalid invalid)
{
    Impl& I = *m;
    const WaitScope scope("BatchSearch.reset", "the start states");
    const u32 n = a.searches, W = I.c.W, R = I.c.R;
    const rl::BatchSearchStarts from = I.host->starts(n, task_ids, starts, goals, a.pad_instance, invalid);
    const bool marks = I.lookahead() && invalid == rl::Invalid::Mark;  // as in starts(): such a search has failed
    for (u32 b = 0; b < n; ++b)
    {
        if (marks && (task_ids[b] < 0 || static_cast<u32>(task_ids[b]) >= I.suite->size()))
            continue;
        if (I.suite->domain_of(static_cast<u32>(task_ids[b])) != I.domain)
            throw std::invalid_argument("mymyr: BatchSearch: an instance of another domain");
    }

    // one upload: the u64 arrays, then the f64, then the 32-bit words
    std::vector<u64> wide(usize{n} * (R + 2 * usize{W} + 3));
    std::vector<u32> narrow(usize{n} * 6);
    u64* rows = wide.data();
    u64* pos = rows + usize{n} * R;
    u64* neg = pos + usize{n} * W;
    u64* hash = neg + usize{n} * W;
    u64* g = hash + n;
    u64* path_cost = g + n;
    std::copy(from.rows.begin(), from.rows.end(), rows);
    std::copy(from.goal_pos.begin(), from.goal_pos.end(), pos);
    std::copy(from.goal_neg.begin(), from.goal_neg.end(), neg);
    for (u32 b = 0; b < n; ++b)
    {
        const rl::BatchSearchStart& x = from.searches[b];
        hash[b] = x.hash;
        std::memcpy(g + b, &x.g, sizeof(f64));
        std::memcpy(path_cost + b, &x.path_cost, sizeof(f64));
        narrow[b] = static_cast<u32>(x.instance);
        narrow[usize{n} + b] = x.status;
        narrow[usize{n} * 2 + b] = static_cast<u32>(x.goal_node);
        narrow[usize{n} * 3 + b] = x.pending;
        narrow[usize{n} * 4 + b] = x.flags;
        narrow[usize{n} * 5 + b] = x.reason;
    }

    DeviceGuard guard(I.ctx->device());
    DeviceBuffer up(I.ctx, wide.size() * sizeof(u64) + narrow.size() * sizeof(u32), s);
    u64* dwide = static_cast<u64*>(up.data());
    u32* dnarrow = reinterpret_cast<u32*>(dwide + wide.size());
    const HostWait wait("the upload of the start states");  // (pageable sources)
    wait.copy(dwide, wide.data(), wide.size() * sizeof(u64), cudaMemcpyHostToDevice, s);
    wait.copy(dnarrow, narrow.data(), narrow.size() * sizeof(u32), cudaMemcpyHostToDevice, s);
    wait.stream(s);
    searchk::Starts in;
    in.rows = dwide;
    in.goal_pos = dwide + (pos - wide.data());
    in.goal_neg = dwide + (neg - wide.data());
    in.hash = dwide + (hash - wide.data());
    in.g = reinterpret_cast<const f64*>(dwide + (g - wide.data()));
    in.path_cost = reinterpret_cast<const f64*>(dwide + (path_cost - wide.data()));
    in.task_ids = reinterpret_cast<const i32*>(dnarrow);
    in.status = dnarrow + n;
    in.goal_node = reinterpret_cast<const i32*>(dnarrow + usize{n} * 2);
    in.pending = dnarrow + usize{n} * 3;
    in.flags = dnarrow + usize{n} * 4;
    in.reason = dnarrow + usize{n} * 5;
    in.has_goals = from.has_goals;
    const searchk::Args x = I.args(a, d);
    if (!I.tree())
    {
        Impl::ran(searchk::launch_init(x, in, s));
        return;
    }
    Impl::ran(searchk::launch_tree_init(x, in, I.tree_params.max_edges, s));
    Impl::ran(searchk::launch_init_set(x, s));
    Impl::ran(searchk::launch_count_running(x, s));
}

std::string DeviceBatchSearch::start_unsupported(bool goals) const
{
    if (!m->lookahead())
        return "only IW lookaheads start from device memory";
    return goals ? std::string() : m->row_goals->unsupported();
}

void DeviceBatchSearch::start(const rl::BatchSearchArrays& a, const BatchSearchScratch& d,
                              const searchk::StartRows& from, cudaStream_t s)
{
    Impl& I = *m;
    const bool goals = from.goal_pos != nullptr;
    if (const std::string why = start_unsupported(goals); !why.empty())
        throw std::invalid_argument("mymyr: IwLookahead: " + why);
    DeviceGuard guard(I.ctx->device());
    const searchk::Args x = I.args(a, d);
    Impl::ran(searchk::launch_iw_rows(x, from, s));
    const RowGoals::Batch batch{a.states, a.searches, I.c.W, u64{I.c.N} * I.c.R, a.task_ids};
    const RowGoals::Masks masks{from.goal_pos, from.goal_neg, a.searches, from.goal_words};
    rl::RowGoalOutputs out;
    out.holds = d.d.holds;
    out.status = d.d.row_status;
    I.row_goals->run(batch, goals ? &masks : nullptr, out, d.d.goals, s);
    Impl::ran(searchk::launch_iw_start(x, goals, s));
}

void DeviceBatchSearch::advance(const rl::BatchSearchArrays& a, const BatchSearchScratch& d, bool goals,
                                cudaStream_t s)
{
    Impl& I = *m;
    DeviceGuard guard(I.ctx->device());
    I.expander->set_stream(s);
    const searchk::Args x = I.args(a, d);
    I.before(x, s);
    rl::Expansion out = I.successors(x, d, goals);
    I.expander->expand_async(I.parents(x, I.c.P), d.d.ids, out, d.d.status, Impl::k_options,
                             d.d.words + searchk::k_used);
    if (I.numeric)
        Impl::ran(I.tree() ? searchk::launch_tree_numeric_failures(x, I.tree_params, s)
                           : searchk::launch_numeric_failures(x, s));
    I.after(x, d, s);
}

void DeviceBatchSearch::advance_sync(const rl::BatchSearchArrays& a, const BatchSearchScratch& d, bool goals,
                                     cudaStream_t s)
{
    Impl& I = *m;
    const WaitScope scope("BatchSearch.step", "the number of successors");
    DeviceGuard guard(I.ctx->device());
    I.expander->set_stream(s);
    const searchk::Args x = I.args(a, d);
    I.before(x, s);
    u32 used = 0;
    {
        const HostWait wait("the number of parents");
        wait.copy(&used, d.d.words + searchk::k_used, sizeof(u32), cudaMemcpyDeviceToHost, s);
        wait.stream(s);
    }
    if (used)
    {
        rl::Expansion out = I.successors(x, d, goals);
        I.expander->count(I.parents(x, used), d.d.ids, Impl::k_options);
        I.expander->write(out);
    }
    else
        Impl::ran(searchk::launch_no_rows(x, s));
    I.after(x, d, s);
}

void DeviceBatchSearch::supply(const rl::BatchSearchArrays& a, const BatchSearchScratch& d, const f32* values,
                               const i64* overflow, cudaStream_t s)
{
    Impl& I = *m;
    DeviceGuard guard(I.ctx->device());
    const searchk::Args x = I.args(a, d);
    if (overflow)
        Impl::ran(searchk::launch_halt(x, overflow, s));
    if (I.c.scores == static_cast<u32>(bs::Scores::State))
        Impl::ran(searchk::launch_supply_state(x, values, s));
    else
        Impl::ran(searchk::launch_apply(x, values, s));
    Impl::ran(searchk::launch_count_running(x, s));
}

void DeviceBatchSearch::supply_tree(const rl::BatchSearchArrays& a, const BatchSearchScratch& d, const f32* logits,
                                    const f32* values, u32 flat_exponent, const i64* overflow, cudaStream_t s)
{
    Impl& I = *m;
    if (!I.tree())
        throw std::invalid_argument("mymyr: BatchSearch: supply_tree is a tree search's");
    if (flat_exponent < 1 || flat_exponent > rl::tree_search::k_flat_exponent)
        throw std::invalid_argument("mymyr: TreeSearch: the flat exponent must be in [1, 16]");
    DeviceGuard guard(I.ctx->device());
    const searchk::Args x = I.args(a, d);
    if (overflow)
        Impl::ran(searchk::launch_halt(x, overflow, s));
    Impl::ran(searchk::launch_tree_insert(x, I.tree_params, logits, values, flat_exponent, s));
    Impl::ran(searchk::launch_count_running(x, s));
}

void DeviceBatchSearch::tree_result(const rl::BatchSearchArrays& a, const BatchSearchScratch& d,
                                    const rl::TreeSearchOutputs& out, u64 rows, cudaStream_t s)
{
    Impl& I = *m;
    if (!I.tree())
        throw std::invalid_argument("mymyr: BatchSearch: tree_result is a tree search's");
    DeviceGuard guard(I.ctx->device());
    const searchk::TreeOutputs to{out.begin,     out.action, out.schema, out.binding, out.value,
                                  out.raw_value, out.policy, out.visits, out.q,       rows};
    if (a.searches)
        Impl::ran(searchk::launch_tree_result(I.args(a, d), I.tree_params, to, s));
}

void DeviceBatchSearch::paths(const rl::BatchSearchArrays& a, const BatchSearchScratch& d, const i32* node, u32 steps,
                              i32* schema, i32* binding, i32* index, i32* length, i32* replaced, cudaStream_t s)
{
    Impl& I = *m;
    DeviceGuard guard(I.ctx->device());
    if (a.searches)
        Impl::ran(searchk::launch_paths(I.args(a, d), node, steps, schema, binding, index, length, replaced, s));
}
}  // namespace mymyr::cuda
