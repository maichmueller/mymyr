// The environment step on the device (include/mymyr/cuda/env.hpp): the host driver of the fast path (cached counts,
// views and launch order; the single-instance kernels for a table of one, the multi-instance kernels otherwise; over a
// suite of several domains each domain's multi-instance kernels on its rows) and of the general path
// (SuiteExpander: a table's DeviceExpander, or one per domain), over the kernels of cuda/env_kernels.hpp.

#include "capture_scope.hpp"
#include "cost_program_build.hpp"
#include "kernel_library.hpp"
#include "mymyr/cuda/env.hpp"
#include "mymyr/core/hash.hpp"
#include "mymyr/cuda/env_kernels.hpp"
#include "mymyr/cuda/expand.hpp"
#include "mymyr/cuda/generator.hpp"
#include "mymyr/cuda/lifted.hpp"
#include "mymyr/cuda/masks.hpp"
#include "mymyr/cuda/numeric_kernels.hpp"
#include "mymyr/cuda/suite_expand.hpp"
#include "mymyr/cuda/suite_kernels.hpp"
#include "mymyr/cuda/waits.hpp"
#include "mymyr/rl/row_goals.hpp"
#include "mymyr/rl/step_costs.hpp"
#include "mymyr/heuristics/action_costs.hpp"
#include "mymyr/task/task.hpp"
#include "table_launch.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <limits>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace mymyr::cuda
{
namespace
{
/// Views of one chunk of the fast path at most. A chunk sized to the L2 (48 MB on the L4) leaves the count kernel
/// with too few blocks per launch.
constexpr u64 k_view_chunk_bytes = u64{256} << 20;

/// 64-bit words per region of the count cache (lifted::CountCache): a pick of a recorded schema is read from the
/// cache when the region holds the bitmap of the segment's canonical ranks (a rank space of k_rank_min to k_rank_bits
/// bindings, any segment length: gripper's pick and drop over 80 balls), or its keys (at most this many bindings).
constexpr u32 k_seg_cap = 8;
constexpr u32 k_rank_bits = 64 * std::min(k_seg_cap, lifted::k_max_rank_words);
/// The smallest rank space recorded by its bitmaps: more than one bitmap word. Below it the pick's search is short and
/// ranking every binding in the count costs more than it saves.
constexpr u32 k_rank_min = 65;
/// Sorted segments recorded by their keys: those whose matcher binds at least this many free parameters, or forward
/// checks (a pick there repeats a costly search: sokoban's push and move; recording the keys of shallow searches costs
/// more memory traffic than the repeated search).
constexpr usize k_deep = 4;
/// Sorted segments recorded by their rank bitmaps: those whose matcher binds at least this many free parameters (the
/// count then ranks every binding, about half a search again: it pays where the pick's search is costly, as in
/// gripper's three-level pick and drop; on two levels a binding is cheap to find, as in miconic's up / down).
constexpr usize k_rank_steps = 3;

// control words (device and pinned host)
// (k_axioms_refused: the axiom kernels' flag for instances they cannot evaluate; the fast path has none)
constexpr u32 k_err = 0, k_words_needed = 1, k_order_bad = 2, k_axioms_refused = 3, k_numeric = 4, k_ctl_words = 5;

rl::ExpandOptions expand_options(const rl::EnvConfig& c)
{
    rl::ExpandOptions o;
    o.canonical_order = c.canonical_order;
    o.witness_pruning = c.witness_pruning;
    o.validate = false;  // the rows come from reset() and step()
    return o;
}

template<class T>
DeviceBuffer upload(const ContextPtr& ctx, const std::vector<T>& v, cudaStream_t s)
{
    DeviceBuffer b(ctx, std::max<u64>(v.size(), 1) * sizeof(T), s);
    enqueue_upload(b.data(), v.data(), v.size() * sizeof(T), s);
    return b;
}

/// Why the fast path does not run one instance (empty: it does).
std::string fast_why(const Task& task, const rl::EnvConfig& config)
{
    if (const std::string why = ChunkGenerator::unsupported(task); !why.empty())
        return why;
    if (task.has_axioms())
        if (std::string why = ChunkGenerator::axioms_unsupported(task); !why.empty())
            return why;
    const plan::Compiled& C = task.compiled();
    const u32 wi = config.witness_pruning ? 0 : 1;
    for (const plan::Schema& ps : C.schemas)
    {
        const plan::Matcher& m = ps.pre[wi];
        if (!ps.ces.empty() || ps.cost_decides || m.total > lifted::k_max_depth ||
            m.steps.size() > lifted::k_max_depth || ps.arity > lifted::k_max_label || (m.use_fc && C.ow > lifted::k_max_fc_ow))
            return "a schema on the CPU fallback (conditional effects, a total-cost effect that decides in the state "
                   "whether its action applies, or a matcher beyond the device limits)";
        if (config.canonical_order && ps.arity > 1 && !m.binds_in_order && !lifted::pick_keys_fit(ps.arity, C.num_objects))
            return "canonical-order keys wider than 64 bits";
    }
    return {};
}

/// Schema k's rank table in instance view t (lifted::CountCache::rank_table: the size of its canonical rank space, then
/// [arity, num_objects] the objects' shares of a binding's rank), or empty when the rank space holds fewer than
/// k_rank_min or more than k_rank_bits ranks. The ranks are lifted_device.cuh's RankSpace's (the pick decodes them with it): over the
/// matcher's static domains (dom0), parameter 0 the most significant.
std::vector<u32> rank_table(const rl::dev::TaskView& t, u32 k, bool witness, u32 arity)
{
    namespace d = rl::dev;
    const u32* mx = t.matcher + u64{t.schema[u64{k} * d::k_sc_count + (witness ? d::k_sc_pre0 : d::k_sc_pre1)]} * d::k_mc_count;
    const u64* dom = t.dom0 + mx[d::k_mc_dom0];
    auto in = [&](u32 i, u32 o) { return o / 64 < t.ow && ((dom[u64{i} * t.ow + o / 64] >> (o % 64)) & 1) != 0; };
    std::vector<u64> radix(arity, 0);
    u64 size = 1;
    for (u32 i = 0; i < arity && size <= k_rank_bits; ++i)
    {
        for (u32 w = 0; w < t.ow; ++w)
            radix[i] += static_cast<u64>(std::popcount(dom[u64{i} * t.ow + w]));
        size *= radix[i];
    }
    if (size < k_rank_min || size > k_rank_bits)
        return {};
    std::vector<u32> table(1 + u64{arity} * t.num_objects, lifted::k_rank_outside);
    table[0] = static_cast<u32>(size);
    u64 stride = size;
    for (u32 i = 0; i < arity; ++i)
    {
        stride /= radix[i];
        u32 r = 0;
        for (u32 o = 0; o < t.num_objects; ++o)
            if (in(i, o))
                table[1 + u64{i} * t.num_objects + o] = static_cast<u32>(r++ * stride);
    }
    return table;
}

/// Why the label-mode step does not run a suite (empty: it does): the device masks' tasks (DeviceMasks::unsupported),
/// whose schemas have no conditional effects.
std::string label_why(const rl::TaskSuite& suite)
{
    if (std::string why = DeviceMasks::unsupported(suite); !why.empty())
        return why;
    const bool numeric = suite.numeric_words() != 0;
    if (numeric && !suite.single_domain())
        return "a suite of several domains with numeric values";
    u32 slots = 0;
    for (u32 g = 0; g < suite.size(); ++g)
        slots = std::max(slots, suite.task(g)->numeric_slots());
    if (numeric && lifted::wide_row(suite.words() + slots))
        return "numeric states of " + std::to_string(suite.words() + slots) + " words (the numeric kernels take at most " +
               std::to_string(lifted::k_max_words) + ")";
    for (u32 g = 0; g < suite.size(); ++g)
    {
        const Task& task = *suite.task(g);
        const std::string at = suite.size() > 1 ? "instance " + std::to_string(g) + ": " : std::string();
        if (numeric && !task.numeric_slots())
            return at + "no numeric value, beside instances with values";
        // the numeric writer applies conditional effects; the classical label step does not
        if (!numeric && task.compiled().has_conditional_effects)
            return at + "conditional effects (the label-mode step applies effects without conditions)";
    }
    return {};
}

/// Why the fast path does not run a numeric table (empty: it does): its steps run the numeric kernels over several
/// instances (numeric_multi.cu), whose picks number the successors by their packed bindings.
std::string numeric_fast_why(const rl::TaskTable& table, const rl::EnvConfig& config)
{
    if (const std::string why = detail::multi_unsupported(table, true, true); !why.empty())
        return why;
    u32 slots = 0;
    for (u32 i = 0; i < table.size(); ++i)
        slots = std::max(slots, table.task(i)->numeric_slots());
    if (lifted::wide_row(table.words() + slots))
        return "numeric states of " + std::to_string(table.words() + slots) + " words (the numeric kernels take at most " +
               std::to_string(lifted::k_max_words) + ")";
    for (u32 i = 0; i < table.size(); ++i)
    {
        const std::string at = table.size() > 1 ? "instance " + std::to_string(i) + ": " : std::string();
        const Task& task = *table.task(i);
        if (!task.numeric_slots())
            return at + "no numeric value, beside instances with values";
        const plan::Compiled& C = task.compiled();
        for (const plan::Schema& ps : C.schemas)
            if (config.canonical_order && ps.arity > 1 && !lifted::pick_keys_fit(ps.arity, C.num_objects))
                return at + "canonical-order keys wider than 64 bits";
    }
    return {};
}

/// Why the fast path does not run a table (empty: it does), for its first instance it does not run.
std::string table_fast_why(const rl::TaskTable& table, const rl::EnvConfig& config)
{
    if (table.numeric())
        return numeric_fast_why(table, config);
    for (u32 i = 0; i < table.size(); ++i)
        if (const std::string why = fast_why(*table.task(i), config); !why.empty())
            return table.size() > 1 ? "instance " + std::to_string(i) + ": " + why : why;
    return {};
}
}  // namespace

struct DeviceEnv::Impl
{
    /// One domain's table on the fast path (a table: the only one): its device table, launch plan and count cache.
    struct Part
    {
        rl::TaskTablePtr table;
        DeviceTaskTablePtr dt;
        bool multi = false;         // the multi-instance kernels (several instances, or a domain of a suite)
        detail::TableLaunch plan;   // multi
        detail::Fanout fan;         // multi: the launches over the plan's row groups, concurrently
        u32 regions = 0, seg_cap = 0;  // lifted::CountCache (regions 0: no schema is recorded)
        u64 C0 = 0;                 // its count cache words (lifted::cache_stride(S, regions, seg_cap))
        DeviceBuffer region;        // [instances, S] recorded regions
        DeviceBuffer rank, rank_table;  // [instances, S] the offsets of the rank tables (k_none: keys), and the tables
        DeviceBuffer sets, fc_of;   // a single instance: its placement's schema sets and matcher kinds
        u32 n_fixed = 0, n_fc = 0;
        u32 key_base = 0;           // the env's launch-order key of its plan's key 0 (several domains: the keys before)
    };

    ContextPtr ctx;
    rl::TaskSuitePtr suite;
    rl::EnvConfig cfg;
    bool fast = false;
    // probabilistic tasks: every step draws the outcome of its action (envk::Outcomes), whose schema moves the row;
    // counts, actions and labels are the actions'
    bool chance = false;
    DeviceBuffer oc_domain, oc_actions, oc_begin, oc_schema, oc_threshold;
    DeviceBuffer oc_applied, oc_counts;  // scratch: [rows] the label step's outcome schemas; [rows] action counts
    // label mode (rl::ActionSpace::Label): the existence matchers and the instances' views, and the matcher views of a
    // step's reached states (scratch); the count cache is one column, the 0/1 count, and the batch has no views
    bool label = false;
    std::vector<u32> label_ows;  // numeric label mode: the width classes of the instances
    std::unique_ptr<DeviceMasks> masks;
    DeviceBuffer label_views;
    u32 I = 1, D = 1, W = 1, L = 0, S = 0;  // instances (global), domains, row words, label width, segments per state
    u32 NN = 0;
    // a numeric table on the fast path: the numeric kernels over its rows in the device's format [W atom words | one
    // double per slot of the widest instance] (RD words), which the calls convert the batch's rows to
    bool numeric = false;
    u32 RD = 0;
    DeviceBuffer num_rows, zero_ids;  // scratch: [rows, RD]; [rows] the task ids of a batch without any
    // the costs that depend on the state (empty without): [I * S] u8 which schemas' costs do, and [I] the metrics
    DeviceBuffer num_dynamic, num_metrics;
    u64 V = 0;   // words of a row of the views cache: the widest instance's view (VV words), then DW derived words
    u64 VV = 0;
    // axioms (fast path): the device's evaluator over the instances, the derived words of a row (the widest
    // instance's), and the derived words of a call's rows ([rows, DW], scratch) and scratch views (goal queries)
    bool ax = false;
    u32 DW = 0;
    detail::AxiomClosure closure_of;
    DeviceBuffer ax_der, ax_views;
    u64 C0 = 0;  // words of the count cache proper (the most any domain's layout takes)
    u64 C = 0;   // columns of EnvBatch::counts: C0, then the launch order's two over several instances
    u64 chunk_rows = 0;
    BucketLaunch launch = BucketLaunch::Widest;
    std::vector<u32> init_count;          // per instance
    std::vector<Part> parts;              // fast path: per domain
    std::unique_ptr<SuiteExpander> x;     // general path
    cudaStream_t s = nullptr;     // the stream of the calls (set_stream)
    cudaStream_t home = nullptr;  // the context's stream: the env's buffers are allocated there and used on s
    // constants on the device: per instance the initial row, count, cache and view, and the goal masks
    DeviceBuffer init_row, init_counts, init_goal, init_cache, init_view, goal_pos, goal_neg, inst_fluent_slots;
    DeviceBuffer max_steps;  // [I] the instances' step limits (empty: none has one)
    // the visited tables' constants: per instance the initial state's key and the numeric words of its hashes
    DeviceBuffer init_hash, inst_numeric;
    // the fast path's per-instance view words and goal words (envk::Instances)
    DeviceBuffer inst_view_words, goal_off, goal_word, goal_wpos, goal_wneg, goal_never;
    bool mask_goals = false;
    // several domains: the launch-order key of every instance (its rank by domain, then by its table's key; in [0, I)),
    // its domain and id in the domain's table, its view (its domain table's: the views of a whole batch in one launch),
    // and [D, I] the suite's instances as each domain's ids (another domain's: ~0)
    DeviceBuffer okey, dom_of, loc_of, all_views, init_ids;
    DeviceBuffer iota;  // [I] 0, 1, ..., I - 1
    DeviceBuffer starts;  // [I + 1] the launch order's key starts (a ranged() step's select writes them)
    // the RNG key and the control words (k_ctl_words u32, zeroed at construction; check_errors() clears them)
    DeviceBuffer seed, ctl;
    DeviceBuffer thresholds;  // [choices()] rl::EnvConfig::instance_thresholds (empty without)
    DeviceBuffer weight_scratch;  // envk::launch_instance_thresholds' (its size depends on choices() only)
    // the bank of starts (rl::EnvConfig::starts = B; empty without): per entry the state row, instance, goal masks and
    // length, and what a reset copies of them: the successor count, the state's hash, the cache and the view
    u32 B = 0;
    DeviceBuffer bank_states, bank_inst, bank_goal_pos, bank_goal_neg, bank_length;
    DeviceBuffer bank_counts, bank_hash, bank_cache, bank_view;
    // scratch (grow())
    DeviceBuffer pick_schema, pick_rank, pick_row, status, goal_flag, order_temp, part_ids, restarts;
    std::vector<u64> goal_rows;
    std::vector<i32> goal_ids;
    std::vector<u8> goal_host;
    // rl::EnvConfig::costs: every domain's cost programs and their views on the device, unless a cost depends on the
    // state (general path only: the host computes the costs of every row then)
    std::unique_ptr<const rl::StepCosts> step_costs;
    costs::SuitePrograms priced_programs;
    // scratch: the labels of the moves (when the caller wants none) and the costs the host computed
    DeviceBuffer move_schema, move_binding, move_cost;
    DeviceBuffer f_succ, f_schema, f_binding, f_goal, f_offsets, f_offsets2;
    PinnedBuffer host_ctl{k_ctl_words * sizeof(u32)};
    detail::Fanout lanes;  // several domains: one stream per domain, forked from s and joined back
    // CUDA graphs: the current call is being captured; some call was (buffers replaced since then stay in `retired`:
    // graphs captured before may still use them)
    bool cap = false, captured = false;
    std::vector<DeviceBuffer> retired;

    /// Where a step writes the labels of its moves: the caller's arrays or, for the costs, scratch.
    struct MoveLabels
    {
        i32* schema = nullptr;
        i32* binding = nullptr;
        u32 width = 0;
    };

    /// Several instances: the cached launch order (the counts' two order columns). The numeric kernels launch over the
    /// rows in batch order.
    [[nodiscard]] bool multi() const noexcept { return I > 1 && !numeric; }
    [[nodiscard]] bool several() const noexcept { return D > 1; }
    /// Some launch of a step covers part of the keys (several domains, OW groups or, under the launch mode, buckets):
    /// the step's select writes the key starts for its range launches.
    [[nodiscard]] bool ranged() const
    {
        return fast && (several() || (multi() && parts[0].plan.launches(launch).size() > 1));
    }

    /// Every device buffer of the env (their frees are ordered after the work of the streams they were used on).
    [[nodiscard]] std::vector<DeviceBuffer*> buffers()
    {
        std::vector<DeviceBuffer*> v{&init_row,    &init_counts, &init_goal,   &init_cache, &init_view, &goal_pos,
                                     &goal_neg,    &inst_fluent_slots, &inst_view_words, &goal_off, &goal_word, &goal_wpos, &goal_wneg,
                                     &goal_never,  &okey,        &dom_of,      &loc_of,     &all_views, &init_ids,
                                     &iota,        &starts,      &seed,        &ctl,        &pick_schema, &pick_rank,
                                     &pick_row,    &status,      &goal_flag,   &order_temp, &part_ids,  &f_succ,
                                     &f_schema,    &f_binding,   &f_goal,      &f_offsets,  &f_offsets2,
                                     &label_views, &init_hash,   &inst_numeric, &restarts, &thresholds, &weight_scratch,
                                     &max_steps, &priced_programs.views, &move_schema, &move_binding, &move_cost,
                                     &closure_of.records, &closure_of.reads, &ax_der, &ax_views, &num_rows,
                                     &zero_ids, &num_dynamic, &num_metrics, &bank_states, &bank_inst,
                                     &bank_goal_pos, &bank_goal_neg, &bank_length, &bank_counts, &bank_hash,
                                     &bank_cache, &bank_view, &oc_domain, &oc_actions, &oc_begin, &oc_schema,
                                     &oc_threshold, &oc_applied, &oc_counts};
        for (Part& P : parts)
            for (DeviceBuffer* b : {&P.region, &P.rank, &P.rank_table, &P.sets, &P.fc_of})
                v.push_back(b);
        for (costs::Programs& p : priced_programs.programs)
            v.push_back(&p.buf);
        return v;
    }

    /// The start of a call on stream s: whether it is being captured.
    void begin_call()
    {
        cap = detail::capturing(s);
        captured = captured || cap;
    }

    /// At least n Ts of scratch in `b` (contents undefined after growth), allocated on the context's stream for use on
    /// s. Never during a capture (a captured call allocates nothing: reserve() or a call of that size first). A buffer
    /// replaced after a capture stays alive until the env goes.
    template<class T>
    T* grow(DeviceBuffer& b, u64 n)
    {
        const u64 bytes = std::max<u64>(n, 1) * sizeof(T);
        if (b.size() >= bytes)
            return static_cast<T*>(b.data());
        if (cap)
            throw std::logic_error("mymyr: device env: a captured call needs " + std::to_string(bytes) + " bytes of "
                                   "scratch the env has not sized: reserve(rows), or run one call of this batch size "
                                   "before the capture");
        DeviceBuffer nb(ctx, std::max(bytes, b.size() + b.size() / 2), home);
        nb.record_stream(s);
        if (captured && b.data())
            retired.push_back(std::move(b));
        b = std::move(nb);
        stream_wait(s, home);
        return static_cast<T*>(b.data());
    }

    /// Throws when the current call is captured (a call that synchronizes).
    void no_capture(const char* what) const
    {
        if (cap)
            throw std::logic_error(std::string("mymyr: device env: ") + what +
                                   " cannot be captured into a CUDA graph: " +
                                   (fast ? std::string("it synchronizes")
                                         : "the general path synchronizes on the successor count"));
    }

    [[nodiscard]] u32* dctl() const { return static_cast<u32*>(ctl.data()); }

    /// Waits for the stream and raises pending argument errors (task ids, goal masks, instance weights or restored
    /// rows), clearing the flags.
    /// Unless `arguments_only`, also reports stale caches and over-wide successors (std::logic_error).
    void raise_errors(bool arguments_only)
    {
        u32* d = dctl();
        auto* h = static_cast<u32*>(host_ctl.data());
        const HostWait wait("the errors of the calls so far");
        wait.copy(h, d, k_ctl_words * sizeof(u32), cudaMemcpyDeviceToHost, s);
        wait.stream(s);
        const u32 err = h[k_err], wide = h[k_words_needed], overflow = h[k_numeric];
        if (arguments_only ? !(err & (4u | 16u | 32u | 64u)) : !(err || wide || overflow))
            return;
        check(cudaMemsetAsync(d + k_err, 0, 2 * sizeof(u32), s), "cudaMemsetAsync");
        check(cudaMemsetAsync(d + k_numeric, 0, sizeof(u32), s), "cudaMemsetAsync");
        if (err & 4u)
            throw std::invalid_argument("mymyr: device env: a task id outside the " + std::string(suite->noun()) + "'s " +
                                        std::to_string(I) + " instances" +
                                        (B ? " or a start id outside the bank of " + std::to_string(B) +
                                                 " starts (reset, a batch's ids, next ids or set_starts)"
                                           : std::string(" (reset, a batch's task ids or next_task_ids)")));
        if (err & 16u)
            throw std::invalid_argument(std::string("mymyr: device env: goal masks set fluent slots their instance "
                                                    "does not have; supply goals for the written instance") +
                                        (B ? " (a start of set_starts: its state or goal)" : ""));
        if (err & 32u)
            throw std::invalid_argument("mymyr: device env: instance weights that are negative, not finite or all zero "
                                        "(the distribution before stays)");
        if (err & 64u)
            throw std::invalid_argument("mymyr: device env: a restore index outside the rows to restore from (those "
                                        "environments stay as they were)");
        if (overflow)
            throw std::overflow_error("mymyr: a numeric value is not an int32; build the task with 64-bit float numeric "
                                      "storage");
        if (err)
            throw std::logic_error("mymyr: device env: a step found a state whose cached counts do not belong to it "
                                   "(states written without refresh())");
        throw std::logic_error("mymyr: device env: a successor was wider than the rows (internal error)");
    }

    [[nodiscard]] const u64* dseed() const { return static_cast<const u64*>(seed.data()); }

    /// What resets and autoresets name and draw: the instances, or with a bank of starts its entries.
    [[nodiscard]] u32 choices() const noexcept { return B ? B : I; }

    /// The distribution that the batch's resets and autoresets draw instances from (null: no sampling).
    [[nodiscard]] const u32* thresholds_of(const rl::EnvBatch& b) const noexcept
    {
        return b.instance_thresholds ? b.instance_thresholds : static_cast<const u32*>(thresholds.data());
    }
    /// The sampling of the batch's resets and autoresets (the distribution, its counters, keys and env ids).
    [[nodiscard]] envk::Sampling sampling_of(const rl::EnvBatch& b) const
    {
        envk::Sampling p;
        p.reset_counts = b.reset_counts;
        p.thresholds = thresholds_of(b);
        p.instances = p.thresholds ? choices() : 0;
        p.seed = cfg.seed;
        p.seed_dev = dseed();
        p.seeds = b.sampling_seeds;
        p.first_env = b.first_env;
        p.env_ids = b.env_ids;
        return p;
    }
    /// Whether a step of the batch may autoreset rows into other instances than their own.
    [[nodiscard]] bool moves_instances(const rl::EnvBatch& b, const i32* next_task_ids) const
    {
        // (a bank's entry may hold another instance than at the row's last reset)
        return next_task_ids || (b.reset_counts && thresholds_of(b)) || B;
    }
    /// The order of the env's bindings: its actions are labels (under witness pruning, with the CPU's witnesses).
    [[nodiscard]] rl::dev::MatchOrder env_order() const noexcept
    {
        return !cfg.canonical_order ? rl::dev::MatchOrder::Matcher
               : cfg.witness_pruning ? rl::dev::MatchOrder::Witness
                                     : rl::dev::MatchOrder::Free;
    }

    /// `pick`: the schemas of the picks (a probabilistic table's: every outcome's, TableLaunch::Kinds::pick_sets).
    [[nodiscard]] lifted::SchemaSet set(const Part& P, bool fc, bool pick = false) const
    {
        if (P.multi)
            return P.plan.set(cfg.witness_pruning, cfg.canonical_order, fc, pick);
        const auto* base = static_cast<const u32*>(P.sets.data());
        return lifted::SchemaSet{fc ? base + P.n_fixed : base, fc ? P.n_fc : P.n_fixed, S, cfg.witness_pruning ? 1u : 0u,
                                 cfg.canonical_order ? 1u : 0u, fc ? 1u : 0u};
    }

    /// A domain's count cache of `counts` (rows `stride` words apart).
    [[nodiscard]] lifted::CountCache cache(const Part& P, u32* counts, u64 stride) const
    {
        lifted::CountCache c{counts, stride, S, P.regions, P.seg_cap, static_cast<const u32*>(P.region.data()),
                             P.multi ? S : 0};
        if (P.regions && P.rank_table.size())
        {
            c.rank = static_cast<const u32*>(P.rank.data());
            c.rank_table = static_cast<const u32*>(P.rank_table.data());
        }
        return c;
    }

    /// A domain's multi-instance launch over rows with its instance ids `inst`; `counts` (rows C apart) holds the
    /// cached launch order, or null (batch order).
    [[nodiscard]] lifted::Multi multi_of(const Part& P, const u32* inst, const u32* counts, bool pick = false)
    {
        lifted::Multi m = P.plan.multi(*P.dt, cfg.witness_pruning, cfg.canonical_order,
                                       reinterpret_cast<const i32*>(inst), pick);
        if (counts)
        {
            m.order = counts + C0;
            m.order_stride = C;
            m.order_bad = dctl() + k_order_bad;
        }
        return m;
    }

    /// m as a range launch over keys k of domain P's plan (lifted::Multi::starts: the key starts the step's select
    /// writes), unless they are every key: a launch over every row takes every position anyway, and the range's loads
    /// would cost each of its threads.
    void range(const Part& P, lifted::Multi& m, detail::TableLaunch::Keys k) const
    {
        if (!ranged() || (P.key_base + k.lo == 0 && P.key_base + k.hi >= I))
            return;
        m.starts = static_cast<const u32*>(starts.data());
        m.key_lo = P.key_base + k.lo;
        m.key_hi = P.key_base + k.hi;
    }

    /// The launch-order keys of the env's instances (lifted::launch_order; several instances).
    [[nodiscard]] lifted::OrderKeys order_keys() const
    {
        return several() ? lifted::OrderKeys{static_cast<const u32*>(okey.data()), I} : parts[0].plan.order_keys();
    }

    /// The rows per chunk of the views and counts: the views of a chunk stay in L2 for its counts.
    [[nodiscard]] u64 chunk() const
    {
        return chunk_rows ? chunk_rows : std::max<u64>(1024, k_view_chunk_bytes / std::max<u64>(8, V * 8));
    }

    /// The derived words of the rows of the current call (axioms: closure() or load_derived(); else null).
    [[nodiscard]] const u64* der() const { return ax ? static_cast<const u64*>(ax_der.data()) : nullptr; }
    [[nodiscard]] u32 dw() const { return ax ? DW : 0; }

    /// Axioms: rows [0, n) of `states` (task ids `ids`; one instance: null) closed under their instances' axioms
    /// (lifted::launch_encoding_axioms, the device's evaluator of the axiom strata): their derived words into der()
    /// [n, DW] and the tails of their `views` rows (words VV to V), and their matcher views (fluent and derived atoms)
    /// into the rows' first words, on s. The rows are `stride` words apart (0: W).
    void closure(const u64* states, u64 n, const i32* ids, u64* views, u64 stride = 0)
    {
        auto* d = grow<u64>(ax_der, n * DW);
        if (n == 0)
            return;
        closure_of.run(states, stride ? stride : W, W, n, ids, views, V, d, dctl() + k_axioms_refused, s);
        check(envk::launch_copy_words(views + VV, V, d, DW, DW, n, s), "launch_copy_words (derived words)");
    }

    /// Axioms: der() [n, DW] := the derived words of the views cache's rows [0, n) (their tails), on s.
    void load_derived(const u64* views, u64 n)
    {
        auto* d = grow<u64>(ax_der, n * DW);
        check(envk::launch_copy_words(d, DW, views + VV, V, DW, n, s), "launch_copy_words (derived words)");
    }

    /// Views and count caches of domain P's rows among [0, n) of `states` (the fast path), in L2-sized chunks of
    /// launch positions, on stream `ls`. The sets cover every schema (the fast path has no CPU-fallback schema), so
    /// every count is written. Several instances: row i is of instance inst[i] of the domain (0xFFFFFFFF: another
    /// domain's row, skipped), each chunk's views in one launch, then the OW groups' counts concurrently; `ordered`: in
    /// the cached launch order (counts' order columns); `ranged` (the step's, ordered): in range launches, the views
    /// over the domain's keys and each group's counts over its keys. (Each group's views and counts as one chain on its
    /// lane, so that the widest instance's counts wait for their own views only, was tried: a graph's parallel
    /// branches share the device's few hardware queues, and a chain's waiting kernel holds up the others'; not kept.)
    void part_views_and_counts(Part& P, cudaStream_t ls, const u64* states, u64 n, u64* views, u32* counts, u64 stride,
                               const u32* inst, bool ordered, bool ranged)
    {
        const u64 per = chunk();
        const lifted::SchemaSet fixed = set(P, false), fc = set(P, true);
        const auto groups = static_cast<u32>(P.plan.ows.size());
        for (u64 b = 0; b < n; b += per)
        {
            const u64 m = std::min(per, n - b);
            if (!P.multi)
            {
                // the columns of the outcomes past their actions' first stay zero: a row's count is its actions'
                if (const u32 A = P.table->num_actions(); A < S)
                    check(cudaMemset2DAsync(counts + b * stride + A, stride * sizeof(u32), 0, (S - A) * sizeof(u32), m,
                                            ls),
                          "cudaMemset2DAsync");
                const rl::dev::TaskView& t = P.dt->view(0);
                const lifted::Parents p{states + b * W, W, W, static_cast<u32>(m), ax ? der() + b * DW : nullptr, dw()};
                const lifted::Views v{views + b * V, V};
                const lifted::CountCache c = cache(P, counts + b * stride, stride);
                if (!ax)
                    check(lifted::launch_view(t, p, v, ls), "launch_view");
                // the first launch writes the fingerprints (a task without schemas still needs one launch for them)
                if (fixed.count || !fc.count)
                    check(lifted::launch_count_keys(t, p, v, fixed, c, true, ls), "launch_count_keys");
                if (fc.count)
                    check(lifted::launch_count_keys(t, p, v, fc, c, fixed.count == 0, ls), "launch_count_keys (fc)");
                continue;
            }
            lifted::Multi mm = multi_of(P, inst, ordered ? counts : nullptr);
            mm.first = b;
            if (ranged)
                range(P, mm, detail::TableLaunch::Keys{0, P.plan.instances});
            if (!ax)
                check(lifted::launch_view_multi(mm, lifted::Parents{states, W, W, static_cast<u32>(m), nullptr, 0},
                                                lifted::Views{views, V}, ls),
                      "launch_view_multi");
            P.fan.fork(ls, groups);
            for (u32 gi = 0; gi < groups; ++gi)
                group_counts(P, gi, P.fan.lane(ls, gi), states, b, m, views, counts, stride, inst, ordered, ranged);
            P.fan.join(ls, groups);
        }
    }

    /// The count caches of OW group gi of multi-instance domain P among launch positions [b, b + m) (their views
    /// written), on stream ls. Row i is of instance inst[i] of the domain (0xFFFFFFFF: another domain's row, skipped);
    /// `ordered`: positions in the cached launch order; `ranged`: in range launches over the group's keys.
    void group_counts(Part& P, u32 gi, cudaStream_t ls, const u64* states, u64 b, u64 m, u64* views, u32* counts,
                      u64 stride, const u32* inst, bool ordered, bool ranged)
    {
        const lifted::SchemaSet fixed = set(P, false), fc = set(P, true);
        lifted::Multi mm = multi_of(P, inst, ordered ? counts : nullptr);
        mm.first = b;
        mm.ow = P.plan.ows[gi];
        if (ranged)
            range(P, mm, P.plan.ow_keys[gi]);
        const lifted::Parents p{states, W, W, static_cast<u32>(m), der(), dw()};
        const lifted::Views v{views, V};
        const lifted::CountCache c = cache(P, counts, stride);
        if (fixed.count || !fc.count)
            check(lifted::launch_count_keys_multi(mm, p, v, fixed, c, true, ls), "launch_count_keys_multi");
        if (fc.count && mm.ow <= lifted::k_max_fc_ow)
            check(lifted::launch_count_keys_multi(mm, p, v, fc, c, fixed.count == 0, ls), "launch_count_keys_multi (fc)");
    }

    // ---------------------------------------------------------------------------------------------- numeric tables
    /// The instance ids of a batch's rows as the kernels read them: the batch's, else zeros (a table of one instance).
    [[nodiscard]] const u32* ids_of(const i32* task_ids, u64 n)
    {
        if (task_ids)
            return reinterpret_cast<const u32*>(task_ids);
        const void* before = zero_ids.data();
        auto* z = grow<u32>(zero_ids, n);
        if (z != before)
            check(cudaMemsetAsync(z, 0, zero_ids.size(), s), "cudaMemsetAsync");
        return z;
    }

    /// Rows [0, n) of `states` in the device's format, in the env's scratch.
    [[nodiscard]] u64* device_rows(const u64* states, u64 n, const u32* ids)
    {
        auto* d = grow<u64>(num_rows, n * RD);
        check(numeric::launch_convert_multi(numeric_device_views(), I, reinterpret_cast<const i32*>(ids), states,
                                            W + NN, W, d, RD, W, n, true, s),
              "numeric input");
        return d;
    }

    /// Views and count caches of the numeric rows [0, n) in the device's format, in L2-sized chunks, on s.
    void numeric_views_and_counts(const u64* rows, u64 n, u64* views, u32* counts, u64 stride, const u32* ids)
    {
        Part& P = parts[0];
        if (ax)
            closure(rows, n, reinterpret_cast<const i32*>(ids), views, RD);
        const u64 per = chunk();
        const auto groups = static_cast<u32>(P.plan.ows.size());
        for (u64 b = 0; b < n; b += per)
        {
            const u64 m = std::min(per, n - b);
            lifted::Multi mm = multi_of(P, ids, nullptr);
            mm.first = b;
            const lifted::Parents p{rows, RD, W, static_cast<u32>(m), der(), dw()};
            const lifted::Views v{views, V};
            if (!ax)
                check(lifted::launch_view_multi(mm, p, v, s), "launch_view_multi");
            P.fan.fork(s, groups);
            for (u32 gi = 0; gi < groups; ++gi)
            {
                mm.ow = P.plan.ows[gi];
                check(numeric::launch_count_multi(mm, p, v, cfg.witness_pruning, cfg.canonical_order, counts, stride,
                                                  dctl() + k_numeric, P.fan.lane(s, gi)),
                      "numeric count");
            }
            P.fan.join(s, groups);
        }
    }

    /// The goal flags of the numeric rows [0, n) in the device's format (fluent, derived and numeric goal conditions),
    /// in the env's scratch; rows without an instance are not written.
    [[nodiscard]] const u8* numeric_goals(const u64* rows, u64 n, const u32* ids, const u64* derived)
    {
        auto* flags = grow<u8>(goal_flag, n);
        check(numeric::launch_goals_multi(numeric_device_views(), I, reinterpret_cast<const i32*>(ids), rows, RD, W,
                                          n, derived, derived ? DW : 0, flags, nullptr, s),
              "numeric goals");
        return flags;
    }

    /// The step's picks of numeric rows: the successors of the picked (schema, rank) over `rows` (the device's format,
    /// whose moved rows they overwrite) and over the batch's rows, the launch groups' concurrently.
    void numeric_picks(rl::EnvBatch& b, u64* rows, const u32* ids, const envk::Select& sel, const MoveLabels& labels,
                       f32* cost)
    {
        Part& P = parts[0];
        numeric::Pick pk;
        pk.m = multi_of(P, ids, nullptr, true);
        pk.parents = lifted::Parents{rows, RD, W, static_cast<u32>(b.rows), der(), dw()};
        pk.views = lifted::Views{b.views, V};
        pk.schema = sel.pick_schema;
        pk.rank = sel.pick_rank;
        pk.counts = b.counts;
        pk.count_stride = C;
        pk.witness = cfg.witness_pruning;
        pk.canonical = cfg.canonical_order;
        pk.states = b.states;
        pk.row_words = W + NN;
        pk.out_schema = labels.schema;
        pk.out_binding = labels.binding;
        pk.label_width = labels.width;
        if (cost)
        {
            pk.cost = cost;
            pk.dynamic = static_cast<const u8*>(num_dynamic.data());
            pk.metrics = static_cast<const numeric::Metric*>(num_metrics.data());
            pk.programs = static_cast<const costs::Program*>(priced_programs.views.data());
        }
        pk.words_needed = dctl() + k_words_needed;
        pk.error = dctl() + k_err;
        pk.numeric_error = dctl() + k_numeric;
        const auto groups = static_cast<u32>(P.plan.ows.size());
        P.fan.fork(s, groups);
        for (u32 gi = 0; gi < groups; ++gi)
        {
            pk.m.ow = P.plan.ows[gi];
            check(numeric::launch_pick_multi(pk, P.fan.lane(s, gi)), "numeric pick");
        }
        P.fan.join(s, groups);
    }

    /// Views and count caches of rows [0, n) of instances `ids` (a table's or the suite's ids; `ordered`: in the
    /// cached launch order; `ranged`: the counts in range launches, part_views_and_counts): a table's on s; several
    /// domains: in L2-sized chunks of launch positions, each chunk's views of every domain's rows in one launch (the
    /// instances' views, all_views), then each domain's counts on its own stream (dom_ids: domain d's ids at
    /// dom_ids + d * dom_stride, domain_ids()). One view launch, not one per domain after the domain's picks: the views
    /// are bandwidth-bound and ran one after another anyway, and a graph's branches of a domain's views and counts
    /// start their counts well after their views.
    void views_and_counts(const u64* states, u64 n, u64* views, u32* counts, u64 stride, const u32* ids,
                          const u32* dom_ids, u64 dom_stride, bool ordered, bool ranged)
    {
        if (numeric)
        {
            const u32* of = ids_of(reinterpret_cast<const i32*>(ids), n);
            numeric_views_and_counts(device_rows(states, n, of), n, views, counts, stride, of);
            return;
        }
        // axioms: the views and derived words of every row in batch order first (the counts read both)
        if (ax)
            closure(states, n, reinterpret_cast<const i32*>(ids), views);
        if (!several())
        {
            part_views_and_counts(parts[0], s, states, n, views, counts, stride, ids, ordered, ranged);
            return;
        }
        const u64 per = chunk();
        for (u64 b = 0; b < n; b += per)
        {
            const u64 m = std::min(per, n - b);
            lifted::Multi mm;
            mm.views = static_cast<const rl::dev::TaskView*>(all_views.data());
            mm.inst = ids;
            if (ordered)
            {
                mm.order = counts + C0;
                mm.order_stride = C;
                mm.order_bad = dctl() + k_order_bad;
            }
            mm.first = b;
            mm.instances = I;
            if (!ax)
                check(lifted::launch_view_multi(mm, lifted::Parents{states, W, W, static_cast<u32>(m), nullptr, 0},
                                                lifted::Views{views, V}, s),
                      "launch_view_multi");
            lanes.fork(s, D);
            for (u32 d = 0; d < D; ++d)
            {
                Part& P = parts[d];
                const cudaStream_t ls = lanes.lane(s, d);
                const auto groups = static_cast<u32>(P.plan.ows.size());
                P.fan.fork(ls, groups);
                for (u32 gi = 0; gi < groups; ++gi)
                    group_counts(P, gi, P.fan.lane(ls, gi), states, b, m, views, counts, stride, dom_ids + d * dom_stride,
                                 ordered, ranged);
                P.fan.join(ls, groups);
            }
            lanes.join(s, D);
        }
    }

    /// Several domains: each domain's instance ids of the batch's rows ([D, n], suitek::launch_domain_ids).
    [[nodiscard]] const u32* domain_ids(const i32* task_ids, u64 n)
    {
        auto* out = grow<u32>(part_ids, u64{D} * n);
        check(suitek::launch_domain_ids(task_ids, n, static_cast<const u32*>(dom_of.data()),
                                        static_cast<const u32*>(loc_of.data()), I, D, out, n, s),
              "launch_domain_ids");
        return out;
    }

    /// The launch order of the batch's rows (several instances): the counts' order columns; over several domains the
    /// rows are grouped by domain first.
    void order_rows(const i32* inst, u64 n, u32* counts)
    {
        if (!multi() || !fast || label || n == 0)
            return;
        const u64 tb = lifted::order_temp_bytes(n);
        const lifted::OrderKeys keys = order_keys();
        const auto* ids = reinterpret_cast<const u32*>(inst);
        check(lifted::launch_order(ids, I, keys, n, grow<u8>(order_temp, tb), tb, counts + C0, counts + C0 + 1, C, s),
              "launch_order");
        detail::check_order(ctx, ids, I, keys, n, counts + C0, counts + C0 + 1, C, s);
    }

    /// The step's picks of multi-instance domain P's rows (rows of other domains have inst 0xFFFFFFFF), written over
    /// the parents, on stream ls: the launch groups' concurrently, in range launches over the cached launch order (the
    /// select's key starts).
    void part_picks(Part& P, cudaStream_t ls, rl::EnvBatch& b, const u32* inst, const lifted::Picks& pk0,
                    const lifted::Labels& lab, const lifted::SuccessorRows& rows)
    {
        const lifted::Parents p{b.states, W, W, static_cast<u32>(b.rows), der(), dw()};
        const lifted::Views v{b.views, V};
        lifted::Picks pk = pk0;
        pk.cache = cache(P, b.counts, C);
        const lifted::SchemaSet fixed = set(P, false, true), fc = set(P, true, true);
        const auto& launches = P.plan.launches(launch);
        const auto n = static_cast<u32>(launches.size());
        P.fan.fork(ls, n);
        for (u32 li = 0; li < n; ++li)
        {
            const detail::TableLaunch::Launch& l = launches[li];
            lifted::Multi mm = multi_of(P, inst, b.counts, true);
            mm.ow = l.ow;
            mm.words_lo = l.lo;
            mm.words_hi = l.hi;
            range(P, mm, l.keys);
            if (fixed.count)
                check(lifted::launch_pick_multi(mm, p, v, fixed, pk, lab, rows, l.wb, P.fan.lane(ls, li)),
                      "launch_pick_multi");
            if (fc.count && l.ow <= lifted::k_max_fc_ow)
                check(lifted::launch_pick_multi(mm, p, v, fc, pk, lab, rows, l.wb, P.fan.lane(ls, li)),
                      "launch_pick_multi (fc)");
        }
        P.fan.join(ls, n);
    }

    /// The picks of a one-instance table over the parents (written over them), on s.
    void single_picks(rl::EnvBatch& b, const lifted::Picks& pk0, const lifted::Labels& lab,
                      const lifted::SuccessorRows& rows)
    {
        Part& P = parts[0];
        const lifted::Parents p{b.states, W, W, static_cast<u32>(b.rows), der(), dw()};
        const lifted::Views v{b.views, V};
        lifted::Picks pk = pk0;
        pk.fc_of = static_cast<const u8*>(P.fc_of.data());
        pk.cache = cache(P, b.counts, C);
        const lifted::SchemaSet fixed = set(P, false), fc = set(P, true);
        const rl::dev::TaskView& t = P.dt->view(0);
        if (fixed.count)
            check(lifted::launch_pick(t, p, v, fixed, pk, lab, rows, s), "launch_pick");
        if (fc.count)
            check(lifted::launch_pick(t, p, v, fc, pk, lab, rows, s), "launch_pick (fc)");
    }

    /// The outcomes of the rows with task ids `inst`.
    [[nodiscard]] envk::Outcomes outcomes_of(const i32* inst) const
    {
        envk::Outcomes o;
        o.inst = inst;
        o.instances = I;
        o.domain_of = several() ? static_cast<const u32*>(oc_domain.data()) : nullptr;
        o.stride = suite->max_schemas();
        o.actions = static_cast<const u32*>(oc_actions.data());
        o.begin = static_cast<const u32*>(oc_begin.data());
        o.schema = static_cast<const u32*>(oc_schema.data());
        o.threshold = static_cast<const u64*>(oc_threshold.data());
        return o;
    }

    /// The outcome draws of a step of the batch; `advanced`: its draw counters are advanced already.
    [[nodiscard]] envk::Draws draws_of(const rl::EnvBatch& b, bool advanced) const
    {
        envk::Draws d;
        d.rows = b.rows;
        d.seed = cfg.seed;
        d.seed_dev = dseed();
        d.seeds = b.seeds;
        d.env_ids = b.env_ids;
        d.first_env = b.first_env;
        d.draws = b.draws;
        d.advanced = advanced ? 1 : 0;
        return d;
    }

    /// The outcome tables of a probabilistic suite (envk::Outcomes).
    void setup_outcomes()
    {
        const u32 width = suite->max_schemas();
        std::vector<u32> actions(D), begin(u64{D} * (width + 1), 0), schema(u64{D} * width, 0), domain(I);
        std::vector<u64> threshold(u64{D} * width, 0);
        for (u32 d = 0; d < D; ++d)
        {
            const rl::TaskTable& t = *suite->table(d);
            actions[d] = t.num_actions();
            u32* from = begin.data() + u64{d} * (width + 1);
            u32* sc = schema.data() + u64{d} * width;
            u64* th = threshold.data() + u64{d} * width;
            u32 at = 0;
            for (u32 a = 0; a < t.num_actions(); ++a)
            {
                from[a] = at;
                if (!t.probabilistic())
                {
                    sc[at++] = a;
                    continue;
                }
                for (u32 j = 0; j < t.num_outcomes(a); ++j, ++at)
                {
                    sc[at] = t.outcome_schemas(a)[j];
                    th[at] = t.outcome_thresholds(a)[j];
                }
            }
            std::fill(from + t.num_actions(), from + width + 1, at);  // a row past the actions has no outcomes
        }
        for (u32 g = 0; g < I; ++g)
            domain[g] = suite->ref(g).domain;
        oc_domain = upload(ctx, domain, s);
        oc_actions = upload(ctx, actions, s);
        oc_begin = upload(ctx, begin, s);
        oc_schema = upload(ctx, schema, s);
        oc_threshold = upload(ctx, threshold, s);
        wait(s, "the outcome tables' upload");  // the pageable sources
    }

    /// General path: the successors under actions of the rows of a probabilistic task (the expansion has one row per
    /// outcome), into scratch.
    [[nodiscard]] const u32* action_counts(const u64* states, const i32* inst, u64 rows)
    {
        auto* off = grow<i32>(f_offsets2, rows + 1);
        const u64 total = x->count(rl::StateBatchView{states, rows, W, W + NN, NN}, inst, expand_options(cfg));
        rl::Expansion e;
        e.words = W;
        e.numeric_words = NN;
        e.label_width = L;
        e.offsets = off;
        e.capacity = total;
        e.schema = grow<i32>(f_schema, total);
        x->write(e);
        auto* counts = grow<u32>(oc_counts, rows);
        check(envk::launch_action_counts(outcomes_of(inst), off, e.schema, rows, counts, s), "launch_action_counts");
        return counts;
    }

    /// General path: the successor counts of `rows` states into count (rows of i32).
    void general_counts(const u64* states, const i32* inst, u64 rows, i32* count)
    {
        if (chance)
        {
            const u32* counts = action_counts(states, inst, rows);
            check(envk::launch_row_counts(counts, 1, 1, nullptr, rows, count, s), "launch_row_counts");
            return;
        }
        auto* off = grow<i32>(f_offsets2, rows + 1);
        (void)expand(states, inst, rows, false, off);
        check(envk::launch_row_counts(nullptr, 0, 0, off, rows, count, s), "launch_row_counts");
    }

    /// The env's own bank of starts (entries 0: none).
    [[nodiscard]] rl::BankOut own_bank() const noexcept
    {
        rl::BankOut o;
        if (!B)
            return o;
        o.entries = B;
        o.words = W;
        o.numeric_words = NN;
        o.states = static_cast<u64*>(bank_states.data());
        o.task_ids = static_cast<i32*>(bank_inst.data());
        o.goal_pos = static_cast<u64*>(bank_goal_pos.data());
        o.goal_neg = static_cast<u64*>(bank_goal_neg.data());
        o.length = static_cast<i32*>(bank_length.data());
        o.counts = static_cast<u32*>(bank_counts.data());
        o.hashes = static_cast<u64*>(bank_hash.data());
        if (fast)
        {
            o.cache_words = C0;
            o.cache = static_cast<u32*>(bank_cache.data());
            if (!label)
            {
                o.view_words = V;
                o.views = static_cast<u64*>(bank_view.data());
            }
        }
        return o;
    }

    /// rl::check_bank, and the device env's caches of the bank's states.
    void check_given_bank(const rl::BankView& bank) const
    {
        rl::check_bank(*suite, cfg, bank);
        if (!fast)
            return;
        const u64 columns = C0, views = label ? 0 : V;
        if (bank.cache_words != columns || bank.view_words != views || !bank.cache || (views && !bank.views))
            throw std::invalid_argument("mymyr: device env: a bank of starts needs its caches: cache [entries, " +
                                        std::to_string(columns) + "] and views [entries, " + std::to_string(views) +
                                        "], as DeviceEnv::bank() has them");
    }

    /// The instances of a batch with task ids `inst` (and, for resets and finishes with a bank of starts, the bank that
    /// the batch names, else the env's own, its start ids and lengths), as the env kernels read them.
    [[nodiscard]] envk::Instances instances(i32* inst, const rl::BankView& given = {}, i32* start_ids = nullptr,
                                            i32* start_length = nullptr) const
    {
        envk::Instances in;
        in.count = I;
        in.inst = inst;
        in.views = label                              ? masks->device_views()
                   : fast && several()               ? static_cast<const rl::dev::TaskView*>(all_views.data())
                   : fast && (multi() || numeric)    ? parts[0].dt->device_views()
                                                     : nullptr;
        in.init_row = static_cast<const u64*>(init_row.data());
        in.init_count = static_cast<const u32*>(init_counts.data());
        in.init_goal = static_cast<const u8*>(init_goal.data());
        if (fast)
        {
            in.init_cache = static_cast<const u32*>(init_cache.data());
            in.cache_words = C0;
            in.init_view = static_cast<const u64*>(init_view.data());
            in.view_words = V;
            in.inst_view_words = static_cast<const u64*>(inst_view_words.data());
            in.derived_at = VV;
            in.derived_words = dw();
            if (mask_goals)
            {
                in.goal_off = static_cast<const u32*>(goal_off.data());
                in.goal_word = static_cast<const u32*>(goal_word.data());
                in.goal_wpos = static_cast<const u64*>(goal_wpos.data());
                in.goal_wneg = static_cast<const u64*>(goal_wneg.data());
                in.goal_never = static_cast<const u8*>(goal_never.data());
            }
        }
        in.goal_pos = static_cast<const u64*>(goal_pos.data());
        in.goal_neg = static_cast<const u64*>(goal_neg.data());
        in.fluent_slots = static_cast<const u32*>(inst_fluent_slots.data());
        in.init_hash = static_cast<const u64*>(init_hash.data());
        in.numeric_words = NN ? static_cast<const u32*>(inst_numeric.data()) : nullptr;
        in.max_steps = static_cast<const u32*>(max_steps.data());
        if (B)
        {
            // resets copy the bank's entries instead of the instances' initial states
            const rl::BankView bank = given.entries ? given : static_cast<rl::BankView>(own_bank());
            in.starts = B;
            in.start_inst = bank.task_ids;
            in.bank_length = bank.length;
            in.start_ids = start_ids;
            in.start_length = start_length;
            in.init_row = bank.states;
            in.init_count = bank.counts;
            in.init_hash = bank.hashes;
            in.goal_pos = bank.goal_pos;
            in.goal_neg = bank.goal_neg;
            if (fast)
            {
                in.init_cache = bank.cache;
                // (views of zero words may come as a null pointer)
                in.init_view = bank.views ? bank.views : static_cast<const u64*>(bank_view.data());
            }
        }
        return in;
    }

    /// A bank's successor counts, caches and views from its states and instances, in stream order (fast and label
    /// paths: capturable; the general path waits for the counts).
    void derive_bank(const rl::BankOut& bank)
    {
        const u64* states = bank.states;
        i32* ids = bank.task_ids;
        auto* counts = reinterpret_cast<i32*>(bank.counts);
        if (!fast)
        {
            general_counts(states, ids, B, counts);
            return;
        }
        u32* cache = bank.cache;
        if (label)
            label_counts(states, B, ids, nullptr, cache);
        else
        {
            u64* views = bank.views ? bank.views : static_cast<u64*>(bank_view.data());
            const auto* of = reinterpret_cast<const u32*>(ids);
            if (several())
            {
                // (a domain writes the counts of its own schemas only)
                check(cudaMemsetAsync(cache, 0, u64{B} * C0 * sizeof(u32), s), "cudaMemsetAsync");
                views_and_counts(states, B, views, cache, C0, of, domain_ids(ids, B), B, false, false);
            }
            else
                views_and_counts(states, B, views, cache, C0, of, nullptr, 0, false, false);
        }
        check(envk::launch_row_counts(cache, label ? 1 : S, C0, nullptr, B, counts, s), "launch_row_counts");
    }

    /// The finish's scratch for the autoresets of wide visited tables (envk::Finish::restarts), or null.
    u64* restarts_for(const rl::EnvBatch& b)
    {
        if (b.visited_capacity < envk::k_wide_visited || !cfg.autoreset)
            return nullptr;
        return grow_restarts(b.rows);
    }

    /// The restart scratch of `rows` rows (envk::Finish::restarts): its counters zero when it is (re)allocated.
    u64* grow_restarts(u64 rows)
    {
        const void* before = restarts.data();
        u64* p = grow<u64>(restarts, 2 * rows + 2);
        if (p != before)
            check(cudaMemsetAsync(p, 0, 2 * sizeof(u64), s), "cudaMemsetAsync (restarts)");
        return p;
    }

    /// The batch's visited tables as the env kernels read them (capacity 0: none).
    [[nodiscard]] static envk::VisitedRows visited_of(const rl::EnvBatch& b) noexcept
    {
        envk::VisitedRows v;
        if (!b.visited_capacity)
            return v;
        v.table = b.visited;
        v.count = b.visited_count;
        v.capacity = b.visited_capacity;
        v.status = b.visited_status;
        return v;
    }

    /// The end of a step that is the same on every path: what the rows' environments are configured for, their arrays
    /// and the outputs. The caller adds where the reached states' successor counts, goal flags and cache are.
    envk::Finish finish_of(const rl::EnvBatch& b, const rl::StepOutputs& out, const u8* status, const i32* next_task_ids)
    {
        envk::Finish f;
        f.rows = b.rows;
        f.words = W;
        f.row_words = W + NN;
        f.states = b.states;
        f.steps = b.steps;
        f.status = status;
        f.goal_pos = b.goal_pos;
        f.goal_neg = b.goal_neg;
        f.step_reward = cfg.step_reward;
        f.goal_reward = cfg.goal_reward;
        f.dead_end_reward = cfg.dead_end_reward;
        f.autoreset = cfg.autoreset ? 1 : 0;
        f.dead_end = cfg.dead_end == rl::DeadEnd::NoSuccessors ? 1 : 0;
        f.dead_end_terminal = cfg.dead_end_terminal ? 1 : 0;
        f.in = instances(b.task_ids, b.bank, b.start_ids, b.start_length);
        f.next_task_ids = next_task_ids;
        f.sampling = sampling_of(b);
        f.error = dctl() + k_err;
        f.reward = out.reward;
        f.terminated = out.terminated;
        f.truncated = out.truncated;
        f.goal = out.goal;
        f.invalid = out.invalid;
        f.count = out.count;
        f.final_states = out.final_states;
        f.outcome = out.outcome;
        f.final_task_ids = out.final_task_ids;
        f.final_steps = out.final_steps;
        f.final_return = out.final_return;
        f.final_start_ids = out.final_start_ids;
        f.final_start_length = out.final_start_length;
        f.episode_return = b.episode_return;
        f.episode_over = b.episode_over;
        if (cfg.costs)
        {
            f.final_cost = out.final_cost;
            f.cost = out.cost;
            f.episode_cost = b.episode_cost;
            f.programs = static_cast<const costs::Program*>(priced_programs.views.data());
            f.domain_of = several() ? static_cast<const u32*>(dom_of.data()) : nullptr;
            f.local_of = several() ? static_cast<const u32*>(loc_of.data()) : nullptr;
        }
        f.at_goal = b.at_goal;
        f.schema = out.schema;
        f.binding = out.binding;
        f.label_width = out.label_width;
        f.visited = visited_of(b);
        f.revisited = out.revisited;
        f.restarts = restarts_for(b);
        return f;
    }

    [[nodiscard]] MoveLabels move_labels(const rl::StepOutputs& out, u64 rows)
    {
        // (probabilistic: the moves' schema is the outcome's, which the costs read; out.schema is the action)
        MoveLabels l{chance ? nullptr : out.schema, out.binding, out.binding ? out.label_width : L};
        if (cfg.costs && !l.schema)
            l.schema = grow<i32>(move_schema, rows);
        if (cfg.costs && !l.binding && L)
            l.binding = grow<i32>(move_binding, rows * L);
        return l;
    }

    /// The costs of the moves are those of the programs at the labels `l`.
    static void price(envk::Finish& f, const MoveLabels& l)
    {
        f.move_schema = l.schema;
        f.move_binding = l.binding;
        f.move_width = l.width;
    }

    /// Costs that depend on the state: the host evaluates every move of a batch from the state it starts in. The states
    /// are read before the move (`before`), the labels after it.
    struct HostCosts
    {
        std::vector<u64> states;
        std::vector<i32> ids, schema, binding;
        std::vector<u8> status;
        std::vector<f32> cost;
    } priced;
    const f32* host_costs(rl::EnvBatch& b, const u8* status, const MoveLabels& l, auto&& move)
    {
        const u64 n = b.rows, RW = W + NN;
        HostCosts& h = priced;
        h.states.resize(n * RW);
        h.ids.resize(b.task_ids ? n : 0);
        h.status.resize(n);
        h.schema.resize(n);
        h.binding.resize(n * l.width);
        h.cost.resize(n);
        {
            const HostWait rows("the moves");
            rows.copy(h.states.data(), b.states, h.states.size() * sizeof(u64), cudaMemcpyDeviceToHost, s);
            if (b.task_ids)
                rows.copy(h.ids.data(), b.task_ids, n * sizeof(i32), cudaMemcpyDeviceToHost, s);
            rows.copy(h.status.data(), status, n, cudaMemcpyDeviceToHost, s);
            move();
            rows.copy(h.schema.data(), l.schema, n * sizeof(i32), cudaMemcpyDeviceToHost, s);
            if (l.width)
                rows.copy(h.binding.data(), l.binding, h.binding.size() * sizeof(i32), cudaMemcpyDeviceToHost, s);
            rows.stream(s);
        }
        for (u64 i = 0; i < n; ++i)
        {
            const u32 k = b.task_ids ? static_cast<u32>(h.ids[i]) : 0;
            h.cost[i] = h.status[i] == envk::k_ok && k < I
                            ? step_costs->step(k, h.states.data() + i * RW, W, h.schema[i], h.binding.data() + i * l.width)
                            : 0.0f;
        }
        auto* cost = grow<f32>(move_cost, n);
        const HostWait up("the costs' upload");
        up.copy(cost, h.cost.data(), n * sizeof(f32), cudaMemcpyHostToDevice, s);
        up.stream(s);
        return cost;
    }

    /// The costs' constants: every domain's programs, or none when the host computes the costs. A numeric table on the
    /// fast path computes the costs that depend on the state in its picks.
    void setup_costs()
    {
        const bool dynamic = step_costs && step_costs->needs_state();
        if (!step_costs || (dynamic && !numeric))
        {
            if (step_costs && fast)
                throw std::logic_error("mymyr: device env: costs that depend on the state on the fast path (internal error)");
            return;
        }
        priced_programs = costs::build_suite(ctx, *suite, *step_costs, s, dynamic);
        if (dynamic)
        {
            const u32 columns = suite->max_schemas();
            std::vector<u8> by_state(u64{I} * std::max<u32>(columns, 1), 0);
            std::vector<numeric::Metric> metrics(I);
            for (u32 g = 0; g < I; ++g)
            {
                const heuristics::ActionCosts& c = step_costs->of(g);
                const auto& metric = suite->task(g)->compiled().num.metric;
                metrics[g] = {static_cast<u32>(c.kind()), metric.begin, metric.end};
                for (u32 x = 0; x < suite->task(g)->num_schemas(); ++x)
                    by_state[u64{g} * columns + x] = c.step_needs_state(x) ? 1 : 0;
            }
            num_dynamic = upload(ctx, by_state, s);
            num_metrics = upload(ctx, metrics, s);
            wait(s, "the cost programs' upload");  // the pageable sources
        }
        if (several() && !dom_of.data())
        {
            std::vector<u32> dom(I), loc(I);
            for (u32 g = 0; g < I; ++g)
            {
                const rl::TaskSuite::Ref r = suite->ref(g);
                dom[g] = r.domain;
                loc[g] = r.local;
            }
            dom_of = upload(ctx, dom, s);
            loc_of = upload(ctx, loc, s);
        }
        wait(s, "the cost programs' upload");  // the pageable sources
    }

    /// The goal flags of the batch's rows into goal (device). Goals with derived literals read the rows' derived words:
    /// `derived` (der() after a closure of these rows), or a closure of the rows into scratch views.
    void goals(const rl::EnvBatch& batch, u8* goal, const u64* derived = nullptr)
    {
        envk::Finish query;
        query.rows = batch.rows;
        query.words = W;
        query.row_words = W + NN;
        query.states = batch.states;
        query.goal_pos = batch.goal_pos;
        query.goal_neg = batch.goal_neg;
        query.in = instances(batch.task_ids);
        query.error = dctl() + k_err;
        if (numeric && !batch.goals())
        {
            const u32* ids = ids_of(batch.task_ids, batch.rows);
            const u64* rows = device_rows(batch.states, batch.rows, ids);
            if (ax && !derived)
            {
                closure(rows, batch.rows, reinterpret_cast<const i32*>(ids), grow<u64>(ax_views, batch.rows * V), RD);
                derived = der();
            }
            query.goal_flag = numeric_goals(rows, batch.rows, ids, derived);
            check(envk::launch_goal(rl::dev::TaskView{}, query, goal, s), "launch_goal");
            return;
        }
        if (fast || batch.goals())
        {
            if (fast && ax && !mask_goals && !batch.goals())
            {
                if (!derived)
                {
                    closure(batch.states, batch.rows, batch.task_ids, grow<u64>(ax_views, batch.rows * V));
                    derived = der();
                }
                query.derived = derived;
                query.derived_words = DW;
            }
            const rl::dev::TaskView task = fast && !label && !several() ? parts[0].dt->view(0) : rl::dev::TaskView{};
            check(envk::launch_goal(task, query, goal, s), "launch_goal");
            return;
        }
        no_capture("goal");
        goal_rows.resize(batch.rows * (W + NN));
        goal_ids.resize(batch.task_ids ? batch.rows : 0);
        goal_host.resize(batch.rows);
        if (batch.rows)
        {
            const WaitScope scope("DeviceEnv::goal", "the general path tests goals on the host");
            const HostWait rows("the states");
            rows.copy(goal_rows.data(), batch.states, goal_rows.size() * sizeof(u64), cudaMemcpyDeviceToHost, s);
            if (batch.task_ids)
                rows.copy(goal_ids.data(), batch.task_ids, goal_ids.size() * sizeof(i32), cudaMemcpyDeviceToHost, s);
            rows.stream(s);
            rl::row_goals(*suite, rl::StateBatchView{goal_rows.data(), batch.rows, W, W + NN, NN},
                          batch.task_ids ? goal_ids.data() : nullptr, nullptr, {.holds = goal_host.data()},
                          rl::Invalid::Throw, nullptr, "DeviceEnv::goal");
            const HostWait flags("the goal flags' upload");
            flags.copy(goal, goal_host.data(), batch.rows, cudaMemcpyHostToDevice, s);
            flags.stream(s);
        }
    }

    /// General path: the offsets (and, with `full`, the rows) of the expansion of `rows` states into the flat buffers.
    rl::Expansion expand(const u64* states, const i32* inst, u64 rows, bool full, i32* offsets)
    {
        const u64 total = x->count(rl::StateBatchView{states, rows, W, W + NN, NN}, inst, expand_options(cfg));
        rl::Expansion e;
        e.words = W;
        e.numeric_words = NN;
        e.label_width = L;
        e.offsets = offsets;
        if (full)
        {
            e.capacity = total;
            e.succ = grow<u64>(f_succ, total * (W + NN));
            e.schema = grow<i32>(f_schema, total);
            e.binding = grow<i32>(f_binding, total * L);
            e.goal = grow<u8>(f_goal, total);
        }
        x->write(e);
        if (e.words_needed > W)
            throw std::logic_error("mymyr: device env: a successor is wider than the rows (internal error)");
        return e;
    }

    void check_batch(const rl::EnvBatch& b, const rl::StepOutputs* out) const
    {
        rl::check_env(*suite, b, out);
        if (b.words != W)
            throw std::invalid_argument("mymyr: device env: state rows of " + std::to_string(b.words) + " words; the device "
                                        "env takes exactly " + std::to_string(W));
        // views of zero words (instances whose kernels read no view) may come as a null pointer
        if (b.rows && !b.at_goal)
            throw std::invalid_argument("mymyr: device env: the batch needs its at_goal flags (EnvBatch::at_goal, "
                                        "[rows] u8 on the device: reset() writes them)");
        if (fast && b.rows && (!b.counts || (V && !b.views)))
            throw std::invalid_argument("mymyr: device env: the fast path needs the cache arrays (counts [rows, " +
                                        std::to_string(C) + "], views [rows, " + std::to_string(V) + "])");
    }

    /// check_batch of a call that begins episodes: with a bank of starts, the batch also carries its ids and lengths.
    void check_batch_of_episodes(const rl::EnvBatch& b, const rl::StepOutputs* out) const
    {
        check_batch(b, out);
        if (b.bank.entries)
            check_given_bank(b.bank);
        if (B)
            rl::check_bank_batch(b);
    }

    /// The instances' goals as the words of their masks that are not zero (envk::Instances: goal_off, goal_word, ...),
    /// unless a goal has derived literals: then every row's goal test is goal_holds of its instance, over its derived
    /// words (mask_goals false).
    void goal_words()
    {
        std::vector<u64> wpos, wneg;
        std::vector<u32> off{0}, word;
        std::vector<u8> never(I);
        mask_goals = !numeric;  // numeric goal conditions: the numeric kernels' test
        for (u32 g = 0; g < I; ++g)
        {
            const rl::TaskTable::Instance& in = suite->instance(g);
            never[g] = in.goal_unsatisfiable ? 1 : 0;
            mask_goals = mask_goals && !in.goal_derived;
            for (u32 w = 0; w < in.goal_pos.size(); ++w)
                if (in.goal_pos[w] | in.goal_neg[w])
                {
                    word.push_back(w);
                    wpos.push_back(in.goal_pos[w]);
                    wneg.push_back(in.goal_neg[w]);
                }
            off.push_back(static_cast<u32>(word.size()));
        }
        if (!mask_goals)
            return;
        goal_off = upload(ctx, off, s);
        goal_word = upload(ctx, word, s);
        goal_wpos = upload(ctx, wpos, s);
        goal_wneg = upload(ctx, wneg, s);
        goal_never = upload(ctx, never, s);
    }

    /// Label mode's constants: the device masks of the suite, the goal words, and the initial states' 0/1 counts as
    /// their count cache (the host's, checked against the device's existence test).
    void setup_label()
    {
        masks = std::make_unique<DeviceMasks>(ctx, suite);
        RD = W;
        for (u32 g = 0; numeric && g < I; ++g)
        {
            RD = std::max(RD, W + suite->task(g)->numeric_slots());
            const u32 ow = suite->task(g)->compiled().ow;
            if (std::find(label_ows.begin(), label_ows.end(), ow) == label_ows.end())
                label_ows.push_back(ow);
        }
        S = 1;
        C0 = C = 1;
        V = 0;
        goal_words();
        init_cache = upload(ctx, init_count, s);
        init_view = DeviceBuffer(ctx, sizeof(u64), s);
        std::vector<i32> ids(I);
        std::iota(ids.begin(), ids.end(), 0);
        iota = upload(ctx, ids, s);
        DeviceBuffer got(ctx, u64{I} * sizeof(u32), s);
        DeviceBuffer views(ctx, std::max<u64>(1, u64{I} * masks->view_words()) * sizeof(u64), s);
        const DeviceMasks::Batch rows{static_cast<const u64*>(init_row.data()), I, W, W + NN,
                                      static_cast<const i32*>(iota.data())};
        masks->any(rows, nullptr, static_cast<u32*>(got.data()), 1, static_cast<u64*>(views.data()), s);
        std::vector<u32> counts(I);
        const HostWait wait("the initial states' counts");
        wait.copy(counts.data(), got.data(), u64{I} * sizeof(u32), cudaMemcpyDeviceToHost, s);
        wait.stream(s);
        for (u32 g = 0; g < I; ++g)
            if (counts[g] != init_count[g])
                throw std::logic_error("mymyr: device env: the device finds " + std::string(counts[g] ? "an" : "no") +
                                       " applicable action in the initial state of instance " + std::to_string(g) +
                                       ", the host " + (init_count[g] ? "one" : "none") + " (internal error)");
    }

    /// Label mode: the 0/1 counts of rows [0, n) with skip[i] zero (null: every row) into the count cache, from their
    /// matcher views (scratch).
    void label_counts(const u64* states, u64 n, const i32* ids, const u8* skip, u32* counts)
    {
        const DeviceMasks::Batch rows{states, n, W, W + NN, ids};
        masks->any(rows, skip, counts, C, grow<u64>(label_views, std::max<u64>(1, n * masks->view_words())), s,
                   numeric ? dctl() + k_numeric : nullptr);
    }

    /// The label step's moves over rows with numeric values, one launch per width class of the instances; returns the
    /// costs it wrote (null: the costs are the programs').
    [[nodiscard]] f32* numeric_label_moves(const rl::EnvBatch& b, const envk::LabelStep& ls)
    {
        const u64 n = b.rows;
        numeric::LabelNumeric ln;
        ln.row_words = W + NN;
        ln.views.words = masks->view_words();
        if (masks->applicable_view_words())  // conditional effects read the views of the rows before the moves
        {
            ln.views.data = grow<u64>(label_views, n * masks->view_words());
            masks->views_of({b.states, n, W, W + NN, b.task_ids}, ln.views.data, s);
        }
        if (num_dynamic.size())
        {
            ln.cost = grow<f32>(move_cost, n);
            ln.dynamic = static_cast<const u8*>(num_dynamic.data());
            ln.num_schemas = suite->max_schemas();
            ln.metrics = static_cast<const numeric::Metric*>(num_metrics.data());
            ln.programs = static_cast<const costs::Program*>(priced_programs.views.data());
        }
        ln.numeric_error = dctl() + k_numeric;
        for (const u32 ow : label_ows)
        {
            ln.ow = ow;
            check(numeric::launch_label_step(ls, ln, s), "numeric label step");
        }
        return ln.cost;
    }

    /// The device views of the instances of a numeric table.
    [[nodiscard]] const rl::dev::TaskView* numeric_device_views() const
    {
        return label ? masks->device_views() : parts[0].dt->device_views();
    }

    /// The fast path's axiom evaluator over the suite's instances (global ids) and the derived words of a row.
    void setup_axioms()
    {
        const auto ref = [&](u32 g) { return suite->ref(g); };
        closure_of = detail::AxiomClosure::create(
            ctx, I, [&](u32 g) { return parts[ref(g).domain].dt->view(ref(g).local); },
            [&](u32 g) { return rl::task_view(parts[ref(g).domain].dt->bundle(ref(g).local)); },
            [&](u32 g) -> const Task& { return *suite->task(g); }, s);
        DW = closure_of.words;
    }

    /// The fast path's constants: per domain its device table, launch plan, schema sets and recorded regions; per
    /// instance its view words, goal words and initial cache (checked against the host's initial counts).
    void setup_fast()
    {
        S = suite->max_schemas();
        parts.resize(D);
        for (u32 d = 0; d < D; ++d)
        {
            Part& P = parts[d];
            P.table = suite->table(d);
            P.dt = DeviceTaskTable::upload(ctx, P.table);
            P.dt->acquire(s);
            P.multi = several() || numeric || P.table->size() > 1;
        }
        const u32 wi = cfg.witness_pruning ? 0 : 1;
        std::vector<u64> ivw(I);
        for (u32 g = 0; g < I; ++g)
        {
            const rl::TaskSuite::Ref r = suite->ref(g);
            const rl::dev::TaskView& tv = parts[r.domain].dt->view(r.local);
            ivw[g] = u64{tv.view_rows} * tv.ow;
            VV = std::max<u64>(VV, ivw[g]);
            ax = ax || suite->task(g)->has_axioms();
        }
        inst_view_words = upload(ctx, ivw, s);
        if (ax)
            setup_axioms();
        V = VV + dw();
        goal_words();
        // the recorded schemas of each instance: those whose segments the device sorts (their picks would search every
        // binding), where the region holds their rank bitmap, or their keys pay for the region's traffic
        const rl::dev::MatchOrder order = env_order();
        for (Part& P : parts)
        {
            const u32 Id = P.table->size();
            std::vector<u32> reg(u64{std::max<u32>(S, 1)} * Id, rl::dev::k_none), rank(reg.size(), rl::dev::k_none);
            std::vector<u32> tables;
            for (u32 i = 0; i < Id && !numeric; ++i)  // (the numeric kernels record nothing)
            {
                const plan::Compiled& CC = P.table->task(i)->compiled();
                const rl::dev::TaskView tv = rl::task_view(P.dt->bundle(i));
                u32 n = 0;
                for (u32 k = 0; k < P.table->num_actions() && k < CC.schemas.size(); ++k)
                {
                    const plan::Schema& ps = CC.schemas[k];
                    const plan::Matcher& m = ps.pre[wi];
                    const u32 flags = rl::dev::schema_matcher_flags(tv, k, cfg.witness_pruning);
                    const bool fc = rl::dev::device_fc(flags, order);
                    if (!cfg.canonical_order || ps.arity <= 1 || !rl::dev::device_sorts(flags, fc))
                        continue;
                    const std::vector<u32> rt = m.steps.size() >= k_rank_steps
                                                    ? rank_table(tv, k, cfg.witness_pruning, ps.arity)
                                                    : std::vector<u32>{};
                    const bool keys = (fc || m.steps.size() >= k_deep) && lifted::pick_keys_fit(ps.arity, CC.num_objects);
                    if (rt.empty() && !keys)
                        continue;
                    reg[u64{i} * S + k] = n++;
                    if (!rt.empty())
                    {
                        rank[u64{i} * S + k] = static_cast<u32>(tables.size());
                        tables.insert(tables.end(), rt.begin(), rt.end());
                    }
                }
                P.regions = std::max(P.regions, n);
            }
            if (tables.size() > std::numeric_limits<u32>::max())
                throw std::length_error("mymyr: device env: the rank tables exceed 2^32 words");
            P.seg_cap = P.regions ? k_seg_cap : 0;
            P.region = upload(ctx, reg, s);
            RD = W;
            for (u32 i = 0; numeric && i < Id; ++i)
                RD = std::max(RD, W + P.table->task(i)->numeric_slots());
            if (!tables.empty())
            {
                P.rank = upload(ctx, rank, s);
                P.rank_table = upload(ctx, tables, s);
            }
            P.C0 = lifted::cache_stride(S, P.regions, P.seg_cap);
            C0 = std::max(C0, P.C0);
        }
        C = multi() ? C0 + 2 : C0;
        for (Part& P : parts)
        {
            if (P.multi)
            {
                // a suite's domains lay their caches out with the suite's S (their schemas past their own: count 0)
                P.plan = detail::plan_launches(ctx, *P.dt, s, several() ? S : 0, true);
                // the auxiliary streams of the launch groups exist before any capture
                P.fan.reserve(static_cast<u32>(std::max({P.plan.ows.size(), P.plan.widest.size(), P.plan.per_bucket.size()})));
                continue;
            }
            // the device's matcher per schema (rl::dev::device_fc)
            const SchemaPlacement pl = ChunkGenerator::place(*P.table->task(0), cfg.witness_pruning);
            const rl::dev::TaskView tv = rl::task_view(P.dt->bundle(0));
            // the counts' schemas are the actions; the picks run any outcome's schema (fc_of)
            std::vector<u32> sv, fcs;
            std::vector<u8> fc(std::max<u32>(S, 1), 0);
            for (const u32 k : pl.device)
            {
                const bool forward =
                    rl::dev::device_fc(rl::dev::schema_matcher_flags(tv, k, cfg.witness_pruning), order);
                fc[k] = forward ? 1 : 0;
                if (k < P.table->num_actions())
                    (forward ? fcs : sv).push_back(k);
            }
            P.n_fixed = static_cast<u32>(sv.size());
            P.n_fc = static_cast<u32>(fcs.size());
            sv.insert(sv.end(), fcs.begin(), fcs.end());
            P.sets = upload(ctx, sv, s);
            P.fc_of = upload(ctx, fc, s);
        }
        if (several())
        {
            // the launch order groups the rows by domain, then by the domain's own key (OW, bucket, instance): an
            // instance's key is its rank in that order, the domains' ranks one after another, so the keys span [0, I)
            // (the narrowest key range for lifted::launch_order's counting sort)
            std::vector<u32> base(D + 1, 0);
            for (u32 d = 0; d < D; ++d)
            {
                parts[d].key_base = base[d];
                base[d + 1] = base[d] + parts[d].table->size();
            }
            std::vector<u32> key(I), dom(I), loc(I);
            for (u32 g = 0; g < I; ++g)
            {
                const rl::TaskSuite::Ref r = suite->ref(g);
                dom[g] = r.domain;
                loc[g] = r.local;
                key[g] = base[r.domain] + parts[r.domain].plan.host_key[r.local];
            }
            okey = upload(ctx, key, s);
            dom_of = upload(ctx, dom, s);
            loc_of = upload(ctx, loc, s);
            std::vector<rl::dev::TaskView> tv(I);
            std::vector<u32> ids(u64{D} * I, ~u32{0});
            for (u32 g = 0; g < I; ++g)
            {
                tv[g] = parts[dom[g]].dt->view(loc[g]);
                ids[u64{dom[g]} * I + g] = loc[g];
            }
            all_views = upload(ctx, tv, s);
            init_ids = upload(ctx, ids, s);
            lanes.reserve(D);
        }
        // the key starts of either launch mode's ranged() steps (set_launch)
        if (fast && (several() || (multi() && parts[0].plan.per_bucket.size() > 1)))
            starts = DeviceBuffer(ctx, (u64{I} + 1) * sizeof(u32), s);
        // the initial states' caches (instance g's at row g; rows C0 apart, no launch order)
        init_cache = DeviceBuffer(ctx, std::max<u64>(u64{I} * C0, 1) * sizeof(u32), s);
        check(cudaMemsetAsync(init_cache.data(), 0, std::max<u64>(u64{I} * C0, 1) * sizeof(u32), s), "cudaMemsetAsync");
        init_view = DeviceBuffer(ctx, std::max<u64>(u64{I} * V, 1) * sizeof(u64), s);
        {
            std::vector<i32> ids(I);
            std::iota(ids.begin(), ids.end(), 0);
            iota = upload(ctx, ids, s);
            views_and_counts(static_cast<const u64*>(init_row.data()), I, static_cast<u64*>(init_view.data()),
                             static_cast<u32*>(init_cache.data()), C0, static_cast<const u32*>(iota.data()),
                             static_cast<const u32*>(init_ids.data()), I, false, false);
        }
        std::vector<u32> cache(u64{I} * C0);
        const HostWait wait("the initial states' counts");
        wait.copy(cache.data(), init_cache.data(), cache.size() * sizeof(u32), cudaMemcpyDeviceToHost, s);
        wait.stream(s);
        for (u32 g = 0; g < I; ++g)
        {
            u64 sum = 0;
            for (u32 k = 0; k < S; ++k)
                sum += cache[u64{g} * C0 + k];
            if (sum != init_count[g])
                throw std::logic_error("mymyr: device env: the device counts " + std::to_string(sum) + " successors of the "
                                       "initial state of instance " + std::to_string(g) + ", the host " +
                                       std::to_string(init_count[g]) + " (internal error)");
        }
    }
};

std::string DeviceEnv::fast_unsupported(const rl::TaskSuite& suite, const rl::EnvConfig& config)
{
    if (config.actions == rl::ActionSpace::Label)
        return label_why(suite);
    if (suite.single_domain())
        return table_fast_why(*suite.table(0), config);
    for (u32 d = 0; d < suite.num_domains(); ++d)
    {
        std::string why = table_fast_why(*suite.table(d), config);
        if (why.empty())
            why = detail::multi_unsupported(*suite.table(d), true);
        if (!why.empty())
            return "domain " + std::to_string(d) + " (" + suite.domain_name(d) + "): " + why;
    }
    return {};
}

DeviceEnv::DeviceEnv(ContextPtr ctx, rl::TaskSuitePtr suite, const rl::EnvConfig& config, Path path, cudaStream_t stream)
    : m(std::make_unique<Impl>())
{
    if (!ctx || !suite)
        throw std::invalid_argument("mymyr: DeviceEnv: null context or suite");
    Impl& I = *m;
    I.ctx = std::move(ctx);
    I.suite = std::move(suite);
    I.cfg = config;
    I.home = I.ctx->stream();
    I.s = I.home;  // the setup runs on the context's stream; set_stream(stream) at the end
    I.I = I.suite->size();
    I.B = I.cfg.starts;
    I.D = I.suite->num_domains();
    I.W = I.suite->words();
    I.NN = I.suite->numeric_words();
    I.L = I.suite->label_width();
    I.chance = I.suite->probabilistic();
    const std::string why = fast_unsupported(*I.suite, I.cfg);
    I.label = I.cfg.actions == rl::ActionSpace::Label;
    if (I.label && (path == Path::General || !why.empty()))
        throw std::invalid_argument("mymyr: device env: label actions run on the device's fast path only; " +
                                    (why.empty() ? std::string("path 'general' was chosen")
                                                 : "it cannot run this " + std::string(I.suite->noun()) + ": " + why));
    if (path == Path::Fast && !why.empty())
        throw std::invalid_argument("mymyr: device env: the fast path cannot run this " + std::string(I.suite->noun()) +
                                    ": " + why);
    I.fast = path != Path::General && why.empty();
    I.numeric = I.fast && !I.several() && I.suite->table(0)->numeric();
    if (I.cfg.costs)
        I.step_costs = std::make_unique<const rl::StepCosts>(I.suite);
    DeviceGuard g(I.ctx->device());
    const PassiveWaits constructing;
    if (detail::capturing(I.home))
        throw std::logic_error("mymyr: DeviceEnv: constructed while the context's stream captures a graph");
    // the RNG key and the control words
    I.seed = upload(I.ctx, std::vector<u64>{I.cfg.seed}, I.home);
    if (!I.cfg.instance_thresholds.empty())
        I.thresholds = upload(I.ctx, I.cfg.instance_thresholds, I.home);
    I.weight_scratch = DeviceBuffer(I.ctx, envk::instance_thresholds_scratch(I.choices()), I.home);
    I.ctl = DeviceBuffer(I.ctx, k_ctl_words * sizeof(u32), I.home);
    check(cudaMemsetAsync(I.ctl.data(), 0, k_ctl_words * sizeof(u32), I.home), "cudaMemsetAsync");
    // the initial rows, their successor counts (the host engine's: both paths agree with it) and the goal masks, at the
    // suite's width (an instance's domain table may be narrower: zero words)
    {
        rl::EnvConfig initial = I.cfg;
        initial.costs = false;  // (I.step_costs)
        const rl::HostEnv host(I.suite, initial);
        std::vector<u64> rows(u64{I.I} * (I.W + I.NN), 0), gp(u64{I.I} * I.W, 0), gn(u64{I.I} * I.W, 0), ih(I.I);
        std::vector<u32> inn(I.I), slots(I.I);
        std::vector<u8> ig(I.I);
        for (u32 i = 0; i < I.I; ++i)
        {
            const rl::TaskTable::Instance& in = I.suite->instance(i);
            const u32 w = I.suite->table_of(i).words();
            u64* row = rows.data() + u64{i} * (I.W + I.NN);
            I.suite->initial_row(i, row, I.W, I.NN);
            inn[i] = I.suite->task(i)->numeric_words();
            slots[i] = I.suite->task(i)->atoms().fluent_slots();
            ih[i] = hash::state(row, I.W, row + I.W, inn[i]);  // State::hash of the initial state
            std::copy_n(in.goal_pos.begin(), w, gp.begin() + static_cast<std::ptrdiff_t>(u64{i} * I.W));
            std::copy_n(in.goal_neg.begin(), w, gn.begin() + static_cast<std::ptrdiff_t>(u64{i} * I.W));
            I.init_count.push_back(host.initial_count(i));
            ig[i] = host.initial_goal(i) ? 1 : 0;
        }
        I.init_row = upload(I.ctx, rows, I.s);
        I.init_counts = upload(I.ctx, I.init_count, I.s);
        I.init_goal = upload(I.ctx, ig, I.s);
        I.goal_pos = upload(I.ctx, gp, I.s);
        I.goal_neg = upload(I.ctx, gn, I.s);
        I.inst_fluent_slots = upload(I.ctx, slots, I.s);
        I.init_hash = upload(I.ctx, ih, I.s);
        I.inst_numeric = upload(I.ctx, inn, I.s);
        std::vector<u32> limits;
        if (I.cfg.largest_limit())
            for (u32 i = 0; i < I.I; ++i)
                limits.push_back(I.cfg.limit(i));
        if (!limits.empty())
            I.max_steps = upload(I.ctx, limits, I.s);
        if (I.B)
        {
            // the bank of starts begins with the instances' own problems, as the host's
            const rl::StartBank& bank = *host.bank();
            I.bank_states = upload(I.ctx, bank.states, I.s);
            I.bank_inst = upload(I.ctx, bank.task_ids, I.s);
            I.bank_goal_pos = upload(I.ctx, bank.goal_pos, I.s);
            I.bank_goal_neg = upload(I.ctx, bank.goal_neg, I.s);
            I.bank_length = upload(I.ctx, bank.length, I.s);
            I.bank_counts = upload(I.ctx, bank.counts, I.s);
            I.bank_hash = upload(I.ctx, bank.hashes, I.s);
        }
        wait(I.s, "the environment's upload");  // the pageable sources
    }
    if (I.chance)
        I.setup_outcomes();
    if (!I.fast)
        I.x = std::make_unique<SuiteExpander>(I.ctx, I.suite, I.s);
    else if (I.label)
        I.setup_label();
    else
        I.setup_fast();
    if (I.B && I.fast)
    {
        I.bank_cache = DeviceBuffer(I.ctx, std::max<u64>(u64{I.B} * I.C0, 1) * sizeof(u32), I.s);
        I.bank_view = DeviceBuffer(I.ctx, std::max<u64>(u64{I.B} * I.V, 1) * sizeof(u64), I.s);
        check(cudaMemsetAsync(I.bank_cache.data(), 0, std::max<u64>(u64{I.B} * I.C0, 1) * sizeof(u32), I.s),
              "cudaMemsetAsync");
        I.derive_bank(I.own_bank());
    }
    I.setup_costs();
    set_stream(stream);
}

DeviceEnv::~DeviceEnv()
{
    detail::RelaxedCaptureScope capture_mode;
    if (m && m->ctx)
    {
        try
        {
            DeviceGuard g(m->ctx->device());
            cleanup_wait(m->s);
        }
        catch (...)
        {
        }
    }
}

const ContextPtr& DeviceEnv::context() const noexcept { return m->ctx; }
const rl::TaskSuitePtr& DeviceEnv::suite() const noexcept { return m->suite; }
const rl::EnvConfig& DeviceEnv::config() const noexcept { return m->cfg; }
bool DeviceEnv::fast() const noexcept { return m->fast; }
cudaStream_t DeviceEnv::stream() const noexcept { return m->s; }
void DeviceEnv::set_chunk_rows(u64 rows) noexcept
{
    m->chunk_rows = rows;
    if (m->x)
        m->x->set_chunk_rows(rows);
}
void DeviceEnv::set_launch(BucketLaunch launch) noexcept
{
    m->launch = launch;
    if (m->x)
        m->x->set_launch(launch);
}
u32 DeviceEnv::words() const noexcept { return m->W; }
u32 DeviceEnv::label_width() const noexcept { return m->L; }
u32 DeviceEnv::cache_schemas() const noexcept { return m->fast ? static_cast<u32>(m->C) : 0; }
u64 DeviceEnv::cache_view_words() const noexcept { return m->fast ? m->V : 0; }
u32 DeviceEnv::cache_regions() const noexcept
{
    u32 r = 0;
    for (const Impl::Part& P : m->parts)
        r = std::max(r, P.regions);
    return m->fast ? r : 0;
}
u32 DeviceEnv::initial_count(u32 instance) const { return m->init_count.at(instance); }

void DeviceEnv::set_stream(cudaStream_t s)
{
    Impl& I = *m;
    s = s ? s : I.home;
    const bool move_x = I.x && I.x->stream() != s;
    if (s == I.s && !move_x)
        return;
    DeviceGuard g(I.ctx->device());
    // a capturing stream cannot wait on work outside its graph (the capture was begun after the work it depends on:
    // the calls before, and the upload of the device table, which the constructor waited for)
    const bool cap = detail::capturing(s);
    // the general path's expander moves outside captures only (it waits on its earlier work): the calls a capture can
    // hold (reset) do not expand, and the next call on that stream that expands is not captured and moves it
    if (move_x && !cap)
        I.x->set_stream(s);
    if (s == I.s)
        return;
    if (!cap)
        stream_wait(s, I.s);
    for (DeviceBuffer* b : I.buffers())
        if (b->data())
            b->record_stream(s);
    for (Impl::Part& P : I.parts)
    {
        if (!cap)
            P.dt->acquire(s);
        if (P.multi)
            P.plan.record_stream(s);
    }
    I.s = s;
}

void DeviceEnv::set_seed(u64 seed)
{
    Impl& I = *m;
    DeviceGuard g(I.ctx->device());
    I.cfg.seed = seed;
    check(envk::launch_store(static_cast<u64*>(I.seed.data()), seed, I.s), "launch_store (seed)");
}

void DeviceEnv::set_instance_weights(const void* weights, bool f64, u32* thresholds)
{
    Impl& I = *m;
    if (!weights)
        throw std::invalid_argument("mymyr: env: the instance weights are missing");
    if (!thresholds)
        thresholds = static_cast<u32*>(I.thresholds.data());
    if (!thresholds)
        throw std::invalid_argument("mymyr: env: instance weights need a distribution of the instances to replace");
    DeviceGuard g(I.ctx->device());
    I.begin_call();
    check(envk::launch_instance_thresholds(weights, f64, I.choices(), thresholds, I.weight_scratch.data(),
                                           I.weight_scratch.size(), I.dctl() + k_err, I.s),
          "launch_instance_thresholds");
}

rl::BankView DeviceEnv::bank() const noexcept { return m->own_bank(); }

void DeviceEnv::set_starts(const rl::StartsView& starts, const u8* mask)
{
    if (!m->B)
        throw std::invalid_argument("mymyr: env: set_starts needs an environment with a bank of starts (starts=)");
    write_starts(m->own_bank(), starts, mask);
}

void DeviceEnv::write_starts(const rl::BankOut& bank, const rl::StartsView& starts, const u8* mask)
{
    Impl& I = *m;
    if (!I.B || !bank.entries)
        throw std::invalid_argument("mymyr: env: write_starts needs a bank of starts (starts=)");
    I.check_given_bank(bank);
    rl::check_starts(*I.suite, starts, bank.entries);
    DeviceGuard g(I.ctx->device());
    I.begin_call();
    std::optional<WaitScope> scope;
    if (!I.fast)
    {
        I.no_capture("set_starts");
        scope.emplace("DeviceEnv::set_starts", "the general path reads the successor count");
        I.raise_errors(true);
    }
    envk::WriteStarts w;
    w.entries = I.B;
    w.words = I.W;
    w.row_words = I.W + I.NN;
    w.from_words = starts.words;
    w.states = starts.states;
    w.task_ids = starts.task_ids;
    w.goal_pos = starts.goal_pos;
    w.goal_neg = starts.goal_neg;
    w.length = starts.length;
    w.valid = starts.valid;
    w.mask = mask;
    w.instances = I.I;
    w.fluent_slots = static_cast<const u32*>(I.inst_fluent_slots.data());
    w.numeric_words = I.NN ? static_cast<const u32*>(I.inst_numeric.data()) : nullptr;
    w.bank_states = bank.states;
    w.bank_inst = bank.task_ids;
    w.bank_goal_pos = bank.goal_pos;
    w.bank_goal_neg = bank.goal_neg;
    w.bank_length = bank.length;
    w.bank_hash = bank.hashes;
    w.error = I.dctl() + k_err;
    check(envk::launch_write_starts(w, I.s), "launch_write_starts");
    // what a reset copies, over every entry (an entry that was not written gives what it had)
    I.derive_bank(bank);
}

void DeviceEnv::copy_starts(const rl::StartsOut& out)
{
    Impl& I = *m;
    if (!I.B)
        throw std::invalid_argument("mymyr: env: copy_starts needs an environment with a bank of starts (starts=)");
    if (out.rows != I.B || out.words != I.W || !out.states || !out.task_ids || !out.goal_pos || !out.goal_neg ||
        !out.length)
        throw std::invalid_argument("mymyr: env: copy_starts: arrays that do not fit the bank of " +
                                    std::to_string(I.B) + " starts");
    DeviceGuard g(I.ctx->device());
    I.begin_call();
    const auto copy = [&](void* to, const DeviceBuffer& from, u64 bytes)
    { check(cudaMemcpyAsync(to, from.data(), bytes, cudaMemcpyDeviceToDevice, I.s), "cudaMemcpyAsync"); };
    copy(out.states, I.bank_states, u64{I.B} * (I.W + I.NN) * sizeof(u64));
    copy(out.task_ids, I.bank_inst, u64{I.B} * sizeof(i32));
    copy(out.goal_pos, I.bank_goal_pos, u64{I.B} * I.W * sizeof(u64));
    copy(out.goal_neg, I.bank_goal_neg, u64{I.B} * I.W * sizeof(u64));
    copy(out.length, I.bank_length, u64{I.B} * sizeof(i32));
}

void DeviceEnv::restore(std::span<const rl::RestoreColumn> columns, u64 rows, u64 source_rows, const i64* index,
                        const u8* mask, const i32* task_ids, u32* counts)
{
    Impl& I = *m;
    rl::check_restore(columns, rows, source_rows, index != nullptr);
    const bool ordered = I.multi() && I.fast && !I.label;
    if (rows && ordered && (!task_ids || !counts))
        throw std::invalid_argument("mymyr: device env: restore needs the task ids and the count cache");
    if (rows == 0)
        return;
    DeviceGuard g(I.ctx->device());
    I.begin_call();
    envk::Restore p;
    p.rows = rows;
    p.source_rows = source_rows;
    p.index = index;
    p.mask = mask;
    p.error = I.dctl() + k_err;
    std::array<rl::RestoreColumn, envk::k_restore_columns> narrow;
    u32 n = 0;
    bool checked = !index;  // the narrow columns' launch reports the indices
    const auto launch_narrow = [&]
    {
        check(envk::launch_restore_narrow(narrow.data(), n, p, I.s), "launch_restore_narrow");
        n = 0;
        checked = true;
    };
    for (const rl::RestoreColumn& c : columns)
        if (c.bytes == 1 || c.bytes == 4 || c.bytes == 8)
        {
            narrow[n++] = c;
            if (n == narrow.size())
                launch_narrow();
        }
    if (n || !checked)
        launch_narrow();
    for (const rl::RestoreColumn& c : columns)
    {
        if (c.bytes == 0 || c.bytes == 1 || c.bytes == 4 || c.bytes == 8)
            continue;
        if (index || mask)
            check(envk::launch_restore_wide(c, p, I.s), "launch_restore_wide");
        else
            check(cudaMemcpyAsync(c.dst, c.src, rows * c.bytes, cudaMemcpyDeviceToDevice, I.s), "cudaMemcpyAsync");
    }
    if (index || mask)
        I.order_rows(task_ids, rows, counts);
}

std::string DeviceEnv::capture_unsupported() const
{
    if (!m->fast)
        return "the general path synchronizes on the successor count (DeviceExpander): " +
               (fast_unsupported(*m->suite, m->cfg).empty() ? std::string("path 'general' was chosen")
                                                            : fast_unsupported(*m->suite, m->cfg));
    return {};
}

void DeviceEnv::reserve(u64 rows)
{
    Impl& I = *m;
    DeviceGuard g(I.ctx->device());
    I.begin_call();
    rows = std::max<u64>(rows, I.B);  // set_starts' calls run over the bank's rows
    (void)I.grow<u8>(I.status, rows);
    (void)I.grow_restarts(rows);
    if (I.cfg.costs && !I.label)
        (void)I.move_labels({}, rows);
    if (I.chance && I.label)
        (void)I.grow<i32>(I.oc_applied, rows);
    if (I.numeric)
    {
        (void)I.grow<u64>(I.num_rows, rows * I.RD);
        (void)I.grow<u8>(I.goal_flag, rows);
        (void)I.ids_of(nullptr, rows);
        if (I.num_dynamic.size())
            (void)I.grow<f32>(I.move_cost, rows);
    }
    if (I.label)
    {
        (void)I.grow<u64>(I.label_views, std::max<u64>(1, rows * I.masks->view_words()));
        return;
    }
    if (I.fast)
    {
        (void)I.grow<u32>(I.pick_schema, rows);
        (void)I.grow<u32>(I.pick_rank, rows);
        if (I.multi())
            (void)I.grow<u8>(I.order_temp, lifted::order_temp_bytes(rows));
        if (I.several())
            (void)I.grow<u32>(I.part_ids, u64{I.D} * rows);
        if (I.ax)
        {
            (void)I.grow<u64>(I.ax_der, rows * I.DW);
            if (!I.mask_goals)
                (void)I.grow<u64>(I.ax_views, rows * I.V);
        }
        return;
    }
    (void)I.grow<i64>(I.pick_row, rows);
    (void)I.grow<u8>(I.goal_flag, rows);
    (void)I.grow<i32>(I.f_offsets, rows + 1);
    (void)I.grow<i32>(I.f_offsets2, rows + 1);
}

void DeviceEnv::goal(const rl::EnvBatch& batch, u8* goal)
{
    if (batch.rows && !goal)
        throw std::invalid_argument("mymyr: env: goal query needs an output array");
    Impl& impl = *m;
    rl::check_env(*impl.suite, batch, nullptr);
    if (batch.words != impl.W)
        throw std::invalid_argument("mymyr: device env: goal query width differs from the environment");
    DeviceGuard guard(impl.ctx->device());
    impl.begin_call();
    impl.goals(batch, goal);
}

void DeviceEnv::random_actions(const u64* draws, const i32* count, u64 rows, u64 first_env, u32 max_actions, i64* out)
{
    Impl& I = *m;
    if (I.label)
        throw std::invalid_argument("mymyr: env: label mode has no random policy");
    DeviceGuard g(I.ctx->device());
    check(envk::launch_random_actions(draws, count, rows, I.cfg.seed, I.dseed(), first_env, max_actions, out, I.s),
          "launch_random_actions");
}

void DeviceEnv::reset(rl::EnvBatch& b, const u8* mask, i32* count, bool keep_goals, bool sample)
{
    Impl& I = *m;
    I.check_batch_of_episodes(b, nullptr);
    if (sample && !I.thresholds_of(b))
        throw std::invalid_argument("mymyr: env: a sampling reset needs a distribution of the instances");
    if (sample && b.rows && !b.reset_counts)
        throw std::invalid_argument("mymyr: env: a sampling reset needs the reset counters");
    DeviceGuard g(I.ctx->device());
    I.begin_call();
    envk::Reset r;
    r.rows = b.rows;
    r.words = I.W;
    r.row_words = I.W + I.NN;
    r.states = b.states;
    r.steps = b.steps;
    r.episode_return = b.episode_return;
    r.episode_cost = b.episode_cost;
    r.episode_over = b.episode_over;
    r.mask = mask;
    r.count = count;
    r.in = I.instances(b.task_ids, b.bank, b.start_ids, b.start_length);
    if (I.fast)
    {
        r.cache_counts = b.counts;
        r.count_stride = I.C;
        r.views = I.V ? b.views : nullptr;
    }
    r.goal_pos = b.goal_pos;
    r.goal_neg = b.goal_neg;
    r.keep_goals = keep_goals ? 1 : 0;
    r.at_goal = b.at_goal;
    r.error = I.dctl() + k_err;
    r.visited = Impl::visited_of(b);
    r.sampling = I.sampling_of(b);
    r.sample = sample ? 1 : 0;
    check(envk::launch_reset(r, I.s), "launch_reset");
    I.order_rows(b.task_ids, b.rows, b.counts);
}

void DeviceEnv::refresh(rl::EnvBatch& b, i32* count)
{
    Impl& I = *m;
    I.check_batch(b, nullptr);
    DeviceGuard g(I.ctx->device());
    I.begin_call();
    if (I.label)
    {
        I.label_counts(b.states, b.rows, b.task_ids, nullptr, b.counts);
        if (count)
            check(envk::launch_row_counts(b.counts, 1, I.C, nullptr, b.rows, count, I.s), "launch_row_counts");
        I.goals(b, b.at_goal);
        return;
    }
    if (I.fast)
    {
        I.order_rows(b.task_ids, b.rows, b.counts);
        const auto* ids = reinterpret_cast<const u32*>(b.task_ids);
        if (!I.several())
            I.views_and_counts(b.states, b.rows, b.views, b.counts, I.C, ids, nullptr, 0, true, false);
        else if (b.rows)
        {
            // a row may have changed its domain: the columns another domain's layout used are cleared first (a domain
            // writes the counts of its own schemas only)
            check(cudaMemset2DAsync(b.counts, I.C * sizeof(u32), 0, I.C0 * sizeof(u32), b.rows, I.s), "cudaMemset2DAsync");
            I.views_and_counts(b.states, b.rows, b.views, b.counts, I.C, ids, I.domain_ids(b.task_ids, b.rows), b.rows,
                               true, false);
        }
        if (count)
            check(envk::launch_row_counts(b.counts, I.S, I.C, nullptr, b.rows, count, I.s), "launch_row_counts");
        I.goals(b, b.at_goal, I.der());
        return;
    }
    I.no_capture("refresh");
    const WaitScope scope("DeviceEnv::refresh", "the general path reads the successor count");
    I.raise_errors(true);  // the general path synchronizes: task ids an earlier call flagged
    if (count)
        I.general_counts(b.states, b.task_ids, b.rows, count);
    I.goals(b, b.at_goal);
}

void DeviceEnv::step(rl::EnvBatch& b, const rl::StepOutputs& out, rl::Actions action, const i32* next_task_ids)
{
    Impl& I = *m;
    if (I.label)
        throw std::invalid_argument("mymyr: env: label mode requires explicit labels; the random policy is unavailable");
    I.check_batch_of_episodes(b, &out);
    if (action.v64 && action.v32)
        throw std::invalid_argument("mymyr: env: actions given as int64 and as int32");
    if (!action.given() && b.rows && !b.draws)
        throw std::invalid_argument("mymyr: env: the random policy needs the draw counters");
    if (I.chance && b.rows && !b.draws)
        throw std::invalid_argument("mymyr: env: the steps of a probabilistic task draw outcomes: they need the draw "
                                    "counters");
    rl::check_records(I.cfg, b, out);
    const u64 N = b.rows;
    if (N == 0)
        return;
    DeviceGuard g(I.ctx->device());
    I.begin_call();
    std::optional<WaitScope> scope;
    if (!I.fast)
    {
        I.no_capture("step");
        scope.emplace("DeviceEnv::step", "the general path reads the successor count");
    }
    const cudaStream_t s = I.s;
    u32* ctl = I.dctl();
    auto* status = I.grow<u8>(I.status, N);
    envk::Select sel;
    sel.rows = N;
    sel.action = action.v64;
    sel.action32 = action.v32;
    sel.draws = b.draws;
    sel.seed = I.cfg.seed;
    sel.seed_dev = I.dseed();
    sel.first_env = b.first_env;
    sel.seeds = b.seeds;
    sel.env_ids = b.env_ids;
    sel.status = status;
    sel.goal = b.at_goal;  // the absorbing rows: kept by reset, refresh and the steps (no goal test of the states)
    envk::Finish f = I.finish_of(b, out, status, next_task_ids);
    const Impl::MoveLabels labels = I.move_labels(out, N);
    Impl::price(f, labels);
    if (I.fast)
    {
        // 1. choose: (schema, rank) from the cached counts (and, over several instances, check the launch order)
        sel.counts = b.counts;
        sel.num_schemas = I.S;
        sel.count_stride = I.C;
        sel.pick_schema = I.grow<u32>(I.pick_schema, N);
        sel.pick_rank = I.grow<u32>(I.pick_rank, N);
        if (I.multi())
        {
            sel.order_col = static_cast<u32>(I.C0);
            sel.order_bad = ctl + k_order_bad;
            if (I.ranged())
            {
                const lifted::OrderKeys keys = I.order_keys();
                sel.inst = reinterpret_cast<const u32*>(b.task_ids);
                sel.key = keys.key;
                sel.instances = I.I;
                sel.keys = keys.count;
                sel.starts = static_cast<u32*>(I.starts.data());
            }
        }
        check(envk::launch_select(sel, s), "launch_select");
        // probabilistic: the outcome of the chosen action, whose schema the pick runs (the rank stays)
        if (I.chance)
            check(envk::launch_outcome_picks(I.outcomes_of(b.task_ids), I.draws_of(b, true), sel.pick_schema,
                                             out.schema, out.drawn, s),
                  "launch_outcome_picks");
        else if (out.drawn)
            check(envk::launch_drawn(status, out.drawn, N, s), "launch_drawn");
        if (I.numeric)
        {
            // 2. the picked successors over the rows (in the device's format and in the batch), with their labels and
            //    the costs that depend on the state; 3. the reached states' views, counts and goal flags
            const u32* ids = I.ids_of(b.task_ids, N);
            u64* rows = I.device_rows(b.states, N, ids);
            if (I.ax)
                I.load_derived(b.views, N);
            f32* cost = I.num_dynamic.size() ? I.grow<f32>(I.move_cost, N) : nullptr;
            I.numeric_picks(b, rows, ids, sel, labels, cost);
            I.numeric_views_and_counts(rows, N, b.views, b.counts, I.C, ids);
            if (!b.goal_pos)
                f.goal_flag = I.numeric_goals(rows, N, ids, I.der());
            f.move_cost = cost;
            f.counts = b.counts;
            f.num_schemas = I.S;
            f.count_stride = I.C;
            f.cache_counts = b.counts;
            f.views = b.views;
            f.derived = I.der();
            f.derived_words = I.dw();
            check(envk::launch_finish(rl::dev::TaskView{}, f, s), "launch_finish");
            return;
        }
        // 2. the picked successors over the parents, with their labels. (Sorting the parents by schema first, so that
        //    a warp's lanes run one matcher, was tried: it cost more on some domains and gained little elsewhere; not
        //    kept.)
        lifted::Picks pk{sel.pick_schema, sel.pick_rank, nullptr, ctl + k_err, {}};
        lifted::Labels lab;
        lab.binding = reinterpret_cast<u32*>(labels.binding);
        lab.schema = reinterpret_cast<u32*>(labels.schema);
        lab.capacity = N;
        lab.label_width = labels.width;
        lifted::SuccessorRows rows;
        rows.words = b.states;
        rows.out_words = I.W;
        rows.words_needed = ctl + k_words_needed;
        // axioms: the picks' matchers read the parents' derived words (the cache's)
        if (I.ax)
            I.load_derived(b.views, N);
        if (!I.multi())
        {
            I.single_picks(b, pk, lab, rows);
            // 3. the reached states' views and counts (the cache of the next step)
            I.views_and_counts(b.states, N, b.views, b.counts, I.C, reinterpret_cast<const u32*>(b.task_ids), nullptr,
                               0, true, false);
        }
        else if (!I.several())
        {
            // 2 and 3 over several instances: in range launches (the select's key starts)
            const auto* ids = reinterpret_cast<const u32*>(b.task_ids);
            I.part_picks(I.parts[0], s, b, ids, pk, lab, rows);
            I.views_and_counts(b.states, N, b.views, b.counts, I.C, ids, nullptr, 0, true, true);
        }
        else
        {
            // over several domains: each domain's picks on its own stream (its rows are disjoint from the others'), then
            // the views of every row in one launch and each domain's counts on its stream
            const u32* ids = I.domain_ids(b.task_ids, N);
            I.lanes.fork(s, I.D);
            for (u32 d = 0; d < I.D; ++d)
                I.part_picks(I.parts[d], I.lanes.lane(s, d), b, ids + d * N, pk, lab, rows);
            I.lanes.join(s, I.D);
            I.views_and_counts(b.states, N, b.views, b.counts, I.C, reinterpret_cast<const u32*>(b.task_ids), ids, N,
                               true, true);
        }
        // 4. finish: goal test on the device; autoresets copy their instance's initial cache
        f.counts = b.counts;
        f.num_schemas = I.S;
        f.count_stride = I.C;
        f.cache_counts = b.counts;
        f.views = b.views;
        f.derived = I.der();  // the reached states' (the closure of step 3)
        f.derived_words = I.dw();
        if (I.multi())
            f.order_bad = ctl + k_order_bad;
        check(envk::launch_finish(I.several() ? rl::dev::TaskView{} : I.parts[0].dt->view(0), f, s), "launch_finish");
        // autoresets into other instances regroup the rows
        if (I.moves_instances(b, next_task_ids))
            I.order_rows(b.task_ids, N, b.counts);
        return;
    }
    // general path (it synchronizes: task ids an earlier call flagged are raised first): 1. the flat expansion of the
    // current states (canonical order, goal flags)
    I.raise_errors(true);
    auto* off = I.grow<i32>(I.f_offsets, N + 1);
    const rl::Expansion e = I.expand(b.states, b.task_ids, N, true, off);
    // 2. choose and move
    if (I.chance)
    {
        // an action among the row's actions, then the row of its drawn outcome
        auto* counts = I.grow<u32>(I.oc_counts, N);
        const envk::Outcomes o = I.outcomes_of(b.task_ids);
        check(envk::launch_action_counts(o, off, e.schema, N, counts, s), "launch_action_counts");
        sel.counts = counts;
        sel.num_schemas = 1;
        sel.count_stride = 1;
        sel.pick_schema = I.grow<u32>(I.pick_schema, N);
        sel.pick_rank = I.grow<u32>(I.pick_rank, N);
        check(envk::launch_select(sel, s), "launch_select");
        sel.pick_row = I.grow<i64>(I.pick_row, N);
        check(envk::launch_outcome_rows(o, I.draws_of(b, true), off, e.schema, status, sel.pick_rank, sel.pick_row,
                                        out.schema, out.drawn, s),
              "launch_outcome_rows");
    }
    else
    {
        sel.offsets = off;
        sel.pick_row = I.grow<i64>(I.pick_row, N);
        check(envk::launch_select(sel, s), "launch_select");
        if (out.drawn)
            check(envk::launch_drawn(status, out.drawn, N, s), "launch_drawn");
    }
    auto* goal = I.grow<u8>(I.goal_flag, N);
    envk::Move mv;
    mv.rows = N;
    mv.row_words = I.W + I.NN;
    mv.states = b.states;
    mv.pick_row = sel.pick_row;
    mv.succ = e.succ;
    mv.succ_goal = e.goal;
    mv.succ_schema = e.schema;
    mv.succ_binding = e.binding;
    mv.flat_width = I.L;
    mv.goal_flag = goal;
    mv.schema = labels.schema;
    mv.binding = labels.binding;
    mv.label_width = labels.width;
    auto move = [&] { check(envk::launch_move(mv, s), "launch_move"); };
    if (I.step_costs && I.step_costs->needs_state())
        f.move_cost = I.host_costs(b, status, labels, move);
    else
        move();
    // 3. the successor counts of the reached states (probabilistic: under actions, which only `count` tells apart)
    if (I.chance && out.count)
    {
        f.counts = I.action_counts(b.states, b.task_ids, N);
        f.num_schemas = 1;
        f.count_stride = 1;
    }
    else
    {
        auto* off2 = I.grow<i32>(I.f_offsets2, N + 1);
        (void)I.expand(b.states, b.task_ids, N, false, off2);
        f.offsets = off2;
    }
    // 4. finish with the given goal flags
    f.goal_flag = goal;
    check(envk::launch_finish(rl::dev::TaskView{}, f, s), "launch_finish");
}

void DeviceEnv::step(rl::EnvBatch& b, const rl::StepOutputs& out, rl::Labels labels, const i32* next_task_ids)
{
    Impl& I = *m;
    if (!I.label)
        throw std::invalid_argument("mymyr: env: explicit labels require actions=Label");
    I.check_batch_of_episodes(b, &out);
    if (b.rows && (!labels.schema || (I.suite->label_width() && !labels.binding)))
        throw std::invalid_argument("mymyr: env: label mode needs schema and binding arrays");
    if (labels.stride < I.suite->label_width())
        throw std::invalid_argument("mymyr: env: label binding stride is below the suite's largest schema arity");
    if (I.chance && b.rows && !b.draws)
        throw std::invalid_argument("mymyr: env: the steps of a probabilistic task draw outcomes: they need the draw "
                                    "counters");
    rl::check_records(I.cfg, b, out);
    const u64 N = b.rows;
    if (N == 0)
        return;
    DeviceGuard g(I.ctx->device());
    I.begin_call();
    const cudaStream_t s = I.s;
    u32* ctl = I.dctl();
    auto* status = I.grow<u8>(I.status, N);
    // 1. choose and move: the label of each row that is not at a goal and has applicable actions, if applicable
    envk::LabelStep ls;
    ls.rows = N;
    ls.words = I.W;
    ls.states = b.states;
    ls.inst = b.task_ids;
    ls.views = I.masks->device_views();
    ls.instances = I.I;
    ls.at_goal = b.at_goal;
    ls.any = b.counts;
    ls.any_stride = I.C;
    ls.schema = labels.schema;
    ls.binding = labels.binding;
    ls.binding_stride = labels.stride;
    ls.draws = b.draws;
    ls.status = status;
    ls.out_schema = out.schema;
    ls.out_binding = out.binding;
    ls.out_width = out.binding ? out.label_width : 0;
    ls.label_width = I.suite->label_width();
    ls.error = ctl + k_words_needed;
    // probabilistic: the label is an action's; the row takes the drawn outcome's schema
    const i32* applied = labels.schema;
    if (I.chance)
    {
        auto* x = I.grow<i32>(I.oc_applied, N);
        check(envk::launch_label_outcomes(I.outcomes_of(b.task_ids), I.draws_of(b, false), labels.schema, x,
                                          out.drawn, s),
              "launch_label_outcomes");
        applied = ls.schema = x;
        ls.out_schema = nullptr;
    }
    f32* cost = nullptr;
    if (I.numeric)
        cost = I.numeric_label_moves(b, ls);
    else
        check(envk::launch_label_step(ls, s), "launch_label_step");
    if (I.chance)
        check(envk::launch_label_actions(status, labels.schema, out.schema, out.drawn, N, s), "launch_label_actions");
    else if (out.drawn)
        check(envk::launch_drawn(status, out.drawn, N, s), "launch_drawn");
    // 2. the reached states' 0/1 counts (the rows that moved)
    I.label_counts(b.states, N, b.task_ids, status, b.counts);
    // 3. finish: goal test of the goal words; autoresets copy their instance's initial count
    envk::Finish f = I.finish_of(b, out, status, next_task_ids);
    f.move_schema = applied;  // (a row that moved took the given label; probabilistic: its outcome's schema)
    f.move_binding = labels.binding;
    f.move_width = labels.binding ? labels.stride : 0;
    f.move_cost = cost;
    if (I.numeric && !b.goal_pos)  // goals with numeric conditions
    {
        const u32* ids = I.ids_of(b.task_ids, N);
        f.goal_flag = I.numeric_goals(I.device_rows(b.states, N, ids), N, ids, nullptr);
    }
    f.counts = b.counts;
    f.num_schemas = 1;
    f.count_stride = I.C;
    f.cache_counts = b.counts;
    check(envk::launch_finish(rl::dev::TaskView{}, f, s), "launch_finish");
}

void DeviceEnv::clear_visited(rl::EnvBatch& b, const u8* mask)
{
    Impl& I = *m;
    rl::check_env(*I.suite, b, nullptr);
    if (b.words != I.W)
        throw std::invalid_argument("mymyr: device env: state rows of " + std::to_string(b.words) + " words; the device "
                                    "env takes exactly " + std::to_string(I.W));
    if (!b.visited_capacity || !b.rows)
        return;
    DeviceGuard g(I.ctx->device());
    I.begin_call();
    envk::ClearVisited c;
    c.rows = b.rows;
    c.words = I.W;
    c.row_words = I.W + I.NN;
    c.states = b.states;
    c.mask = mask;
    c.inst = b.task_ids;
    c.instances = I.I;
    c.numeric_words = I.NN ? static_cast<const u32*>(I.inst_numeric.data()) : nullptr;
    c.visited = Impl::visited_of(b);
    c.error = I.dctl() + k_err;
    check(envk::launch_clear_visited(c, I.s), "launch_clear_visited");
}

void DeviceEnv::check_errors()
{
    Impl& I = *m;
    DeviceGuard g(I.ctx->device());
    I.begin_call();
    I.no_capture("check_errors");
    const WaitScope scope("DeviceEnv::check_errors");
    I.raise_errors(false);
}
}  // namespace mymyr::cuda

namespace mymyr::cuda::envk
{
u64 instance_thresholds_scratch(u32 n) { return detail::bytes_of(detail::query_instance_thresholds_scratch(n)); }
}  // namespace mymyr::cuda::envk
