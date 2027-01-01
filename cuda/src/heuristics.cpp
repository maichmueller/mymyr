// Batched grounded heuristics on the device (include/mymyr/cuda/heuristics.hpp): the upload of the relaxed grounding,
// the launch configuration, the CPU fallback for states outside the grounding, and the CPU reference of the device's
// h_FF and set-additive tie-breaking.

#include "capture_scope.hpp"
#include "heuristic_shape.hpp"
#include "heuristic_tables.hpp"
#include "mymyr/cuda/heuristics.hpp"
#include "mymyr/cuda/waits.hpp"


#include "mymyr/core/bitset.hpp"
#include "mymyr/cuda/heuristics_kernels.hpp"
#include "mymyr/heuristics/action_costs.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <utility>

namespace mymyr::cuda
{
namespace
{
constexpr u32 k_inf = hk::k_inf;
constexpr u32 k_none = hk::k_none;

u32 kind_code(heuristics::Kind k)
{
    switch (k)
    {
        case heuristics::Kind::Max: return hk::k_max;
        case heuristics::Kind::Add: return hk::k_add;
        case heuristics::Kind::FF: return hk::k_ff;
        case heuristics::Kind::SetAdditive: return hk::k_set_additive;
        case heuristics::Kind::H2: return hk::k_h2;
        case heuristics::Kind::LmCut: return hk::k_lm_cut;
        default: return ~u32{0};
    }
}


}  // namespace

const char* to_string(HeuristicVariant v) noexcept
{
    switch (v)
    {
        case HeuristicVariant::Auto: return "auto";
        case HeuristicVariant::Sweep: return "sweep";
        case HeuristicVariant::Frontier: return "frontier";
    }
    return "?";
}

std::string DeviceHeuristic::unsupported(const Task& task, const DeviceHeuristicOptions& o)
{
    if (kind_code(o.kind) == ~u32{0})
        return std::string("the heuristic '") + heuristics::to_string(o.kind) +
               "' (the device evaluates max, add, ff, h2, set_additive and lmcut)";
    (void) task;
    return {};
}

struct DeviceHeuristic::Impl
{
    ContextPtr ctx;
    TaskPtr task;
    DeviceHeuristicOptions o;
    std::shared_ptr<const heuristics::RelaxedTask> R;
    DeviceHeuristicStats st;
    hk::Relaxed view{};
    hk::LmCut lm_cut{};  // LM-cut's operators (view holds only the counts and the atom slots then)
    hk::Launch launch{};
    DeviceBuffer words32, bytes8;  // the grounding's arrays (heuristic_tables.hpp)
    DeviceBuffer slot_tables;  // slot_pos then slot_neg
    u32 slots = 0;
    std::vector<u32> h_slot_pos, h_slot_neg;
    DeviceBuffer scratch;       // global mode
    DeviceBuffer out_u32, status, counters, rows_buf;
    u64 out_cap = 0, status_cap = 0, rows_cap = 0;
    PinnedBuffer pinned{64};
    f64 scale = 1;  // the integer values are in units of 1 / scale
    std::unique_ptr<heuristics::Heuristic> cpu;  // fallback for states outside the grounding

    heuristics::Heuristic& cpu_heuristic()
    {
        if (!cpu)
        {
            heuristics::Options ho;
            ho.kind = o.kind;
            ho.costs = o.costs;
            ho.evaluation = heuristics::Evaluation::Auto;
            ho.budget = o.budget;
            ho.relaxed = R;
            cpu = heuristics::make_heuristic(*task, ho);
        }
        return *cpu;
    }

    void upload(cudaStream_t s);
    void refresh_slots(cudaStream_t s);
    void configure();
    void configure_lm_cut();
    /// The launch of the kind's kernels over `rows`.
    [[nodiscard]] cudaError_t evaluate_rows(hk::Rows rows, hk::Out out, cudaStream_t s) const;
    void run(const u64* rows, u64 stride, u32 words, u64 n, u32* out, cudaStream_t s, u32* plans = nullptr);
    [[nodiscard]] u32 plan_words() const noexcept
    {
        return o.kind == heuristics::Kind::FF || o.kind == heuristics::Kind::SetAdditive ? (view.GA + 31) / 32 : 0;
    }
};

DeviceHeuristic::DeviceHeuristic(ContextPtr ctx, TaskPtr task, const DeviceHeuristicOptions& options) : m(std::make_unique<Impl>())
{
    if (task)
        task->require_deterministic("heuristics");
    if (!ctx || !task)
        throw std::invalid_argument("mymyr: DeviceHeuristic: null context or task");
    m->ctx = std::move(ctx);
    m->task = std::move(task);
    m->o = options;
    m->o.costs = heuristics::resolve_costs(*m->task, options.costs);
    if (const std::string why = unsupported(*m->task, m->o); !why.empty())
        throw std::invalid_argument("mymyr: the CUDA backend cannot evaluate this heuristic: " + why);
    DeviceGuard guard(m->ctx->device());
    const auto t0 = std::chrono::steady_clock::now();
    m->R = m->o.relaxed;
    if (!m->R)
    {
        heuristics::GroundingStats gs;
        m->R = heuristics::RelaxedTask::build(*m->task, m->o.budget, &gs);
        if (!m->R)
            throw std::invalid_argument("mymyr: the CUDA backend cannot evaluate this heuristic: the relaxed grounding "
                                        "exceeds the budget (" +
                                        gs.reason + "); use the CPU heuristic (lifted evaluation)");
    }
    else if (&m->R->task() != m->task.get())
        throw std::invalid_argument("mymyr: DeviceHeuristic: the grounding belongs to another task");
    m->st.grounding_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (m->o.costs == heuristics::Costs::Real && !m->R->real_costs_available())
        throw std::invalid_argument("mymyr: the CUDA backend cannot evaluate this heuristic: real costs need defined, "
                                    "non-negative action costs below 2^31 units of the cost scale "
                                    "(heuristics::ActionCosts::relaxed_cost)");
    m->scale = m->o.costs == heuristics::Costs::Real ? m->R->cost_scale() : 1;
    if (m->o.kind == heuristics::Kind::H2 && m->R->num_props() > k_h2_max_props)
        throw std::invalid_argument("mymyr: CUDA h2 grounding has " + std::to_string(m->R->num_props()) +
                                    " propositions; limit is " + std::to_string(k_h2_max_props));
    const PassiveWaits constructing;
    const cudaStream_t s = m->ctx->stream();
    m->upload(s);
    m->configure();
    wait(s, "the heuristic's upload");
}

DeviceHeuristic::~DeviceHeuristic()
{
    detail::RelaxedCaptureScope capture_mode;
    const PassiveWaits destroying;
    if (m && m->ctx)
    {
        try
        {
            DeviceGuard g(m->ctx->device());
            m->ctx->synchronize();
        }
        catch (...)
        {
        }
    }
}

heuristics::Kind DeviceHeuristic::kind() const noexcept { return m->o.kind; }
f64 DeviceHeuristic::cost_scale() const noexcept { return m->scale; }
const heuristics::RelaxedTask& DeviceHeuristic::relaxed() const noexcept { return *m->R; }
const std::shared_ptr<const heuristics::RelaxedTask>& DeviceHeuristic::grounding() const noexcept { return m->R; }
const DeviceHeuristicStats& DeviceHeuristic::stats() const noexcept { return m->st; }
const ContextPtr& DeviceHeuristic::context() const noexcept { return m->ctx; }
const TaskPtr& DeviceHeuristic::task() const noexcept { return m->task; }

void DeviceHeuristic::Impl::upload(cudaStream_t s)
{
    const heuristics::RelaxedTask& X = *R;
    std::vector<u32> host32;
    std::vector<u8> host8;
    if (o.kind == heuristics::Kind::LmCut)
    {
        const hk::PackedLmCut t = hk::pack_lm_cut(X, o.costs == heuristics::Costs::Real, host32);
        words32 = DeviceBuffer(ctx, std::max<u64>(host32.size() * sizeof(u32), 16), s);
        enqueue_upload(words32.data(), host32.data(), host32.size() * sizeof(u32), s);
        lm_cut = t.view(static_cast<const u32*>(words32.data()));
        view = {};
        view.P = t.P;
        view.O = t.O;
        view.GA = t.GA;
        st.propositions = t.P;
        st.operators = t.O;
        st.ground_actions = t.GA;
        refresh_slots(s);
        wait(s, "the heuristic's upload");  // the host vector goes
        return;
    }
    const hk::PackedRelaxed t =
        hk::pack_relaxed(X, o.costs == heuristics::Costs::Real, o.kind == heuristics::Kind::H2, host32, host8);
    words32 = DeviceBuffer(ctx, std::max<u64>(host32.size() * sizeof(u32), 16), s);
    bytes8 = DeviceBuffer(ctx, std::max<u64>(host8.size(), 16), s);
    enqueue_upload(words32.data(), host32.data(), host32.size() * sizeof(u32), s);
    enqueue_upload(bytes8.data(), host8.data(), host8.size(), s);
    view = t.view(static_cast<const u32*>(words32.data()), static_cast<const u8*>(bytes8.data()));
    st.propositions = view.P;
    st.operators = view.O;
    st.ground_actions = view.GA;
    refresh_slots(s);
    wait(s, "the heuristic's upload");  // the host vectors go
}

void DeviceHeuristic::Impl::refresh_slots(cudaStream_t s)
{
    const AtomIndex& A = task->atoms();
    const u32 n = A.fluent_slots();
    if (n <= slots && slot_tables.data())
        return;
    for (u32 slot = static_cast<u32>(h_slot_pos.size()); slot < n; ++slot)
    {
        const auto [pp, np] = R->fluent_props(A.canonical(AtomKind::Fluent, slot));
        h_slot_pos.push_back(pp);
        h_slot_neg.push_back(np);
    }
    const HostWait wait("the upload of atom slots assigned since the last call");  // (the host copies are pageable)
    DeviceBuffer t(ctx, std::max<u64>(u64{2} * n * sizeof(u32), 16), s);
    wait.copy(t.data(), h_slot_pos.data(), u64{n} * sizeof(u32), cudaMemcpyHostToDevice, s);
    wait.copy(static_cast<u32*>(t.data()) + n, h_slot_neg.data(), u64{n} * sizeof(u32), cudaMemcpyHostToDevice, s);
    slot_tables = std::move(t);  // the old tables are freed after the work enqueued on s
    slots = n;
    view.slot_pos = static_cast<const u32*>(slot_tables.data());
    view.slot_neg = view.slot_pos + n;
    view.slots = n;
    lm_cut.slot_pos = view.slot_pos;
    lm_cut.slot_neg = view.slot_neg;
    lm_cut.slots = n;
    wait.stream(s);
}

void DeviceHeuristic::Impl::configure_lm_cut()
{
    launch.kind = hk::k_lm_cut;
    launch.warp = 1;
    launch.shared = 0;
    st.variant = HeuristicVariant::Sweep;
    const u64 lane = hk::lm_cut_words(view.P, view.O, view.GA) * sizeof(u32);
    if (lane > o.max_scratch_bytes)
        throw std::invalid_argument("mymyr: CUDA LM-cut needs " + std::to_string(lane) +
                                    " scratch bytes per state; limit is " + std::to_string(o.max_scratch_bytes) +
                                    " bytes (max_scratch_bytes)");
    launch.threads = o.threads ? o.threads : 128;
    if (launch.threads % 32 != 0 || launch.threads > 1024)
        throw std::invalid_argument("mymyr: DeviceHeuristic: threads must be a multiple of 32, at most 1024");
    if (lane * launch.threads > o.max_scratch_bytes)
        launch.threads = lane * 32 <= o.max_scratch_bytes ? 32 : static_cast<u32>(o.max_scratch_bytes / lane);
    const u32 lanes = std::min<u32>(launch.threads, 32), groups = std::max<u32>(launch.threads / 32, 1);
    launch.group_bytes = lane * lanes;  // interleaved words: no padding between or after the lanes
    int sms = 0;
    check(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, ctx->device()), "cudaDeviceGetAttribute");
    int per_sm = 0;
    check(hk::occupancy_lm_cut(launch, &per_sm), "hk::occupancy_lm_cut");
    if (per_sm <= 0)
        throw std::runtime_error("mymyr: DeviceHeuristic: no resident block for the launch configuration");
    u64 blocks = u64{static_cast<u32>(per_sm)} * static_cast<u32>(sms);
    blocks = std::min<u64>(blocks, std::max<u64>(1, o.max_scratch_bytes / (launch.group_bytes * groups)));
    if (o.max_blocks)
        blocks = std::min<u64>(blocks, o.max_blocks);
    launch.blocks = static_cast<u32>(std::max<u64>(blocks, 1));
    const u64 bytes = launch.group_bytes * groups * launch.blocks;
    scratch = DeviceBuffer(ctx, bytes, ctx->stream());
    launch.scratch = scratch.data();
    st.threads = launch.threads;
    st.blocks = launch.blocks;
    st.warp_groups = true;
    st.shared = false;
    st.group_bytes = launch.group_bytes;
}

cudaError_t DeviceHeuristic::Impl::evaluate_rows(hk::Rows rows, hk::Out out, cudaStream_t s) const
{
    if (launch.kind == hk::k_lm_cut)
        return hk::launch_lm_cut(lm_cut, rows, launch, out, s);
    hk::Relaxed r = view;
    r.plan_actions = out.plans ? 1 : 0;
    return hk::launch_evaluate(r, rows, launch, out, s);
}

void DeviceHeuristic::Impl::configure()
{
    if (o.kind == heuristics::Kind::LmCut)
        return configure_lm_cut();
    const u32 P = view.P, O = view.O;
    launch.kind = kind_code(o.kind);
    const bool h2 = launch.kind == hk::k_h2;
    const hk::Shape shape = hk::shape_of(P, O, view.GA, view.uniform_cost != 0, launch.kind, o.variant, o.warp_groups);
    st.variant = shape.variant;
    launch.variant = shape.variant == HeuristicVariant::Frontier ? hk::k_frontier : hk::k_sweep;
    launch.group_bytes = shape.group_bytes;
    const bool warp = shape.warp;
    launch.warp = warp ? 1 : 0;
    launch.threads = o.threads ? o.threads : shape.threads;
    if (launch.threads % 32 != 0 || launch.threads > 1024)
        throw std::invalid_argument("mymyr: DeviceHeuristic: threads must be a multiple of 32, at most 1024");
    const u64 groups_per_block = warp ? launch.threads / 32 : 1;
    const u64 shared_limit = o.shared_bytes ? o.shared_bytes : hk::k_shared_bytes;
    if (h2 && launch.group_bytes > o.max_scratch_bytes)
        throw std::invalid_argument("mymyr: CUDA h2 grounding has " + std::to_string(P) + " propositions and needs " +
                                    std::to_string(launch.group_bytes) + " scratch bytes per state; limit is " +
                                    std::to_string(o.max_scratch_bytes) + " bytes (max_scratch_bytes)");
    launch.shared = !h2 && !o.force_global && launch.group_bytes * groups_per_block <= shared_limit ? 1 : 0;
    int sms = 0;
    check(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, ctx->device()), "cudaDeviceGetAttribute");
    int per_sm = 0;
    check(hk::occupancy(launch, &per_sm), "hk::occupancy");
    if (per_sm <= 0)
    {
        // does not fit shared memory after all: global scratch
        launch.shared = 0;
        check(hk::occupancy(launch, &per_sm), "hk::occupancy");
        if (per_sm <= 0)
            throw std::runtime_error("mymyr: DeviceHeuristic: no resident block for the launch configuration");
    }
    u64 blocks = u64{static_cast<u32>(per_sm)} * static_cast<u32>(sms);
    if (!launch.shared)
        blocks = std::min<u64>(blocks, std::max<u64>(1, o.max_scratch_bytes / (launch.group_bytes * groups_per_block)));
    if (o.max_blocks)
        blocks = std::min<u64>(blocks, o.max_blocks);
    launch.blocks = static_cast<u32>(std::max<u64>(blocks, 1));
    if (!launch.shared)
    {
        const u64 bytes = launch.group_bytes * groups_per_block * launch.blocks;
        scratch = DeviceBuffer(ctx, bytes, ctx->stream());
        check(cudaMemsetAsync(scratch.data(), 0, bytes, ctx->stream()), "cudaMemsetAsync (heuristic scratch)");
        launch.scratch = scratch.data();
    }
    st.threads = launch.threads;
    st.blocks = launch.blocks;
    st.warp_groups = warp;
    st.shared = launch.shared != 0;
    st.group_bytes = launch.group_bytes;
    st.supporter_levels = (launch.kind == hk::k_ff || launch.kind == hk::k_set_additive) && !view.uniform_cost;
}

void DeviceHeuristic::Impl::run(const u64* rows, u64 stride, u32 words, u64 n, u32* out, cudaStream_t s, u32* plans)
{
    if (n == 0)
        return;
    const WaitScope scope("DeviceHeuristic::evaluate", "whether states are outside the grounding");
    refresh_slots(s);
    if (!launch.shared && scratch.stream() != s)
        stream_wait(s, scratch.stream());  // the scratch is ordered on the stream of its last use
    if (status_cap < n)
    {
        status = DeviceBuffer(ctx, n, s);
        status_cap = n;
    }
    if (!counters.data())
        counters = DeviceBuffer(ctx, 16, s);
    check(cudaMemsetAsync(counters.data(), 0, 8, s), "cudaMemsetAsync");
    hk::Out ho{out, static_cast<u8*>(status.data()), static_cast<u32*>(counters.data())};
    ho.plans = plans;
    ho.plan_words = plan_words();
    check(evaluate_rows(hk::Rows{rows, stride, words, n}, ho, s), "hk::launch_evaluate");
    ++st.launches;
    st.evaluations += n;
    auto* c = static_cast<u32*>(pinned.data());
    copy_pinned(c, counters.data(), 8, cudaMemcpyDeviceToHost, s);
    wait(s, "whether states are outside the grounding");
    if (c[1])
        throw std::invalid_argument("mymyr: DeviceHeuristic: a state sets an atom slot the task has not assigned (" +
                                    std::to_string(c[1]) + " of " + std::to_string(n) + " rows)");
    if (c[0] == 0)
        return;
    // states outside the grounding: the CPU heuristic
    std::vector<u8> stat(n);
    const HostWait outside("the states outside the grounding");
    outside.copy(stat.data(), status.data(), n, cudaMemcpyDeviceToHost, s);
    outside.stream(s);
    std::vector<u64> row(words);
    for (u64 i = 0; i < n; ++i)
    {
        if (stat[i] != hk::k_outside)
            continue;
        const HostWait state("a state outside the grounding");
        state.copy(row.data(), rows + i * stride, u64{words} * sizeof(u64), cudaMemcpyDeviceToHost, s);
        state.stream(s);
        const f64 v = cpu_heuristic().evaluate(StateView{row.data(), bits::trimmed_size(row.data(), words), nullptr, 0});
        const f64 x = std::nearbyint(v * scale);
        const u32 h = v == heuristics::k_dead_end ? k_inf : x >= static_cast<f64>(k_inf) ? k_inf - 1 : static_cast<u32>(x);
        const HostWait value("the value of a state outside the grounding");
        value.copy(out + i, &h, sizeof(u32), cudaMemcpyHostToDevice, s);
        value.stream(s);
        ++st.fallbacks;
    }
}

void DeviceHeuristic::prepare(u64 n, cudaStream_t stream)
{
    DeviceGuard guard(m->ctx->device());
    const cudaStream_t s = stream ? stream : m->ctx->stream();
    m->refresh_slots(s);
    if (!m->launch.shared && m->scratch.stream() != s)
        stream_wait(s, m->scratch.stream());  // the scratch is ordered on the stream of its last use
    (void)n;
}

void DeviceHeuristic::evaluate_async(const u64* rows, u64 stride, u32 words, u64 n, const u32* count, u32* out, u32* flags,
                                     cudaStream_t stream)
{
    DeviceGuard guard(m->ctx->device());
    if (n && (!rows || !out || !flags || stride < words))
        throw std::invalid_argument("mymyr: DeviceHeuristic::evaluate_async: malformed rows or output");
    if (n == 0)
        return;
    const cudaStream_t s = stream ? stream : m->ctx->stream();
    hk::Out ho{out, nullptr, flags};
    check(m->evaluate_rows(hk::Rows{rows, stride, words, n, count}, ho, s), "hk::launch_evaluate");
    ++m->st.launches;
}

void DeviceHeuristic::evaluate(const u64* rows, u64 stride, u32 words, u64 n, u32* out, cudaStream_t stream)
{
    DeviceGuard guard(m->ctx->device());
    if (n && (!rows || !out || stride < words))
        throw std::invalid_argument("mymyr: DeviceHeuristic::evaluate: malformed rows or output");
    m->run(rows, stride, words, n, out, stream ? stream : m->ctx->stream());
}

u32 DeviceHeuristic::plan_words() const noexcept { return m->plan_words(); }

void DeviceHeuristic::evaluate(const u64* rows, u64 stride, u32 words, u64 n, f64* out, cudaStream_t stream)
{
    evaluate(rows, stride, words, n, out, nullptr, stream);
}

void DeviceHeuristic::evaluate(const u64* rows, u64 stride, u32 words, u64 n, f64* out, u32* plans, cudaStream_t stream)
{
    DeviceGuard guard(m->ctx->device());
    if (n && (!rows || !out || stride < words))
        throw std::invalid_argument("mymyr: DeviceHeuristic::evaluate: malformed rows or output");
    const cudaStream_t s = stream ? stream : m->ctx->stream();
    if (m->out_cap < n || m->out_u32.stream() != s)
    {
        m->out_u32 = DeviceBuffer(m->ctx, std::max<u64>(n, 1) * sizeof(u32), s);
        m->out_cap = std::max<u64>(n, 1);
    }
    m->run(rows, stride, words, n, static_cast<u32*>(m->out_u32.data()), s, plans);
    check(hk::launch_to_f64(static_cast<const u32*>(m->out_u32.data()), n, m->scale, out, s), "hk::launch_to_f64");
}

std::vector<f64> DeviceHeuristic::evaluate(std::span<const State> states)
{
    DeviceGuard guard(m->ctx->device());
    const cudaStream_t s = m->ctx->stream();
    u32 w = std::max<u32>(1, m->task->words());
    for (const State& x : states)
    {
        w = std::max<u32>(w, x.size_words());
    }
    const u64 n = states.size();
    std::vector<f64> out(n);
    if (n == 0)
        return out;
    std::vector<u64> rows(n * w, 0);
    for (u64 i = 0; i < n; ++i)
        std::copy_n(states[i].data(), states[i].size_words(), rows.begin() + static_cast<std::ptrdiff_t>(i * w));
    const WaitScope scope("DeviceHeuristic::evaluate", "the values");
    if (m->rows_cap < rows.size() || m->rows_buf.stream() != s)
    {
        m->rows_buf = DeviceBuffer(m->ctx, rows.size() * sizeof(u64), s);
        m->rows_cap = rows.size();
    }
    enqueue_upload(m->rows_buf.data(), rows.data(), rows.size() * sizeof(u64), s);
    DeviceBuffer vals(m->ctx, n * sizeof(f64), s);
    evaluate(static_cast<const u64*>(m->rows_buf.data()), w, w, n, static_cast<f64*>(vals.data()), s);
    const HostWait values("the values");
    values.copy(out.data(), vals.data(), n * sizeof(f64), cudaMemcpyDeviceToHost, s);
    values.stream(s);
    return out;
}
}  // namespace mymyr::cuda
