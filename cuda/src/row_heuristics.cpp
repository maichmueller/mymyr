// The heuristics of state rows on the device (include/mymyr/cuda/row_heuristics.hpp): the upload of the groundings, the
// launch classes and the launches of a call over cuda/src/row_heuristic_kernels.hpp.

#include "mymyr/cuda/row_heuristics.hpp"

#include "dynamic_shared.hpp"
#include "heuristic_shape.hpp"
#include "heuristic_tables.hpp"
#include "row_heuristic_kernels.hpp"

#include "mymyr/cuda/waits.hpp"
#include "mymyr/heuristics/action_costs.hpp"
#include "mymyr/heuristics/relaxed_task.hpp"
#include "mymyr/rl/task_suite.hpp"

#include <algorithm>
#include <cstring>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace mymyr::cuda
{
namespace
{
[[nodiscard]] u64 aligned(u64 v, u64 a) { return (v + a - 1) / a * a; }

u32 kind_code(heuristics::Kind k)
{
    switch (k)
    {
        case heuristics::Kind::Max: return hk::k_max;
        case heuristics::Kind::Add: return hk::k_add;
        case heuristics::Kind::FF: return hk::k_ff;
        case heuristics::Kind::SetAdditive: return hk::k_set_additive;
        case heuristics::Kind::H2: return hk::k_h2;
        default: throw std::invalid_argument("mymyr: RowHeuristics: a device evaluates max, add, ff, set_additive, h2");
    }
}

/// The instances that launch alike.
struct Class
{
    rowh::Form form;  // its blocks: the planned number
    u32 largest = 0;  // the instance with the largest scratch
    [[nodiscard]] u32 groups_per_block() const noexcept { return form.warp ? form.threads / 32 : 1; }
};

struct Plan
{
    std::vector<Class> classes;
    std::vector<u8> of;  // [I]: the class of an instance
    std::string refusal;  // why the calls of this plan are refused (empty: none)
};

/// The launch classes of the calls with or without given goals, from the groundings and the device's kernels. The
/// current device is the one they run on.
Plan plan_of(const rl::RowHeuristic& h, bool goals, const RowHeuristics::Force& force, int device)
{
    const u32 kind = kind_code(h.options().kind);
    const rl::TaskSuite& suite = *h.suite();
    const u32 I = suite.size();
    Plan plan;
    plan.of.resize(I);
    // (variant, warp, shared, threads, bucket)
    std::map<std::tuple<u32, bool, bool, u32, u32>, u32> found;
    for (u32 g = 0; g < I; ++g)
    {
        const heuristics::RelaxedTask& R = h.grounding(g);
        const bool real = heuristics::resolve_costs(*suite.task(g), h.options().costs) == heuristics::Costs::Real;
        const bool uniform = heuristics::uniform_cost(R, real) != 0;
        const u32 P = R.num_props(), O = R.num_ops();
        const int warp_groups = force.block || force.global ? 0 : -1;
        hk::Shape shape = hk::shape_of(P, O, R.num_ground_actions(), uniform, kind, force.variant, warp_groups);
        // given goals: the list of goal propositions, and the flags that the group code reads
        const u64 extra = goals ? aligned(u64{P} * sizeof(u32), 16) + (kind == hk::k_h2 ? 0 : aligned(P, 16)) : 0;
        // (a grounding without propositions and operators has no scratch: a slice of 16 bytes keeps the sizes positive)
        const u64 bytes = std::max<u64>(shape.group_bytes + extra, 16);
        bool warp = shape.warp && shape.variant != HeuristicVariant::Frontier;
        u32 threads = warp == shape.warp ? shape.threads
                                         : hk::shape_of(P, O, R.num_ground_actions(), uniform, kind,
                                                                                       shape.variant, 0).threads;
        const bool shared =
            kind != hk::k_h2 && !force.global && bytes * (warp ? threads / 32 : 1) <= hk::k_shared_bytes;
        if (warp && !shared)
        {
            warp = false;
            threads = hk::shape_of(P, O, R.num_ground_actions(), uniform, kind, shape.variant, 0).threads;
        }
        // small instances do not pay for large ones: shared memory per block in three sizes, global slices in powers
        // of four
        u32 bucket = 0;
        if (shared)
        {
            const u64 block = bytes * (warp ? threads / 32 : 1);
            bucket = block <= (u64{8} << 10) ? 0 : block <= (u64{24} << 10) ? 1 : 2;
        }
        else
            for (u64 size = 256; size < bytes; size *= 4)
                ++bucket;
        const u32 variant = shape.variant == HeuristicVariant::Frontier ? hk::k_frontier : hk::k_sweep;
        const auto [it, added] =
            found.try_emplace({variant, warp, shared, threads, bucket}, static_cast<u32>(found.size()));
        if (added)
            plan.classes.push_back({{.kind = kind, .variant = variant, .warp = warp, .shared = shared,
                                     .goals = goals, .threads = threads, .blocks = 0, .group_bytes = 0},
                                    g});
        Class& c = plan.classes[it->second];
        if (bytes > c.form.group_bytes)
        {
            c.form.group_bytes = bytes;
            c.largest = g;
        }
        plan.of[g] = static_cast<u8>(it->second);
    }
    int sms = 0;
    check(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device), "cudaDeviceGetAttribute");
    for (Class& c : plan.classes)
    {
        const u64 gpb = c.groups_per_block();
        const u64 dyn = c.form.shared ? c.form.group_bytes * gpb : 0;
        const void* kernel = rowh::kernel_of(c.form);
        if (!kernel)
            throw std::logic_error("mymyr: RowHeuristics: no kernel for a launch class");
        if (c.form.shared)
            check(allow_dynamic_shared(kernel, hk::k_shared_bytes), "cudaFuncSetAttribute");
        int per_sm = 0;
        check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, kernel,
                                                            static_cast<int>(c.form.threads), dyn),
              "cudaOccupancyMaxActiveBlocksPerMultiprocessor");
        if (per_sm <= 0)
            throw std::runtime_error("mymyr: RowHeuristics: no resident block for a launch class");
        u64 blocks = u64{static_cast<u32>(per_sm)} * static_cast<u32>(sms);
        if (!c.form.shared)
        {
            const u64 block = c.form.group_bytes * gpb, limit = h.options().max_scratch_bytes;
            if (block > limit && plan.refusal.empty())
                plan.refusal = "mymyr: RowHeuristic: instance " + std::to_string(c.largest) + " needs " +
                               std::to_string(block) + " bytes of scratch per row" + (goals ? " with goals" : "") +
                               " on a device; max_scratch_bytes is " + std::to_string(limit);
            blocks = std::min<u64>(blocks, limit / block);
        }
        c.form.blocks = static_cast<u32>(std::max<u64>(blocks, 1));
    }
    return plan;
}

/// The places in a call's scratch: the class counters and cursors, the lists of rows (several classes), the global
/// slices of one class at a time.
struct Layout
{
    u64 lists = 0, global = 0;
};

Layout layout_of(const Plan& p, u64 rows)
{
    const u64 C = p.classes.size();
    Layout l;
    l.lists = aligned(2 * C * sizeof(u32), 256);
    l.global = l.lists + (C > 1 ? aligned(C * rows * sizeof(u32), 256) : 0);
    return l;
}

/// The blocks that a class's launch over `rows` rows is planned for.
u64 blocks_for(const Class& c, u64 rows)
{
    return std::min<u64>(c.form.blocks, (rows + c.groups_per_block() - 1) / c.groups_per_block());
}

u64 scratch_of(const Plan& p, u64 rows)
{
    if (rows == 0)
        return 0;
    u64 slices = 0;
    for (const Class& c : p.classes)
        if (!c.form.shared)
            slices = std::max(slices, blocks_for(c, rows) * c.form.group_bytes);
    return layout_of(p, rows).global + slices;
}
}  // namespace

struct RowHeuristics::Impl
{
    ContextPtr ctx;
    std::shared_ptr<const rl::RowHeuristic> h;
    Plan plans[2];       // without and with given goals
    DeviceBuffer block;  // the records and arrays of every instance
    rowh::Call tables;   // the per-instance members of a call
    const u8* classes[2] = {nullptr, nullptr};
    std::mutex mutex;
    std::vector<cudaStream_t> streams;  // the streams the tables were used on

    void upload(cudaStream_t s);
};

void RowHeuristics::Impl::upload(cudaStream_t s)
{
    const rl::TaskSuite& suite = *h->suite();
    const u32 I = suite.size();
    const bool h2 = h->options().kind == heuristics::Kind::H2;
    std::vector<u32> words32;
    std::vector<u8> bytes8;
    std::vector<hk::PackedRelaxed> packed(I);
    std::vector<u64> slot_pos(I), slot_neg(I);
    std::vector<u32> words(I), slots(I);
    std::vector<f64> scale(I);
    // instances of the same grounding share its arrays
    std::map<std::pair<const heuristics::RelaxedTask*, bool>, u32> first;
    for (u32 g = 0; g < I; ++g)
    {
        const Task& task = *suite.task(g);
        const heuristics::RelaxedTask& R = h->grounding(g);
        const bool real = heuristics::resolve_costs(task, h->options().costs) == heuristics::Costs::Real;
        words[g] = task.words();
        slots[g] = task.atoms().fluent_slots();
        scale[g] = h->scale(g);
        const auto [it, added] = first.try_emplace({&R, real}, g);
        if (!added)
        {
            packed[g] = packed[it->second];
            slot_pos[g] = slot_pos[it->second];
            slot_neg[g] = slot_neg[it->second];
            continue;
        }
        packed[g] = hk::pack_relaxed(R, real, h2, words32, bytes8);
        std::vector<u32> pos(slots[g]), neg(slots[g]);
        for (u32 slot = 0; slot < slots[g]; ++slot)
            std::tie(pos[slot], neg[slot]) = R.fluent_props(task.atoms().canonical(AtomKind::Fluent, slot));
        slot_pos[g] = hk::append_section(words32, pos);
        slot_neg[g] = hk::append_section(words32, neg);
    }
    u64 size = 0;
    const auto place = [&](u64 bytes)
    {
        const u64 at = aligned(size, 64);
        size = at + bytes;
        return at;
    };
    const u64 at_relaxed = place(I * sizeof(hk::Relaxed)), at_scale = place(I * sizeof(f64)),
              at_words = place(I * sizeof(u32)), at_slots = place(I * sizeof(u32)), at_plain = place(I),
              at_goals = place(I), at_words32 = place(words32.size() * sizeof(u32)), at_bytes8 = place(bytes8.size());
    block = DeviceBuffer(ctx, std::max<u64>(size, 16), s);
    auto* base = static_cast<std::byte*>(block.data());
    const auto* base32 = reinterpret_cast<const u32*>(base + at_words32);
    const auto* base8 = reinterpret_cast<const u8*>(base + at_bytes8);
    std::vector<std::byte> host(size);
    const auto put = [&](u64 at, const void* data, u64 bytes)
    {
        if (bytes)
            std::memcpy(host.data() + at, data, bytes);
    };
    std::vector<hk::Relaxed> relaxed(I);
    for (u32 g = 0; g < I; ++g)
    {
        relaxed[g] = packed[g].view(base32, base8);
        relaxed[g].slot_pos = base32 + slot_pos[g];
        relaxed[g].slot_neg = base32 + slot_neg[g];
        relaxed[g].slots = slots[g];
    }
    put(at_relaxed, relaxed.data(), I * sizeof(hk::Relaxed));
    put(at_scale, scale.data(), I * sizeof(f64));
    put(at_words, words.data(), I * sizeof(u32));
    put(at_slots, slots.data(), I * sizeof(u32));
    put(at_plain, plans[0].of.data(), I);
    put(at_goals, plans[1].of.data(), I);
    put(at_words32, words32.data(), words32.size() * sizeof(u32));
    put(at_bytes8, bytes8.data(), bytes8.size());
    const HostWait upload("the heuristic's upload");
    upload.copy(block.data(), host.data(), host.size(), cudaMemcpyHostToDevice, s);
    tables.instances = I;
    tables.relaxed = reinterpret_cast<const hk::Relaxed*>(base + at_relaxed);
    tables.scale = reinterpret_cast<const f64*>(base + at_scale);
    tables.instance_words = reinterpret_cast<const u32*>(base + at_words);
    tables.slots = reinterpret_cast<const u32*>(base + at_slots);
    classes[0] = reinterpret_cast<const u8*>(base + at_plain);
    classes[1] = reinterpret_cast<const u8*>(base + at_goals);
    // the upload is complete before any call: the calls need no wait (and may be captured)
    upload.stream(s);
}

RowHeuristics::RowHeuristics(ContextPtr ctx, std::shared_ptr<const rl::RowHeuristic> h, const Force& force)
    : m(std::make_unique<Impl>())
{
    if (!ctx || !h)
        throw std::invalid_argument("mymyr: RowHeuristics: null context or heuristic");
    m->ctx = std::move(ctx);
    m->h = std::move(h);
    DeviceGuard guard(m->ctx->device());
    int optin = 0;
    check(cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, m->ctx->device()),
          "cudaDeviceGetAttribute");
    if (optin < (64 << 10))
        throw std::runtime_error("mymyr: RowHeuristics: the device has less than 64 KB of shared memory per block");
    for (int goals = 0; goals < 2; ++goals)
        m->plans[goals] = plan_of(*m->h, goals, force, m->ctx->device());
    // calls with given goals take larger scratch: an instance that only they cannot run is refused by them
    if (!m->plans[0].refusal.empty())
        throw std::invalid_argument(m->plans[0].refusal);
    const PassiveWaits constructing;
    m->upload(m->ctx->stream());
}

RowHeuristics::RowHeuristics(ContextPtr ctx, std::shared_ptr<const rl::RowHeuristic> h)
    : RowHeuristics(std::move(ctx), std::move(h), Force{})
{
}

RowHeuristics::~RowHeuristics() = default;

const ContextPtr& RowHeuristics::context() const noexcept { return m->ctx; }
u64 RowHeuristics::device_bytes() const noexcept { return m->block.size(); }
u32 RowHeuristics::launch_classes() const noexcept { return static_cast<u32>(m->plans[0].classes.size()); }
u64 RowHeuristics::scratch_bytes(u64 rows, bool goals) const { return scratch_of(m->plans[goals], rows); }

u64 row_heuristic_scratch(const rl::RowHeuristic& h, int device, u64 rows, bool goals)
{
    if (rows == 0)
        return 0;
    DeviceGuard guard(device);
    const Plan plan = plan_of(h, goals, {}, device);
    if (!plan.refusal.empty())
        throw std::invalid_argument(plan.refusal);
    return scratch_of(plan, rows);
}

void RowHeuristics::run(const RowGoals::Batch& b, const RowGoals::Masks* goals, f32* value, u8* status, void* scratch,
                        u64 scratch_bytes, cudaStream_t s) const
{
    const auto refuse = [](const std::string& why) { throw std::invalid_argument("mymyr: RowHeuristic: " + why); };
    const rl::TaskSuite& suite = *m->h->suite();
    if (b.stride < u64{b.words} + suite.numeric_words())
        refuse("row stride smaller than the row width");
    if (b.rows >= (u64{1} << 31))
        refuse("more than 2^31 - 1 rows in one call");
    if (b.rows && (!b.states || !value || !status))
        refuse("null rows or outputs");
    if (b.rows && !b.task_ids && suite.size() > 1)
        refuse("a batch of several instances needs task ids");
    if (goals && goals->rows != 1 && goals->rows != b.rows)
        refuse("the goal masks need one row, or one per state");
    if (goals && b.rows && goals->words && (!goals->pos || !goals->neg))
        refuse("null goal masks");
    const Plan& plan = m->plans[goals ? 1 : 0];
    if (!plan.refusal.empty())
        throw std::invalid_argument(plan.refusal);
    if (b.rows == 0)
        return;
    const Layout at = layout_of(plan, b.rows);
    // the global classes take as many of their blocks as the scratch holds
    std::vector<u32> blocks(plan.classes.size());
    for (size_t k = 0; k < plan.classes.size(); ++k)
    {
        const Class& c = plan.classes[k];
        u64 n = blocks_for(c, b.rows);
        if (!c.form.shared)
        {
            n = std::min(n, scratch_bytes > at.global ? (scratch_bytes - at.global) / c.form.group_bytes : 0);
            if (n == 0)
                refuse("a scratch of " + std::to_string(scratch_bytes) + " bytes; the call needs at least " +
                       std::to_string(at.global + c.form.group_bytes));
        }
        blocks[k] = static_cast<u32>(n);
    }
    if (!scratch || scratch_bytes < at.global)
        refuse("null or too small scratch");
    DeviceGuard guard(m->ctx->device());
    {
        // the buffers' frees wait for the work of every stream they were used on
        std::lock_guard lock(m->mutex);
        if (std::ranges::find(m->streams, s) == m->streams.end())
        {
            m->block.record_stream(s);
            m->streams.push_back(s);
        }
    }
    auto* bytes = static_cast<std::byte*>(scratch);
    const u64 C = plan.classes.size();
    auto* count = reinterpret_cast<u32*>(bytes);
    u32* cursor = count + C;
    u32* list = C > 1 ? reinterpret_cast<u32*>(bytes + at.lists) : nullptr;
    check(cudaMemsetAsync(count, 0, 2 * C * sizeof(u32), s), "cudaMemsetAsync");
    rowh::Call call = m->tables;
    call.states = b.states;
    call.stride = b.stride;
    call.words = b.words;
    call.rows = static_cast<u32>(b.rows);
    call.task_ids = b.task_ids;
    call.classes = m->classes[goals ? 1 : 0];
    call.value = value;
    call.status = status;
    if (goals)
    {
        call.has_goals = true;
        call.goal_pos = goals->pos;
        call.goal_neg = goals->neg;
        call.goal_rows = goals->rows;
        call.goal_words = goals->words;
    }
    check(rowh::launch_rows_begin(call, count, list, s), "launch_rows_begin");
    for (size_t k = 0; k < plan.classes.size(); ++k)
    {
        rowh::Form form = plan.classes[k].form;
        form.blocks = blocks[k];
        check(rowh::launch_rows(form, call, list ? list + k * b.rows : nullptr, count + k, cursor + k,
                                form.shared ? nullptr : bytes + at.global, s),
              "launch_rows");
    }
}
}  // namespace mymyr::cuda
