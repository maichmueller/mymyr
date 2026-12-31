// mymyr._core._rl_lifted_jax: the XLA FFI targets of lifted matching and lifted hindsight relabelling (mymyr.rl.jax).
//   LiftedTemplates(templates)    GoalTemplates registered for the targets below: `handle` is the FFI attribute of its
//                                 calls
//   ffi_targets(), ffi_types()    the XLA FFI handlers and the state types, for jax.ffi.register_ffi_target and
//                                 jax.ffi.register_ffi_type (empty without the XLA FFI headers)
//
// The target mymyr_match_first (typed XLA FFI; CPU: rl::match_first, CUDA: cuda::launch_match_first on XLA's stream).
// Every array is XLA's: the handlers allocate no output.
//   operands    states uint32 [N, 2 RW] (the u64 words of each row as uint32 halves, low word first); task_ids int32
//               [N] (or [0]: templates of one instance); derived uint32 [N, 2 DW] (or [0, 0]: none)
//   attributes  handle; first, max_steps (-1: no bound), threads (int64; CPU)
//   results     found pred [N, C], binding int32 [N, C, V], template int32 [N, C], count int32 [N], status uint32 [2]
//               (one u64 word, the low half first)
//
// The target mymyr_her_relabel_lifted (CPU: rl::her_relabel_lifted, CUDA: cuda::launch_her_relabel_lifted):
//   operands    states uint32 [T, N, 2 RW]; done pred [T, N]; task_ids int32 [N] or [T, N] (or [0]); prev_states as
//               states; derived and prev_derived uint32 [T, N, 2 DW] (or [0, 0, 0])
//   attributes  handle; max_generated, max_steps (-1: no bound), threads (int64); step_reward, goal_reward (float32)
//   results     segment int32, reward float32, achieved pred [T, N]; seg_start, seg_end int32, seg_valid pred,
//               seg_template int32 [N, S]; seg_binding int32 [N, S, V]; goal_pos, goal_neg uint32 [N, S, 2 W]; the two
//               derived goals uint32 [N, S, 2 DW]; count int32 [N]; status uint32 [2]; scratch uint8 of at least
//               LiftedTemplates.scratch_bytes(T, N, W, DW)
//
// State and lifetime: the instantiate stage looks the handle up once and keeps the entry as the call's state, which XLA
// destroys with the executable: a compiled function works on after its templates are gone. The initialize stage uploads
// the packed templates to the call's device once, and the execute stage enqueues kernels alone.

#include "ffi_registry.hpp"
#include "rl_typing.hpp"
#include "typing.hpp"

#include "mymyr/core/thread_pool.hpp"
#include "mymyr/core/threads.hpp"
#include "mymyr/rl/goal_templates.hpp"
#include "mymyr/rl/her.hpp"
#include "mymyr/rl/match.hpp"

#if defined(MYMYR_HAS_CUDA)
#include "capture_scope.hpp"
#include "jax_device_tables.hpp"
#include "mymyr/cuda/rl_ops.hpp"
#include "mymyr/cuda/runtime.hpp"
#include "mymyr/cuda/waits.hpp"
#endif

#if defined(MYMYR_HAS_XLA_FFI)
#include "ffi_handlers.hpp"
#endif

#include <nanobind/nanobind.h>
#include <nanobind/stl/map.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>

#include <atomic>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace mymyr::python
{
namespace nb = nanobind;
using namespace nb::literals;

std::shared_ptr<const rl::GoalTemplates> goal_templates_of(nb::handle object);  // rl_bindings.cpp

namespace
{
/// Where the parts of the scratch of a relabelling start, in bytes.
struct HerScratch
{
    u64 hashes = 0, prev_hashes = 0, work_goals = 0, ids = 0, binding = 0, template_id = 0, match_count = 0, found = 0,
        bytes = 0;
};

HerScratch her_scratch(u64 steps, u64 envs, u64 variables, u64 words, u64 derived_words)
{
    const u64 rows = steps * envs;
    HerScratch out;
    const auto take = [&](u64 bytes)
    {
        const u64 at = out.bytes;
        out.bytes += (bytes + 7) / 8 * 8;
        return at;
    };
    out.hashes = take(rows * sizeof(u64));
    out.prev_hashes = take(rows * sizeof(u64));
    out.work_goals = take(envs * 2 * (words + derived_words) * sizeof(u64));
    out.ids = take(rows * sizeof(i32));
    out.binding = take(rows * variables * sizeof(i32));
    out.template_id = take(rows * sizeof(i32));
    out.match_count = take(rows * sizeof(i32));
    out.found = take(rows);
    return out;
}

/// Registered templates, the CPU target's pools, and their packed block on each CUDA device that a call ran on.
struct LiftedEntry : FfiEntry
{
    std::shared_ptr<const rl::GoalTemplates> templates;
    std::atomic<u64> cpu_calls{0}, cuda_calls{0}, captured_calls{0};
    std::mutex host_mutex;  // one pooled call at a time
    std::map<u32, std::shared_ptr<ThreadPool>> pools;
    static constexpr usize k_max_pools = 4;

    /// The pool of `threads` workers (the caller holds host_mutex).
    ThreadPool& pool_of(u32 threads)
    {
        auto it = pools.find(threads);
        if (it == pools.end())
        {
            if (pools.size() >= k_max_pools)
                pools.clear();
            it = pools.emplace(threads, std::make_shared<ThreadPool>(threads)).first;
        }
        return *it->second;
    }

    /// `run(pool)`: without a pool for one thread.
    template<class F>
    void on_host(i64 threads, F&& run)
    {
        const u32 count = resolve_threads(static_cast<u64>(threads));
        if (count <= 1)
            return run(nullptr);
        std::lock_guard lock(host_mutex);
        run(&pool_of(count));
    }

#if defined(MYMYR_HAS_CUDA)
    using Device = DeviceTables<const cuda::DeviceBuffer>;
    std::mutex devices_mutex;
    std::map<int, std::shared_ptr<Device>> devices;

    /// The templates on device `ordinal`. With `create` they are uploaded if no call has done so, which allocates and
    /// waits: outside a capture. Without it null for a device that does not have them.
    std::shared_ptr<Device> device(int ordinal, bool create)
    {
        std::lock_guard lock(devices_mutex);
        const auto it = devices.find(ordinal);
        if (it != devices.end() || !create)
            return it == devices.end() ? nullptr : it->second;
        if (templates->max_vars() > 64)
            throw std::invalid_argument("mymyr: device templates support at most 64 variables");
        const cuda::PassiveWaits constructing;
        const cuda::detail::RelaxedCaptureScope capture_mode;
        auto made = std::make_shared<Device>();
        made->ctx = cuda::DeviceContext::create(ordinal);
        const cuda::DeviceGuard guard(ordinal);
        const u64 bytes = templates->arrays().bytes();
        const cudaStream_t s = made->ctx->stream();
        auto block = std::make_shared<cuda::DeviceBuffer>(made->ctx, bytes);
        cuda::enqueue_upload(block->data(), templates->arrays().block(), bytes, s);
        cuda::wait(s, "the goal templates' upload");
        made->tables = std::move(block);
        devices.emplace(ordinal, made);
        return made;
    }
#endif
};
using LiftedEntryPtr = std::shared_ptr<LiftedEntry>;

/// The registration of templates (Python): the registry holds its entry while this object lives.
class PyLiftedTemplates
{
public:
    explicit PyLiftedTemplates(nb::handle templates) : m_entry(std::make_shared<LiftedEntry>())
    {
        m_entry->templates = goal_templates_of(templates);
        m_handle = ffi_registry().add(m_entry);
    }
    ~PyLiftedTemplates() { ffi_registry().remove(m_handle); }
    PyLiftedTemplates(const PyLiftedTemplates&) = delete;
    PyLiftedTemplates& operator=(const PyLiftedTemplates&) = delete;

    [[nodiscard]] i64 handle() const noexcept { return m_handle; }
    [[nodiscard]] LiftedEntry& entry() const noexcept { return *m_entry; }

private:
    LiftedEntryPtr m_entry;
    i64 m_handle = 0;
};

#if defined(MYMYR_HAS_XLA_FFI)
namespace ffi = xla::ffi;

/// The state of one call site of an executable: the entry and the call's static arguments. Each platform's XLA runtime
/// assigns its own type ids: 0 CPU, 1 CUDA.
template<int Platform>
struct MatchCall
{
    static ffi::TypeId id;
    LiftedEntryPtr entry;
    bool first = false;
    u64 max_steps = 0;
    i64 threads = 1;
};
template<int Platform>
ffi::TypeId MatchCall<Platform>::id = {};
template<int Platform>
constexpr ffi::TypeInfo k_match_call_info = ffi::MakeTypeInfo<MatchCall<Platform>>();
using CpuMatchCall = MatchCall<0>;
using CudaMatchCall = MatchCall<1>;

template<int Platform>
struct RelabelCall
{
    static ffi::TypeId id;
    LiftedEntryPtr entry;
    rl::HerLiftedConfig config;
    i64 threads = 1;
};
template<int Platform>
ffi::TypeId RelabelCall<Platform>::id = {};
template<int Platform>
constexpr ffi::TypeInfo k_relabel_call_info = ffi::MakeTypeInfo<RelabelCall<Platform>>();
using CpuRelabelCall = RelabelCall<0>;
using CudaRelabelCall = RelabelCall<1>;

[[noreturn]] void refuse(const char* call, const std::string& why)
{
    throw std::invalid_argument("mymyr: " + std::string(call) + ": " + why);
}

LiftedEntryPtr entry_of(const ffi::Dictionary& attrs)
{
    const auto handle = attrs.get<i64>("handle");
    return handle.has_value() ? ffi_registry().find_as<LiftedEntry>(handle.value()) : nullptr;
}

ffi::Error gone(const char* call)
{
    return ffi::Error::InvalidArgument(std::string("mymyr: ") + call +
                                       ": no templates are registered under the call's 'handle' (they were collected; "
                                       "keep them alive until their functions are compiled)");
}

template<class Call>
ffi::ErrorOr<std::unique_ptr<Call>> instantiate_match(ffi::Dictionary attrs)
{
    const auto first = attrs.get<i64>("first"), max_steps = attrs.get<i64>("max_steps"),
               threads = attrs.get<i64>("threads");
    if (!first.has_value() || !max_steps.has_value() || !threads.has_value() || threads.value() < 0)
        return ffi::Error::InvalidArgument("mymyr: match_first: a call needs its 'first', 'max_steps' and 'threads'");
    auto call = std::make_unique<Call>();
    call->entry = entry_of(attrs);
    if (!call->entry)
        return gone("match_first");
    call->first = first.value() != 0;
    call->max_steps = static_cast<u64>(max_steps.value());  // -1: no bound
    call->threads = threads.value();
    return call;
}

template<class Call>
ffi::ErrorOr<std::unique_ptr<Call>> instantiate_relabel(ffi::Dictionary attrs)
{
    const auto generated = attrs.get<i64>("max_generated"), steps = attrs.get<i64>("max_steps"),
               threads = attrs.get<i64>("threads");
    const auto step_reward = attrs.get<float>("step_reward"), goal_reward = attrs.get<float>("goal_reward");
    if (!generated.has_value() || !steps.has_value() || !threads.has_value() || threads.value() < 0 ||
        !step_reward.has_value() || !goal_reward.has_value())
        return ffi::Error::InvalidArgument("mymyr: her_relabel_lifted: a call needs its 'max_generated', 'max_steps', "
                                           "'step_reward', 'goal_reward' and 'threads'");
    auto call = std::make_unique<Call>();
    call->entry = entry_of(attrs);
    if (!call->entry)
        return gone("her_relabel_lifted");
    call->config.max_generated = static_cast<u64>(generated.value());
    call->config.max_steps = static_cast<u64>(steps.value());
    call->config.step_reward = step_reward.value();
    call->config.goal_reward = goal_reward.value();
    call->threads = threads.value();
    return call;
}

/// An array of a call: of the given element type and number of dimensions, 8-byte aligned if it holds words.
ffi::AnyBuffer::Dimensions dimensions_of(const char* call, const char* name, const ffi::AnyBuffer& b,
                                         ffi::DataType type, usize ndim, usize alignment = 1)
{
    if (b.element_type() != type || b.dimensions().size() != ndim)
        refuse(call, std::string("'") + name + "' has the wrong type or number of dimensions");
    if (b.element_count() && reinterpret_cast<std::uintptr_t>(b.untyped_data()) % alignment != 0)
        refuse(call, std::string("'") + name + "' is not aligned");
    return b.dimensions();
}

ffi::AnyBuffer operand(const char* call, const ffi::RemainingArgs& ops, usize i)
{
    const auto b = ops.get<ffi::AnyBuffer>(i);
    if (!b.has_value())
        refuse(call, "an operand is missing");
    return *b;
}

ffi::AnyBuffer result(const char* call, const ffi::RemainingRets& rets, usize i)
{
    const auto b = rets.get<ffi::AnyBuffer>(i);
    if (!b.has_value())
        refuse(call, "a result is missing");
    return **b;
}

/// The result `i` of exactly the shape given.
void* result_data(const char* call, const char* name, const ffi::RemainingRets& rets, usize i, ffi::DataType type,
                  std::initializer_list<u64> shape, usize alignment = 1)
{
    const ffi::AnyBuffer b = result(call, rets, i);
    const auto found = dimensions_of(call, name, b, type, shape.size(), alignment);
    usize d = 0;
    for (const u64 extent : shape)
        if (static_cast<u64>(found[d++]) != extent)
            refuse(call, std::string("the result '") + name + "' has the wrong shape");
    return b.untyped_data();
}

rl::MatchBatch match_arrays(const LiftedEntry& e, bool first, u64 max_steps, const ffi::RemainingArgs& ops,
                            const ffi::RemainingRets& rets)
{
    constexpr const char* call = "match_first";
    if (ops.size() != 3 || rets.size() != 5)
        refuse(call, "a call has 3 operands and 5 results");
    const rl::GoalTemplates& t = *e.templates;
    const ffi::AnyBuffer states = operand(call, ops, 0), ids = operand(call, ops, 1), derived = operand(call, ops, 2);
    const auto s = dimensions_of(call, "states", states, ffi::DataType::U32, 2, alignof(u64));
    rl::MatchBatch b;
    b.states = static_cast<const u64*>(states.untyped_data());
    b.rows = static_cast<u64>(s[0]);
    b.row_words = static_cast<u32>(s[1] / 2);
    if (s[1] % 2 || b.row_words < t.suite()->words())
        refuse(call, "rows are narrower than the template source");
    b.first = first;
    b.max_steps = max_steps;
    (void)dimensions_of(call, "task_ids", ids, ffi::DataType::S32, 1);
    if (ids.element_count() && ids.element_count() != b.rows)
        refuse(call, "'task_ids' must be int32 [rows] or empty");
    b.task_ids = ids.element_count() ? static_cast<const i32*>(ids.untyped_data()) : nullptr;
    if (!b.task_ids && b.rows && t.num_instances() != 1)
        refuse(call, "task_ids are required for several instances");
    const auto d = dimensions_of(call, "derived", derived, ffi::DataType::U32, 2, alignof(u64));
    if (derived.element_count())
    {
        if (static_cast<u64>(d[0]) != b.rows || d[1] % 2)
            refuse(call, "'derived' must be uint32 [rows, 2 words]");
        b.derived = static_cast<const u64*>(derived.untyped_data());
        b.derived_words = static_cast<u32>(d[1] / 2);
    }
    if (t.needs_derived() && b.rows && (!b.derived || b.derived_words < t.suite()->derived_words()))
        refuse(call, "derived words are required and must cover the template source");

    const ffi::AnyBuffer found = result(call, rets, 0);
    const auto f = dimensions_of(call, "found", found, ffi::DataType::PRED, 2);
    if (static_cast<u64>(f[0]) != b.rows || (first && f[1] != 1))
        refuse(call, "the result 'found' has the wrong shape");
    const u64 capacity = static_cast<u64>(f[1]);
    b.capacity = static_cast<u32>(capacity);
    b.found = static_cast<u8*>(found.untyped_data());
    b.binding = static_cast<i32*>(result_data(call, "binding", rets, 1, ffi::DataType::S32,
                                              {b.rows, capacity, t.max_vars()}));
    b.template_id = static_cast<i32*>(result_data(call, "template", rets, 2, ffi::DataType::S32, {b.rows, capacity}));
    b.count = static_cast<i32*>(result_data(call, "count", rets, 3, ffi::DataType::S32, {b.rows}));
    b.status = static_cast<u64*>(result_data(call, "status", rets, 4, ffi::DataType::U32, {2}, alignof(u64)));
    return b;
}

struct RelabelArrays
{
    rl::HerLiftedBatch batch;
    rl::HerLiftedConfig config;
};

RelabelArrays relabel_arrays(const LiftedEntry& e, const rl::HerLiftedConfig& config, const ffi::RemainingArgs& ops,
                             const ffi::RemainingRets& rets)
{
    constexpr const char* call = "her_relabel_lifted";
    if (ops.size() != 6 || rets.size() != 15)
        refuse(call, "a call has 6 operands and 15 results");
    const rl::GoalTemplates& t = *e.templates;
    RelabelArrays out;
    out.config = config;
    rl::HerLiftedBatch& b = out.batch;
    const ffi::AnyBuffer states = operand(call, ops, 0), done = operand(call, ops, 1), ids = operand(call, ops, 2),
                         prev = operand(call, ops, 3), derived = operand(call, ops, 4),
                         prev_derived = operand(call, ops, 5);
    const auto s = dimensions_of(call, "states", states, ffi::DataType::U32, 3, alignof(u64));
    b.steps = static_cast<u64>(s[0]);
    b.envs = static_cast<u64>(s[1]);
    b.row_words = static_cast<u32>(s[2] / 2);
    const u64 T = b.steps, N = b.envs, rows = T * N;
    if (T >= u64{1} << 31 || N >= u64{1} << 31)
        refuse(call, "T and N must be below 2^31");
    const auto ps = dimensions_of(call, "prev_states", prev, ffi::DataType::U32, 3, alignof(u64));
    if (s[2] % 2 || ps[0] != s[0] || ps[1] != s[1] || ps[2] != s[2] ||
        b.row_words < t.suite()->words() + t.suite()->numeric_words())
        refuse(call, "prev_states must match states, covering the template source");
    b.states = static_cast<const u64*>(states.untyped_data());
    b.prev_states = static_cast<const u64*>(prev.untyped_data());
    const auto dn = dimensions_of(call, "done", done, ffi::DataType::PRED, 2);
    if (dn[0] != s[0] || dn[1] != s[1])
        refuse(call, "'done' must be pred [T, N]");
    b.done = static_cast<const u8*>(done.untyped_data());
    const auto shape = ids.dimensions();
    if (ids.element_type() != ffi::DataType::S32 || shape.size() < 1 || shape.size() > 2)
        refuse(call, "'task_ids' must be int32 [N] or [T, N], or empty");
    if (ids.element_count())
    {
        if (shape.size() == 1 ? static_cast<u64>(shape[0]) != N : (shape[0] != s[0] || shape[1] != s[1]))
            refuse(call, "'task_ids' must be int32 [N] or [T, N], or empty");
        b.task_ids = static_cast<const i32*>(ids.untyped_data());
        b.task_stride = shape.size() == 2 ? static_cast<u32>(N) : 0;
    }
    else if (rows && t.num_instances() != 1)
        refuse(call, "task_ids are required for several instances");
    const auto d = dimensions_of(call, "derived", derived, ffi::DataType::U32, 3, alignof(u64));
    const auto pd = dimensions_of(call, "prev_derived", prev_derived, ffi::DataType::U32, 3, alignof(u64));
    if (derived.element_count() || prev_derived.element_count())
    {
        if (d[0] != s[0] || d[1] != s[1] || d[2] % 2 || pd[0] != d[0] || pd[1] != d[1] || pd[2] != d[2])
            refuse(call, "derived and prev_derived must have matching widths covering the source");
        b.derived = static_cast<const u64*>(derived.untyped_data());
        b.prev_derived = static_cast<const u64*>(prev_derived.untyped_data());
    }

    b.segment = static_cast<i32*>(result_data(call, "segment", rets, 0, ffi::DataType::S32, {T, N}));
    b.reward = static_cast<f32*>(result_data(call, "reward", rets, 1, ffi::DataType::F32, {T, N}));
    b.achieved = static_cast<u8*>(result_data(call, "achieved", rets, 2, ffi::DataType::PRED, {T, N}));
    const ffi::AnyBuffer start = result(call, rets, 3);
    const u64 S = static_cast<u64>(dimensions_of(call, "seg_start", start, ffi::DataType::S32, 2)[1]);
    if (S >= u64{1} << 31)
        refuse(call, "max_segments must be below 2^31");
    out.config.max_segments = static_cast<u32>(S);
    b.seg_start = static_cast<i32*>(result_data(call, "seg_start", rets, 3, ffi::DataType::S32, {N, S}));
    b.seg_end = static_cast<i32*>(result_data(call, "seg_end", rets, 4, ffi::DataType::S32, {N, S}));
    b.seg_valid = static_cast<u8*>(result_data(call, "seg_valid", rets, 5, ffi::DataType::PRED, {N, S}));
    b.seg_template = static_cast<i32*>(result_data(call, "seg_template", rets, 6, ffi::DataType::S32, {N, S}));
    b.seg_binding = static_cast<i32*>(result_data(call, "seg_binding", rets, 7, ffi::DataType::S32,
                                                  {N, S, t.max_vars()}));
    const ffi::AnyBuffer pos = result(call, rets, 8), pos_derived = result(call, rets, 10);
    const auto halves = [&](const char* name, const ffi::AnyBuffer& x)
    {
        const u64 last = static_cast<u64>(dimensions_of(call, name, x, ffi::DataType::U32, 3, alignof(u64))[2]);
        if (last % 2)
            refuse(call, std::string("'") + name + "' must have two uint32 columns per word");
        return last;
    };
    const u64 W2 = halves("goal_pos", pos), D2 = halves("goal_pos_derived", pos_derived);
    b.words = static_cast<u32>(W2 / 2);
    b.derived_words = static_cast<u32>(D2 / 2);
    if (b.words < t.suite()->words() || b.words > b.row_words)
        refuse(call, "goal masks must have matching widths covering the template source");
    // the width of an empty window's derived words counts too: the derived goals have it
    const u64 given = d[0] == s[0] && d[1] == s[1] ? static_cast<u64>(d[2]) : 0;
    if (D2 != given || (t.needs_derived() && rows && (!b.derived || b.derived_words < t.suite()->derived_words())))
        refuse(call, "derived and prev_derived must have matching widths covering the source");
    const auto words = [&](usize i, const char* name, u64 last)
    { return static_cast<u64*>(result_data(call, name, rets, i, ffi::DataType::U32, {N, S, last}, alignof(u64))); };
    b.goal_pos = words(8, "goal_pos", W2);
    b.goal_neg = words(9, "goal_neg", W2);
    b.goal_pos_derived = words(10, "goal_pos_derived", D2);
    b.goal_neg_derived = words(11, "goal_neg_derived", D2);
    b.count = static_cast<i32*>(result_data(call, "count", rets, 12, ffi::DataType::S32, {N}));
    b.status = static_cast<u64*>(result_data(call, "status", rets, 13, ffi::DataType::U32, {2}, alignof(u64)));

    const ffi::AnyBuffer scratch = result(call, rets, 14);
    const HerScratch at = her_scratch(T, N, t.max_vars(), b.words, b.derived_words);
    if (scratch.element_type() != ffi::DataType::U8 || scratch.element_count() < at.bytes ||
        (at.bytes && reinterpret_cast<std::uintptr_t>(scratch.untyped_data()) % alignof(u64) != 0))
        refuse(call, "the scratch result is too small or not aligned");
    auto* base = static_cast<std::byte*>(scratch.untyped_data());
    b.hashes = reinterpret_cast<u64*>(base + at.hashes);
    b.prev_hashes = reinterpret_cast<u64*>(base + at.prev_hashes);
    b.work_goals = reinterpret_cast<u64*>(base + at.work_goals);
    b.ids = reinterpret_cast<i32*>(base + at.ids);
    b.matches.found = reinterpret_cast<u8*>(base + at.found);
    b.matches.binding = reinterpret_cast<i32*>(base + at.binding);
    b.matches.template_id = reinterpret_cast<i32*>(base + at.template_id);
    b.matches.count = reinterpret_cast<i32*>(base + at.match_count);
    return out;
}

ffi::Error match_cpu(CpuMatchCall* call, ffi::Dictionary, ffi::RemainingArgs ops, ffi::RemainingRets rets)
{
    return guarded(
        [&]
        {
            LiftedEntry& e = *call->entry;
            const rl::MatchBatch b = match_arrays(e, call->first, call->max_steps, ops, rets);
            ++e.cpu_calls;
            e.on_host(call->threads, [&](ThreadPool* pool) { rl::match_first(e.templates->view(), b, pool); });
        });
}

ffi::Error relabel_cpu(CpuRelabelCall* call, ffi::Dictionary, ffi::RemainingArgs ops, ffi::RemainingRets rets)
{
    return guarded(
        [&]
        {
            LiftedEntry& e = *call->entry;
            const RelabelArrays a = relabel_arrays(e, call->config, ops, rets);
            ++e.cpu_calls;
            e.on_host(call->threads, [&](ThreadPool* pool)
                      { rl::her_relabel_lifted(e.templates->view(), a.batch, a.config, pool); });
        });
}

#define MYMYR_LIFTED_BINDING .Attrs().RemainingArgs().RemainingRets()
XLA_FFI_DEFINE_HANDLER_SYMBOL(mymyr_ffi_match_first_instantiate_cpu, instantiate_match<CpuMatchCall>,
                              ffi::Ffi::BindInstantiate().Attrs());
XLA_FFI_DEFINE_HANDLER_SYMBOL(mymyr_ffi_match_first_cpu, match_cpu,
                              ffi::Ffi::Bind().Ctx<ffi::State<CpuMatchCall>>() MYMYR_LIFTED_BINDING);
XLA_FFI_DEFINE_HANDLER_SYMBOL(mymyr_ffi_her_relabel_lifted_instantiate_cpu, instantiate_relabel<CpuRelabelCall>,
                              ffi::Ffi::BindInstantiate().Attrs());
XLA_FFI_DEFINE_HANDLER_SYMBOL(mymyr_ffi_her_relabel_lifted_cpu, relabel_cpu,
                              ffi::Ffi::Bind().Ctx<ffi::State<CpuRelabelCall>>() MYMYR_LIFTED_BINDING);

#if defined(MYMYR_HAS_CUDA)
/// Uploads the templates to the call's device before XLA runs a call, or traces it into a command buffer.
template<class Call>
ffi::Error lifted_initialize(i32 ordinal, Call* call, ffi::Dictionary, ffi::RemainingArgs, ffi::RemainingRets)
{
    return guarded(
        [&]
        {
            const cuda::DeviceGuard guard(ordinal);
            (void)call->entry->device(ordinal, true);
        });
}

/// The templates of a call on stream `s`, which XLA may be capturing.
struct OnStream
{
    std::shared_ptr<LiftedEntry::Device> device;
    bool capturing = false;
    rl::MatchTemplates view;

    OnStream(LiftedEntry& e, const char* call, cudaStream_t s, int ordinal)
    {
        cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
        cuda::check(cudaStreamIsCapturing(s, &status), "cudaStreamIsCapturing");
        capturing = status != cudaStreamCaptureStatusNone;
        ++e.cuda_calls;
        if (capturing)
            ++e.captured_calls;
        device = e.device(ordinal, !capturing);
        if (!device)
            refuse(call, "the templates are not on cuda:" + std::to_string(ordinal) +
                             " (the initialize stage uploads them)");
        view = e.templates->view(static_cast<const std::byte*>(device->tables->data()));
    }
    [[nodiscard]] LiftedEntry::Device* used() const noexcept { return capturing ? nullptr : device.get(); }
};

ffi::Error match_cuda(cudaStream_t s, i32 ordinal, CudaMatchCall* call, ffi::Dictionary, ffi::RemainingArgs ops,
                      ffi::RemainingRets rets)
{
    return guarded(
        [&]
        {
            const cuda::DeviceGuard guard(ordinal);
            const cuda::CallScope scope("rl.match_first");
            LiftedEntry& e = *call->entry;
            const rl::MatchBatch b = match_arrays(e, call->first, call->max_steps, ops, rets);
            const OnStream on(e, "match_first", s, ordinal);
            const EndOfCall<const cuda::DeviceBuffer> end{on.used(), s};
            cuda::check(cuda::launch_match_first(on.view, b, s), "match_first");
        });
}

ffi::Error relabel_cuda(cudaStream_t s, i32 ordinal, CudaRelabelCall* call, ffi::Dictionary, ffi::RemainingArgs ops,
                        ffi::RemainingRets rets)
{
    return guarded(
        [&]
        {
            const cuda::DeviceGuard guard(ordinal);
            const cuda::CallScope scope("rl.her_relabel_lifted");
            LiftedEntry& e = *call->entry;
            const RelabelArrays a = relabel_arrays(e, call->config, ops, rets);
            const OnStream on(e, "her_relabel_lifted", s, ordinal);
            const EndOfCall<const cuda::DeviceBuffer> end{on.used(), s};
            cuda::check(cuda::launch_her_relabel_lifted(on.view, a.batch, a.config, s), "her_relabel_lifted");
        });
}

XLA_FFI_DEFINE_HANDLER_SYMBOL(mymyr_ffi_match_first_instantiate_cuda, instantiate_match<CudaMatchCall>,
                              ffi::Ffi::BindInstantiate().Attrs());
XLA_FFI_DEFINE_HANDLER_SYMBOL(mymyr_ffi_match_first_initialize_cuda, lifted_initialize<CudaMatchCall>,
                              ffi::Ffi::BindInitialize().Ctx<ffi::DeviceOrdinal>().Ctx<ffi::State<CudaMatchCall>>()
                                  MYMYR_LIFTED_BINDING);
// Kernels on XLA's stream, with XLA's scratch: compatible with command buffers.
XLA_FFI_DEFINE_HANDLER_SYMBOL(mymyr_ffi_match_first_cuda, match_cuda,
                              ffi::Ffi::Bind()
                                  .Ctx<ffi::PlatformStream<cudaStream_t>>()
                                  .Ctx<ffi::DeviceOrdinal>()
                                  .Ctx<ffi::State<CudaMatchCall>>() MYMYR_LIFTED_BINDING,
                              {ffi::Traits::kCmdBufferCompatible});
XLA_FFI_DEFINE_HANDLER_SYMBOL(mymyr_ffi_her_relabel_lifted_instantiate_cuda, instantiate_relabel<CudaRelabelCall>,
                              ffi::Ffi::BindInstantiate().Attrs());
XLA_FFI_DEFINE_HANDLER_SYMBOL(mymyr_ffi_her_relabel_lifted_initialize_cuda, lifted_initialize<CudaRelabelCall>,
                              ffi::Ffi::BindInitialize().Ctx<ffi::DeviceOrdinal>().Ctx<ffi::State<CudaRelabelCall>>()
                                  MYMYR_LIFTED_BINDING);
XLA_FFI_DEFINE_HANDLER_SYMBOL(mymyr_ffi_her_relabel_lifted_cuda, relabel_cuda,
                              ffi::Ffi::Bind()
                                  .Ctx<ffi::PlatformStream<cudaStream_t>>()
                                  .Ctx<ffi::DeviceOrdinal>()
                                  .Ctx<ffi::State<CudaRelabelCall>>() MYMYR_LIFTED_BINDING,
                              {ffi::Traits::kCmdBufferCompatible});
#endif  // MYMYR_HAS_CUDA
#undef MYMYR_LIFTED_BINDING
#endif  // MYMYR_HAS_XLA_FFI

/// A target: its name, platform, handlers per execution stage and whether XLA may trace its calls into command buffers
/// (as rl_jax_bindings.cpp's ffi_targets()).
using Target = std::tuple<std::string, std::string, std::map<std::string, nb::capsule>, bool>;

std::vector<Target> ffi_targets()
{
    std::vector<Target> out;
#if defined(MYMYR_HAS_XLA_FFI)
    const auto add = [&](const char* name, const char* platform, XLA_FFI_Handler* instantiate,
                         XLA_FFI_Handler* initialize, XLA_FFI_Handler* execute)
    {
        std::map<std::string, nb::capsule> stages;
        const auto capsule = [&](const char* stage, XLA_FFI_Handler* f)
        {
            if (f)
                stages.emplace(stage, nb::capsule(reinterpret_cast<void*>(f), "xla._CUSTOM_CALL_TARGET"));
        };
        capsule("instantiate", instantiate);
        capsule("initialize", initialize);
        capsule("execute", execute);
        out.emplace_back(name, platform, std::move(stages), platform == std::string("CUDA"));
    };
    add("mymyr_match_first", "cpu", mymyr_ffi_match_first_instantiate_cpu, nullptr, mymyr_ffi_match_first_cpu);
    add("mymyr_her_relabel_lifted", "cpu", mymyr_ffi_her_relabel_lifted_instantiate_cpu, nullptr,
        mymyr_ffi_her_relabel_lifted_cpu);
#if defined(MYMYR_HAS_CUDA)
    add("mymyr_match_first", "CUDA", mymyr_ffi_match_first_instantiate_cuda, mymyr_ffi_match_first_initialize_cuda,
        mymyr_ffi_match_first_cuda);
    add("mymyr_her_relabel_lifted", "CUDA", mymyr_ffi_her_relabel_lifted_instantiate_cuda,
        mymyr_ffi_her_relabel_lifted_initialize_cuda, mymyr_ffi_her_relabel_lifted_cuda);
#endif
#endif
    return out;
}

using TypeRegistration = std::tuple<std::string, std::string, std::map<std::string, nb::capsule>>;

std::vector<TypeRegistration> ffi_types()
{
    std::vector<TypeRegistration> out;
#if defined(MYMYR_HAS_XLA_FFI)
    const auto add = [&](const char* name, const char* platform, ffi::TypeId& id, const ffi::TypeInfo& info)
    {
        std::map<std::string, nb::capsule> registration;
        registration.emplace("type_id", nb::capsule(static_cast<void*>(&id), "xla._CUSTOM_CALL_TYPE_ID"));
        registration.emplace("type_info", nb::capsule(const_cast<ffi::TypeInfo*>(&info), "xla._CUSTOM_CALL_TYPE_INFO"));
        out.emplace_back(name, platform, std::move(registration));
    };
    add("mymyr_match_first_call", "cpu", CpuMatchCall::id, k_match_call_info<0>);
    add("mymyr_her_relabel_lifted_call", "cpu", CpuRelabelCall::id, k_relabel_call_info<0>);
#if defined(MYMYR_HAS_CUDA)
    add("mymyr_match_first_call", "CUDA", CudaMatchCall::id, k_match_call_info<1>);
    add("mymyr_her_relabel_lifted_call", "CUDA", CudaRelabelCall::id, k_relabel_call_info<1>);
#endif
#endif
    return out;
}
}  // namespace

void bind_rl_lifted_jax(nb::module_& parent)
{
    nb::module_ m = parent.def_submodule("_rl_lifted_jax",
                                         "XLA FFI targets of lifted matching and relabelling (mymyr.rl.jax)");
    nb::class_<PyLiftedTemplates>(m, "LiftedTemplates",
                                  "GoalTemplates registered for the XLA FFI targets mymyr_match_first and "
                                  "mymyr_her_relabel_lifted: their calls carry `handle`.")
        .def("__init__", [](PyLiftedTemplates* self, Arg<ann::GoalTemplates> templates)
             { new (self) PyLiftedTemplates(templates); }, "templates"_a)
        .def_prop_ro("handle", &PyLiftedTemplates::handle, "The FFI attribute `handle` of these templates' calls.")
        .def_prop_ro("words", [](const PyLiftedTemplates& r) { return r.entry().templates->suite()->words(); })
        .def_prop_ro("derived_words",
                     [](const PyLiftedTemplates& r) { return r.entry().templates->suite()->derived_words(); })
        .def_prop_ro("numeric_words",
                     [](const PyLiftedTemplates& r) { return r.entry().templates->suite()->numeric_words(); })
        .def_prop_ro("num_instances", [](const PyLiftedTemplates& r) { return r.entry().templates->num_instances(); })
        .def_prop_ro("max_vars", [](const PyLiftedTemplates& r) { return r.entry().templates->max_vars(); })
        .def_prop_ro("capacity", [](const PyLiftedTemplates& r) { return r.entry().templates->capacity(); })
        .def_prop_ro("needs_derived", [](const PyLiftedTemplates& r) { return r.entry().templates->needs_derived(); })
        .def(
            "scratch_bytes",
            [](const PyLiftedTemplates& r, u64 steps, u64 envs, u64 words, u64 derived_words)
            { return her_scratch(steps, envs, r.entry().templates->max_vars(), words, derived_words).bytes; },
            "steps"_a, "envs"_a, "words"_a, "derived_words"_a, "The scratch of a relabelling of these shapes.")
        .def_prop_ro("cpu_calls", [](const PyLiftedTemplates& r) { return r.entry().cpu_calls.load(); },
                     "The calls run on the CPU so far.")
        .def_prop_ro("cuda_calls", [](const PyLiftedTemplates& r) { return r.entry().cuda_calls.load(); },
                     "The calls enqueued on CUDA devices so far (a replay of a command buffer enqueues none).")
        .def_prop_ro("captured_calls", [](const PyLiftedTemplates& r) { return r.entry().captured_calls.load(); },
                     "Those of cuda_calls that XLA traced into command buffers.")
        .def_prop_ro(
            "devices",
            [](const PyLiftedTemplates& r)
            {
                std::vector<int> out;
#if defined(MYMYR_HAS_CUDA)
                std::lock_guard lock(r.entry().devices_mutex);
                for (const auto& [ordinal, device] : r.entry().devices)
                    out.push_back(ordinal);
#else
                (void)r;
#endif
                return out;
            },
            "The CUDA devices that hold the templates.");
    m.def("ffi_targets", &ffi_targets,
          "The XLA FFI handlers as (target name, platform, {stage: capsule}, command-buffer compatible) for "
          "jax.ffi.register_ffi_target; empty without the XLA FFI headers.");
    m.def("ffi_types", &ffi_types,
          "The FFI state types as (name, platform, {'type_id': capsule, 'type_info': capsule}) for "
          "jax.ffi.register_ffi_type.");
}
}  // namespace mymyr::python
