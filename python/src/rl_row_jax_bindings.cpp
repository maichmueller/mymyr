// mymyr._core._rl_rows_jax: the XLA FFI targets of the functions of state rows and of the action masks (mymyr.rl.jax).
//   RowGoals(table)               a TaskSuite, a TaskTable or a Task registered for the targets below: `handle` is the
//                                 FFI attribute of its calls
//   RowCosts(table)               the same for the step costs of mymyr_action_costs
//   ActionMasks(table)            the same for the masks of mymyr_action_masks
//   ffi_targets(), ffi_types()    the XLA FFI handlers and the state types, for jax.ffi.register_ffi_target and
//                                 jax.ffi.register_ffi_type (empty without the XLA FFI headers)
//
// The target mymyr_row_goals (typed XLA FFI; CPU: rl::row_goals, CUDA: cuda::RowGoals on XLA's stream). Every array is
// XLA's: the handlers allocate no output.
//   operands    states uint32 [N, 2 RW] (the u64 words of each row as uint32 halves, low word first); task_ids int32
//               [N] (or [0]: a table of one); goal_pos and goal_neg uint32 [M, 2 GW], M = N or M = 1 (one goal for
//               every row), or [0, 0]: the goals of the rows' instances
//   attributes  handle; what (int64): 0 whether the rows satisfy their goals, 1 their goal counts, 2 their status alone
//   results     the value (bool [N], int32 [N], or bool [0] for the status alone); status uint8 [N]; and, where
//               RowGoals.scratch_bytes(N) is not 0 and the call needs the goals of instances, on CUDA a uint8 scratch
//               of at least that size (the CPU ignores it)
// An invalid row gets its marker value and its status bits on both platforms (rl/row_status.hpp).
//
// The target mymyr_row_goals_sync takes the same arrays without a scratch. It evaluates the goals of a table whose
// axioms the device cannot run (RowGoals.host_axioms) on the host, which waits for the device, so XLA runs it outside
// command buffers.
//
// The targets mymyr_action_costs and mymyr_action_costs_sync (CPU: rl::StepCosts, CUDA: cuda::RowCosts) give the step
// costs of actions that start in state rows:
//   operands    states uint32 [N, 2 RW]; task_ids int32 [N] or [0]; schema int32 [M]; binding int32 [M, L]; parent
//               int32 [M], or [0]: action i is of state i / (M / N)
//   attributes  handle
//   results     cost float32 [M]: NaN for an action that the host function refuses
// The first target is for costs that do not depend on the state, one kernel on CUDA. The second is for the others,
// which the host evaluates: it waits for the device, so XLA runs it outside command buffers.
//
// The targets mymyr_action_masks and mymyr_action_masks_sync (CPU: rl/masks.hpp, CUDA: cuda::DeviceMasks) give the
// action masks of state rows:
//   operands    states uint32 [N, 2 RW]; task_ids int32 [N] or [0]; schema int32 [N] (or [0]: the schema masks, which
//               take none); labels int32 [N, L] (the prefix of the object masks, the binding of is_applicable) or
//               [0, 0]
//   attributes  handle; kind (int64): 0 applicable schemas, 1 applicable objects, 2 applicability; depth (int64)
//   results     mask pred [N, S], [N, O] or [N]; status int32 []; on CUDA, for the first two kinds, a uint32 scratch
//               [N, 2 V] (ActionMasks.view_words)
// The status is 0 on the CPU, where the call raises the host function's errors. The first target runs the device's
// kernels, which report errors as status bits and wait for nothing. The second is for the suites they do not run
// (ActionMasks.host): the host evaluates the masks, so XLA runs it outside command buffers.
//
// State and lifetime: the instantiate stage looks the handle up once and keeps the entry as the call's state, which XLA
// destroys with the executable: a compiled function works on after its table is gone. The initialize stage uploads the
// goals to the call's device once, and the execute stage enqueues kernels alone.

#include "device_hooks.hpp"
#include "ffi_registry.hpp"
#include "py_row_heuristic.hpp"
#include "py_table.hpp"
#include "typing.hpp"

#include "mymyr/rl/masks.hpp"
#include "mymyr/rl/row_goals.hpp"
#include "mymyr/rl/row_heuristic.hpp"
#include "mymyr/rl/step_costs.hpp"
#include "mymyr/rl/task_arrays.hpp"

#if defined(MYMYR_HAS_CUDA)
#include "capture_scope.hpp"
#include "completed_release.hpp"
#include "deferred_release.hpp"
#include "mask_call.hpp"
#include "mymyr/cuda/masks.hpp"
#include "mymyr/cuda/row_costs.hpp"
#include "mymyr/cuda/row_goals.hpp"
#include "mymyr/cuda/row_heuristics.hpp"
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
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace mymyr::python
{
using namespace nb::literals;

namespace
{
#if defined(MYMYR_HAS_CUDA)
/// The tables of a registration on one CUDA device, which XLA's streams read.
template<class Tables>
struct DeviceTables
{
    cuda::ContextPtr ctx;
    std::shared_ptr<const Tables> tables;
    std::mutex mutex;
    std::vector<std::unique_ptr<cuda::Event>> last_uses;  // the ends of the calls outside captures
    std::atomic<bool> failed{false};

    DeviceTables() = default;
    DeviceTables(const DeviceTables&) = delete;
    DeviceTables& operator=(const DeviceTables&) = delete;

    /// The end of a call on `s`: XLA may destroy the stream before the tables go.
    void record(cudaStream_t s) noexcept
    {
        try
        {
            std::lock_guard lock(mutex);
            const cuda::detail::RelaxedCaptureScope capture_mode;
            std::erase_if(last_uses, [](const auto& e) { return e->done(); });
            auto end = std::make_unique<cuda::Event>();
            end->record(s);
            last_uses.push_back(std::move(end));
        }
        catch (...)
        {
            failed.store(true);
        }
    }

    /// The tables on their way to the worker that frees them.
    struct Retiring
    {
        cuda::ContextPtr ctx;
        std::shared_ptr<const Tables> tables;

        Retiring() = default;
        Retiring(const Retiring&) = delete;
        Retiring& operator=(const Retiring&) = delete;
        void keep() noexcept { (void)new std::shared_ptr<const Tables>(std::move(tables)); }
        ~Retiring()
        {
            try
            {
                cuda::detail::release_completed(ctx, tables);
            }
            catch (...)
            {
                keep();
            }
        }
    };

    /// Gives the tables up without waiting: a worker frees them after the recorded calls. (Command buffers that
    /// captured them have ended: XLA keeps an executable until its runs are complete.) On a device that has failed,
    /// or that is gone at the end of the process, their memory stays allocated.
    ~DeviceTables()
    {
        if (!tables)
            return;
        const Detached detached;
        const cuda::detail::RelaxedCaptureScope capture_mode;
        const auto retiring = std::make_shared<Retiring>();
        retiring->ctx = ctx;
        retiring->tables = std::move(tables);
        try
        {
            if (failed.load())
                throw std::runtime_error("mymyr: a call of a row target failed on the device");
            const cuda::DeviceGuard guard(ctx->device());
            for (const auto& end : last_uses)
                end->wait_on(ctx->stream());
            cuda::detail::release_after(ctx, retiring);
        }
        catch (...)
        {
            retiring->keep();
        }
    }
};

/// Records the end of an execute on its stream, outside captures.
template<class Tables>
struct EndOfCall
{
    DeviceTables<Tables>* device;
    cudaStream_t s;
    ~EndOfCall()
    {
        if (device)
            device->record(s);
    }
};
#endif

/// A registered suite, and its goals on each CUDA device that a call ran on.
struct RowsEntry : FfiEntry
{
    rl::TaskSuitePtr suite;
    std::atomic<u64> cpu_calls{0}, cuda_calls{0}, captured_calls{0};
#if defined(MYMYR_HAS_CUDA)
    std::string host_axioms;          // cuda::RowGoals::unsupported
    cuda::RowGoals::Scratch scratch;  // of a call under the goals of instances

    using Device = DeviceTables<cuda::RowGoals>;
    std::mutex devices_mutex;
    std::map<int, std::shared_ptr<Device>> devices;

    /// The goals on device `ordinal`. With `create` they are uploaded if no call has done so, which allocates and
    /// waits: outside a capture. Without it null for a device that does not have them.
    std::shared_ptr<Device> device(int ordinal, bool create)
    {
        std::lock_guard lock(devices_mutex);
        const auto it = devices.find(ordinal);
        if (it != devices.end() || !create)
            return it == devices.end() ? nullptr : it->second;
        const cuda::PassiveWaits constructing;
        const cuda::detail::RelaxedCaptureScope capture_mode;
        auto made = std::make_shared<Device>();
        made->ctx = cuda::DeviceContext::create(ordinal);
        made->tables = std::make_shared<const cuda::RowGoals>(made->ctx, suite);
        devices.emplace(ordinal, made);
        return made;
    }
#endif

    explicit RowsEntry(rl::TaskSuitePtr s) : suite(std::move(s))
    {
#if defined(MYMYR_HAS_CUDA)
        host_axioms = cuda::RowGoals::unsupported(*suite);
        scratch = cuda::RowGoals::scratch(*suite);
#endif
    }
};
using EntryPtr = std::shared_ptr<RowsEntry>;

/// The registration of a table (Python): the registry holds its entry while this object lives.
class PyRowGoals
{
public:
    explicit PyRowGoals(SuiteArg table) : m_entry(std::make_shared<RowsEntry>(suite_of(table).suite))
    {
        m_handle = ffi_registry().add(m_entry);
    }
    ~PyRowGoals() { ffi_registry().remove(m_handle); }
    PyRowGoals(const PyRowGoals&) = delete;
    PyRowGoals& operator=(const PyRowGoals&) = delete;

    [[nodiscard]] i64 handle() const noexcept { return m_handle; }
    [[nodiscard]] RowsEntry& entry() const noexcept { return *m_entry; }

private:
    EntryPtr m_entry;
    i64 m_handle = 0;
};

/// The step costs of a registered suite, and their device objects on each CUDA device that a call ran on.
struct CostsEntry : FfiEntry
{
    rl::TaskSuitePtr suite;
    std::shared_ptr<const rl::StepCosts> costs;
    std::atomic<u64> cpu_calls{0}, cuda_calls{0}, captured_calls{0};
#if defined(MYMYR_HAS_CUDA)
    using Device = DeviceTables<cuda::RowCosts>;
    std::mutex devices_mutex;
    std::map<int, std::shared_ptr<Device>> devices;

    /// The programs on device `ordinal`, as RowsEntry::device gives its goals.
    std::shared_ptr<Device> device(int ordinal, bool create)
    {
        std::lock_guard lock(devices_mutex);
        const auto it = devices.find(ordinal);
        if (it != devices.end() || !create)
            return it == devices.end() ? nullptr : it->second;
        const cuda::PassiveWaits constructing;
        const cuda::detail::RelaxedCaptureScope capture_mode;
        auto made = std::make_shared<Device>();
        made->ctx = cuda::DeviceContext::create(ordinal);
        made->tables = std::make_shared<const cuda::RowCosts>(made->ctx, suite, costs);
        devices.emplace(ordinal, made);
        return made;
    }
#endif
};
using CostsEntryPtr = std::shared_ptr<CostsEntry>;

/// The registration of a table's step costs (Python): the registry holds its entry while this object lives.
class PyRowCosts
{
public:
    explicit PyRowCosts(SuiteArg table) : m_entry(std::make_shared<CostsEntry>())
    {
        const SuiteRef ref = suite_of(table);
        m_entry->suite = ref.suite;
        m_entry->costs = ref.step_costs();
        m_handle = ffi_registry().add(m_entry);
    }
    ~PyRowCosts() { ffi_registry().remove(m_handle); }
    PyRowCosts(const PyRowCosts&) = delete;
    PyRowCosts& operator=(const PyRowCosts&) = delete;

    [[nodiscard]] i64 handle() const noexcept { return m_handle; }
    [[nodiscard]] CostsEntry& entry() const noexcept { return *m_entry; }

private:
    CostsEntryPtr m_entry;
    i64 m_handle = 0;
};

/// A registered RowHeuristic: the registry holds the heuristic while the registration lives.
struct HeuristicEntry : FfiEntry
{
    std::shared_ptr<const rl::RowHeuristic> heuristic;
    std::shared_ptr<RowHeuristicDevices> counters;  // of the RowHeuristic: what its uploads add to
    std::atomic<u64> cpu_calls{0}, cuda_calls{0}, captured_calls{0};
#if defined(MYMYR_HAS_CUDA)
    using Device = DeviceTables<cuda::RowHeuristics>;
    std::mutex devices_mutex;
    std::map<int, std::shared_ptr<Device>> devices;

    /// The tables on device `ordinal`, as RowsEntry::device gives its goals.
    std::shared_ptr<Device> device(int ordinal, bool create)
    {
        std::lock_guard lock(devices_mutex);
        const auto it = devices.find(ordinal);
        if (it != devices.end() || !create)
            return it == devices.end() ? nullptr : it->second;
        const cuda::PassiveWaits constructing;
        const cuda::detail::RelaxedCaptureScope capture_mode;
        auto made = std::make_shared<Device>();
        made->ctx = cuda::DeviceContext::create(ordinal);
        made->tables = std::make_shared<const cuda::RowHeuristics>(made->ctx, heuristic);
        {
            std::lock_guard count(counters->mutex);
            counters->device_bytes += made->tables->device_bytes();
            counters->launch_classes = made->tables->launch_classes();
        }
        devices.emplace(ordinal, made);
        return made;
    }
#endif
};
using HeuristicEntryPtr = std::shared_ptr<HeuristicEntry>;

/// The registration of a RowHeuristic for the target mymyr_row_heuristic (Python).
class PyRowHeuristicFfi
{
public:
    explicit PyRowHeuristicFfi(const PyRowHeuristic& h) : m_entry(std::make_shared<HeuristicEntry>())
    {
        m_entry->heuristic = h.h;
        m_entry->counters = h.devices;
        m_handle = ffi_registry().add(m_entry);
    }
    ~PyRowHeuristicFfi() { ffi_registry().remove(m_handle); }
    PyRowHeuristicFfi(const PyRowHeuristicFfi&) = delete;
    PyRowHeuristicFfi& operator=(const PyRowHeuristicFfi&) = delete;

    [[nodiscard]] i64 handle() const noexcept { return m_handle; }
    [[nodiscard]] HeuristicEntry& entry() const noexcept { return *m_entry; }

private:
    HeuristicEntryPtr m_entry;
    i64 m_handle = 0;
};

/// A registered suite for the action masks, and its device masks on each CUDA device that a call ran on.
struct MasksEntry : FfiEntry
{
    rl::TaskSuitePtr suite;
    u64 view_words = 1;  // of the device masks' scratch, per row
    std::string host;    // cuda::DeviceMasks::unsupported
    std::atomic<u64> cpu_calls{0}, cuda_calls{0}, captured_calls{0};
#if defined(MYMYR_HAS_CUDA)
    using Device = DeviceTables<cuda::DeviceMasks>;
    std::mutex devices_mutex;
    std::map<int, std::shared_ptr<Device>> devices;

    /// The masks on device `ordinal`, as RowsEntry::device gives its goals.
    std::shared_ptr<Device> device(int ordinal, bool create)
    {
        std::lock_guard lock(devices_mutex);
        const auto it = devices.find(ordinal);
        if (it != devices.end() || !create)
            return it == devices.end() ? nullptr : it->second;
        const cuda::PassiveWaits constructing;
        const cuda::detail::RelaxedCaptureScope capture_mode;
        auto made = std::make_shared<Device>();
        made->ctx = cuda::DeviceContext::create(ordinal);
        made->tables = std::make_shared<const cuda::DeviceMasks>(made->ctx, suite);
        devices.emplace(ordinal, made);
        return made;
    }
#endif

    explicit MasksEntry(rl::TaskSuitePtr s) : suite(std::move(s))
    {
#if defined(MYMYR_HAS_CUDA)
        host = cuda::DeviceMasks::unsupported(*suite);
        for (u32 g = 0; host.empty() && g < suite->size(); ++g)
            view_words = std::max(view_words,
                                  u64{rl::device_view_rows(*suite->task(g))} * suite->task(g)->compiled().ow);
#endif
    }
};
using MasksEntryPtr = std::shared_ptr<MasksEntry>;

/// The registration of a table's action masks (Python): the registry holds its entry while this object lives.
class PyActionMasks
{
public:
    explicit PyActionMasks(SuiteArg table) : m_entry(std::make_shared<MasksEntry>(suite_of(table).suite))
    {
        m_handle = ffi_registry().add(m_entry);
    }
    ~PyActionMasks() { ffi_registry().remove(m_handle); }
    PyActionMasks(const PyActionMasks&) = delete;
    PyActionMasks& operator=(const PyActionMasks&) = delete;

    [[nodiscard]] i64 handle() const noexcept { return m_handle; }
    [[nodiscard]] MasksEntry& entry() const noexcept { return *m_entry; }

private:
    MasksEntryPtr m_entry;
    i64 m_handle = 0;
};

#if defined(MYMYR_HAS_XLA_FFI)
namespace ffi = xla::ffi;

/// What a call gives besides the status (its attribute `what`).
enum class What : i64
{
    Holds,
    Count,
    Status,
};

/// The state of one call site of an executable. Each platform's XLA runtime assigns its own type ids: 0 CPU, 1 CUDA.
template<int Platform>
struct RowGoalsCall
{
    static ffi::TypeId id;
    EntryPtr entry;
    What what = What::Holds;
};
template<int Platform>
ffi::TypeId RowGoalsCall<Platform>::id = {};
template<int Platform>
constexpr ffi::TypeInfo k_call_info = ffi::MakeTypeInfo<RowGoalsCall<Platform>>();
using CpuCall = RowGoalsCall<0>;
using CudaCall = RowGoalsCall<1>;

[[noreturn]] void fail(const std::string& msg) { throw std::invalid_argument("mymyr: row goals: " + msg); }

template<class Call>
ffi::ErrorOr<std::unique_ptr<Call>> instantiate(ffi::Dictionary attrs)
{
    const auto handle = attrs.get<i64>("handle"), what = attrs.get<i64>("what");
    if (!handle.has_value() || !what.has_value() || what.value() < 0 || what.value() > static_cast<i64>(What::Status))
        return ffi::Error::InvalidArgument("mymyr: row goals: a call needs its 'handle' and its 'what' (0, 1 or 2)");
    auto call = std::make_unique<Call>();
    call->entry = ffi_registry().find_as<RowsEntry>(handle.value());
    if (!call->entry)
        return ffi::Error::InvalidArgument(
            "mymyr: row goals: no table is registered under handle " + std::to_string(handle.value()) +
            " (it was collected; keep the table alive until its functions are compiled)");
    call->what = static_cast<What>(what.value());
    return call;
}

/// Rows of u64 words: uint32 [rows, 2 words].
struct Rows
{
    const u64* data = nullptr;
    u64 rows = 0;
    u32 words = 0;
};

/// The arrays of a call.
struct Arrays
{
    Rows states, pos, neg;
    const i32* ids = nullptr;
    bool masks = false;
    rl::RowGoalOutputs out;
    void* scratch = nullptr;
    u64 scratch_bytes = 0;
};

Arrays arrays_of(const RowsEntry& e, What what, const ffi::RemainingArgs& ops, const ffi::RemainingRets& rets)
{
    if (ops.size() != 4 || rets.size() < 2 || rets.size() > 3)
        fail("a call has 4 operands and 2 results, or 3 with a scratch");
    const auto rows = [&](usize i, const char* name)
    {
        const auto b = ops.get<ffi::AnyBuffer>(i);
        if (!b.has_value() || b->element_type() != ffi::DataType::U32 || b->dimensions().size() != 2 ||
            b->dimensions()[1] % 2 != 0)
            fail(std::string("'") + name + "' must be uint32 [rows, 2 words]");
        if (b->element_count() && reinterpret_cast<std::uintptr_t>(b->untyped_data()) % alignof(u64) != 0)
            fail(std::string("'") + name + "' is not 8-byte aligned");
        return Rows{static_cast<const u64*>(b->untyped_data()), static_cast<u64>(b->dimensions()[0]),
                    static_cast<u32>(b->dimensions()[1] / 2)};
    };
    Arrays a;
    a.states = rows(0, "states");
    if (a.states.words < e.suite->numeric_words())
        fail("'states' must have two uint32 columns per word of a state row");
    const auto ids = ops.get<ffi::AnyBuffer>(1);
    if (!ids.has_value() || ids->element_type() != ffi::DataType::S32 ||
        (ids->element_count() && ids->element_count() != a.states.rows))
        fail("'task_ids' must be int32 [rows] or empty");
    a.ids = ids->element_count() ? static_cast<const i32*>(ids->untyped_data()) : nullptr;
    a.pos = rows(2, "goal_pos");
    a.neg = rows(3, "goal_neg");
    if (a.pos.rows != a.neg.rows || a.pos.words != a.neg.words)
        fail("the goal masks have different shapes");
    a.masks = a.pos.rows != 0;
    const auto result = [&](usize i, const char* name, ffi::DataType type, u64 count) -> void*
    {
        const auto b = rets.get<ffi::AnyBuffer>(i);
        if (!b.has_value() || (**b).element_type() != type || (**b).element_count() != count)
            fail(std::string("the result '") + name + "' has the wrong type or shape");
        return (**b).untyped_data();
    };
    void* value = result(0, "value", what == What::Count ? ffi::DataType::S32 : ffi::DataType::PRED,
                         what == What::Status ? 0 : a.states.rows);
    if (what == What::Holds)
        a.out.holds = static_cast<u8*>(value);
    if (what == What::Count)
        a.out.count = static_cast<i32*>(value);
    a.out.status = static_cast<u8*>(result(1, "status", ffi::DataType::U8, a.states.rows));
    if (rets.size() == 3)
    {
        const auto b = rets.get<ffi::AnyBuffer>(2);
        if (!b.has_value() || (**b).element_type() != ffi::DataType::U8)
            fail("the result 'scratch' must be uint8");
        a.scratch = (**b).untyped_data();
        a.scratch_bytes = (**b).element_count();
    }
    return a;
}

ffi::Error row_goals_cpu(CpuCall* call, ffi::Dictionary, ffi::RemainingArgs ops, ffi::RemainingRets rets)
{
    return guarded(
        [&]
        {
            RowsEntry& e = *call->entry;
            const Arrays a = arrays_of(e, call->what, ops, rets);
            ++e.cpu_calls;
            if (a.states.rows == 0)
                return;
            const u32 numbers = e.suite->numeric_words();
            const rl::RowGoalMasks masks{{a.pos.data, a.pos.rows, a.pos.words}, {a.neg.data, a.neg.rows, a.neg.words}};
            rl::row_goals(*e.suite, {a.states.data, a.states.rows, a.states.words - numbers, 0, numbers}, a.ids,
                          a.masks ? &masks : nullptr, a.out, rl::Invalid::Mark, nullptr, "row goals");
        });
}

#define MYMYR_ROW_GOALS_BINDING .Attrs().RemainingArgs().RemainingRets()
XLA_FFI_DEFINE_HANDLER_SYMBOL(mymyr_ffi_row_goals_instantiate_cpu, instantiate<CpuCall>,
                              ffi::Ffi::BindInstantiate().Attrs());
XLA_FFI_DEFINE_HANDLER_SYMBOL(mymyr_ffi_row_goals_cpu, row_goals_cpu,
                              ffi::Ffi::Bind().Ctx<ffi::State<CpuCall>>() MYMYR_ROW_GOALS_BINDING);

/// The state of one call site of mymyr_action_costs.
template<int Platform>
struct CostsCall
{
    static ffi::TypeId id;
    CostsEntryPtr entry;
};
template<int Platform>
ffi::TypeId CostsCall<Platform>::id = {};
template<int Platform>
constexpr ffi::TypeInfo k_costs_call_info = ffi::MakeTypeInfo<CostsCall<Platform>>();
using CpuCostsCall = CostsCall<0>;
using CudaCostsCall = CostsCall<1>;

template<class Call>
ffi::ErrorOr<std::unique_ptr<Call>> instantiate_costs(ffi::Dictionary attrs)
{
    const auto handle = attrs.get<i64>("handle");
    if (!handle.has_value())
        return ffi::Error::InvalidArgument("mymyr: action costs: a call needs its 'handle'");
    auto call = std::make_unique<Call>();
    call->entry = ffi_registry().find_as<CostsEntry>(handle.value());
    if (!call->entry)
        return ffi::Error::InvalidArgument(
            "mymyr: action costs: no table is registered under handle " + std::to_string(handle.value()) +
            " (it was collected; keep the table alive until its functions are compiled)");
    return call;
}

/// The arrays of a call of mymyr_action_costs; `states.words` are the atom words of a row.
struct CostsArrays
{
    rl::StateBatchView states;
    const i32* ids = nullptr;
    rl::ActionLabels labels;
    f32* cost = nullptr;
};

CostsArrays costs_arrays(const CostsEntry& e, const ffi::RemainingArgs& ops, const ffi::RemainingRets& rets)
{
    const auto refuse = [](const std::string& why) { throw std::invalid_argument("mymyr: action costs: " + why); };
    if (ops.size() != 5 || rets.size() != 1)
        refuse("a call has 5 operands and 1 result");
    const auto states = ops.get<ffi::AnyBuffer>(0);
    if (!states.has_value() || states->element_type() != ffi::DataType::U32 || states->dimensions().size() != 2 ||
        states->dimensions()[1] % 2 != 0)
        refuse("'states' must be uint32 [rows, 2 words]");
    if (states->element_count() && reinterpret_cast<std::uintptr_t>(states->untyped_data()) % alignof(u64) != 0)
        refuse("'states' is not 8-byte aligned");
    CostsArrays a;
    a.states = {static_cast<const u64*>(states->untyped_data()), static_cast<u64>(states->dimensions()[0]),
                static_cast<u32>(states->dimensions()[1] / 2), 0, 0};
    const u32 numbers = e.suite->numeric_words();
    if (a.states.words < numbers)
        refuse("'states' must have two uint32 columns per word of a row");
    a.states.words -= numbers;
    a.states.numeric_words = numbers;
    const auto ints = [&](usize i, const char* name, usize ndim)
    {
        const auto b = ops.get<ffi::AnyBuffer>(i);
        if (!b.has_value() || b->element_type() != ffi::DataType::S32 || b->dimensions().size() != ndim)
            refuse(std::string("'") + name + "' must be an int32 array of " + std::to_string(ndim) + " dimensions");
        return *b;
    };
    const auto ids = ints(1, "task_ids", 1), schema = ints(2, "schema", 1), binding = ints(3, "binding", 2),
               parent = ints(4, "parent", 1);
    const u64 count = schema.element_count();
    if (ids.element_count() && ids.element_count() != a.states.rows)
        refuse("'task_ids' must be int32 [rows] or empty");
    if (static_cast<u64>(binding.dimensions()[0]) != count || (parent.element_count() && parent.element_count() != count))
        refuse("'binding' and 'parent' must have one row per action");
    a.ids = ids.element_count() ? static_cast<const i32*>(ids.untyped_data()) : nullptr;
    a.labels = {parent.element_count() ? static_cast<const i32*>(parent.untyped_data()) : nullptr,
                static_cast<const i32*>(schema.untyped_data()), static_cast<const i32*>(binding.untyped_data()), count,
                static_cast<u32>(binding.dimensions()[1])};
    const auto cost = rets.get<ffi::AnyBuffer>(0);
    if (!cost.has_value() || (**cost).element_type() != ffi::DataType::F32 || (**cost).element_count() != count)
        refuse("the result must be float32 [actions]");
    a.cost = static_cast<f32*>((**cost).untyped_data());
    return a;
}

ffi::Error action_costs_cpu(CpuCostsCall* call, ffi::Dictionary, ffi::RemainingArgs ops, ffi::RemainingRets rets)
{
    return guarded(
        [&]
        {
            CostsEntry& e = *call->entry;
            const CostsArrays a = costs_arrays(e, ops, rets);
            ++e.cpu_calls;
            e.costs->actions(a.states, a.ids, a.labels, a.cost, rl::Invalid::Mark);
        });
}

XLA_FFI_DEFINE_HANDLER_SYMBOL(mymyr_ffi_action_costs_instantiate_cpu, instantiate_costs<CpuCostsCall>,
                              ffi::Ffi::BindInstantiate().Attrs());
XLA_FFI_DEFINE_HANDLER_SYMBOL(mymyr_ffi_action_costs_cpu, action_costs_cpu,
                              ffi::Ffi::Bind().Ctx<ffi::State<CpuCostsCall>>() MYMYR_ROW_GOALS_BINDING);

/// The state of one call site of mymyr_row_heuristic.
template<int Platform>
struct HeuristicCall
{
    static ffi::TypeId id;
    HeuristicEntryPtr entry;
};
template<int Platform>
ffi::TypeId HeuristicCall<Platform>::id = {};
template<int Platform>
constexpr ffi::TypeInfo k_heuristic_call_info = ffi::MakeTypeInfo<HeuristicCall<Platform>>();
using CpuHeuristicCall = HeuristicCall<0>;
using CudaHeuristicCall = HeuristicCall<1>;

template<class Call>
ffi::ErrorOr<std::unique_ptr<Call>> instantiate_heuristic(ffi::Dictionary attrs)
{
    const auto handle = attrs.get<i64>("handle");
    if (!handle.has_value())
        return ffi::Error::InvalidArgument("mymyr: row heuristic: a call needs its 'handle'");
    auto call = std::make_unique<Call>();
    call->entry = ffi_registry().find_as<HeuristicEntry>(handle.value());
    if (!call->entry)
        return ffi::Error::InvalidArgument(
            "mymyr: row heuristic: no heuristic is registered under handle " + std::to_string(handle.value()) +
            " (it was collected; keep the RowHeuristic alive until its functions are compiled)");
    return call;
}

/// The arrays of a call of mymyr_row_heuristic; `states.words` are the atom words of a row.
struct HeuristicArrays
{
    rl::StateBatchView states, pos, neg;
    const i32* ids = nullptr;
    f32* value = nullptr;
    u8* status = nullptr;
    void* scratch = nullptr;
    u64 scratch_bytes = 0;
};

HeuristicArrays heuristic_arrays(const rl::RowHeuristic& h, const ffi::RemainingArgs& ops,
                                 const ffi::RemainingRets& rets)
{
    const auto refuse = [](const std::string& why) { throw std::invalid_argument("mymyr: row heuristic: " + why); };
    if (ops.size() != 4 || rets.size() < 2 || rets.size() > 3)
        refuse("a call has 4 operands and 2 results, or 3 with a scratch");
    const auto rows = [&](usize i, const char* name)
    {
        const auto b = ops.get<ffi::AnyBuffer>(i);
        if (!b.has_value() || b->element_type() != ffi::DataType::U32 || b->dimensions().size() != 2 ||
            b->dimensions()[1] % 2 != 0)
            refuse(std::string("'") + name + "' must be uint32 [rows, 2 words]");
        if (b->element_count() && reinterpret_cast<std::uintptr_t>(b->untyped_data()) % alignof(u64) != 0)
            refuse(std::string("'") + name + "' is not 8-byte aligned");
        return rl::StateBatchView{static_cast<const u64*>(b->untyped_data()), static_cast<u64>(b->dimensions()[0]),
                                  static_cast<u32>(b->dimensions()[1] / 2), 0, 0};
    };
    HeuristicArrays a;
    a.states = rows(0, "states");
    const u32 numbers = h.suite()->numeric_words();
    if (a.states.words < numbers)
        refuse("'states' must have two uint32 columns per word of a row");
    a.states.words -= numbers;
    a.states.numeric_words = numbers;
    const auto ids = ops.get<ffi::AnyBuffer>(1);
    if (!ids.has_value() || ids->element_type() != ffi::DataType::S32 ||
        (ids->element_count() && ids->element_count() != a.states.rows))
        refuse("'task_ids' must be int32 [rows] or empty");
    a.ids = ids->element_count() ? static_cast<const i32*>(ids->untyped_data()) : nullptr;
    a.pos = rows(2, "goal_pos");
    a.neg = rows(3, "goal_neg");
    if (a.pos.rows != a.neg.rows || a.pos.words != a.neg.words)
        refuse("the goal masks have different shapes");
    const auto value = rets.get<ffi::AnyBuffer>(0), status = rets.get<ffi::AnyBuffer>(1);
    if (!value.has_value() || (**value).element_type() != ffi::DataType::F32 ||
        (**value).element_count() != a.states.rows || !status.has_value() ||
        (**status).element_type() != ffi::DataType::U8 || (**status).element_count() != a.states.rows)
        refuse("the results must be float32 [rows] and uint8 [rows]");
    a.value = static_cast<f32*>((**value).untyped_data());
    a.status = static_cast<u8*>((**status).untyped_data());
    if (rets.size() == 3)
    {
        const auto b = rets.get<ffi::AnyBuffer>(2);
        if (!b.has_value() || (**b).element_type() != ffi::DataType::U8)
            refuse("the result 'scratch' must be uint8");
        a.scratch = (**b).untyped_data();
        a.scratch_bytes = (**b).element_count();
    }
    return a;
}

/// Operands states uint32 [N, 2 RW], task_ids int32 [N] or [0], goal_pos and goal_neg uint32 [M, 2 GW] (M = N, 1 or 0:
/// the goals of the instances); results value float32 [N], status uint8 [N] and on CUDA a uint8 scratch (the CPU
/// ignores it). An invalid row is marked.
ffi::Error row_heuristic_cpu(CpuHeuristicCall* call, ffi::Dictionary, ffi::RemainingArgs ops, ffi::RemainingRets rets)
{
    return guarded(
        [&]
        {
            HeuristicEntry& e = *call->entry;
            const HeuristicArrays a = heuristic_arrays(*e.heuristic, ops, rets);
            ++e.cpu_calls;
            if (a.states.rows == 0)
                return;
            const rl::RowGoalMasks masks{a.pos, a.neg};
            e.heuristic->evaluate(a.states, a.ids, a.pos.rows ? &masks : nullptr, a.value, a.status, rl::Invalid::Mark,
                                  "row heuristic");
        });
}
XLA_FFI_DEFINE_HANDLER_SYMBOL(mymyr_ffi_row_heuristic_instantiate_cpu, instantiate_heuristic<CpuHeuristicCall>,
                              ffi::Ffi::BindInstantiate().Attrs());
XLA_FFI_DEFINE_HANDLER_SYMBOL(mymyr_ffi_row_heuristic_cpu, row_heuristic_cpu,
                              ffi::Ffi::Bind().Ctx<ffi::State<CpuHeuristicCall>>().Attrs().RemainingArgs().RemainingRets());

/// The state of one call site of mymyr_action_masks.
template<int Platform>
struct MasksCall
{
    static ffi::TypeId id;
    MasksEntryPtr entry;
    MaskKind kind = MaskKind::Schemas;
    u32 depth = 0;
};
template<int Platform>
ffi::TypeId MasksCall<Platform>::id = {};
template<int Platform>
constexpr ffi::TypeInfo k_masks_call_info = ffi::MakeTypeInfo<MasksCall<Platform>>();
using CpuMasksCall = MasksCall<0>;
using CudaMasksCall = MasksCall<1>;

template<class Call>
ffi::ErrorOr<std::unique_ptr<Call>> instantiate_masks(ffi::Dictionary attrs)
{
    const auto handle = attrs.get<i64>("handle"), kind = attrs.get<i64>("kind"), depth = attrs.get<i64>("depth");
    if (!handle.has_value() || !kind.has_value() || kind.value() < 0 ||
        kind.value() > static_cast<i64>(MaskKind::Applicable) || !depth.has_value() || depth.value() < 0 ||
        depth.value() > std::numeric_limits<i32>::max())
        return ffi::Error::InvalidArgument("mymyr: action masks: a call needs its 'handle', 'kind' and 'depth'");
    auto call = std::make_unique<Call>();
    call->entry = ffi_registry().find_as<MasksEntry>(handle.value());
    if (!call->entry)
        return ffi::Error::InvalidArgument(
            "mymyr: action masks: no table is registered under handle " + std::to_string(handle.value()) +
            " (it was collected; keep the table alive until its functions are compiled)");
    call->kind = static_cast<MaskKind>(kind.value());
    call->depth = static_cast<u32>(depth.value());
    return call;
}

/// The arrays of a call of mymyr_action_masks; `states.words` are the atom words of a row.
struct MasksArrays
{
    rl::StateBatchView states;
    const i32 *ids = nullptr, *schema = nullptr, *labels = nullptr;
    u32 width = 0;    // columns of the labels
    u32 columns = 0;  // of the mask: schemas, objects or 1
    u8* mask = nullptr;
    i32* status = nullptr;
    u64* views = nullptr;
    u64 view_bytes = 0;
};

MasksArrays masks_arrays(const MasksEntry& e, MaskKind kind, const ffi::RemainingArgs& ops,
                         const ffi::RemainingRets& rets)
{
    const auto refuse = [](const std::string& why) { throw std::invalid_argument("mymyr: action masks: " + why); };
    if (ops.size() != 4 || rets.size() < 2 || rets.size() > 3)
        refuse("a call has 4 operands and 2 results, or 3 with a scratch");
    const auto states = ops.get<ffi::AnyBuffer>(0);
    if (!states.has_value() || states->element_type() != ffi::DataType::U32 || states->dimensions().size() != 2 ||
        states->dimensions()[1] % 2 != 0)
        refuse("'states' must be uint32 [rows, 2 words]");
    if (states->element_count() && reinterpret_cast<std::uintptr_t>(states->untyped_data()) % alignof(u64) != 0)
        refuse("'states' is not 8-byte aligned");
    MasksArrays a;
    const u64 rows = static_cast<u64>(states->dimensions()[0]);
    const u32 row = static_cast<u32>(states->dimensions()[1] / 2), numbers = e.suite->numeric_words();
    if (row < numbers)
        refuse("'states' must have two uint32 columns per word of a row");
    a.states = {static_cast<const u64*>(states->untyped_data()), rows, row - numbers, row, numbers};
    const auto per_row = [&](usize i, const char* name) -> const i32*
    {
        const auto b = ops.get<ffi::AnyBuffer>(i);
        if (!b.has_value() || b->element_type() != ffi::DataType::S32 ||
            (b->element_count() && b->element_count() != rows))
            refuse(std::string("'") + name + "' must be int32 [rows] or empty");
        return b->element_count() ? static_cast<const i32*>(b->untyped_data()) : nullptr;
    };
    a.ids = per_row(1, "task_ids");
    a.schema = per_row(2, "schema");
    const auto labels = ops.get<ffi::AnyBuffer>(3);
    if (!labels.has_value() || labels->element_type() != ffi::DataType::S32 || labels->dimensions().size() != 2 ||
        (labels->element_count() && static_cast<u64>(labels->dimensions()[0]) != rows))
        refuse("the labels must be int32 [rows, L]");
    a.width = static_cast<u32>(labels->dimensions()[1]);
    a.labels = labels->element_count() ? static_cast<const i32*>(labels->untyped_data()) : nullptr;
    const auto mask = rets.get<ffi::AnyBuffer>(0), status = rets.get<ffi::AnyBuffer>(1);
    const usize ndim = kind == MaskKind::Applicable ? 1 : 2;
    if (!mask.has_value() || (**mask).element_type() != ffi::DataType::PRED || (**mask).dimensions().size() != ndim ||
        static_cast<u64>((**mask).dimensions()[0]) != rows)
        refuse("the result 'mask' has the wrong type or shape");
    a.columns = ndim == 2 ? static_cast<u32>((**mask).dimensions()[1]) : 1;
    if (kind == MaskKind::Schemas && a.columns != e.suite->max_schemas())
        refuse("the schema masks have " + std::to_string(e.suite->max_schemas()) + " columns");
    a.mask = static_cast<u8*>((**mask).untyped_data());
    if (!status.has_value() || (**status).element_type() != ffi::DataType::S32 || (**status).element_count() != 1)
        refuse("the result 'status' must be an int32 scalar");
    a.status = static_cast<i32*>((**status).untyped_data());
    if (rets.size() == 3)
    {
        const auto b = rets.get<ffi::AnyBuffer>(2);
        if (!b.has_value() || (**b).element_type() != ffi::DataType::U32)
            refuse("the result 'scratch' must be uint32");
        a.views = static_cast<u64*>((**b).untyped_data());
        a.view_bytes = (**b).size_bytes();
    }
    return a;
}

ffi::Error action_masks_cpu(CpuMasksCall* call, ffi::Dictionary, ffi::RemainingArgs ops, ffi::RemainingRets rets)
{
    return guarded(
        [&]
        {
            MasksEntry& e = *call->entry;
            const MasksArrays a = masks_arrays(e, call->kind, ops, rets);
            ++e.cpu_calls;
            *a.status = 0;
            const u64 rows = a.states.rows;
            if (rows == 0)
                return;
            const rl::TaskSuite& suite = *e.suite;
            const std::vector<i32> none(a.schema ? 0 : rows, -1);
            const i32* schema = a.schema ? a.schema : none.data();
            switch (call->kind)
            {
            case MaskKind::Schemas:
                rl::schema_masks(suite, a.states, a.ids, a.mask);
                break;
            case MaskKind::Objects:
                rl::check_mask_depth(suite, a.ids, rows, schema, call->depth);
                rl::parameter_masks(suite, a.states, a.ids, schema, a.labels, a.width, call->depth, a.mask, a.columns);
                break;
            case MaskKind::Applicable:
                rl::is_applicable(suite, a.states, a.ids, schema, a.labels, a.width, a.mask);
                break;
            }
        });
}
XLA_FFI_DEFINE_HANDLER_SYMBOL(mymyr_ffi_action_masks_instantiate_cpu, instantiate_masks<CpuMasksCall>,
                              ffi::Ffi::BindInstantiate().Attrs());
XLA_FFI_DEFINE_HANDLER_SYMBOL(mymyr_ffi_action_masks_cpu, action_masks_cpu,
                              ffi::Ffi::Bind().Ctx<ffi::State<CpuMasksCall>>() MYMYR_ROW_GOALS_BINDING);

#if defined(MYMYR_HAS_CUDA)
/// Uploads the tables to the call's device before XLA runs a call, or traces it into a command buffer.
ffi::Error action_masks_initialize_cuda(i32 ordinal, CudaMasksCall* call, ffi::Dictionary, ffi::RemainingArgs,
                                        ffi::RemainingRets)
{
    return guarded(
        [&]
        {
            if (call->entry->host.empty())
                (void)call->entry->device(ordinal, true);
        });
}

/// Both CUDA targets: the device masks where the kernels run the suite, else the host functions.
ffi::Error action_masks_cuda(cudaStream_t s, i32 ordinal, CudaMasksCall* call, ffi::Dictionary, ffi::RemainingArgs ops,
                             ffi::RemainingRets rets)
{
    return guarded(
        [&]
        {
            constexpr const char* k_calls[] = {"rl.applicable_schemas", "rl.applicable_objects", "rl.is_applicable"};
            const cuda::CallScope scope(k_calls[static_cast<int>(call->kind)]);
            MasksEntry& e = *call->entry;
            const MasksArrays a = masks_arrays(e, call->kind, ops, rets);
            const cuda::DeviceGuard guard(ordinal);
            cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
            cuda::check(cudaStreamIsCapturing(s, &status), "cudaStreamIsCapturing");
            const bool capturing = status != cudaStreamCaptureStatusNone;
            ++e.cuda_calls;
            if (capturing)
                ++e.captured_calls;
            std::shared_ptr<MasksEntry::Device> d;
            if (e.host.empty())
            {
                d = e.device(ordinal, !capturing);
                if (!d)
                    throw std::invalid_argument("mymyr: action masks: the tables are not on cuda:" +
                                                std::to_string(ordinal) + " (the initialize stage uploads them)");
            }
            const EndOfCall<cuda::DeviceMasks> end{capturing ? nullptr : d.get(), s};
            MaskCall m;
            m.kind = call->kind;
            m.b = {a.states.data, a.states.rows, a.states.words, a.states.stride,
                   a.ids};
            m.numeric_words = a.states.numeric_words;
            m.schema.schema = a.schema;
            m.labels = a.labels;
            m.width = a.width;
            m.depth = call->depth;
            m.num_objects = call->kind == MaskKind::Objects ? a.columns : 0;
            m.out = a.mask;
            m.status = reinterpret_cast<u32*>(a.status);
            if (d && call->kind != MaskKind::Applicable)
            {
                if (a.view_bytes < a.states.rows * d->tables->view_words() * sizeof(u64) ||
                    reinterpret_cast<std::uintptr_t>(a.views) % alignof(u64) != 0)
                    throw std::invalid_argument("mymyr: action masks: the scratch result is too small or not aligned");
                m.views = a.views;
            }
            if (a.states.rows == 0)
            {
                cuda::check(cudaMemsetAsync(a.status, 0, sizeof(i32), s), "cudaMemsetAsync");
                return;
            }
            run_mask_call(*e.suite, d ? d->tables.get() : nullptr, e.host, m, s);
        });
}
#endif

#if defined(MYMYR_HAS_CUDA)
/// Uploads the goals to the call's device before XLA runs a call, or traces it into a command buffer.
ffi::Error row_goals_initialize_cuda(i32 ordinal, CudaCall* call, ffi::Dictionary, ffi::RemainingArgs,
                                     ffi::RemainingRets)
{
    return guarded([&] { (void)call->entry->device(ordinal, true); });
}

/// Both CUDA targets; `on_host`: the values of the goals that the device does not evaluate, for which the host waits.
ffi::Error row_goals_on_cuda(cudaStream_t s, i32 ordinal, CudaCall* call, const ffi::RemainingArgs& ops,
                             const ffi::RemainingRets& rets, bool on_host)
{
    return guarded(
        [&]
        {
            constexpr const char* k_calls[] = {"rl.is_goal", "rl.num_unsatisfied_goals", "rl.row_status"};
            const char* name = k_calls[static_cast<i64>(call->what)];
            const cuda::CallScope scope(name);
            RowsEntry& e = *call->entry;
            const Arrays a = arrays_of(e, call->what, ops, rets);
            const cuda::DeviceGuard guard(ordinal);
            cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
            cuda::check(cudaStreamIsCapturing(s, &status), "cudaStreamIsCapturing");
            const bool capturing = status != cudaStreamCaptureStatusNone;
            ++e.cuda_calls;
            if (capturing)
                ++e.captured_calls;
            if (a.states.rows == 0)
                return;
            const auto d = e.device(ordinal, !capturing);
            if (!d)
                fail("the goals are not on cuda:" + std::to_string(ordinal) + " (the initialize stage uploads them)");
            const EndOfCall<cuda::RowGoals> end{capturing ? nullptr : d.get(), s};
            const cuda::RowGoals& goals = *d->tables;
            const cuda::RowGoals::Batch batch{a.states.data, a.states.rows,
                                              a.states.words - e.suite->numeric_words(), a.states.words, a.ids};
            const bool values = !a.masks && call->what != What::Status;
            if (values && on_host && !goals.unsupported().empty())
            {
                goals.run_on_host(batch, a.out, s, name);
                return;
            }
            if (const u64 need = values ? goals.scratch_bytes(a.states.rows) : 0; a.scratch_bytes < need)
                fail("the scratch result has " + std::to_string(a.scratch_bytes) + " bytes; the rows need " +
                     std::to_string(need));
            if (reinterpret_cast<std::uintptr_t>(a.scratch) % alignof(u64) != 0)
                fail("the scratch result is not 8-byte aligned");
            const cuda::RowGoals::Masks masks{a.pos.data, a.neg.data, a.pos.rows, a.pos.words};
            goals.run(batch, a.masks ? &masks : nullptr, a.out, a.scratch, s);
        });
}

ffi::Error row_goals_cuda(cudaStream_t s, i32 ordinal, CudaCall* call, ffi::Dictionary, ffi::RemainingArgs ops,
                          ffi::RemainingRets rets)
{
    return row_goals_on_cuda(s, ordinal, call, ops, rets, false);
}
ffi::Error row_goals_sync_cuda(cudaStream_t s, i32 ordinal, CudaCall* call, ffi::Dictionary, ffi::RemainingArgs ops,
                               ffi::RemainingRets rets)
{
    return row_goals_on_cuda(s, ordinal, call, ops, rets, true);
}

/// Uploads the cost programs to the call's device before XLA runs a call, or traces it into a command buffer.
ffi::Error action_costs_initialize_cuda(i32 ordinal, CudaCostsCall* call, ffi::Dictionary, ffi::RemainingArgs,
                                        ffi::RemainingRets)
{
    return guarded([&] { (void)call->entry->device(ordinal, true); });
}

ffi::Error action_costs_cuda(cudaStream_t s, i32 ordinal, CudaCostsCall* call, ffi::Dictionary,
                             ffi::RemainingArgs ops, ffi::RemainingRets rets)
{
    return guarded(
        [&]
        {
            const cuda::CallScope scope("rl.action_costs");
            CostsEntry& e = *call->entry;
            const CostsArrays a = costs_arrays(e, ops, rets);
            const cuda::DeviceGuard guard(ordinal);
            cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
            cuda::check(cudaStreamIsCapturing(s, &status), "cudaStreamIsCapturing");
            const bool capturing = status != cudaStreamCaptureStatusNone;
            ++e.cuda_calls;
            if (capturing)
                ++e.captured_calls;
            const auto d = e.device(ordinal, !capturing);
            if (!d)
                throw std::invalid_argument("mymyr: action costs: the cost programs are not on cuda:" +
                                            std::to_string(ordinal) + " (the initialize stage uploads them)");
            const EndOfCall<cuda::RowCosts> end{capturing ? nullptr : d.get(), s};
            d->tables->run(a.states, a.ids, a.labels, a.cost, s);
        });
}

/// Uploads the tables to the call's device before XLA runs a call, or traces it into a command buffer.
ffi::Error row_heuristic_initialize_cuda(i32 ordinal, CudaHeuristicCall* call, ffi::Dictionary, ffi::RemainingArgs,
                                         ffi::RemainingRets)
{
    return guarded([&] { (void)call->entry->device(ordinal, true); });
}

ffi::Error row_heuristic_cuda(cudaStream_t s, i32 ordinal, CudaHeuristicCall* call, ffi::Dictionary,
                              ffi::RemainingArgs ops, ffi::RemainingRets rets)
{
    return guarded(
        [&]
        {
            const cuda::CallScope scope("RowHeuristic");
            HeuristicEntry& e = *call->entry;
            HeuristicArrays a = heuristic_arrays(*e.heuristic, ops, rets);
            const cuda::DeviceGuard guard(ordinal);
            cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
            cuda::check(cudaStreamIsCapturing(s, &status), "cudaStreamIsCapturing");
            const bool capturing = status != cudaStreamCaptureStatusNone;
            ++e.cuda_calls;
            if (capturing)
                ++e.captured_calls;
            if (a.states.rows == 0)
                return;
            const auto d = e.device(ordinal, !capturing);
            if (!d)
                throw std::invalid_argument("mymyr: row heuristic: the tables are not on cuda:" +
                                            std::to_string(ordinal) + " (the initialize stage uploads them)");
            const EndOfCall<cuda::RowHeuristics> end{capturing ? nullptr : d.get(), s};
            // XLA's scratch has 255 bytes to spare for this alignment
            const u64 skip = (256 - reinterpret_cast<std::uintptr_t>(a.scratch) % 256) % 256;
            if (!a.scratch || a.scratch_bytes < skip)
                throw std::invalid_argument("mymyr: row heuristic: a call on CUDA needs a scratch result");
            const u32 numbers = a.states.numeric_words;
            const cuda::RowGoals::Batch batch{a.states.data, a.states.rows, a.states.words, a.states.words + numbers,
                                              a.ids};
            const cuda::RowGoals::Masks masks{a.pos.data, a.neg.data, a.pos.rows, a.pos.words};
            d->tables->run(batch, a.pos.rows ? &masks : nullptr, a.value, a.status,
                           static_cast<std::byte*>(a.scratch) + skip, a.scratch_bytes - skip, s);
        });
}

#define MYMYR_ROW_GOALS_CUDA                                                                                           \
    ffi::Ffi::Bind()                                                                                                   \
        .Ctx<ffi::PlatformStream<cudaStream_t>>()                                                                      \
        .Ctx<ffi::DeviceOrdinal>()                                                                                     \
        .Ctx<ffi::State<CudaCall>>() MYMYR_ROW_GOALS_BINDING
XLA_FFI_DEFINE_HANDLER_SYMBOL(mymyr_ffi_row_heuristic_instantiate_cuda, instantiate_heuristic<CudaHeuristicCall>,
                              ffi::Ffi::BindInstantiate().Attrs());
XLA_FFI_DEFINE_HANDLER_SYMBOL(mymyr_ffi_row_heuristic_initialize_cuda, row_heuristic_initialize_cuda,
                              ffi::Ffi::BindInitialize().Ctx<ffi::DeviceOrdinal>().Ctx<ffi::State<CudaHeuristicCall>>()
                                  .Attrs().RemainingArgs().RemainingRets());
// Kernels on XLA's stream, with XLA's scratch: compatible with command buffers.
XLA_FFI_DEFINE_HANDLER_SYMBOL(mymyr_ffi_row_heuristic_cuda, row_heuristic_cuda,
                              ffi::Ffi::Bind()
                                  .Ctx<ffi::PlatformStream<cudaStream_t>>()
                                  .Ctx<ffi::DeviceOrdinal>()
                                  .Ctx<ffi::State<CudaHeuristicCall>>()
                                  .Attrs()
                                  .RemainingArgs()
                                  .RemainingRets(),
                              {ffi::Traits::kCmdBufferCompatible});
XLA_FFI_DEFINE_HANDLER_SYMBOL(mymyr_ffi_action_costs_instantiate_cuda, instantiate_costs<CudaCostsCall>,
                              ffi::Ffi::BindInstantiate().Attrs());
XLA_FFI_DEFINE_HANDLER_SYMBOL(mymyr_ffi_action_costs_initialize_cuda, action_costs_initialize_cuda,
                              ffi::Ffi::BindInitialize().Ctx<ffi::DeviceOrdinal>().Ctx<ffi::State<CudaCostsCall>>()
                                  MYMYR_ROW_GOALS_BINDING);
#define MYMYR_ACTION_COSTS_CUDA                                                                                        \
    ffi::Ffi::Bind()                                                                                                   \
        .Ctx<ffi::PlatformStream<cudaStream_t>>()                                                                      \
        .Ctx<ffi::DeviceOrdinal>()                                                                                     \
        .Ctx<ffi::State<CudaCostsCall>>() MYMYR_ROW_GOALS_BINDING
// A kernel on XLA's stream: compatible with command buffers. The other target runs on the host and waits.
XLA_FFI_DEFINE_HANDLER_SYMBOL(mymyr_ffi_action_costs_cuda, action_costs_cuda, MYMYR_ACTION_COSTS_CUDA,
                              {ffi::Traits::kCmdBufferCompatible});
XLA_FFI_DEFINE_HANDLER_SYMBOL(mymyr_ffi_action_costs_sync_cuda, action_costs_cuda, MYMYR_ACTION_COSTS_CUDA);
#undef MYMYR_ACTION_COSTS_CUDA
XLA_FFI_DEFINE_HANDLER_SYMBOL(mymyr_ffi_row_goals_instantiate_cuda, instantiate<CudaCall>,
                              ffi::Ffi::BindInstantiate().Attrs());
XLA_FFI_DEFINE_HANDLER_SYMBOL(mymyr_ffi_row_goals_initialize_cuda, row_goals_initialize_cuda,
                              ffi::Ffi::BindInitialize().Ctx<ffi::DeviceOrdinal>().Ctx<ffi::State<CudaCall>>()
                                  MYMYR_ROW_GOALS_BINDING);
// Kernels on XLA's stream, with XLA's scratch: compatible with command buffers.
XLA_FFI_DEFINE_HANDLER_SYMBOL(mymyr_ffi_row_goals_cuda, row_goals_cuda, MYMYR_ROW_GOALS_CUDA,
                              {ffi::Traits::kCmdBufferCompatible});
XLA_FFI_DEFINE_HANDLER_SYMBOL(mymyr_ffi_row_goals_sync_cuda, row_goals_sync_cuda, MYMYR_ROW_GOALS_CUDA);
#undef MYMYR_ROW_GOALS_CUDA
XLA_FFI_DEFINE_HANDLER_SYMBOL(mymyr_ffi_action_masks_instantiate_cuda, instantiate_masks<CudaMasksCall>,
                              ffi::Ffi::BindInstantiate().Attrs());
XLA_FFI_DEFINE_HANDLER_SYMBOL(mymyr_ffi_action_masks_initialize_cuda, action_masks_initialize_cuda,
                              ffi::Ffi::BindInitialize().Ctx<ffi::DeviceOrdinal>().Ctx<ffi::State<CudaMasksCall>>()
                                  MYMYR_ROW_GOALS_BINDING);
#define MYMYR_ACTION_MASKS_CUDA                                                                                        \
    ffi::Ffi::Bind()                                                                                                   \
        .Ctx<ffi::PlatformStream<cudaStream_t>>()                                                                      \
        .Ctx<ffi::DeviceOrdinal>()                                                                                     \
        .Ctx<ffi::State<CudaMasksCall>>() MYMYR_ROW_GOALS_BINDING
// Kernels on XLA's stream, with XLA's scratch: compatible with command buffers. The other target runs on the host.
XLA_FFI_DEFINE_HANDLER_SYMBOL(mymyr_ffi_action_masks_cuda, action_masks_cuda, MYMYR_ACTION_MASKS_CUDA,
                              {ffi::Traits::kCmdBufferCompatible});
XLA_FFI_DEFINE_HANDLER_SYMBOL(mymyr_ffi_action_masks_sync_cuda, action_masks_cuda, MYMYR_ACTION_MASKS_CUDA);
#undef MYMYR_ACTION_MASKS_CUDA
#endif  // MYMYR_HAS_CUDA
#undef MYMYR_ROW_GOALS_BINDING
#endif  // MYMYR_HAS_XLA_FFI

/// A target: its name, platform, handlers per execution stage and whether XLA may trace its calls into command buffers
/// (as rl_jax_bindings.cpp's ffi_targets()).
using Target = std::tuple<std::string, std::string, std::map<std::string, nb::capsule>, bool>;

std::vector<Target> ffi_targets()
{
    std::vector<Target> out;
#if defined(MYMYR_HAS_XLA_FFI)
    const auto add = [&](const char* name, const char* platform, XLA_FFI_Handler* instantiate,
                         XLA_FFI_Handler* initialize, XLA_FFI_Handler* execute, bool command_buffer)
    {
        std::map<std::string, nb::capsule> stages;
        stages.emplace("instantiate", nb::capsule(reinterpret_cast<void*>(instantiate)));
        if (initialize)
            stages.emplace("initialize", nb::capsule(reinterpret_cast<void*>(initialize)));
        stages.emplace("execute", nb::capsule(reinterpret_cast<void*>(execute)));
        out.emplace_back(name, platform, std::move(stages), command_buffer);
    };
    for (const char* name : {"mymyr_row_goals", "mymyr_row_goals_sync"})
        add(name, "cpu", mymyr_ffi_row_goals_instantiate_cpu, nullptr, mymyr_ffi_row_goals_cpu, false);
    add("mymyr_row_heuristic", "cpu", mymyr_ffi_row_heuristic_instantiate_cpu, nullptr, mymyr_ffi_row_heuristic_cpu,
        false);
    for (const char* name : {"mymyr_action_masks", "mymyr_action_masks_sync"})
        add(name, "cpu", mymyr_ffi_action_masks_instantiate_cpu, nullptr, mymyr_ffi_action_masks_cpu, false);
    for (const char* name : {"mymyr_action_costs", "mymyr_action_costs_sync"})
        add(name, "cpu", mymyr_ffi_action_costs_instantiate_cpu, nullptr, mymyr_ffi_action_costs_cpu, false);
#if defined(MYMYR_HAS_CUDA)
    add("mymyr_row_goals", "CUDA", mymyr_ffi_row_goals_instantiate_cuda, mymyr_ffi_row_goals_initialize_cuda,
        mymyr_ffi_row_goals_cuda, true);
    add("mymyr_row_goals_sync", "CUDA", mymyr_ffi_row_goals_instantiate_cuda, mymyr_ffi_row_goals_initialize_cuda,
        mymyr_ffi_row_goals_sync_cuda, false);
    add("mymyr_row_heuristic", "CUDA", mymyr_ffi_row_heuristic_instantiate_cuda,
        mymyr_ffi_row_heuristic_initialize_cuda, mymyr_ffi_row_heuristic_cuda, true);
    add("mymyr_action_costs", "CUDA", mymyr_ffi_action_costs_instantiate_cuda, mymyr_ffi_action_costs_initialize_cuda,
        mymyr_ffi_action_costs_cuda, true);
    add("mymyr_action_costs_sync", "CUDA", mymyr_ffi_action_costs_instantiate_cuda,
        mymyr_ffi_action_costs_initialize_cuda, mymyr_ffi_action_costs_sync_cuda, false);
    add("mymyr_action_masks", "CUDA", mymyr_ffi_action_masks_instantiate_cuda,
        mymyr_ffi_action_masks_initialize_cuda, mymyr_ffi_action_masks_cuda, true);
    add("mymyr_action_masks_sync", "CUDA", mymyr_ffi_action_masks_instantiate_cuda,
        mymyr_ffi_action_masks_initialize_cuda, mymyr_ffi_action_masks_sync_cuda, false);
#endif
#endif
    return out;
}

/// The FFI state types: (name, platform, {"type_id": capsule, "type_info": capsule}) for jax.ffi.register_ffi_type.
using TypeRegistration = std::tuple<std::string, std::string, std::map<std::string, nb::capsule>>;

std::vector<TypeRegistration> ffi_types()
{
    std::vector<TypeRegistration> out;
#if defined(MYMYR_HAS_XLA_FFI)
    const auto add = [&](const char* platform, ffi::TypeId* id, const ffi::TypeInfo* info,
                         const char* name = "mymyr_row_goals_call")
    {
        std::map<std::string, nb::capsule> reg;
        reg.emplace("type_id", nb::capsule(static_cast<void*>(id)));
        reg.emplace("type_info", nb::capsule(const_cast<void*>(static_cast<const void*>(info))));
        out.emplace_back(name, platform, std::move(reg));
    };
    add("cpu", &CpuCall::id, &k_call_info<0>);
    add("cpu", &CpuHeuristicCall::id, &k_heuristic_call_info<0>, "mymyr_row_heuristic_call");
    add("cpu", &CpuCostsCall::id, &k_costs_call_info<0>, "mymyr_action_costs_call");
    add("cpu", &CpuMasksCall::id, &k_masks_call_info<0>, "mymyr_action_masks_call");
#if defined(MYMYR_HAS_CUDA)
    add("CUDA", &CudaCall::id, &k_call_info<1>);
    add("CUDA", &CudaHeuristicCall::id, &k_heuristic_call_info<1>, "mymyr_row_heuristic_call");
    add("CUDA", &CudaCostsCall::id, &k_costs_call_info<1>, "mymyr_action_costs_call");
    add("CUDA", &CudaMasksCall::id, &k_masks_call_info<1>, "mymyr_action_masks_call");
#endif
#endif
    return out;
}
}  // namespace

void bind_rl_rows_jax(nb::module_& parent)
{
    nb::module_ m = parent.def_submodule("_rl_rows_jax", "The XLA FFI targets of the functions of state rows "
                                                         "(mymyr.rl.jax)");
    nb::class_<PyRowGoals>(m, "RowGoals",
                           "The goals of a TaskTable, a TaskSuite or a Task, registered for the XLA FFI targets "
                           "mymyr_row_goals and mymyr_row_goals_sync: their calls carry `handle`.")
        .def("__init__", [](PyRowGoals* self, SuiteArg table) { new (self) PyRowGoals(std::move(table)); }, "table"_a)
        .def_prop_ro("handle", &PyRowGoals::handle, "The FFI attribute `handle` of this table's calls.")
        .def_prop_ro(
            "host_axioms",
            [](const PyRowGoals& r)
            {
#if defined(MYMYR_HAS_CUDA)
                return r.entry().host_axioms;
#else
                (void)r;
                return std::string();
#endif
            },
            "Why a CUDA device does not evaluate the goals of this table's instances (empty: it does): "
            "mymyr_row_goals_sync runs them on the host.")
        .def(
            "scratch_bytes",
            [](const PyRowGoals& r, u64 rows) -> u64
            {
#if defined(MYMYR_HAS_CUDA)
                return r.entry().scratch.bytes(rows);
#else
                (void)r;
                (void)rows;
                return 0;
#endif
            },
            "rows"_a, "The device scratch of a call over `rows` rows under the goals of their instances (0: none).")
        .def_prop_ro("cpu_calls", [](const PyRowGoals& r) { return r.entry().cpu_calls.load(); },
                     "The calls run on the CPU so far.")
        .def_prop_ro("cuda_calls", [](const PyRowGoals& r) { return r.entry().cuda_calls.load(); },
                     "The calls enqueued on CUDA devices so far (a replay of a command buffer enqueues none).")
        .def_prop_ro("captured_calls", [](const PyRowGoals& r) { return r.entry().captured_calls.load(); },
                     "Those of cuda_calls that XLA traced into command buffers.")
        .def_prop_ro(
            "devices",
            [](const PyRowGoals& r)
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
            "The CUDA devices that hold the goals.");
    nb::class_<PyRowCosts>(m, "RowCosts",
                           "The step costs of a TaskTable, a TaskSuite or a Task, registered for the XLA FFI targets "
                           "mymyr_action_costs and mymyr_action_costs_sync: their calls carry `handle`.")
        .def("__init__", [](PyRowCosts* self, SuiteArg table) { new (self) PyRowCosts(std::move(table)); }, "table"_a)
        .def_prop_ro("handle", &PyRowCosts::handle, "The FFI attribute `handle` of this table's calls.")
        .def_prop_ro("needs_state", [](const PyRowCosts& r) { return r.entry().costs->needs_state(); },
                     "Whether some cost depends on the state: the calls are then those of mymyr_action_costs_sync.")
        .def_prop_ro("cpu_calls", [](const PyRowCosts& r) { return r.entry().cpu_calls.load(); },
                     "The calls run on the CPU so far.")
        .def_prop_ro("cuda_calls", [](const PyRowCosts& r) { return r.entry().cuda_calls.load(); },
                     "The calls enqueued on CUDA devices so far (a replay of a command buffer enqueues none).")
        .def_prop_ro("captured_calls", [](const PyRowCosts& r) { return r.entry().captured_calls.load(); },
                     "Those of cuda_calls that XLA traced into command buffers.");
    nb::class_<PyActionMasks>(m, "ActionMasks",
                              "The action masks of a TaskTable, a TaskSuite or a Task, registered for the XLA FFI "
                              "targets mymyr_action_masks and mymyr_action_masks_sync: their calls carry `handle`.")
        .def("__init__", [](PyActionMasks* self, SuiteArg table) { new (self) PyActionMasks(std::move(table)); },
             "table"_a)
        .def_prop_ro("handle", &PyActionMasks::handle, "The FFI attribute `handle` of this table's calls.")
        .def_prop_ro("instances", [](const PyActionMasks& r) { return r.entry().suite->size(); })
        .def_prop_ro("numeric_words", [](const PyActionMasks& r) { return r.entry().suite->numeric_words(); })
        .def_prop_ro("num_schemas", [](const PyActionMasks& r) { return r.entry().suite->max_schemas(); })
        .def_prop_ro("max_objects", [](const PyActionMasks& r) { return r.entry().suite->max_objects(); })
        .def_prop_ro("view_words", [](const PyActionMasks& r) { return r.entry().view_words; },
                     "u64 words per row of the device scratch of the schema and object masks.")
        .def_prop_ro("host", [](const PyActionMasks& r) { return r.entry().host; },
                     "Why a CUDA device does not evaluate the masks of this table's instances (empty: it does): "
                     "mymyr_action_masks_sync runs them on the host.")
        .def_prop_ro("cpu_calls", [](const PyActionMasks& r) { return r.entry().cpu_calls.load(); },
                     "The calls run on the CPU so far.")
        .def_prop_ro("cuda_calls", [](const PyActionMasks& r) { return r.entry().cuda_calls.load(); },
                     "The calls enqueued on CUDA devices so far (a replay of a command buffer enqueues none).")
        .def_prop_ro("captured_calls", [](const PyActionMasks& r) { return r.entry().captured_calls.load(); },
                     "Those of cuda_calls that XLA traced into command buffers.");
    nb::class_<PyRowHeuristicFfi>(m, "RowHeuristicFfi",
                                  "A RowHeuristic registered for the XLA FFI target mymyr_row_heuristic: its calls carry "
                                  "`handle`.")
        .def("__init__", [](PyRowHeuristicFfi* self, nb::handle heuristic)
             { new (self) PyRowHeuristicFfi(row_heuristic_object(heuristic)); }, "heuristic"_a)
        .def_prop_ro("handle", &PyRowHeuristicFfi::handle, "The FFI attribute `handle` of this heuristic's calls.")
        .def_prop_ro("cpu_calls", [](const PyRowHeuristicFfi& r) { return r.entry().cpu_calls.load(); },
                     "The calls run on the CPU so far.")
        .def_prop_ro("cuda_calls", [](const PyRowHeuristicFfi& r) { return r.entry().cuda_calls.load(); },
                     "The calls enqueued on CUDA devices so far (a replay of a command buffer enqueues none).")
        .def_prop_ro("captured_calls", [](const PyRowHeuristicFfi& r) { return r.entry().captured_calls.load(); },
                     "Those of cuda_calls that XLA traced into command buffers.")
        .def(
            "scratch_bytes",
            [](const PyRowHeuristicFfi& r, u64 rows, bool goals, int ordinal) -> u64
            {
#if defined(MYMYR_HAS_CUDA)
                return cuda::row_heuristic_scratch(*r.entry().heuristic, ordinal, rows, goals);
#else
                (void)r, (void)rows, (void)goals, (void)ordinal;
                return 0;
#endif
            },
            "rows"_a, "goals"_a, "ordinal"_a,
            "The bytes of scratch that a call of `rows` rows takes on a CUDA device (goals: given as masks).");
    m.def("ffi_targets", &ffi_targets,
          "The XLA FFI handlers as (target name, platform, {stage: capsule}, command-buffer compatible) for "
          "jax.ffi.register_ffi_target; empty without the XLA FFI headers.");
    m.def("ffi_types", &ffi_types,
          "The FFI state types as (name, platform, {'type_id': capsule, 'type_info': capsule}) for "
          "jax.ffi.register_ffi_type.");
}
}  // namespace mymyr::python
