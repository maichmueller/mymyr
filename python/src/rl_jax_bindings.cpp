// mymyr._core._rl_jax: the native side of mymyr.rl.jax.
//   Env(table, device=None | cuda index, ...)  a registered environment over a TaskSuite or a TaskTable (or a Task:
//                                               its table of one): `handle` is the FFI attribute of its calls
//   ffi_targets()                               the XLA FFI handlers as (name, platform, capsule), for
//                                               jax.ffi.register_ffi_target (empty without the XLA FFI headers)
//
// The FFI targets (typed XLA FFI, api version 4; CPU: rl::HostEnv and rl::expand, CUDA: cuda::DeviceEnv and
// cuda::SuiteExpander on XLA's stream). Every array is XLA's (destination passing): the handlers allocate no
// output, and a step on the device fast path enqueues its kernels on XLA's stream without synchronizing the host.
// State words are uint32 pairs (JAX has no uint64 without x64): a row of RW = words + numeric words u64 words is
// uint32[2 RW]; the draw counters and the per-row seeds are uint32[2] (low word first), the views uint32[2 V], the
// per-env goal masks uint32[2 W] (or [N, 0]: none, the instances' own goal tests). task_ids are int32 [N] (the rows'
// instances; not read over a table of one). The leading dimensions of every array are the environments (flattened:
// vmap's broadcast_all batching adds one), the last one the columns.
//
// A bank of starts (Env(starts=B)) is the caller's: nine arrays of B entries that the calls take as operands (states
// [B, 2 RW], task_ids, goal_pos, goal_neg [B, 2 W], length, counts, hashes [B, 2], cache [B, C'], views [B, 2 V']: the
// device fast path's caches of the states, [B, 0] elsewhere), all empty in environments without one. With a bank the
// resets and autoresets copy its entries: start_ids [N] names them (where next_task_ids names instances without one),
// start_length [N] is the entry's length.
//   mymyr_env_make_starts (bank, states [B, 2 RW], task_ids, goal_pos, goal_neg, length, valid, mask) -> bank: the
//                      bank with entry b taken from row b of the other arrays where valid[b] and mask[b] (each may be
//                      empty: all; length empty: 0), and what follows from its state computed. On the general device
//                      path (mymyr_env_make_starts_sync) it waits for the successor counts
//   mymyr_env_init     (task_ids) -> states, steps, count, counts, views, goal_pos, goal_neg: every row at the
//                      initial state of its instance (goal masks: the instance's goal)
//   mymyr_env_reset    (states, task_ids, steps, count, counts, views, goal_pos, goal_neg, at_goal, visited,
//                      visited_count, visited_status, start_ids, start_length, mask, bank; attr keep_goals) -> the
//                      state arrays before mask: the rows with mask[i] reset into instance task_ids[i], or with a bank
//                      into its entry start_ids[i] (goal masks: the instance's or entry's goal unless keep_goals)
//   mymyr_env_refresh  (states, task_ids, counts, views) -> count, counts, views: the cache and counts of written
//                      states
//   mymyr_env_step     (states, task_ids, steps, draws, count, counts, views, goal_pos, goal_neg, reset_counts,
//                      start_ids, start_length, env_id, seed, sampling_seed, action, binding, next_task_ids, bank)
//                      -> states, task_ids, steps, draws, count, counts, views, goal_pos, goal_neg, reset_counts,
//                         start_ids, start_length, reward, terminated, truncated, goal, invalid, schema, binding,
//                         final_states, ..., final_start_ids, final_start_length (empty without a bank), drawn
//                         (empty unless the tasks are probabilistic)
//                      action int32 [N] indexes the canonical successor order; an empty action array is the random
//                      policy (Philox of (seed[i], env_id[i], draws[i]), rl/rng.hpp). An environment with
//                      actions="label" takes the labels instead: action holds the schemas, binding int32 [N, L] their
//                      objects (else it is [0, 0]); next_task_ids int32 [N] (empty: none; with a bank they name
//                      its entries) names the instances autoresetting rows restart in, else they restart in their next
//                      sampled instances (the env's sampler: the draw of (sampling_seed[i], env_id[i],
//                      reset_counts[i]), rl/sampling.hpp); every autoreset advances its row's reset_counts (uint32
//                      [N]). binding [0, L] and final_states [0, 2 RW] are not written (the caller asked for neither)
//                      Input providers (mymyr.rl.jax's InputState; attr capacities: the recorders'): their arrays
//                      follow the bank and alias results after drawn, then final_previous and per recorder
//                      final_count, final_head; rl::apply_inputs (CPU) or one kernel after the step (CUDA) updates them
//   mymyr_instance_thresholds (weights float32 or float64 [I], previous uint32 [I]) -> thresholds [I]: the sampling
//                      table (rl/sampling.hpp) of weights over the table's instances (or the bank's entries). previous
//                      is the operand of the result's buffer: weights that are not valid leave it on CUDA
//                      (check_errors tells) and fail the call on the CPU
//   mymyr_env_restored (task_ids, counts, index uint32 [N, 2] or [0, 2], mask; attr source_rows) -> task_ids, counts:
//                      the rows with mask[i] have taken row index[i] (an int64, low word first) of a state of
//                      source_rows rows. Checks the index (an error of the call on the CPU, of check_errors on CUDA)
//                      and makes the launch order in the cache of a table of several instances anew. task_ids come back
//                      as they are: a state without a cache has no other result that would keep XLA from dropping the
//                      check
//   mymyr_expand       (states, task_ids) -> succ [N, K, 2 RW], schema, binding [N, K, L], goal, mask [N, K], count [N]
//                      (+ derived [N, K, 2 D], D = the table's derived words, as an optional seventh result)
//   mymyr_expand_flat  (states, task_ids, live) -> succ [M, 2 RW], parent, schema, binding [M, L], goal [M], offsets
//                      [N + 1], status [1], generated [1], derived [M, 2 D], succ_hash [M, 2], noop, index [M]: the
//                      first M successors of the first live[0] states (live [0]: of every state) in canonical order.
//                      succ, goal, derived, succ_hash, noop and index may have no elements: not wanted. offsets keep
//                      true counts, `generated` (int32) counts the successors before drop_noops. status (int32): bit 0
//                      more than M of these, bit 1 an invalid state or task id (bit 2 beside it: a successor's numeric
//                      value is not an int32). Rows past the total, and every row of
//                      a call whose status says that it has none, are left unspecified (mymyr.rl.jax pads them). Its
//                      handle is an Expander's (a table or suite), not an environment's; its attributes say the order
//                      and what is dropped. On CUDA it waits for nothing and runs inside command buffers
//                      (cuda::SuiteExpander::expand_async); mymyr_expand_flat_sync is the same call for the tables and
//                      batches which that cannot run (Expander.async_unsupported): it synchronizes on the count.
// The in-place results (the environment state) alias their operands (ffi_call's input_output_aliases); a handler that
// gets distinct buffers copies the operand first. The cache columns decide the device path: [N, cache_schemas] and
// [N, 2 cache_view_words] take the fast path, empty ones the general path (which synchronizes on the successor count);
// on the CPU they must be empty.
//
// The handle registry (ffi_registry.hpp): FFI attributes are scalars, so an Env enters its calls as an int64 handle
// (as mymyr.rl.torch's ops take handles). An Env is registered while it lives; a call whose handle is gone (its Env was
// collected) fails with an error.

#include "ffi_registry.hpp"
#include "py_pool.hpp"
#include "py_table.hpp"
#include "py_task.hpp"
#include "rl_typing.hpp"
#include "typing.hpp"

#include "mymyr/rl/env.hpp"
#include "mymyr/rl/expand.hpp"
#include "mymyr/rl/inputs.hpp"

#if defined(MYMYR_HAS_CUDA)
#include "capture_scope.hpp"
#include "completed_release.hpp"
#include "deferred_release.hpp"
#include "mymyr/cuda/env.hpp"
#include "mymyr/cuda/env_kernels.hpp"
#include "mymyr/cuda/expand.hpp"
#include "mymyr/cuda/generator.hpp"
#include "mymyr/cuda/runtime.hpp"
#include "mymyr/cuda/waits.hpp"
#include "mymyr/cuda/suite_expand.hpp"
#include "mymyr/cuda/rl_ops.hpp"
#endif

#if defined(MYMYR_HAS_XLA_FFI)
#include "ffi_handlers.hpp"
#endif

#include <nanobind/nanobind.h>
#include <nanobind/stl/map.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_map>
#include <vector>

namespace mymyr::python
{
using namespace nb::literals;

#if defined(MYMYR_HAS_CUDA)
cuda::ContextPtr any_table_device_context(nb::handle table, nb::handle ctx, int device);  // cuda_bindings.cpp
#endif

namespace
{
using ContextArg = Arg<ann::Any>;

// ------------------------------------------------------------------------------------------------ registry

/// A registered environment: the suite (a table's: TaskSuite::of) and configuration, the host environment (CPU calls)
/// and, per CUDA device, the device environments and the expander (CUDA calls). Each backend serves one call at a time
/// (its scratch).
struct Entry : FfiEntry
{
    rl::TaskSuitePtr suite;
    rl::EnvConfig cfg;
    std::string path = "auto";
    u32 W = 1, NN = 0, L = 0, H = 0;
    std::mutex host_mutex;
    std::unique_ptr<rl::HostEnv> host;
    std::vector<u64> scratch_succ;
    std::vector<i32> scratch_schema, scratch_binding, scratch_offsets;
    std::vector<u8> scratch_goal;
    std::vector<u64> scratch_derived, scratch_hashes;
    std::vector<u8> scratch_noops;
    std::vector<i32> scratch_indices;
#if defined(MYMYR_HAS_CUDA)
    struct Device
    {
        std::mutex mutex;
        cuda::ContextPtr ctx;
        std::unique_ptr<cuda::DeviceEnv> fast, general;
        std::unique_ptr<cuda::SuiteExpander> expander;
        cuda::Scratch succ, schema, binding, goal, derived, offsets, hashes, noops, indices;
    };
    std::mutex devices_mutex;
    std::map<int, std::shared_ptr<Device>> devices;

    /// The device slot of CUDA device `ordinal` (created on first use, with the device's default context).
    std::shared_ptr<Device> device(int ordinal, cuda::ContextPtr ctx = nullptr)
    {
        std::lock_guard lock(devices_mutex);
        std::shared_ptr<Device>& d = devices[ordinal];
        if (!d)
        {
            d = std::make_shared<Device>();
            d->ctx = ctx ? std::move(ctx) : cuda::DeviceContext::create(ordinal);
        }
        return d;
    }
#endif
    [[nodiscard]] u32 row_words() const noexcept { return W + NN; }
    [[nodiscard]] bool multi() const noexcept { return suite->size() > 1; }
};
using EntryPtr = std::shared_ptr<Entry>;

/// The successors of a table or suite, registered for the calls of mymyr_expand_flat: per CUDA device its context and
/// the expanders that no call holds.
struct Successors : FfiEntry
{
    rl::TaskSuitePtr suite;
    std::atomic<u64> cpu_calls{0}, cuda_calls{0}, captured_calls{0};
#if defined(MYMYR_HAS_CUDA)
    /// An expander and the end of its last call outside a capture.
    struct Expander
    {
        std::unique_ptr<cuda::SuiteExpander> x;
        std::unique_ptr<cuda::Event> last;
    };

    /// Gives up an expander without waiting for it: a worker destroys it after its last call. (The graphs that captured
    /// it have ended: XLA keeps an executable until its runs are complete.) Where the device has failed or is gone, at
    /// the end of the process, its memory stays allocated.
    static void retire(const cuda::ContextPtr& ctx, Expander expander) noexcept
    {
        struct Retiring
        {
            Expander expander;

            void keep() noexcept
            {
                (void)expander.x.release();
                (void)expander.last.release();
            }
            ~Retiring()
            {
                try
                {
                    if (expander.x)
                        cuda::detail::release_completed(expander.x, *expander.last);
                }
                catch (...)
                {
                    keep();
                }
            }
        };
        if (!expander.x)
            return;
        const Detached detached;
        const cuda::detail::RelaxedCaptureScope capture_mode;
        const auto retiring = std::make_shared<Retiring>(std::move(expander));
        try
        {
            cuda::detail::release_after(ctx, retiring);
        }
        catch (...)
        {
            retiring->keep();
        }
    }

    struct Device
    {
        cuda::ContextPtr ctx;
        rl::TaskSuitePtr suite;
        std::mutex mutex;
        std::vector<Expander> idle;
        bool prepared = false;

        Device() = default;
        Device(const Device&) = delete;
        Device& operator=(const Device&) = delete;
        ~Device()
        {
            for (Expander& e : idle)
                retire(ctx, std::move(e));
        }

        /// A new expander (uploads the table; it runs outside a capture of the caller's stream).
        [[nodiscard]] Expander make() const
        {
            const cuda::PassiveWaits constructing;
            const cuda::detail::RelaxedCaptureScope capture_mode;
            const cuda::DeviceGuard guard(ctx->device());
            Expander e{std::make_unique<cuda::SuiteExpander>(ctx, suite), std::make_unique<cuda::Event>()};
            e.last->record(ctx->stream());
            return e;
        }

        /// Uploads the table if no call has done so.
        void prepare()
        {
            {
                std::lock_guard lock(mutex);
                if (std::exchange(prepared, true))
                    return;
            }
            const Lease uploaded(*this);
        }
    };
    std::mutex devices_mutex;
    std::map<int, std::shared_ptr<Device>> devices;

    std::shared_ptr<Device> device(int ordinal)
    {
        std::lock_guard lock(devices_mutex);
        std::shared_ptr<Device>& d = devices[ordinal];
        if (!d)
        {
            auto made = std::make_shared<Device>();
            made->ctx = cuda::DeviceContext::create(ordinal);
            made->suite = suite;
            d = std::move(made);
        }
        return d;
    }

    /// An idle expander of the device for one call on the stream `s` (the one of the last call on it if there is one,
    /// whose scratch stays where it is), or a new one; it goes back when the lease ends. Null: for a question, which
    /// enqueues nothing.
    class Lease
    {
    public:
        explicit Lease(Device& d, cudaStream_t s = nullptr) : m_d(d), m_s(s)
        {
            {
                std::lock_guard lock(d.mutex);
                if (!d.idle.empty())
                {
                    auto at = std::ranges::find_if(d.idle, [&](const Expander& e) { return e.x->stream() == s; });
                    at = at == d.idle.end() ? d.idle.end() - 1 : at;
                    m_e = std::move(*at);
                    d.idle.erase(at);
                }
            }
            if (!m_e.x)
                m_e = d.make();
            if (s)
                m_e.x->set_stream(s);
        }
        ~Lease()
        {
            try
            {
                if (m_s)
                    m_e.last->record(m_s);
                std::lock_guard lock(m_d.mutex);
                m_d.idle.push_back(std::move(m_e));
            }
            catch (...)  // the device has failed: the expander stays as it is
            {
                (void)m_e.x.release();
                (void)m_e.last.release();
            }
        }
        Lease(const Lease&) = delete;
        Lease& operator=(const Lease&) = delete;
        cuda::SuiteExpander* operator->() const { return m_e.x.get(); }
        cuda::SuiteExpander& operator*() const { return *m_e.x; }

    private:
        Device& m_d;
        cudaStream_t m_s;
        Expander m_e;
    };
#endif
};
using SuccessorsPtr = std::shared_ptr<Successors>;

/// The registration of a table's (suite's) successors (mymyr.rl.jax keeps one per table).
class PyExpander
{
public:
    explicit PyExpander(SuiteArg table) : m_entry(std::make_shared<Successors>())
    {
        m_entry->suite = suite_of(table).suite;
        m_entry->suite->require_deterministic("expand (rl.outcomes gives the rows of the determinization their actions "
                                              "and probabilities)");
        m_handle = ffi_registry().add(m_entry);
    }
    ~PyExpander() { ffi_registry().remove(m_handle); }
    PyExpander(const PyExpander&) = delete;
    PyExpander& operator=(const PyExpander&) = delete;

    [[nodiscard]] i64 handle() const noexcept { return m_handle; }
    [[nodiscard]] const Successors& entry() const noexcept { return *m_entry; }

    /// Why an expansion of `rows` states of `words` atom words (0: the table's) on CUDA device `ordinal` needs the
    /// host (empty: it does not).
    [[nodiscard]] std::string async_unsupported(u64 rows, int ordinal, bool witness, u32 words)
    {
        if (ordinal < 0)
            throw nb::value_error("mymyr: device must be a CUDA device index (>= 0)");
#if defined(MYMYR_HAS_CUDA)
        nb::gil_scoped_release release;
        rl::ExpandOptions options;
        options.witness_pruning = witness;
        const auto d = m_entry->device(ordinal);
        const Successors::Lease x(*d);
        return x->async_unsupported(rows, options, words);
#else
        (void)rows;
        (void)witness;
        (void)words;
        throw nb::value_error("mymyr: this mymyr was built without the CUDA backend; use device=None (the CPU)");
#endif
    }

private:
    SuccessorsPtr m_entry;
    i64 m_handle = 0;
};

// ------------------------------------------------------------------------------------------------ Env (Python)

class PyJaxEnv
{
public:
    PyJaxEnv(SuiteArg table, nb::object device, ContextArg ctx, const rl::EnvConfig& cfg, const std::string& path, u32 H)
        : m_ref(suite_of(table))
    {
        if (path != "auto" && path != "fast" && path != "general")
            throw nb::value_error("mymyr: path must be 'auto', 'fast' or 'general'");
        auto e = std::make_shared<Entry>();
        e->suite = m_ref.suite;
        e->cfg = cfg;
        e->path = path;
        e->H = H;
        e->NN = e->suite->numeric_words();
        {
            nb::gil_scoped_release release;
            e->host = std::make_unique<rl::HostEnv>(e->suite, cfg);
        }
        e->W = e->host->words();
        e->L = e->suite->label_width();
        for (u32 i = 0; i < e->suite->size(); ++i)
            m_init_count.push_back(e->host->initial_count(i));
        if (!device.is_none())
        {
            m_device = int_arg<int>(device, "device", 0);
            if (m_device < 0)
                throw nb::value_error("mymyr: device must be a CUDA device index (>= 0) or None (the CPU)");
#if defined(MYMYR_HAS_CUDA)
            cuda::ContextPtr c = any_table_device_context(m_ref.obj, ctx, m_device);
            nb::gil_scoped_release release;
            auto d = e->device(m_device, std::move(c));
            std::lock_guard lock(d->mutex);
            if (path == "general")
                d->general = std::make_unique<cuda::DeviceEnv>(d->ctx, e->suite, cfg, cuda::DeviceEnv::Path::General);
            else
            {
                const auto mode = path == "fast" ? cuda::DeviceEnv::Path::Fast : cuda::DeviceEnv::Path::Auto;
                auto env = std::make_unique<cuda::DeviceEnv>(d->ctx, e->suite, cfg, mode);
                (env->fast() ? d->fast : d->general) = std::move(env);
            }
            if (d->fast)
            {
                m_fast = true;
                m_C = d->fast->cache_schemas();
                m_V = d->fast->cache_view_words();
                const rl::BankView own = d->fast->bank();  // the widths of a bank's caches
                m_bank_C = static_cast<u32>(own.cache_words);
                m_bank_V = own.view_words;
            }
#else
            (void)ctx;
            throw nb::value_error("mymyr: this mymyr was built without the CUDA backend; use device=None (the CPU)");
#endif
        }
        else if (!ctx.is_none())
            throw nb::value_error("mymyr: ctx is for device environments (device=None runs on the CPU)");
        else if (path == "fast")
            throw nb::value_error("mymyr: path='fast' is a device path (device=None runs on the CPU)");
        m_entry = e;
        m_handle = ffi_registry().add(std::move(e));
    }
    ~PyJaxEnv() { ffi_registry().remove(m_handle); }
    PyJaxEnv(const PyJaxEnv&) = delete;
    PyJaxEnv& operator=(const PyJaxEnv&) = delete;

    [[nodiscard]] i64 handle() const noexcept { return m_handle; }
    [[nodiscard]] std::optional<int> device() const
    {
        return m_device < 0 ? std::nullopt : std::optional<int>(m_device);
    }
    [[nodiscard]] const Entry& entry() const noexcept { return *m_entry; }
    [[nodiscard]] const SuiteRef& ref() const noexcept { return m_ref; }
    [[nodiscard]] bool fast() const noexcept { return m_fast; }
    [[nodiscard]] u32 cache_schemas() const noexcept { return m_C; }
    [[nodiscard]] u64 cache_view_words() const noexcept { return m_V; }
    [[nodiscard]] const std::vector<u32>& initial_counts() const noexcept { return m_init_count; }
    [[nodiscard]] u32 bank_cache_words() const noexcept { return m_bank_C; }
    [[nodiscard]] u64 bank_view_words() const noexcept { return m_bank_V; }

    /// The entries a bank of starts begins with (the instances' own problems): states [B, 2 row_words], task_ids [B],
    /// goal_pos and goal_neg [B, 2 words] as row-major uint32 halves (task ids as their bits).
    [[nodiscard]] auto initial_starts() const
        -> std::tuple<std::vector<u32>, std::vector<u32>, std::vector<u32>, std::vector<u32>>
    {
        std::vector<u32> states, ids, pos, neg;
        if (const auto& bank = m_entry->host->bank())
        {
            auto halves = [](std::vector<u32>& out, const std::vector<u64>& words) {
                out.reserve(2 * words.size());
                for (const u64 w : words)
                {
                    out.push_back(static_cast<u32>(w));
                    out.push_back(static_cast<u32>(w >> 32));
                }
            };
            halves(states, bank->states);
            halves(pos, bank->goal_pos);
            halves(neg, bank->goal_neg);
            ids.assign(bank->task_ids.begin(), bank->task_ids.end());
        }
        return {std::move(states), std::move(ids), std::move(pos), std::move(neg)};
    }

    /// The instances' initial states as uint32 halves [I, 2 row_words] (low word first), row-major.
    [[nodiscard]] std::vector<u32> initial_states() const
    {
        const rl::TaskSuite& t = *m_entry->suite;
        const u32 RW = m_entry->row_words();
        std::vector<u32> out(static_cast<usize>(t.size()) * 2 * RW, 0);
        std::vector<u64> r(RW);
        for (u32 i = 0; i < t.size(); ++i)
        {
            t.initial_row(i, r.data(), m_entry->W, m_entry->NN);
            for (usize k = 0; k < RW; ++k)
            {
                out[(usize{i} * RW + k) * 2] = static_cast<u32>(r[k]);
                out[(usize{i} * RW + k) * 2 + 1] = static_cast<u32>(r[k] >> 32);
            }
        }
        return out;
    }

    void set_launch(const std::string& launch)
    {
        if (launch != "widest" && launch != "per_bucket")
            throw nb::value_error("mymyr: launch must be 'widest' or 'per_bucket'");
#if defined(MYMYR_HAS_CUDA)
        const auto l = launch == "widest" ? cuda::BucketLaunch::Widest : cuda::BucketLaunch::PerBucket;
        nb::gil_scoped_release release;
        std::vector<std::shared_ptr<Entry::Device>> ds;
        {
            std::lock_guard lock(m_entry->devices_mutex);
            for (auto& [k, d] : m_entry->devices)
                ds.push_back(d);
        }
        for (auto& d : ds)
        {
            std::lock_guard lock(d->mutex);
            for (cuda::DeviceEnv* env : {d->fast.get(), d->general.get()})
                if (env)
                    env->set_launch(l);
            if (d->expander)
                d->expander->set_launch(l);
        }
#endif
    }

    /// Waits for the device work of this Env's calls and raises if a fast-path step met a stale cache.
    void check_errors()
    {
#if defined(MYMYR_HAS_CUDA)
        std::vector<std::shared_ptr<Entry::Device>> ds;
        {
            std::lock_guard lock(m_entry->devices_mutex);
            for (auto& [k, d] : m_entry->devices)
                ds.push_back(d);
        }
        if (ds.empty())
            return;
        const cuda::WaitScope scope("Env.check_errors", "the errors of its calls");
        nb::gil_scoped_release release;
        for (auto& d : ds)
        {
            std::lock_guard lock(d->mutex);
            for (cuda::DeviceEnv* env : {d->fast.get(), d->general.get()})
                if (env)
                    env->check_errors();
        }
#endif
    }

private:
    SuiteRef m_ref;
    EntryPtr m_entry;
    i64 m_handle = 0;
    int m_device = -1;
    bool m_fast = false;
    u32 m_C = 0, m_bank_C = 0;
    u64 m_V = 0, m_bank_V = 0;
    std::vector<u32> m_init_count;
};

// ------------------------------------------------------------------------------------------------ FFI handlers

#if defined(MYMYR_HAS_XLA_FFI)
namespace ffi = xla::ffi;

/// A handler's failure (an ffi::Error with the message).
[[noreturn]] void fail(const std::string& msg) { throw FfiFailure("mymyr: " + msg); }

const char* dtype_name(ffi::DataType t)
{
    switch (t)
    {
        case ffi::DataType::PRED: return "bool";
        case ffi::DataType::U8: return "uint8";
        case ffi::DataType::S32: return "int32";
        case ffi::DataType::U32: return "uint32";
        case ffi::DataType::F32: return "float32";
        case ffi::DataType::F64: return "float64";
        case ffi::DataType::S64: return "int64";
        case ffi::DataType::U64: return "uint64";
        default: return "another dtype";
    }
}

/// A buffer as rows (the product of the leading dimensions) x columns (the last dimension; 1 for a vector).
struct View
{
    void* data = nullptr;
    u64 rows = 0, cols = 1;
    u64 count = 0;  // elements

    template<class T>
    [[nodiscard]] T* as() const noexcept
    {
        return count ? static_cast<T*>(data) : nullptr;
    }
};

/// `buf` checked against a dtype and a shape: `vector` buffers have rows elements (any rank; all dimensions are
/// environments), others [..., cols] with rows = the product of the leading dimensions (cols = -1: any).
View view(const ffi::AnyBuffer& buf, const char* name, ffi::DataType dtype, bool vector, i64 cols = -1)
{
    if (buf.element_type() != dtype)
        fail(std::string("'") + name + "' must be " + dtype_name(dtype) + ", not " + dtype_name(buf.element_type()));
    const auto dims = buf.dimensions();
    View v;
    v.data = buf.untyped_data();
    v.count = buf.element_count();
    if (vector)
    {
        v.rows = v.count;
        return v;
    }
    if (dims.size() == 0)
        fail(std::string("'") + name + "' must have at least one dimension");
    v.cols = static_cast<u64>(dims.back());
    v.rows = v.cols ? v.count / v.cols : 1;
    if (!v.cols)
    {
        v.rows = 1;
        for (usize i = 0; i + 1 < dims.size(); ++i)
            v.rows *= static_cast<u64>(dims[i]);
    }
    if (cols >= 0 && v.cols != static_cast<u64>(cols))
        fail(std::string("'") + name + "' must have " + std::to_string(cols) + " columns, not " + std::to_string(v.cols));
    if (v.count && reinterpret_cast<std::uintptr_t>(v.data) % 8 != 0)
        fail(std::string("'") + name + "' is not 8-byte aligned");
    return v;
}

void expect_rows(const View& v, u64 rows, const char* name)
{
    if (v.rows != rows)
        fail(std::string("'") + name + "' has " + std::to_string(v.rows) + " rows; the states have " + std::to_string(rows));
}

void expect_groups(const View& v, u64 groups, const char* name)
{
    if (v.rows != groups)
        fail(std::string("'") + name + "' has " + std::to_string(v.rows) + " groups; the weights have " +
             std::to_string(groups));
}

EntryPtr entry(i64 handle)
{
    EntryPtr e = ffi_registry().find_as<Entry>(handle);
    if (!e)
        fail("no environment is registered under handle " + std::to_string(handle) +
             " (its mymyr.rl.jax.Env was collected; keep the Env alive while its functions run)");
    return e;
}

/// The platform of a call: how in-place operands reach their results, and where the environment runs.
struct Host
{
    static void copy(void* dst, const void* src, u64 bytes)
    {
        if (dst != src && bytes)
            std::memmove(dst, src, bytes);
    }
};

/// The task ids of a call: int32 [N] (read over tables of several instances; null for a table of one).
i32* task_ids_of(const Entry& e, const View& v, u64 N, const char* name = "task_ids")
{
    expect_rows(v, N, name);
    return e.multi() ? v.as<i32>() : nullptr;
}

/// The environment state of a call (the in-place arrays after their operands reached them).
struct StateBufs
{
    View states, task_ids, steps, draws, count, counts, views, goal_pos, goal_neg, at_goal;
    View visited, visited_count, visited_status, reset_counts, episode_return, episode_cost, episode_over;
    View start_ids, start_length;  // [N] with a bank of starts, else empty
};

/// Which in-place arrays a call has, in this order: states, [task_ids], [steps], [draws], count, counts, views,
/// goal_pos, goal_neg, at_goal, visited, visited_count, visited_status, [reset_counts, episode_return, episode_cost,
/// episode_over], [start_ids, start_length].
struct Fields
{
    bool task_ids = false, steps = true, draws = false, step = false, starts = false;
};

rl::EnvBatch make_batch(const Entry& e, const StateBufs& s, u64 N, i32* task_ids)
{
    rl::EnvBatch b;
    b.states = s.states.as<u64>();
    b.rows = N;
    b.words = e.W;
    b.numeric_words = e.NN;
    b.task_ids = task_ids;
    b.steps = s.steps.as<i32>();
    b.draws = s.draws.as<u64>();
    b.counts = s.counts.cols ? s.counts.as<u32>() : nullptr;
    b.views = s.views.cols ? s.views.as<u64>() : nullptr;
    b.goal_pos = s.goal_pos.cols ? s.goal_pos.as<u64>() : nullptr;
    b.goal_neg = s.goal_neg.cols ? s.goal_neg.as<u64>() : nullptr;
    b.at_goal = s.at_goal.as<u8>();
    b.visited_capacity = static_cast<u32>(s.visited.cols / 2);
    b.visited = s.visited.as<u64>();
    b.visited_count = s.visited_count.as<i32>();
    b.visited_status = s.visited_status.as<i32>();
    b.reset_counts = s.reset_counts.as<u32>();
    b.episode_return = s.episode_return.as<f32>();
    b.episode_cost = s.episode_cost.as<f32>();
    b.episode_over = s.episode_over.as<u8>();
    b.start_ids = s.start_ids.as<i32>();
    b.start_length = s.start_length.as<i32>();
    return b;
}

/// Views of the state arrays (results; `args`: their operands, copied into them, or null: no operands).
template<class Copy>
StateBufs state_results(const Entry& e, ffi::Result<ffi::AnyBuffer>* res, const ffi::AnyBuffer* args, Fields f, Copy copy)
{
    StateBufs s;
    const u32 RW2 = 2 * e.row_words();
    usize k = 0;
    auto next = [&](const char* name, ffi::DataType t, bool vec, i64 cols) -> View
    {
        View v = view(*res[k], name, t, vec, cols);
        if (args)
        {
            const View a = view(args[k], name, t, vec, cols);
            if (a.count != v.count)
                fail(std::string("'") + name + "': operand and result sizes differ");
            copy(v.data, a.data, a.count * (t == ffi::DataType::PRED ? 1 : 4));
        }
        ++k;
        return v;
    };
    s.states = next("states", ffi::DataType::U32, false, RW2);
    if (f.task_ids)
        s.task_ids = next("task_ids", ffi::DataType::S32, true, -1);
    if (f.steps)
        s.steps = next("steps", ffi::DataType::S32, true, -1);
    if (f.draws)
        s.draws = next("draws", ffi::DataType::U32, false, 2);
    s.count = next("count", ffi::DataType::S32, true, -1);
    s.counts = next("counts", ffi::DataType::U32, false, -1);
    s.views = next("views", ffi::DataType::U32, false, -1);
    s.goal_pos = next("goal_pos", ffi::DataType::U32, false, -1);
    s.goal_neg = next("goal_neg", ffi::DataType::U32, false, -1);
    s.at_goal = next("at_goal", ffi::DataType::PRED, true, -1);
    s.visited = next("visited", ffi::DataType::U32, false, 2 * e.H);
    s.visited_count = next("visited_count", ffi::DataType::S32, true, -1);
    s.visited_status = next("visited_status", ffi::DataType::S32, true, -1);
    if (f.step)
    {
        s.reset_counts = next("reset_counts", ffi::DataType::U32, true, -1);
        s.episode_return = next("episode_return", ffi::DataType::F32, true, -1);
        s.episode_cost = next("episode_cost", ffi::DataType::F32, true, -1);
        s.episode_over = next("episode_over", ffi::DataType::PRED, true, -1);
    }
    if (f.starts)
    {
        s.start_ids = next("start_ids", ffi::DataType::S32, true, -1);
        s.start_length = next("start_length", ffi::DataType::S32, true, -1);
    }
    const u64 N = s.states.rows;
    if (f.starts)
    {
        expect_rows(s.start_ids, e.cfg.starts ? N : 0, "start_ids");
        expect_rows(s.start_length, e.cfg.starts ? N : 0, "start_length");
    }
    if (f.step)
    {
        expect_rows(s.reset_counts, N, "reset_counts");
        expect_rows(s.episode_return, N, "episode_return");
        expect_rows(s.episode_cost, e.cfg.costs ? N : 0, "episode_cost");
        expect_rows(s.episode_over, N, "episode_over");
    }
    expect_rows(s.visited, N, "visited");
    expect_rows(s.visited_count, N, "visited_count");
    expect_rows(s.visited_status, e.H ? N : 0, "visited_status");
    if (f.task_ids)
        expect_rows(s.task_ids, N, "task_ids");
    if (f.steps)
        expect_rows(s.steps, N, "steps");
    if (f.draws)
        expect_rows(s.draws, N, "draws");
    expect_rows(s.count, N, "count");
    expect_rows(s.at_goal, N, "at_goal");
    if (s.counts.cols)
        expect_rows(s.counts, N, "counts");
    if (s.views.cols)
        expect_rows(s.views, N, "views");
    if (s.views.cols % 2)
        fail("'views' must have an even number of uint32 columns (u64 words)");
    if (s.goal_pos.cols != s.goal_neg.cols)
        fail("'goal_pos' and 'goal_neg' must have the same columns (2 words, or 0: no per-env goals)");
    if (s.goal_pos.cols && s.goal_pos.cols != 2 * static_cast<u64>(e.W))
        fail("the per-env goal masks must have " + std::to_string(2 * e.W) + " uint32 columns (or 0: none)");
    if (s.goal_pos.cols)
    {
        expect_rows(s.goal_pos, N, "goal_pos");
        expect_rows(s.goal_neg, N, "goal_neg");
    }
    return s;
}

/// The first `n` buffers of a call's operands or results.
template<class Buffer, class Remaining>
std::vector<Buffer> leading_buffers(const Remaining& from, usize n, const char* what)
{
    if (from.size() < n)
        fail("an environment call takes " + std::to_string(n) + " " + what + " or more, not " +
             std::to_string(from.size()));
    std::vector<Buffer> out;
    out.reserve(n);
    for (usize k = 0; k < n; ++k)
    {
        auto b = from.template get<ffi::AnyBuffer>(k);
        if (!b.has_value())
            fail("each of an environment call's " + std::string(what) + " must be a buffer");
        out.push_back(*b);
    }
    return out;
}

/// The arrays of a bank of starts as a call's operands, in this order: states, task_ids, goal_pos, goal_neg, length,
/// counts, hashes, cache, views; all empty in a call without one.
constexpr usize k_bank = 9;

rl::BankOut bank_arrays(const Entry& e, const ffi::AnyBuffer* args)
{
    const i64 W2 = 2 * static_cast<i64>(e.W);
    const u64 B = e.cfg.starts;
    usize k = 0;
    auto next = [&](const char* name, ffi::DataType t, bool vec, i64 cols) -> View {
        const View v = view(args[k++], name, t, vec, cols);
        if (v.count && v.rows != B)
            fail(std::string("'") + name + "' has " + std::to_string(v.rows) + " entries; the environment's bank has " +
                 std::to_string(B));
        return v;
    };
    const View states = next("bank.states", ffi::DataType::U32, false, 2 * static_cast<i64>(e.row_words()));
    const View ids = next("bank.task_ids", ffi::DataType::S32, true, -1);
    const View pos = next("bank.goal_pos", ffi::DataType::U32, false, W2);
    const View neg = next("bank.goal_neg", ffi::DataType::U32, false, W2);
    const View length = next("bank.length", ffi::DataType::S32, true, -1);
    const View counts = next("bank.counts", ffi::DataType::U32, true, -1);
    const View hashes = next("bank.hashes", ffi::DataType::U32, false, 2);
    const View cache = next("bank.cache", ffi::DataType::U32, false, -1);
    const View views = next("bank.views", ffi::DataType::U32, false, -1);
    rl::BankOut bank;
    if (!states.count)
        return bank;
    if (!B)
        fail("a bank of starts for an environment made without one (starts=None)");
    if (!ids.count || !pos.count || !neg.count || !length.count || !counts.count || !hashes.count)
        fail("a bank of starts is incomplete");
    bank.entries = B;
    bank.words = e.W;
    bank.numeric_words = e.NN;
    bank.states = states.as<u64>();
    bank.task_ids = ids.as<i32>();
    bank.goal_pos = pos.as<u64>();
    bank.goal_neg = neg.as<u64>();
    bank.length = length.as<i32>();
    bank.counts = counts.as<u32>();
    bank.hashes = hashes.as<u64>();
    bank.cache_words = cache.cols;
    bank.cache = cache.cols ? cache.as<u32>() : nullptr;
    bank.view_words = views.cols / 2;
    bank.views = views.cols ? views.as<u64>() : nullptr;
    return bank;
}

/// The operands of mymyr_env_reset: its state arrays (the results, updated in place), the mask and the bank.
constexpr usize k_reset_state = 14;

struct ResetCall
{
    StateBufs s;
    View mask;
    rl::BankOut bank;
};

template<class Copy>
ResetCall reset_call(const Entry& e, bool clear_visited, const ffi::RemainingArgs& args, const ffi::RemainingRets& rets,
                     Copy copy)
{
    const auto in = leading_buffers<ffi::AnyBuffer>(args, k_reset_state + 1 + k_bank, "operands");
    auto out = leading_buffers<ffi::Result<ffi::AnyBuffer>>(rets, k_reset_state, "results");
    ResetCall c;
    c.s = state_results(e, out.data(), in.data(), Fields{true, true, false, false, true}, copy);
    c.mask = view(in[k_reset_state], "mask", ffi::DataType::PRED, true);
    expect_rows(c.mask, c.s.states.rows, "mask");
    c.bank = bank_arrays(e, in.data() + k_reset_state + 1);
    if (e.cfg.starts && !c.bank.entries && !clear_visited && c.s.states.rows)
        fail("a reset of an environment with a bank of starts needs the bank");
    return c;
}

/// The starts of a mymyr_env_make_starts call after the bank (states, task_ids, goal_pos, goal_neg, length, valid,
/// mask): the bank's arrays (results, the operands copied into them), the starts and the mask.
constexpr usize k_starts = 7;

struct MakeStartsCall
{
    rl::BankOut bank;
    rl::StartsView starts;
    const u8* mask = nullptr;
};

template<class Copy>
MakeStartsCall make_starts_call(const Entry& e, const ffi::RemainingArgs& args, const ffi::RemainingRets& rets,
                                Copy copy)
{
    const auto in = leading_buffers<ffi::AnyBuffer>(args, k_bank + k_starts, "operands");
    auto out = leading_buffers<ffi::Result<ffi::AnyBuffer>>(rets, k_bank, "results");
    std::vector<ffi::AnyBuffer> written;
    written.reserve(k_bank);
    for (usize k = 0; k < k_bank; ++k)
    {
        ffi::AnyBuffer& r = *out[k];
        if (r.size_bytes() != in[k].size_bytes())
            fail("make_starts: the sizes of a bank's operand and result differ");
        copy(r.untyped_data(), in[k].untyped_data(), in[k].size_bytes());
        written.push_back(r);
    }
    MakeStartsCall c;
    c.bank = bank_arrays(e, written.data());
    const u64 B = c.bank.entries;
    if (!B)
        fail("make_starts needs an environment with a bank of starts (starts=)");
    usize k = k_bank;
    auto next = [&](const char* name, ffi::DataType t, bool vec, i64 cols, bool optional = false) -> View {
        const View v = view(in[k++], name, t, vec, cols);
        if (!(optional && !v.count))
            expect_rows(v, B, name);
        return v;
    };
    const i64 W2 = 2 * static_cast<i64>(e.W);
    const View states = next("states", ffi::DataType::U32, false, 2 * static_cast<i64>(e.row_words()));
    const View ids = next("task_ids", ffi::DataType::S32, true, -1);
    const View pos = next("goal_pos", ffi::DataType::U32, false, W2);
    const View neg = next("goal_neg", ffi::DataType::U32, false, W2);
    const View length = next("length", ffi::DataType::S32, true, -1, true);
    const View valid = next("valid", ffi::DataType::PRED, true, -1, true);
    const View mask = next("mask", ffi::DataType::PRED, true, -1, true);
    c.starts.states = states.as<u64>();
    c.starts.task_ids = ids.as<i32>();
    c.starts.goal_pos = pos.as<u64>();
    c.starts.goal_neg = neg.as<u64>();
    c.starts.length = length.as<i32>();
    c.starts.valid = valid.as<u8>();
    c.mask = mask.as<u8>();
    c.starts.rows = B;
    c.starts.words = e.W;
    return c;
}

void require_host_cache(const StateBufs& s)
{
    if (s.counts.cols || s.views.cols)
        fail("the CPU environment keeps no cache: 'counts' and 'views' must have 0 columns on the CPU (a state made "
             "for a CUDA device's fast path runs there, not here)");
}

// ---- CPU

ffi::Error env_init_cpu(i64 handle, ffi::AnyBuffer task_ids, ffi::Result<ffi::AnyBuffer> states,
                        ffi::Result<ffi::AnyBuffer> steps, ffi::Result<ffi::AnyBuffer> count,
                        ffi::Result<ffi::AnyBuffer> counts, ffi::Result<ffi::AnyBuffer> views,
                        ffi::Result<ffi::AnyBuffer> goal_pos, ffi::Result<ffi::AnyBuffer> goal_neg,
                        ffi::Result<ffi::AnyBuffer> at_goal, ffi::Result<ffi::AnyBuffer> visited,
                        ffi::Result<ffi::AnyBuffer> visited_count, ffi::Result<ffi::AnyBuffer> visited_status)
{
    return guarded([&] {
        EntryPtr e = entry(handle);
        ffi::Result<ffi::AnyBuffer> res[] = {states, steps, count, counts, views, goal_pos, goal_neg, at_goal,
                                         visited, visited_count, visited_status};
        const StateBufs s = state_results(*e, res, nullptr, Fields{}, Host::copy);
        require_host_cache(s);
        const u64 N = s.states.rows;
        rl::EnvBatch b = make_batch(*e, s, N, task_ids_of(*e, view(task_ids, "task_ids", ffi::DataType::S32, true), N));
        std::lock_guard lock(e->host_mutex);
        std::fill_n(s.visited_count.as<i32>(), N, 0);
        if (e->H)
            std::fill_n(s.visited_status.as<i32>(), N, 0);
        e->host->reset(b, nullptr, s.count.as<i32>());
    });
}

ffi::Error env_reset_cpu(i64 handle, bool keep_goals, bool clear_visited, ffi::RemainingArgs args,
                         ffi::RemainingRets rets)
{
    return guarded([&] {
        EntryPtr e = entry(handle);
        const ResetCall c = reset_call(*e, clear_visited, args, rets, Host::copy);
        require_host_cache(c.s);
        const u64 N = c.s.states.rows;
        rl::EnvBatch b = make_batch(*e, c.s, N, e->multi() ? c.s.task_ids.as<i32>() : nullptr);
        if (c.bank.cache_words || c.bank.view_words)
            fail("the CPU environment keeps no cache: a bank's 'cache' and 'views' must have 0 columns on the CPU (a "
                 "bank made for a CUDA device's fast path is used there, not here)");
        b.bank = c.bank;
        std::lock_guard lock(e->host_mutex);
        if (clear_visited)
            e->host->clear_visited(b, c.mask.as<u8>());
        else
            e->host->reset(b, c.mask.as<u8>(), c.s.count.as<i32>(), keep_goals);
    });
}

ffi::Error env_make_starts_cpu(i64 handle, ffi::RemainingArgs args, ffi::RemainingRets rets)
{
    return guarded([&] {
        EntryPtr e = entry(handle);
        const MakeStartsCall c = make_starts_call(*e, args, rets, Host::copy);
        std::lock_guard lock(e->host_mutex);
        e->host->write_starts(c.bank, c.starts, c.mask);
    });
}

/// The arrays of a refresh: the states, task ids and goal masks it reads, the count, cache and at_goal flags it writes.
StateBufs refresh_bufs(const Entry& e, const ffi::AnyBuffer& states, const ffi::AnyBuffer& goal_pos,
                       const ffi::AnyBuffer& goal_neg, ffi::Result<ffi::AnyBuffer>& count,
                       ffi::Result<ffi::AnyBuffer>& counts, ffi::Result<ffi::AnyBuffer>& views,
                       ffi::Result<ffi::AnyBuffer>& at_goal)
{
    StateBufs s;
    s.states = view(states, "states", ffi::DataType::U32, false, 2 * e.row_words());
    s.count = view(*count, "count", ffi::DataType::S32, true);
    s.counts = view(*counts, "counts", ffi::DataType::U32, false);
    s.views = view(*views, "views", ffi::DataType::U32, false);
    s.goal_pos = view(goal_pos, "goal_pos", ffi::DataType::U32, false);
    s.goal_neg = view(goal_neg, "goal_neg", ffi::DataType::U32, false);
    s.at_goal = view(*at_goal, "at_goal", ffi::DataType::PRED, true);
    const u64 N = s.states.rows;
    expect_rows(s.count, N, "count");
    expect_rows(s.at_goal, N, "at_goal");
    if (s.goal_pos.cols != s.goal_neg.cols || (s.goal_pos.cols && s.goal_pos.cols != 2 * static_cast<u64>(e.W)))
        fail("the per-env goal masks must have " + std::to_string(2 * e.W) + " uint32 columns (or 0: none)");
    if (s.goal_pos.cols)
    {
        expect_rows(s.goal_pos, N, "goal_pos");
        expect_rows(s.goal_neg, N, "goal_neg");
    }
    return s;
}

ffi::Error env_refresh_cpu(i64 handle, ffi::AnyBuffer states, ffi::AnyBuffer task_ids, ffi::AnyBuffer counts_in,
                           ffi::AnyBuffer views_in, ffi::AnyBuffer goal_pos, ffi::AnyBuffer goal_neg,
                           ffi::Result<ffi::AnyBuffer> count, ffi::Result<ffi::AnyBuffer> counts,
                           ffi::Result<ffi::AnyBuffer> views, ffi::Result<ffi::AnyBuffer> at_goal)
{
    return guarded([&] {
        EntryPtr e = entry(handle);
        const StateBufs s = refresh_bufs(*e, states, goal_pos, goal_neg, count, counts, views, at_goal);
        require_host_cache(s);
        (void)counts_in;
        (void)views_in;
        rl::EnvBatch b = make_batch(*e, s, s.states.rows, task_ids_of(*e, view(task_ids, "task_ids", ffi::DataType::S32,
                                                                                  true), s.states.rows));
        std::lock_guard lock(e->host_mutex);
        if (b.rows)
        {
            e->suite->check_task_ids(b.task_ids, b.rows);
            e->host->refresh(b, s.count.as<i32>());
        }
    });
}

/// The operands and results of a step by position: the environment state's arrays, each result updated in place from
/// its operand (state_results); the operands of step_inputs and the results of step_results; those of step_providers.
constexpr usize k_step_state = 19, k_step_rows = 6, k_step_inputs = k_step_rows + k_bank, k_step_outputs = 18;

/// The outputs of a step, checked against N rows.
struct StepBufs
{
    View reward, terminated, truncated, goal, invalid, schema, binding, final_states, revisited;
    View outcome, final_task_ids, final_steps, final_return, cost, final_cost;
    View final_start_ids, final_start_length;  // empty without a bank of starts
    View drawn;                                // empty unless the tasks are probabilistic
};

StepBufs step_results(const Entry& e, u64 N, const ffi::Result<ffi::AnyBuffer>* res)
{
    auto rows = [&](const char* name, ffi::DataType t, bool wanted = true) {
        const View v = view(**res++, name, t, true);
        expect_rows(v, wanted ? N : 0, name);
        return v;
    };
    auto columns = [&](const char* name, ffi::DataType t, i64 cols = -1) {
        const View v = view(**res++, name, t, false, cols);
        if (v.count)
            expect_rows(v, N, name);
        return v;
    };
    StepBufs o;
    o.reward = rows("reward", ffi::DataType::F32);
    o.terminated = rows("terminated", ffi::DataType::PRED);
    o.truncated = rows("truncated", ffi::DataType::PRED);
    o.goal = rows("goal", ffi::DataType::PRED);
    o.invalid = rows("invalid", ffi::DataType::PRED);
    o.schema = rows("schema", ffi::DataType::S32);
    o.binding = columns("binding", ffi::DataType::S32);
    o.final_states = columns("final_states", ffi::DataType::U32, 2 * e.row_words());
    o.revisited = rows("revisited", ffi::DataType::PRED);
    o.outcome = rows("outcome", ffi::DataType::U8);
    o.final_task_ids = rows("final_task_ids", ffi::DataType::S32);
    o.final_steps = rows("final_steps", ffi::DataType::S32);
    o.final_return = rows("final_return", ffi::DataType::F32);
    o.cost = rows("cost", ffi::DataType::F32, e.cfg.costs);
    o.final_cost = rows("final_cost", ffi::DataType::F32, e.cfg.costs);
    o.final_start_ids = rows("final_start_ids", ffi::DataType::S32, e.cfg.starts != 0);
    o.final_start_length = rows("final_start_length", ffi::DataType::S32, e.cfg.starts != 0);
    o.drawn = rows("drawn", ffi::DataType::S32, e.suite->probabilistic());
    if (o.binding.count && o.binding.cols < e.L)
        fail("'binding' needs at least " + std::to_string(e.L) + " columns (the largest schema arity)");
    return o;
}

rl::StepOutputs make_outputs(const StepBufs& o)
{
    rl::StepOutputs out;
    out.revisited = o.revisited.as<u8>();
    out.reward = o.reward.as<f32>();
    out.terminated = o.terminated.as<u8>();
    out.truncated = o.truncated.as<u8>();
    out.goal = o.goal.as<u8>();
    out.invalid = o.invalid.as<u8>();
    out.count = nullptr;  // set by the caller (the state's count)
    out.schema = o.schema.as<i32>();
    out.binding = o.binding.as<i32>();
    out.label_width = out.binding ? static_cast<u32>(o.binding.cols) : 0;
    out.final_states = o.final_states.as<u64>();
    out.outcome = o.outcome.as<u8>();
    out.final_task_ids = o.final_task_ids.as<i32>();
    out.final_steps = o.final_steps.as<i32>();
    out.final_return = o.final_return.as<f32>();
    out.cost = o.cost.as<f32>();
    out.final_cost = o.final_cost.as<f32>();
    out.final_start_ids = o.final_start_ids.as<i32>();
    out.final_start_length = o.final_start_length.as<i32>();
    out.drawn = o.drawn.as<i32>();
    return out;
}

/// The per-row inputs of a step: env ids, seeds, sampling seeds, the action (successor indices, empty: the random
/// policy; in label mode the schemas, with their bindings) and the next task ids (empty: none).
struct StepInputs
{
    View env_id, seed, sampling_seed, action, binding, next;
};

StepInputs step_inputs(const Entry& e, u64 N, const ffi::AnyBuffer* args)
{
    StepInputs in;
    in.env_id = view(args[0], "env_id", ffi::DataType::U32, true);
    in.seed = view(args[1], "seed", ffi::DataType::U32, false, 2);
    in.sampling_seed = view(args[2], "sampling_seed", ffi::DataType::U32, false, 2);
    in.action = view(args[3], "action", ffi::DataType::S32, true);
    in.binding = view(args[4], "binding", ffi::DataType::S32, false);
    in.next = view(args[5], "next_task_ids", ffi::DataType::S32, true);
    expect_rows(in.sampling_seed, N, "sampling_seed");
    expect_rows(in.env_id, N, "env_id");
    expect_rows(in.seed, N, "seed");
    if (in.action.count)
        expect_rows(in.action, N, "action");
    if (in.binding.count)
        expect_rows(in.binding, N, "binding");
    if (e.cfg.actions == rl::ActionSpace::Label && N)
    {
        if (!in.action.count)
            fail("label mode needs the schemas of the actions");
        if (e.L && (!in.binding.count || in.binding.cols < e.L))
            fail("'binding' needs at least " + std::to_string(e.L) + " columns (the largest schema arity)");
    }
    if (in.next.count)
        expect_rows(in.next, N, "next_task_ids");
    return in;
}

/// The state arrays of a step (results with their operands copied in), its inputs, its outputs and the rollout inputs
/// of its input providers (none without providers).
struct StepCall
{
    StateBufs s;
    StepInputs in;
    StepBufs o;
    rl::BankOut bank;  // entries 0 without one
    u64 N = 0;
    std::optional<rl::Inputs> provided;
};

/// The rollout inputs of a step's input providers (mymyr.rl.jax's InputState): the operands after the step's own are
/// task, stage, stage_steps, previous, then per recorder count, head, executed, clock, age, timestamp, words, schema,
/// binding, added, removed (an empty array: not kept); the results after the step's own alias them in this order (an
/// operand reaches its result through `copy`) and then take the final observation's final_previous and per recorder
/// final_count, final_head (empty: not wanted). `capacities` are the recorders' capacities. Words are uint32 halves.
template<class Copy>
std::optional<rl::Inputs> step_providers(const Entry& e, const StepCall& c, ffi::Span<const i64> capacities,
                                         const ffi::RemainingArgs& args, const ffi::RemainingRets& rets, Copy copy)
{
    constexpr usize env_leaves = 4, ring_leaves = 11;
    constexpr usize first_arg = k_step_state + k_step_inputs, first_ret = k_step_state + k_step_outputs;
    const usize R = capacities.size(), num_args = args.size() - first_arg, num_rets = rets.size() - first_ret;
    if (num_args == 0 && num_rets == 0 && R == 0)
        return std::nullopt;
    if (R > rl::k_input_rings)
        fail("a step records at most " + std::to_string(rl::k_input_rings) + " sequence inputs");
    if (num_args != env_leaves + ring_leaves * R || num_rets != num_args + 1 + 2 * R)
        fail("the input providers' operands and results do not match their " + std::to_string(R) + " recorders");
    const u64 N = c.N, W2 = 2 * u64{e.W};
    const u64 L = c.o.binding.count ? c.o.binding.cols : 0;
    // the words that the providers keep of a state row: its atom words, or the whole row (the numeric words too) for an
    // encoder that compares the goals with the previous states; the staged and previous operands say which
    u32 state_words = e.W;
    for (const usize k : {usize{1}, usize{3}})
        if (const auto b = args.get<ffi::AnyBuffer>(first_arg + k); b.has_value() && b->element_count() != 0 && N != 0)
            state_words = static_cast<u32>(b->element_count() / N / 2);
    if (state_words < e.W || state_words > e.row_words())
        fail("the input providers keep " + std::to_string(state_words) + " words of a state row, not " +
             std::to_string(e.W) + " to " + std::to_string(e.row_words()));
    const u64 S2 = 2 * u64{state_words};
    // a leaf's data (null when empty, unless required) after checking its type and its elements per row
    auto checked = [&](const ffi::AnyBuffer& b, const char* name, ffi::DataType t, u64 per_row, bool required) -> void*
    {
        if (b.element_type() != t)
            fail(std::string("the input providers' '") + name + "' must be " + dtype_name(t) + ", not " +
                 dtype_name(b.element_type()));
        const u64 n = b.element_count();
        if (n == 0 && !required)
            return nullptr;
        if (n != N * per_row || n == 0)
            fail(std::string("the input providers' '") + name + "' must have " + std::to_string(per_row) +
                 " elements per environment (" + std::to_string(N) + " environments), not " + std::to_string(n));
        if (reinterpret_cast<std::uintptr_t>(b.untyped_data()) % 8 != 0)
            fail(std::string("the input providers' '") + name + "' is not 8-byte aligned");
        return b.untyped_data();
    };
    usize k = 0;
    auto leaf = [&](const char* name, ffi::DataType t, u64 per_row, bool required = false) -> void*
    {
        auto a = args.get<ffi::AnyBuffer>(first_arg + k);
        auto r = rets.get<ffi::AnyBuffer>(first_ret + k);
        ++k;
        if (!a.has_value() || !r.has_value())
            fail(std::string("the input providers' '") + name + "' must be a buffer");
        const ffi::AnyBuffer& in = *a;
        ffi::AnyBuffer& out = **r;
        if (out.element_type() != in.element_type() || out.element_count() != in.element_count())
            fail(std::string("the input providers' '") + name + "': operand and result differ");
        void* data = checked(out, name, t, per_row, required);
        if (data)
            copy(data, in.untyped_data(), in.size_bytes());
        return data;
    };
    auto result = [&](usize j, const char* name, ffi::DataType t, u64 per_row) -> void*
    {
        auto r = rets.get<ffi::AnyBuffer>(first_ret + j);
        if (!r.has_value())
            fail(std::string("the input providers' '") + name + "' must be a buffer");
        return checked(**r, name, t, per_row, false);
    };
    rl::Inputs p;
    p.rows = N;
    p.words = e.W;
    p.row_words = e.row_words();
    p.state_words = state_words;
    p.label_width = static_cast<u32>(L);
    p.autoreset = e.cfg.autoreset;
    p.states = c.s.states.as<u64>();
    p.steps = c.s.steps.as<i32>();
    p.task_ids = c.s.task_ids.as<i32>();
    p.schema = c.o.schema.as<i32>();
    p.binding = L ? c.o.binding.as<i32>() : nullptr;
    p.terminated = c.o.terminated.as<u8>();
    p.truncated = c.o.truncated.as<u8>();
    p.final_states = c.o.final_states.as<u64>();
    p.task = static_cast<i32*>(leaf("task", ffi::DataType::S32, 1, true));
    p.stage = static_cast<u64*>(leaf("stage", ffi::DataType::U32, S2));
    p.stage_steps = static_cast<i32*>(leaf("stage_steps", ffi::DataType::S32, 1));
    p.previous = static_cast<u64*>(leaf("previous", ffi::DataType::U32, S2));
    p.num_rings = static_cast<u32>(R);
    usize f = num_args;
    p.final_previous = static_cast<u64*>(result(f++, "final_previous", ffi::DataType::U32, S2));
    for (usize r = 0; r < R; ++r)
    {
        if (capacities[r] < 1 || capacities[r] > i64{1} << 30)
            fail("a recorder's capacity must be in [1, 2^30], not " + std::to_string(capacities[r]));
        const u64 H = static_cast<u64>(capacities[r]);
        rl::InputRing& g = p.rings[r];
        g.capacity = static_cast<u32>(H);
        g.count = static_cast<i32*>(leaf("count", ffi::DataType::S32, 1, true));
        g.head = static_cast<i32*>(leaf("head", ffi::DataType::S32, 1, true));
        g.executed = static_cast<i32*>(leaf("executed", ffi::DataType::S32, 1, true));
        g.clock = static_cast<i32*>(leaf("clock", ffi::DataType::S32, H));
        g.age = static_cast<i32*>(leaf("age", ffi::DataType::S32, H));
        g.timestamp = static_cast<i32*>(leaf("timestamp", ffi::DataType::S32, H));
        g.words = static_cast<u64*>(leaf("words", ffi::DataType::U32, H * W2));
        g.schema = static_cast<i32*>(leaf("schema", ffi::DataType::S32, H));
        g.binding = static_cast<i32*>(leaf("binding", ffi::DataType::S32, H * L));
        g.added = static_cast<u64*>(leaf("added", ffi::DataType::U32, H * W2));
        g.removed = static_cast<u64*>(leaf("removed", ffi::DataType::U32, H * W2));
        g.final_count = static_cast<i32*>(result(f++, "final_count", ffi::DataType::S32, 1));
        g.final_head = static_cast<i32*>(result(f++, "final_head", ffi::DataType::S32, 1));
    }
    if (!rl::inputs_valid(p))
        fail("the input providers' arrays are incomplete (stage with words, effects or previous observations, "
             "stage_steps with timestamps, final_count with final_head, added with removed, the step's binding labels "
             "with a binding column)");
    return p;
}

/// The arrays of a step's call, checked; the operands updated in place reach their results through `copy`.
template<class Copy>
StepCall step_call(const Entry& e, ffi::Span<const i64> capacities, const ffi::RemainingArgs& args,
                   const ffi::RemainingRets& rets, Copy copy)
{
    const auto in = leading_buffers<ffi::AnyBuffer>(args, k_step_state + k_step_inputs, "operands");
    auto out = leading_buffers<ffi::Result<ffi::AnyBuffer>>(rets, k_step_state + k_step_outputs, "results");
    StepCall c;
    c.s = state_results(e, out.data(), in.data(), Fields{true, true, true, true, true}, copy);
    c.N = c.s.states.rows;
    c.in = step_inputs(e, c.N, in.data() + k_step_state);
    c.bank = bank_arrays(e, in.data() + k_step_state + k_step_rows);
    if (e.cfg.starts && e.cfg.autoreset && !c.bank.entries && c.N)
        fail("a step of an environment with a bank of starts and autoreset needs the bank");
    c.o = step_results(e, c.N, out.data() + k_step_state);
    c.provided = step_providers(e, c, capacities, args, rets, copy);
    return c;
}

/// The batch and the outputs of a step's call.
std::pair<rl::EnvBatch, rl::StepOutputs> step_batch(const Entry& e, const StepCall& c)
{
    rl::EnvBatch b = make_batch(e, c.s, c.N, e.multi() ? c.s.task_ids.as<i32>() : nullptr);
    b.seeds = c.in.seed.as<u64>();
    b.env_ids = c.in.env_id.as<u32>();
    b.sampling_seeds = c.in.sampling_seed.as<u64>();
    b.bank = c.bank;
    rl::StepOutputs out = make_outputs(c.o);
    out.count = c.s.count.as<i32>();
    return {b, out};
}

/// The step of the environment `env` (rl::HostEnv or cuda::DeviceEnv) with the call's actions.
template<class Env>
void step_env(const Entry& e, Env& env, rl::EnvBatch& b, const rl::StepOutputs& out, const StepCall& c)
{
    const i32* next = e.multi() || e.cfg.starts ? c.in.next.as<i32>() : nullptr;  // instances or bank entries
    if (e.cfg.actions == rl::ActionSpace::Label)
        env.step(b, out,
                 rl::Labels{c.in.action.as<i32>(), c.in.binding.as<i32>(),
                            c.in.binding.count ? static_cast<u32>(c.in.binding.cols) : e.L},
                 next);
    else
        env.step(b, out, rl::Actions{nullptr, c.in.action.as<i32>()}, next);
}

ffi::Error env_step_cpu(i64 handle, ffi::Span<const i64> capacities, ffi::RemainingArgs args, ffi::RemainingRets rets)
{
    return guarded([&] {
        EntryPtr e = entry(handle);
        const StepCall c = step_call(*e, capacities, args, rets, Host::copy);
        require_host_cache(c.s);
        if (c.bank.cache_words || c.bank.view_words)
            fail("the CPU environment keeps no cache: a bank's 'cache' and 'views' must have 0 columns on the CPU (a "
                 "bank made for a CUDA device's fast path is used there, not here)");
        auto [b, out] = step_batch(*e, c);
        std::lock_guard lock(e->host_mutex);
        step_env(*e, *e->host, b, out, c);
        if (c.provided)
            rl::apply_inputs(*c.provided);
    });
}

/// The order of the environment's expansions, that of its actions: labels name every applicable binding, whatever the
/// environment's options.
void set_order(const Entry& e, rl::ExpandOptions& opt)
{
    const bool labels = e.cfg.actions == rl::ActionSpace::Label;
    opt.canonical_order = labels || e.cfg.canonical_order;
    opt.witness_pruning = !labels && e.cfg.witness_pruning;
}

/// rl::expand of the states into the entry's host scratch (all successors): the offsets and the kept total.
/// `generated` receives the successors before drop_noops, `counts` (null: not wanted) those of each state.
u64 host_expand(Entry& e, const View& st, const i32* ids, bool derived, bool hashes, bool noops, bool drop, u64& generated,
                i32* counts = nullptr)
{
    const rl::StateBatchView in{st.as<u64>(), st.rows, e.W, 0, e.NN};
    rl::ExpandOptions opt;
    set_order(e, opt);
    e.scratch_offsets.assign(st.rows + 1, 0);
    rl::Expansion x;
    x.words = e.W;
    x.numeric_words = e.NN;
    x.label_width = e.L;
    x.offsets = e.scratch_offsets.data();
    rl::expand(*e.suite, in, ids, x, opt);  // counts only
    const u64 total = x.total;
    generated = total;
    for (u64 i = 0; counts && i < st.rows; ++i)
        counts[i] = e.scratch_offsets[i + 1] - e.scratch_offsets[i];
    opt.drop_noops = drop;
    e.scratch_succ.resize(std::max<u64>(total, 1) * e.row_words());
    e.scratch_schema.resize(std::max<u64>(total, 1));
    e.scratch_binding.resize(std::max<u64>(total, 1) * e.L);
    e.scratch_goal.resize(std::max<u64>(total, 1));
    x.capacity = total;
    x.succ = e.scratch_succ.data();
    x.schema = e.scratch_schema.data();
    x.binding = e.scratch_binding.data();
    x.goal = e.scratch_goal.data();
    if (hashes)
    {
        e.scratch_hashes.resize(std::max<u64>(total, 1));
        x.succ_hash = e.scratch_hashes.data();
    }
    if (noops || drop)
    {
        e.scratch_noops.resize(std::max<u64>(total, 1));
        x.noop = e.scratch_noops.data();
    }
    if (drop)
    {
        e.scratch_indices.resize(std::max<u64>(total, 1));
        x.index = e.scratch_indices.data();
    }
    if (derived)
    {
        x.derived_words = e.suite->derived_words();
        e.scratch_derived.resize(std::max<u64>(total, 1) * x.derived_words);
        x.derived = x.derived_words ? e.scratch_derived.data() : nullptr;
    }
    rl::expand(*e.suite, in, ids, x, opt);
    if (x.words_needed > e.W)
        fail("a successor needs " + std::to_string(x.words_needed) + " words; the rows have " + std::to_string(e.W));
    return x.total;
}

/// Optional digest results follow the derived words. Hashes are uint32 pairs; absent outputs have zero size.
struct DigestBufs
{
    std::optional<View> hashes, noops, index, generated;
};

/// `generated` is int32 [states]: the count of each state (so that a vmapped call over a batch of state batches keeps
/// one count per state).
DigestBufs digest_results(const ffi::RemainingRets& rest, u64 rows, bool hashes, bool noops, bool drop, u64 states)
{
    DigestBufs d;
    if (rest.size() != 5)
    {
        if (hashes || noops || drop)
            fail("successor digest results are missing");
        return d;
    }
    auto get = [&](size_t i, const char* name, ffi::DataType type, bool vector, i64 cols = -1)
    {
        auto r = rest.get<ffi::AnyBuffer>(i);
        if (!r.has_value())
            fail("an expansion result must be a buffer");
        return view(**r, name, type, vector, cols);
    };
    if (hashes)
    {
        d.hashes = get(1, "succ_hash", ffi::DataType::U32, false, 2);
        expect_rows(*d.hashes, rows, "succ_hash");
    }
    if (noops || drop)
    {
        d.noops = get(2, "noop", ffi::DataType::PRED, false);
        if (d.noops->count != rows)
            fail("noop must have one flag per successor");
    }
    if (drop)
    {
        d.index = get(3, "index", ffi::DataType::S32, false);
        if (d.index->count != rows)
            fail("index must have one position per successor");
    }
    d.generated = get(4, "generated", ffi::DataType::S32, true);
    expect_rows(*d.generated, states, "generated");
    return d;
}

/// The padded results [N, K]: succ [N, K, 2 RW], schema, binding [N, K, L'], goal, mask, count.
struct PaddedBufs
{
    View succ, schema, binding, goal, mask, count;
    std::optional<View> derived;  // the optional extra result: [N, K, 2 D] uint32
    u32 K = 0;
    DigestBufs digests;
};

std::optional<View> derived_result(const Entry& e, const ffi::RemainingRets& rest)
{
    if (rest.size() == 0)
        return std::nullopt;
    if (rest.size() != 1 && rest.size() != 5)
        fail("an expansion has derived words and optional digest results");
    auto r = rest.get<ffi::AnyBuffer>(0);
    if (!r.has_value())
        fail("the extra result of an expansion must be a buffer");
    auto v = view(**r, "derived", ffi::DataType::U32, false);
    if (rest.size() == 5 && v.cols == 0)
        return std::nullopt;
    if (v.cols != 2 * e.suite->derived_words())
        fail("derived words have the wrong row width");
    return v;
}

PaddedBufs padded_results(const Entry& e, u64 N, ffi::Result<ffi::AnyBuffer> succ, ffi::Result<ffi::AnyBuffer> schema,
                          ffi::Result<ffi::AnyBuffer> binding, ffi::Result<ffi::AnyBuffer> goal,
                          ffi::Result<ffi::AnyBuffer> mask, ffi::Result<ffi::AnyBuffer> count,
                          const ffi::RemainingRets& rest, bool hashes = false, bool noops = false, bool drop = false)
{
    PaddedBufs p;
    p.derived = derived_result(e, rest);
    p.succ = view(*succ, "succ", ffi::DataType::U32, false, 2 * e.row_words());
    p.schema = view(*schema, "schema", ffi::DataType::S32, false);
    p.binding = view(*binding, "binding", ffi::DataType::S32, false);
    p.goal = view(*goal, "goal", ffi::DataType::PRED, false);
    p.mask = view(*mask, "mask", ffi::DataType::PRED, false);
    p.count = view(*count, "count", ffi::DataType::S32, true);
    p.K = static_cast<u32>(p.schema.cols);
    p.digests = digest_results(rest, N * p.K, hashes, noops, drop, N);
    expect_rows(p.schema, N, "schema");
    expect_rows(p.count, N, "count");
    if (p.succ.rows != N * p.K || p.goal.count != N * p.K || p.mask.count != N * p.K || p.binding.rows != N * p.K)
        fail("the padded results must be [N, K, ...] with the same K");
    if (p.derived && p.derived->rows != N * p.K)
        fail("the padded 'derived' must be [N, K, 2 D] with the same K");
    if (p.binding.cols < e.L)
        fail("'binding' needs at least " + std::to_string(e.L) + " columns (the largest schema arity)");
    return p;
}

rl::PaddedExpansion make_padded(const Entry& e, const PaddedBufs& p)
{
    rl::PaddedExpansion out;
    out.k = p.K;
    out.mask = p.mask.as<u8>();
    out.count = p.count.as<i32>();
    out.words = e.W;
    out.numeric_words = e.NN;
    out.succ = p.succ.as<u64>();
    out.schema = p.schema.as<i32>();
    out.label_width = static_cast<u32>(p.binding.cols);
    out.binding = p.binding.as<i32>();
    out.goal = p.goal.as<u8>();
    out.succ_hash = p.digests.hashes ? p.digests.hashes->as<u64>() : nullptr;
    out.noop = p.digests.noops ? p.digests.noops->as<u8>() : nullptr;
    out.canonical = p.digests.index ? p.digests.index->as<i32>() : nullptr;
    if (p.derived)
    {
        out.derived_words = e.suite->derived_words();
        out.derived = out.derived_words ? p.derived->as<u64>() : nullptr;
    }
    return out;
}

/// The arrays of mymyr_instance_thresholds: per group (the leading dimensions of a vmap) the weights [I] and the table
/// [I], which previous [I] is the operand of (XLA gives both one buffer).
struct ThresholdBufs
{
    View weights, thresholds;
    bool f64 = false;
    u32 instances = 0;
    [[nodiscard]] const void* weights_of(u64 group) const noexcept
    {
        return static_cast<const char*>(weights.data) + group * instances * (f64 ? 8 : 4);
    }
    [[nodiscard]] u32* thresholds_of(u64 group) const noexcept { return thresholds.as<u32>() + group * instances; }
};

ThresholdBufs threshold_bufs(const Entry& e, ffi::AnyBuffer weights, ffi::AnyBuffer previous,
                             ffi::Result<ffi::AnyBuffer> thresholds)
{
    ThresholdBufs t;
    t.instances = e.cfg.starts ? e.cfg.starts : e.suite->size();  // (with a bank of starts: its entries)
    t.f64 = weights.element_type() == ffi::DataType::F64;
    t.weights = view(weights, "weights", t.f64 ? ffi::DataType::F64 : ffi::DataType::F32, false, t.instances);
    t.thresholds = view(*thresholds, "thresholds", ffi::DataType::U32, false, t.instances);
    expect_groups(view(previous, "previous", ffi::DataType::U32, false, t.instances), t.weights.rows, "previous");
    expect_groups(t.thresholds, t.weights.rows, "thresholds");
    return t;
}

ffi::Error instance_thresholds_cpu(i64 handle, ffi::AnyBuffer weights, ffi::AnyBuffer previous,
                                   ffi::Result<ffi::AnyBuffer> thresholds)
{
    return guarded([&] {
        const EntryPtr e = entry(handle);
        const ThresholdBufs t = threshold_bufs(*e, weights, previous, thresholds);
        for (u64 g = 0; g < t.weights.rows; ++g)
            rl::instance_thresholds(t.weights_of(g), t.f64, t.instances, t.thresholds_of(g));
    });
}

/// The arrays of mymyr_env_restored: the rows' task ids and count cache (the results), the source row of each (null:
/// each its own) and which rows took theirs.
struct RestoredBufs
{
    u64 rows = 0;
    View task_ids, counts;
    const i64* index = nullptr;
    const u8* mask = nullptr;
};

template<class Copy>
RestoredBufs restored_bufs(ffi::AnyBuffer task_ids_in, ffi::AnyBuffer counts_in, ffi::AnyBuffer index,
                           ffi::AnyBuffer mask, ffi::Result<ffi::AnyBuffer> task_ids,
                           ffi::Result<ffi::AnyBuffer> counts, const Copy& copy)
{
    RestoredBufs r;
    const View from = view(task_ids_in, "task_ids", ffi::DataType::S32, true);
    r.rows = from.rows;
    r.task_ids = view(*task_ids, "task_ids", ffi::DataType::S32, true);
    r.counts = view(*counts, "counts", ffi::DataType::U32, false);
    expect_rows(r.task_ids, r.rows, "task_ids");
    expect_rows(r.counts, r.rows, "counts");
    if (counts_in.size_bytes() != counts->size_bytes())
        fail("'counts' and its result have different shapes");
    const View rows = view(index, "index", ffi::DataType::U32, false, 2);
    const View m = view(mask, "mask", ffi::DataType::PRED, true);
    if (rows.count)
        expect_rows(rows, r.rows, "index");
    expect_rows(m, r.rows, "mask");
    r.index = rows.as<i64>();
    r.mask = m.as<u8>();
    copy(task_ids->untyped_data(), task_ids_in.untyped_data(), task_ids_in.size_bytes());
    copy(counts->untyped_data(), counts_in.untyped_data(), counts_in.size_bytes());
    return r;
}

ffi::Error env_restored_cpu(i64 handle, i64 source_rows, ffi::AnyBuffer task_ids_in, ffi::AnyBuffer counts_in,
                            ffi::AnyBuffer index, ffi::AnyBuffer mask, ffi::Result<ffi::AnyBuffer> task_ids,
                            ffi::Result<ffi::AnyBuffer> counts)
{
    return guarded([&] {
        const EntryPtr e = entry(handle);
        const RestoredBufs r = restored_bufs(task_ids_in, counts_in, index, mask, task_ids, counts, Host::copy);
        if (r.index)
            rl::restore_rows({}, r.rows, static_cast<u64>(source_rows), r.index, r.mask);
    });
}

ffi::Error expand_cpu(i64 handle, bool hashes, bool noops, bool drop, ffi::AnyBuffer states, ffi::AnyBuffer task_ids, ffi::Result<ffi::AnyBuffer> succ,
                      ffi::Result<ffi::AnyBuffer> schema, ffi::Result<ffi::AnyBuffer> binding,
                      ffi::Result<ffi::AnyBuffer> goal, ffi::Result<ffi::AnyBuffer> mask,
                      ffi::Result<ffi::AnyBuffer> count, ffi::RemainingRets rest)
{
    return guarded([&] {
        EntryPtr e = entry(handle);
        const View st = view(states, "states", ffi::DataType::U32, false, 2 * e->row_words());
        const i32* ids = task_ids_of(*e, view(task_ids, "task_ids", ffi::DataType::S32, true), st.rows);
        const PaddedBufs p = padded_results(*e, st.rows, succ, schema, binding, goal, mask, count, rest, hashes, noops, drop);
        std::lock_guard lock(e->host_mutex);
        u64 generated = 0;
        const u64 total = host_expand(*e, st, ids, p.derived.has_value(), hashes, noops, drop, generated,
                                      p.digests.generated ? p.digests.generated->as<i32>() : nullptr);
        rl::Expansion x;
        x.capacity = generated;
        x.words = e->W;
        x.numeric_words = e->NN;
        x.label_width = e->L;
        x.succ = e->scratch_succ.data();
        x.schema = e->scratch_schema.data();
        x.binding = e->scratch_binding.data();
        x.goal = e->scratch_goal.data();
        if (p.derived)
        {
            x.derived_words = e->suite->derived_words();
            x.derived = x.derived_words ? e->scratch_derived.data() : nullptr;
        }
        x.offsets = e->scratch_offsets.data();
        x.total = total;
        x.generated = generated;
        x.succ_hash = hashes ? e->scratch_hashes.data() : nullptr;
        x.noop = noops || drop ? e->scratch_noops.data() : nullptr;
        x.index = drop ? e->scratch_indices.data() : nullptr;
        rl::PaddedExpansion out = make_padded(*e, p);
        rl::pad(x, st.rows, out);
    });
}

// ---- mymyr_expand_flat

/// The state of one mymyr_expand_flat call site of an executable: its table and options, and per device the expander
/// that the call site's captured graphs own (a graph replays fixed addresses, so its scratch belongs to it alone; calls
/// outside a capture borrow an idle one).
using FlatShape = std::array<u64, 12>;
template<int Platform>
struct ExpandState
{
    static ffi::TypeId id;
    SuccessorsPtr entry;
    rl::ExpandOptions options;
#if defined(MYMYR_HAS_CUDA)
    struct Captured
    {
        std::shared_ptr<Successors::Device> device;
        Successors::Expander expander;
        FlatShape shape{};
        Captured() = default;
        Captured(Captured&&) = default;
        Captured(const Captured&) = delete;
        Captured& operator=(const Captured&) = delete;
        Captured& operator=(Captured&&) = delete;
        ~Captured()
        {
            if (device)
                Successors::retire(device->ctx, std::move(expander));
        }
    };
    std::mutex mutex;
    std::map<int, Captured> captured;
#endif
};
template<int Platform>
ffi::TypeId ExpandState<Platform>::id = {};
template<int Platform>
constexpr ffi::TypeInfo k_expand_state_info = ffi::MakeTypeInfo<ExpandState<Platform>>();
using CpuExpandState = ExpandState<0>;
using CudaExpandState = ExpandState<1>;

template<class State>
ffi::ErrorOr<std::unique_ptr<State>> expand_instantiate(ffi::Dictionary attrs)
{
    const auto handle = attrs.get<i64>("handle");
    const auto canonical = attrs.get<bool>("canonical_order"), witness = attrs.get<bool>("witness_pruning"),
               drop = attrs.get<bool>("drop_noops");
    if (!handle.has_value() || !canonical.has_value() || !witness.has_value() || !drop.has_value())
        return ffi::Error::InvalidArgument("mymyr: a call of mymyr_expand_flat needs its 'handle', 'canonical_order', "
                                           "'witness_pruning' and 'drop_noops' attributes");
    auto state = std::make_unique<State>();
    state->entry = ffi_registry().find_as<Successors>(handle.value());
    if (!state->entry)
        return ffi::Error::InvalidArgument(
            "mymyr: no table is registered under handle " + std::to_string(handle.value()) +
            " (it was collected; keep the table alive until its functions are compiled)");
    state->options.canonical_order = canonical.value();
    state->options.witness_pruning = witness.value();
    state->options.drop_noops = drop.value();
    return state;
}

/// The arrays of a flat expansion: N states of W atom words, room for M successors.
struct FlatBufs
{
    u64 N = 0, M = 0;
    u32 W = 0, NN = 0, L = 0, D = 0;
    const u64* states = nullptr;
    const i32* ids = nullptr;
    const u32* live = nullptr;
    i32 *status = nullptr, *generated = nullptr;
    rl::Expansion out;

    [[nodiscard]] rl::StateBatchView batch() const { return {states, N, W, 0, NN}; }
    [[nodiscard]] FlatShape shape() const
    {
        return {N, M, W, NN, L, D, u64{ids != nullptr}, u64{live != nullptr}, u64{out.succ != nullptr},
                u64{out.goal != nullptr}, u64{out.succ_hash != nullptr}, u64{out.noop != nullptr}};
    }
};

FlatBufs flat_bufs(const Successors& e, const rl::ExpandOptions& options, const ffi::RemainingArgs& ops,
                   const ffi::RemainingRets& rets)
{
    if (ops.size() != 3 || rets.size() != 12)
        fail("mymyr_expand_flat has 3 operands and 12 results");
    auto operand = [&](usize i, const char* name, ffi::DataType type, bool vector) {
        auto b = ops.get<ffi::AnyBuffer>(i);
        if (!b.has_value())
            fail(std::string("'") + name + "' must be a buffer");
        return view(*b, name, type, vector);
    };
    auto result = [&](usize i, const char* name, ffi::DataType type, bool vector, i64 cols = -1) {
        auto b = rets.get<ffi::AnyBuffer>(i);
        if (!b.has_value())
            fail(std::string("'") + name + "' must be a buffer");
        return view(**b, name, type, vector, cols);
    };
    FlatBufs f;
    const View states = operand(0, "states", ffi::DataType::U32, false);
    f.NN = e.suite->numeric_words();
    if (states.cols % 2 || states.cols / 2 <= f.NN)
        fail("'states' must have two uint32 columns per word of a state row");
    f.N = states.rows;
    f.W = static_cast<u32>(states.cols / 2) - f.NN;
    f.states = states.as<u64>();
    const View ids = operand(1, "task_ids", ffi::DataType::S32, true);
    if (ids.count || e.suite->size() > 1)
        expect_rows(ids, f.N, "task_ids");
    f.ids = ids.as<i32>();
    const View live = operand(2, "live", ffi::DataType::U32, true);
    if (live.count > 1)
        fail("'live' is one count of live states, or empty");
    f.live = live.as<u32>();

    const View parent = result(1, "parent", ffi::DataType::S32, true);
    f.M = parent.rows;
    // an array that is not wanted has no rows
    auto rows = [&](const View& v, const char* name, bool required) {
        if (v.rows != f.M && (required || v.count))
            fail(std::string("'") + name + "' has " + std::to_string(v.rows) + " rows; the capacity is " +
                 std::to_string(f.M));
        return v;
    };
    rl::Expansion& x = f.out;
    x.capacity = f.M;
    x.words = f.W;
    x.numeric_words = f.NN;
    x.succ = rows(result(0, "succ", ffi::DataType::U32, false, 2 * (i64{f.W} + f.NN)), "succ", false).as<u64>();
    x.parent = parent.as<i32>();
    x.schema = rows(result(2, "schema", ffi::DataType::S32, true), "schema", true).as<i32>();
    const View binding = rows(result(3, "binding", ffi::DataType::S32, false), "binding", true);
    if (binding.cols < e.suite->label_width())
        fail("'binding' needs at least " + std::to_string(e.suite->label_width()) +
             " columns (the largest schema arity)");
    f.L = x.label_width = static_cast<u32>(binding.cols);
    x.binding = binding.as<i32>();
    x.goal = rows(result(4, "goal", ffi::DataType::PRED, true), "goal", false).as<u8>();
    const View offsets = result(5, "offsets", ffi::DataType::S32, true);
    if (offsets.rows != f.N + 1)
        fail("'offsets' must have N + 1 entries");
    x.offsets = offsets.as<i32>();
    const View status = result(6, "status", ffi::DataType::S32, true);
    const View generated = result(7, "generated", ffi::DataType::S32, true);
    if (status.count != 1 || generated.count != 1)
        fail("'status' and 'generated' are one int32 word each");
    f.status = status.as<i32>();
    f.generated = generated.as<i32>();
    const View derived = rows(result(8, "derived", ffi::DataType::U32, false), "derived", false);
    if (derived.count)
    {
        if (derived.cols != 2 * u64{e.suite->derived_words()})
            fail("derived words have the wrong row width");
        if (!x.succ)
            fail("derived words need the successor rows");
        f.D = x.derived_words = e.suite->derived_words();
        x.derived = derived.as<u64>();
    }
    x.succ_hash = rows(result(9, "succ_hash", ffi::DataType::U32, false, 2), "succ_hash", false).as<u64>();
    x.noop = rows(result(10, "noop", ffi::DataType::PRED, true), "noop", false).as<u8>();
    x.index = rows(result(11, "index", ffi::DataType::S32, true), "index", options.drop_noops).as<i32>();
    return f;
}

/// The status of a batch with a successor value that is not an int32: invalid (bit 1), and why (bit 2).
constexpr i32 k_status_not_int32 = 6;

/// The status word of an expansion that ran on the host's counts.
i32 status_of(const rl::Expansion& x)
{
    return (x.generated > x.capacity || x.total > x.capacity ? 1 : 0) | (x.words_needed > x.words ? 2 : 0);
}

ffi::Error expand_flat_cpu(CpuExpandState* state, ffi::Dictionary, ffi::RemainingArgs ops, ffi::RemainingRets rets)
{
    return guarded([&] {
        const FlatBufs f = flat_bufs(*state->entry, state->options, ops, rets);
        ++state->entry->cpu_calls;
        rl::StateBatchView in = f.batch();
        if (f.live)
            in.rows = std::min<u64>(in.rows, *f.live);
        std::memset(f.out.offsets, 0, (f.N + 1) * sizeof(i32));
        rl::Expansion x = f.out;
        try
        {
            rl::expand(*state->entry->suite, in, f.ids, x, state->options);
            *f.status = status_of(x);
            *f.generated = static_cast<i32>(x.generated);
        }
        catch (const std::length_error&)  // more successors than an int32 counts
        {
            std::memset(f.out.offsets, 0, (f.N + 1) * sizeof(i32));
            *f.status = 1;
            *f.generated = 0;
        }
        catch (const std::invalid_argument&)  // (the arrays are checked: a state or a task id)
        {
            std::memset(f.out.offsets, 0, (f.N + 1) * sizeof(i32));
            *f.status = 2;
            *f.generated = 0;
        }
        catch (const std::overflow_error&)  // a successor's numeric value is not an int32
        {
            std::memset(f.out.offsets, 0, (f.N + 1) * sizeof(i32));
            *f.status = k_status_not_int32;
            *f.generated = 0;
        }
    });
}

XLA_FFI_DEFINE_HANDLER_SYMBOL(mymyr_ffi_expand_flat_instantiate_cpu, expand_instantiate<CpuExpandState>,
                              ffi::Ffi::BindInstantiate().Attrs());
XLA_FFI_DEFINE_HANDLER_SYMBOL(
    mymyr_ffi_expand_flat_cpu, expand_flat_cpu,
    ffi::Ffi::Bind().Ctx<ffi::State<CpuExpandState>>().Attrs().RemainingArgs().RemainingRets());

#define MYMYR_THRESHOLDS_BINDING .Arg<ffi::AnyBuffer>().Arg<ffi::AnyBuffer>().Ret<ffi::AnyBuffer>()
#define MYMYR_RESTORED_BINDING                                                                                         \
    .Attr<i64>("source_rows")                                                                                          \
        .Arg<ffi::AnyBuffer>()                                                                                         \
        .Arg<ffi::AnyBuffer>()                                                                                         \
        .Arg<ffi::AnyBuffer>()                                                                                         \
        .Arg<ffi::AnyBuffer>()                                                                                         \
        .Ret<ffi::AnyBuffer>()                                                                                         \
        .Ret<ffi::AnyBuffer>()
#define MYMYR_VISIT_RETS                                                                                                \
    .Ret<ffi::AnyBuffer>() .Ret<ffi::AnyBuffer>() .Ret<ffi::AnyBuffer>()
#define MYMYR_RETS8                                                                                                     \
    .Ret<ffi::AnyBuffer>()                                                                                              \
        .Ret<ffi::AnyBuffer>()                                                                                          \
        .Ret<ffi::AnyBuffer>()                                                                                          \
        .Ret<ffi::AnyBuffer>()                                                                                          \
        .Ret<ffi::AnyBuffer>()                                                                                          \
        .Ret<ffi::AnyBuffer>()                                                                                          \
        .Ret<ffi::AnyBuffer>()                                                                                          \
        .Ret<ffi::AnyBuffer>()
#define MYMYR_INIT_BINDING .Arg<ffi::AnyBuffer>() MYMYR_RETS8 MYMYR_VISIT_RETS
#define MYMYR_RESET_BINDING .Attr<bool>("keep_goals").Attr<bool>("clear_visited").RemainingArgs().RemainingRets()
#define MYMYR_REFRESH_BINDING                                                                                           \
    .Arg<ffi::AnyBuffer>()                                                                                              \
        .Arg<ffi::AnyBuffer>()                                                                                          \
        .Arg<ffi::AnyBuffer>()                                                                                          \
        .Arg<ffi::AnyBuffer>()                                                                                          \
        .Arg<ffi::AnyBuffer>()                                                                                          \
        .Arg<ffi::AnyBuffer>()                                                                                          \
        .Ret<ffi::AnyBuffer>()                                                                                          \
        .Ret<ffi::AnyBuffer>()                                                                                          \
        .Ret<ffi::AnyBuffer>()                                                                                          \
        .Ret<ffi::AnyBuffer>()
#define MYMYR_STEP_BINDING .Attr<ffi::Span<const i64>>("capacities").RemainingArgs().RemainingRets()
#define MYMYR_EXPAND_ATTRS .Attr<bool>("hashes").Attr<bool>("noops").Attr<bool>("drop_noops")
#define MYMYR_EXPAND_BINDING                                                                                            \
    .Arg<ffi::AnyBuffer>()                                                                                              \
        .Arg<ffi::AnyBuffer>()                                                                                          \
        .Ret<ffi::AnyBuffer>()                                                                                          \
        .Ret<ffi::AnyBuffer>()                                                                                          \
        .Ret<ffi::AnyBuffer>()                                                                                          \
        .Ret<ffi::AnyBuffer>()                                                                                          \
        .Ret<ffi::AnyBuffer>()                                                                                          \
        .Ret<ffi::AnyBuffer>()                                                                                          \
        .RemainingRets()

XLA_FFI_DEFINE_HANDLER_SYMBOL(mymyr_ffi_env_init_cpu, env_init_cpu, ffi::Ffi::Bind().Attr<i64>("handle") MYMYR_INIT_BINDING);
XLA_FFI_DEFINE_HANDLER_SYMBOL(mymyr_ffi_env_reset_cpu, env_reset_cpu,
                              ffi::Ffi::Bind().Attr<i64>("handle") MYMYR_RESET_BINDING);
XLA_FFI_DEFINE_HANDLER_SYMBOL(mymyr_ffi_env_refresh_cpu, env_refresh_cpu,
                              ffi::Ffi::Bind().Attr<i64>("handle") MYMYR_REFRESH_BINDING);
XLA_FFI_DEFINE_HANDLER_SYMBOL(mymyr_ffi_env_step_cpu, env_step_cpu, ffi::Ffi::Bind().Attr<i64>("handle") MYMYR_STEP_BINDING);
XLA_FFI_DEFINE_HANDLER_SYMBOL(mymyr_ffi_env_make_starts_cpu, env_make_starts_cpu,
                              ffi::Ffi::Bind().Attr<i64>("handle").RemainingArgs().RemainingRets());
XLA_FFI_DEFINE_HANDLER_SYMBOL(mymyr_ffi_expand_cpu, expand_cpu, ffi::Ffi::Bind().Attr<i64>("handle") MYMYR_EXPAND_ATTRS MYMYR_EXPAND_BINDING);

XLA_FFI_DEFINE_HANDLER_SYMBOL(mymyr_ffi_instance_thresholds_cpu, instance_thresholds_cpu,
                              ffi::Ffi::Bind().Attr<i64>("handle") MYMYR_THRESHOLDS_BINDING);
XLA_FFI_DEFINE_HANDLER_SYMBOL(mymyr_ffi_env_restored_cpu, env_restored_cpu,
                              ffi::Ffi::Bind().Attr<i64>("handle") MYMYR_RESTORED_BINDING);

// ---- CUDA

#if defined(MYMYR_HAS_CUDA)
/// Device calls: in-place operands reach their results by a stream-ordered copy.
struct OnStream
{
    cudaStream_t s;
    void operator()(void* dst, const void* src, u64 bytes) const
    {
        if (dst != src && bytes)
            cuda::check(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, s), "cudaMemcpyAsync");
    }
};

/// The device environment of a call on states with (`cached`) or without the fast path's cache columns.
cuda::DeviceEnv& path_env(Entry& e, Entry::Device& d, bool cached)
{
    auto& env = cached ? d.fast : d.general;
    if (!env)
    {
        if (cached && e.path == "general")
            fail("the environment runs the general path (path='general'): 'counts' and 'views' must have 0 columns");
        env = std::make_unique<cuda::DeviceEnv>(d.ctx, e.suite, e.cfg,
                                                cached ? cuda::DeviceEnv::Path::Fast : cuda::DeviceEnv::Path::General);
    }
    return *env;
}

/// The device environment of a call: the fast path for the fast path's cache columns, the general path for none.
cuda::DeviceEnv& device_env(Entry& e, Entry::Device& d, const StateBufs& s)
{
    if (!s.counts.cols && !s.views.cols)
        return path_env(e, d, false);
    (void)path_env(e, d, true);
    if (s.counts.cols != d.fast->cache_schemas() || s.views.cols != 2 * d.fast->cache_view_words())
        fail("the cache arrays of the fast path are counts [N, " + std::to_string(d.fast->cache_schemas()) +
             "] and views [N, " + std::to_string(2 * d.fast->cache_view_words()) + "] (uint32), or both [N, 0] for the "
             "general path");
    return *d.fast;
}

/// The device environment that a call without a state runs on: the one there is, else the one that the entry's path
/// chooses.
cuda::DeviceEnv& some_env(Entry& e, Entry::Device& d)
{
    if (d.fast)
        return *d.fast;
    if (!d.general)
    {
        auto env = std::make_unique<cuda::DeviceEnv>(d.ctx, e.suite, e.cfg,
                                                     e.path == "general" ? cuda::DeviceEnv::Path::General
                                                                         : cuda::DeviceEnv::Path::Auto);
        if (env->fast())
            return *(d.fast = std::move(env));
        d.general = std::move(env);
    }
    return *d.general;
}

ffi::Error env_init_cuda(cudaStream_t st, i32 ordinal, i64 handle, ffi::AnyBuffer task_ids,
                         ffi::Result<ffi::AnyBuffer> states, ffi::Result<ffi::AnyBuffer> steps,
                         ffi::Result<ffi::AnyBuffer> count, ffi::Result<ffi::AnyBuffer> counts,
                         ffi::Result<ffi::AnyBuffer> views, ffi::Result<ffi::AnyBuffer> goal_pos,
                         ffi::Result<ffi::AnyBuffer> goal_neg, ffi::Result<ffi::AnyBuffer> at_goal, ffi::Result<ffi::AnyBuffer> visited,
                         ffi::Result<ffi::AnyBuffer> visited_count, ffi::Result<ffi::AnyBuffer> visited_status)
{
    return guarded([&] {
        const cuda::DeviceGuard guard(ordinal);
        const cuda::CallScope scope("Env.reset");
        EntryPtr e = entry(handle);
        ffi::Result<ffi::AnyBuffer> res[] = {states, steps, count, counts, views, goal_pos, goal_neg, at_goal,
                                         visited, visited_count, visited_status};
        const StateBufs s = state_results(*e, res, nullptr, Fields{}, OnStream{st});
        const u64 N = s.states.rows;
        i32* ids = task_ids_of(*e, view(task_ids, "task_ids", ffi::DataType::S32, true), N);
        auto d = e->device(ordinal);
        std::lock_guard lock(d->mutex);
        cuda::DeviceEnv& env = device_env(*e, *d, s);
        env.set_stream(st);
        // the env writes a row's own instance's views (V_i of the widest V words): zero the rest, so that every byte
        // of the state pytree is defined (XLA's output buffers are not initialized)
        if (views->size_bytes())
            cuda::check(cudaMemsetAsync(views->untyped_data(), 0, views->size_bytes(), st), "cudaMemsetAsync (views)");
        rl::EnvBatch b = make_batch(*e, s, N, ids);
        if (visited_count->size_bytes())
            cuda::check(cudaMemsetAsync(visited_count->untyped_data(), 0, visited_count->size_bytes(), st),
                        "cudaMemsetAsync (visited_count)");
        if (visited_status->size_bytes())
            cuda::check(cudaMemsetAsync(visited_status->untyped_data(), 0, visited_status->size_bytes(), st),
                        "cudaMemsetAsync (visited_status)");
        env.reset(b, nullptr, s.count.as<i32>());
    });
}

ffi::Error env_reset_cuda(cudaStream_t st, i32 ordinal, i64 handle, bool keep_goals, bool clear_visited,
                          ffi::RemainingArgs args, ffi::RemainingRets rets)
{
    return guarded([&] {
        const cuda::DeviceGuard guard(ordinal);
        const cuda::CallScope scope("Env.reset");
        EntryPtr e = entry(handle);
        const ResetCall c = reset_call(*e, clear_visited, args, rets, OnStream{st});
        const u64 N = c.s.states.rows;
        i32* ids = e->multi() ? c.s.task_ids.as<i32>() : nullptr;
        auto d = e->device(ordinal);
        std::lock_guard lock(d->mutex);
        cuda::DeviceEnv& env = device_env(*e, *d, c.s);
        env.set_stream(st);
        rl::EnvBatch b = make_batch(*e, c.s, N, ids);
        b.bank = c.bank;
        if (clear_visited)
            env.clear_visited(b, c.mask.as<u8>());
        else
            env.reset(b, c.mask.as<u8>(), c.s.count.as<i32>(), keep_goals);
    });
}

ffi::Error env_make_starts_cuda(cudaStream_t st, i32 ordinal, i64 handle, ffi::RemainingArgs args,
                                ffi::RemainingRets rets)
{
    return guarded([&] {
        const cuda::DeviceGuard guard(ordinal);
        const cuda::CallScope scope("Env.make_starts");
        EntryPtr e = entry(handle);
        const MakeStartsCall c = make_starts_call(*e, args, rets, OnStream{st});
        auto d = e->device(ordinal);
        std::lock_guard lock(d->mutex);
        // the path of the bank's caches, which the calls that take the bank share
        cuda::DeviceEnv& env = path_env(*e, *d, c.bank.cache_words != 0);
        env.set_stream(st);
        env.write_starts(c.bank, c.starts, c.mask);
    });
}

ffi::Error env_refresh_cuda(cudaStream_t st, i32 ordinal, i64 handle, ffi::AnyBuffer states, ffi::AnyBuffer task_ids,
                            ffi::AnyBuffer counts_in, ffi::AnyBuffer views_in, ffi::AnyBuffer goal_pos,
                            ffi::AnyBuffer goal_neg, ffi::Result<ffi::AnyBuffer> count,
                            ffi::Result<ffi::AnyBuffer> counts, ffi::Result<ffi::AnyBuffer> views,
                            ffi::Result<ffi::AnyBuffer> at_goal)
{
    return guarded([&] {
        const cuda::DeviceGuard guard(ordinal);
        const cuda::CallScope scope("Env.refresh");
        EntryPtr e = entry(handle);
        const StateBufs s = refresh_bufs(*e, states, goal_pos, goal_neg, count, counts, views, at_goal);
        i32* ids = task_ids_of(*e, view(task_ids, "task_ids", ffi::DataType::S32, true), s.states.rows);
        // the cache is recomputed: the operands' contents do not matter, only that the results are the arrays
        (void)counts_in;
        (void)views_in;
        auto d = e->device(ordinal);
        std::lock_guard lock(d->mutex);
        cuda::DeviceEnv& env = device_env(*e, *d, s);
        env.set_stream(st);
        rl::EnvBatch b = make_batch(*e, s, s.states.rows, ids);
        env.refresh(b, s.count.as<i32>());
    });
}

ffi::Error instance_thresholds_cuda(cudaStream_t st, i32 ordinal, i64 handle, ffi::AnyBuffer weights,
                                    ffi::AnyBuffer previous, ffi::Result<ffi::AnyBuffer> thresholds)
{
    return guarded([&] {
        const cuda::DeviceGuard guard(ordinal);
        const cuda::CallScope scope("Env.instance_thresholds");
        const EntryPtr e = entry(handle);
        const ThresholdBufs t = threshold_bufs(*e, weights, previous, thresholds);
        // invalid weights leave the table that is there
        OnStream{st}(thresholds->untyped_data(), previous.untyped_data(), previous.size_bytes());
        const auto d = e->device(ordinal);
        std::lock_guard lock(d->mutex);
        cuda::DeviceEnv& env = some_env(*e, *d);
        env.set_stream(st);
        for (u64 g = 0; g < t.weights.rows; ++g)
            env.set_instance_weights(t.weights_of(g), t.f64, t.thresholds_of(g));
    });
}

ffi::Error env_restored_cuda(cudaStream_t st, i32 ordinal, i64 handle, i64 source_rows, ffi::AnyBuffer task_ids_in,
                             ffi::AnyBuffer counts_in, ffi::AnyBuffer index, ffi::AnyBuffer mask,
                             ffi::Result<ffi::AnyBuffer> task_ids, ffi::Result<ffi::AnyBuffer> counts)
{
    return guarded([&] {
        const cuda::DeviceGuard guard(ordinal);
        const cuda::CallScope scope("Env.restore");
        const EntryPtr e = entry(handle);
        const RestoredBufs r = restored_bufs(task_ids_in, counts_in, index, mask, task_ids, counts, OnStream{st});
        const auto d = e->device(ordinal);
        std::lock_guard lock(d->mutex);
        cuda::DeviceEnv& env = path_env(*e, *d, r.counts.cols != 0);
        if (r.counts.cols && r.counts.cols != env.cache_schemas())
            fail("'counts' must have the " + std::to_string(env.cache_schemas()) + " columns of the fast path, not " +
                 std::to_string(r.counts.cols));
        env.set_stream(st);
        // the columns were gathered by XLA: without an index every row comes from its own
        env.restore({}, r.rows, r.index ? static_cast<u64>(source_rows) : r.rows, r.index, r.mask, r.task_ids.as<i32>(),
                    r.counts.cols ? r.counts.as<u32>() : nullptr);
    });
}

ffi::Error env_step_cuda(cudaStream_t st, i32 ordinal, i64 handle, ffi::Span<const i64> capacities,
                         ffi::RemainingArgs args, ffi::RemainingRets rets)
{
    return guarded([&] {
        const cuda::DeviceGuard guard(ordinal);
        const cuda::CallScope scope("Env.step");
        EntryPtr e = entry(handle);
        const StepCall c = step_call(*e, capacities, args, rets, OnStream{st});
        auto d = e->device(ordinal);
        std::lock_guard lock(d->mutex);
        if (c.o.revisited.count)
            cuda::check(cudaMemsetAsync(c.o.revisited.data, 0, c.o.revisited.count, st), "cudaMemsetAsync (revisited)");
        cuda::DeviceEnv& env = device_env(*e, *d, c.s);
        env.set_stream(st);
        auto [b, out] = step_batch(*e, c);
        step_env(*e, env, b, out, c);
        if (c.provided)
            cuda::check(cuda::envk::launch_inputs(*c.provided, st), "launch_inputs");
    });
}

cuda::SuiteExpander& device_expander(Entry& e, Entry::Device& d, cudaStream_t s)
{
    if (!d.expander)
        d.expander = std::make_unique<cuda::SuiteExpander>(d.ctx, e.suite, s);
    d.expander->set_stream(s);
    return *d.expander;
}

/// The expansion of `st` on the device into the slot's flat scratch (all successors): the flat arrays.
rl::Expansion device_expand(Entry& e, Entry::Device& d, const View& st, const i32* ids, cudaStream_t s, bool derived, bool hashes, bool noops, bool drop)
{
    cuda::SuiteExpander& x0 = device_expander(e, d, s);
    rl::ExpandOptions opt;
    set_order(e, opt);
    opt.drop_noops = drop;
    const u64 N = st.rows;
    const u64 total = x0.count(rl::StateBatchView{st.as<u64>(), N, e.W, 0, e.NN}, ids, opt);
    rl::Expansion x;
    x.capacity = std::min(total, rl::k_max_rows);  // more successors: the write raises
    x.words = e.W;
    x.numeric_words = e.NN;
    x.label_width = e.L;
    const u64 rows = std::max<u64>(x.capacity, 1);
    x.succ = static_cast<u64*>(d.succ.ensure(d.ctx, rows * e.row_words() * 8, s));
    x.schema = static_cast<i32*>(d.schema.ensure(d.ctx, rows * 4, s));
    x.binding = static_cast<i32*>(d.binding.ensure(d.ctx, rows * e.L * 4, s));
    x.goal = static_cast<u8*>(d.goal.ensure(d.ctx, rows, s));
    if (derived)
    {
        x.derived_words = e.suite->derived_words();
        x.derived = x.derived_words ? static_cast<u64*>(d.derived.ensure(d.ctx, rows * x.derived_words * 8, s)) : nullptr;
    }
    x.offsets = static_cast<i32*>(d.offsets.ensure(d.ctx, (N + 1) * 4, s));
    if (hashes) x.succ_hash = static_cast<u64*>(d.hashes.ensure(d.ctx, rows * 8, s));
    if (noops || drop) x.noop = static_cast<u8*>(d.noops.ensure(d.ctx, rows, s));
    if (drop) x.index = static_cast<i32*>(d.indices.ensure(d.ctx, rows * 4, s));
    x0.write(x);
    if (x.words_needed > e.W)
        fail("a successor needs " + std::to_string(x.words_needed) + " words; the rows have " + std::to_string(e.W));
    return x;
}

ffi::Error expand_cuda(cudaStream_t st, i32 ordinal, i64 handle, bool hashes, bool noops, bool drop, ffi::AnyBuffer states, ffi::AnyBuffer task_ids,
                       ffi::Result<ffi::AnyBuffer> succ, ffi::Result<ffi::AnyBuffer> schema,
                       ffi::Result<ffi::AnyBuffer> binding, ffi::Result<ffi::AnyBuffer> goal,
                       ffi::Result<ffi::AnyBuffer> mask, ffi::Result<ffi::AnyBuffer> count, ffi::RemainingRets rest)
{
    return guarded([&] {
        const cuda::DeviceGuard guard(ordinal);
        EntryPtr e = entry(handle);
        const View sv = view(states, "states", ffi::DataType::U32, false, 2 * e->row_words());
        const i32* ids = task_ids_of(*e, view(task_ids, "task_ids", ffi::DataType::S32, true), sv.rows);
        const PaddedBufs p = padded_results(*e, sv.rows, succ, schema, binding, goal, mask, count, rest, hashes, noops, drop);
        if (sv.rows == 0)
            return;  // no state: every output, the per-state generated counts included, is empty
        const cuda::WaitScope scope("Env.expand", "the number of successors");
        auto d = e->device(ordinal);
        std::lock_guard lock(d->mutex);
        cuda::DeviceGuard g(ordinal);
        const rl::Expansion x = device_expand(*e, *d, sv, ids, st, p.derived.has_value(), hashes, noops, drop);
        rl::PaddedExpansion out = make_padded(*e, p);
        d->expander->pad(x, sv.rows, out);
        if (p.digests.generated)
        {
            // each state's successors before dropping, so that a vmapped call keeps one count per state
            const i32* full = drop ? d->expander->generated_offsets() : x.offsets;
            cuda::check(cuda::launch_segment_counts(full, sv.rows, p.digests.generated->as<i32>(), st),
                        "launch_segment_counts");
        }
    });
}

/// The bounded expansion of `f` on the expander's stream: nothing waits.
void expand_flat_async(cuda::SuiteExpander& x, const FlatBufs& f, const rl::ExpandOptions& options)
{
    if (const std::string why = x.async_unsupported(f.N, options, f.batch().words); !why.empty())
        fail("expand_flat: the call was traced for the CPU and runs on CUDA, where it has to wait: " + why +
             ". Trace it with device= the device it runs on, or without device");
    rl::Expansion out = f.out;
    x.expand_async(f.batch(), f.ids, out, reinterpret_cast<u32*>(f.status), options, f.live);
    const i32* counts = options.drop_noops ? x.generated_offsets() : out.offsets;
    cuda::check(cudaMemcpyAsync(f.generated, counts + f.N, sizeof(i32), cudaMemcpyDeviceToDevice, x.stream()),
                "cudaMemcpyAsync (generated)");
}

/// An expander whose scratch holds an expansion of the shape and options of `like`: it has run one, over initial
/// states and into arrays of its own, on its context's stream.
Successors::Expander sized_expander(const Successors::Device& d, const FlatBufs& like, const rl::ExpandOptions& options)
{
    const cuda::PassiveWaits constructing;
    const cuda::detail::RelaxedCaptureScope capture_mode;
    const cuda::DeviceGuard guard(d.ctx->device());
    Successors::Expander e = d.make();
    const cudaStream_t s = d.ctx->stream();
    const cuda::HostWait sized("the scratch of a captured expansion");
    std::vector<cuda::DeviceBuffer> arrays;
    auto own = [&]<class T>(T*& at, u64 n) {
        if (!at)
            return;
        arrays.emplace_back(d.ctx, n * sizeof(T), s);
        at = static_cast<T*>(arrays.back().data());
    };
    FlatBufs f = like;
    const u64 RW = u64{f.W} + f.NN;
    u64* states = const_cast<u64*>(f.states);
    i32* ids = const_cast<i32*>(f.ids);
    u32* live = const_cast<u32*>(f.live);
    own(states, f.N * RW);
    own(ids, f.N);
    own(live, 1);
    std::vector<u64> rows(states ? f.N * RW : 0);
    for (u64 i = 0; states && i < f.N; ++i)
        d.suite->initial_row(0, rows.data() + i * RW, f.W, f.NN);
    const u32 all = static_cast<u32>(f.N);
    sized.copy(states, rows.data(), rows.size() * sizeof(u64), cudaMemcpyHostToDevice, s);
    if (ids)
        cuda::check(cudaMemsetAsync(ids, 0, f.N * sizeof(i32), s), "cudaMemsetAsync");
    if (live)
        sized.copy(live, &all, sizeof(u32), cudaMemcpyHostToDevice, s);
    f.states = states;
    f.ids = ids;
    f.live = live;
    rl::Expansion& o = f.out;
    own(o.succ, f.M * RW);
    own(o.parent, f.M);
    own(o.schema, f.M);
    own(o.binding, f.M * f.L);
    own(o.goal, f.M);
    own(o.offsets, f.N + 1);
    own(o.derived, f.M * f.D);
    own(o.succ_hash, f.M);
    own(o.noop, f.M);
    own(o.index, f.M);
    own(f.status, 1);
    own(f.generated, 1);
    expand_flat_async(*e.x, f, options);
    sized.stream(s);
    return e;
}

ffi::Error expand_flat_cuda(cudaStream_t st, i32 ordinal, CudaExpandState* state, ffi::Dictionary,
                            ffi::RemainingArgs ops, ffi::RemainingRets rets)
{
    return guarded([&] {
        const cuda::DeviceGuard guard(ordinal);
        const cuda::CallScope scope("expand_flat");
        Successors& e = *state->entry;
        const FlatBufs f = flat_bufs(e, state->options, ops, rets);
        ++e.cuda_calls;
        const auto d = e.device(ordinal);
        cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
        cuda::check(cudaStreamIsCapturing(st, &capture), "cudaStreamIsCapturing");
        if (capture == cudaStreamCaptureStatusNone)
        {
            const Successors::Lease x(*d, st);
            expand_flat_async(*x, f, state->options);
            return;
        }
        ++e.captured_calls;
        std::lock_guard lock(state->mutex);
        CudaExpandState::Captured& own = state->captured[ordinal];
        if (!own.expander.x || own.shape != f.shape())
        {
            if (own.device)
                Successors::retire(own.device->ctx, std::move(own.expander));
            own.device = d;
            own.expander = sized_expander(*d, f, state->options);
            own.shape = f.shape();
        }
        own.expander.x->set_stream(st);
        expand_flat_async(*own.expander.x, f, state->options);
    });
}

/// The initialize stage: uploads the table to the device once, so that the execute stage does not.
ffi::Error expand_flat_initialize_cuda(i32 ordinal, CudaExpandState* state, ffi::Dictionary, ffi::RemainingArgs,
                                       ffi::RemainingRets)
{
    return guarded([&] {
        const cuda::DeviceGuard guard(ordinal);
        state->entry->device(ordinal)->prepare();
    });
}

/// The same expansion for the tables and batches expand_async refuses: it reads the number of successors back.
ffi::Error expand_flat_sync_cuda(cudaStream_t st, i32 ordinal, CudaExpandState* state, ffi::Dictionary,
                                 ffi::RemainingArgs ops, ffi::RemainingRets rets)
{
    return guarded([&] {
        const cuda::DeviceGuard guard(ordinal);
        Successors& e = *state->entry;
        const FlatBufs f = flat_bufs(e, state->options, ops, rets);
        ++e.cuda_calls;
        std::optional<cuda::WaitScope> scope;
        if (f.N)
            scope.emplace("expand_flat", "the number of successors");
        const auto d = e.device(ordinal);
        const Successors::Lease x(*d, st);
        rl::StateBatchView in = f.batch();
        if (f.live && f.N)
        {
            u32 live = 0;
            const cuda::HostWait rows("the number of live rows");
            rows.copy(&live, f.live, sizeof(u32), cudaMemcpyDeviceToHost, st);
            rows.stream(st);
            in.rows = std::min<u64>(in.rows, live);
        }
        auto clear = [&] {
            cuda::check(cudaMemsetAsync(f.out.offsets, 0, (f.N + 1) * sizeof(i32), st), "cudaMemsetAsync (offsets)");
        };
        clear();
        rl::Expansion out = f.out;
        i32 status = 0;
        u32 generated = 0;
        try
        {
            x->expand(in, f.ids, out, state->options);
            status = status_of(out);
            generated = static_cast<u32>(out.generated);
        }
        catch (const std::length_error&)  // more successors than an int32 counts
        {
            clear();
            status = 1;
        }
        catch (const std::invalid_argument&)  // (the arrays are checked: a state or a task id)
        {
            clear();
            status = 2;
        }
        catch (const std::overflow_error&)  // a successor's numeric value is not an int32
        {
            clear();
            status = k_status_not_int32;
        }
        cuda::check(cuda::launch_expansion_generated(static_cast<u32>(status), reinterpret_cast<u32*>(f.status), st),
                    "launch_expansion_generated (status)");
        cuda::check(cuda::launch_expansion_generated(generated, reinterpret_cast<u32*>(f.generated), st),
                    "launch_expansion_generated");
    });
}

/// The initialize stage of the environment calls (before XLA runs a call, or traces it into a command buffer by
/// stream capture): makes the device's environment (the first call on a device uploads the tables) and sizes the fast
/// path's scratch for the call's rows, so that the execute stage does neither.
/// `first` is the call's first operand: the states [..., 2 RW], or (vector) the task ids of mymyr_env_init.
ffi::Error env_initialize_cuda(i32 ordinal, const ffi::Dictionary& attrs, const ffi::AnyBuffer& first, bool vector)
{
    return guarded([&] {
        const cuda::DeviceGuard guard(ordinal);
        const auto handle = attrs.get<i64>("handle");
        if (!handle.has_value())
            fail("an environment call without its 'handle' attribute");
        EntryPtr e = entry(handle.value());
        const auto dims = first.dimensions();
        u64 rows = first.element_count();
        if (!vector && dims.size() > 0)
        {
            rows = 1;
            for (usize i = 0; i + 1 < dims.size(); ++i)
                rows *= static_cast<u64>(dims[i]);
        }
        auto d = e->device(ordinal);
        std::lock_guard lock(d->mutex);
        (void)some_env(*e, *d);
        if (d->fast)
            d->fast->reserve(rows);
    });
}
ffi::Error env_initialize_rows_cuda(i32 ordinal, ffi::Dictionary attrs, ffi::AnyBuffer states, ffi::RemainingArgs,
                                    ffi::RemainingRets)
{
    return env_initialize_cuda(ordinal, attrs, states, false);
}
ffi::Error env_initialize_ids_cuda(i32 ordinal, ffi::Dictionary attrs, ffi::AnyBuffer task_ids, ffi::RemainingArgs,
                                   ffi::RemainingRets)
{
    return env_initialize_cuda(ordinal, attrs, task_ids, true);
}
/// Of mymyr_instance_thresholds: the environment, whose construction allocates the call's scratch.
ffi::Error instance_thresholds_initialize_cuda(i32 ordinal, ffi::Dictionary attrs, ffi::AnyBuffer, ffi::RemainingArgs,
                                               ffi::RemainingRets)
{
    return guarded([&] {
        const cuda::DeviceGuard guard(ordinal);
        const auto handle = attrs.get<i64>("handle");
        if (!handle.has_value())
            fail("an environment call without its 'handle' attribute");
        const EntryPtr e = entry(handle.value());
        const auto d = e->device(ordinal);
        std::lock_guard lock(d->mutex);
        (void)some_env(*e, *d);
    });
}
/// Of mymyr_env_restored: the environment of the states' path, and the fast path's scratch for the call's rows.
ffi::Error env_restored_initialize_cuda(i32 ordinal, ffi::Dictionary attrs, ffi::AnyBuffer task_ids,
                                        ffi::AnyBuffer counts, ffi::RemainingArgs, ffi::RemainingRets)
{
    return guarded([&] {
        const cuda::DeviceGuard guard(ordinal);
        const auto handle = attrs.get<i64>("handle");
        if (!handle.has_value())
            fail("an environment call without its 'handle' attribute");
        const EntryPtr e = entry(handle.value());
        const auto d = e->device(ordinal);
        std::lock_guard lock(d->mutex);
        const bool cached = view(counts, "counts", ffi::DataType::U32, false).cols != 0;
        cuda::DeviceEnv& env = path_env(*e, *d, cached);
        if (cached)
            env.reserve(task_ids.element_count());
    });
}

// The environment calls enqueue the same kernels for the same shapes and attributes, synchronize nothing and allocate
// nothing on the fast path (the initialize stage sized the scratch), so XLA may trace them into command buffers (CUDA
// graphs); init, reset, restored rows and the instance thresholds do so on the general path too. The general path's
// refresh and step synchronize on the successor count: the targets mymyr_env_refresh_sync and mymyr_env_step_sync run
// them outside command buffers (the same handlers without the trait; mymyr.rl.jax picks them for states without the
// cache columns), and so does the padded expansion.
#define MYMYR_CUDA_CTX .Ctx<ffi::PlatformStream<cudaStream_t>>().Ctx<ffi::DeviceOrdinal>().Attr<i64>("handle")
#define MYMYR_CMD_BUFFER {ffi::Traits::kCmdBufferCompatible}
#define MYMYR_INITIALIZE                                                                                                \
    ffi::Ffi::BindInitialize().Ctx<ffi::DeviceOrdinal>().Attrs().Arg<ffi::AnyBuffer>().RemainingArgs().RemainingRets()
XLA_FFI_DEFINE_HANDLER_SYMBOL(mymyr_ffi_env_initialize_rows_cuda, env_initialize_rows_cuda, MYMYR_INITIALIZE);
XLA_FFI_DEFINE_HANDLER_SYMBOL(mymyr_ffi_env_initialize_ids_cuda, env_initialize_ids_cuda, MYMYR_INITIALIZE);
XLA_FFI_DEFINE_HANDLER_SYMBOL(mymyr_ffi_env_init_cuda, env_init_cuda, ffi::Ffi::Bind() MYMYR_CUDA_CTX MYMYR_INIT_BINDING,
                              MYMYR_CMD_BUFFER);
XLA_FFI_DEFINE_HANDLER_SYMBOL(mymyr_ffi_env_reset_cuda, env_reset_cuda,
                              ffi::Ffi::Bind() MYMYR_CUDA_CTX MYMYR_RESET_BINDING, MYMYR_CMD_BUFFER);
XLA_FFI_DEFINE_HANDLER_SYMBOL(mymyr_ffi_env_refresh_cuda, env_refresh_cuda,
                              ffi::Ffi::Bind() MYMYR_CUDA_CTX MYMYR_REFRESH_BINDING, MYMYR_CMD_BUFFER);
XLA_FFI_DEFINE_HANDLER_SYMBOL(mymyr_ffi_env_step_cuda, env_step_cuda, ffi::Ffi::Bind() MYMYR_CUDA_CTX MYMYR_STEP_BINDING,
                              MYMYR_CMD_BUFFER);
XLA_FFI_DEFINE_HANDLER_SYMBOL(mymyr_ffi_env_refresh_sync_cuda, env_refresh_cuda,
                              ffi::Ffi::Bind() MYMYR_CUDA_CTX MYMYR_REFRESH_BINDING);
XLA_FFI_DEFINE_HANDLER_SYMBOL(mymyr_ffi_env_step_sync_cuda, env_step_cuda,
                              ffi::Ffi::Bind() MYMYR_CUDA_CTX MYMYR_STEP_BINDING);
XLA_FFI_DEFINE_HANDLER_SYMBOL(mymyr_ffi_env_make_starts_cuda, env_make_starts_cuda,
                              ffi::Ffi::Bind() MYMYR_CUDA_CTX.RemainingArgs().RemainingRets(), MYMYR_CMD_BUFFER);
XLA_FFI_DEFINE_HANDLER_SYMBOL(mymyr_ffi_env_make_starts_sync_cuda, env_make_starts_cuda,
                              ffi::Ffi::Bind() MYMYR_CUDA_CTX.RemainingArgs().RemainingRets());
XLA_FFI_DEFINE_HANDLER_SYMBOL(mymyr_ffi_instance_thresholds_initialize_cuda, instance_thresholds_initialize_cuda,
                              MYMYR_INITIALIZE);
XLA_FFI_DEFINE_HANDLER_SYMBOL(mymyr_ffi_instance_thresholds_cuda, instance_thresholds_cuda,
                              ffi::Ffi::Bind() MYMYR_CUDA_CTX MYMYR_THRESHOLDS_BINDING, MYMYR_CMD_BUFFER);
XLA_FFI_DEFINE_HANDLER_SYMBOL(mymyr_ffi_env_restored_initialize_cuda, env_restored_initialize_cuda,
                              ffi::Ffi::BindInitialize()
                                  .Ctx<ffi::DeviceOrdinal>()
                                  .Attrs()
                                  .Arg<ffi::AnyBuffer>()
                                  .Arg<ffi::AnyBuffer>()
                                  .RemainingArgs()
                                  .RemainingRets());
XLA_FFI_DEFINE_HANDLER_SYMBOL(mymyr_ffi_env_restored_cuda, env_restored_cuda,
                              ffi::Ffi::Bind() MYMYR_CUDA_CTX MYMYR_RESTORED_BINDING, MYMYR_CMD_BUFFER);
XLA_FFI_DEFINE_HANDLER_SYMBOL(mymyr_ffi_expand_cuda, expand_cuda, ffi::Ffi::Bind() MYMYR_CUDA_CTX MYMYR_EXPAND_ATTRS MYMYR_EXPAND_BINDING);
// The flat expansion: bounded and inside command buffers, or (sync) with the count read back.
XLA_FFI_DEFINE_HANDLER_SYMBOL(mymyr_ffi_expand_flat_instantiate_cuda, expand_instantiate<CudaExpandState>,
                              ffi::Ffi::BindInstantiate().Attrs());
XLA_FFI_DEFINE_HANDLER_SYMBOL(mymyr_ffi_expand_flat_initialize_cuda, expand_flat_initialize_cuda,
                              ffi::Ffi::BindInitialize()
                                  .Ctx<ffi::DeviceOrdinal>()
                                  .Ctx<ffi::State<CudaExpandState>>()
                                  .Attrs()
                                  .RemainingArgs()
                                  .RemainingRets());
#define MYMYR_FLAT_BINDING                                                                                             \
    ffi::Ffi::Bind()                                                                                                   \
        .Ctx<ffi::PlatformStream<cudaStream_t>>()                                                                      \
        .Ctx<ffi::DeviceOrdinal>()                                                                                     \
        .Ctx<ffi::State<CudaExpandState>>()                                                                            \
        .Attrs()                                                                                                       \
        .RemainingArgs()                                                                                               \
        .RemainingRets()
XLA_FFI_DEFINE_HANDLER_SYMBOL(mymyr_ffi_expand_flat_cuda, expand_flat_cuda, MYMYR_FLAT_BINDING, MYMYR_CMD_BUFFER);
XLA_FFI_DEFINE_HANDLER_SYMBOL(mymyr_ffi_expand_flat_sync_cuda, expand_flat_sync_cuda, MYMYR_FLAT_BINDING);
#undef MYMYR_FLAT_BINDING
#undef MYMYR_CUDA_CTX
#undef MYMYR_CMD_BUFFER
#undef MYMYR_INITIALIZE
#endif  // MYMYR_HAS_CUDA

#undef MYMYR_RETS7
#undef MYMYR_INIT_BINDING
#undef MYMYR_RESET_BINDING
#undef MYMYR_REFRESH_BINDING
#undef MYMYR_STEP_BINDING
#undef MYMYR_THRESHOLDS_BINDING
#undef MYMYR_RESTORED_BINDING
#undef MYMYR_EXPAND_BINDING
#endif  // MYMYR_HAS_XLA_FFI

/// A target: its name, platform, handlers per execution stage ("instantiate", "initialize", "execute"), and whether XLA
/// may trace its calls into command buffers (the FFI trait kCmdBufferCompatible, which JAX's registration takes
/// explicitly).
using Target = std::tuple<std::string, std::string, std::map<std::string, nb::capsule>, bool>;

std::vector<Target> ffi_targets()
{
    std::vector<Target> out;
#if defined(MYMYR_HAS_XLA_FFI)
    auto add = [&](const char* name, const char* platform, XLA_FFI_Handler* h, XLA_FFI_Handler* init = nullptr) {
        std::map<std::string, nb::capsule> stages;
        stages.emplace("execute", nb::capsule(reinterpret_cast<void*>(h)));
        if (init)
            stages.emplace("initialize", nb::capsule(reinterpret_cast<void*>(init)));
        out.emplace_back(name, platform, std::move(stages), init != nullptr);  // the CUDA env targets
    };
    add("mymyr_env_init", "cpu", mymyr_ffi_env_init_cpu);
    add("mymyr_env_reset", "cpu", mymyr_ffi_env_reset_cpu);
    add("mymyr_env_refresh", "cpu", mymyr_ffi_env_refresh_cpu);
    add("mymyr_env_refresh_sync", "cpu", mymyr_ffi_env_refresh_cpu);
    add("mymyr_env_step", "cpu", mymyr_ffi_env_step_cpu);
    add("mymyr_env_step_sync", "cpu", mymyr_ffi_env_step_cpu);
    add("mymyr_env_make_starts", "cpu", mymyr_ffi_env_make_starts_cpu);
    add("mymyr_env_make_starts_sync", "cpu", mymyr_ffi_env_make_starts_cpu);
    add("mymyr_instance_thresholds", "cpu", mymyr_ffi_instance_thresholds_cpu);
    add("mymyr_env_restored", "cpu", mymyr_ffi_env_restored_cpu);
    add("mymyr_expand", "cpu", mymyr_ffi_expand_cpu);
#if defined(MYMYR_HAS_CUDA)
    add("mymyr_env_init", "CUDA", mymyr_ffi_env_init_cuda, mymyr_ffi_env_initialize_ids_cuda);
    add("mymyr_env_reset", "CUDA", mymyr_ffi_env_reset_cuda, mymyr_ffi_env_initialize_rows_cuda);
    add("mymyr_env_refresh", "CUDA", mymyr_ffi_env_refresh_cuda, mymyr_ffi_env_initialize_rows_cuda);
    add("mymyr_env_refresh_sync", "CUDA", mymyr_ffi_env_refresh_sync_cuda);
    add("mymyr_env_step", "CUDA", mymyr_ffi_env_step_cuda, mymyr_ffi_env_initialize_rows_cuda);
    add("mymyr_env_step_sync", "CUDA", mymyr_ffi_env_step_sync_cuda);
    add("mymyr_env_make_starts", "CUDA", mymyr_ffi_env_make_starts_cuda, mymyr_ffi_env_initialize_rows_cuda);
    add("mymyr_env_make_starts_sync", "CUDA", mymyr_ffi_env_make_starts_sync_cuda);
    add("mymyr_instance_thresholds", "CUDA", mymyr_ffi_instance_thresholds_cuda,
        mymyr_ffi_instance_thresholds_initialize_cuda);
    add("mymyr_env_restored", "CUDA", mymyr_ffi_env_restored_cuda, mymyr_ffi_env_restored_initialize_cuda);
    add("mymyr_expand", "CUDA", mymyr_ffi_expand_cuda);
#endif
    auto add_flat = [&](const char* name, const char* platform, XLA_FFI_Handler* instantiate, XLA_FFI_Handler* execute,
                        XLA_FFI_Handler* initialize, bool cmd_buffer) {
        std::map<std::string, nb::capsule> stages;
        stages.emplace("instantiate", nb::capsule(reinterpret_cast<void*>(instantiate)));
        stages.emplace("execute", nb::capsule(reinterpret_cast<void*>(execute)));
        if (initialize)
            stages.emplace("initialize", nb::capsule(reinterpret_cast<void*>(initialize)));
        out.emplace_back(name, platform, std::move(stages), cmd_buffer);
    };
    for (const char* name : {"mymyr_expand_flat", "mymyr_expand_flat_sync"})
        add_flat(name, "cpu", mymyr_ffi_expand_flat_instantiate_cpu, mymyr_ffi_expand_flat_cpu, nullptr, false);
#if defined(MYMYR_HAS_CUDA)
    add_flat("mymyr_expand_flat", "CUDA", mymyr_ffi_expand_flat_instantiate_cuda, mymyr_ffi_expand_flat_cuda,
             mymyr_ffi_expand_flat_initialize_cuda, true);
    add_flat("mymyr_expand_flat_sync", "CUDA", mymyr_ffi_expand_flat_instantiate_cuda, mymyr_ffi_expand_flat_sync_cuda,
             mymyr_ffi_expand_flat_initialize_cuda, false);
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
    auto add = [&](const char* platform, ffi::TypeId* id, const ffi::TypeInfo* info) {
        std::map<std::string, nb::capsule> reg;
        reg.emplace("type_id", nb::capsule(static_cast<void*>(id)));
        reg.emplace("type_info", nb::capsule(const_cast<void*>(static_cast<const void*>(info))));
        out.emplace_back("mymyr_expand_flat_call", platform, std::move(reg));
    };
    add("cpu", &CpuExpandState::id, &k_expand_state_info<0>);
#if defined(MYMYR_HAS_CUDA)
    add("CUDA", &CudaExpandState::id, &k_expand_state_info<1>);
#endif
#endif
    return out;
}
}  // namespace

void bind_rl_jax(nb::module_& parent)
{
    nb::module_ m = parent.def_submodule("_rl_jax", "XLA FFI targets of the planning environments (mymyr.rl.jax)");

    nb::class_<PyJaxEnv>(m, "Env",
                         "A planning environment over a TaskSuite or a TaskTable (or a Task) registered for the XLA FFI "
                         "targets "
                         "(mymyr.rl.jax.Env builds on it): its calls carry `handle`. device=None runs its calls on the "
                         "CPU (rl::HostEnv), a CUDA device index there (cuda::DeviceEnv); the same results bit for bit.")
        .def(
            "__init__",
            [](PyJaxEnv* self, SuiteArg table, Arg<int> device, ContextArg ctx, Arg<ann::StepLimits> max_steps,
               f32 step_reward, f32 goal_reward, Arg<ann::DeadEnd> dead_end, f32 dead_end_reward,
               bool dead_end_terminal, bool autoreset, bool canonical, bool witness, Arg<ann::EnvPath> path, Arg<std::variant<bool, int>> track_visited,
               Arg<ann::InstanceSampler> sampler, bool costs, Arg<ann::ActionSpace> actions, Arg<int> starts) {
                const std::string action_space = nb::cast<std::string>(actions);
                if (action_space != "index" && action_space != "label")
                    throw nb::value_error("mymyr: actions must be 'index' or 'label'");
                rl::EnvConfig c;
                c.starts = opt_int_arg<u32>(starts, "starts", 1, u32{0x7fffffff}).value_or(0);
                c.instance_thresholds = thresholds_of(sampler);
                c.max_steps = step_limits_arg(max_steps, suite_of(table).suite->size(), "Env");
                c.step_reward = step_reward;
                c.goal_reward = goal_reward;
                c.dead_end = parse_dead_end(nb::cast<std::string>(dead_end));
                c.dead_end_reward = dead_end_reward;
                c.dead_end_terminal = dead_end_terminal;
                c.autoreset = autoreset;
                c.canonical_order = canonical;
                c.witness_pruning = witness;
                c.costs = costs;
                c.actions = action_space == "label" ? rl::ActionSpace::Label : rl::ActionSpace::Index;
                new (self) PyJaxEnv(std::move(table), std::move(device), std::move(ctx), c, nb::cast<std::string>(path),
                                    visited_capacity_arg(track_visited, c.largest_limit()));
            },
            "table"_a, nb::kw_only(), "device"_a = nb::none(), "ctx"_a = nb::none(), "max_steps"_a = nb::none(),
            "step_reward"_a = 0.0f, "goal_reward"_a = 1.0f, "dead_end"_a = "no_successors", "dead_end_reward"_a = 0.0f,
            "dead_end_terminal"_a = true, "autoreset"_a = true, "canonical_order"_a = true, "witness_pruning"_a = false,
            "path"_a = "auto", "track_visited"_a = false, "sampler"_a = nb::none(), "costs"_a = false,
            "actions"_a = "index", "starts"_a = nb::none())
        .def_prop_ro("visited_capacity", [](const PyJaxEnv& e) { return e.entry().H; })
        .def_prop_ro("handle", &PyJaxEnv::handle, "The FFI attribute `handle` of this environment's calls.")
        .def_prop_ro("table", [](const PyJaxEnv& e) { return SuiteArg(e.ref().obj); })
        .def_prop_ro("num_instances", [](const PyJaxEnv& e) { return e.entry().suite->size(); })
        .def_prop_ro("fingerprint", [](const PyJaxEnv& e) { return e.entry().suite->fingerprint(); },
                     "The fingerprint of the instances (rl.TaskTable.fingerprint, rl.TaskSuite.fingerprint).")
        .def_prop_ro("device", &PyJaxEnv::device, "The CUDA device index, or None (the CPU).")
        .def_prop_ro("fast", &PyJaxEnv::fast, "Whether the device environment takes the fast path.")
        .def_prop_ro("words", [](const PyJaxEnv& e) { return e.entry().W; }, "Atom words per state row.")
        .def_prop_ro("numeric_words", [](const PyJaxEnv& e) { return e.entry().NN; }, "Numeric words per row.")
        .def_prop_ro("row_words", [](const PyJaxEnv& e) { return e.entry().row_words(); },
                     "u64 words per state row (a JAX row is 2 row_words uint32).")
        .def_prop_ro("label_width", [](const PyJaxEnv& e) { return e.entry().L; }, "Columns of the binding labels.")
        .def_prop_ro("derived_words", [](const PyJaxEnv& e) { return e.entry().suite->derived_words(); },
                     "Derived words per successor row of expand(derived=True) (uint32 columns: twice this).")
        .def_prop_ro("cache_schemas", &PyJaxEnv::cache_schemas,
                     "uint32 columns of the fast path's count cache (0 on the CPU and on the general path).")
        .def_prop_ro("cache_view_words", &PyJaxEnv::cache_view_words,
                     "u64 columns of the fast path's views cache (a JAX row is 2 cache_view_words uint32).")
        .def_prop_ro("initial_counts", &PyJaxEnv::initial_counts, "Successors of each instance's initial state [I].")
        .def_prop_ro("max_objects", [](const PyJaxEnv& e) { return e.entry().suite->max_objects(); })
        .def_prop_ro("num_starts", [](const PyJaxEnv& e) { return e.entry().cfg.starts; },
                     "The entries of the bank of starts (starts=), 0 without one.")
        .def_prop_ro("bank_cache_words", &PyJaxEnv::bank_cache_words,
                     "uint32 columns of a bank's cache (0 on the CPU and on the general path).")
        .def_prop_ro("bank_view_words", &PyJaxEnv::bank_view_words,
                     "u64 columns of a bank's views (a JAX row is 2 bank_view_words uint32).")
        .def("initial_starts", &PyJaxEnv::initial_starts,
             "The entries a bank begins with: states, task_ids, goal_pos, goal_neg as flat uint32 lists.")
        .def_prop_ro("num_schemas", [](const PyJaxEnv& e) { return e.entry().suite->max_actions(); })
        .def_prop_ro("max_steps", [](const PyJaxEnv& e) { return step_limits_value(e.entry().cfg.max_steps); },
                     "The steps after which an episode is truncated: an int, int32 [num_instances] for limits per "
                     "instance, or None (never).")
        .def_prop_ro("step_reward", [](const PyJaxEnv& e) { return e.entry().cfg.step_reward; })
        .def_prop_ro("goal_reward", [](const PyJaxEnv& e) { return e.entry().cfg.goal_reward; })
        .def_prop_ro("dead_end", [](const PyJaxEnv& e) { return std::string(dead_end_name(e.entry().cfg.dead_end)); })
        .def_prop_ro("dead_end_reward", [](const PyJaxEnv& e) { return e.entry().cfg.dead_end_reward; })
        .def_prop_ro("dead_end_terminal", [](const PyJaxEnv& e) { return e.entry().cfg.dead_end_terminal; })
        .def_prop_ro("autoreset", [](const PyJaxEnv& e) { return e.entry().cfg.autoreset; })
        .def_prop_ro("canonical_order", [](const PyJaxEnv& e) { return e.entry().cfg.canonical_order; })
        .def_prop_ro("witness_pruning", [](const PyJaxEnv& e) { return e.entry().cfg.witness_pruning; })
        .def_prop_ro("costs", [](const PyJaxEnv& e) { return e.entry().cfg.costs; }, "Whether the steps have costs.")
        .def_prop_ro("probabilistic", [](const PyJaxEnv& e) { return e.entry().suite->probabilistic(); },
                     "Whether the steps draw outcomes (TaskSuite.probabilistic).")
        .def("initial_states", &PyJaxEnv::initial_states,
             "The instances' initial states as uint32 halves, row-major [I * 2 row_words] (low word first).")
        .def("set_launch", &PyJaxEnv::set_launch, "launch"_a,
             "How the device calls launch over the row-width buckets of a table of several instances: 'widest' or "
             "'per_bucket' (defaults: the steps' pick 'widest', the expansions 'per_bucket'; cuda::BucketLaunch). The "
             "results do not depend on it.")
        .def("check_errors", &PyJaxEnv::check_errors,
             "Waits for this environment's device work and raises RuntimeError if a fast-path step met a state whose "
             "cache did not describe it (states written without refresh), ValueError for task ids outside the table, "
             "goal masks outside their instance's fluent slots, invalid instance weights or restored rows outside "
             "their source, and OverflowError if a step of a numeric table met a successor value that is not an int32 "
             "(i32 storage). A no-op on the CPU.")
        .def("__repr__", [](const PyJaxEnv& e) {
            return std::string("Env(") + (e.device() ? "cuda:" + std::to_string(*e.device()) : std::string("cpu")) +
                   (e.fast() ? ", fast" : "") + ", instances=" + std::to_string(e.entry().suite->size()) +
                   ", handle=" + std::to_string(e.handle()) + ")";
        });

    nb::class_<PyExpander>(m, "Expander",
                           "The successors of a TaskTable, a TaskSuite or a Task, registered for the XLA FFI target "
                           "mymyr_expand_flat (mymyr.rl.jax.expand_flat keeps one per table): its calls carry "
                           "`handle`.")
        .def("__init__", [](PyExpander* self, SuiteArg table) { new (self) PyExpander(std::move(table)); }, "table"_a)
        .def_prop_ro("handle", &PyExpander::handle, "The FFI attribute `handle` of this table's calls.")
        .def_prop_ro("words", [](const PyExpander& x) { return x.entry().suite->words(); }, "Atom words per state row.")
        .def_prop_ro("numeric_words", [](const PyExpander& x) { return x.entry().suite->numeric_words(); },
                     "Numeric words per row.")
        .def_prop_ro("label_width", [](const PyExpander& x) { return x.entry().suite->label_width(); },
                     "Columns of the binding labels.")
        .def_prop_ro("derived_words", [](const PyExpander& x) { return x.entry().suite->derived_words(); },
                     "Derived words per successor row.")
        .def_prop_ro("num_instances", [](const PyExpander& x) { return x.entry().suite->size(); })
        .def_prop_ro("cpu_calls", [](const PyExpander& x) { return x.entry().cpu_calls.load(); },
                     "The expansions run on the CPU so far.")
        .def_prop_ro("cuda_calls", [](const PyExpander& x) { return x.entry().cuda_calls.load(); },
                     "The expansions enqueued on CUDA devices so far (a replay of a command buffer enqueues none).")
        .def_prop_ro("captured_calls", [](const PyExpander& x) { return x.entry().captured_calls.load(); },
                     "Those of cuda_calls that XLA traced into command buffers.")
        .def("async_unsupported", &PyExpander::async_unsupported, "rows"_a, "device"_a, nb::kw_only(),
             "witness_pruning"_a = false, "words"_a = 0,
             "Why an expansion of `rows` states of `words` atom words (0: the table's) on CUDA device `device` waits "
             "for the device (empty: it does not).");

    m.def("ffi_types", &ffi_types,
          "The state types of the stateful targets as (name, platform, registration) for jax.ffi.register_ffi_type.");
    m.def("ffi_targets", &ffi_targets,
          "The XLA FFI handlers as (target name, platform, {stage: capsule}, command-buffer compatible) for "
          "jax.ffi.register_ffi_target (stages 'instantiate', 'initialize' and 'execute'); empty when this mymyr was "
          "built without the XLA FFI headers (jaxlib's).");
    m.def(
        "has_ffi",
        [] {
#if defined(MYMYR_HAS_XLA_FFI)
            return true;
#else
            return false;
#endif
        },
        "Whether this mymyr was built with the XLA FFI headers.");
}
}  // namespace mymyr::python
