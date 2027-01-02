// mymyr._core._rl_torch: the native side of mymyr.rl.torch.
//   Env(table, device=None | cuda index, ...)      batched planning environments over a TaskSuite or a TaskTable (or a
//                                                  Task: its table of one): reset / refresh / step on caller-owned arrays
//                                                  (rl::HostEnv on the host, cuda::DeviceEnv on a CUDA device; the same
//                                                  results bit for bit)
//   philox(counters, key)                          Philox-4x32-10 blocks (rl/rng.hpp; equal to cuRAND's)
//   successor_indices(seed, envs, draws, counts)   the random policy's choices (rl::rng::successor_index)
//   fast_unsupported(table, ...)                   why the device fast path does not run a table or suite ('' if it
//                                                  does)
// Arrays are taken in place through DLPack (destination passing): host arrays (NumPy, torch CPU tensors) for a
// host Env, CUDA arrays on its device for a device Env. Device arrays are imported with the array API's stream handoff
// on the call's stream (stream=None: the Env's context's stream; torch passes its current stream) and released only
// after the work enqueued there has completed; nothing synchronizes the host except check_errors(). mymyr.rl.torch
// wraps these calls into torch custom ops (mymyr::reset, mymyr::step, ...) and the TorchRL environment PlanningEnv.
//
// The environment state of a batch over a table or suite: states [N, row_words], task_ids [N] int32 (the rows'
// instances, global over a suite; optional over a table of one), steps, draws, the fast path's cache (counts, views)
// and, optionally, per-env goal masks goal_pos / goal_neg [N, words] (the step's goal test is then the mask test).

#include "arrays.hpp"
#include "dlpack.hpp"
#include "py_table.hpp"
#include "py_task.hpp"
#include "rl_imports.hpp"
#include "rl_typing.hpp"
#include "typing.hpp"

#include "mymyr/core/thread_pool.hpp"
#include "mymyr/rl/env.hpp"
#include "mymyr/rl/inputs.hpp"
#include "mymyr/rl/rng.hpp"

#if defined(MYMYR_HAS_CUDA)
#include "mymyr/cuda/env.hpp"
#include "mymyr/cuda/env_kernels.hpp"
#include "mymyr/cuda/runtime.hpp"
#include "mymyr/cuda/waits.hpp"
#endif

#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/variant.h>
#include <nanobind/stl/vector.h>

#include <algorithm>
#include <deque>
#include <initializer_list>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace mymyr::python
{
using namespace nb::literals;

#if defined(MYMYR_HAS_CUDA)
cuda::ContextPtr any_table_device_context(nb::handle table, nb::handle ctx, int device);  // cuda_bindings.cpp
#endif

namespace
{
using namespace rlimp;
using ArrayArg = Arg<ann::ArrayLike>;
using ContextArg = Arg<ann::Any>;
using PathArg = Arg<ann::EnvPath>;
using ArrayOut = Arg<ann::Any>;

/// The random policy's cap on the successors it chooses from: None for no limit (~u32{0}), else at least 1.
u32 max_actions_arg(nb::handle h)
{
    return opt_int_arg<u32>(h, "max_actions", 1).value_or(~u32{0});
}

// ------------------------------------------------------------------------------------------------ Env

class PyEnv
{
public:
    PyEnv(SuiteArg table, nb::object device, ContextArg ctx, const rl::EnvConfig& cfg, PathArg path, u32 threads)
        : ref(suite_of(table))
    {
        const rl::TaskSuitePtr& t = ref.suite;
        const std::string p = nb::cast<std::string>(path);
        if (p != "auto" && p != "fast" && p != "general")
            throw nb::value_error("mymyr: path must be 'auto', 'fast' or 'general'");
        m_init_count.resize(t->size());
        if (!device.is_none())
        {
            m_device = int_arg<int>(device, "device", 0);
            if (m_device < 0)
                throw nb::value_error("mymyr: device must be a CUDA device index (>= 0) or None (the CPU)");
#if defined(MYMYR_HAS_CUDA)
            cuda::ContextPtr c = any_table_device_context(ref.obj, ctx, m_device);
            const auto mode = p == "fast" ? cuda::DeviceEnv::Path::Fast
                              : p == "general" ? cuda::DeviceEnv::Path::General
                                               : cuda::DeviceEnv::Path::Auto;
            nb::gil_scoped_release release;
            m_dev = std::make_unique<cuda::DeviceEnv>(std::move(c), t, cfg, mode);
            m_W = m_dev->words();
            m_L = m_dev->label_width();
            m_S = m_dev->cache_schemas();
            m_V = m_dev->cache_view_words();
            for (u32 i = 0; i < t->size(); ++i)
                m_init_count[i] = m_dev->initial_count(i);
#else
            (void)ctx;
            throw nb::value_error("mymyr: this mymyr was built without the CUDA backend; use device=None (the CPU)");
#endif
        }
        else
        {
            if (!ctx.is_none())
                throw nb::value_error("mymyr: ctx is for device environments (device=None runs on the CPU)");
            if (p == "fast")
                throw nb::value_error("mymyr: path='fast' is a device path (device=None runs on the CPU)");
            {
                nb::gil_scoped_release release;
                m_host = std::make_unique<rl::HostEnv>(t, cfg);
            }
            if (threads > 1)
                m_pool = std::make_unique<ThreadPool>(threads);
            m_W = m_host->words();
            m_L = t->label_width();
            for (u32 i = 0; i < t->size(); ++i)
                m_init_count[i] = m_host->initial_count(i);
        }
        m_NN = t->numeric_words();
    }
    ~PyEnv()
    {
#if defined(MYMYR_HAS_CUDA)
        m_dev.reset();  // synchronizes its stream: the pending imports are free to go
#endif
    }
    PyEnv(const PyEnv&) = delete;
    PyEnv& operator=(const PyEnv&) = delete;

    SuiteRef ref;

    [[nodiscard]] bool on_device() const noexcept { return m_device >= 0; }
    [[nodiscard]] std::optional<int> device() const
    {
        return m_device < 0 ? std::nullopt : std::optional<int>(m_device);
    }
    [[nodiscard]] const rl::EnvConfig& config() const
    {
#if defined(MYMYR_HAS_CUDA)
        if (m_dev)
            return m_dev->config();
#endif
        return m_host->config();
    }
    [[nodiscard]] bool fast() const
    {
#if defined(MYMYR_HAS_CUDA)
        return m_dev && m_dev->fast();
#else
        return false;
#endif
    }
    [[nodiscard]] u32 num_instances() const noexcept { return ref.suite->size(); }
    /// The entries of the bank of starts (0: none), and what resets and autoresets name and draw.
    [[nodiscard]] u32 num_starts() const { return config().starts; }
    [[nodiscard]] u32 num_choices() const { return num_starts() ? num_starts() : num_instances(); }
    [[nodiscard]] u32 words() const noexcept { return m_W; }
    [[nodiscard]] u32 numeric_words() const noexcept { return m_NN; }
    [[nodiscard]] u32 row_words() const noexcept { return m_W + m_NN; }
    [[nodiscard]] u32 label_width() const noexcept { return m_L; }
    [[nodiscard]] u32 cache_schemas() const noexcept { return m_S; }
    [[nodiscard]] u64 cache_view_words() const noexcept { return m_V; }
    [[nodiscard]] const std::vector<u32>& initial_counts() const noexcept { return m_init_count; }

    void set_seed(u64 seed, StreamArg stream)
    {
        const std::intptr_t dl = select_stream(stream);
        nb::gil_scoped_release release;
        std::lock_guard lock(m_mutex);
#if defined(MYMYR_HAS_CUDA)
        if (m_dev)
        {
            m_dev->set_stream(reinterpret_cast<cudaStream_t>(dl));
            m_dev->set_seed(seed);
            return;
        }
#else
        (void)dl;
#endif
        m_host->set_seed(seed);
    }

    /// Sizes a device Env's scratch for batches of up to `rows` rows (calls then allocate nothing: CUDA graphs).
    void reserve(u64 rows)
    {
#if defined(MYMYR_HAS_CUDA)
        nb::gil_scoped_release release;
        std::lock_guard lock(m_mutex);
        if (m_dev)
        {
            m_dev->reserve(rows);
        }
#else
        (void)rows;
#endif
    }

    [[nodiscard]] std::string capture_unsupported() const
    {
#if defined(MYMYR_HAS_CUDA)
        if (m_dev)
            return m_dev->capture_unsupported();
#endif
        return "a CPU Env (CUDA graphs capture device work)";
    }

    void set_launch(const std::string& launch)
    {
#if defined(MYMYR_HAS_CUDA)
        if (launch != "widest" && launch != "per_bucket")
            throw nb::value_error("mymyr: launch must be 'widest' or 'per_bucket'");
        nb::gil_scoped_release release;
        std::lock_guard lock(m_mutex);
        if (m_dev)
            m_dev->set_launch(launch == "widest" ? cuda::BucketLaunch::Widest : cuda::BucketLaunch::PerBucket);
#else
        (void)launch;
#endif
    }

    /// The instances' initial states [I, row_words] (NumPy uint64).
    ArrayOut initial_states() const
    {
        const rl::TaskSuite& t = *ref.suite;
        const u64 I = t.size(), RW = row_words();
        auto block = Block::make(std::max<u64>(I * RW, 1) * sizeof(u64));
        auto* w = reinterpret_cast<u64*>(block->data());
        for (u64 i = 0; i < I; ++i)
            t.initial_row(static_cast<u32>(i), w + i * RW, m_W, m_NN);
        ArraySpec spec{block, w, rl::DType::U64, {static_cast<i64>(I), static_cast<i64>(RW)}, {}, false, true};
        return export_array(std::move(spec), Framework::Numpy, default_words(Framework::Numpy));
    }

    void reset(nb::handle states, nb::handle task_ids, nb::handle steps, nb::handle counts, nb::handle views,
               nb::handle goal_pos, nb::handle goal_neg, nb::handle count, nb::handle mask, bool keep_goals,
               nb::handle at_goal, nb::handle stream, nb::handle visited, nb::handle visited_count, nb::handle visited_status,
               nb::handle reset_counts, bool sample, u64 first_env, nb::handle instance_thresholds,
               nb::handle episode_return, nb::handle episode_cost, nb::handle episode_over, nb::handle start_ids,
               nb::handle start_length)
    {
        Call c(*this, "Env.reset", stream);
        rl::EnvBatch b = batch(c.in, states, task_ids, steps, nb::none(), counts, views, goal_pos, goal_neg, at_goal);
        track(c.in, b, visited, visited_count, visited_status);
        starts_of(c.in, b, start_ids, start_length);
        const i64 n = static_cast<i64>(b.rows);
        b.reset_counts = c.in.get<u32>(reset_counts, "reset_counts", {u32t, i32t}, {n}, true);
        b.first_env = first_env;
        b.env_ids = m_env_ids;
        b.instance_thresholds = thresholds_in(c.in, instance_thresholds, false);
        record(c.in, b, episode_return, episode_cost, episode_over);
        const u8* m = c.in.get<const u8>(mask, "mask", {boolt, u8t}, {n}, false);
        i32* cnt = c.in.get<i32>(count, "count", {i32t}, {n}, true);
        c.run([&] { run_reset(b, m, cnt, keep_goals, sample); });
    }

    void refresh(nb::handle states, nb::handle task_ids, nb::handle counts, nb::handle views, nb::handle goal_pos,
                 nb::handle goal_neg, nb::handle count, nb::handle at_goal, nb::handle stream)
    {
        Call c(*this, "Env.refresh", stream);
        rl::EnvBatch b = batch(c.in, states, task_ids, nb::none(), nb::none(), counts, views, goal_pos, goal_neg, at_goal);
        i32* cnt = c.in.get<i32>(count, "count", {i32t}, {static_cast<i64>(b.rows)}, true);
        c.run([&] { run_refresh(b, cnt); });
    }

    void goal(nb::handle states, nb::handle task_ids, nb::handle goal_pos, nb::handle goal_neg, nb::handle out,
              nb::handle stream)
    {
        Call call(*this, "Env.goal", stream);
        const rl::EnvBatch batch = this->batch(call.in, states, task_ids, nb::none(), nb::none(), nb::none(), nb::none(),
                                             goal_pos, goal_neg, nb::none());
        u8* flags = call.in.get<u8>(out, "out", {boolt, u8t}, {static_cast<i64>(batch.rows)}, true);
        call.run([&] {
#if defined(MYMYR_HAS_CUDA)
            if (m_dev)
                return m_dev->goal(batch, flags);
#endif
            m_host->goal(batch, flags);
        });
    }

    void step(nb::handle states, nb::handle task_ids, nb::handle steps, nb::handle draws, nb::handle counts,
              nb::handle views, nb::handle goal_pos, nb::handle goal_neg, nb::handle action, nb::handle next_task_ids,
              nb::handle reward, nb::handle terminated, nb::handle truncated, nb::handle count, nb::handle final_states,
              nb::handle schema, nb::handle binding, nb::handle invalid, nb::handle goal, nb::handle at_goal,
              u64 first_env, nb::handle stream, nb::handle visited, nb::handle visited_count,
              nb::handle visited_status, nb::handle revisited, nb::handle reset_counts, nb::handle instance_thresholds,
              nb::handle episode_return, nb::handle episode_cost, nb::handle episode_over, nb::handle outcome,
              nb::handle final_task_ids, nb::handle final_steps, nb::handle final_return, nb::handle cost,
              nb::handle final_cost, nb::handle start_ids, nb::handle start_length, nb::handle next_start_ids,
              nb::handle final_start_ids, nb::handle final_start_length, nb::handle drawn)
    {
        Call c(*this, "Env.step", stream);
        rl::EnvBatch b = batch(c.in, states, task_ids, steps, draws, counts, views, goal_pos, goal_neg, at_goal);
        track(c.in, b, visited, visited_count, visited_status);
        b.first_env = first_env;
        b.env_ids = m_env_ids;
        const i64 n = static_cast<i64>(b.rows);
        b.reset_counts = c.in.get<u32>(reset_counts, "reset_counts", {u32t, i32t}, {n}, true);
        b.instance_thresholds = thresholds_in(c.in, instance_thresholds, false);
        record(c.in, b, episode_return, episode_cost, episode_over);
        const i64* act = nullptr;
        rl::Labels labels{nullptr, nullptr, 0};
        const bool labelled = config().actions == rl::ActionSpace::Label;
        if (labelled)
        {
            if (!nb::isinstance<nb::tuple>(action) || nb::len(action) != 2)
                throw nb::value_error("mymyr: label mode requires action=(schema, binding); the random policy is unavailable");
            labels.schema = c.in.get<const i32>(action[nb::int_(0)], "action_schema", {i32t}, {n}, false);
            std::vector<i64> ext;
            labels.binding = c.in.get<const i32>(action[nb::int_(1)], "action_binding", {i32t}, {n, -1}, false, &ext);
            if (ext.empty())
                throw nb::value_error("mymyr: label mode requires a binding array");
            labels.stride = static_cast<u32>(ext[1]);
        }
        else
            act = c.in.get<const i64>(action, "action", {i64t}, {n}, false);
        if (!labelled && !act && !b.draws && n > 0)
            throw nb::value_error("mymyr: step: the random policy (action=None) needs the draw counters 'draws'");
        starts_of(c.in, b, start_ids, start_length);
        if (num_starts() && !next_task_ids.is_none())
            throw nb::value_error("mymyr: an environment with a bank of starts takes next_start_ids (entries of the "
                                  "bank), not next_task_ids");
        if (!num_starts() && !next_start_ids.is_none())
            throw nb::value_error("mymyr: next_start_ids is for environments with a bank of starts (starts=)");
        const i32* next = num_starts()
                              ? c.in.get<const i32>(next_start_ids, "next_start_ids", {i32t}, {n}, false)
                              : c.in.get<const i32>(next_task_ids, "next_task_ids", {i32t}, {n}, false);
        rl::StepOutputs o;
        o.reward = c.in.get<f32>(reward, "reward", {f32t}, {n}, true);
        o.terminated = c.in.get<u8>(terminated, "terminated", {boolt, u8t}, {n}, true);
        o.truncated = c.in.get<u8>(truncated, "truncated", {boolt, u8t}, {n}, true);
        o.count = c.in.get<i32>(count, "count", {i32t}, {n}, true);
        o.final_states = c.in.words(final_states, "final_states", n, row_words(), true);
        o.schema = c.in.get<i32>(schema, "schema", {i32t}, {n}, true);
        std::vector<i64> ext;
        o.binding = c.in.get<i32>(binding, "binding", {i32t}, {n, -1}, true, &ext);
        o.label_width = o.binding ? static_cast<u32>(ext[1]) : 0;
        o.invalid = c.in.get<u8>(invalid, "invalid", {boolt, u8t}, {n}, true);
        o.goal = c.in.get<u8>(goal, "goal", {boolt, u8t}, {n}, true);
        o.revisited = c.in.get<u8>(revisited, "revisited", {boolt, u8t}, {n}, true);
        o.outcome = c.in.get<u8>(outcome, "outcome", {u8t}, {n}, true);
        o.final_task_ids = c.in.get<i32>(final_task_ids, "final_task_ids", {i32t}, {n}, true);
        o.final_steps = c.in.get<i32>(final_steps, "final_steps", {i32t}, {n}, true);
        o.final_return = c.in.get<f32>(final_return, "final_return", {f32t}, {n}, true);
        o.cost = c.in.get<f32>(cost, "cost", {f32t}, {n}, true);
        o.final_cost = c.in.get<f32>(final_cost, "final_cost", {f32t}, {n}, true);
        o.final_start_ids = c.in.get<i32>(final_start_ids, "final_start_ids", {i32t}, {n}, true);
        o.final_start_length = c.in.get<i32>(final_start_length, "final_start_length", {i32t}, {n}, true);
        o.drawn = c.in.get<i32>(drawn, "drawn", {i32t}, {n}, true);
        c.run([&] { run_step(b, o, act, next, labelled ? &labels : nullptr); });
    }

    /// rl::HostEnv::set_starts / cuda::DeviceEnv::set_starts: the starts' arrays [B, ...] and a mask [B] (None: all).
    void set_starts(nb::handle states, nb::handle task_ids, nb::handle goal_pos, nb::handle goal_neg,
                    nb::handle length, nb::handle valid, nb::handle mask, nb::handle stream)
    {
        need_starts("set_starts");
        Call c(*this, "Env.set_starts", stream);
        const i64 n = num_starts();
        rl::StartsView v;
        v.rows = num_starts();
        v.words = m_W;
        v.states = c.in.words(states, "states", n, row_words(), false);
        v.task_ids = c.in.get<const i32>(task_ids, "task_ids", {i32t}, {n}, false);
        v.goal_pos = c.in.words(goal_pos, "goal_pos", n, m_W, false);
        v.goal_neg = c.in.words(goal_neg, "goal_neg", n, m_W, false);
        v.length = c.in.get<const i32>(length, "length", {i32t}, {n}, false);
        v.valid = c.in.get<const u8>(valid, "valid", {boolt, u8t}, {n}, false);
        const u8* m = c.in.get<const u8>(mask, "mask", {boolt, u8t}, {n}, false);
        if (!v.states || !v.task_ids || !v.goal_pos || !v.goal_neg)
            throw nb::type_error("mymyr: set_starts needs the starts' states, task_ids, goal_pos and goal_neg");
        c.run([&] { run_set_starts(v, m); });
    }

    /// The bank's entries into the caller's arrays [B, ...].
    void copy_starts(nb::handle states, nb::handle task_ids, nb::handle goal_pos, nb::handle goal_neg,
                     nb::handle length, nb::handle stream)
    {
        need_starts("copy_starts");
        Call c(*this, "Env.copy_starts", stream);
        const i64 n = num_starts();
        rl::StartsOut o;
        o.rows = num_starts();
        o.words = m_W;
        o.states = c.in.words(states, "states", n, row_words(), true);
        o.task_ids = c.in.get<i32>(task_ids, "task_ids", {i32t}, {n}, true);
        o.goal_pos = c.in.words(goal_pos, "goal_pos", n, m_W, true);
        o.goal_neg = c.in.words(goal_neg, "goal_neg", n, m_W, true);
        o.length = c.in.get<i32>(length, "length", {i32t}, {n}, true);
        if (!o.states || !o.task_ids || !o.goal_pos || !o.goal_neg || !o.length)
            throw nb::type_error("mymyr: copy_starts needs the arrays states, task_ids, goal_pos, goal_neg and length");
        c.run([&] { run_copy_starts(o); });
    }

    /// Per-row env ids in place of first_env + row for the draws of reset and step: the data pointer of uint32 (or
    /// int32) [num_rows] on the env's device, which the caller keeps alive (0: none).
    void set_env_ids_ptr(std::uintptr_t ids) { m_env_ids = reinterpret_cast<const u32*>(ids); }

    /// The distribution of the weights [I] into `thresholds` [I] (None: the Env's own, its sampler's).
    void set_instance_weights(nb::handle weights, nb::handle thresholds, nb::handle stream)
    {
        Call c(*this, "Env.set_instance_weights", stream);
        DType dtype = f64t;
        const void* w = c.in.get<const void>(weights, "weights", {f64t, f32t}, {i64{num_choices()}}, false, nullptr,
                                             &dtype);
        u32* table = thresholds_in(c.in, thresholds, true);
        c.run([&] { run_set_instance_weights(w, dtype.bits == 64, table); });
    }

    // The entry points of the torch ops (mymyr.rl.torch._ops): the same calls on the data pointers of tensors that
    // the caller has checked (dtype, shape, device, contiguity) and keeps alive, in the order of the array methods (0:
    // None). They run on `stream` (torch's current stream) in stream order, like torch's own kernels, and skip the
    // DLPack imports (about 10 us per torch tensor).
    using Ptrs = std::vector<std::uintptr_t>;

    // states, task_ids, goal_pos, goal_neg, length, valid, mask
    void set_starts_ptrs(const Ptrs& p, StreamArg stream)
    {
        need_starts("set_starts");
        check_ptrs(p, 7);
        Call c(*this, "Env.set_starts", stream);
        rl::StartsView v;
        v.rows = num_starts();
        v.words = m_W;
        v.states = ptr<const u64>(p[0]);
        v.task_ids = ptr<const i32>(p[1]);
        v.goal_pos = ptr<const u64>(p[2]);
        v.goal_neg = ptr<const u64>(p[3]);
        v.length = ptr<const i32>(p[4]);
        v.valid = ptr<const u8>(p[5]);
        c.run([&] { run_set_starts(v, ptr<const u8>(p[6])); });
    }

    // states, task_ids, steps, counts, views, goal_pos, goal_neg, count, mask, at_goal, visited, visited_count,
    // visited_status, reset_counts, instance_thresholds, episode_return, episode_cost, episode_over, start_ids,
    // start_length
    void reset_ptrs(u64 rows, const Ptrs& p, bool keep_goals, StreamArg stream, u32 visited_capacity, bool sample,
                    u64 first_env)
    {
        check_ptrs(p, 20);
        Call c(*this, "Env.reset", stream);
        rl::EnvBatch b = raw_batch(rows, p[0], p[1], p[2], 0, p[3], p[4], p[5], p[6], p[9]);
        track_raw(b, visited_capacity, p[10], p[11], p[12]);
        b.reset_counts = ptr<u32>(p[13]);
        b.instance_thresholds = ptr<const u32>(p[14]);
        b.episode_return = ptr<f32>(p[15]);
        b.episode_cost = ptr<f32>(p[16]);
        b.episode_over = ptr<u8>(p[17]);
        b.start_ids = ptr<i32>(p[18]);
        b.start_length = ptr<i32>(p[19]);
        b.first_env = first_env;
        b.env_ids = m_env_ids;
        c.run([&] { run_reset(b, ptr<const u8>(p[8]), ptr<i32>(p[7]), keep_goals, sample); });
    }

    // states, task_ids, counts, views, goal_pos, goal_neg, count, at_goal
    void refresh_ptrs(u64 rows, const Ptrs& p, StreamArg stream)
    {
        check_ptrs(p, 8);
        Call c(*this, "Env.refresh", stream);
        rl::EnvBatch b = raw_batch(rows, p[0], p[1], 0, 0, p[2], p[3], p[4], p[5], p[7]);
        c.run([&] { run_refresh(b, ptr<i32>(p[6])); });
    }

    // states, task_ids, steps, draws, counts, views, goal_pos, goal_neg, action, next_task_ids, reward, terminated,
    // truncated, count, final_states, schema, binding, invalid, goal, at_goal, action_schema, action_binding,
    // visited, visited_count, visited_status, revisited, reset_counts, instance_thresholds, episode_return,
    // episode_cost, episode_over, outcome, final_task_ids, final_steps, final_return, cost, final_cost, start_ids,
    // start_length, final_start_ids, final_start_length (with a bank of starts, next_task_ids names its entries), drawn;
    // `inputs`: the arrays of the rollout inputs that set_inputs() registered, in its order
    void step_ptrs(u64 rows, const Ptrs& p, u32 label_width, const Ptrs& inputs, u64 first_env, StreamArg stream,
                   u32 binding_stride, u32 visited_capacity)
    {
        check_ptrs(p, 42);
        Call c(*this, "Env.step", stream);
        rl::EnvBatch b = raw_batch(rows, p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7], p[19]);
        track_raw(b, visited_capacity, p[22], p[23], p[24]);
        b.reset_counts = ptr<u32>(p[26]);
        b.instance_thresholds = ptr<const u32>(p[27]);
        b.episode_return = ptr<f32>(p[28]);
        b.episode_cost = ptr<f32>(p[29]);
        b.episode_over = ptr<u8>(p[30]);
        b.first_env = first_env;
        b.env_ids = m_env_ids;
        const i64* act = ptr<const i64>(p[8]);
        if (config().actions == rl::ActionSpace::Index && !act && !b.draws && rows > 0)
            throw nb::value_error("mymyr: step: the random policy (action=None) needs the draw counters 'draws'");
        rl::StepOutputs o;
        o.reward = ptr<f32>(p[10]);
        o.terminated = ptr<u8>(p[11]);
        o.truncated = ptr<u8>(p[12]);
        o.count = ptr<i32>(p[13]);
        o.final_states = ptr<u64>(p[14]);
        o.schema = ptr<i32>(p[15]);
        o.binding = ptr<i32>(p[16]);
        o.label_width = o.binding ? label_width : 0;
        o.invalid = ptr<u8>(p[17]);
        o.goal = ptr<u8>(p[18]);
        o.revisited = ptr<u8>(p[25]);
        o.outcome = ptr<u8>(p[31]);
        o.final_task_ids = ptr<i32>(p[32]);
        o.final_steps = ptr<i32>(p[33]);
        o.final_return = ptr<f32>(p[34]);
        o.cost = ptr<f32>(p[35]);
        o.final_cost = ptr<f32>(p[36]);
        b.start_ids = ptr<i32>(p[37]);
        b.start_length = ptr<i32>(p[38]);
        o.final_start_ids = ptr<i32>(p[39]);
        o.final_start_length = ptr<i32>(p[40]);
        o.drawn = ptr<i32>(p[41]);
        const rl::Labels labels{ptr<const i32>(p[20]), ptr<const i32>(p[21]), binding_stride};
        if (act && config().actions == rl::ActionSpace::Label)
            throw nb::value_error("mymyr: label mode requires explicit labels, not action indices");
        if ((labels.schema || labels.binding) && config().actions != rl::ActionSpace::Label)
            throw nb::value_error("mymyr: explicit labels require actions='label'");
        c.run([&] {
            const std::optional<rl::Inputs> updated = step_inputs(b, o, inputs);
            run_step(b, o, act, ptr<const i32>(p[9]), config().actions == rl::ActionSpace::Label ? &labels : nullptr);
            if (updated)
                run_inputs(*updated);
        });
    }

    /// Registers the form of the environment's rollout inputs (mymyr.rl.torch's providers): every later step takes
    /// their arrays (step_ptrs) and updates them after itself (rl::apply_inputs on the CPU; envk::launch_inputs on its
    /// stream on CUDA). `capacities`: a ring's per recorder. `present`: which of the arrays of each_input() there are,
    /// in that order. clear_inputs() unregisters them.
    void set_inputs(u64 rows, u32 words, u32 row_words, u32 state_words, u32 label_width, bool autoreset,
                    const std::vector<u32>& capacities, const std::vector<bool>& present)
    {
        if (capacities.size() > rl::k_input_rings)
            throw nb::value_error("mymyr: an environment records at most 4 sequence inputs");
        if (words != m_W || label_width != m_L || state_words < words || state_words > row_words)
            throw nb::value_error("mymyr: the rollout inputs' widths differ from the environment's");
        rl::Inputs in;
        in.rows = rows;
        in.words = words;
        in.row_words = row_words;
        in.state_words = state_words;
        in.label_width = label_width;
        in.autoreset = autoreset ? 1 : 0;
        in.num_rings = static_cast<u32>(capacities.size());
        for (usize r = 0; r < capacities.size(); ++r)
            in.rings[r].capacity = capacities[r];
        usize arrays = 0;
        each_input(in, [&](auto*&) { ++arrays; });
        if (present.size() != arrays)
            throw nb::value_error("mymyr: the rollout inputs' columns do not match their rings");
        nb::gil_scoped_release release;
        std::lock_guard lock(m_mutex);
        m_inputs = in;
        m_input_present = present;
    }

    void clear_inputs()
    {
        nb::gil_scoped_release release;
        std::lock_guard lock(m_mutex);
        m_inputs.reset();
    }

    /// The random policy's next choices (rl::rng::successor_index at the current draw counters), limited to
    /// max_actions successors (~u32{0}: no limit), without stepping: out [N] int64 (0 where there is no successor).
    void random_actions(nb::handle draws, nb::handle count, nb::handle out, u64 first_env, u32 max_actions,
                        nb::handle stream)
    {
        Call c(*this, "Env.random_actions", stream);
        std::vector<i64> ext;
        const u64* d = c.in.get<const u64>(draws, "draws", {i64t, u64t}, {-1}, false, &ext);
        if (!d)
            throw nb::type_error("mymyr: 'draws' is required");
        const i64 n = ext[0];
        const i32* cnt = c.in.get<const i32>(count, "count", {i32t}, {n}, false);
        i64* o = c.in.get<i64>(out, "out", {i64t}, {n}, true);
        if (!cnt || !o)
            throw nb::type_error("mymyr: 'count' and 'out' are required");
        c.run([&] { run_random_actions(d, cnt, static_cast<u64>(n), first_env, max_actions, o); });
    }

    // draws, count, out
    void random_actions_ptrs(u64 rows, const Ptrs& p, u64 first_env, IntArg max_actions_in, StreamArg stream)
    {
        check_ptrs(p, 3);
        const u32 max_actions = max_actions_arg(max_actions_in);
        Call c(*this, "Env.random_actions", stream);
        c.run([&] { run_random_actions(ptr<const u64>(p[0]), ptr<const i32>(p[1]), rows, first_env, max_actions, ptr<i64>(p[2])); });
    }

    void clear_visited(nb::handle states, nb::handle task_ids, nb::handle visited, nb::handle visited_count,
                       nb::handle visited_status, nb::handle mask, nb::handle stream)
    {
        Call c(*this, "Env.clear_visited", stream);
        rl::EnvBatch b = batch(c.in, states, task_ids, nb::none(), nb::none(), nb::none(), nb::none(),
                               nb::none(), nb::none(), nb::none());
        track(c.in, b, visited, visited_count, visited_status);
        const u8* m = c.in.get<const u8>(mask, "mask", {boolt}, {static_cast<i64>(b.rows)}, false);
        c.run([&] { run_clear_visited(b, m); });
    }

    // states, task_ids, visited, visited_count, visited_status, mask
    void clear_visited_ptrs(u64 rows, const Ptrs& p, StreamArg stream, u32 visited_capacity)
    {
        check_ptrs(p, 6);
        Call c(*this, "Env.clear_visited", stream);
        rl::EnvBatch b = raw_batch(rows, p[0], p[1], 0, 0, 0, 0, 0, 0, 0);
        track_raw(b, visited_capacity, p[2], p[3], p[4]);
        c.run([&] { run_clear_visited(b, ptr<const u8>(p[5])); });
    }

    // weights [I] (doubles, or floats without f64), thresholds [I]
    void set_instance_weights_ptrs(std::uintptr_t weights, bool f64, std::uintptr_t thresholds, StreamArg stream)
    {
        Call c(*this, "Env.set_instance_weights", stream);
        c.run([&] { run_set_instance_weights(ptr<const void>(weights), f64, ptr<u32>(thresholds)); });
    }

    // per column of the batch its array [rows, bytes], the array [source_rows, bytes] to restore from and the bytes of
    // a row; index [rows], mask [rows]; the batch's task_ids and counts
    void restore_ptrs(u64 rows, u64 source_rows, const Ptrs& dst, const Ptrs& src, const std::vector<u64>& bytes,
                      std::uintptr_t index, std::uintptr_t mask, std::uintptr_t task_ids, std::uintptr_t counts,
                      StreamArg stream)
    {
        check_ptrs(src, dst.size());
        check_ptrs(dst, bytes.size());
        std::vector<rl::RestoreColumn> columns(dst.size());
        for (usize k = 0; k < columns.size(); ++k)
            columns[k] = {ptr<void>(dst[k]), ptr<const void>(src[k]), bytes[k]};
        Call c(*this, "Env.restore", stream);
        c.run([&] {
            run_restore(columns, rows, source_rows, ptr<const i64>(index), ptr<const u8>(mask),
                        ptr<const i32>(task_ids), ptr<u32>(counts));
        });
    }

    void check_errors()
    {
#if defined(MYMYR_HAS_CUDA)
        if (m_dev)
        {
            const cuda::WaitScope scope("Env.check_errors", "the errors of its calls");
            {
                nb::gil_scoped_release release;
                std::lock_guard lock(m_mutex);
                m_dev->check_errors();
            }
            drain(true);
        }
#endif
    }

private:
    /// One call: the imports on its stream, the Env's lock while it runs, and the release of the device imports once
    /// the work enqueued on the stream has completed.
    class Call
    {
    public:
        Call(PyEnv& e, [[maybe_unused]] const char* name, nb::handle stream)
            :
#if defined(MYMYR_HAS_CUDA)
              m_scope(name),
#endif
              m_env(e), m_dl(e.select_stream(stream)), in(e.m_device, m_dl)
        {
        }
        template<class F>
        void run(F&& f)
        {
            struct Release  // also when the call fails: it may have launched work that reads the imports
            {
                Call& call;
                ~Release() { call.m_env.defer(std::move(call.in.keep), call.m_dl); }
            } release_imports{*this};
            nb::gil_scoped_release release;
            std::lock_guard lock(m_env.m_mutex);
#if defined(MYMYR_HAS_CUDA)
            std::optional<cuda::DeviceGuard> device;  // the legacy stream is the one of the current device
            if (m_env.m_dev)
            {
                device.emplace(m_env.m_device);
                m_env.m_dev->set_stream(reinterpret_cast<cudaStream_t>(m_dl));  // DLPack 1, 2: legacy, per-thread
            }
#endif
            f();
        }

    private:
#if defined(MYMYR_HAS_CUDA)
        cuda::CallScope m_scope;
#endif
        PyEnv& m_env;
        std::intptr_t m_dl;  // the call's stream as a DLPack stream value (host Env: k_stream_default)

    public:
        Imports in;
    };

    void run_reset(rl::EnvBatch& b, const u8* mask, i32* count, bool keep_goals, bool sample)
    {
#if defined(MYMYR_HAS_CUDA)
        if (m_dev)
            return m_dev->reset(b, mask, count, keep_goals, sample);
#endif
        m_host->reset(b, mask, count, keep_goals, sample);
    }
    void need_starts(const char* call) const
    {
        if (!config().starts)
            throw nb::value_error(
                (std::string("mymyr: ") + call + " needs an environment with a bank of starts (starts=)").c_str());
    }
    void run_set_starts(const rl::StartsView& starts, const u8* mask)
    {
#if defined(MYMYR_HAS_CUDA)
        if (m_dev)
            return m_dev->set_starts(starts, mask);
#endif
        m_host->set_starts(starts, mask, m_pool.get());
    }
    void run_copy_starts(const rl::StartsOut& out)
    {
#if defined(MYMYR_HAS_CUDA)
        if (m_dev)
            return m_dev->copy_starts(out);
#endif
        rl::HostEnv::copy_starts(m_host->bank()->view(), out);
    }
    /// The batch's entry ids and lengths (None without a bank).
    static void starts_of(Imports& in, rl::EnvBatch& b, nb::handle start_ids, nb::handle start_length)
    {
        const i64 n = static_cast<i64>(b.rows);
        b.start_ids = in.get<i32>(start_ids, "start_ids", {i32t}, {n}, true);
        b.start_length = in.get<i32>(start_length, "start_length", {i32t}, {n}, true);
    }
    void run_refresh(rl::EnvBatch& b, i32* count)
    {
#if defined(MYMYR_HAS_CUDA)
        if (m_dev)
            return m_dev->refresh(b, count);
#endif
        m_host->refresh(b, count, m_pool.get());
    }
    void run_step(rl::EnvBatch& b, const rl::StepOutputs& o, const i64* action, const i32* next_task_ids,
                  const rl::Labels* labels = nullptr)
    {
#if defined(MYMYR_HAS_CUDA)
        if (m_dev && labels)
            return m_dev->step(b, o, *labels, next_task_ids);
        if (m_dev)
            return m_dev->step(b, o, rl::Actions{action, nullptr}, next_task_ids);
#endif
        if (labels)
            return m_host->step(b, o, *labels, next_task_ids, m_pool.get());
        m_host->step(b, o, rl::Actions{action, nullptr}, next_task_ids, m_pool.get());
    }
    /// f(array) for the arrays that the providers of `in` own: task, stage, stage_steps, previous and final_previous,
    /// then per ring count, head, executed, final_count, final_head, clock, age, timestamp, words, schema, binding,
    /// added and removed.
    template<class F>
    static void each_input(rl::Inputs& in, F&& f)
    {
        f(in.task), f(in.stage), f(in.stage_steps), f(in.previous), f(in.final_previous);
        for (u32 r = 0; r < in.num_rings; ++r)
        {
            rl::InputRing& R = in.rings[r];
            f(R.count), f(R.head), f(R.executed), f(R.final_count), f(R.final_head), f(R.clock), f(R.age);
            f(R.timestamp), f(R.words), f(R.schema), f(R.binding), f(R.added), f(R.removed);
        }
    }

    /// The registered rollout inputs (set_inputs), whose arrays are at `arrays`, as a step of all rows updates them
    /// (none: nothing to update).
    std::optional<rl::Inputs> step_inputs(const rl::EnvBatch& b, const rl::StepOutputs& o, const Ptrs& arrays) const
    {
        if (!m_inputs && !arrays.empty())
            throw nb::value_error("mymyr: a step got the arrays of rollout inputs that its environment does not have");
        if (!m_inputs || b.rows == 0)
            return std::nullopt;
        check_ptrs(arrays, static_cast<usize>(std::count(m_input_present.begin(), m_input_present.end(), true)));
        if (b.rows != m_inputs->rows)
            throw nb::value_error("mymyr: a step with rollout inputs steps all of the registered environments");
        if (o.binding && o.label_width != m_inputs->label_width)
            throw nb::value_error("mymyr: the step's label width differs from the rollout inputs'");
        rl::Inputs in = *m_inputs;
        usize column = 0, next = 0;
        each_input(in, [&]<class T>(T*& array) { array = m_input_present[column++] ? ptr<T>(arrays[next++]) : nullptr; });
        in.states = b.states;
        in.steps = b.steps;
        in.task_ids = b.task_ids;
        in.schema = o.schema;
        in.binding = o.binding;
        in.terminated = o.terminated;
        in.truncated = o.truncated;
        in.final_states = o.final_states;
        if (!rl::inputs_valid(in))
            throw nb::value_error("mymyr: the rollout inputs miss an array that their columns need");
        return in;
    }
    /// Updates the rollout inputs after their step: on the CPU in place, on CUDA on the step's stream.
    void run_inputs(const rl::Inputs& in)
    {
#if defined(MYMYR_HAS_CUDA)
        if (m_dev)
        {
            cuda::check(cuda::envk::launch_inputs(in, m_dev->stream()), "launch_inputs");
            return;
        }
#endif
        rl::apply_inputs(in);
    }
    void run_clear_visited(rl::EnvBatch& b, const u8* mask)
    {
#if defined(MYMYR_HAS_CUDA)
        if (m_dev)
            return m_dev->clear_visited(b, mask);
#endif
        m_host->clear_visited(b, mask);
    }
    void run_set_instance_weights(const void* weights, bool f64, u32* thresholds)
    {
#if defined(MYMYR_HAS_CUDA)
        if (m_dev)
            return m_dev->set_instance_weights(weights, f64, thresholds);
#endif
        m_host->set_instance_weights(weights, f64, thresholds);
    }
    void run_restore(const std::vector<rl::RestoreColumn>& columns, u64 rows, u64 source_rows, const i64* index,
                     const u8* mask, [[maybe_unused]] const i32* task_ids, [[maybe_unused]] u32* counts)
    {
#if defined(MYMYR_HAS_CUDA)
        if (m_dev)
            return m_dev->restore(columns, rows, source_rows, index, mask, task_ids, counts);
#endif
        rl::restore_rows(columns, rows, source_rows, index, mask);
    }
    void run_random_actions(const u64* d, const i32* cnt, u64 rows, u64 first_env, u32 max_actions, i64* o)
    {
        if (config().actions == rl::ActionSpace::Label)
            throw nb::value_error("mymyr: label mode has no random policy");
        const u64 seed = config().seed;
#if defined(MYMYR_HAS_CUDA)
        if (m_dev)
        {
            m_dev->random_actions(d, cnt, rows, first_env, max_actions, o);
            return;
        }
#endif
        for (u64 i = 0; i < rows; ++i)
        {
            u32 k = cnt[i] > 0 ? static_cast<u32>(cnt[i]) : 0u;
            if (k > max_actions)
                k = max_actions;
            o[i] = k ? i64{rl::rng::successor_index(seed, first_env + i, d[i], k)} : i64{0};
        }
    }

    template<class T>
    static T* ptr(std::uintptr_t p)
    {
        return reinterpret_cast<T*>(p);
    }
    static void check_ptrs(const Ptrs& p, usize n)
    {
        if (p.size() != n)
            throw nb::value_error(("mymyr: expected " + std::to_string(n) + " data pointers").c_str());
    }
    static void track_raw(rl::EnvBatch& b, u32 H, std::uintptr_t table, std::uintptr_t count, std::uintptr_t status)
    {
        b.visited_capacity = H;
        b.visited = ptr<u64>(table);
        b.visited_count = ptr<i32>(count);
        b.visited_status = ptr<i32>(status);
    }

    /// A distribution of the instances: [I] (u)int32, or null for None.
    u32* thresholds_in(Imports& in, nb::handle thresholds, bool write) const
    {
        return in.get<u32>(thresholds, "instance_thresholds", {u32t, i32t}, {i64{num_choices()}}, write);
    }

    void track(Imports& in, rl::EnvBatch& b, nb::handle table, nb::handle count, nb::handle status) const
    {
        if (table.is_none())
        {
            if (!count.is_none() || !status.is_none())
                throw nb::value_error("mymyr: visited tracking needs table, count and status arrays");
            return;
        }
        std::vector<i64> ext;
        b.visited = in.get<u64>(table, "visited", {i64t, u64t}, {static_cast<i64>(b.rows), -1}, true, &ext);
        if (ext[1] < 2 || ext[1] > (1 << 20))
            throw nb::value_error("mymyr: visited capacity must be a power of two in [2, 2^20]");
        b.visited_capacity = static_cast<u32>(ext[1]);
        b.visited_count = in.get<i32>(count, "visited_count", {i32t}, {static_cast<i64>(b.rows)}, true);
        b.visited_status = in.get<i32>(status, "visited_status", {i32t}, {static_cast<i64>(b.rows)}, true);
    }

    /// The columns of the episodes' records.
    static void record(Imports& in, rl::EnvBatch& b, nb::handle episode_return, nb::handle episode_cost,
                       nb::handle episode_over)
    {
        const i64 n = static_cast<i64>(b.rows);
        b.episode_return = in.get<f32>(episode_return, "episode_return", {f32t}, {n}, true);
        b.episode_cost = in.get<f32>(episode_cost, "episode_cost", {f32t}, {n}, true);
        b.episode_over = in.get<u8>(episode_over, "episode_over", {boolt, u8t}, {n}, true);
    }

    rl::EnvBatch raw_batch(u64 rows, std::uintptr_t states, std::uintptr_t task_ids, std::uintptr_t steps,
                           std::uintptr_t draws, std::uintptr_t counts, std::uintptr_t views, std::uintptr_t goal_pos,
                           std::uintptr_t goal_neg, std::uintptr_t at_goal) const
    {
        rl::EnvBatch b;
        b.rows = rows;
        b.states = ptr<u64>(states);
        b.words = m_W;
        b.numeric_words = m_NN;
        b.task_ids = ptr<i32>(task_ids);
        b.steps = ptr<i32>(steps);
        b.draws = ptr<u64>(draws);
        b.counts = ptr<u32>(counts);
        b.views = ptr<u64>(views);
        b.goal_pos = ptr<u64>(goal_pos);
        b.goal_neg = ptr<u64>(goal_neg);
        b.at_goal = ptr<u8>(at_goal);
        return b;
    }

    rl::EnvBatch batch(Imports& in, nb::handle states, nb::handle task_ids, nb::handle steps, nb::handle draws,
                       nb::handle counts, nb::handle views, nb::handle goal_pos, nb::handle goal_neg, nb::handle at_goal)
    {
        rl::EnvBatch b;
        if (states.is_none())
            throw nb::type_error("mymyr: 'states' is required");
        b.states = in.words(states, "states", -1, row_words(), true, &b.rows);
        b.words = m_W;
        b.numeric_words = m_NN;
        const i64 n = static_cast<i64>(b.rows);
        b.task_ids = in.get<i32>(task_ids, "task_ids", {i32t}, {n}, true);
        b.steps = in.get<i32>(steps, "steps", {i32t}, {n}, true);
        b.draws = in.get<u64>(draws, "draws", {i64t, u64t}, {n}, true);
        b.counts = in.get<u32>(counts, "counts", {i32t, u32t}, {n, static_cast<i64>(m_S)}, true);
        b.views = in.get<u64>(views, "views", {i64t, u64t}, {n, static_cast<i64>(m_V)}, true);
        b.goal_pos = in.words(goal_pos, "goal_pos", n, m_W, true);
        b.goal_neg = in.words(goal_neg, "goal_neg", n, m_W, true);
        b.at_goal = in.get<u8>(at_goal, "at_goal", {boolt, u8t}, {n}, true);
        return b;
    }

    /// The call's stream as a DLPack stream value (host Env: unused), after dropping the completed imports.
    std::intptr_t select_stream(nb::handle stream)
    {
#if defined(MYMYR_HAS_CUDA)
        if (m_dev)
        {
            std::intptr_t v = 0;
            if (stream.is_none())
                v = reinterpret_cast<std::intptr_t>(m_dev->context()->stream());
            else
            {
                nb::object h = nb::getattr(stream, "cuda_stream", nb::none());
                v = nb::cast<std::intptr_t>(h.is_none() ? nb::borrow(stream) : h);
                if (v == dl::k_stream_none)
                    throw nb::value_error("mymyr: stream -1 means 'no synchronization'; pass a stream to run on");
                if (v == 0)
                    v = dl::k_stream_legacy;  // torch reports its default stream as 0
            }
            // the completed imports go (not during a CUDA graph capture: no event queries then)
            if (!capturing(v))
                drain(false);
            return v;
        }
#endif
        if (!stream.is_none())
            throw nb::value_error("mymyr: stream is for device environments (this Env runs on the CPU)");
        return dl::k_stream_default;
    }

    /// Keeps the call's imports until the work enqueued on its stream so far has completed, or, when the call was
    /// captured into a CUDA graph, until the Env goes (the graph's replays read them).
    void defer(std::vector<std::shared_ptr<void>> keep, std::intptr_t stream) noexcept
    {
#if defined(MYMYR_HAS_CUDA)
        if (!m_dev || keep.empty())
            return;
        try
        {
            cuda::DeviceGuard g(m_device);
            if (capturing(stream))
            {
                std::lock_guard lock(m_pending_mutex);
                for (auto& k : keep)
                    m_captured.push_back(std::move(k));
                return;
            }
            cuda::Event e;
            e.record(reinterpret_cast<cudaStream_t>(stream));
            std::lock_guard lock(m_pending_mutex);
            m_pending.push_back({std::move(e), std::move(keep)});
        }
        catch (...)
        {
            cuda::cleanup_wait(reinterpret_cast<cudaStream_t>(stream));
        }
#else
        (void)keep;
        (void)stream;
#endif
    }

#if defined(MYMYR_HAS_CUDA)
    /// Whether the stream of a DLPack stream value captures a CUDA graph.
    [[nodiscard]] bool capturing(std::intptr_t dl) const
    {
        cuda::DeviceGuard g(m_device);
        cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
        cuda::check(cudaStreamIsCapturing(reinterpret_cast<cudaStream_t>(dl), &st), "cudaStreamIsCapturing");
        return st != cudaStreamCaptureStatusNone;
    }
    struct Pending
    {
        cuda::Event event;
        std::vector<std::shared_ptr<void>> keep;
    };
    /// Drops the imports whose work has completed (all of them after waiting, with `all`).
    void drain(bool all)
    {
        std::deque<Pending> done;
        {
            std::lock_guard lock(m_pending_mutex);
            while (!m_pending.empty() && (all || m_pending.front().event.done()))
            {
                if (all)
                    m_pending.front().event.synchronize("the work that reads the imported arrays");
                done.push_back(std::move(m_pending.front()));
                m_pending.pop_front();
            }
        }
    }
    std::mutex m_pending_mutex;
    std::deque<Pending> m_pending;  // declared before m_dev: destroyed after it (its destructor synchronizes)
    std::vector<std::shared_ptr<void>> m_captured;  // the imports of captured calls
    std::unique_ptr<cuda::DeviceEnv> m_dev;
#endif
    std::optional<rl::Inputs> m_inputs;  // set_inputs (each step fills in the pointers)
    std::vector<bool> m_input_present;   // which arrays of each_input() the steps get
    std::unique_ptr<rl::HostEnv> m_host;
    const u32* m_env_ids = nullptr;  // _set_env_ids: the caller's per-row env ids (null: first_env + row)
    std::unique_ptr<ThreadPool> m_pool;
    std::mutex m_mutex;  // one call at a time (the Env's scratch); held only while detached from Python
    int m_device = -1;
    u32 m_W = 1, m_NN = 0, m_L = 0, m_S = 0;
    u64 m_V = 0;
    std::vector<u32> m_init_count;
};

nb::object host_u32_array(std::shared_ptr<Block> block, std::vector<i64> shape)
{
    ArraySpec s{block, block->data(), rl::DType::U32, std::move(shape), {}, false, false};
    return export_array(std::move(s), Framework::Numpy, default_words(Framework::Numpy));
}
}  // namespace

void bind_rl_torch(nb::module_& parent)
{
    nb::module_ m = parent.def_submodule("_rl_torch", "Batched planning environments and the counter-based RNG (mymyr.rl.torch)");

    nb::class_<PyEnv>(m, "Env",
                      "N planning environments over a TaskSuite or a TaskTable (or a Task), stepped in lockstep on "
                      "caller-owned arrays (see mymyr.rl.torch). device=None runs them on the CPU (rl::HostEnv), a "
                      "CUDA device index on that device (cuda::DeviceEnv); both give the same results bit for bit. "
                      "Over several instances every call takes the rows' "
                      "task_ids [N] int32 (global ids over a suite).")
        .def(
            "__init__",
            [](PyEnv* self, SuiteArg table, Arg<int> device, ContextArg ctx, IntArg seed_in,
               Arg<ann::StepLimits> max_steps, f32 step_reward, f32 goal_reward, Arg<ann::DeadEnd> dead_end,
               f32 dead_end_reward, bool dead_end_terminal, bool autoreset, bool canonical, bool witness, PathArg path, IntArg threads_in, Arg<ann::ActionSpace> actions,
               Arg<ann::InstanceSampler> sampler, bool costs, Arg<int> starts) {
                const u64 seed = int_arg<u64>(seed_in, "seed");
                const u32 threads = threads_arg(threads_in);
                rl::EnvConfig c;
                const std::string action_space = nb::cast<std::string>(actions);
                if (action_space != "index" && action_space != "label")
                    throw nb::value_error("mymyr: actions must be 'index' or 'label'");
                c.actions = action_space == "label" ? rl::ActionSpace::Label : rl::ActionSpace::Index;
                c.seed = seed;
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
                c.starts = opt_int_arg<u32>(starts, "starts", 1, u32{0x7fffffff}).value_or(0);
                c.instance_thresholds = thresholds_of(sampler);
                new (self) PyEnv(std::move(table), std::move(device), std::move(ctx), c, std::move(path), threads);
            },
            "table"_a, nb::kw_only(), "device"_a = nb::none(), "ctx"_a = nb::none(), "seed"_a = 0, "max_steps"_a = nb::none(),
            "step_reward"_a = 0.0f, "goal_reward"_a = 1.0f, "dead_end"_a = "no_successors", "dead_end_reward"_a = 0.0f,
            "dead_end_terminal"_a = true, "autoreset"_a = true, "canonical_order"_a = true, "witness_pruning"_a = false,
            "path"_a = "auto", "threads"_a = 1, "actions"_a = "index", "sampler"_a = nb::none(), "costs"_a = false,
            "starts"_a = nb::none(),
            "sampler (an rl.InstanceSampler over the table's instances, or None) draws the instances of sampling resets "
            "and of the autoresets of steps given reset_counts and no next_task_ids. costs: the steps have costs, the "
            "task's action costs (step()'s cost, final_cost and episode_cost). starts=B: the environment has a bank of "
            "B starts (set_starts), each a state with its instance and goal, which begins as the instances' own "
            "problems (entry k: instance k modulo num_instances). Resets and autoresets then draw entries of the "
            "bank, the "
            "sampler and the distributions are over the B entries, and every call that begins episodes takes "
            "start_ids and start_length [N] int32 (the rows' entries and their lengths) and per-env goal masks.")
        .def_prop_ro("actions", [](const PyEnv& e) { return e.config().actions == rl::ActionSpace::Label ? "label" : "index"; },
                     "Action representation: 'index' (successor count) or 'label' (0/1 applicability count).")
        .def_prop_ro("table", [](const PyEnv& e) { return SuiteArg(e.ref.obj); },
                     "The Task, TaskTable or TaskSuite of the instances.")
        .def_prop_ro("num_instances", &PyEnv::num_instances,
                     "The number of instances an episode can start in (task ids 0 .. num_instances - 1).")
        .def_prop_ro("fingerprint", [](const PyEnv& e) { return e.ref.suite->fingerprint(); },
                     "The fingerprint of the instances (rl.TaskTable.fingerprint, rl.TaskSuite.fingerprint).")
        .def_prop_ro("device", &PyEnv::device, "The CUDA device index, or None (the CPU).")
        .def_prop_ro("fast", &PyEnv::fast, "Whether a device Env takes the fast path (the per-environment cache).")
        .def_prop_ro("words", &PyEnv::words, "Atom words per state row (the table's words, at least 1).")
        .def_prop_ro("numeric_words", &PyEnv::numeric_words, "Numeric words per row after the atom words.")
        .def_prop_ro("row_words", &PyEnv::row_words, "Words per state row: words + numeric_words.")
        .def_prop_ro("label_width", &PyEnv::label_width, "Columns of step()'s binding output (the largest schema arity; 0 when every schema is nullary).")
        .def_prop_ro("cache_schemas", &PyEnv::cache_schemas, "Columns of the fast path's counts cache (0 otherwise).")
        .def_prop_ro("cache_view_words", &PyEnv::cache_view_words, "Columns of the fast path's views cache (0 otherwise).")
        .def_prop_ro("initial_counts", &PyEnv::initial_counts, "Successors of each instance's initial state [I].")
        .def_prop_ro("seed", [](const PyEnv& e) { return e.config().seed; },
                     "The key of the successor draws (set_seed changes it).")
        .def_prop_ro("max_steps", [](const PyEnv& e) { return step_limits_value(e.config().max_steps); },
                     "The steps after which an episode is truncated: an int, int32 [num_instances] for limits per "
                     "instance, or None (never).")
        .def_prop_ro("step_reward", [](const PyEnv& e) { return e.config().step_reward; }, "The reward of every step.")
        .def_prop_ro("goal_reward", [](const PyEnv& e) { return e.config().goal_reward; },
                     "The reward added on reaching a goal.")
        .def_prop_ro("dead_end", [](const PyEnv& e) { return std::string(dead_end_name(e.config().dead_end)); },
                     "Which states are dead ends: 'no_successors' or 'none'.")
        .def_prop_ro("dead_end_reward", [](const PyEnv& e) { return e.config().dead_end_reward; },
                     "The reward added on reaching (or being stuck in) a dead end.")
        .def_prop_ro("dead_end_terminal", [](const PyEnv& e) { return e.config().dead_end_terminal; },
                     "Whether a dead end terminates the episode.")
        .def_prop_ro("autoreset", [](const PyEnv& e) { return e.config().autoreset; },
                     "Whether an ending step resets its environment within the step.")
        .def_prop_ro("canonical_order", [](const PyEnv& e) { return e.config().canonical_order; },
                     "Whether successors come in canonical order (schema, then binding).")
        .def_prop_ro("witness_pruning", [](const PyEnv& e) { return e.config().witness_pruning; },
                     "Whether bindings are enumerated with witness pruning.")
        .def_prop_ro("costs", [](const PyEnv& e) { return e.config().costs; }, "Whether the steps have costs.")
        .def_prop_ro("probabilistic", [](const PyEnv& e) { return e.ref.suite->probabilistic(); },
                     "Whether the steps draw outcomes (TaskSuite.probabilistic).")
        .def("set_seed", &PyEnv::set_seed, "seed"_a, nb::kw_only(), "stream"_a = nb::none(),
             "The key of the successor draws; the draw counters are the caller's (zero them to restart the streams). A "
             "device Env writes it on `stream` (None: the Env's context's stream) in stream order: steps enqueued "
             "before draw with the old key, steps and replays of captured CUDA graphs after with the new one.")
        .def("set_instance_weights",
             [](PyEnv& e, ArrayArg weights, ArrayArg thresholds, StreamArg stream) {
                 e.set_instance_weights(weights, thresholds, stream);
             },
             "weights"_a, "thresholds"_a = nb::none(), nb::kw_only(), "stream"_a = nb::none(),
             "The distribution of the weights [I] float32 or float64 (InstanceSampler.thresholds), for the draws of later "
             "calls: into the Env's own (its sampler's), or into thresholds [I] (u)int32, which reset and step take as "
             "instance_thresholds. A device Env writes it on `stream` in stream order. Weights that are negative, not "
             "finite or all zero leave the distribution as it is: ValueError on the CPU, on a device from "
             "check_errors().")
        .def("_set_instance_weights_ptrs", &PyEnv::set_instance_weights_ptrs, "weights"_a, "float64"_a, "thresholds"_a,
             "stream"_a = nb::none(),
             "set_instance_weights() on data pointers of checked tensors (weights float64 or float32).")
        .def("_restore_ptrs", &PyEnv::restore_ptrs, "rows"_a, "source_rows"_a, "dst"_a, "src"_a, "row_bytes"_a,
             "index"_a, "mask"_a, "task_ids"_a, "counts"_a, "stream"_a = nb::none(),
             "The rows of a batch's arrays (dst) continue from those of saved arrays (src), on data pointers of "
             "checked tensors: row i from row index[i] (int64; 0: row i) where mask[i] (0: everywhere). task_ids and "
             "counts are the batch's, for the launch order of its cache.")
        .def("reserve", &PyEnv::reserve, "rows"_a,
             "Sizes a device Env's scratch for batches of up to `rows` rows, so that its calls allocate nothing (a call "
             "captured into a CUDA graph cannot allocate; a call of more rows grows the scratch). A no-op on the CPU.")
        .def_prop_ro("capture_unsupported", &PyEnv::capture_unsupported,
                     "'' if reset / refresh / step can be captured into a CUDA graph (torch.cuda.graph, torch.compile's "
                     "CUDA graphs; a device Env on the fast path), else why not.")
        .def("set_launch", &PyEnv::set_launch, "launch"_a,
             "How a device Env launches its pick over the row-width buckets of a table of several instances: 'widest' "
             "(one launch per object-word group at its widest bucket; the default) or 'per_bucket'. The results do not "
             "depend on it; a no-op on the CPU.")
        .def("initial_states", &PyEnv::initial_states, "The instances' initial states as rows: NumPy uint64 [I, row_words].")
        .def(
            "goal",
            [](PyEnv& e, ArrayArg states, ArrayArg task_ids, ArrayArg goal_pos, ArrayArg goal_neg, ArrayArg out,
               StreamArg stream) { e.goal(states, task_ids, goal_pos, goal_neg, out, stream); },
            "states"_a, "task_ids"_a = nb::none(), nb::kw_only(),
            "goal_pos"_a = nb::none(), "goal_neg"_a = nb::none(), "out"_a, "stream"_a = nb::none(),
            "Writes the current goal flags into out [N] bool, without moving or changing counters.")
        .def(
            "reset",
            [](PyEnv& e, ArrayArg states, ArrayArg task_ids, ArrayArg steps, ArrayArg counts, ArrayArg views,
               ArrayArg goal_pos, ArrayArg goal_neg, ArrayArg count, ArrayArg mask, bool keep_goals, ArrayArg at_goal,
               StreamArg stream, ArrayArg visited, ArrayArg visited_count, ArrayArg visited_status,
               ArrayArg reset_counts, bool sample, IntArg first_env_in, ArrayArg instance_thresholds,
               ArrayArg episode_return, ArrayArg episode_cost, ArrayArg episode_over, ArrayArg start_ids,
               ArrayArg start_length) {
                const u64 first_env = int_arg<u64>(first_env_in, "first_env");
                e.reset(states, task_ids, steps, counts, views, goal_pos, goal_neg, count, mask, keep_goals, at_goal,
                        stream, visited, visited_count, visited_status, reset_counts, sample, first_env,
                        instance_thresholds, episode_return, episode_cost, episode_over, start_ids, start_length);
            },
            "states"_a, "task_ids"_a = nb::none(), "steps"_a = nb::none(), nb::kw_only(), "counts"_a = nb::none(),
            "views"_a = nb::none(), "goal_pos"_a = nb::none(), "goal_neg"_a = nb::none(), "count"_a = nb::none(),
            "mask"_a = nb::none(), "keep_goals"_a = false, "at_goal"_a = nb::none(), "stream"_a = nb::none(),
            "visited"_a = nb::none(), "visited_count"_a = nb::none(), "visited_status"_a = nb::none(),
            "reset_counts"_a = nb::none(), "sample"_a = false, "first_env"_a = 0, "instance_thresholds"_a = nb::none(),
            "episode_return"_a = nb::none(), "episode_cost"_a = nb::none(), "episode_over"_a = nb::none(),
            "start_ids"_a = nb::none(), "start_length"_a = nb::none(),
            "Resets the rows with mask[i] (all rows without a mask) to the initial states of their instances "
            "(task_ids [N] int32, set by the caller first; None over a table of one): states [N, row_words], steps [N] "
            "int32 (0), the fast path's cache counts [N, cache_schemas] and views [N, cache_view_words], per-env goal "
            "masks goal_pos / goal_neg [N, words] (the instances' goals, unless keep_goals), count [N] int32 (the "
            "initial states' successors), at_goal [N] bool (whether the reset state is a goal; required on a device). "
            "The draw counters are kept. reset_counts [N] (u)int32: the sampler's counters, advanced for every reset "
            "row; sample=True first draws the reset rows' task ids from the sampler (the draw of the seed, env id "
            "first_env + i and reset_counts[i]), or from the distribution instance_thresholds [I] (u)int32. "
            "episode_return and episode_cost [N] float32 and episode_over [N] bool, the record of the episode, become 0 "
            "and False. With a bank of starts the rows begin from their entries start_ids [N] int32 (with sample=True "
            "drawn first), take the entry's state, instance, goal and start_length [N] int32, and the sampler and "
            "instance_thresholds are over the entries.")
        .def(
            "refresh",
            [](PyEnv& e, ArrayArg states, ArrayArg task_ids, ArrayArg counts, ArrayArg views, ArrayArg goal_pos,
               ArrayArg goal_neg, ArrayArg count, ArrayArg at_goal, StreamArg stream) {
                e.refresh(states, task_ids, counts, views, goal_pos, goal_neg, count, at_goal, stream);
            },
            "states"_a, "task_ids"_a = nb::none(), nb::kw_only(), "counts"_a = nb::none(), "views"_a = nb::none(),
            "goal_pos"_a = nb::none(), "goal_neg"_a = nb::none(), "count"_a = nb::none(), "at_goal"_a = nb::none(),
            "stream"_a = nb::none(),
            "Recomputes the fast path's cache, the successor counts [N] and the at_goal flags [N] of states, task ids or "
            "goal masks the caller wrote.")
        .def(
            "step",
            [](PyEnv& e, ArrayArg states, ArrayArg task_ids, ArrayArg steps, ArrayArg draws, ArrayArg counts,
               ArrayArg views, ArrayArg goal_pos, ArrayArg goal_neg, Arg<ann::EnvAction> action, ArrayArg next_task_ids,
               ArrayArg reward, ArrayArg terminated, ArrayArg truncated, ArrayArg count, ArrayArg final_states,
               ArrayArg schema, ArrayArg binding, ArrayArg invalid, ArrayArg goal, ArrayArg at_goal, IntArg first_env_in,
               StreamArg stream, ArrayArg visited, ArrayArg visited_count, ArrayArg visited_status, ArrayArg revisited,
               ArrayArg reset_counts, ArrayArg instance_thresholds, ArrayArg episode_return, ArrayArg episode_cost,
               ArrayArg episode_over, ArrayArg outcome, ArrayArg final_task_ids, ArrayArg final_steps,
               ArrayArg final_return, ArrayArg cost, ArrayArg final_cost, ArrayArg start_ids, ArrayArg start_length,
               ArrayArg next_start_ids, ArrayArg final_start_ids, ArrayArg final_start_length, ArrayArg drawn) {
                const u64 first_env = int_arg<u64>(first_env_in, "first_env");
                e.step(states, task_ids, steps, draws, counts, views, goal_pos, goal_neg, action, next_task_ids, reward,
                       terminated, truncated, count, final_states, schema, binding, invalid, goal, at_goal, first_env,
                       stream, visited, visited_count, visited_status, revisited, reset_counts, instance_thresholds,
                       episode_return, episode_cost, episode_over, outcome, final_task_ids, final_steps, final_return,
                       cost, final_cost, start_ids, start_length, next_start_ids, final_start_ids, final_start_length,
                       drawn);
            },
            "states"_a, "task_ids"_a = nb::none(), "steps"_a = nb::none(), "draws"_a = nb::none(), nb::kw_only(),
            "counts"_a = nb::none(), "views"_a = nb::none(), "goal_pos"_a = nb::none(), "goal_neg"_a = nb::none(),
            "action"_a = nb::none(), "next_task_ids"_a = nb::none(), "reward"_a = nb::none(),
            "terminated"_a = nb::none(), "truncated"_a = nb::none(), "count"_a = nb::none(),
            "final_states"_a = nb::none(), "schema"_a = nb::none(), "binding"_a = nb::none(), "invalid"_a = nb::none(),
            "goal"_a = nb::none(), "at_goal"_a = nb::none(), "first_env"_a = 0, "stream"_a = nb::none(),
            "visited"_a = nb::none(), "visited_count"_a = nb::none(), "visited_status"_a = nb::none(), "revisited"_a = nb::none(),
            "reset_counts"_a = nb::none(), "instance_thresholds"_a = nb::none(), "episode_return"_a = nb::none(),
            "episode_cost"_a = nb::none(), "episode_over"_a = nb::none(), "outcome"_a = nb::none(),
            "final_task_ids"_a = nb::none(), "final_steps"_a = nb::none(), "final_return"_a = nb::none(),
            "cost"_a = nb::none(), "final_cost"_a = nb::none(), "start_ids"_a = nb::none(),
            "start_length"_a = nb::none(), "next_start_ids"_a = nb::none(), "final_start_ids"_a = nb::none(),
            "final_start_length"_a = nb::none(), "drawn"_a = nb::none(),
            "One step of every environment: in index mode action [N] int64 indexes the canonical successor order "
            "(None: the random policy, drawing from draws [N] (u)int64 with the env ids first_env + i); next_task_ids "
            "[N] int32 names the instances autoresetting rows restart in; without them, given reset_counts [N] "
            "(u)int32 and a sampler or the distribution instance_thresholds [I] (u)int32, the rows restart in their next "
            "sampled instances (every autoreset advances its row's counter). In place: states, task_ids, steps, draws, "
            "the cache, the goal masks, at_goal [N] bool (the rows at a goal, which the step absorbs; required on a "
            "device) and the episodes' records, episode_return [N] float32 (the sum of the rewards), episode_cost [N] "
            "float32 (the sum of the step costs; environments with costs=True) and episode_over [N] bool (the episode "
            "ended and the row was not reset; required without autoreset); outputs (None: not written): reward [N] "
            "float32, terminated, truncated, invalid and goal [N] bool, count [N] int32, "
            "final_states [N, row_words], schema [N] int32, binding [N, >= label_width] int32, and of the episode up "
            "to this step, before an autoreset, outcome [N] uint8 (rl.Outcome), final_task_ids and final_steps [N] int32 "
            "and final_return [N] float32; with costs=True cost [N] float32 (of this step's action) and final_cost [N] "
            "float32 (of the episode up to it). Label mode takes action=(schema int32 [N], binding int32 [N, L]); "
            "inapplicable labels do not move, count is 0/1, and action=None is refused. With a bank of starts, "
            "next_start_ids takes the place of next_task_ids, start_ids and start_length [N] int32 are updated by the "
            "autoresets, and final_start_ids and final_start_length [N] int32 are those of the episode up to this "
            "step. Of a probabilistic task: drawn [N] int32 is the outcome of the row's action that the step drew (-1: "
            "no move); it needs draws, with actions too.")
        .def("clear_visited", [](PyEnv& e, ArrayArg states, ArrayArg task_ids, ArrayArg visited,
                                 ArrayArg visited_count, ArrayArg visited_status, ArrayArg mask, StreamArg stream) {
            e.clear_visited(states, task_ids, visited, visited_count, visited_status, mask, stream);
        }, "states"_a, "task_ids"_a = nb::none(), nb::kw_only(), "visited"_a, "visited_count"_a, "visited_status"_a, "mask"_a = nb::none(),
             "stream"_a = nb::none(),
             "Clears the visited tables of the rows with mask [N] bool (None: all) and inserts their current states; the "
             "overflow status is kept. A device Env runs on `stream` without a host synchronization.")
        .def(
            "set_starts",
            [](PyEnv& e, ArrayArg states, ArrayArg task_ids, ArrayArg goal_pos, ArrayArg goal_neg, ArrayArg length,
               ArrayArg valid, ArrayArg mask, StreamArg stream) {
                e.set_starts(states, task_ids, goal_pos, goal_neg, length, valid, mask, stream);
            },
            "states"_a, "task_ids"_a, "goal_pos"_a, "goal_neg"_a, nb::kw_only(), "length"_a = nb::none(),
            "valid"_a = nb::none(), "mask"_a = nb::none(), "stream"_a = nb::none(),
            "Writes starts into the bank (starts=B): entry k takes states[k] [B, row_words], task_ids[k], goal_pos[k], "
            "goal_neg[k] [B, words] and length[k] (None: 0) where valid[k] and mask[k] [B] bool (None: all). Later "
            "resets and autoresets begin from the new entries; running episodes are untouched. An entry with a task id "
            "outside the table or slots its instance does not have is refused (CPU: at once, nothing is written; a "
            "device Env leaves it as it was and check_errors() raises).")
        .def(
            "copy_starts",
            [](PyEnv& e, ArrayArg states, ArrayArg task_ids, ArrayArg goal_pos, ArrayArg goal_neg, ArrayArg length,
               StreamArg stream) { e.copy_starts(states, task_ids, goal_pos, goal_neg, length, stream); },
            "states"_a, "task_ids"_a, "goal_pos"_a, "goal_neg"_a, "length"_a, nb::kw_only(), "stream"_a = nb::none(),
            "Copies the bank's entries into the given arrays (the shapes of set_starts()).")
        .def("_set_starts_ptrs", &PyEnv::set_starts_ptrs, "ptrs"_a, "stream"_a = nb::none(),
             "set_starts() on data pointers (states, task_ids, goal_pos, goal_neg, length, valid, mask; 0: None) of "
             "checked tensors of the bank's shapes.")
        .def_prop_ro("num_starts", &PyEnv::num_starts, "The entries of the bank of starts (0: no bank).")
        .def("_clear_visited_ptrs", &PyEnv::clear_visited_ptrs, "rows"_a, "ptrs"_a, "stream"_a = nb::none(),
             "visited_capacity"_a = 0,
             "clear_visited() on data pointers (states, task_ids, visited, visited_count, visited_status, mask; 0: None) of "
             "checked tensors.")
        .def("_reset_ptrs", &PyEnv::reset_ptrs, "rows"_a, "ptrs"_a, "keep_goals"_a = false, "stream"_a = nb::none(),
             "visited_capacity"_a = 0, "sample"_a = false, "first_env"_a = 0,
             "reset() on data pointers (states, task_ids, steps, counts, views, goal_pos, goal_neg, count, mask, at_goal, "
             "visited, visited_count, visited_status, reset_counts, instance_thresholds, episode_return, episode_cost, "
             "episode_over, start_ids, start_length; 0: None) of checked tensors; the torch ops' entry point.")
        .def("_refresh_ptrs", &PyEnv::refresh_ptrs, "rows"_a, "ptrs"_a, "stream"_a = nb::none(),
             "refresh() on data pointers (states, task_ids, counts, views, goal_pos, goal_neg, count, at_goal; 0: "
             "None) of checked tensors.")
        .def("_step_ptrs", &PyEnv::step_ptrs, "rows"_a, "ptrs"_a, "label_width"_a, "inputs"_a,
             "first_env"_a = 0, "stream"_a = nb::none(), "binding_stride"_a = 0, "visited_capacity"_a = 0,
             "step() on data pointers (states, task_ids, steps, draws, counts, views, goal_pos, goal_neg, action, "
             "next_task_ids, reward, terminated, truncated, count, final_states, schema, binding, invalid, goal, "
             "at_goal, action_schema, action_binding, visited, visited_count, visited_status, revisited, reset_counts, "
             "instance_thresholds, episode_return, episode_cost, episode_over, outcome, final_task_ids, final_steps, "
             "final_return, cost, final_cost, start_ids, start_length, final_start_ids, final_start_length, drawn; "
             "0: None) "
             "of checked tensors, and those of the rollout inputs' arrays "
             "(_set_inputs); binding_stride is the input binding width.")
        .def("_set_inputs", &PyEnv::set_inputs, "rows"_a, "words"_a, "row_words"_a, "state_words"_a, "label_width"_a,
             "autoreset"_a, "capacities"_a, "present"_a,
             "Registers the rollout inputs that the environment's steps update natively: state_words, the words of a "
             "row of stage and previous (words, or row_words with the numeric words), the capacity of each ring, and "
             "which arrays a step gets of task, stage, stage_steps, previous and final_previous, then per ring of count, "
             "head, executed, final_count, final_head, clock, age, timestamp, words, schema, binding, added and "
             "removed.")
        .def("_clear_inputs", &PyEnv::clear_inputs, "Unregisters the rollout inputs (_set_inputs).")
        .def("_set_env_ids", &PyEnv::set_env_ids_ptr, "ids"_a,
             "The data pointer of per-row env ids (int32 [N] on the device, kept alive by the caller; 0: none) that "
             "reset and step draw with in place of first_env + i, for rl.torch.evaluate.")
        .def("_random_actions_ptrs", &PyEnv::random_actions_ptrs, "rows"_a, "ptrs"_a, "first_env"_a = 0,
             "max_actions"_a = nb::none(), "stream"_a = nb::none(),
             "random_actions() on data pointers (draws, count, out) of checked tensors.")
        .def(
            "random_actions",
            [](PyEnv& e, ArrayArg draws, ArrayArg count, ArrayArg out, IntArg first_env_in, IntArg max_actions_in, StreamArg stream) {
                const u64 first_env = int_arg<u64>(first_env_in, "first_env");
                e.random_actions(draws, count, out, first_env, max_actions_arg(max_actions_in), stream);
            },
            "draws"_a, "count"_a, "out"_a, nb::kw_only(), "first_env"_a = 0, "max_actions"_a = nb::none(), "stream"_a = nb::none(),
            "The random policy's next choices without stepping: out[i] = successor_indices(seed, first_env + i, "
            "draws[i], min(count[i], max_actions)) (max_actions None: no limit; 0 where there is no successor), int64 [N]. "
            "A step with these actions takes the same successors as the random policy's step (count <= max_actions).")
        .def("check_errors", &PyEnv::check_errors,
             "Device Env: waits for its work and raises RuntimeError if a fast-path step met a state its cache did not "
             "describe (states written without refresh()), ValueError for task ids outside the table, for "
             "invalid instance weights and for restored rows outside their source, and OverflowError if a step of a "
             "numeric table met a successor value that is not an int32 (i32 storage). A no-op on the CPU.")
        .def("__repr__", [](const PyEnv& e) {
            return std::string("Env(") + (e.on_device() ? "cuda:" + std::to_string(*e.device()) : std::string("cpu")) +
                   (e.fast() ? ", fast" : "") + ", instances=" + std::to_string(e.num_instances()) +
                   ", words=" + std::to_string(e.row_words()) + ")";
        });

    m.def(
        "fast_unsupported",
        [](SuiteArg table, bool canonical, bool witness, const std::string& actions) -> std::string {
            const SuiteRef ref = suite_of(table);
            if (actions != "index" && actions != "label")
                throw nb::value_error("mymyr: actions must be 'index' or 'label'");
#if defined(MYMYR_HAS_CUDA)
            rl::EnvConfig c;
            c.canonical_order = canonical;
            c.witness_pruning = witness;
            c.actions = actions == "label" ? rl::ActionSpace::Label : rl::ActionSpace::Index;
            return cuda::DeviceEnv::fast_unsupported(*ref.suite, c);
#else
            (void)ref;
            (void)canonical;
            (void)witness;
            return "a CPU build (no CUDA backend)";
#endif
        },
        "table"_a, nb::kw_only(), "canonical_order"_a = true, "witness_pruning"_a = false, "actions"_a = "index",
        "Why the device fast path does not run the table ('' if it does); with actions='label', why a device "
        "environment cannot step labels (label mode runs on the fast path only).");

    m.def(
        "philox",
        [](ArrayArg counters, IntArg seed_in) {
            const u64 seed = int_arg<u64>(seed_in, "seed");
            Imports in(-1, dl::k_stream_default);
            std::vector<i64> ext;
            const u32* c = in.get<const u32>(counters, "counters", {u32t, i32t}, {-1, 4}, false, &ext);
            const u64 n = static_cast<u64>(ext[0]);
            auto block = Block::make(std::max<u64>(n, 1) * 4 * sizeof(u32));
            auto* out = reinterpret_cast<u32*>(block->data());
            for (u64 i = 0; i < n; ++i)
            {
                const rl::rng::Block4 r = rl::rng::philox4x32_10({{c[4 * i], c[4 * i + 1], c[4 * i + 2], c[4 * i + 3]}},
                                                                 static_cast<u32>(seed), static_cast<u32>(seed >> 32));
                std::copy_n(r.v, 4, out + 4 * i);
            }
            return ArrayOut(host_u32_array(std::move(block), {static_cast<i64>(n), 4}));
        },
        "counters"_a, "seed"_a,
        "Philox-4x32-10 blocks of host counters [n, 4] (uint32) under the key (seed low, seed high): NumPy uint32 "
        "[n, 4], equal to cuRAND's curand_Philox4x32_10.");

    m.def(
        "successor_indices",
        [](IntArg seed_in, ArrayArg envs, ArrayArg draws, ArrayArg counts) {
            const u64 seed = int_arg<u64>(seed_in, "seed");
            Imports in(-1, dl::k_stream_default);
            std::vector<i64> ext;
            const u64* e = in.get<const u64>(envs, "envs", {i64t, u64t}, {-1}, false, &ext);
            const i64 n = ext[0];
            const u64* d = in.get<const u64>(draws, "draws", {i64t, u64t}, {n}, false);
            const i32* c = in.get<const i32>(counts, "counts", {i32t}, {n}, false);
            auto block = Block::make(std::max<u64>(static_cast<u64>(n), 1) * sizeof(i64));
            auto* out = reinterpret_cast<i64*>(block->data());
            for (i64 i = 0; i < n; ++i)
                out[i] = c[i] <= 0 ? i64{-1} : i64{rl::rng::successor_index(seed, e[i], d[i], static_cast<u32>(c[i]))};
            ArraySpec s{block, out, rl::DType::I64, {n}, {}, false, false};
            return ArrayOut(export_array(std::move(s), Framework::Numpy, default_words(Framework::Numpy)));
        },
        "seed"_a, "envs"_a, "draws"_a, "counts"_a,
        "The random policy's choices: for env ids [n] (u)int64, draw counters [n] (u)int64 and successor "
        "counts [n] int32, the uniform index in [0, count) of each draw (-1 for count 0), as NumPy int64 [n]. "
        "Env.step draws index successor_indices(seed, first_env + i, draws[i], count[i]) and then advances draws[i].");
}
}  // namespace mymyr::python
