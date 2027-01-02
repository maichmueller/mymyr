// mymyr._core._rl: batched RL primitives.
//   TaskTable(tasks)                          many instances of one domain
//   TaskSuite(tables), TaskSuite.group(tasks) instances of several domains: every entry point takes a suite or a
//                                             table (the suite of its domain)
//   expand(table, states, task_ids)           flat CSR + optional padded view, canonical order, labels
//   expand_into(table, states, task_ids, succ=..., ...)   destination-passing into caller arrays
//   random_walks                              the native rollout reference loop
//   successor_bounds                          per instance, a bound of every reachable state's successor count
//   ThreadPool                               a user-held pool for splitting one batch over threads
//   CpuEnvPool                                EnvPool-style asynchronous environments on the CPU
// A Task or TaskHandle is accepted wherever a TaskTable is: its table of one (cached on the task core); task_ids may
// then be None. Task ids are global over a suite (rl/task_suite.hpp). expand / expand_into take CUDA device arrays in
// CUDA builds: the device path (device_hooks.hpp).
// Every array input is taken zero-copy, and every output is a view of one mymyr-owned block per call, exported to the
// caller's framework (arrays.hpp).

#include "arrays.hpp"
#include "device_hooks.hpp"
#include "dlpack.hpp"
#include "py_domain.hpp"
#include "py_expansion.hpp"
#include "py_formula.hpp"
#include "py_pool.hpp"
#include "py_rows.hpp"
#include "py_table.hpp"
#include "translate_bindings.hpp"
#include "py_task.hpp"
#include "rl_imports.hpp"
#include "rl_typing.hpp"

#include "mymyr/core/bitset.hpp"
#include "mymyr/core/thread_pool.hpp"
#include "mymyr/core/threads.hpp"
#include "mymyr/heuristics/relaxed_task.hpp"
#include "mymyr/rl/expand.hpp"
#include "mymyr/rl/step_costs.hpp"
#include "mymyr/rl/goal_templates.hpp"
#include "mymyr/rl/masks.hpp"
#include "mymyr/rl/pool.hpp"
#include "mymyr/rl/rng.hpp"
#include "mymyr/task/workspace.hpp"

#include <nanobind/nanobind.h>
#include <nanobind/stl/filesystem.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/string_view.h>
#include <nanobind/stl/variant.h>
#include <nanobind/stl/vector.h>

#include <algorithm>
#include <atomic>
#include <bit>
#include <cctype>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string_view>
#include <thread>
#include <variant>

namespace mymyr::python
{
using namespace nb::literals;

DeviceHooks& device_hooks()
{
    static DeviceHooks h;
    return h;
}

bool is_cuda_array(nb::handle obj) { return !obj.is_none() && dl::dlpack_device(obj).device_type == dl::k_cuda; }

// ------------------------------------------------------------------------------------------------ tables (py_table.hpp)

TableRef table_of(nb::handle obj)
{
    if (nb::isinstance<PyTable>(obj))
    {
        PyTable* p = nb::inst_ptr<PyTable>(obj);
        return {p->table, p, nullptr, nb::borrow(obj)};
    }
    if (nb::isinstance<PyTask>(obj) || nb::isinstance<PyHandle>(obj))
    {
        const Owner o = owner_of(obj);
        return {o.core->table(), nullptr, o.core, o.obj};
    }
    throw nb::type_error(("mymyr: expected a mymyr.rl.TaskTable, a Task or a TaskHandle, not " +
                          nb::cast<std::string>(nb::type_name(obj.type())))
                             .c_str());
}

SuiteRef suite_of(nb::handle obj)
{
    if (nb::isinstance<PySuite>(obj))
    {
        PySuite* p = nb::inst_ptr<PySuite>(obj);
        return {p->suite, p, nullptr, nullptr, nb::borrow(obj)};
    }
    if (nb::isinstance<PyTable>(obj))
    {
        PyTable* p = nb::inst_ptr<PyTable>(obj);
        return {p->suite, nullptr, p, nullptr, nb::borrow(obj)};
    }
    if (nb::isinstance<PyTask>(obj) || nb::isinstance<PyHandle>(obj))
    {
        const Owner o = owner_of(obj);
        return {o.core->suite(), nullptr, nullptr, o.core, o.obj};
    }
    throw nb::type_error(("mymyr: expected a mymyr.rl.TaskSuite, a TaskTable, a Task or a TaskHandle, not " +
                          nb::cast<std::string>(nb::type_name(obj.type())))
                             .c_str());
}

u32 packed_words(nb::handle states)
{
    u32 w = 1;
    auto add = [&](nb::handle h)
    {
        if (is_state(h))
            w = std::max(w, state_of(h).core->task->words());
    };
    if (nb::isinstance<nb::list>(states) || nb::isinstance<nb::tuple>(states))
        for (nb::handle h : nb::borrow<nb::sequence>(states))
            add(h);
    else
        add(states);
    return w;
}

const i32* import_task_ids(nb::handle obj, u64 rows, u32 instances, std::vector<i32>& copy, std::shared_ptr<void>& keep,
                           const char* name, const char* noun, TaskIdRange range, const char* what, const char* counted)
{
    if (obj.is_none())
        return nullptr;
    const std::string q = std::string("mymyr: '") + name + "'";
    auto checked = [&](i64 v, u64 row) {
        if (range == TaskIdRange::Any)  // an id past int32 stays one that names no instance
        {
            using Limits = std::numeric_limits<i32>;
            return static_cast<i32>(std::clamp<i64>(v, Limits::min(), Limits::max()));
        }
        if (v < (range == TaskIdRange::Padded ? -1 : 0) || v >= static_cast<i64>(instances))
            throw nb::value_error(("mymyr: " + std::string(what) + " " + std::to_string(v) + " of row " +
                                   std::to_string(row) + " is outside the " + noun + "'s " + std::to_string(instances) +
                                   " " + counted)
                                      .c_str());
        return static_cast<i32>(v);
    };
    const dl::Device dev = dl::dlpack_device(obj);
    if (dev.device_type < 0)
    {
        if (!nb::isinstance<nb::sequence>(obj) || nb::isinstance<nb::str>(obj))
            throw nb::type_error((q + " must be an int32 array [N] or a sequence of ints").c_str());
        const nb::sequence seq = nb::borrow<nb::sequence>(obj);
        if (nb::len(seq) != rows)
            throw nb::value_error((q + " has " + std::to_string(nb::len(seq)) + " entries; the batch has " +
                                   std::to_string(rows) + " rows")
                                      .c_str());
        copy.resize(rows);
        for (u64 r = 0; r < rows; ++r)
            copy[r] = checked(int_arg<i64>(seq[r], name), r);
        return rows ? copy.data() : static_cast<const i32*>(dl::no_elements());
    }
    if (!dl::host_accessible(dev.device_type))
        throw nb::type_error((q + " must be a host array, as the states").c_str());
    dl::Imported im = dl::import_dlpack(obj, dl::k_stream_default);
    const bool is_int = (im.dtype.code == dl::k_int || im.dtype.code == dl::k_uint) && im.dtype.lanes == 1;
    if (!is_int || (im.dtype.bits != 32 && im.dtype.bits != 64))
        throw nb::type_error((q + " must hold int32 (or int64) instance indices").c_str());
    if (im.shape.size() != 1 || static_cast<u64>(im.shape[0]) != rows)
        throw nb::value_error((q + " must have shape [" + std::to_string(rows) + "] (one instance per row)").c_str());
    if (rows == 0)
        return static_cast<const i32*>(dl::no_elements());
    const i64 stride = rows > 1 ? im.strides[0] : 1;
    if (im.dtype.bits == 32 && stride == 1 && im.dtype.code == dl::k_int)
    {
        keep = std::move(im.keep);
        return static_cast<const i32*>(im.data);
    }
    copy.resize(rows);
    for (u64 r = 0; r < rows; ++r)
    {
        const u64 at = r * static_cast<u64>(stride);
        i64 v = 0;
        if (im.dtype.bits == 32)
            v = im.dtype.code == dl::k_int ? i64{static_cast<const i32*>(im.data)[at]} : i64{static_cast<const u32*>(im.data)[at]};
        else if (im.dtype.code == dl::k_int)
            v = static_cast<const i64*>(im.data)[at];
        else
        {
            const u64 u = static_cast<const u64*>(im.data)[at];
            v = u > static_cast<u64>(std::numeric_limits<i64>::max()) ? -1 : static_cast<i64>(u);
        }
        copy[r] = checked(v, r);
    }
    return copy.data();
}

std::vector<u32> thresholds_of(nb::handle sampler)
{
    if (sampler.is_none())
        return {};
    const auto table = nb::cast<nb::ndarray<const u32, nb::ndim<1>, nb::c_contig, nb::device::cpu>>(
        sampler.attr("thresholds"));
    return {table.data(), table.data() + table.shape(0)};
}

std::vector<u32> step_limits_arg(nb::handle max_steps, u32 instances, const char* call)
{
    constexpr u32 most = 0x7FFFFFFF;
    if (max_steps.is_none())
        return {};
    std::vector<u32> limits;
    auto rank = [](nb::handle a) { return nb::len(nb::object(a.attr("shape"))); };
    const bool array = nb::hasattr(max_steps, "shape") && rank(max_steps) != 0;
    if (array)  // an array has an __index__, too, if it holds one element
    {
        const nb::object a = nb::module_::import_("mymyr.rl._ops")
                                 .attr("host_array")(max_steps, "max_steps", nb::none(), "call"_a = call);
        const std::string kind = nb::cast<std::string>(a.attr("dtype").attr("kind"));
        if (kind != "i" && kind != "u")
            throw nb::type_error("mymyr: max_steps must hold ints");
        if (rank(a) != 1)
            throw nb::value_error("mymyr: max_steps must be one limit or one per instance");
        limits = int_list_arg<u32>(a.attr("tolist")(), "max_steps", 1, most);
    }
    else if (PyIndex_Check(max_steps.ptr()) || !PySequence_Check(max_steps.ptr()))
        return {*opt_int_arg<u32>(max_steps, "max_steps", 1, most)};
    else
        limits = int_list_arg<u32>(max_steps, "max_steps", 1, most);
    if (limits.size() != instances)
        throw nb::value_error(("mymyr: max_steps has " + std::to_string(limits.size()) + " limits for " +
                               std::to_string(instances) + (instances == 1 ? " instance" : " instances"))
                                  .c_str());
    return limits;
}

StepLimitsOut step_limits_value(const std::vector<u32>& limits)
{
    if (limits.empty())
        return nb::none();
    if (limits.size() == 1)
        return nb::int_(limits[0]);
    auto block = Block::make(limits.size() * sizeof(i32));
    std::copy(limits.begin(), limits.end(), reinterpret_cast<i32*>(block->data()));
    ArraySpec s{block, block->data(), rl::DType::I32, {static_cast<i64>(limits.size())}, {}, true, false};
    return export_array(std::move(s), Framework::Numpy, default_words(Framework::Numpy));
}

rl::DeadEnd parse_dead_end(const std::string& s)
{
    if (s == "no_successors")
        return rl::DeadEnd::NoSuccessors;
    if (s == "none")
        return rl::DeadEnd::None;
    throw nb::value_error("mymyr: dead_end must be 'no_successors' or 'none'");
}

const char* dead_end_name(rl::DeadEnd d) noexcept { return d == rl::DeadEnd::None ? "none" : "no_successors"; }

std::shared_ptr<const rl::StepCosts> SuiteRef::step_costs() const
{
    StepCostsCache& c = ps ? ps->step_costs : py ? py->step_costs : core->step_costs;
    const std::lock_guard lock(c.mutex);
    if (!c.costs)
        c.costs = suite ? std::make_shared<const rl::StepCosts>(suite) : std::make_shared<const rl::StepCosts>(core->task);
    return c.costs;
}

namespace
{
/// The flat result of one expand call: one block holding every array.
struct FlatResult
{
    std::shared_ptr<Block> block;
    u64 rows = 0, capacity = 0, total = 0, generated = 0;
    u32 words = 0, label_width = 0, words_needed = 0;
    u32 numeric_words = 0;  // numeric tables: rows are [words | numeric_words]
    u64 off_succ = 0, off_parent = 0, off_schema = 0, off_binding = 0, off_goal = 0, off_derived = 0, off_offsets = 0;
    u32 derived_words = 0;  // words per row of the derived array
    bool has_goal = false, has_derived = false;
    bool has_hashes = false, has_noops = false, has_index = false, has_cost = false;
    u64 off_hashes = 0, off_noops = 0, off_canonical = 0, off_cost = 0;

    [[nodiscard]] u64 valid() const noexcept { return std::min(total, capacity); }
    template<class T>
    [[nodiscard]] T* at(u64 off) const noexcept
    {
        return reinterpret_cast<T*>(block->data() + off);
    }
    [[nodiscard]] rl::Expansion view() const
    {
        rl::Expansion x;
        x.capacity = capacity;
        x.words = words;
        x.label_width = label_width;
        x.succ = at<u64>(off_succ);
        x.parent = at<i32>(off_parent);
        x.schema = at<i32>(off_schema);
        x.binding = at<i32>(off_binding);
        x.goal = has_goal ? at<u8>(off_goal) : nullptr;
        x.derived = has_derived && derived_words ? at<u64>(off_derived) : nullptr;
        x.derived_words = derived_words;
        x.offsets = at<i32>(off_offsets);
        x.total = total;
        x.generated = generated;
        x.succ_hash = has_hashes ? at<u64>(off_hashes) : nullptr;
        x.noop = has_noops ? at<u8>(off_noops) : nullptr;
        x.index = has_index ? at<i32>(off_canonical) : nullptr;
        x.words_needed = words_needed;
        x.numeric_words = numeric_words;
        return x;
    }
    [[nodiscard]] i64 row_words() const noexcept { return static_cast<i64>(words) + numeric_words; }
};

FlatResult allocate_flat(u64 rows, u64 cap, u32 W, u32 NN, u32 L, bool goal, std::optional<u32> derived, bool hashes, bool noops,
                         bool drop, bool costs)
{
    FlatResult r;
    BlockLayout lay;
    r.rows = rows;
    r.capacity = cap;
    r.words = W;
    r.numeric_words = NN;
    r.label_width = L;
    r.has_goal = goal;
    r.has_hashes = hashes;
    r.has_noops = noops || drop;
    r.has_index = drop;
    r.off_hashes = lay.add(hashes ? cap : 0, sizeof(u64));
    r.off_noops = lay.add(r.has_noops ? cap : 0, 1);
    r.off_canonical = lay.add(drop ? cap : 0, sizeof(i32));
    r.has_derived = derived.has_value();
    r.derived_words = derived.value_or(0);
    r.off_succ = lay.add(cap, (u64{W} + NN) * sizeof(u64));
    r.off_parent = lay.add(cap, sizeof(i32));
    r.off_schema = lay.add(cap, sizeof(i32));
    r.off_binding = lay.add(cap, u64{L} * sizeof(i32));
    r.off_goal = lay.add(goal ? cap : 0, 1);
    r.off_derived = lay.add(derived ? cap : 0, u64{r.derived_words} * sizeof(u64));
    r.off_offsets = lay.add(checked_add(rows, 1, "the offsets"), sizeof(i32));
    r.has_cost = costs;
    if (costs)
        r.off_cost = lay.add(cap, sizeof(f32));
    r.block = Block::make(lay.bytes);
    return r;
}

struct PaddedResult
{
    std::shared_ptr<Block> block;
    u64 rows = 0;
    u32 k = 0, words = 0, label_width = 0, numeric_words = 0;
    u64 off_index = 0, off_mask = 0, off_count = 0, off_succ = 0, off_schema = 0, off_binding = 0, off_goal = 0, off_derived = 0;
    u32 derived_words = 0;
    bool has_goal = false, has_derived = false, overflow = false;
    bool has_hashes = false, has_noops = false, has_canonical = false, has_cost = false;
    u64 off_hashes = 0, off_noops = 0, off_canonical = 0, off_cost = 0;
    Framework fw = Framework::Numpy;
    WordEncoding enc;
};

PaddedResult make_padded(const FlatResult& f, u32 k, Framework fw, WordEncoding enc)
{
    PaddedResult p;
    BlockLayout lay;
    p.rows = f.rows;
    p.k = k;
    p.words = f.words;
    p.numeric_words = f.numeric_words;
    p.label_width = f.label_width;
    p.has_goal = f.has_goal;
    p.has_hashes = f.has_hashes;
    p.has_noops = f.has_noops;
    p.has_canonical = f.has_index;
    p.has_derived = f.has_derived;
    p.derived_words = f.derived_words;
    p.fw = fw;
    p.enc = enc;
    const u64 NK = checked_mul({f.rows, k}, "a padded expansion (rows x k)");
    p.off_hashes = lay.add(f.has_hashes ? NK : 0, sizeof(u64));
    p.off_noops = lay.add(f.has_noops ? NK : 0, 1);
    p.off_canonical = lay.add(f.has_index ? NK : 0, sizeof(i32));
    p.off_index = lay.add(NK, sizeof(i32));
    p.off_mask = lay.add(NK, 1);
    p.off_count = lay.add(f.rows, sizeof(i32));
    p.off_succ = lay.add(NK, (u64{f.words} + f.numeric_words) * sizeof(u64));
    p.off_schema = lay.add(NK, sizeof(i32));
    p.off_binding = lay.add(NK, u64{f.label_width} * sizeof(i32));
    p.off_goal = lay.add(f.has_goal ? NK : 0, 1);
    p.off_derived = lay.add(f.has_derived ? NK : 0, u64{f.derived_words} * sizeof(u64));
    p.has_cost = f.has_cost;
    if (f.has_cost)
        p.off_cost = lay.add(NK, sizeof(f32));
    p.block = Block::make(lay.bytes);
    std::byte* b = p.block->data();
    rl::PaddedExpansion out;
    out.k = k;
    out.succ_hash = f.has_hashes ? reinterpret_cast<u64*>(b + p.off_hashes) : nullptr;
    out.noop = f.has_noops ? reinterpret_cast<u8*>(b + p.off_noops) : nullptr;
    out.canonical = f.has_index ? reinterpret_cast<i32*>(b + p.off_canonical) : nullptr;
    out.index = reinterpret_cast<i32*>(b + p.off_index);
    out.mask = reinterpret_cast<u8*>(b + p.off_mask);
    out.count = reinterpret_cast<i32*>(b + p.off_count);
    out.words = f.words;
    out.numeric_words = f.numeric_words;
    out.succ = reinterpret_cast<u64*>(b + p.off_succ);
    out.schema = reinterpret_cast<i32*>(b + p.off_schema);
    out.label_width = f.label_width;
    out.binding = reinterpret_cast<i32*>(b + p.off_binding);
    out.goal = f.has_goal ? reinterpret_cast<u8*>(b + p.off_goal) : nullptr;
    out.derived_words = f.derived_words;
    out.derived = f.has_derived && f.derived_words ? reinterpret_cast<u64*>(b + p.off_derived) : nullptr;
    {
        nb::gil_scoped_release release;
        rl::pad(f.view(), f.rows, out);
        if (f.has_cost)
        {
            const f32* cost = f.at<f32>(f.off_cost);
            auto* padded = reinterpret_cast<f32*>(b + p.off_cost);
            for (u64 i = 0; i < NK; ++i)
                padded[i] = out.mask[i] ? cost[out.index[i]] : 0.0f;
        }
    }
    p.overflow = out.overflow;
    return p;
}

u32 auto_k(const FlatResult& f)
{
    const i32* off = f.at<i32>(f.off_offsets);
    i32 m = 1;
    for (u64 i = 0; i < f.rows; ++i)
        m = std::max(m, off[i + 1] - off[i]);
    return std::bit_ceil(static_cast<u32>(m));
}

/// The Python-visible expansion: arrays are exported on access (zero-copy views of the result block).
struct PyExpansion
{
    FlatResult flat;
    Framework fw = Framework::Numpy;
    WordEncoding enc;
    SuiteRef ref;               // for action() (the owner of row i's instance)
    std::vector<i32> task_ids;  // the batch's instances (tables of several instances; empty: instance 0)
    std::optional<PaddedResult> padded;
    bool single = false;

    nb::object array(u64 off, rl::DType dt, std::vector<i64> shape, bool words = false) const
    {
        ArraySpec s;
        s.owner = std::shared_ptr<const void>(flat.block, flat.block->data() + off);
        s.data = flat.block->data() + off;
        s.dtype = dt;
        s.shape = std::move(shape);
        s.words = words;
        return export_array(std::move(s), fw, enc);
    }
    [[nodiscard]] u32 instance_of_state(u64 i) const { return task_ids.empty() ? 0u : static_cast<u32>(task_ids[i]); }
};

nb::object padded_array(const PaddedResult& p, u64 off, rl::DType dt, std::vector<i64> shape, bool words = false)
{
    ArraySpec s;
    s.owner = std::shared_ptr<const void>(p.block, p.block->data() + off);
    s.data = p.block->data() + off;
    s.dtype = dt;
    s.shape = std::move(shape);
    s.words = words;
    return export_array(std::move(s), p.fw, p.enc);
}

rl::ExpandOptions expand_options(bool canonical, bool witness, bool validate, bool drop = false)
{
    rl::ExpandOptions o;
    o.canonical_order = canonical;
    o.witness_pruning = witness;
    o.validate = validate;
    o.drop_noops = drop;
    return o;
}

template<class Table>
void run_expand(const Table& table, const rl::StateBatchView& in, const i32* ids, rl::Expansion& x,
                const rl::ExpandOptions& o, PyPool* pool, u32 threads)
{
    nb::gil_scoped_release release;
    if (pool)
    {
        std::lock_guard lock(pool->mutex);
        rl::expand(table, in, ids, x, o, *pool->pool, pool->scratch);
    }
    else if (threads > 1)
    {
        ThreadPool tmp(threads);
        rl::ExpandScratch scratch;
        rl::expand(table, in, ids, x, o, tmp, scratch);
    }
    else
        rl::expand(table, in, ids, x, o);
}

/// The host expansion source: immutable suite metadata, or the live layout of a single lazy task.
struct ExpansionSource
{
    SuiteRef ref;
    const Task* local = nullptr;
    explicit ExpansionSource(nb::handle obj)
    {
        if (nb::isinstance<PyTask>(obj) || nb::isinstance<PyHandle>(obj))
        {
            const Owner o = owner_of(obj);
            if (!o.core->task->atoms().frozen())
            {
                local = o.core->task.get();
                ref.core = o.core;
                ref.obj = o.obj;
                return;
            }
        }
        ref = suite_of(obj);
    }
    [[nodiscard]] u32 size() const noexcept { return local ? 1 : ref.suite->size(); }
    [[nodiscard]] const char* noun() const noexcept { return local ? "task" : ref.suite->noun(); }
    [[nodiscard]] const Task* task(u32 i) const { return local ? local : ref.suite->task(i).get(); }
    [[nodiscard]] u32 numeric_words() const noexcept { return local ? local->numeric_words() : ref.suite->numeric_words(); }
    [[nodiscard]] u32 derived_words() const noexcept
    {
        return local ? bits::words_for(local->atoms().max_derived_slots()) : ref.suite->derived_words();
    }
    [[nodiscard]] u32 label_width() const noexcept { return local ? rl::max_label_width(*local) : ref.suite->label_width(); }
    [[nodiscard]] u32 batch_words(const i32* ids, u64 rows) const noexcept
    {
        return local ? std::max<u32>(local->words(), 1) : ref.suite->batch_words(ids, rows);
    }
    void check_task_ids(const i32* ids, u64 rows) const
    {
        if (!local)
            ref.suite->check_task_ids(ids, rows);
        else
            for (u64 i = 0; ids && i < rows; ++i)
                if (ids[i] != 0)
                    throw nb::value_error("mymyr: expand: a single task requires task id zero");
    }
    void run(const rl::StateBatchView& in, const i32* ids, rl::Expansion& x, const rl::ExpandOptions& opt,
             PyPool* pool, u32 threads) const
    {
        if (local)
            run_expand(*local, in, ids, x, opt, pool, threads);
        else
            run_expand(*ref.suite, in, ids, x, opt, pool, threads);
    }
};

// ------------------------------------------------------------------------------------------------ argument types
// (typing.hpp, py_task.hpp, py_table.hpp: rendered in the stubs; the functions check their arguments themselves)
using TaskArg = Arg<std::variant<PyTask, PyHandle>>;
using SizeArg = Arg<u64>;
using PoolArg = Arg<PyPool>;
using ArrayArg = Arg<ann::ArrayLike>;
/// A mymyr.cuda.Context: typing.Any, since CPU builds have no mymyr.cuda (streams: StreamArg, typing.hpp).
using ContextArg = Arg<ann::Any>;
using ArrayOut = Arg<ann::Any>;
/// Host inputs give an Expansion; device inputs (CUDA builds) a mymyr.cuda.DeviceExpansion.
using ExpansionOut = Arg<std::variant<PyExpansion, ann::Any>>;
using ResultDict = nb::typed<nb::dict, std::string, ann::Any>;
using BundleDict = nb::typed<nb::dict, std::string, ann::Any>;

ExpansionOut expand(SuiteArg table, StatesLike states, TaskIdsArg task_ids, SizeArg capacity, SizeArg words, SizeArg k,
                    bool goal, bool derived, bool canonical, bool witness, PoolArg pool, IntArg threads_in, FrameworkArg framework,
                    bool validate, StreamArg stream, ContextArg ctx, bool hashes, bool noops, bool drop, bool costs)
{
    if (device_hooks().expand && is_cuda_array(states))
        return device_hooks().expand({table, states, task_ids, capacity, words, k, goal, derived, canonical, witness,
                                      framework, validate, stream, ctx, hashes, noops, drop, costs});
    const u32 threads = threads_arg(threads_in);
    ExpansionSource tt(table);
    SuiteRef& ref = tt.ref;
    StateBatch in = import_table_states(states, tt);
    const bool from_array = !in.packed;
    const auto [fw, enc] = output_kind(in, framework, from_array);
    PyPool* p = pool_arg(pool);
    const rl::ExpandOptions opt = expand_options(canonical, witness, validate, drop);
    const std::shared_ptr<const rl::StepCosts> priced = costs ? ref.step_costs() : nullptr;
    const u64 N = in.view.rows;
    const TaskIds ids(task_ids, in, tt);
    const u32 L = tt.label_width();
    const std::optional<u64> fixed_cap = opt_int_arg<u64>(capacity, "capacity", 0, rl::k_max_rows);
    const std::optional<u32> fixed_words = opt_int_arg<u32>(words, "words");
    const std::optional<u32> fixed_k = opt_int_arg<u32>(k, "k", 1);
    std::atomic<u32>& branching = ref.branching();
    u64 cap = fixed_cap ? *fixed_cap : std::min(N * branching.load(std::memory_order_relaxed) + 16, rl::k_max_rows);
    // the batch's width: its rows' widest instance's, whatever the input's width (its words past a row's instance
    // are padding)
    if (!fixed_words)
        tt.check_task_ids(ids.ptr, N);
    u32 W = fixed_words ? *fixed_words : tt.batch_words(ids.ptr, N);
    if (W == 0)
        W = 1;
    FlatResult f;
    for (int attempt = 0;; ++attempt)
    {
        f = allocate_flat(N, cap, W, tt.numeric_words(), L, goal,
                          derived ? std::optional<u32>(tt.derived_words()) : std::nullopt, hashes, noops, drop, costs);
        rl::Expansion x = f.view();
        tt.run(in.view, ids.ptr, x, opt, p, threads);
        f.total = x.total;
        f.generated = x.generated;
        f.words_needed = x.words_needed;
        const bool short_rows = x.generated > cap && !fixed_cap;
        const bool narrow = x.words_needed > W && !fixed_words;
        if ((!short_rows && !narrow) || attempt >= 3)
            break;
        cap = std::max(cap, std::min(x.generated, rl::k_max_rows));
        W = std::max(W, x.words_needed);
    }
    if (N > 0 && !fixed_cap)
    {
        // Sizing estimate for the next call: 1.25 x this batch's mean branching, rounded up, plus one. It grows at
        // once (a short estimate costs a rerun) and shrinks with hysteresis after batches of 16 or more states (an
        // oversized block costs cache: 5-10% of bulk_expand at 32 threads). It is stored only when it changes, so
        // steady calls from many threads do not write the shared line; a lost race only affects sizing.
        const u32 est = static_cast<u32>(std::min<u64>((f.generated * 5 + 4 * N - 1) / (4 * N) + 1, 1u << 20));
        const u32 cur = branching.load(std::memory_order_relaxed);
        if (est > cur || (N >= 16 && cur > est + 1))
            branching.store(est, std::memory_order_relaxed);
    }
    if (priced)
    {
        nb::gil_scoped_release release;
        f32* cost = f.at<f32>(f.off_cost);
        const rl::ActionLabels labels{f.at<i32>(f.off_parent), f.at<i32>(f.off_schema), f.at<i32>(f.off_binding),
                                      f.valid(), L};
        const auto evaluate = [&](ThreadPool* workers)
        { priced->actions(in.view, ids.ptr, labels, cost, rl::Invalid::Mark, workers); };
        // an expansion that overflowed while dropping no-ops has rows without a meaning, which have no costs
        if (drop && f.generated > f.capacity)
            std::fill_n(cost, f.valid(), std::numeric_limits<f32>::quiet_NaN());
        else if (p)
        {
            std::lock_guard lock(p->mutex);
            evaluate(p->pool.get());
        }
        else if (threads > 1)
        {
            ThreadPool tmp(threads);
            evaluate(&tmp);
        }
        else
            evaluate(nullptr);
    }
    PyExpansion e;
    e.flat = std::move(f);
    e.fw = fw;
    e.enc = enc;
    if (ids.ptr && tt.size() > 1)
        e.task_ids.assign(ids.ptr, ids.ptr + N);
    e.ref = std::move(ref);
    e.single = in.single;
    if (fixed_k)
        e.padded = make_padded(e.flat, *fixed_k, fw, enc);
    return nb::cast(std::move(e), nb::rv_policy::move);
}

/// A destination array as a typed pointer, checking dtype, rank and contiguity.
template<class T>
T* dest_ptr(const Dest& d, const char* name, rl::DType want, rl::DType also, usize ndim)
{
    if (d.dtype != want && d.dtype != also)
        throw nb::type_error((std::string("mymyr: '") + name + "' has the wrong dtype").c_str());
    if (d.shape.size() != ndim)
        throw nb::type_error((std::string("mymyr: '") + name + "' has the wrong number of dimensions").c_str());
    // An array without elements is contiguous whatever its strides (torch gives a (N, 0) tensor strides (1, 1)).
    const bool empty = std::find(d.shape.begin(), d.shape.end(), 0) != d.shape.end();
    i64 expect = 1;
    for (usize k = ndim; !empty && k-- > 0;)
    {
        if (d.shape[k] > 1 && d.strides[k] != expect)
            throw nb::type_error((std::string("mymyr: '") + name + "' must be C-contiguous").c_str());
        expect *= d.shape[k];
    }
    return static_cast<T*>(d.data);
}

ResultDict expand_into(SuiteArg table, StatesLike states, TaskIdsArg task_ids, ArrayArg succ, ArrayArg parent,
                       ArrayArg schema, ArrayArg binding, ArrayArg goal, ArrayArg derived, ArrayArg offsets, bool canonical, bool witness,
                       PoolArg pool, bool validate, StreamArg stream, ContextArg ctx, ArrayArg status, ArrayArg row_count,
                       ArrayArg succ_hash, ArrayArg noop, ArrayArg index, bool drop)
{
    if (device_hooks().expand_into && (is_cuda_array(states) || is_cuda_array(succ) || is_cuda_array(parent) ||
                                       is_cuda_array(schema) || is_cuda_array(binding) || is_cuda_array(goal) ||
                                       is_cuda_array(derived) || is_cuda_array(offsets) || is_cuda_array(status) ||
                                       is_cuda_array(succ_hash) || is_cuda_array(noop) || is_cuda_array(index)))
        return device_hooks().expand_into({table, states, task_ids, succ, parent, schema, binding, goal, derived, offsets,
                                           canonical, witness, validate, stream, ctx, status, row_count, succ_hash, noop, index, drop});
    if (!row_count.is_none())
        throw nb::type_error("mymyr: expand_into: row_count requires device states and status=");
    if (!status.is_none())
        throw nb::type_error("mymyr: expand_into: 'status' is a device array of an expansion on the device (CUDA "
                             "states and destinations)");
    ExpansionSource tt(table);
    StateBatch in = import_table_states(states, tt);
    const TaskIds ids(task_ids, in, tt);
    const u32 NN = tt.numeric_words();
    rl::Expansion x;
    x.numeric_words = NN;
    std::optional<u64> cap;
    auto take_cap = [&](i64 n) { cap = cap ? std::min<u64>(*cap, static_cast<u64>(n)) : static_cast<u64>(n); };
    std::vector<Dest> keep;
    if (!succ.is_none())
    {
        Dest d = import_dest(succ, "succ");
        if (d.shape.size() != 2)
            throw nb::type_error("mymyr: 'succ' must be [capacity, W] (64-bit) or [capacity, 2W] (32-bit)");
        const u32 isz = rl::dtype_bytes(d.dtype);
        if (isz == 8)
            x.succ = dest_ptr<u64>(d, "succ", rl::DType::U64, rl::DType::I64, 2), x.words = static_cast<u32>(d.shape[1]);
        else if (isz == 4)
        {
            x.succ = reinterpret_cast<u64*>(dest_ptr<u32>(d, "succ", rl::DType::U32, rl::DType::I32, 2));
            if (d.shape[1] % 2 != 0 || reinterpret_cast<std::uintptr_t>(d.data) % 8 != 0)
                throw nb::type_error("mymyr: 32-bit 'succ' needs an even number of columns and 8-byte alignment");
            x.words = static_cast<u32>(d.shape[1] / 2);
        }
        else
            throw nb::type_error("mymyr: 'succ' must hold 64-bit or 32-bit integers");
        if (x.words <= NN && NN)
            throw nb::value_error("mymyr: 'succ' of a numeric table needs W + NN columns (atom words, then numeric words)");
        x.words -= NN;
        take_cap(d.shape[0]);
        keep.push_back(std::move(d));
    }
    if (!parent.is_none())
    {
        Dest d = import_dest(parent, "parent");
        x.parent = dest_ptr<i32>(d, "parent", rl::DType::I32, rl::DType::I32, 1);
        take_cap(d.shape[0]);
        keep.push_back(std::move(d));
    }
    if (!schema.is_none())
    {
        Dest d = import_dest(schema, "schema");
        x.schema = dest_ptr<i32>(d, "schema", rl::DType::I32, rl::DType::I32, 1);
        take_cap(d.shape[0]);
        keep.push_back(std::move(d));
    }
    if (!binding.is_none())
    {
        Dest d = import_dest(binding, "binding");
        x.binding = dest_ptr<i32>(d, "binding", rl::DType::I32, rl::DType::I32, 2);
        x.label_width = static_cast<u32>(d.shape[1]);
        take_cap(d.shape[0]);
        keep.push_back(std::move(d));
    }
    if (!goal.is_none())
    {
        Dest d = import_dest(goal, "goal");
        x.goal = dest_ptr<u8>(d, "goal", rl::DType::Bool, rl::DType::U8, 1);
        take_cap(d.shape[0]);
        keep.push_back(std::move(d));
    }
    if (!derived.is_none())
    {
        Dest d = import_dest(derived, "derived");
        if (d.shape.size() != 2)
            throw nb::type_error("mymyr: 'derived' must be [capacity, D] (64-bit) or [capacity, 2D] (32-bit)");
        const u32 isz = rl::dtype_bytes(d.dtype);
        if (isz == 8)
            x.derived = dest_ptr<u64>(d, "derived", rl::DType::U64, rl::DType::I64, 2), x.derived_words = static_cast<u32>(d.shape[1]);
        else if (isz == 4)
        {
            x.derived = reinterpret_cast<u64*>(dest_ptr<u32>(d, "derived", rl::DType::U32, rl::DType::I32, 2));
            if (d.shape[1] % 2 != 0 || reinterpret_cast<std::uintptr_t>(d.data) % 8 != 0)
                throw nb::type_error("mymyr: 32-bit 'derived' needs an even number of columns and 8-byte alignment");
            x.derived_words = static_cast<u32>(d.shape[1] / 2);
        }
        else
            throw nb::type_error("mymyr: 'derived' must hold 64-bit or 32-bit integers");
        // an array without elements may carry no data pointer: the width is checked here, not by the expansion
        if (x.derived_words < tt.derived_words())
            throw nb::value_error(("mymyr: expand_into: 'derived' rows of " + std::to_string(x.derived_words) +
                                   " words; the table has instances of " + std::to_string(tt.derived_words()))
                                      .c_str());
        take_cap(d.shape[0]);
        keep.push_back(std::move(d));
    }
    if (!succ_hash.is_none())
    {
        Dest d = import_dest(succ_hash, "succ_hash");
        x.succ_hash = dest_ptr<u64>(d, "succ_hash", rl::DType::U64, rl::DType::I64, 1);
        take_cap(d.shape[0]);
        keep.push_back(std::move(d));
    }
    if (!noop.is_none())
    {
        Dest d = import_dest(noop, "noop");
        x.noop = dest_ptr<u8>(d, "noop", rl::DType::Bool, rl::DType::U8, 1);
        take_cap(d.shape[0]);
        keep.push_back(std::move(d));
    }
    if (!index.is_none())
    {
        Dest d = import_dest(index, "index");
        x.index = dest_ptr<i32>(d, "index", rl::DType::I32, rl::DType::I32, 1);
        take_cap(d.shape[0]);
        keep.push_back(std::move(d));
    }
    if (succ.is_none())
        x.words = std::max<u32>(tt.batch_words(ids.ptr, in.view.rows), 1);
    if (!offsets.is_none())
    {
        Dest d = import_dest(offsets, "offsets");
        x.offsets = dest_ptr<i32>(d, "offsets", rl::DType::I32, rl::DType::I32, 1);
        if (static_cast<u64>(d.shape[0]) < in.view.rows + 1)
            throw nb::value_error("mymyr: 'offsets' needs N + 1 entries");
        keep.push_back(std::move(d));
    }
    x.capacity = cap.value_or(0);
    tt.run(in.view, ids.ptr, x, expand_options(canonical, witness, validate, drop), pool_arg(pool), 1);
    nb::dict r;
    r["total"] = x.total;
    r["generated"] = x.generated;
    r["words_needed"] = x.words_needed;
    r["overflow"] = x.overflow();
    r["capacity"] = x.capacity;
    return r;
}

/// Whether an action-mask call runs on the device: some of its arrays are CUDA arrays (ValueError in a CPU build).
bool device_masks(std::initializer_list<nb::handle> arrays)
{
    for (nb::handle a : arrays)
        if (is_cuda_array(a))
        {
            if (!device_hooks().masks)
                throw nb::value_error("mymyr: this build has no CUDA backend; action masks take host rows");
            return true;
        }
    return false;
}

struct MaskSchema
{
    std::vector<i32> scalar;
    const i32* data;
    MaskSchema(nb::handle obj, u64 rows, rlimp::Imports& imports) : data(nullptr)
    {
        if (PyIndex_Check(obj.ptr()) && dl::dlpack_device(obj).device_type < 0)
        {
            scalar.assign(rows, int_arg<i32>(obj, "schema"));
            data = scalar.data();
        }
        else
            data = imports.get<const i32>(obj, "schema", {rlimp::i32t}, {static_cast<i64>(rows)}, false);
        if (obj.is_none())
            throw nb::type_error("mymyr: schema must be an int or an int32 array [N]");
    }
};

std::string words_repr(const PyExpansion& e)
{
    return "Expansion(states=" + std::to_string(e.flat.rows) + ", successors=" + std::to_string(e.flat.total) +
           ", words=" + std::to_string(e.flat.words) + (e.flat.generated > e.flat.capacity || e.flat.words_needed > e.flat.words ? ", overflow" : "") +
           ", framework=" + framework_name(e.fw) + ")";
}

// ------------------------------------------------------------------------------------------------ TaskTable, TaskSuite

/// A hash of the instances' assigned slot counts (the metadata snapshots are rebuilt when lazy slots grew).
u64 slots_key(const rl::TaskSuite& s)
{
    u64 h = 1469598103934665603ull;
    for (u32 g = 0; g < s.size(); ++g)
    {
        const auto& a = s.task(g)->atoms();
        h = (h ^ ((static_cast<u64>(a.fluent_slots()) << 32) | a.derived_slots())) * 1099511628211ull;
    }
    return h;
}

std::shared_ptr<const rl::ArrayBundle> table_metadata(PyTable& t)
{
    std::lock_guard lock(t.meta_mutex);
    const u64 key = slots_key(*t.suite);
    if (!t.meta || t.meta_key != key)
    {
        t.meta = std::make_shared<const rl::ArrayBundle>(rl::table_atom_metadata(*t.table));
        t.meta_key = key;
    }
    return t.meta;
}

std::shared_ptr<const rl::ArrayBundle> suite_metadata(PySuite& t)
{
    std::lock_guard lock(t.meta_mutex);
    const u64 key = slots_key(*t.suite);
    if (!t.meta || t.meta_key != key)
    {
        t.meta = std::make_shared<const rl::ArrayBundle>(rl::suite_atom_metadata(*t.suite));
        t.meta_key = key;
    }
    return t.meta;
}

/// An [I, W] u64 word array of the instances' goal masks (a fresh block; `pos`: the positive literals).
nb::object goal_rows(const rl::TaskSuite& s, bool pos, Framework fw)
{
    check_goal_masks(s);
    const u64 I = s.size(), W = s.words();
    auto block = Block::make(std::max<u64>(I * W, 1) * sizeof(u64));
    auto* w = reinterpret_cast<u64*>(block->data());
    for (u64 g = 0; g < I; ++g)
    {
        const std::vector<u64>& r = pos ? s.instance(static_cast<u32>(g)).goal_pos : s.instance(static_cast<u32>(g)).goal_neg;
        std::fill_n(w + g * W, W, u64{0});
        std::copy_n(r.data(), std::min<u64>(r.size(), W), w + g * W);
    }
    ArraySpec a{block, w, rl::DType::U64, {static_cast<i64>(I), static_cast<i64>(W)}, {}, true, true};
    return export_array(std::move(a), fw, default_words(fw));
}

/// The initial states of the instances as rows [I, W + NN] (a fresh block; TaskSuite::initial_row).
nb::object initial_rows(const rl::TaskSuite& s, Framework fw)
{
    const u32 I = s.size(), W = s.words(), RW = W + s.numeric_words();
    auto block = Block::make(std::max<u64>(u64{I} * RW, 1) * sizeof(u64));
    auto* w = reinterpret_cast<u64*>(block->data());
    for (u32 g = 0; g < I; ++g)
        s.initial_row(g, w + u64{g} * RW, W, s.numeric_words());
    ArraySpec a{block, w, rl::DType::U64, {static_cast<i64>(I), static_cast<i64>(RW)}, {}, true, true};
    return export_array(std::move(a), fw, default_words(fw));
}

nb::typed<nb::tuple, ann::Any, ann::Any> goal_masks_of(const rl::TaskSuite& s, nb::handle framework)
{
    const Framework fw = parse_framework(framework, nb::none());
    return nb::typed<nb::tuple, ann::Any, ann::Any>(nb::make_tuple(goal_rows(s, true, fw), goal_rows(s, false, fw)));
}

/// A new mymyr.rl.TaskTable over `table` (its instances' cores and Task objects in table order).
nb::object new_table(rl::TaskTablePtr table, std::vector<CorePtr> cores, std::vector<nb::object> tasks)
{
    nb::object o = nb::inst_alloc(nb::type<PyTable>());
    auto* p = new (nb::inst_ptr<PyTable>(o)) PyTable();
    p->suite = rl::TaskSuite::of(table);
    p->table = std::move(table);
    p->cores = std::move(cores);
    p->tasks = std::move(tasks);
    nb::inst_mark_ready(o);
    return o;
}

/// The cores, Task objects and C++ tasks of a sequence of Tasks / TaskHandles (`what` names the caller in messages).
struct TaskList
{
    std::vector<CorePtr> cores;
    std::vector<nb::object> objs;
    std::vector<TaskPtr> tasks;

    TaskList(nb::handle seq, const char* what)
    {
        for (nb::handle h : seq)
        {
            if (!nb::isinstance<PyTask>(h) && !nb::isinstance<PyHandle>(h))
                throw nb::type_error((std::string("mymyr: ") + what + ": expected Tasks or TaskHandles").c_str());
            CorePtr c = nb::isinstance<PyTask>(h) ? nb::inst_ptr<PyTask>(h)->core : nb::inst_ptr<PyHandle>(h)->core;
            tasks.push_back(c->task);
            cores.push_back(std::move(c));
            objs.push_back(nb::borrow(h));
        }
    }
};

#if defined(MYMYR_HAS_FRONTEND)
/// Whether a PDDL file defines a domain: its first form, after comments and whitespace, is (define (domain ...).
bool is_domain_file(const std::filesystem::path& path)
{
    std::ifstream in(path, std::ios::binary);
    std::string tokens;  // the first characters outside comments, lowercase, without whitespace
    for (char c; tokens.size() < 14 && in.get(c);)
    {
        if (c == ';')
        {
            while (in.get(c) && c != '\n')
                ;
            continue;
        }
        if (!std::isspace(static_cast<unsigned char>(c)))
            tokens += static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    return tokens.starts_with("(define(domain");
}

/// The problem files of TaskTable.from_pddl: a list in its order; a directory's regular *.pddl files, sorted by path;
/// the sorted matches of a glob pattern (any of *?[ in it; ** spans directories); or one file. Domain files in a
/// directory or among a pattern's matches are skipped.
std::vector<std::filesystem::path> problem_files(const std::variant<std::filesystem::path, std::vector<std::filesystem::path>>& problems)
{
    namespace fs = std::filesystem;
    const auto is_domain = [](const fs::path& p) { return is_domain_file(p); };
    std::vector<fs::path> files;
    if (const auto* list = std::get_if<std::vector<fs::path>>(&problems))
        files = *list;
    else
    {
        const fs::path& p = std::get<fs::path>(problems);
        const std::string text = p.string();
        if (fs::is_directory(p))
        {
            for (const auto& entry : fs::directory_iterator(p))
                if (entry.is_regular_file() && entry.path().extension() == ".pddl" && !is_domain(entry.path()))
                    files.push_back(entry.path());
            std::ranges::sort(files);
            if (files.empty())
                throw nb::value_error(("mymyr: TaskTable.from_pddl: no problem files (*.pddl) in '" + text + "'").c_str());
        }
        else if (text.find_first_of("*?[") != std::string::npos)
        {
            for (nb::handle h : nb::module_::import_("glob").attr("glob")(text, "recursive"_a = true))
            {
                fs::path f = nb::cast<fs::path>(h);
                if (fs::is_regular_file(f) && !is_domain(f))
                    files.push_back(std::move(f));
            }
            std::ranges::sort(files);
            if (files.empty())
                throw nb::value_error(("mymyr: TaskTable.from_pddl: no problem files match '" + text + "'").c_str());
        }
        else
            files.push_back(p);
    }
    return files;
}

/// TaskTable.from_pddl: parses the domain once and instantiates and compiles the problems on `threads` threads
/// (0: one per hardware thread).
nb::object table_from_pddl(nb::handle domain, const std::variant<std::filesystem::path, std::vector<std::filesystem::path>>& problems,
                           const TaskOptions& options, u32 threads, bool collapse_unused_parameters)
{
    PyDomain dom;
    const bool callers = nb::isinstance<PyDomain>(domain);
    if (callers)
        dom = *nb::inst_ptr<PyDomain>(domain);
    else
    {
        const auto path = nb::cast<std::filesystem::path>(domain);
        nb::gil_scoped_release release;
        dom = load_domain(path);
    }
    const std::vector<std::filesystem::path> files = problem_files(problems);
    const usize n = files.size();
    std::vector<std::shared_ptr<const formalism::TaskData>> data(n);
    std::vector<std::shared_ptr<const TaskSource>> sources(n);
    std::vector<TaskPtr> tasks(n);
    {
        nb::gil_scoped_release release;
        std::vector<std::exception_ptr> errors(n);
        std::atomic<usize> next{0};
        const u32 T = resolve_threads(threads);
        ThreadPool pool(static_cast<u32>(std::min<usize>(T, n)));
        pool.run([&](u32) {
            for (usize i; (i = next.fetch_add(1, std::memory_order_relaxed)) < n;)
            {
                try
                {
                    auto source = std::make_shared<TaskSource>();
                    source->kind = TaskSource::Kind::Pddl;
                    source->domain = dom.text ? *dom.text : std::string();
                    source->domain_path = dom.path;
                    if (callers)
                        source->parsed = dom.d;
                    source->problem = read_problem(files[i]);
                    source->problem_path = files[i].string();
                    data[i] = dom.d->instantiate_file(files[i], {.collapse_unused_parameters = collapse_unused_parameters});
                    tasks[i] = Task::create(formalism::TaskData(*data[i]), options);
                    sources[i] = std::move(source);
                }
                catch (...)
                {
                    errors[i] = std::current_exception();
                }
            }
        });
        for (const std::exception_ptr& e : errors)
            if (e)
                std::rethrow_exception(e);
        // one numeric storage per table: under numeric_storage 'auto', instances that came out i32 are rebuilt as
        // f64 when another one needs f64
        if (options.numeric_storage == TaskOptions::NumericStorageMode::Auto)
        {
            const auto f64 = [](const TaskPtr& t) { return t->numeric_slots() > 0 && t->numeric_storage() == NumericStorage::F64; };
            const auto i32 = [](const TaskPtr& t) { return t->numeric_slots() > 0 && t->numeric_storage() == NumericStorage::I32; };
            if (std::any_of(tasks.begin(), tasks.end(), f64) && std::any_of(tasks.begin(), tasks.end(), i32))
            {
                TaskOptions wide = options;
                wide.numeric_storage = TaskOptions::NumericStorageMode::F64;
                for (usize i = 0; i < n; ++i)
                    if (i32(tasks[i]))
                        tasks[i] = Task::create(formalism::TaskData(*data[i]), wide);
            }
        }
    }
    std::vector<CorePtr> cores;
    std::vector<nb::object> objs;
    for (usize i = 0; i < n; ++i)
    {
        cores.push_back(std::make_shared<PyTaskCore>(tasks[i], std::move(data[i]), std::move(sources[i])));
        objs.push_back(nb::cast(PyTask{cores.back()}));
    }
    rl::TaskTablePtr table;
    {
        nb::gil_scoped_release release;
        table = rl::TaskTable::create(std::move(tasks));
    }
    return new_table(std::move(table), std::move(cores), std::move(objs));
}
#endif

/// A TaskSuite's pickled state: its tasks in global order (unpickled as TaskSuite.group of them).
using SuiteState = nb::typed<nb::tuple, nb::typed<nb::list, PyTask>>;

/// Builds a suite of these tasks into `self` (uninitialized): TaskSuite.group, unpickling.
void init_grouped(PySuite* self, nb::handle tasks)
{
    TaskList l(tasks, "TaskSuite.group");
    rl::TaskSuitePtr s;
    {
        nb::gil_scoped_release release;
        s = rl::TaskSuite::group(l.tasks);
    }
    std::vector<nb::object> tables;
    for (u32 d = 0; d < s->num_domains(); ++d)
    {
        // domain d's table holds its instances in global order
        std::vector<CorePtr> cores;
        std::vector<nb::object> objs;
        for (u32 k = 0; k < s->table(d)->size(); ++k)
        {
            const u32 g = s->global_id(d, k);
            cores.push_back(l.cores[g]);
            objs.push_back(l.objs[g]);
        }
        tables.push_back(new_table(s->table(d), std::move(cores), std::move(objs)));
    }
    auto* p = new (self) PySuite();
    p->suite = std::move(s);
    p->tables = std::move(tables);
}

/// One list entry per instance (global order).
template<class F>
std::vector<u32> per_instance(const rl::TaskSuite& s, F&& f)
{
    std::vector<u32> v(s.size());
    for (u32 g = 0; g < s.size(); ++g)
        v[g] = f(g);
    return v;
}

const char* kind_name(i32 k) { return k == rl::k_pred_static ? "static" : k == rl::k_pred_fluent ? "fluent" : "derived"; }

nb::object table_reduce(nb::handle self)
{
    const PyTable& t = *nb::inst_ptr<PyTable>(self);
    nb::list tasks;
    for (const nb::object& o : t.tasks)
        tasks.append(task_object(o));
    return nb::make_tuple(self.type(), nb::make_tuple(tasks));
}

/// The Task of global instance i (Python index rules).
Arg<PyTask> suite_task(const SuiteRef& r, i64 i)
{
    const i64 n = r.suite->size();
    if (i < 0)
        i += n;
    if (i < 0 || i >= n)
        throw nb::index_error("mymyr: instance index out of range");
    return task_object(r.owner(static_cast<u32>(i)).obj);
}

// ------------------------------------------------------------------------------------------------ CpuEnvPool

/// A 1-d host integer array (32- or 64-bit, read in place when contiguous) or a sequence of ints (copied as int64).
struct HostInts
{
    const void* data = nullptr;
    u64 n = 0;
    u8 bits = 64;
    bool is_signed = true;
    std::shared_ptr<void> keep;

    [[nodiscard]] i64 at(u64 i) const noexcept
    {
        if (bits == 32)
            return is_signed ? i64{static_cast<const i32*>(data)[i]} : i64{static_cast<const u32*>(data)[i]};
        const u64 u = static_cast<const u64*>(data)[i];
        return is_signed ? static_cast<i64>(u) : (u > static_cast<u64>(std::numeric_limits<i64>::max()) ? -1 : static_cast<i64>(u));
    }
};

HostInts host_ints(nb::handle obj, const char* name)
{
    const std::string q = std::string("mymyr: '") + name + "'";
    HostInts h;
    const dl::Device dev = dl::dlpack_device(obj);
    if (dev.device_type < 0)
    {
        if (!nb::isinstance<nb::sequence>(obj) || nb::isinstance<nb::str>(obj))
            throw nb::type_error((q + " must be an integer array [n] or a sequence of ints").c_str());
        const nb::sequence seq = nb::borrow<nb::sequence>(obj);
        auto v = std::make_shared<std::vector<i64>>(nb::len(seq));
        for (usize i = 0; i < v->size(); ++i)
            (*v)[i] = int_arg<i64>(seq[i], name);
        h.data = v->data();
        h.n = v->size();
        h.keep = std::move(v);
        return h;
    }
    if (!dl::host_accessible(dev.device_type))
        throw nb::type_error((q + " must be a host array (the pool runs on the CPU)").c_str());
    dl::Imported im = dl::import_dlpack(obj, dl::k_stream_default);
    const bool is_int = (im.dtype.code == dl::k_int || im.dtype.code == dl::k_uint) && im.dtype.lanes == 1;
    if (!is_int || (im.dtype.bits != 32 && im.dtype.bits != 64))
        throw nb::type_error((q + " must hold 32- or 64-bit integers").c_str());
    if (im.shape.size() != 1)
        throw nb::value_error((q + " must be one-dimensional").c_str());
    h.n = static_cast<u64>(im.shape[0]);
    h.bits = im.dtype.bits;
    h.is_signed = im.dtype.code == dl::k_int;
    if (h.n > 1 && im.strides[0] != 1)
        throw nb::type_error((q + " must be contiguous").c_str());
    h.data = im.data;
    h.keep = std::move(im.keep);
    return h;
}

/// The host arrays of a pool call.
struct PoolArgs
{
    std::vector<u32> env_copy;
    std::vector<i32> id_copy, next_copy;
    std::vector<i64> act64;
    std::shared_ptr<void> id_keep, next_keep;
    HostInts env, act;
    nb::object schema_keep, binding_keep;  // the label arrays
    u64 n = 0;

    /// env_ids [n] (None: every env, n = num_envs, a null pointer).
    const u32* env_ids(nb::handle obj, u32 num_envs)
    {
        if (obj.is_none())
        {
            n = num_envs;
            return nullptr;
        }
        env = host_ints(obj, "env_ids");
        n = env.n;
        if (env.bits == 32)
            return static_cast<const u32*>(env.data);  // negative int32 ids become large: the pool rejects them
        env_copy.resize(n);
        for (u64 i = 0; i < n; ++i)
        {
            const i64 v = env.at(i);
            if (v < 0 || v >= static_cast<i64>(num_envs))
                throw nb::value_error(("mymyr: env id " + std::to_string(v) + " is outside the pool's " +
                                       std::to_string(num_envs) + " envs")
                                          .c_str());
            env_copy[i] = static_cast<u32>(v);
        }
        return env_copy.data();
    }

    /// actions [n] int64 or int32 (None: the random policy).
    rl::Actions actions(nb::handle obj)
    {
        if (obj.is_none())
            return {};
        act = host_ints(obj, "actions");
        if (act.n != n)
            throw nb::value_error(("mymyr: 'actions' has " + std::to_string(act.n) + " entries; the call steps " +
                                   std::to_string(n) + " envs")
                                      .c_str());
        if (act.is_signed && act.bits == 64)
            return {static_cast<const i64*>(act.data), nullptr};
        if (act.is_signed && act.bits == 32)
            return {nullptr, static_cast<const i32*>(act.data)};
        act64.resize(n);
        for (u64 i = 0; i < n; ++i)
            act64[i] = act.at(i);
        return {act64.data(), nullptr};
    }
};

/// The results of a pool call: the arrays of an rl::PoolBatch, exported on access (zero-copy, read-only views).
struct PyPoolBatch
{
    std::shared_ptr<const rl::PoolBatch> b;
    Framework fw = Framework::Numpy;

    template<class T>
    nb::object array(const rl::PoolArray<T>& v, rl::DType dt, std::vector<i64> shape, bool words = false) const
    {
        alignas(64) static const u64 empty[8] = {};
        ArraySpec s;
        const void* data = v.empty() ? static_cast<const void*>(empty) : static_cast<const void*>(v.data());
        s.owner = std::shared_ptr<const void>(b, data);
        s.data = data;
        s.dtype = dt;
        s.shape = std::move(shape);
        s.readonly = true;
        s.words = words;
        return export_array(std::move(s), fw, default_words(fw));
    }
    [[nodiscard]] i64 rows() const noexcept { return static_cast<i64>(b->rows); }
    /// Whether the batch holds step results (a reset's does not).
    [[nodiscard]] bool stepped() const noexcept { return b->step; }
};

/// The pool a batch hands its arrays back to when Python drops it (null once the pool is gone).
struct PoolRecycler
{
    std::mutex mu;
    rl::CpuEnvPool* pool = nullptr;
};

/// The actions of CpuEnvPool.send and step: successor indices or a label (schema, binding).
using PoolActionsArg = Arg<std::variant<ann::ArrayLike, nb::typed<nb::sequence, int>,
                                        nb::typed<nb::tuple, ann::ArrayLike, ann::ArrayLike>>>;

/// A distribution of the instances as a read-only NumPy uint32 array over the shared table.
ArrayOut table_array(std::shared_ptr<const std::vector<u32>> table)
{
    ArraySpec s;
    s.data = table->data();
    s.shape = {static_cast<i64>(table->size())};
    s.dtype = rl::DType::U32;
    s.readonly = true;
    s.owner = std::move(table);
    return ArrayOut(export_array(std::move(s), Framework::Numpy, default_words(Framework::Numpy)));
}

/// The pool's instance sampling from a `sampler` argument ("auto" / "uniform": uniform, None: none, or an
/// mymyr.rl.InstanceSampler), and the InstanceSampler object (None without sampling or over one instance).
std::pair<std::vector<u32>, nb::object> pool_sampling(nb::handle sampler, u32 instances, bool starts)
{
    nb::object s =
        nb::module_::import_("mymyr.rl._sampling").attr("_instance_sampler")(sampler, instances, true, starts);
    return {thresholds_of(s), std::move(s)};
}

/// A function of mymyr.rl._state: the snapshots and state dicts of the environments in Python.
nb::object state_helper(const char* name) { return nb::module_::import_("mymyr.rl._state").attr(name); }

class PyCpuPool
{
public:
    PyCpuPool(SuiteRef ref, const rl::EnvConfig& cfg, u32 num_envs, const rl::PoolOptions& opt, Framework fw,
              nb::object sampler)
        : m_ref(std::move(ref)), m_fw(fw), m_sampler(std::move(sampler)), m_recycler(std::make_shared<PoolRecycler>())
    {
        nb::gil_scoped_release release;
        m_pool = std::make_unique<rl::CpuEnvPool>(m_ref.suite, cfg, num_envs, opt);
        m_sampler_of = m_pool->instance_thresholds();
        m_recycler->pool = m_pool.get();
    }
    ~PyCpuPool()
    {
        nb::gil_scoped_release release;  // the workers finish their steps
        {
            std::lock_guard lock(m_recycler->mu);
            m_recycler->pool = nullptr;
        }
        m_pool.reset();
    }
    PyCpuPool(const PyCpuPool&) = delete;
    PyCpuPool& operator=(const PyCpuPool&) = delete;

    [[nodiscard]] const rl::CpuEnvPool& pool() const noexcept { return *m_pool; }
    void clear_visited(nb::handle env_ids)
    {
        PoolArgs a;
        const u32* envs = a.env_ids(env_ids, m_pool->num_envs());
        nb::gil_scoped_release release;
        m_pool->clear_visited(envs, a.n);
    }
    /// The ids of the envs' random streams [num_envs], first_env + e, in the pool's framework: int64, and uint32 for
    /// JAX, which has no int64 arrays by default.
    [[nodiscard]] nb::object env_ids() const
    {
        const u32 n = m_pool->num_envs();
        const auto exported = [&]<class T>(rl::DType dtype)
        {
            auto ids = std::make_shared<std::vector<T>>(n);
            for (u32 e = 0; e < n; ++e)
                (*ids)[e] = static_cast<T>(m_pool->stream_of(e));
            ArraySpec s;
            s.data = ids->data();
            s.shape = {static_cast<i64>(n)};
            s.dtype = dtype;
            s.readonly = true;
            s.owner = std::move(ids);
            return export_array(std::move(s), m_fw, default_words(m_fw));
        };
        return m_fw == Framework::Jax ? exported.operator()<u32>(rl::DType::U32)
                                      : exported.operator()<i64>(rl::DType::I64);
    }
    /// A copy of the envs' overflow status [num_envs] in the pool's framework.
    [[nodiscard]] nb::object visited_status() const
    {
        auto status = std::make_shared<const std::vector<i32>>(m_pool->visited_status());
        ArraySpec s;
        s.data = status->data();
        s.shape = {static_cast<i64>(status->size())};
        s.dtype = rl::DType::I32;
        s.readonly = true;
        s.owner = std::move(status);
        return export_array(std::move(s), m_fw, default_words(m_fw));
    }
    [[nodiscard]] const SuiteRef& ref() const noexcept { return m_ref; }
    [[nodiscard]] Framework framework() const noexcept { return m_fw; }
    /// The InstanceSampler of the pool's distribution (None without sampling), made anew after a change of the weights.
    [[nodiscard]] nb::object sampler()
    {
        const std::shared_ptr<const std::vector<u32>> table = m_pool->instance_thresholds();
        {
            nb::ft_lock_guard lock(m_sampler_mutex);
            if (table == m_sampler_of)
                return m_sampler;
        }
        nb::object made = nb::module_::import_("mymyr.rl._sampling").attr("InstanceSampler").attr("_of")(
            table_array(table));
        nb::ft_lock_guard lock(m_sampler_mutex);
        if (table != m_sampler_of)
        {
            std::swap(m_sampler, made);  // the object before is released after the lock
            m_sampler_of = table;
        }
        return m_sampler;
    }

    /// The entries of the bank of starts (0: none), and what resets and autoresets name and draw.
    [[nodiscard]] u32 num_starts() const { return m_pool->config().starts; }
    [[nodiscard]] u32 num_choices() const { return num_starts() ? num_starts() : m_ref.suite->size(); }

    void set_instance_weights(nb::handle weights)
    {
        const auto w = nb::cast<nb::ndarray<nb::ro, nb::c_contig, nb::device::cpu>>(
            nb::module_::import_("mymyr.rl._sampling")
                .attr("_host_weights")("CpuEnvPool.set_instance_weights", weights, num_choices(), num_starts() != 0));
        const bool f64 = w.dtype() == nb::dtype<double>();
        nb::gil_scoped_release release;
        m_pool->set_instance_weights(w.data(), f64);
    }

    /// Replaces entries of the bank of starts with those of `starts` (a mymyr.rl.Starts) where mask (None: all).
    void set_starts(nb::handle starts, nb::handle mask)
    {
        if (!num_starts())
            throw nb::value_error("mymyr: CpuEnvPool.set_starts needs a pool with a bank of starts (starts=)");
        rlimp::Imports in(-1, dl::k_stream_default, false);
        StartCopies copies;
        const rl::StartsView v = starts_of(in, copies, starts);
        const u8* m =
            in.get<const u8>(mask, "mask", {rlimp::boolt, rlimp::u8t}, {static_cast<i64>(num_starts())}, false);
        nb::gil_scoped_release release;
        m_pool->set_starts(v, m);
    }

    /// The bank's entries as new NumPy arrays by column name (the state_dict()'s bank_* columns).
    nb::dict save_starts() const
    {
        const std::shared_ptr<const rl::StartBank> bank = m_pool->bank();
        nb::dict out;
        if (!bank)
            return out;
        const i64 B = bank->size(), W = bank->words, RW = W + bank->numeric_words;
        const auto column = [&]<class T>(const char* name, T*& data, rl::DType dtype, std::vector<i64> shape)
        {
            u64 entries = 1;
            for (const i64 extent : shape)
                entries *= static_cast<u64>(extent);
            auto block = Block::make(std::max<u64>(entries, 1) * sizeof(T));
            data = reinterpret_cast<T*>(block->data());
            out[name] = export_array({block, data, dtype, std::move(shape), {}, false, false}, Framework::Numpy,
                                     default_words(Framework::Numpy));
        };
        rl::StartsOut s;
        s.rows = static_cast<u64>(B);
        s.words = bank->words;
        column("bank_states", s.states, rl::DType::U64, {B, RW});
        column("bank_task_ids", s.task_ids, rl::DType::I32, {B});
        column("bank_goal_pos", s.goal_pos, rl::DType::U64, {B, W});
        column("bank_goal_neg", s.goal_neg, rl::DType::U64, {B, W});
        column("bank_length", s.length, rl::DType::I32, {B});
        rl::HostEnv::copy_starts(bank->view(), s);
        return out;
    }

    /// CpuEnvPool._set_env_ids: rl::CpuEnvPool::set_env_ids.
    void set_env_ids(nb::handle env_ids, std::span<const u32> ids)
    {
        PoolArgs a;
        const u32* envs = a.env_ids(env_ids, m_pool->num_envs());
        if (ids.size() != a.n)
            throw nb::value_error("mymyr: 'ids' needs one id per env of the call");
        nb::gil_scoped_release release;
        m_pool->set_env_ids(envs, a.n, ids.data());
    }

    /// CpuEnvPool._seed_envs: rl::CpuEnvPool::set_env_seeds.
    void seed_envs(nb::handle env_ids, std::span<const u64> seeds, bool restart)
    {
        PoolArgs a;
        const u32* envs = a.env_ids(env_ids, m_pool->num_envs());
        if (seeds.size() != a.n)
            throw nb::value_error("mymyr: 'seeds' needs one seed per env of the call");
        nb::gil_scoped_release release;
        m_pool->set_env_seeds(envs, a.n, seeds.data(), restart);
    }

    PyPoolBatch reset(nb::handle env_ids, nb::handle task_ids, nb::handle goal_pos, nb::handle goal_neg,
                      nb::handle start_ids)
    {
        PoolArgs a;
        const u32* envs = a.env_ids(env_ids, m_pool->num_envs());
        const i32* ids = choices_of(a, a.id_copy, a.id_keep, task_ids, start_ids, "task_ids", "start_ids");
        rlimp::Imports in(-1, dl::k_stream_default, false);
        std::vector<i64> lead_p, lead_n;
        u32 wp = 0, wn = 0;
        const u64* gp = in.words_nd(goal_pos, "goal_pos", {static_cast<i64>(a.n)}, false, lead_p, wp);
        const u64* gn = in.words_nd(goal_neg, "goal_neg", {static_cast<i64>(a.n)}, false, lead_n, wn);
        if (gp && gn && wp != wn)
            throw nb::value_error("mymyr: 'goal_pos' and 'goal_neg' have different widths");
        rl::PoolBatch b;
        {
            nb::gil_scoped_release release;
            b = m_pool->reset(envs, a.n, ids, gp, gn, wp);
        }
        return wrap(std::move(b));
    }

    /// The state of every env as new NumPy arrays by column name (mymyr.rl.EnvSnapshot.arrays).
    nb::dict save() const
    {
        const rl::CpuEnvPool& p = *m_pool;
        const rl::TaskSuite& suite = *m_ref.suite;
        const i64 N = p.num_envs(), W = suite.words(), RW = W + suite.numeric_words(), H = p.visited_capacity();
        nb::dict out;
        const auto column = [&]<class T>(const char* name, T*& data, rl::DType dtype, std::vector<i64> shape)
        {
            u64 entries = 1;
            for (const i64 extent : shape)
                entries *= static_cast<u64>(extent);
            auto block = Block::make(std::max<u64>(entries, 1) * sizeof(T));
            data = reinterpret_cast<T*>(block->data());
            out[name] = export_array({block, data, dtype, std::move(shape), {}, false, false}, Framework::Numpy,
                                     default_words(Framework::Numpy));
        };
        rl::PoolState s;
        s.rows = static_cast<u64>(N);
        column("states", s.states, rl::DType::U64, {N, RW});
        column("task_ids", s.task_ids, rl::DType::I32, {N});
        column("steps", s.steps, rl::DType::I32, {N});
        column("draws", s.draws, rl::DType::U64, {N});
        column("reset_counts", s.reset_counts, rl::DType::U32, {N});
        if (p.goals())
        {
            column("goal_pos", s.goal_pos, rl::DType::U64, {N, W});
            column("goal_neg", s.goal_neg, rl::DType::U64, {N, W});
        }
        if (H)
        {
            column("visited", s.visited, rl::DType::U64, {N, H});
            column("visited_count", s.visited_count, rl::DType::I32, {N});
            column("visited_status", s.visited_status, rl::DType::I32, {N});
        }
        column("episode_return", s.episode_return, rl::DType::F32, {N});
        if (p.config().costs)
            column("episode_cost", s.episode_cost, rl::DType::F32, {N});
        column("episode_over", s.episode_over, rl::DType::Bool, {N});
        if (num_starts())
        {
            column("start_ids", s.start_ids, rl::DType::I32, {N});
            column("start_length", s.start_length, rl::DType::I32, {N});
        }
        column("count", s.count, rl::DType::I32, {N});
        column("at_goal", s.at_goal, rl::DType::Bool, {N});
        {
            nb::gil_scoped_release release;
            p.save(s);
        }
        return out;
    }

    /// The columns of save() (count and at_goal may be absent).
    rl::PoolState state_of(rlimp::Imports& in, const nb::dict& columns) const
    {
        using namespace rlimp;
        const rl::CpuEnvPool& p = *m_pool;
        const rl::TaskSuite& suite = *m_ref.suite;
        const i64 W = suite.words(), H = p.visited_capacity();
        rl::PoolState s;
        i64 rows = -1;
        const auto column = [&]<class T>(const char* name, T*& data, std::initializer_list<DType> dtypes, i64 width,
                                         bool optional = false)
        {
            if (!columns.contains(name))
            {
                if (optional)
                    return;
                throw std::invalid_argument(std::string("mymyr: the state has no array '") + name + "'");
            }
            const nb::object array = columns[name];
            std::vector<i64> ext;
            data = width < 0 ? in.get<T>(array, name, dtypes, {rows}, false, &ext)
                             : in.get<T>(array, name, dtypes, {rows, width}, false, &ext);
            rows = ext.empty() ? rows : ext[0];
        };
        column("states", s.states, {u64t, i64t}, W + suite.numeric_words());
        column("task_ids", s.task_ids, {i32t}, -1);
        column("steps", s.steps, {i32t}, -1);
        column("draws", s.draws, {u64t, i64t}, -1);
        column("reset_counts", s.reset_counts, {u32t, i32t}, -1);
        if (p.goals())
        {
            column("goal_pos", s.goal_pos, {u64t, i64t}, W);
            column("goal_neg", s.goal_neg, {u64t, i64t}, W);
        }
        if (H)
        {
            column("visited", s.visited, {u64t, i64t}, H);
            column("visited_count", s.visited_count, {i32t}, -1);
            column("visited_status", s.visited_status, {i32t}, -1);
        }
        column("episode_return", s.episode_return, {f32t}, -1);
        if (p.config().costs)
            column("episode_cost", s.episode_cost, {f32t}, -1);
        column("episode_over", s.episode_over, {boolt}, -1);
        if (num_starts())
        {
            column("start_ids", s.start_ids, {i32t}, -1);
            column("start_length", s.start_length, {i32t}, -1);
        }
        column("count", s.count, {i32t}, -1, true);
        column("at_goal", s.at_goal, {boolt}, -1, true);
        s.rows = static_cast<u64>(std::max<i64>(rows, 0));
        return s;
    }

    PyPoolBatch restore(const nb::dict& columns, nb::handle env_ids, nb::handle index, bool rng)
    {
        rlimp::Imports in(-1, dl::k_stream_default, false);
        const rl::PoolState s = state_of(in, columns);
        PoolArgs a;
        const u32* envs = a.env_ids(env_ids, m_pool->num_envs());
        const i64* rows = in.get<const i64>(index, "index", {rlimp::i64t}, {static_cast<i64>(a.n)}, false);
        rl::PoolBatch b;
        {
            nb::gil_scoped_release release;
            b = m_pool->restore(s, envs, a.n, rows, rng);
        }
        return wrap(std::move(b));
    }

    PyPoolBatch load(const nb::dict& columns, u64 seed, nb::handle thresholds)
    {
        rlimp::Imports in(-1, dl::k_stream_default, false);
        const rl::PoolState s = state_of(in, columns);
        std::optional<rl::StartsView> starts;
        StartCopies copies;
        if (num_starts())
        {
            for (const char* name : {"bank_states", "bank_task_ids", "bank_goal_pos", "bank_goal_neg", "bank_length"})
                if (!columns.contains(name))
                    throw std::invalid_argument(std::string("mymyr: the state has no array '") + name + "'");
            starts = starts_of(in, copies, columns["bank_states"], columns["bank_task_ids"], columns["bank_goal_pos"],
                               columns["bank_goal_neg"], columns["bank_length"], nb::none());
        }
        const u32 instances = num_choices();
        const u32* table = in.get<const u32>(thresholds, "instance_thresholds", {rlimp::u32t, rlimp::i32t},
                                             {i64{instances}}, false);
        rl::PoolBatch b;
        {
            nb::gil_scoped_release release;
            b = m_pool->load(s, seed, table ? std::span<const u32>(table, instances) : std::span<const u32>(),
                             starts ? &*starts : nullptr);
        }
        return wrap(std::move(b));
    }

    /// The distribution of the instances, null without sampling.
    [[nodiscard]] nb::object thresholds() const
    {
        std::shared_ptr<const std::vector<u32>> table = m_pool->instance_thresholds();
        return table ? nb::object(table_array(std::move(table))) : nb::none();
    }

    u64 send(nb::handle env_ids, nb::handle actions, nb::handle next_task_ids, nb::handle next_start_ids)
    {
        PoolArgs a;
        const u32* envs = a.env_ids(env_ids, m_pool->num_envs());
        const std::variant<rl::Actions, rl::Labels> act = actions_of(a, actions);
        const i32* next = choices_of(a, a.next_copy, a.next_keep, next_task_ids, next_start_ids, "next_task_ids",
                                     "next_start_ids");
        nb::gil_scoped_release release;
        return std::visit([&](const auto& x) { return m_pool->send(envs, a.n, x, next); }, act);
    }

    PyPoolBatch recv(IntArg min_rows_in)
    {
        const u64 min_rows = int_arg<u64>(min_rows_in, "min_rows");
        rl::PoolBatch b;
        {
            nb::gil_scoped_release release;
            b = m_pool->recv(min_rows);
        }
        return wrap(std::move(b));
    }

    PyPoolBatch recv_ticket(IntArg ticket_in)
    {
        const u64 ticket = int_arg<u64>(ticket_in, "ticket");
        rl::PoolBatch b;
        {
            nb::gil_scoped_release release;
            b = m_pool->recv_ticket(ticket);
        }
        return wrap(std::move(b));
    }

    PyPoolBatch step(nb::handle env_ids, nb::handle actions, nb::handle next_task_ids, nb::handle next_start_ids)
    {
        PoolArgs a;
        const u32* envs = a.env_ids(env_ids, m_pool->num_envs());
        const std::variant<rl::Actions, rl::Labels> act = actions_of(a, actions);
        const i32* next = choices_of(a, a.next_copy, a.next_keep, next_task_ids, next_start_ids, "next_task_ids",
                                     "next_start_ids");
        rl::PoolBatch b;
        {
            nb::gil_scoped_release release;
            b = std::visit([&](const auto& x) { return m_pool->step(envs, a.n, x, next); }, act);
        }
        return wrap(std::move(b));
    }

    /// CpuEnvPool.step_path: a mymyr.rl.PathStep in the pool's framework.
    nb::object step_path(nb::handle schema, nb::handle binding, nb::handle index, nb::handle length,
                         nb::handle env_ids, nb::handle gamma, nb::handle next_task_ids, bool final, nb::handle inputs,
                         nb::handle next_start_ids)
    {
        PoolArgs a;
        const u32* envs = a.env_ids(env_ids, m_pool->num_envs());
        const i32* next = choices_of(a, a.next_copy, a.next_keep, next_task_ids, next_start_ids, "next_task_ids",
                                     "next_start_ids");
        const nb::module_ paths = nb::module_::import_("mymyr.rl._paths");
        const bool labelled = m_pool->config().actions == rl::ActionSpace::Label;
        const nb::object width = labelled ? nb::object(nb::int_(m_pool->label_width())) : nb::none();
        const nb::tuple given = nb::cast<nb::tuple>(paths.attr("pool_paths")(
            a.n, width, schema, binding, index, length, gamma, m_pool->num_envs(), inputs));
        using Host = nb::ndarray<nb::numpy, const i64, nb::c_contig>;
        using Host32 = nb::ndarray<nb::numpy, const i32, nb::c_contig>;
        const Host lengths = nb::cast<Host>(given[2]);
        const double discount = nb::cast<double>(given[3]);
        std::function<void(rl::PoolBatch&&)> each;
        if (!inputs.is_none())
            each = [&](rl::PoolBatch&& b)
            {
                const nb::gil_scoped_acquire acquire;
                inputs.attr("step")(nb::cast(wrap(std::move(b))));
            };
        rl::PoolPath r;
        if (labelled)
        {
            const Host32 schemas = nb::cast<Host32>(given[0]);
            const Host32 bindings = nb::cast<Host32>(given[1]);
            const rl::Labels labels{schemas.data(), bindings.data(), static_cast<u32>(bindings.shape(2))};
            nb::gil_scoped_release release;
            r = m_pool->step_path(envs, a.n, labels, schemas.shape(1), lengths.data(), discount, next, final, each);
        }
        else
        {
            const Host actions = nb::cast<Host>(given[0]);
            nb::gil_scoped_release release;
            r = m_pool->step_path(envs, a.n, actions.data(), actions.shape(1), lengths.data(), discount, next, final,
                                  each);
        }
        auto made = std::make_shared<const rl::PoolArray<i32>>(std::move(r.steps));
        ArraySpec steps;
        steps.data = made->data();
        steps.shape = {static_cast<i64>(made->size())};
        steps.dtype = rl::DType::I32;
        steps.readonly = true;
        steps.owner = std::move(made);
        const bool costs = r.path.costs;
        const nb::object path = nb::cast(wrap(std::move(r.path)));
        const auto field = [&](const char* name, bool present = true) -> nb::object
        { return present ? nb::object(path.attr(name)) : nb::none(); };
        return paths.attr("PathStep")(
            field("reward"), export_array(std::move(steps), m_fw, default_words(m_fw)), field("terminated"),
            field("truncated"), field("goal"), field("invalid"), field("final_states", final), field("cost", costs),
            field("outcome"), field("final_task_ids"), field("final_steps"), field("final_return"),
            field("final_cost", costs), wrap(std::move(r.observation)),
            field("final_start_ids", num_starts() != 0), field("final_start_length", num_starts() != 0),
            field("drawn", m_ref.suite->probabilistic()));
    }

private:
    /// The instances a call's envs name (`task_ids`), or with a bank of starts the entries (`start_ids`); null: None.
    const i32* choices_of(PoolArgs& a, std::vector<i32>& copy, std::shared_ptr<void>& keep, nb::handle task_ids,
                          nb::handle start_ids, const char* task_name, const char* start_name) const
    {
        if (!num_starts())
        {
            if (!start_ids.is_none())
                throw nb::value_error((std::string("mymyr: ") + start_name +
                                       " is for pools with a bank of starts (starts=)")
                                          .c_str());
            return import_task_ids(task_ids, a.n, m_ref.suite->size(), copy, keep, task_name, m_ref.suite->noun());
        }
        if (!task_ids.is_none())
            throw nb::value_error((std::string("mymyr: a pool with a bank of starts takes ") + start_name +
                                   " (entries of the bank), not " + task_name)
                                      .c_str());
        return import_task_ids(start_ids, a.n, num_starts(), copy, keep, start_name, "bank", TaskIdRange::Instances,
                               "start id", "entries");
    }

    /// What starts_of converts to int32: it outlives the view.
    struct StartCopies
    {
        std::vector<i32> task_ids, length;
    };

    /// The arrays of a bank's worth of starts (host): [B, ...]; task_ids and length of any integers; length, valid
    /// (None: absent).
    rl::StartsView starts_of(rlimp::Imports& in, StartCopies& copies, nb::handle states, nb::handle task_ids,
                             nb::handle goal_pos, nb::handle goal_neg, nb::handle length, nb::handle valid) const
    {
        using namespace rlimp;
        const i64 B = num_starts();
        const u32 numeric = m_ref.suite->numeric_words();
        rl::StartsView v;
        v.rows = static_cast<u64>(B);
        std::vector<i64> lead_p, lead_n;
        u32 wp = 0, wn = 0;
        v.goal_pos = in.words_nd(goal_pos, "goal_pos", {B}, false, lead_p, wp);
        v.goal_neg = in.words_nd(goal_neg, "goal_neg", {B}, false, lead_n, wn);
        if (!v.goal_pos || !v.goal_neg)
            throw nb::type_error("mymyr: the starts need goal_pos and goal_neg");
        if (wp != wn)
            throw nb::value_error("mymyr: 'goal_pos' and 'goal_neg' have different widths");
        v.words = wp;
        v.states = in.words(states, "states", B, wp + numeric, false);
        v.task_ids = in.ints32(task_ids, "task_ids", {B}, copies.task_ids);
        if (!v.states || !v.task_ids)
            throw nb::type_error("mymyr: the starts need states and task_ids");
        v.length = in.ints32(length, "length", {B}, copies.length);
        v.valid = in.get<const u8>(valid, "valid", {boolt, u8t}, {B}, false);
        return v;
    }
    rl::StartsView starts_of(rlimp::Imports& in, StartCopies& copies, nb::handle starts) const
    {
        for (const char* name : {"states", "task_ids", "goal_pos", "goal_neg", "length", "valid"})
            if (!nb::hasattr(starts, name))
                throw nb::type_error("mymyr: set_starts takes a mymyr.rl.Starts");
        const nb::object states = starts.attr("states"), task_ids = starts.attr("task_ids"),
                         goal_pos = starts.attr("goal_pos"), goal_neg = starts.attr("goal_neg"),
                         length = starts.attr("length"), valid = starts.attr("valid");
        return starts_of(in, copies, states, task_ids, goal_pos, goal_neg, length, valid);
    }

    /// The actions of a send of the envs of `a`: successor indices or, of a pool in label mode, the pair (schema,
    /// binding), whose int32 arrays `a` keeps.
    std::variant<rl::Actions, rl::Labels> actions_of(PoolArgs& a, nb::handle obj) const
    {
        const nb::module_ labels = nb::module_::import_("mymyr.rl._labels");
        if (m_pool->config().actions == rl::ActionSpace::Index)
        {
            if (nb::isinstance<nb::tuple>(obj) && nb::cast<bool>(labels.attr("is_label_pair")(obj)))
                throw std::invalid_argument(nb::cast<std::string>(labels.attr("NEEDS_LABEL_MODE")));
            return a.actions(obj);
        }
        const nb::tuple given =
            nb::cast<nb::tuple>(labels.attr("pool_labels")(obj, a.n, m_pool->label_width()));
        using Schema = nb::ndarray<nb::numpy, const i32, nb::ndim<1>, nb::c_contig>;
        using Binding = nb::ndarray<nb::numpy, const i32, nb::ndim<2>, nb::c_contig>;
        const Schema schema = nb::cast<Schema>(given[0]);
        const Binding binding = nb::cast<Binding>(given[1]);
        a.schema_keep = nb::borrow<nb::object>(given[0]);
        a.binding_keep = nb::borrow<nb::object>(given[1]);
        return rl::Labels{schema.data(), binding.data(), static_cast<u32>(binding.shape(1))};
    }

    /// A batch whose arrays go back to the pool (rl::CpuEnvPool::recycle) once the last Python reference is dropped.
    PyPoolBatch wrap(rl::PoolBatch&& b) const
    {
        std::weak_ptr<PoolRecycler> w = m_recycler;
        std::shared_ptr<const rl::PoolBatch> p(new rl::PoolBatch(std::move(b)),
                                               [w](const rl::PoolBatch* x)
                                               {
                                                   if (const auto r = w.lock())
                                                   {
                                                       std::lock_guard lock(r->mu);
                                                       if (r->pool)
                                                           r->pool->recycle(std::move(*const_cast<rl::PoolBatch*>(x)));
                                                   }
                                                   delete x;
                                               });
        return {std::move(p), m_fw};
    }

    SuiteRef m_ref;
    Framework m_fw;
    nb::ft_mutex m_sampler_mutex;  // the InstanceSampler and the table it was made of
    nb::object m_sampler;
    std::shared_ptr<const std::vector<u32>> m_sampler_of;
    std::shared_ptr<PoolRecycler> m_recycler;
    std::unique_ptr<rl::CpuEnvPool> m_pool;
};
}  // namespace

bool is_host_expansion(nb::handle obj) { return nb::isinstance<PyExpansion>(obj); }

ExpansionBuffers expansion_buffers(nb::handle obj)
{
    if (!is_host_expansion(obj))
        throw nb::type_error(("mymyr: expected a mymyr.rl.Expansion over host states or its rows (a "
                              "mymyr.rl.ActionRows or (schema, binding, offsets)), not " +
                              nb::cast<std::string>(nb::type_name(obj.type())))
                                 .c_str());
    const PyExpansion& e = nb::cast<const PyExpansion&>(obj);
    if (!e.ref.suite)
        throw nb::value_error("mymyr: action encoding requires fixed atom slots; expand a frozen task");
    if (!e.ref.suite->single_domain())
        throw nb::value_error("mymyr: the expansion was made over a suite of several domains");
    ExpansionBuffers out;
    out.view = e.flat.view();
    out.states = e.flat.rows;
    out.task_ids.assign(e.flat.rows, 0);
    for (u64 row = 0; row < e.flat.rows; ++row)
        out.task_ids[row] = static_cast<i32>(e.instance_of_state(row));
    out.table = e.ref.suite->table(0);
    out.keep = e.flat.block;
    return out;
}

// ------------------------------------------------------------------------------------------------ goal templates

namespace
{
struct PyGoalTemplates
{
    std::shared_ptr<const rl::GoalTemplates> t;
    nb::object source;  // the TaskSuite, TaskTable, Task or TaskHandle the templates are over
};

using DistinctArg = Arg<ann::TemplateDistinct>;
/// An instance of a source: an index (Python index rules) or one of its Tasks.
using InstanceArg = Arg<std::variant<int, PyTask, PyHandle>>;
using ConditionLists = nb::typed<nb::sequence, nb::typed<nb::sequence, PyConjunctiveCondition>>;

rl::Distinct distinct_arg(nb::handle h)
{
    if (nb::isinstance<nb::bool_>(h))
        return nb::cast<bool>(h) ? rl::Distinct::All : rl::Distinct::None;
    if (nb::isinstance<nb::str>(h) && nb::cast<std::string>(h) == "equality")
        return rl::Distinct::Equality;
    throw nb::value_error("mymyr: distinct must be True, False or 'equality'");
}

nb::object distinct_value(rl::Distinct d)
{
    if (d == rl::Distinct::Equality)
        return nb::str("equality");
    return nb::bool_(d == rl::Distinct::All);
}

/// Global instance index of an int (Python index rules) or of a Task / TaskHandle of the templates' source.
u32 template_instance(const PyGoalTemplates& t, nb::handle h)
{
    const SuiteRef r = suite_of(t.source);
    const i64 n = r.suite->size();
    if (nb::isinstance<PyTask>(h) || nb::isinstance<PyHandle>(h))
    {
        const PyTaskCore* core = owner_of(h).core;
        for (u32 g = 0; g < n; ++g)
            if (r.owner(g).core == core)
                return g;
        throw nb::value_error("mymyr: the task is not an instance of the templates' source");
    }
    i64 i = int_arg<i64>(h, "instance");
    if (i < 0)
        i += n;
    if (i < 0 || i >= n)
        throw nb::index_error("mymyr: instance index out of range");
    return static_cast<u32>(i);
}

/// The generator options of templates (None for templates from conditions), by keyword.
using TemplateOptionsDict = nb::typed<nb::dict, std::string, std::variant<u64, bool, std::string>>;
/// The pickled arrays of templates: bytes per array and the max_arity scalar.
using TemplateStateDict = nb::typed<nb::dict, std::string, std::variant<nb::bytes, u32>>;

std::optional<TemplateOptionsDict> template_options(const rl::GoalTemplates& t)
{
    const rl::TemplateOptions* o = t.options();
    if (!o)
        return std::nullopt;
    TemplateOptionsDict d{nb::dict()};
    d["max_subgoals_per_size"] = o->max_subgoals_per_size;
    d["max_size"] = o->max_size;
    d["max_subsets_per_size"] = o->max_subsets_per_size;
    d["max_component_samples"] = o->max_component_samples;
    d["max_products"] = o->max_products;
    d["distinct"] = distinct_value(o->distinct);
    d["seed"] = o->seed;
    return d;
}

rl::TemplateOptions options_of(nb::handle max_subgoals_per_size, nb::handle max_size, nb::handle max_subsets_per_size,
                               nb::handle max_component_samples, nb::handle max_products, nb::handle distinct, nb::handle seed)
{
    rl::TemplateOptions o;
    o.max_subgoals_per_size = int_arg<u32>(max_subgoals_per_size, "max_subgoals_per_size", 1);
    o.max_size = int_arg<u32>(max_size, "max_size", 1);
    o.max_subsets_per_size = int_arg<u32>(max_subsets_per_size, "max_subsets_per_size", 1);
    o.max_component_samples = int_arg<u32>(max_component_samples, "max_component_samples", 1);
    o.max_products = int_arg<u32>(max_products, "max_products", 1);
    o.distinct = distinct_arg(distinct);
    o.seed = int_arg<u64>(seed, "seed");
    o.validate();
    return o;
}

nb::object make_templates(rl::GoalTemplates&& t, nb::object source)
{
    return nb::cast(PyGoalTemplates{std::make_shared<const rl::GoalTemplates>(std::move(t)), std::move(source)},
                    nb::rv_policy::move);
}

/// The raw bytes of one array of the packed form.
nb::bytes array_bytes(const rl::ArrayBundle& b, std::string_view name)
{
    const rl::ArrayInfo& a = *b.find(name);
    return nb::bytes(static_cast<const char*>(b.data(a)), a.elements() * rl::dtype_bytes(a.dtype));
}

template<class T>
std::vector<T> bytes_array(nb::handle state, const char* name)
{
    nb::object v = state[name];
    if (!nb::isinstance<nb::bytes>(v))
        throw nb::value_error("mymyr: GoalTemplates: corrupt pickle state");
    const auto b = nb::borrow<nb::bytes>(v);
    if (b.size() % sizeof(T))
        throw nb::value_error("mymyr: GoalTemplates: corrupt pickle state");
    std::vector<T> out(b.size() / sizeof(T));
    if (!out.empty())
        std::memcpy(out.data(), b.c_str(), b.size());
    return out;
}

constexpr const char* k_template_arrays[] = {"instance_offsets", "template_size", "num_vars", "distinct", "literal_offsets",
                                             "predicate",        "polarity",      "kind",     "arity",    "terms",
                                             "goal_literal"};
}  // namespace

std::shared_ptr<const rl::GoalTemplates> goal_templates_of(nb::handle object)
{
    return nb::cast<const PyGoalTemplates&>(object).t;
}

void bind_rl(nb::module_& parent)
{
    nb::module_ m = parent.def_submodule("_rl", "Batched RL primitives (mymyr.rl)");

    nb::class_<PyPool>(m, "ThreadPool",
                       "A pool of worker threads for splitting one batch over threads (rl.expand(..., pool=)). Workers "
                       "sleep between calls; one batch runs at a time. Hold it as long as you expand.")
        .def("__init__", [](PyPool* self, IntArg threads) { new (self) PyPool(threads_arg(threads)); }, "threads"_a)
        .def_prop_ro("threads", [](const PyPool& p) { return p.pool->size(); },
                     "The number of worker threads.")
        .def("__repr__", [](const PyPool& p) { return "ThreadPool(" + std::to_string(p.pool->size()) + ")"; });

    // --- TaskTable
    nb::class_<PyTable>(
        m, "TaskTable", nb::is_weak_referenceable(),
        "Many instances of one domain: the table the RL entry points take (rl.expand, "
        "rl.is_goal, the torch and JAX environments, CpuEnvPool; a TaskSuite mixes domains). A batch over a table says "
        "the instance of each row (task_ids, int32 [N]); a Task is accepted wherever a TaskTable is (its table of "
        "one).\n\nThe instances must have "
        "the same action schemas and domain predicates (in the same order) and fixed atom slots (not atoms='lazy').\n\nA "
        "batch's rows have at least its widest instance's atom words (instance_words; at most words), plus "
        "numeric_words; a row's words past its own instance's are padding, never read and written zero, so an "
        "operation on a row costs its own instance's width. Immutable; picklable (it pickles its tasks).")
        .def(
            "__init__",
            [](PyTable* self, nb::typed<nb::sequence, std::variant<PyTask, PyHandle>> tasks) {
                TaskList l(tasks, "TaskTable");
                rl::TaskTablePtr t;
                {
                    nb::gil_scoped_release release;
                    t = rl::TaskTable::create(std::move(l.tasks));
                }
                auto* p = new (self) PyTable();
                p->suite = rl::TaskSuite::of(t);
                p->table = std::move(t);
                p->cores = std::move(l.cores);
                p->tasks = std::move(l.objs);
            },
            "tasks"_a,
            "A table of the tasks' instances (instance i = tasks[i]). Raises ValueError for an empty list or tasks "
            "of different domains (TaskSuite.group mixes domains).")
#if defined(MYMYR_HAS_FRONTEND)
        .def_static(
            "from_pddl",
            [](Arg<std::variant<PyDomain, std::filesystem::path>> domain,
               const std::variant<std::filesystem::path, std::vector<std::filesystem::path>>& problems,
               MYMYR_TASK_OPTION_PARAMS, IntArg threads, bool collapse_unused_parameters) {
                const TaskOptions options = make_options(MYMYR_TASK_OPTION_VALUES);
                return nb::typed<nb::object, PyTable>(
                    table_from_pddl(domain, problems, options, threads_arg(threads), collapse_unused_parameters));
            },
            "domain"_a, "problems"_a, MYMYR_TASK_OPTION_ARGS, "threads"_a = 1, "collapse_unused_parameters"_a = true,
            "The table of a domain's problems: a task set of one domain. domain is a path or a mymyr.Domain (parsed "
            "once). problems is a list of problem files (kept in its order), a directory (its *.pddl files sorted by "
            "path), a glob pattern (its matches sorted by path; ** spans directories) or one file; domain files in a "
            "directory or among the matches are skipped. The problems are instantiated and compiled on `threads` "
            "threads (0: one per hardware thread); instance i is the same task as Task(domain.instantiate(files[i], "
            "collapse_unused_parameters=collapse_unused_parameters)) with these options, except that under numeric_storage='auto' the numeric instances store their values "
            "as 'f64' when one of them needs it (a table has one numeric storage). Raises ValueError when a directory "
            "or pattern has no problem files.")
#endif
        .def("translate", [](nb::pointer_and_handle<PyTable> self, StatesLike rows, TaskIdsArg task_ids,
                              TableArg other, std::string_view missing, PoolArg pool, ArrayArg status,
                              StreamArg stream, ContextArg ctx) {
            return Arg<ann::Any>(translate_table(self.h, rows, task_ids, other, missing, pool, status, stream, ctx));
        }, "rows"_a, "task_ids"_a, "other_table"_a, nb::kw_only(), "missing"_a = "raise", "pool"_a = nb::none(),
           "status"_a = nb::none(), "stream"_a = nb::none(), "ctx"_a = nb::none(),
           "Translate instance i into instance i of another equally sized table, matching names.")
        .def("__len__", [](const PyTable& t) { return t.table->size(); })
        .def(
            "__getitem__",
            [](const PyTable& t, i64 i) {
                const i64 n = t.table->size();
                if (i < 0)
                    i += n;
                if (i < 0 || i >= n)
                    throw nb::index_error("mymyr: instance index out of range");
                return task_object(t.tasks[static_cast<usize>(i)]);
            },
            "i"_a, "The Task of instance i.")
        .def_prop_ro(
            "tasks",
            [](const PyTable& t) {
                nb::typed<nb::list, PyTask> out{nb::list()};
                for (const nb::object& o : t.tasks)
                    out.append(task_object(o));
                return out;
            },
            "The instances' Tasks, in table order.")
        .def_prop_ro("words", [](const PyTable& t) { return t.table->words(); },
                     "Atom words of a row that holds any instance: the widest instance's words (at least 1).")
        .def_prop_ro("numeric_words", [](const PyTable& t) { return t.table->numeric_words(); },
                     "Numeric words of a row after the atom words (the most any instance has; 0 for classical tables).")
        .def_prop_ro("row_words", [](const PyTable& t) { return t.table->row_words(); }, "words + numeric_words.")
        .def_prop_ro("derived_words", [](const PyTable& t) { return t.table->derived_words(); },
                     "Words of a derived-atom row (rl.expand(..., derived=True)): the most any instance has; 0 without "
                     "derived atoms.")
        .def_prop_ro("label_width", [](const PyTable& t) { return t.table->label_width(); }, "The largest schema arity.")
        .def_prop_ro("num_schemas", [](const PyTable& t) { return t.table->num_actions(); },
                     "The number of action schemas of the domain. Of probabilistic tasks: the actions, however many "
                     "outcomes they have.")
        .def_prop_ro("probabilistic", [](const PyTable& t) { return t.table->probabilistic(); },
                     "Whether the instances are probabilistic tasks (Task.is_probabilistic): the environments draw the "
                     "outcome of each action, and what plans or enumerates refuses the table.")
        .def_prop_ro(
            "_action_table",
            [](nb::handle self) -> Arg<ann::Any> {
                PyTable& t = *nb::inst_ptr<PyTable>(self);
                if (!t.table->probabilistic())
                    return Arg<ann::Any>(nb::borrow(self));
                nb::ft_lock_guard lock(t.actions_mutex);
                if (!t.actions.is_valid())
                {
                    rl::TaskTablePtr view;
                    {
                        nb::gil_scoped_release release;
                        view = t.table->actions_table();
                    }
                    std::vector<CorePtr> cores;
                    std::vector<nb::object> objs;
                    for (u32 i = 0; i < view->size(); ++i)
                    {
                        auto data = std::make_shared<const formalism::TaskData>(view->task(i)->data());
                        cores.push_back(
                            std::make_shared<PyTaskCore>(view->task(i), std::move(data), t.cores[i]->source));
                        objs.push_back(nb::cast(PyTask{cores.back()}));
                    }
                    t.actions = new_table(std::move(view), std::move(cores), std::move(objs));
                }
                return Arg<ann::Any>(t.actions);
            },
            "The table whose expansion lists the actions of this table's states (rl::TaskTable::actions_table): the "
            "table itself unless it is probabilistic.")
        .def_prop_ro("max_objects", [](const PyTable& t) { return t.table->max_objects(); },
                     "The most objects of an instance (the columns of rl.prefix_masks over the table).")
        .def_prop_ro("numeric_storage", [](const PyTable& t) -> Arg<std::optional<std::string>> {
            if (!t.table->numeric())
                return nb::none();
            return nb::str(t.table->numeric_storage() == NumericStorage::I32 ? "i32" : "f64");
        }, "The storage of the numeric columns, the same in every row: 'f64' (one double per word) or 'i32' (two "
           "int32 per word, slot 2k in the low half); None for a classical table.")
        .def_prop_ro("numeric", [](const PyTable& t) { return t.table->numeric(); },
                     "Whether an instance has numeric fluents.")
        .def_prop_ro("fingerprint", [](const PyTable& t) { return t.table->fingerprint(); },
                     "A hash of the instances' fingerprints in table order.")
        .def_prop_ro(
            "num_objects",
            [](const PyTable& t) {
                std::vector<u32> v;
                for (const auto& inst : t.table->instances())
                    v.push_back(inst.num_objects);
                return v;
            },
            "Objects per instance [I] (rl.object_offsets globalizes label objects with them).")
        .def_prop_ro(
            "instance_words",
            [](const PyTable& t) {
                std::vector<u32> v;
                for (const auto& inst : t.table->instances())
                    v.push_back(inst.words);
                return v;
            },
            "Atom words per instance [I] (each instance's words, at least 1; its rows' words past them are padding).")
        .def_prop_ro("schema_names", [](const PyTable& t) {
                         const auto& all = t.table->schema_names();
                         return std::vector<std::string>(all.begin(), all.begin() + t.table->num_actions());
                     },
                     "The schema names, in schema order (the order of the schema ids of actions).")
        .def_prop_ro("schema_arities", [](const PyTable& t) {
                         const auto& all = t.table->schema_arities();
                         return std::vector<u32>(all.begin(), all.begin() + t.table->num_actions());
                     },
                     "The arity of each schema, in schema order.")
        .def_prop_ro("predicate_names", [](const PyTable& t) { return t.table->predicate_names(); },
                     "Table predicates: the domain's (ids [0, num_domain_predicates)), then the problem-local ones.")
        .def_prop_ro("predicate_arities", [](const PyTable& t) { return t.table->predicate_arities(); },
                     "The arity of each predicate, in the order of predicate_names.")
        .def_prop_ro(
            "predicate_kinds",
            [](const PyTable& t) {
                std::vector<std::string> v;
                for (i32 k : t.table->predicate_kinds())
                    v.emplace_back(kind_name(k));
                return v;
            },
            "'static', 'fluent' or 'derived' per table predicate.")
        .def_prop_ro("predicate_instances", [](const PyTable& t) { return t.table->predicate_instances(); },
                     "Per table predicate: -1 for a domain predicate, else the instance of a problem-local one (a "
                     "derived predicate only the problem's axioms define, e.g. the goal helper @problem-0).")
        .def_prop_ro("num_domain_predicates", [](const PyTable& t) { return t.table->num_domain_predicates(); },
                     "The domain predicates: table predicate ids [0, num_domain_predicates), a function of the domain "
                     "alone (every table over the domain gives them the same ids).")
        .def(
            "atom_metadata",
            [](PyTable& t, FrameworkArg framework) {
                const Framework fw = parse_framework(framework, nb::none());
                std::shared_ptr<const rl::ArrayBundle> b;
                {
                    nb::gil_scoped_release release;
                    b = table_metadata(t);
                }
                return nb::borrow<BundleDict>(export_bundle(b, fw, default_words(fw)));
            },
            "framework"_a = nb::none(),
            "The instances' atom metadata concatenated (zero-copy views of a "
            "cached snapshot): atom_offsets [I + 1] (fluent slot j of instance i is row atom_offsets[i] + j), atom_pred "
            "(table predicate ids), atom_args [F, A] (instance-local objects, -1 padding), atom_cid, derived_* and "
            "static_* likewise, num_objects [I], object_offsets [I + 1], num_atoms [I], pred_arity / pred_kind / "
            "pred_instance [P], and scalars (num_instances, num_predicates, num_domain_predicates, ...).")
        .def(
            "goal_masks", [](const PyTable& t, FrameworkArg framework) { return goal_masks_of(*t.suite, framework); },
            "framework"_a = nb::none(),
            "(gpos, gneg) [I, words]: each instance's goal as masks over the state words, its positive and its "
            "negative fluent atoms (read-only); rl.goal_masks(table, task_ids) gathers per-env copies. Raises "
            "ValueError when an instance has a goal that the masks do not decide (Task.goal_masks).")
        .def(
            "initial_states",
            [](const PyTable& t, FrameworkArg framework) {
                return ArrayOut(initial_rows(*t.suite, parse_framework(framework, nb::none())));
            },
            "framework"_a = nb::none(),
            "The instances' initial states as rows [I, words + numeric_words] (read-only); rl.initial_states(table, "
            "task_ids) gathers rows of them.")
        .def("__reduce__", &table_reduce)
        .def("__repr__", [](const PyTable& t) {
            const auto& I = t.table->instances();
            const std::string domain = I.empty() ? "" : t.cores.front()->data->domain_name;
            return "TaskTable(" + domain + ", " + std::to_string(I.size()) + " instances, words=" +
                   std::to_string(t.table->words()) + ", max_objects=" + std::to_string(t.table->max_objects()) + ")";
        });

    // --- TaskSuite
    nb::class_<PySuite>(
        m, "TaskSuite", nb::is_weak_referenceable(),
        "Instances of several domains: one TaskTable per domain, taken by every "
        "RL entry point a TaskTable is (rl.expand, rl.is_goal, the torch and JAX environments, CpuEnvPool, the dataset "
        "and IW entry points). Task ids are global: int32 indices into the suite, [0, len(suite)); instance i is "
        "instance local_ids[i] of domain domain_of[i]'s table. Labels keep each domain's schema ids and instance-local "
        "objects (schema_offsets flattens them), atom metadata each domain's predicate ids. A batch's rows have at "
        "least its widest instance's atom words (at most words), plus numeric_words; as in a TaskTable, a row's words "
        "past its own instance's are padding. Immutable; picklable (it pickles its tasks).")
        .def(
            "__init__",
            [](PySuite* self, nb::typed<nb::sequence, PyTable> tables) {
                std::vector<rl::TaskTablePtr> ts;
                std::vector<nb::object> objs;
                for (nb::handle h : tables)
                {
                    if (!nb::isinstance<PyTable>(h))
                        throw nb::type_error("mymyr: TaskSuite: expected TaskTables (TaskSuite.group takes tasks)");
                    ts.push_back(nb::inst_ptr<PyTable>(h)->table);
                    objs.push_back(nb::borrow(h));
                }
                rl::TaskSuitePtr s;
                {
                    nb::gil_scoped_release release;
                    s = rl::TaskSuite::create(std::move(ts));
                }
                auto* p = new (self) PySuite();
                p->suite = std::move(s);
                p->tables = std::move(objs);
            },
            "tables"_a,
            "The suite of these domains, one table each (global ids: table 0's instances, then table 1's, ...). Raises "
            "ValueError for an empty list or two tables of one domain.")
        .def_static(
            "group",
            [](nb::typed<nb::sequence, std::variant<PyTask, PyHandle>> tasks) {
                nb::object o = nb::inst_alloc(nb::type<PySuite>());
                init_grouped(nb::inst_ptr<PySuite>(o), tasks);
                nb::inst_mark_ready(o);
                return Arg<PySuite>(o);
            },
            "tasks"_a,
            "The suite of these tasks (global id i = tasks[i]), one table per domain: each task joins the table of the "
            "first domain it is an instance of, the domains in the order they are first seen.")
        .def("__len__", [](const PySuite& t) { return t.suite->size(); })
        .def(
            "__getitem__", [](nb::handle self, i64 i) { return suite_task(suite_of(self), i); }, "i"_a,
            "The Task of global instance i.")
        .def_prop_ro(
            "tasks",
            [](nb::handle self) {
                const SuiteRef r = suite_of(self);
                nb::typed<nb::list, PyTask> out{nb::list()};
                for (u32 g = 0; g < r.suite->size(); ++g)
                    out.append(task_object(r.owner(g).obj));
                return out;
            },
            "The instances' Tasks, in global order.")
        .def_prop_ro(
            "tables",
            [](const PySuite& t) {
                nb::typed<nb::list, PyTable> out{nb::list()};
                for (const nb::object& o : t.tables)
                    out.append(o);
                return out;
            },
            "The domains' TaskTables (domain d's is tables[d]).")
        .def_prop_ro("num_domains", [](const PySuite& t) { return t.suite->num_domains(); },
                     "The number of domains (TaskTables).")
        .def_prop_ro(
            "domain_names",
            [](const PySuite& t) {
                std::vector<std::string> v;
                for (u32 d = 0; d < t.suite->num_domains(); ++d)
                    v.push_back(t.suite->domain_name(d));
                return v;
            },
            "Each domain's name.")
        .def_prop_ro(
            "domain_of", [](const PySuite& t) { return per_instance(*t.suite, [&](u32 g) { return t.suite->domain_of(g); }); },
            "Per global instance: its domain [I] (rl.task_domains(suite, task_ids) gathers it per row).")
        .def_prop_ro(
            "local_ids", [](const PySuite& t) { return per_instance(*t.suite, [&](u32 g) { return t.suite->local_id(g); }); },
            "Per global instance: its index in its domain's table [I].")
        .def(
            "global_id", [](const PySuite& t, IntArg domain_in, IntArg local_in) { const u32 domain = int_arg<u32>(domain_in, "domain"); const u32 local = int_arg<u32>(local_in, "local"); return t.suite->global_id(domain, local); },
            "domain"_a, "local"_a, "The global id of instance `local` of domain `domain`'s table.")
        .def_prop_ro("words", [](const PySuite& t) { return t.suite->words(); },
                     "Atom words of a row that holds any instance: the widest domain's table words.")
        .def_prop_ro("numeric_words", [](const PySuite& t) { return t.suite->numeric_words(); },
                     "Numeric words of a row after the atom words (the most any domain has).")
        .def_prop_ro("row_words", [](const PySuite& t) { return t.suite->row_words(); }, "words + numeric_words.")
        .def_prop_ro("derived_words", [](const PySuite& t) { return t.suite->derived_words(); },
                     "Words of a derived-atom row (rl.expand(..., derived=True)): the most any domain has; 0 without "
                     "derived atoms.")
        .def_prop_ro("label_width", [](const PySuite& t) { return t.suite->label_width(); },
                     "The largest schema arity of any domain.")
        .def_prop_ro("probabilistic", [](const PySuite& t) { return t.suite->probabilistic(); },
                     "Whether some domain's tasks are probabilistic (TaskTable.probabilistic).")
        .def_prop_ro("num_schemas", [](const PySuite& t) { return t.suite->max_actions(); },
                     "The most schemas of any domain: the columns of rl.schema_masks (schema ids are the domain's).")
        .def_prop_ro("schema_offsets", [](const PySuite& t) { return t.suite->schema_offsets(); },
                     "[D + 1]: domain d's schemas are flat ids schema_offsets[d] + schema.")
        .def_prop_ro("max_objects", [](const PySuite& t) { return t.suite->max_objects(); },
                     "The most objects of an instance (the columns of rl.prefix_masks over the suite).")
        .def_prop_ro("numeric", [](const PySuite& t) { return t.suite->numeric(); },
                     "Whether an instance of some domain has numeric fluents.")
        .def_prop_ro("fingerprint", [](const PySuite& t) { return t.suite->fingerprint(); },
                     "A hash of the domains' table fingerprints and the global ids (a one-domain suite: its table's).")
        .def_prop_ro(
            "num_objects",
            [](const PySuite& t) { return per_instance(*t.suite, [&](u32 g) { return t.suite->instance(g).num_objects; }); },
            "Objects per instance [I] (rl.object_offsets globalizes label objects with them).")
        .def_prop_ro(
            "instance_words",
            [](const PySuite& t) { return per_instance(*t.suite, [&](u32 g) { return t.suite->instance(g).words; }); },
            "Atom words per instance [I].")
        .def(
            "atom_metadata",
            [](PySuite& t, FrameworkArg framework) {
                const Framework fw = parse_framework(framework, nb::none());
                std::shared_ptr<const rl::ArrayBundle> b;
                {
                    nb::gil_scoped_release release;
                    b = suite_metadata(t);
                }
                return nb::borrow<BundleDict>(export_bundle(b, fw, default_words(fw)));
            },
            "framework"_a = nb::none(),
            "The instances' atom metadata in global order (zero-copy views of "
            "a cached snapshot): TaskTable.atom_metadata()'s arrays with each domain's predicate ids (atom_pred, "
            "derived_pred, static_pred index domain[i]'s rows pred_offsets[d]:pred_offsets[d + 1] of pred_arity / "
            "pred_kind / pred_instance), plus domain [I], local_id [I], pred_offsets [D + 1], domain_predicates [D], "
            "schema_offsets [D + 1], schema_arity and the scalar num_domains.")
        .def(
            "goal_masks", [](const PySuite& t, FrameworkArg framework) { return goal_masks_of(*t.suite, framework); },
            "framework"_a = nb::none(),
            "(gpos, gneg) [I, words]: each instance's goal as masks over the state words, its positive and its "
            "negative fluent atoms (read-only); rl.goal_masks(table, task_ids) gathers per-env copies. Raises "
            "ValueError when an instance has a goal that the masks do not decide (Task.goal_masks).")
        .def(
            "initial_states",
            [](const PySuite& t, FrameworkArg framework) {
                return ArrayOut(initial_rows(*t.suite, parse_framework(framework, nb::none())));
            },
            "framework"_a = nb::none(),
            "The instances' initial states as rows [I, words + numeric_words] (read-only); rl.initial_states(table, "
            "task_ids) gathers rows of them.")
        .def("__getstate__",
             [](nb::handle self) {
                 const SuiteRef r = suite_of(self);
                 nb::list tasks;
                 for (u32 g = 0; g < r.suite->size(); ++g)
                     tasks.append(task_object(r.owner(g).obj));
                 return SuiteState(nb::make_tuple(tasks));
             })
        .def("__setstate__",
             [](PySuite& self, SuiteState state) { init_grouped(&self, state[0]); })
        .def("__repr__", [](const PySuite& t) {
            std::string names;
            for (u32 d = 0; d < t.suite->num_domains(); ++d)
                names += (d ? ", " : "") + t.suite->domain_name(d) + " (" + std::to_string(t.suite->table(d)->size()) + ")";
            return "TaskSuite(" + names + "; words=" + std::to_string(t.suite->words()) + ", max_objects=" +
                   std::to_string(t.suite->max_objects()) + ")";
        });

    nb::class_<PaddedResult>(m, "PaddedExpansion",
                             "The padded [N, K] view of an expansion: successor k of state i, with a validity mask and "
                             "the true counts (count > K is an overflow).")
        .def_prop_ro("k", [](const PaddedResult& p) { return p.k; },
                     "The padded successor count per state (the second dimension, K).")
        .def_prop_ro("overflow", [](const PaddedResult& p) { return p.overflow; },
                     "Whether some state has more than K successors (count > K): those were not written.")
        .def_prop_ro("index", [](const PaddedResult& p) {
            return ArrayOut(padded_array(p, p.off_index, rl::DType::I32, {static_cast<i64>(p.rows), p.k}));
        }, "[N, K] int32: row of the flat arrays, -1 = none")
        .def_prop_ro("mask", [](const PaddedResult& p) {
            return ArrayOut(padded_array(p, p.off_mask, rl::DType::Bool, {static_cast<i64>(p.rows), p.k}));
        }, "[N, K] bool")
        .def_prop_ro("count", [](const PaddedResult& p) {
            return ArrayOut(padded_array(p, p.off_count, rl::DType::I32, {static_cast<i64>(p.rows)}));
        }, "[N] int32 true successor counts")
        .def_prop_ro("succ", [](const PaddedResult& p) {
            return ArrayOut(padded_array(p, p.off_succ, rl::DType::U64,
                                {static_cast<i64>(p.rows), p.k, static_cast<i64>(p.words) + p.numeric_words}, true));
        }, "[N, K, W] state words (zero padding); numeric tables: [N, K, W + NN], the numeric words last")
        .def_prop_ro("schema", [](const PaddedResult& p) {
            return ArrayOut(padded_array(p, p.off_schema, rl::DType::I32, {static_cast<i64>(p.rows), p.k}));
        }, "[N, K] int32, -1 padding")
        .def_prop_ro("binding", [](const PaddedResult& p) {
            return ArrayOut(padded_array(p, p.off_binding, rl::DType::I32, {static_cast<i64>(p.rows), p.k, p.label_width}));
        }, "[N, K, L] int32 objects (of the row's instance), -1 padding")
        .def_prop_ro("goal", [](const PaddedResult& p) -> ArrayOut {
            if (!p.has_goal)
                return nb::none();
            return padded_array(p, p.off_goal, rl::DType::Bool, {static_cast<i64>(p.rows), p.k});
        }, "[N, K] bool goal flags (if requested)")
        .def_prop_ro("derived", [](const PaddedResult& p) -> ArrayOut {
            if (!p.has_derived)
                return nb::none();
            return padded_array(p, p.off_derived, rl::DType::U64,
                                {static_cast<i64>(p.rows), p.k, static_cast<i64>(p.derived_words)}, true);
        }, "[N, K, D] derived words of the successors (zero padding), if requested")
        .def_prop_ro("succ_hash", [](const PaddedResult& p) -> ArrayOut {
            if (!p.has_hashes)
                return nb::none();
            if (p.fw == Framework::Jax)
                return padded_array(p, p.off_hashes, rl::DType::U64, {static_cast<i64>(p.rows), p.k, 1}, true);
            return padded_array(p, p.off_hashes, p.fw == Framework::Torch ? rl::DType::I64 : rl::DType::U64, {static_cast<i64>(p.rows), p.k});
        }, "[N, K] successor succ_hash, zero padding; None if absent")
        .def_prop_ro("noop", [](const PaddedResult& p) -> ArrayOut {
            if (!p.has_noops)
                return nb::none();
            return padded_array(p, p.off_noops, rl::DType::Bool, {static_cast<i64>(p.rows), p.k});
        }, "[N, K] successor noop, zero padding; None if absent")
        .def_prop_ro("cost", [](const PaddedResult& p) -> ArrayOut {
            if (!p.has_cost)
                return nb::none();
            return padded_array(p, p.off_cost, rl::DType::F32, {static_cast<i64>(p.rows), p.k});
        }, "[N, K] float32 costs of the actions, zero padding; None without costs=True")
        .def_prop_ro("canonical", [](const PaddedResult& p) -> ArrayOut {
            if (!p.has_canonical)
                return nb::none();
            return padded_array(p, p.off_canonical, rl::DType::I32, {static_cast<i64>(p.rows), p.k});
        }, "[N, K] int32: the flat index (position in the parent's full successor order, the environment action), "
           "-1 padding; None if the expansion has no index")
        .def("__repr__", [](const PaddedResult& p) {
            return "PaddedExpansion(states=" + std::to_string(p.rows) + ", k=" + std::to_string(p.k) +
                   (p.overflow ? ", overflow" : "") + ")";
        });

    nb::class_<PyExpansion>(m, "Expansion",
                            "The flat CSR expansion of a batch: successors of state i are rows "
                            "offsets[i]:offsets[i+1], in canonical order (schema, then binding). Arrays are zero-copy views "
                            "in the input's framework. A successor row's instance is its parent's (task_ids[parent]); its "
                            "label's objects are that instance's.")
        .def_prop_ro("succ", [](const PyExpansion& e) {
            return ArrayOut(e.array(e.flat.off_succ, rl::DType::U64, {static_cast<i64>(e.flat.valid()), e.flat.row_words()}, true));
        }, "[M, W] successor state words; numeric tables: [M, W + NN], the numeric words last")
        .def_prop_ro("parent", [](const PyExpansion& e) {
            return ArrayOut(e.array(e.flat.off_parent, rl::DType::I32, {static_cast<i64>(e.flat.valid())}));
        }, "[M] int32 index of the expanded state")
        .def_prop_ro("schema", [](const PyExpansion& e) {
            return ArrayOut(e.array(e.flat.off_schema, rl::DType::I32, {static_cast<i64>(e.flat.valid())}));
        }, "[M] int32 schema of the label")
        .def_prop_ro("binding", [](const PyExpansion& e) {
            return ArrayOut(e.array(e.flat.off_binding, rl::DType::I32, {static_cast<i64>(e.flat.valid()), e.flat.label_width}));
        }, "[M, L] int32 objects of the label (instance-local), -1 past the schema's arity")
        .def_prop_ro("offsets", [](const PyExpansion& e) {
            return ArrayOut(e.array(e.flat.off_offsets, rl::DType::I32, {static_cast<i64>(e.flat.rows + 1)}));
        }, "[N + 1] int32 CSR offsets (true counts, even past an overflow)")
        .def_prop_ro("goal", [](const PyExpansion& e) -> ArrayOut {
            if (!e.flat.has_goal)
                return nb::none();
            return e.array(e.flat.off_goal, rl::DType::Bool, {static_cast<i64>(e.flat.valid())});
        }, "[M] bool goal flags of the successors (expand(..., goal=True))")
        .def_prop_ro("cost", [](const PyExpansion& e) -> ArrayOut {
            if (!e.flat.has_cost)
                return nb::none();
            return e.array(e.flat.off_cost, rl::DType::F32, {static_cast<i64>(e.flat.valid())});
        }, "[M] float32 costs of the actions, as the environments' step costs (expand(..., costs=True)); None without")
        .def_prop_ro("derived", [](const PyExpansion& e) -> ArrayOut {
            if (!e.flat.has_derived)
                return nb::none();
            return e.array(e.flat.off_derived, rl::DType::U64, {static_cast<i64>(e.flat.valid()), e.flat.derived_words}, true);
        }, "[M, D] derived words of the successors (expand(..., derived=True)): the bitset of each successor's derived "
           "atoms in derived-slot order, from one axiom evaluation of the row; D = table.derived_words")
        .def_prop_ro("succ_hash", [](const PyExpansion& e) -> ArrayOut {
            if (!e.flat.has_hashes)
                return nb::none();
            if (e.fw == Framework::Jax)
                return e.array(e.flat.off_hashes, rl::DType::U64, {static_cast<i64>(e.flat.valid()), 1}, true);
            return e.array(e.flat.off_hashes, e.fw == Framework::Torch ? rl::DType::I64 : rl::DType::U64, {static_cast<i64>(e.flat.valid())});
        }, "State::hash() of each successor; None if absent")
        .def_prop_ro("noop", [](const PyExpansion& e) -> ArrayOut {
            if (!e.flat.has_noops)
                return nb::none();
            return e.array(e.flat.off_noops, rl::DType::Bool, {static_cast<i64>(e.flat.valid())});
        }, "Bitwise equality with the parent, including numeric words; None if absent")
        .def_prop_ro("index", [](const PyExpansion& e) -> ArrayOut {
            if (!e.flat.has_index)
                return nb::none();
            return e.array(e.flat.off_canonical, rl::DType::I32, {static_cast<i64>(e.flat.valid())});
        }, "Position in the parent's full successor order; None if absent")
        .def_prop_ro("derived_words", [](const PyExpansion& e) { return e.flat.derived_words; },
                     "Derived words per row (D) of the derived array (0 if not requested).")
        .def_prop_ro("counts", [](const PyExpansion& e) {
            auto block = Block::make(e.flat.rows * sizeof(i32));
            const i32* off = e.flat.at<i32>(e.flat.off_offsets);
            auto* c = reinterpret_cast<i32*>(block->data());
            for (u64 i = 0; i < e.flat.rows; ++i)
                c[i] = off[i + 1] - off[i];
            ArraySpec s{block, c, rl::DType::I32, {static_cast<i64>(e.flat.rows)}, {}, false, false};
            return ArrayOut(export_array(std::move(s), e.fw, e.enc));
        }, "[N] int32 successors per state (a fresh array)")
        .def_prop_ro("generated", [](const PyExpansion& e) { return e.flat.generated; },
                     "Successors before drop_noops; generated > capacity is an overflow.")
        .def_prop_ro("total", [](const PyExpansion& e) { return e.flat.total; },
                     "The successor rows of the batch, those beyond the capacity included.")
        .def_prop_ro("capacity", [](const PyExpansion& e) { return e.flat.capacity; },
                     "The pre-drop successor rows the outputs hold; generated > capacity is an overflow.")
        .def_prop_ro("num_states", [](const PyExpansion& e) { return e.flat.rows; },
                     "The number of expanded states (the batch size).")
        .def_prop_ro("words", [](const PyExpansion& e) { return e.flat.words; }, "Atom words per row (W).")
        .def_prop_ro("numeric_words", [](const PyExpansion& e) { return e.flat.numeric_words; },
                     "Numeric words per row after the atom words (0 for classical tables).")
        .def_prop_ro("words_needed", [](const PyExpansion& e) { return e.flat.words_needed; },
                     "The atom words every successor row needs; more than words is an overflow (new atoms under "
                     "lazy slots).")
        .def_prop_ro("label_width", [](const PyExpansion& e) { return e.flat.label_width; },
                     "Binding objects per successor (the largest schema arity).")
        .def_prop_ro("num_objects", [](const PyExpansion& e) { return e.ref.suite ? e.ref.suite->max_objects() : e.ref.core->task->num_objects(); },
                     "The most objects of an instance of the table or suite (the columns of rl.prefix_masks).")
        .def_prop_ro("num_schemas", [](const PyExpansion& e) { return e.ref.suite ? e.ref.suite->max_schemas() : e.ref.core->task->num_schemas(); },
                     "Action schemas of the table, the most of any domain of a suite (the columns of rl.schema_masks).")
        .def_prop_ro("table", [](const PyExpansion& e) { return SuiteArg(e.ref.obj); },
                     "The suite, table or Task the expansion was made over.")
        .def_prop_ro("task_ids", [](const PyExpansion& expansion) {
            std::vector<i32> ids(expansion.flat.rows);
            for (u64 row = 0; row < expansion.flat.rows; ++row)
                ids[row] = static_cast<i32>(expansion.instance_of_state(row));
            return ids;
        }, "Owned source instance IDs, one per expanded state, including rows without actions.")
        .def_prop_ro("overflow", [](const PyExpansion& e) {
            return e.flat.generated > e.flat.capacity || e.flat.words_needed > e.flat.words;
        },
                     "Whether some successor was not written: generated > capacity or words_needed > words. Expand "
                     "again with a larger capacity or wider rows.")
        .def_prop_ro("framework", [](const PyExpansion& e) { return framework_name(e.fw); },
                     "The framework of the arrays: 'numpy', 'torch' or 'jax'.")
        .def_prop_ro("padded", [](const PyExpansion& e) -> Arg<std::optional<PaddedResult>> {
            if (!e.padded)
                return nb::none();
            return nb::cast(*e.padded);
        }, "The padded view, if expand() was called with k")
        .def("pad",
             [](const PyExpansion& e, IntArg k_in) {
                 const std::optional<u32> k = opt_int_arg<u32>(k_in, "k", 1);
                 return make_padded(e.flat, k ? *k : auto_k(e.flat), e.fw, e.enc);
             },
             "k"_a = nb::none(), "The padded [N, k] view (None: k is the next power of two at or above the largest count).")
        .def("action",
             [](const PyExpansion& e, IntArg j_in) {
                 const u64 j = int_arg<u64>(j_in, "row");
                 if (j >= e.flat.valid())
                     throw nb::index_error("mymyr: successor row out of range");
                 const i32* b = e.flat.at<i32>(e.flat.off_binding) + j * e.flat.label_width;
                 const u32 s = static_cast<u32>(e.flat.at<i32>(e.flat.off_schema)[j]);
                 const u32 inst = e.instance_of_state(static_cast<u64>(e.flat.at<i32>(e.flat.off_parent)[j]));
                 const Owner o = e.ref.owner(inst);
                 return make_label(o, s, b, o.core->data->schemas[s].arity());
             },
             "row"_a, "The Action (label) of flat row j (of its parent's instance).")
        .def("actions",
             [](nb::pointer_and_handle<PyExpansion> self, IntArg i_in) {
                 const u64 i = int_arg<u64>(i_in, "state");
                 const PyExpansion& e = *self.p;
                 if (i >= e.flat.rows)
                     throw nb::index_error("mymyr: state index out of range");
                 const i32* off = e.flat.at<i32>(e.flat.off_offsets);
                 nb::typed<nb::list, PyAction> out{nb::list()};
                 for (i64 j = off[i]; j < off[i + 1] && static_cast<u64>(j) < e.flat.valid(); ++j)
                     out.append(self.h.attr("action")(j));
                 return out;
             },
             "state"_a, "The Actions of state i's successors, in order.")
        .def("__len__", [](const PyExpansion& e) { return e.flat.valid(); })
        .def("__repr__", &words_repr);

    m.def("expand", &expand, "table"_a, "states"_a, "task_ids"_a = nb::none(), nb::kw_only(), "capacity"_a = nb::none(),
          "words"_a = nb::none(), "k"_a = nb::none(), "goal"_a = false, "derived"_a = false, "canonical_order"_a = true, "witness_pruning"_a = false,
          "pool"_a = nb::none(), "threads"_a = 1, "framework"_a = nb::none(), "validate"_a = true,
          "stream"_a = nb::none(), "ctx"_a = nb::none(), "hashes"_a = false, "noops"_a = false, "drop_noops"_a = false,
          "costs"_a = false, "Expands a batch of states [N, W] (see mymyr.rl.expand).");
    m.def("expand_into", &expand_into, "table"_a, "states"_a, "task_ids"_a = nb::none(), nb::kw_only(),
          "succ"_a = nb::none(), "parent"_a = nb::none(), "schema"_a = nb::none(), "binding"_a = nb::none(),
          "goal"_a = nb::none(), "derived"_a = nb::none(), "offsets"_a = nb::none(), "canonical_order"_a = true, "witness_pruning"_a = false,
          "pool"_a = nb::none(), "validate"_a = true, "stream"_a = nb::none(), "ctx"_a = nb::none(),
          "status"_a = nb::none(), "row_count"_a = nb::none(), "succ_hash"_a = nb::none(), "noop"_a = nb::none(), "index"_a = nb::none(), "drop_noops"_a = false, "Destination-passing expand into caller arrays (see mymyr.rl.expand_into).");
    m.def(
        "applicable_schemas",
        [](SuiteArg table, StatesLike states, TaskIdsArg task_ids, PoolArg pool) {
            if (device_masks({states, task_ids}))
                return ArrayOut(device_hooks().masks(
                    {MaskKind::Schemas, table, states, task_ids, nb::none(), nb::none(), nb::none(), nb::none()}));
            const SuiteRef ref = suite_of(table);
            StateBatch in = import_table_states(states, *ref.suite);
            const TaskIds ids(task_ids, in, *ref.suite);
            PyPool* p = pool_arg(pool);
            const u32 S = ref.suite->max_actions();
            auto block = Block::make(std::max<u64>(1, in.view.rows * S));
            {
                nb::gil_scoped_release release;
                rl::schema_masks(*ref.suite, in.view, ids.ptr, reinterpret_cast<u8*>(block->data()), p ? p->pool.get() : nullptr);
            }
            return row_array(block, rl::DType::Bool, {static_cast<i64>(in.view.rows), S}, in);
        },
        "table"_a, "states"_a, "task_ids"_a = nb::none(), nb::kw_only(), "pool"_a = nb::none(),
        "Applicable schemas [N, S] bool without an expansion. A schema is true iff an applicable full binding exists; "
        "S is the table's maximum schema count, with zero padding for smaller domains. On CUDA arrays it runs on "
        "their device.");
    m.def(
        "applicable_objects",
        [](SuiteArg table, StatesLike states, Arg<std::variant<int, ann::ArrayLike>> schema,
           ArrayArg prefix, IntArg depth_in, TaskIdsArg task_ids, SizeArg num_objects, PoolArg pool) {
            if (device_masks({states, task_ids, schema, prefix}))
                return ArrayOut(device_hooks().masks(
                    {MaskKind::Objects, table, states, task_ids, schema, prefix, depth_in, num_objects}));
            const SuiteRef ref = suite_of(table);
            const u32 depth = int_arg<u32>(depth_in, "depth");
            const u32 O = opt_int_arg<u32>(num_objects, "num_objects").value_or(ref.suite->max_objects());
            StateBatch in = import_table_states(states, *ref.suite);
            const TaskIds ids(task_ids, in, *ref.suite);
            rlimp::Imports imports(-1, dl::k_stream_default, false);
            const MaskSchema sch(schema, in.view.rows, imports);
            rl::check_mask_depth(*ref.suite, ids.ptr, in.view.rows, sch.data, depth);
            std::vector<i64> shape;
            const i32* pre = imports.get<const i32>(prefix, "prefix", {rlimp::i32t},
                                                   {static_cast<i64>(in.view.rows), -1}, false, &shape);
            const u32 stride = shape.empty() ? 0 : static_cast<u32>(shape[1]);
            PyPool* p = pool_arg(pool);
            auto block = Block::make(std::max<u64>(1, in.view.rows * O));
            {
                nb::gil_scoped_release release;
                rl::parameter_masks(*ref.suite, in.view, ids.ptr, sch.data, pre, stride, depth,
                                    reinterpret_cast<u8*>(block->data()), O, p ? p->pool.get() : nullptr);
            }
            return row_array(block, rl::DType::Bool, {static_cast<i64>(in.view.rows), O}, in);
        },
        "table"_a, "states"_a, "schema"_a, "prefix"_a.none(), "depth"_a, "task_ids"_a = nb::none(), nb::kw_only(),
        "num_objects"_a = nb::none(), "pool"_a = nb::none(),
        "Objects extending prefix at depth to an applicable full binding, [N, O] bool without an expansion. "
        "schema is an int or int32 [N]; prefix is int32 [N, >= depth] (None at depth 0). Objects are instance-local; "
        "O defaults to the table's maximum object count. Invalid labels give zero rows; the scalar depth "
        "must be below its arity. On CUDA arrays it runs on their device.");
    m.def(
        "is_applicable",
        [](SuiteArg table, StatesLike states, Arg<std::variant<int, ann::ArrayLike>> schema, ArrayArg binding,
           TaskIdsArg task_ids, PoolArg pool) {
            if (device_masks({states, task_ids, schema, binding}))
                return ArrayOut(device_hooks().masks(
                    {MaskKind::Applicable, table, states, task_ids, schema, binding, nb::none(), nb::none()}));
            const SuiteRef ref = suite_of(table);
            StateBatch in = import_table_states(states, *ref.suite);
            const TaskIds ids(task_ids, in, *ref.suite);
            rlimp::Imports imports(-1, dl::k_stream_default, false);
            const MaskSchema sch(schema, in.view.rows, imports);
            std::vector<i64> shape;
            const i32* bind = imports.get<const i32>(binding, "binding", {rlimp::i32t},
                                                    {static_cast<i64>(in.view.rows), -1}, false, &shape);
            if (binding.is_none())
                throw nb::type_error("mymyr: binding must be an int32 array [N, L]");
            PyPool* p = pool_arg(pool);
            auto block = Block::make(std::max<u64>(1, in.view.rows));
            {
                nb::gil_scoped_release release;
                rl::is_applicable(*ref.suite, in.view, ids.ptr, sch.data, bind, static_cast<u32>(shape[1]),
                                  reinterpret_cast<u8*>(block->data()), p ? p->pool.get() : nullptr);
            }
            return row_array(block, rl::DType::Bool, {static_cast<i64>(in.view.rows)}, in);
        },
        "table"_a, "states"_a, "schema"_a, "binding"_a, "task_ids"_a = nb::none(), nb::kw_only(), "pool"_a = nb::none(),
        "Full-label applicability [N] bool without an expansion, including numeric effect applicability. "
        "schema is an int or int32 [N]; binding is int32 [N, L], with instance-local objects and ignored padding "
        "past the schema's arity. L below a valid selected schema's arity raises ValueError. "
        "Invalid labels are false. On CUDA arrays it runs on their device.");
    m.def(
        "random_walks",
        [](TaskArg task, IntArg steps_in, IntArg episode_in, IntArg seed_in, bool canonical, bool witness) {
            const u64 steps = int_arg<u64>(steps_in, "steps");
            const u64 episode = int_arg<u64>(episode_in, "episode");
            const u64 seed = int_arg<u64>(seed_in, "seed");
            Owner o = owner_of(task);
            rl::WalkStats st;
            {
                nb::gil_scoped_release release;
                st = rl::random_walks(*o.core->task, steps, episode, seed, expand_options(canonical, witness, true));
            }
            nb::typed<nb::dict, std::string, int> d{nb::dict()};
            d["steps"] = st.steps;
            d["successors"] = st.successors;
            d["dead_ends"] = st.dead_ends;
            d["goals"] = st.goals;
            return d;
        },
        "task"_a, "steps"_a, "episode"_a = 50, "seed"_a = 0, nb::kw_only(), "canonical_order"_a = true, "witness_pruning"_a = false,
        "Native random walks (one call): expand, move to a uniformly random successor, restart at a dead end and after "
        "`episode` steps (0: only at a dead end).");
    m.def(
        "successor_bounds",
        [](SuiteArg table) {
            const SuiteRef ref = suite_of(table);
            const u32 n = ref.suite->size();
            std::vector<u64> out(n);
            {
                nb::gil_scoped_release release;
                for (u32 g = 0; g < n; ++g)
                {
                    // of a probabilistic task: the determinization reaches what any outcome reaches, and the successors
                    // are those of the actions, its first schemas
                    const Task& task = *ref.suite->task(g);
                    const u32 actions = task.num_actions();
                    const bool probabilistic = task.is_probabilistic();
                    heuristics::GroundingStats stats;
                    const auto relaxed = heuristics::RelaxedTask::build(task, {}, &stats, {.every_outcome = true});
                    if (!relaxed)
                        throw std::invalid_argument("mymyr: the successor bound of instance " + std::to_string(g) +
                                                    " needs a grounding beyond the budget (" + stats.reason + ")");
                    out[g] = stats.ground_actions;
                    if (probabilistic)
                    {
                        out[g] = 0;
                        for (u32 a = 0; a < relaxed->num_ground_actions(); ++a)
                            out[g] += relaxed->ground_action_label(a).schema.v < actions;
                    }
                }
            }
            return out;
        },
        "table"_a,
        "Per instance, an upper bound of the successor count of every state reachable from its initial state: the "
        "number of its delete-relaxed reachable ground actions (every applicable ground action of a reachable state is "
        "one of them; negative literals, deletes and numeric conditions are relaxed, static literals are exact). "
        "Grounds each instance once; raises ValueError when an instance's grounding exceeds the relaxation budget.");

    m.def("_visited_capacity", [](Arg<std::variant<bool, int>> value, SizeArg max_steps) {
        return visited_capacity_arg(value, opt_int_arg<u32>(max_steps, "max_steps", 1).value_or(0));
    }, "value"_a, "max_steps"_a = nb::none(),
       "Resolve and validate an episode visited-table capacity; max_steps is the largest step limit.");

    m.def("_random_successors", [](std::uint64_t seed, std::uint64_t draw,
                                   nb::ndarray<const i32, nb::ndim<1>, nb::c_contig, nb::device::cpu> counts,
                                   nb::ndarray<i64, nb::ndim<1>, nb::c_contig, nb::device::cpu> out,
                                   std::uint64_t first_env) {
        if (out.shape(0) != counts.shape(0))
            throw nb::value_error("mymyr: the successor indices need one entry per count");
        for (std::size_t i = 0; i < counts.shape(0); ++i)
        {
            const i32 c = counts.data()[i];
            out.data()[i] = c > 0 ? rl::rng::successor_index(seed, first_env + i, draw, static_cast<u32>(c)) : -1;
        }
    }, "seed"_a, "draw"_a, "counts"_a, "out"_a.noconvert(), "first_env"_a = 0,
       "The successor a random policy takes in row i, the env first_env + i, among counts[i] at its draw `draw` (-1: "
       "no successor), written into out [N].");

    m.def("_instance_thresholds", [](IntArg instances_in, ArrayArg weights) {
        const u32 instances = int_arg<u32>(instances_in, "num_instances", 1, 0x7FFFFFFF);
        auto table = std::make_shared<std::vector<u32>>();
        if (weights.is_none())
            *table = rl::uniform_thresholds(instances);
        else
        {
            const auto w = nb::cast<nb::ndarray<nb::ro, nb::c_contig, nb::device::cpu>>(weights);
            const bool f64 = w.dtype() == nb::dtype<double>();
            if (!f64 && w.dtype() != nb::dtype<float>())
                throw nb::type_error("mymyr: instance weights must be float32 or float64");
            if (w.ndim() != 1 || w.shape(0) != instances)
                throw nb::value_error("mymyr: instance weights need one value per instance");
            table->resize(instances);
            rl::instance_thresholds(w.data(), f64, instances, table->data());
        }
        return table_array(std::move(table));
    }, "num_instances"_a, "weights"_a = nb::none(),
       "The table of an instance distribution (rl/sampling.hpp), uint32 [num_instances]: of float32 or float64 "
       "weights, or of equal ones (None).");

    // --- CpuEnvPool
    using OptArray = Arg<std::optional<ann::Any>>;
    auto opt = [](bool present, auto&& make) -> OptArray {
        if (!present)
            return nb::none();
        return make();
    };
    nb::class_<PyPoolBatch>(m, "PoolBatch",
                            "The results of a CpuEnvPool call: arrays of B rows in the order of their env ids "
                            "(zero-copy, read-only views in the pool's framework). Reward, truncation, invalid and "
                            "action labels are None after a reset; goal and termination describe its initial states. "
                            "Once the batch and every array taken from it are dropped, its memory goes back to "
                            "the pool for later results (CpuEnvPool::recycle).")
        .def_prop_ro("rows", [](const PyPoolBatch& p) { return p.b->rows; },
                     "The number of environments in the batch.")
        .def_prop_ro("words", [](const PyPoolBatch& p) { return p.b->words; },
                     "Atom words of the rows: the pool's words, or the widest instance's among the batch's envs.")
        .def_prop_ro("row_words", [](const PyPoolBatch& p) { return p.b->row_words(); }, "words + numeric_words.")
        .def_prop_ro("stepped", &PyPoolBatch::stepped, "Whether these are step results (False: a reset's).")
        .def_prop_ro("env_ids", [](const PyPoolBatch& p) {
            return ArrayOut(p.array(p.b->env_ids, rl::DType::I32, {p.rows()}));
        }, "[B] int32 env ids")
        .def_prop_ro("states", [](const PyPoolBatch& p) {
            return ArrayOut(p.array(p.b->states, rl::DType::U64, {p.rows(), static_cast<i64>(p.b->row_words())}, true));
        }, "[B, row_words] the states after the step (and the autoreset)")
        .def_prop_ro("task_ids", [](const PyPoolBatch& p) {
            return ArrayOut(p.array(p.b->task_ids, rl::DType::I32, {p.rows()}));
        }, "[B] int32 the envs' instances")
        .def_prop_ro("count", [](const PyPoolBatch& p) {
            return ArrayOut(p.array(p.b->count, rl::DType::I32, {p.rows()}));
        }, "[B] int32 successor counts of the states")
        .def_prop_ro("steps", [](const PyPoolBatch& p) {
            return ArrayOut(p.array(p.b->steps, rl::DType::I32, {p.rows()}));
        }, "[B] int32 the episodes' step counts")
        .def_prop_ro("episode_return", [](const PyPoolBatch& p) {
            return ArrayOut(p.array(p.b->episode_return, rl::DType::F32, {p.rows()}));
        }, "[B] float32 the sums of the episodes' rewards (0 where an episode starts)")
        .def_prop_ro("episode_cost", [opt](const PyPoolBatch& p) {
            return opt(p.b->costs, [&] { return p.array(p.b->episode_cost, rl::DType::F32, {p.rows()}); });
        }, "[B] float32 the sums of the episodes' step costs (0 where an episode starts; pools with costs=True), else None")
        .def_prop_ro("goal_pos", [opt](const PyPoolBatch& p) {
            return opt(p.b->goals, [&] {
                return p.array(p.b->goal_pos, rl::DType::U64, {p.rows(), static_cast<i64>(p.b->words)}, true);
            });
        }, "[B, words] per-env goal masks (pools with goals=True), else None")
        .def_prop_ro("goal_neg", [opt](const PyPoolBatch& p) {
            return opt(p.b->goals, [&] {
                return p.array(p.b->goal_neg, rl::DType::U64, {p.rows(), static_cast<i64>(p.b->words)}, true);
            });
        }, "[B, words] per-env goal masks (pools with goals=True), else None")
        .def_prop_ro("reward", [opt](const PyPoolBatch& p) {
            return opt(p.stepped(), [&] { return p.array(p.b->reward, rl::DType::F32, {p.rows()}); });
        }, "[B] float32 (None after a reset)")
        .def_prop_ro("terminated", [](const PyPoolBatch& p) {
            return ArrayOut(p.array(p.b->terminated, rl::DType::Bool, {p.rows()}));
        }, "[B] bool: terminal reached states (initial states after a reset)")
        .def_prop_ro("truncated", [opt](const PyPoolBatch& p) {
            return opt(p.stepped(), [&] { return p.array(p.b->truncated, rl::DType::Bool, {p.rows()}); });
        }, "[B] bool (None after a reset)")
        .def_prop_ro("revisited", [opt](const PyPoolBatch& p) {
            return opt(p.stepped(), [&] { return p.array(p.b->revisited, rl::DType::Bool, {p.rows()}); });
        }, "Whether each reached state was visited earlier in its episode (False with tracking disabled).")
        .def_prop_ro("invalid", [opt](const PyPoolBatch& p) {
            return opt(p.stepped(), [&] { return p.array(p.b->invalid, rl::DType::Bool, {p.rows()}); });
        }, "[B] bool: the given action was outside [0, count) (None after a reset)")
        .def_prop_ro("goal", [](const PyPoolBatch& p) {
            return ArrayOut(p.array(p.b->goal, rl::DType::Bool, {p.rows()}));
        }, "[B] bool: the reached state is a goal state (initial state after a reset)")
        .def_prop_ro("at_goal", [](const PyPoolBatch& p) {
            return ArrayOut(p.array(p.b->at_goal, rl::DType::Bool, {p.rows()}));
        }, "[B] bool: the observed state (states) is a goal: after a step, the autoreset's state where the env "
           "restarted (the next step absorbs it)")
        .def_prop_ro("final_states", [opt](const PyPoolBatch& p) {
            return opt(p.stepped(), [&] {
                return p.array(p.b->final_states, rl::DType::U64, {p.rows(), static_cast<i64>(p.b->row_words())}, true);
            });
        }, "[B, row_words] the states the steps reached, before the autoreset (None after a reset)")
        .def_prop_ro("outcome", [opt](const PyPoolBatch& p) {
            return opt(p.stepped(), [&] { return p.array(p.b->outcome, rl::DType::U8, {p.rows()}); });
        }, "[B] uint8: how the steps ended their episodes (rl.Outcome; 0: not; None after a reset)")
        .def_prop_ro("final_task_ids", [opt](const PyPoolBatch& p) {
            return opt(p.stepped(), [&] { return p.array(p.b->final_task_ids, rl::DType::I32, {p.rows()}); });
        }, "[B] int32 the instances the steps were taken in, before the autoreset (None after a reset)")
        .def_prop_ro("final_steps", [opt](const PyPoolBatch& p) {
            return opt(p.stepped(), [&] { return p.array(p.b->final_steps, rl::DType::I32, {p.rows()}); });
        }, "[B] int32 the episodes' steps, these included, before the autoreset (None after a reset)")
        .def_prop_ro("final_return", [opt](const PyPoolBatch& p) {
            return opt(p.stepped(), [&] { return p.array(p.b->final_return, rl::DType::F32, {p.rows()}); });
        }, "[B] float32 the sums of the episodes' rewards, these steps' included, before the autoreset (None after a "
           "reset)")
        .def_prop_ro("start_ids", [opt](const PyPoolBatch& p) {
            return opt(!p.b->start_ids.empty(), [&] { return p.array(p.b->start_ids, rl::DType::I32, {p.rows()}); });
        }, "[B] int32 the entries of the bank of starts that the envs' episodes began from (None without a bank)")
        .def_prop_ro("start_length", [opt](const PyPoolBatch& p) {
            return opt(!p.b->start_length.empty(),
                       [&] { return p.array(p.b->start_length, rl::DType::I32, {p.rows()}); });
        }, "[B] int32 the lengths of those entries, as they were when the episodes began (None without a bank)")
        .def_prop_ro("final_start_ids", [opt](const PyPoolBatch& p) {
            return opt(!p.b->final_start_ids.empty(),
                       [&] { return p.array(p.b->final_start_ids, rl::DType::I32, {p.rows()}); });
        }, "[B] int32 start_ids of the episodes the steps were taken in, before the autoreset (None after a reset and "
           "without a bank of starts)")
        .def_prop_ro("final_start_length", [opt](const PyPoolBatch& p) {
            return opt(!p.b->final_start_length.empty(),
                       [&] { return p.array(p.b->final_start_length, rl::DType::I32, {p.rows()}); });
        }, "[B] int32 start_length of those episodes (None after a reset and without a bank of starts)")
        .def_prop_ro("cost", [opt](const PyPoolBatch& p) {
            return opt(p.stepped() && p.b->costs, [&] { return p.array(p.b->cost, rl::DType::F32, {p.rows()}); });
        }, "[B] float32 the costs of the actions, 0 for no move (pools with costs=True), else None (after a reset, too)")
        .def_prop_ro("final_cost", [opt](const PyPoolBatch& p) {
            return opt(p.stepped() && p.b->costs, [&] { return p.array(p.b->final_cost, rl::DType::F32, {p.rows()}); });
        }, "[B] float32 the sums of the episodes' step costs, these steps' included, before the autoreset (pools with "
           "costs=True), else None (after a reset, too)")
        .def_prop_ro("drawn", [opt](const PyPoolBatch& p) {
            return opt(!p.b->drawn.empty(), [&] { return p.array(p.b->drawn, rl::DType::I32, {p.rows()}); });
        }, "[B] int32 of a probabilistic task: the outcome of the row's action that the step drew (-1: no move); None "
           "after a reset and for deterministic tasks")
        .def_prop_ro("schema", [opt](const PyPoolBatch& p) {
            return opt(p.stepped(), [&] { return p.array(p.b->schema, rl::DType::I32, {p.rows()}); });
        }, "[B] int32 the actions' schemas (-1: no move; None after a reset)")
        .def_prop_ro("binding", [opt](const PyPoolBatch& p) {
            return opt(p.stepped(), [&] {
                return p.array(p.b->binding, rl::DType::I32, {p.rows(), static_cast<i64>(p.b->label_width)});
            });
        }, "[B, label_width] int32 the actions' objects (-1 padding; None after a reset)")
        .def("__len__", [](const PyPoolBatch& p) { return p.b->rows; })
        .def("__repr__", [](const PyPoolBatch& p) {
            return "PoolBatch(rows=" + std::to_string(p.b->rows) + (p.stepped() ? ", step" : ", reset") + ")";
        });

    nb::class_<PyCpuPool>(
        m, "CpuEnvPool",
        "EnvPool-style asynchronous environments on the CPU: num_envs envs over a "
        "table or a suite, stepped by worker threads. send(env_ids, actions) enqueues a step of some envs and returns at once; "
        "recv() returns the oldest sends' results in send order. An env's step is the host env's (rl::HostEnv): the "
        "same semantics and RNG streams (env id = the env's index), so results do not depend on the thread count or "
        "the order of sends. Every method may be called from any number of Python threads at once (the calls release "
        "the thread state while they wait).")
        .def(
            "__init__",
            [](PyCpuPool* self, SuiteArg table, IntArg num_envs_in, IntArg threads_in, bool goals, IntArg seed_in,
               Arg<ann::StepLimits> max_steps, f32 step_reward, f32 goal_reward, Arg<ann::DeadEnd> dead_end,
               f32 dead_end_reward, bool dead_end_terminal, bool autoreset, bool canonical, bool witness, FrameworkArg framework, SizeArg words_in,
               Arg<ann::SamplerArg> sampler, Arg<std::variant<bool, int>> track_visited, IntArg first_env_in,
               bool costs, Arg<ann::ActionSpace> actions, Arg<int> starts) {
                const std::string action_space = nb::cast<std::string>(actions);
                if (action_space != "index" && action_space != "label")
                    throw nb::value_error("mymyr: actions must be 'index' or 'label'");
                const u32 num_envs = int_arg<u32>(num_envs_in, "num_envs", 1, 0x7FFFFFFF);
                // the env ids are 32-bit RNG streams
                const u64 first_env = int_arg<u64>(first_env_in, "first_env", 0, (u64{1} << 32) - num_envs);
                const std::optional<u32> words = opt_int_arg<u32>(words_in, "words", 1);
                const u32 threads = threads_arg(threads_in);
                const u64 seed = int_arg<u64>(seed_in, "seed");
                SuiteRef ref = suite_of(table);
                rl::EnvConfig c;
                c.seed = seed;
                c.max_steps = step_limits_arg(max_steps, ref.suite->size(), "CpuEnvPool");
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
                rl::PoolOptions o;
                o.visited_capacity = visited_capacity_arg(track_visited, c.largest_limit());
                o.threads = threads;
                o.goals = goals;
                o.words = words.value_or(0);
                o.first_env = first_env;
                const Framework fw = framework.is_none() ? Framework::Numpy : parse_framework(framework, nb::none());
                c.starts = opt_int_arg<u32>(starts, "starts", 1, u32{0x7fffffff}).value_or(0);
                auto [thresholds, sampler_obj] =
                    pool_sampling(sampler, c.starts ? c.starts : ref.suite->size(), c.starts != 0);
                c.instance_thresholds = std::move(thresholds);
                new (self) PyCpuPool(std::move(ref), c, num_envs, o, fw, std::move(sampler_obj));
            },
            "table"_a, "num_envs"_a, nb::kw_only(), "threads"_a = 1, "goals"_a = false, "seed"_a = 0, "max_steps"_a = nb::none(),
            "step_reward"_a = 0.0f, "goal_reward"_a = 1.0f, "dead_end"_a = "no_successors", "dead_end_reward"_a = 0.0f,
            "dead_end_terminal"_a = true, "autoreset"_a = true, "canonical_order"_a = true, "witness_pruning"_a = false,
            "framework"_a = nb::none(), "words"_a = nb::none(), "sampler"_a.none() = "auto", "track_visited"_a = false,
            "first_env"_a = 0, "costs"_a = false, "actions"_a = "index", "starts"_a = nb::none(),
            "starts=B (goals=True only): the pool has a bank of B starts (set_starts), each a state with its instance "
            "and goal, which begins as the instances' own problems (entry k: instance k modulo num_instances); resets "
            "and autoresets then draw entries of the bank (sampler and set_instance_weights are over the B entries), "
            "reset takes start_ids and the steps next_start_ids instead of task_ids and next_task_ids. "
            "actions \"label\": send and step take actions=(schema, binding), integer arrays [n] and [n, L] with L at "
            "least label_width, apply them without an expansion, and count is 0/1 (whether an applicable action "
            "exists); there is no random policy. A label that does not apply does not move the env and sets invalid. "
            "threads 0: the hardware's; max_steps: the steps after which an episode is truncated, one limit or one per "
            "instance; goals: per-env goal masks (the step's goal test is then the mask test); the "
            "results come as `framework` arrays (None: NumPy). sampler (\"auto\" and \"uniform\": uniform, or an "
            "rl.InstanceSampler) places every env in a sampled instance and restarts it in its next one on each reset "
            "without task_ids and each autoreset without next_task_ids: the draw of the seed, the env id and the "
            "env's reset counter, the draws of a torch BatchedEnv with the same seed and sampler. sampler=None starts "
            "every env at instance 0 and keeps its instance unless reset or next_task_ids name one. A batch's rows are "
            "as wide as the widest instance among its envs (after a step: their instances and those they autoreset "
            "into), so a step costs each env's own instance width; "
            "words fixes the width of every batch instead (at least table.words). first_env: env e's RNG stream "
            "(successor and instance draws) is first_env + e, as row e of a BatchedEnv or JAX Env with that first_env "
            "(the env ids of calls stay 0 .. num_envs - 1). costs: the steps have costs, the task's action costs "
            "(PoolBatch.cost, final_cost and episode_cost), as those of a torch BatchedEnv with costs=True. Of probabilistic "
            "tasks the actions are the task's and every move draws its outcome (PoolBatch.drawn) from (seed, env id, "
            "draw counter).")
        .def_prop_ro("table", [](const PyCpuPool& p) { return SuiteArg(p.ref().obj); },
                     "The TaskTable or TaskSuite the environments run on.")
        .def_prop_ro("num_instances", [](const PyCpuPool& p) { return p.ref().suite->size(); },
                     "The number of instances an episode can start in (task ids 0 .. num_instances - 1).")
        .def_prop_ro("fingerprint", [](const PyCpuPool& p) { return p.ref().suite->fingerprint(); },
                     "The fingerprint of the instances (rl.TaskTable.fingerprint, rl.TaskSuite.fingerprint).")
        .def_prop_ro("visited_capacity", [](const PyCpuPool& p) { return p.pool().visited_capacity(); },
                     "Slots per visited table, or zero with tracking disabled.")
        .def_prop_ro("visited_status", [opt](const PyCpuPool& p) {
            return opt(p.pool().visited_capacity() != 0, [&] { return p.visited_status(); });
        }, "[num_envs] int32 sticky overflow status, a copy that may be taken while steps run: bit 0 means that an "
           "episode of the environment exceeded its table's load limit (None with tracking disabled).")
        .def("clear_visited", [](PyCpuPool& p, TaskIdsArg env_ids) { p.clear_visited(env_ids); },
             "env_ids"_a = nb::none(), "Clear selected idle environments' tables and insert their current states.")
        .def_prop_ro("num_envs", [](const PyCpuPool& p) { return p.pool().num_envs(); },
                     "The number of environments.")
        .def_prop_ro("first_env", [](const PyCpuPool& p) { return p.pool().first_env(); },
                     "The env id of env 0 (env e draws as env first_env + e).")
        .def_prop_ro("env_ids", [](const PyCpuPool& p) { return ArrayOut(p.env_ids()); },
                     "[num_envs] the ids of the environments' random streams, first_env + e: what segment_sample and "
                     "her_relabel take as env_ids for draws per environment (int64; uint32 for a JAX pool). The "
                     "env_ids of the pool's calls and of PoolBatch are not these but the indices 0 .. num_envs - 1, so "
                     "the ids of the rows of a batch are env_ids[batch.env_ids].")
        .def_prop_ro("threads", [](const PyCpuPool& p) { return p.pool().threads(); },
                     "The worker threads of a step.")
        .def_prop_ro("goals", [](const PyCpuPool& p) { return p.pool().goals(); },
                     "Whether every environment has its own goal (goals=True: PoolBatch.goal_pos and goal_neg).")
        .def_prop_ro(
            "words",
            [](const PyCpuPool& p) -> std::optional<u32> {
                if (p.pool().words() == 0)
                    return std::nullopt;
                return p.pool().words();
            },
            "The fixed atom words of every batch's rows (words=), or None: each batch has its own (PoolBatch.words).")
        .def_prop_ro("numeric_words", [](const PyCpuPool& p) { return p.pool().numeric_words(); },
                     "Numeric words per state row (0 for classical tables).")
        .def_prop_ro("row_words",
                     [](const PyCpuPool& p) { return p.ref().suite->words() + p.ref().suite->numeric_words(); },
                     "Words per state row of a snapshot: the atom words of the widest instance, then the numeric words "
                     "(the rows of a batch may be narrower).")
        .def_prop_ro("label_width", [](const PyCpuPool& p) { return p.pool().label_width(); },
                     "Binding objects per action label (the largest schema arity).")
        .def_prop_ro("framework", [](const PyCpuPool& p) { return framework_name(p.framework()); },
                     "The framework of the batches' arrays: 'numpy', 'torch' or 'jax'.")
        .def_prop_ro("sampler", [](PyCpuPool& p) { return Arg<ann::Sampler>(p.sampler()); },
                     "The rl.InstanceSampler of resets and later sends, their distribution as it is now (None: instances "
                     "are kept). Read-only: set_instance_weights changes the distribution.")
        .def("set_instance_weights", [](PyCpuPool& p, ArrayArg weights) { p.set_instance_weights(weights); },
             "weights"_a,
             "New weights [num_instances] for the instances that resets and autoresets draw: finite, not negative, not all "
             "zero (else ValueError, and the distribution before stays). They apply to the resets and sends after the call; "
             "a step in flight draws from the distribution it was sent with. The running episodes, the seed and the reset "
             "counters stay. ValueError for a pool with sampler=None; over one instance the weight is only checked.")
        .def_prop_ro("seed", [](const PyCpuPool& p) { return p.pool().seed(); },
                     "The seed of the environments' random streams (the random policy's successors and the instance "
                     "draws).")
        .def_prop_ro("max_steps", [](const PyCpuPool& p) { return step_limits_value(p.pool().config().max_steps); },
                     "The steps after which an episode is truncated: an int, int32 [num_instances] for limits per "
                     "instance, or None (never).")
        .def_prop_ro("dead_end", [](const PyCpuPool& p) { return std::string(dead_end_name(p.pool().config().dead_end)); },
                     "Which states are dead ends: 'no_successors' or 'none'.")
        .def_prop_ro("costs", [](const PyCpuPool& p) { return p.pool().config().costs; }, "Whether the steps have costs.")
        .def_prop_ro("autoreset", [](const PyCpuPool& p) { return p.pool().config().autoreset; },
                     "Whether an ending step resets its environment within the step.")
        .def_prop_ro("actions", [](const PyCpuPool& p) {
            return p.pool().config().actions == rl::ActionSpace::Label ? "label" : "index";
        }, "How actions are given: 'index' (successor indices) or 'label' ((schema, binding) pairs).")
        .def_prop_ro("canonical_order", [](const PyCpuPool& p) { return p.pool().config().canonical_order; },
                     "Whether successors come in canonical order (schema, then binding).")
        .def_prop_ro("witness_pruning", [](const PyCpuPool& p) { return p.pool().config().witness_pruning; },
                     "Whether bindings are enumerated with witness pruning.")
        .def_prop_ro("pending", [](const PyCpuPool& p) { return p.pool().pending(); }, "Sends not yet received.")
        .def(
            "reset",
            [](PyCpuPool& p, TaskIdsArg env_ids, TaskIdsArg task_ids, ArrayArg goal_pos, ArrayArg goal_neg,
               TaskIdsArg start_ids) { return p.reset(env_ids, task_ids, goal_pos, goal_neg, start_ids); },
            "env_ids"_a = nb::none(), "task_ids"_a = nb::none(), nb::kw_only(), "goal_pos"_a = nb::none(),
            "goal_neg"_a = nb::none(), "start_ids"_a = nb::none(),
            "Resets envs env_ids [n] (None: every env) into instances task_ids [n] (None: sampled ones, or their "
            "current ones with sampler=None), with "
            "goal masks goal_pos / goal_neg [n, W] (W at least each env's instance words; None: their instances' "
            "goals; goals=True pools only); returns their observations. Draw counters are kept. Raises if one of them "
            "has a step in flight. With a bank of starts, start_ids [n] names the entries (None: sampled ones, or the "
            "envs' current ones) and task_ids is refused.")
        .def("set_starts", [](PyCpuPool& p, Arg<ann::Starts> starts, ArrayArg mask) { p.set_starts(starts, mask); },
             "starts"_a, "mask"_a = nb::none(),
             "Writes starts (a mymyr.rl.Starts of host arrays with num_starts rows) into the bank (starts=): entry k "
             "takes the state, instance, goal and length of row k where valid[k] and mask[k] (None: all). Resets and "
             "sends after the call read the new entries; a step in flight reads those it was sent with, and no env has "
             "to be idle. Running episodes are untouched. ValueError, and nothing changes, for a task id outside the "
             "table or a state or goal with slots its instance does not have.")
        .def_prop_ro("num_starts", [](const PyCpuPool& p) { return p.num_starts(); },
                     "The entries of the bank of starts (0: no bank).")
        .def(
            "snapshot",
            [](const PyCpuPool& p) { return Arg<ann::EnvSnapshot>(state_helper("pool_snapshot")(nb::find(p))); },
            "A copy of the state of every environment, a mymyr.rl.EnvSnapshot of NumPy arrays: rows, counters, goals, "
            "visited tables and the episodes' records. Not in it: the seed and the instance weights. ValueError while "
            "an environment has a step in flight.")
        .def(
            "restore",
            [](PyCpuPool& p, Arg<ann::EnvSnapshot> snapshot, TaskIdsArg env_ids, TaskIdsArg index, bool rng) {
                return nb::cast<PyPoolBatch>(state_helper("pool_restore")(nb::find(p), snapshot, env_ids, index, rng));
            },
            "snapshot"_a, "env_ids"_a = nb::none(), nb::kw_only(), "index"_a = nb::none(), "rng"_a = true,
            "Environments env_ids [n] (None: every one) continue from rows index [n] of the snapshot (None: env e from "
            "row e; the snapshot then has a row for each) and return their observations, as reset does. The snapshot "
            "may be of another pool over the same tasks with the same options and any number of environments. An "
            "environment keeps its seed and its id, so two that continue from one row draw different random actions "
            "and instances; rng=False keeps the present draw counters too, so that repeated rollouts from one snapshot "
            "differ from each other. ValueError, and nothing changes, for a snapshot of other options, a row outside "
            "it, or an environment with a step in flight.")
        .def(
            "state_dict",
            [](const PyCpuPool& p) {
                return nb::cast<ResultDict>(state_helper("pool_state_dict")(nb::find(p)));
            },
            "The state to save: a dict of new NumPy arrays by column name, without what follows from them (count, "
            "at_goal), with seed (int), instance_thresholds (uint32 [num_instances], None without sampling) and layout "
            "(a dict that says what the state fits). ValueError while an environment has a step in flight.")
        .def(
            "load_state_dict",
            [](PyCpuPool& p, Arg<ann::StateMapping> state) {
                return nb::cast<PyPoolBatch>(state_helper("pool_load_state_dict")(nb::find(p), state));
            },
            "state"_a,
            "Continues from the state_dict() of a pool with as many environments over the same tasks: every "
            "environment's state, the seed and, where the pool samples, the instance weights. Returns the "
            "observations, as reset does. Not in it: first_env and the options of the constructor. ValueError, and "
            "nothing changes, for a state of other options or while an environment has a step in flight.")
        .def("_save", [](const PyCpuPool& p) { return ResultDict(p.save()); }, "The columns of a snapshot().")
        .def("_restore", [](PyCpuPool& p, const nb::dict& columns, TaskIdsArg env_ids, ArrayArg index, bool rng) {
            return p.restore(columns, env_ids, index, rng);
        }, "columns"_a, "env_ids"_a.none(), "index"_a.none(), "rng"_a,
             "restore() of checked columns; index int64 [n] or None.")
        .def(
            "_set_env_ids",
            [](PyCpuPool& p, TaskIdsArg env_ids,
               nb::ndarray<const u32, nb::ndim<1>, nb::c_contig, nb::device::cpu> ids) {
                p.set_env_ids(env_ids, std::span<const u32>(ids.data(), ids.shape(0)));
            },
            "env_ids"_a.none(), "ids"_a,
            "RNG streams of their own for envs env_ids, their draws restarted (rl::CpuEnvPool::set_env_ids), for "
            "rl.evaluate.")
        .def(
            "_seed_envs",
            [](PyCpuPool& p, TaskIdsArg env_ids, nb::ndarray<const u64, nb::ndim<1>, nb::c_contig, nb::device::cpu> seeds,
               bool restart) { p.seed_envs(env_ids, std::span<const u64>(seeds.data(), seeds.shape(0)), restart); },
            "env_ids"_a.none(), "seeds"_a, "restart"_a,
            "RNG keys of their own for envs env_ids (rl::CpuEnvPool::set_env_seeds), for the Gymnasium environments.")
        .def("_save_starts", [](const PyCpuPool& p) { return ResultDict(p.save_starts()); },
             "The bank of starts of a state_dict() (empty without one).")
        .def("_load", [](PyCpuPool& p, const nb::dict& columns, IntArg seed, ArrayArg thresholds) {
            return p.load(columns, int_arg<u64>(seed, "seed"), thresholds);
        }, "columns"_a, "seed"_a, "thresholds"_a.none(), "load_state_dict() of checked columns.")
        .def("_thresholds", [](const PyCpuPool& p) { return Arg<ann::Any>(p.thresholds()); },
             "The distribution of the instances (of the bank's entries with a bank of starts), uint32; None without "
             "sampling.")
        .def(
            "send",
            [](PyCpuPool& p, TaskIdsArg env_ids, PoolActionsArg actions, TaskIdsArg next_task_ids,
               TaskIdsArg next_start_ids) { return p.send(env_ids, actions, next_task_ids, next_start_ids); },
            "env_ids"_a = nb::none(), "actions"_a = nb::none(), nb::kw_only(), "next_task_ids"_a = nb::none(),
            "next_start_ids"_a = nb::none(),
            "Enqueues one step of envs env_ids [n] (None: every env) and returns its ticket at once: actions [n] "
            "(int64 or int32 indices into the canonical successor order; None: the random policy; with "
            "actions=\"label\" the pair (schema [n], binding [n, L]), and None is refused), next_task_ids [n] "
            "(the instances autoresetting envs restart in; None: sampled ones, or their own with sampler=None; with a "
            "bank of starts next_start_ids [n] names the entries in their place). Raises "
            "for an unknown or repeated env id or one with a step in flight.")
        .def("recv", &PyCpuPool::recv, "min_rows"_a = 0,
             "The results of the oldest pending sends, in send order: whole sends with at least min_rows rows together "
             "(0: exactly one send). Blocks until they are done; raises if fewer rows are pending.")
        .def("recv_ticket", &PyCpuPool::recv_ticket, "ticket"_a, "The results of the send with this ticket (blocks).")
        .def(
            "step",
            [](PyCpuPool& p, TaskIdsArg env_ids, PoolActionsArg actions, TaskIdsArg next_task_ids,
               TaskIdsArg next_start_ids) { return p.step(env_ids, actions, next_task_ids, next_start_ids); },
            "env_ids"_a = nb::none(), "actions"_a = nb::none(), nb::kw_only(), "next_task_ids"_a = nb::none(),
            "next_start_ids"_a = nb::none(),
            "send + recv_ticket: one step of envs env_ids (None: every env), its results.")
        .def(
            "step_path",
            [](PyCpuPool& p, ArrayArg schema, ArrayArg binding, ArrayArg index, ArrayArg length, TaskIdsArg env_ids,
               Arg<double> gamma, TaskIdsArg next_task_ids, bool final, Arg<std::optional<ann::HostInputs>> inputs,
               TaskIdsArg next_start_ids) {
                return Arg<ann::PathStep>(p.step_path(schema, binding, index, length, env_ids, gamma, next_task_ids,
                                                      final, inputs, next_start_ids));
            },
            "schema"_a.none(), "binding"_a.none(), "index"_a.none(), "length"_a, nb::kw_only(),
            "env_ids"_a = nb::none(), "gamma"_a = 1.0, "next_task_ids"_a = nb::none(), "final"_a = false,
            "inputs"_a = nb::none(), "next_start_ids"_a = nb::none(),
            "Steps envs env_ids [n] (None: every env) along paths of actions and returns a mymyr.rl.PathStep: row i takes "
            "min(length[i], T) steps with the successor indices index[i, :] ([n, T], as the actions of step; length [n]), "
            "each a step as step() makes it, and stops after the step that ends its episode or got an inapplicable "
            "action; autoreset happens in that step. With actions=\"label\" step k of row i takes the label "
            "schema[i, k] [n, T], binding[i, k] [n, T, L] instead, and index is not read. reward is the sum of gamma^k "
            "times the reward of step k, steps the steps made. next_task_ids / next_start_ids [n]: as for step; final: "
            "with final_states. Of the actions, the arrays that the pool does not read may be None (or those of a "
            "lookahead). PathStep.batch is a PoolBatch of the observations of these envs after their paths, as reset "
            "returns them. inputs: the "
            "rl.HostInputs of the pool's input providers, which takes the batch of every step. An env without a step "
            "keeps its whole state, the providers' rows too. Only the envs whose paths go on are stepped. Raises, "
            "before any step, for an unknown or repeated env id or one with a step in flight; no other call may use "
            "these envs while this one runs.")
        .def("__repr__", [](const PyCpuPool& p) {
            return "CpuEnvPool(num_envs=" + std::to_string(p.pool().num_envs()) + ", threads=" +
                   std::to_string(p.pool().threads()) + ")";
        });

    // --- lifted goal templates
    nb::class_<PyGoalTemplates>(
        m, "GoalTemplates", nb::is_weak_referenceable(),
        "Lifted goal templates per instance (rl.lifted_goal_templates, GoalTemplates.from_conditions): conjunctions of "
        "lifted literals, largest first, packed into flat arrays (arrays()). Immutable and picklable.")
        .def_static(
            "from_conditions",
            [](SuiteArg source, ConditionLists conditions) {
                const SuiteRef r = suite_of(source);
                const u32 n = r.suite->size();
                if (nb::len(conditions) != n)
                    throw nb::value_error(("mymyr: GoalTemplates: conditions for " + std::to_string(nb::len(conditions)) +
                                           " instances, the source has " + std::to_string(n))
                                              .c_str());
                std::vector<std::vector<ConjunctiveCondition>> lists(n);
                u32 g = 0;
                for (nb::handle per : conditions)
                {
                    const PyTaskCore& core = r.core_of(g);
                    for (nb::handle h : nb::borrow<nb::sequence>(per))
                    {
                        if (!nb::isinstance<PyConjunctiveCondition>(h))
                            throw nb::type_error("mymyr: GoalTemplates: expected ConjunctiveConditions");
                        const PyConjunctiveCondition& c = *nb::inst_ptr<PyConjunctiveCondition>(h);
                        if (c.o.data.get() != core.data.get())
                            throw nb::value_error(("mymyr: GoalTemplates: a condition of instance " + std::to_string(g) +
                                                   " belongs to another task")
                                                      .c_str());
                        lists[g].push_back(*c.c);
                    }
                    ++g;
                }
                rl::GoalTemplates t = [&]
                {
                    nb::gil_scoped_release release;
                    return rl::GoalTemplates::from_conditions(r.suite, lists);
                }();
                return Arg<PyGoalTemplates>(make_templates(std::move(t), r.obj));
            },
            "source"_a, "conditions"_a,
            "Templates given as conditions: conditions[i] lists instance i's ConjunctiveConditions in match order (largest "
            "first by convention). Each needs literals, untyped variables, no numeric constraints, and either no "
            "equalities or one disequality per pair of variables (distinct; GroundCondition.lift(True) makes such "
            "a condition). Terms may be objects.")
        .def_static(
            "_restore",
            [](SuiteArg source, std::optional<TemplateOptionsDict> options, TemplateStateDict state) {
                const SuiteRef r = suite_of(source);
                rl::GoalTemplates::Arrays a;
                a.instance_offsets = bytes_array<i32>(state, "instance_offsets");
                a.template_size = bytes_array<i32>(state, "template_size");
                a.num_vars = bytes_array<i32>(state, "num_vars");
                a.distinct = bytes_array<u8>(state, "distinct");
                a.literal_offsets = bytes_array<i32>(state, "literal_offsets");
                a.predicate = bytes_array<i32>(state, "predicate");
                a.polarity = bytes_array<u8>(state, "polarity");
                a.kind = bytes_array<i32>(state, "kind");
                a.arity = bytes_array<i32>(state, "arity");
                a.terms = bytes_array<i32>(state, "terms");
                a.goal_literal = bytes_array<i32>(state, "goal_literal");
                a.max_arity = int_arg<u32>(state["max_arity"], "max_arity");
                std::optional<rl::TemplateOptions> o;
                if (options)
                {
                    const nb::dict& d = *options;
                    o = options_of(d["max_subgoals_per_size"], d["max_size"], d["max_subsets_per_size"],
                                   d["max_component_samples"], d["max_products"], d["distinct"], d["seed"]);
                }
                rl::GoalTemplates t = [&]
                {
                    nb::gil_scoped_release release;
                    return rl::GoalTemplates::from_arrays(r.suite, a, o ? &*o : nullptr);
                }();
                return Arg<PyGoalTemplates>(make_templates(std::move(t), r.obj));
            },
            "source"_a, "options"_a.none(), "state"_a)
        .def_prop_ro("source", [](const PyGoalTemplates& t) { return SuiteArg(t.source); },
                     "The TaskSuite, TaskTable, Task or TaskHandle the templates are over.")
        .def_prop_ro("words", [](const PyGoalTemplates& t) { return t.t->suite()->words(); },
                     "Padded fluent words per goal mask (at least one).")
        .def_prop_ro("num_instances", [](const PyGoalTemplates& t) { return t.t->num_instances(); }, "Instances (I).")
        .def_prop_ro("num_templates", [](const PyGoalTemplates& t) { return t.t->num_templates(); },
                     "Templates of every instance (K).")
        .def_prop_ro("max_vars", [](const PyGoalTemplates& t) { return t.t->max_vars(); },
                     "The most variables a template has (the width of order).")
        .def_prop_ro("max_arity", [](const PyGoalTemplates& t) { return t.t->max_arity(); },
                     "The largest literal arity (the width of terms).")
        .def_prop_ro("capacity", [](const PyGoalTemplates& t) { return t.t->capacity(); },
                     "The most templates of any instance (the padded match width).")
        .def_prop_ro("needs_derived", [](const PyGoalTemplates& t) { return t.t->needs_derived(); },
                     "Whether matching requires derived words.")
        .def("_block", [](const PyGoalTemplates& t) {
            ArraySpec a;
            a.owner = t.t->shared_arrays();
            a.data = t.t->arrays().block();
            a.dtype = rl::DType::U8;
            a.shape = {static_cast<i64>(t.t->arrays().bytes())};
            a.readonly = true;
            return ArrayOut(export_array(std::move(a), Framework::Numpy, default_words(Framework::Numpy)));
        })
        .def("to", [](Arg<PyGoalTemplates> self, Arg<ann::Any> device) {
            return Arg<ann::DeviceGoalTemplates>(nb::module_::import_("mymyr.rl._match").attr("DeviceGoalTemplates")(self, device));
        }, "device"_a, "Uploads the packed templates and literal index to a torch CUDA device. Retain through graph replay.")
        .def("upload", [](Arg<PyGoalTemplates> self, StreamArg stream) {
            return Arg<ann::DeviceGoalTemplates>(nb::module_::import_("mymyr.rl._match").attr("upload")(self, stream));
        }, "stream"_a = nb::none(), "Uploads on a torch CUDA stream (None: the current stream).")
        .def_prop_ro("nbytes", [](const PyGoalTemplates& t) { return t.t->arrays().bytes(); },
                     "Bytes of the packed arrays.")
        .def_prop_ro("options", [](const PyGoalTemplates& t) { return template_options(*t.t); },
                     "The options of lifted_goal_templates (a dict), or None for templates from conditions.")
        .def(
            "arrays",
            [](const PyGoalTemplates& t, FrameworkArg framework) {
                const Framework fw = parse_framework(framework, nb::none());
                return nb::borrow<BundleDict>(export_bundle(t.t->shared_arrays(), fw, default_words(fw)));
            },
            "framework"_a = nb::none(),
            "The packed form (zero-copy, read-only views): instance_offsets [I + 1] (instance i's templates are "
            "[instance_offsets[i], instance_offsets[i + 1]), largest first), template_size / num_vars / distinct [K], "
            "literal_offsets [K + 1], order [K, max_vars] (the variables in binding order, -1 padding), and per literal "
            "predicate (the instance's domain table's predicate id), polarity, kind (0 static, 1 fluent, 2 derived), "
            "arity, terms [L, max_arity] (>= 0 a variable, < 0 the object -(t + 1), -2**31 padding) and goal_literal (the "
            "index in the instance's task.goal_condition.literals, -1 for templates from conditions); scalars "
            "num_instances, num_templates, num_literals, max_vars, max_arity, capacity. The literal index is stored in "
            "literal_inst, literal_ranges, literal_slots, literal_derived and literal_static; it is included in nbytes.")
        .def(
            "conditions",
            [](const PyGoalTemplates& t, InstanceArg instance) {
                const u32 g = template_instance(t, instance);
                const FormulaOwner o = task_owner(suite_of(t.source).owner(g));
                nb::typed<nb::list, PyConjunctiveCondition> out{nb::list()};
                for (ConjunctiveCondition& c : t.t->conditions(g))
                    out.append(make_conjunctive_condition(o, std::move(c)));
                return out;
            },
            "instance"_a,
            "An instance's templates (an index into the source, or one of its Tasks) as ConjunctiveConditions over its "
            "task, largest first: variables ?x<i>, the literals, and with distinct one disequality per pair of variables. "
            "Task.bindings(c, state, limit=1) gives a template's first binding, in the order of c.binding_order(task).")
        .def(
            "goal_literals",
            [](const PyGoalTemplates& t, InstanceArg instance) {
                const u32 g = template_instance(t, instance);
                nb::typed<nb::list, nb::typed<nb::tuple, int, nb::ellipsis>> out{nb::list()};
                for (u32 k = t.t->first(g); k < t.t->first(g + 1); ++k)
                {
                    nb::list l;
                    for (u32 i : t.t->goal_literals(k))
                        l.append(i);
                    out.append(nb::tuple(l));
                }
                return out;
            },
            "instance"_a,
            "Per template of an instance, the indices of its literals in the instance's task.goal_condition.literals "
            "(empty for templates from conditions).")
        .def("__len__", [](const PyGoalTemplates& t) { return t.t->num_templates(); })
        .def("__reduce__",
             [](nb::handle self) {
                 const PyGoalTemplates& t = *nb::inst_ptr<PyGoalTemplates>(self);
                 const rl::ArrayBundle& b = t.t->arrays();
                 TemplateStateDict state{nb::dict()};
                 for (const char* name : k_template_arrays)
                     state[name] = array_bytes(b, name);
                 state["max_arity"] = t.t->max_arity();
                 const std::optional<TemplateOptionsDict> options = template_options(*t.t);
                 return nb::make_tuple(nb::module_::import_("mymyr._pickle").attr("_restore_goal_templates"),
                                       nb::make_tuple(t.source, options ? nb::object(*options) : nb::none(), state));
             })
        .def("__repr__", [](const PyGoalTemplates& t) {
            return "GoalTemplates(" + std::to_string(t.t->num_instances()) + " instances, " +
                   std::to_string(t.t->num_templates()) + " templates, max_vars=" + std::to_string(t.t->max_vars()) + ")";
        });
    m.def(
        "lifted_goal_templates",
        [](SuiteArg source, IntArg max_subgoals_per_size, IntArg max_size, IntArg max_subsets_per_size,
           IntArg max_component_samples, IntArg max_products, DistinctArg distinct, IntArg seed) {
            const SuiteRef r = suite_of(source);
            const rl::TemplateOptions o = options_of(max_subgoals_per_size, max_size, max_subsets_per_size,
                                                     max_component_samples, max_products, distinct, seed);
            rl::GoalTemplates t = [&]
            {
                nb::gil_scoped_release release;
                return rl::GoalTemplates::generate(r.suite, o);
            }();
            return Arg<PyGoalTemplates>(make_templates(std::move(t), r.obj));
        },
        "source"_a, nb::kw_only(), "max_subgoals_per_size"_a = 2, "max_size"_a = 10, "max_subsets_per_size"_a = 100,
        "max_component_samples"_a = 5, "max_products"_a = 1000, "distinct"_a = true, "seed"_a = 0,
        "Lifted goal templates of every instance of a TaskSuite, TaskTable or Task: the goals of lifted hindsight "
        "relabelling, a GoalTemplates. Per instance, from its goal literals (task.goal_condition.literals; numeric "
        "constraints are skipped): the graph joining literals that share an object; per connected component the first "
        "max_subsets_per_size connected subsets of each size 1..max_size in lexicographic order; for c = 1..max_size "
        "components, up to max_component_samples uniform draws of c components (counter-based RNG keyed by seed and the "
        "instance index), each contributing the first max_products concatenations of one subset per drawn component; "
        "subgoals of at most max_size literals, the first max_subgoals_per_size per size, sizes largest first. Each "
        "subgoal is lifted (every object, constants included, becomes a variable ?x<i> by first appearance); distinct "
        "(True) makes distinct variables bind distinct objects, False lets them share one, 'equality' does the former "
        "when the domain declares :equality. Deterministic in (task, instance index, options): other instances do not "
        "change an instance's templates.");
}
}  // namespace mymyr::python
