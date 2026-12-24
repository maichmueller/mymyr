// Goals of state rows on the device (include/mymyr/cuda/row_goals.hpp): the tables and the host driver of
// cuda/row_goal_kernels.hpp.

#include "mymyr/cuda/row_goals.hpp"

#include "mymyr/core/bitset.hpp"
#include "mymyr/cuda/generator.hpp"
#include "mymyr/cuda/lifted.hpp"
#include "mymyr/cuda/row_goal_kernels.hpp"
#include "mymyr/cuda/waits.hpp"
#include "mymyr/rl/row_goal_arrays.hpp"
#include "mymyr/rl/task_arrays.hpp"
#include "table_launch.hpp"

#include <algorithm>
#include <cstring>
#include <optional>
#include <stdexcept>

namespace mymyr::cuda
{
namespace
{
/// Rows whose axioms are evaluated at a time: enough to fill the device, and a bound of the scratch.
constexpr u64 k_axiom_rows = u64{1} << 16;

/// A block of host memory in the layout of its device copy.
class Block
{
public:
    /// Appends `bytes` of `data` at a multiple of 64 and returns their offset.
    u64 add(const void* data, u64 bytes)
    {
        const u64 at = (m_bytes.size() + 63) & ~u64{63};
        m_bytes.resize(at + bytes);
        if (bytes)
            std::memcpy(m_bytes.data() + at, data, bytes);
        return at;
    }
    template<class T>
    u64 add(const std::vector<T>& v)
    {
        return add(v.data(), v.size() * sizeof(T));
    }
    [[nodiscard]] const std::vector<std::byte>& bytes() const noexcept { return m_bytes; }

private:
    std::vector<std::byte> m_bytes;
};

std::string goal_why(const Task& task)
{
    if (std::string why = ChunkGenerator::axioms_unsupported(task); !why.empty())
        return why;
    if (const u32 ow = task.compiled().ow; ow > lifted::k_max_ow)
        return "object bitsets of " + std::to_string(ow) + " words (the device kernels take at most " +
               std::to_string(lifted::k_max_ow) + ", i.e. " + std::to_string(64 * lifted::k_max_ow) + " objects)";
    return {};
}
}  // namespace

struct RowGoals::Tables
{
    DeviceBuffer block;        // the arrays of `view`, and the task arrays that the closure reads
    rl::dev::RowGoalView view;
    std::optional<detail::AxiomClosure> closure;  // of the instances whose goals have derived literals
};

std::string RowGoals::unsupported(const rl::TaskSuite& suite)
{
    for (u32 g = 0; g < suite.size(); ++g)
    {
        if (!suite.instance(g).goal_derived)
            continue;
        if (const std::string why = goal_why(*suite.task(g)); !why.empty())
            return "the goal of instance " + std::to_string(g) + " has derived literals, and the device cannot run " +
                   why;
    }
    return {};
}

RowGoals::Scratch RowGoals::scratch(const rl::TaskSuite& suite)
{
    Scratch s;
    if (!unsupported(suite).empty())
        return s;  // the host evaluates these goals
    for (u32 g = 0; g < suite.size(); ++g)
        if (suite.instance(g).goal_derived)
        {
            const Task& task = *suite.task(g);
            s.view_words = std::max({s.view_words, u64{1}, u64{rl::device_view_rows(task)} * task.compiled().ow});
            s.derived_words = std::max({s.derived_words, 1u, bits::words_for(task.atoms().derived_slots())});
        }
    return s;
}

u64 RowGoals::Scratch::bytes(u64 rows) const noexcept
{
    if (derived_words == 0 || rows == 0)
        return 0;
    // the matcher views and derived words of the rows, and the evaluator's flag
    return (std::min(rows, k_axiom_rows) * (view_words + derived_words) + 1) * sizeof(u64);
}

RowGoals::RowGoals(ContextPtr ctx, rl::TaskSuitePtr suite) : m_ctx(std::move(ctx)), m_suite(std::move(suite))
{
    if (!m_ctx || !m_suite)
        throw std::invalid_argument("mymyr: RowGoals: null context or suite");
    m_unsupported = unsupported(*m_suite);
    m_scratch = scratch(*m_suite);
    DeviceGuard g(m_ctx->device());
    const PassiveWaits constructing;
    const cudaStream_t s = m_ctx->stream();
    const rl::RowGoalArrays goals(*m_suite);
    const u32 I = m_suite->size();
    Block block;
    const u64 instances = block.add(goals.instances), fluent = block.add(goals.fluent),
              derived = block.add(goals.derived), code = block.add(goals.code), consts = block.add(goals.consts),
              checks = block.add(goals.checks);
    // the task arrays of the instances whose axioms are evaluated
    const auto needed = [&](u32 k) { return m_unsupported.empty() && goals.uses_derived(k); };
    std::vector<std::optional<rl::ArrayBundle>> arrays(I);
    std::vector<u64> at(I);
    bool closes = false;
    for (u32 k = 0; k < I; ++k)
        if (needed(k))
        {
            arrays[k].emplace(rl::device_arrays(*m_suite->task(k), rl::k_device_arrays_version));
            at[k] = block.add(arrays[k]->block(), arrays[k]->bytes());
            closes = true;
        }
    auto t = std::make_unique<Tables>();
    t->block = DeviceBuffer(m_ctx, block.bytes().size(), s);
    const auto* base = static_cast<const std::byte*>(t->block.data());
    t->view.instances = reinterpret_cast<const rl::dev::RowGoalInstance*>(base + instances);
    t->view.fluent = reinterpret_cast<const rl::dev::GoalWord*>(base + fluent);
    t->view.derived = reinterpret_cast<const rl::dev::GoalWord*>(base + derived);
    t->view.numeric.code = reinterpret_cast<const u32*>(base + code);
    t->view.numeric.consts = reinterpret_cast<const f64*>(base + consts);
    t->view.numeric.checks = reinterpret_cast<const u32*>(base + checks);
    t->view.count = I;
    const HostWait upload("the goals' upload");
    upload.copy(t->block.data(), block.bytes().data(), block.bytes().size(), cudaMemcpyHostToDevice, s);
    if (closes)
    {
        const auto view = [&](u32 k) { return rl::task_view(*arrays[k], base + at[k]); };
        t->closure = detail::AxiomClosure::create(
            m_ctx, I, view, [&](u32 k) { return rl::task_view(*arrays[k]); },
            [&](u32 k) -> const Task& { return *m_suite->task(k); }, s, needed);
        for (u32 k = 0; k < I; ++k)
            if (const rl::dev::TaskView v = needed(k) ? view(k) : rl::dev::TaskView{};
                u64{v.view_rows} * v.ow > m_scratch.view_words)
                throw std::logic_error("mymyr: RowGoals: an instance's exported view differs from its sizing");
    }
    // the uploads are complete before any call: the calls need no wait (and may be captured)
    upload.stream(s);
    m_tables = std::move(t);
}

RowGoals::~RowGoals() = default;

void RowGoals::use(cudaStream_t s) const
{
    // the buffers' frees wait for the work of every stream they were used on
    std::lock_guard lock(m_mutex);
    if (std::ranges::find(m_streams, s) != m_streams.end())
        return;
    const_cast<DeviceBuffer&>(m_tables->block).record_stream(s);
    if (m_tables->closure)
        for (const DeviceBuffer* b : {&m_tables->closure->records, &m_tables->closure->reads})
            const_cast<DeviceBuffer*>(b)->record_stream(s);
    m_streams.push_back(s);
}

void RowGoals::run(const Batch& b, const Masks* goals, const rl::RowGoalOutputs& out, void* scratch,
                   cudaStream_t s) const
{
    const auto refuse = [](const std::string& why) { throw std::invalid_argument("mymyr: row goals: " + why); };
    if (b.stride < u64{b.words} + m_suite->numeric_words())
        refuse("row stride smaller than the row width");
    if (b.rows && !b.states)
        refuse("null rows");
    if (b.rows && !b.task_ids && m_suite->size() > 1)
        refuse("a batch of several instances needs task ids");
    if (goals && goals->rows != 1 && goals->rows != b.rows)
        refuse("the goal masks need one row, or one per state");
    if (goals && b.rows && goals->words && (!goals->pos || !goals->neg))
        refuse("null goal masks");
    const bool values = !goals && (out.holds || out.count);
    if (values && !m_unsupported.empty())
        refuse(m_unsupported);
    const bool closes = values && m_tables->closure;
    if (closes && b.rows && !scratch)
        refuse("null scratch");
    if (b.rows == 0 || (!out.holds && !out.count && !out.status))
        return;
    DeviceGuard g(m_ctx->device());
    use(s);
    rowk::Rows r{.states = b.states, .stride = b.stride, .words = b.words, .rows = b.rows, .task_ids = b.task_ids,
                 .holds = out.holds, .count = out.count, .status = out.status};
    if (!closes)
    {
        rowk::Masks m;
        if (goals)
            m = {goals->pos, goals->neg, goals->rows, goals->words};
        check(rowk::launch_row_goals(m_tables->view, r, goals ? &m : nullptr, s), "launch_row_goals");
        return;
    }
    const detail::AxiomClosure& closure = *m_tables->closure;
    auto* views = static_cast<u64*>(scratch);
    u64* derived = views + std::min(b.rows, k_axiom_rows) * m_scratch.view_words;
    auto* invalid = reinterpret_cast<u32*>(derived + std::min(b.rows, k_axiom_rows) * m_scratch.derived_words);
    r.derived = derived;
    r.derived_words = m_scratch.derived_words;
    for (u64 begin = 0; begin < b.rows; begin += k_axiom_rows)
    {
        r.rows = std::min(b.rows - begin, k_axiom_rows);
        r.states = b.states + begin * b.stride;
        r.task_ids = b.task_ids ? b.task_ids + begin : nullptr;
        r.holds = out.holds ? out.holds + begin : nullptr;
        r.count = out.count ? out.count + begin : nullptr;
        r.status = out.status ? out.status + begin : nullptr;
        closure.run(r.states, r.stride, r.words, r.rows, r.task_ids, views, m_scratch.view_words, derived, invalid, s,
                    m_scratch.derived_words);
        check(rowk::launch_row_goals(m_tables->view, r, nullptr, s), "launch_row_goals");
    }
}

void RowGoals::run_on_host(const Batch& b, const rl::RowGoalOutputs& out, cudaStream_t s, const char* call) const
{
    DeviceGuard g(m_ctx->device());
    cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
    check(cudaStreamIsCapturing(s, &capture), "cudaStreamIsCapturing");
    if (capture != cudaStreamCaptureStatusNone)
        throw std::invalid_argument(std::string("mymyr: ") + call + ": this " + m_suite->noun() +
                                    " runs on the host (" + m_unsupported +
                                    "), which cannot be captured into a CUDA graph");
    if (b.rows == 0)
        return;
    const WaitScope scope(call, m_unsupported.c_str());
    std::vector<u64> rows((b.rows - 1) * b.stride + b.words + m_suite->numeric_words());  // nothing past the last row
    std::vector<i32> ids(b.task_ids ? b.rows : 0), count(out.count ? b.rows : 0);
    std::vector<u8> holds(out.holds ? b.rows : 0), status(out.status ? b.rows : 0);
    const HostWait inputs("the rows, for the host's axioms");
    inputs.copy(rows.data(), b.states, rows.size() * sizeof(u64), cudaMemcpyDeviceToHost, s);
    inputs.copy(ids.data(), b.task_ids, ids.size() * sizeof(i32), cudaMemcpyDeviceToHost, s);
    inputs.stream(s);
    rl::row_goals(*m_suite, {rows.data(), b.rows, b.words, b.stride, m_suite->numeric_words()},
                  b.task_ids ? ids.data() : nullptr, nullptr,
                  {out.holds ? holds.data() : nullptr, out.count ? count.data() : nullptr,
                   out.status ? status.data() : nullptr},
                  rl::Invalid::Mark, nullptr, call);
    const HostWait results("the goals of the host's axioms");
    results.copy(out.holds, holds.data(), holds.size(), cudaMemcpyHostToDevice, s);
    results.copy(out.count, count.data(), count.size() * sizeof(i32), cudaMemcpyHostToDevice, s);
    results.copy(out.status, status.data(), status.size(), cudaMemcpyHostToDevice, s);
    results.stream(s);
}
}  // namespace mymyr::cuda
