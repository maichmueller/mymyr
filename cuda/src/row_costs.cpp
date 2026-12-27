// mymyr::cuda::RowCosts (mymyr/cuda/row_costs.hpp).

#include "mymyr/cuda/row_costs.hpp"

#include "cost_program_build.hpp"
#include "row_costs_kernels.hpp"

#include "mymyr/cuda/waits.hpp"
#include "mymyr/formalism/task_data.hpp"
#include "mymyr/task/task.hpp"

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace mymyr::cuda
{
struct RowCosts::Tables
{
    costs::SuitePrograms programs;
    DeviceBuffer maps;  // domain_of, local_of, objects, arity
    costs::RowView view;
};

RowCosts::RowCosts(ContextPtr ctx, rl::TaskSuitePtr suite, std::shared_ptr<const rl::StepCosts> priced) :
    m_ctx(std::move(ctx)), m_suite(std::move(suite)), m_costs(std::move(priced))
{
    if (!m_ctx || !m_suite || !m_costs)
        throw std::invalid_argument("mymyr: RowCosts: null context, suite or costs");
    if (m_costs->needs_state())
        return;
    DeviceGuard g(m_ctx->device());
    const PassiveWaits constructing;
    const cudaStream_t s = m_ctx->stream();
    const u32 I = m_suite->size();
    u32 S = 0;
    for (u32 k = 0; k < I; ++k)
        S = std::max(S, m_suite->task(k)->num_schemas());
    std::vector<u32> maps(u64{I} * (3 + u64{S}), 0);
    for (u32 k = 0; k < I; ++k)
    {
        const rl::TaskSuite::Ref r = m_suite->ref(k);
        const Task& task = *m_suite->task(k);
        maps[k] = r.domain;
        maps[I + k] = r.local;
        maps[2 * u64{I} + k] = task.num_objects();
        for (u32 x = 0; x < task.num_schemas(); ++x)
            maps[3 * u64{I} + u64{k} * S + x] = task.data().schemas[x].arity();
    }
    auto tables = std::make_unique<Tables>();
    tables->programs = costs::build_suite(m_ctx, *m_suite, *m_costs, s);
    tables->maps = DeviceBuffer(m_ctx, std::max<u64>(maps.size(), 1) * sizeof(u32), s);
    {
        const HostWait upload("the cost programs' upload");  // (the host words go)
        upload.copy(tables->maps.data(), maps.data(), maps.size() * sizeof(u32), cudaMemcpyHostToDevice, s);
        upload.stream(s);
    }
    const u32* at = static_cast<const u32*>(tables->maps.data());
    tables->view = {static_cast<const costs::Program*>(tables->programs.views.data()), at, at + I, at + 2 * u64{I},
                    at + 3 * u64{I}, I, S};
    m_tables = std::move(tables);
}

RowCosts::~RowCosts() = default;

bool RowCosts::needs_state() const noexcept { return m_costs->needs_state(); }

void RowCosts::use(cudaStream_t s) const
{
    // the buffers' frees wait for the work of every stream they were used on
    std::lock_guard lock(m_mutex);
    if (std::ranges::find(m_streams, s) != m_streams.end())
        return;
    auto& tables = const_cast<Tables&>(*m_tables);
    tables.maps.record_stream(s);
    tables.programs.views.record_stream(s);
    for (costs::Programs& p : tables.programs.programs)
        p.buf.record_stream(s);
    m_streams.push_back(s);
}

void RowCosts::run(const rl::StateBatchView& states, const i32* ids, const rl::ActionLabels& labels, f32* out,
                   cudaStream_t s) const
{
    const auto refuse = [](const std::string& why) { throw std::invalid_argument("mymyr: action costs: " + why); };
    if (!labels.count)
        return;
    if (!labels.parent && (!states.rows || labels.count % states.rows != 0))
        refuse(std::to_string(labels.count) + " actions of " + std::to_string(states.rows) + " states without parents");
    if (!labels.schema || (labels.width && !labels.binding) || !out)
        refuse("null actions");
    if (!ids && m_suite->size() > 1 && states.rows)
        refuse("a batch of several instances needs task ids");
    DeviceGuard g(m_ctx->device());
    const u64 per_state = labels.parent ? 1 : labels.count / states.rows;
    if (!needs_state())
    {
        use(s);
        const costs::RowActions actions{ids,         labels.parent, labels.schema, labels.binding,
                                        states.rows, labels.count,  per_state,     labels.width};
        check(costs::launch_row_costs(m_tables->view, actions, out, s), "launch_row_costs");
        return;
    }
    cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
    check(cudaStreamIsCapturing(s, &capture), "cudaStreamIsCapturing");
    if (capture != cudaStreamCaptureStatusNone)
        refuse(std::string("costs that depend on the state are evaluated on the host, which cannot be captured into a "
                           "CUDA graph: call without the capture"));
    const WaitScope scope("rl.action_costs", "costs that depend on the state are evaluated on the host");
    const u64 stride = states.stride ? states.stride : u64{states.words} + states.numeric_words;
    std::vector<u64> rows(states.rows ? (states.rows - 1) * stride + states.words + states.numeric_words : 0);
    std::vector<i32> instances(ids ? states.rows : 0), parent(labels.parent ? labels.count : 0), schema(labels.count),
        binding(labels.count * labels.width);
    std::vector<f32> cost(labels.count);
    const HostWait inputs("the states and actions, for costs that depend on the state");
    inputs.copy(rows.data(), states.data, rows.size() * sizeof(u64), cudaMemcpyDeviceToHost, s);
    inputs.copy(instances.data(), ids, instances.size() * sizeof(i32), cudaMemcpyDeviceToHost, s);
    inputs.copy(parent.data(), labels.parent, parent.size() * sizeof(i32), cudaMemcpyDeviceToHost, s);
    inputs.copy(schema.data(), labels.schema, schema.size() * sizeof(i32), cudaMemcpyDeviceToHost, s);
    inputs.copy(binding.data(), labels.binding, binding.size() * sizeof(i32), cudaMemcpyDeviceToHost, s);
    inputs.stream(s);
    rl::StateBatchView view = states;
    view.data = rows.data();
    m_costs->actions(view, ids ? instances.data() : nullptr,
                     {labels.parent ? parent.data() : nullptr, schema.data(), binding.data(), labels.count,
                      labels.width},
                     cost.data(), rl::Invalid::Mark);
    const HostWait results("the costs' upload");
    results.copy(out, cost.data(), cost.size() * sizeof(f32), cudaMemcpyHostToDevice, s);
    results.stream(s);
}

void pad_costs(const f32* cost, const i32* index, const u8* mask, u64 n, f32* out, cudaStream_t s)
{
    check(costs::launch_pad_costs(cost, index, mask, n, out, s), "launch_pad_costs");
}
}  // namespace mymyr::cuda
