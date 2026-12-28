#pragma once
// The costs of actions that start in state rows, on the device: rl::StepCosts::actions over states and actions in device
// memory, with the same values bit for bit and NaN for an action that the host function refuses.
//
// Destination-passing: the states, the actions and the costs are device memory the caller owns. For costs that do not
// depend on the state a call enqueues one kernel on one stream, synchronizes nothing and allocates nothing, so it can be
// captured into CUDA graphs and replayed. Costs that depend on the state are evaluated by the host function: the call
// copies the arrays and waits, and is refused while the stream captures. The object is immutable after construction (the
// programs are uploaded and the context's stream synchronized), so any number of threads may call it at once on their
// own streams.

#include "mymyr/cuda/runtime.hpp"
#include "mymyr/rl/step_costs.hpp"
#include "mymyr/rl/task_suite.hpp"

#include <memory>
#include <mutex>
#include <vector>

namespace mymyr::cuda
{
class RowCosts
{
public:
    /// Uploads the cost programs of the suite's instances (none where a cost depends on the state).
    RowCosts(ContextPtr ctx, rl::TaskSuitePtr suite, std::shared_ptr<const rl::StepCosts> costs);
    ~RowCosts();
    RowCosts(const RowCosts&) = delete;
    RowCosts& operator=(const RowCosts&) = delete;

    /// Whether some cost depends on the state, which the host evaluates.
    [[nodiscard]] bool needs_state() const noexcept;

    /// The costs [labels.count] of actions of `states` (rl::StepCosts::actions, Invalid::Mark), on stream s. `states`,
    /// `ids` and the arrays of `labels` are device memory.
    void run(const rl::StateBatchView& states, const i32* ids, const rl::ActionLabels& labels, f32* out,
             cudaStream_t s) const;

private:
    struct Tables;
    void use(cudaStream_t s) const;

    ContextPtr m_ctx;
    rl::TaskSuitePtr m_suite;
    std::shared_ptr<const rl::StepCosts> m_costs;
    std::unique_ptr<const Tables> m_tables;
    mutable std::mutex m_mutex;
    mutable std::vector<cudaStream_t> m_streams;  // the streams the tables were used on
};

/// out[i] = mask[i] ? cost[index[i]] : 0 for i < n, on stream s: the costs in the padded view of an expansion.
void pad_costs(const f32* cost, const i32* index, const u8* mask, u64 n, f32* out, cudaStream_t s);
}  // namespace mymyr::cuda
