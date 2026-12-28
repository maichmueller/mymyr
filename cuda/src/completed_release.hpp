#pragma once

#include "mymyr/cuda/runtime.hpp"

namespace mymyr::cuda
{
class DeviceBatchSearch;
class DeviceBuffer;
class DeviceMasks;
class RowCosts;
class RowGoals;
class RowHeuristics;
class SuiteExpander;

namespace detail
{
/// Destroys an exclusive expander after its captured launches have completed, waiting for its uncaptured warm-up
/// event. On failure the expander remains owned by the caller.
void release_completed(std::unique_ptr<SuiteExpander>& expander, const Event& ready);
/// Destroys the goals of rows after all of their calls have completed; the streams of the calls may be gone by then.
/// `goals` is their last reference. On failure it keeps them.
void release_completed(const ContextPtr& ctx, std::shared_ptr<const RowGoals>& goals);
/// The same for the heuristics of rows.
void release_completed(const ContextPtr& ctx, std::shared_ptr<const RowHeuristics>& heuristics);
/// The same for action masks.
void release_completed(const ContextPtr& ctx, std::shared_ptr<const DeviceMasks>& masks);
/// The same for the costs of actions.
void release_completed(const ContextPtr& ctx, std::shared_ptr<const RowCosts>& costs);
/// The same for a buffer that the calls read (packed goal templates).
void release_completed(const ContextPtr& ctx, std::shared_ptr<const DeviceBuffer>& buffer);
/// The same for the engine of a batch of searches.
void release_completed(const ContextPtr& ctx, std::shared_ptr<DeviceBatchSearch>& search);

/// Whether buffer destruction on this thread can bypass the original allocation streams.
[[nodiscard]] bool completed_release_active() noexcept;
}  // namespace detail
}  // namespace mymyr::cuda
