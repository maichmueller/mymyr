#pragma once

#include "mymyr/cuda/runtime.hpp"

namespace mymyr::cuda
{
class RowGoals;
class SuiteExpander;

namespace detail
{
/// Destroys an exclusive expander after its captured launches have completed, waiting for its uncaptured warm-up
/// event. On failure the expander remains owned by the caller.
void release_completed(std::unique_ptr<SuiteExpander>& expander, const Event& ready);
/// Destroys the goals of rows after all of their calls have completed; the streams of the calls may be gone by then.
/// `goals` is their last reference. On failure it keeps them.
void release_completed(const ContextPtr& ctx, std::shared_ptr<const RowGoals>& goals);

/// Whether buffer destruction on this thread can bypass the original allocation streams.
[[nodiscard]] bool completed_release_active() noexcept;
}  // namespace detail
}  // namespace mymyr::cuda
