#pragma once
// The grounded evaluation of the relaxation heuristics alone, for batches of state rows (rl/row_heuristic.hpp).
//
//   auto relaxed = heuristics::shared_grounding(task, {});
//   auto e = heuristics::make_grounded_evaluator(*task, {.kind = heuristics::Kind::FF, .relaxed = relaxed});
//   std::optional<u32> h = e->evaluate_grounded(state, nullptr);   // integer cost in units of 1 / e->scale()
//
// Unlike a Heuristic, a state outside the grounding (one that the task's initial state cannot reach, not even in the
// delete relaxation) is not valued by the lifted evaluation: the result is empty.

#include "mymyr/heuristics/heuristic.hpp"
#include "mymyr/state/state.hpp"
#include "mymyr/task/task.hpp"

#include <memory>
#include <optional>

namespace mymyr::heuristics
{
/// A goal as masks over the fluent atom slots: the atoms that must hold (pos) and those that must not (neg), `words`
/// words each. Bits past the task's fluent slots are not allowed.
struct SlotGoal
{
    const u64* pos = nullptr;
    const u64* neg = nullptr;
    u32 words = 0;
};

class GroundedEvaluator
{
public:
    virtual ~GroundedEvaluator() = default;

    /// The cost of the goal in `s` over the grounding in units of 1 / scale(), k_dead_end_cost for a dead end of the
    /// relaxation; empty when `s` or the goal lies outside the grounding. `goal` null: the task's goal, which is a
    /// dead end when it is statically false; else its masks alone. A positive atom that the relaxation never reaches
    /// is a dead end, an empty goal costs 0, and a negative literal that holds in `s` needs a "false" proposition of
    /// its atom (atoms that some operator or the task's goal uses negatively have one): without one the goal lies
    /// outside the grounding. Of the negative literals that do not hold only h² looks: it values its pairs with the
    /// "false" proposition, where there is one.
    [[nodiscard]] virtual std::optional<u32> evaluate_grounded(StateView s, const SlotGoal* goal) = 0;

    /// The unit of the integer costs is 1 / scale(): 1 for unit costs.
    [[nodiscard]] virtual f64 scale() const noexcept = 0;

    /// The bytes of the arrays that the evaluator holds beside the grounding.
    [[nodiscard]] virtual u64 bytes() const noexcept = 0;
    static constexpr u32 k_dead_end_cost = ~u32{0};
};

/// An evaluator for Kind::Max, Add, FF, SetAdditive, H2 or LmCut over the grounding `options.relaxed` (null: grounds
/// within options.budget). Throws as make_heuristic does for the options it cannot run, and std::invalid_argument for
/// the other kinds.
[[nodiscard]] std::unique_ptr<GroundedEvaluator> make_grounded_evaluator(const Task& task, const Options& options);

/// The grounding of `task` within `budget` (without its wall-clock limit, so that it depends on the task alone), shared
/// by everyone who asks for the same task and budget while one of them holds it. The pointer keeps `task` alive.
/// Returns nullptr beyond the budget; `stats` tells why.
[[nodiscard]] std::shared_ptr<const RelaxedTask> shared_grounding(const TaskPtr& task, const GroundingBudget& budget,
                                                                 GroundingStats* stats = nullptr);
}  // namespace mymyr::heuristics
