#pragma once
// Delete-relaxation heuristics of state rows on the host: row i is valued by the heuristic of the instance that
// task_ids[i] names, over that instance's grounding (heuristics/grounded.hpp), which the object builds once.
//
//   auto h = rl::RowHeuristic::create(suite, {.kind = heuristics::Kind::FF}, pool);
//   h->evaluate(rows, task_ids, nullptr, values, status, rl::Invalid::Throw);
//
// A row's value is its integer cost divided by the instance's cost scale, in float32 (rl/row_status.hpp: row_value),
// +inf for a dead end of the relaxation, NaN for a row with a status. The status of a row is that of the row
// functions (rl/row_goals.hpp) and, for a state or a goal outside the relaxed grounding, k_row_outside.
//
// An object is immutable after create() and may be called from any number of threads at once.

#include "mymyr/core/thread_pool.hpp"
#include "mymyr/heuristics/heuristic.hpp"
#include "mymyr/rl/row_goals.hpp"

#include <memory>

namespace mymyr::rl
{
struct RowHeuristicOptions
{
    heuristics::Kind kind = heuristics::Kind::FF;  // Max, Add, FF, SetAdditive or H2
    heuristics::Costs costs = heuristics::Costs::Auto;
    heuristics::GroundingBudget budget;
    u64 max_scratch_bytes = u64{512} << 20;  // the most global memory a call on a device uses for its searches
};

class RowHeuristic
{
public:
    /// Grounds every instance of `suite` (in parallel on `pool`, which the object keeps and also uses for its calls;
    /// null: the calling thread) and checks that its kind runs on it. Throws std::invalid_argument for a kind that is
    /// not one of the five, for costs that the relaxation cannot count and for h² over more than 8191 propositions,
    /// and std::runtime_error for a grounding beyond the budget; the message names the instance, and the error of the
    /// lowest instance is the one thrown, whatever the number of threads.
    static std::shared_ptr<const RowHeuristic> create(TaskSuitePtr suite, const RowHeuristicOptions& options,
                                                      std::shared_ptr<ThreadPool> pool);
    ~RowHeuristic();
    RowHeuristic(const RowHeuristic&) = delete;
    RowHeuristic& operator=(const RowHeuristic&) = delete;

    /// Values the rows: value[i] and status[i] (each of `in.rows` entries; status may be null) of row i, under the goal
    /// of instance task_ids[i] (null: the suite of one instance) or under the masks `goals`, which replace it. A row
    /// with task id -1 is padding. Other invalid rows throw std::invalid_argument before anything is written
    /// (Invalid::Throw) or get NaN and their status (Mark). A row outside the grounding gets NaN and k_row_outside
    /// either way. `what` names the call in the messages.
    void evaluate(StateBatchView in, const i32* task_ids, const RowGoalMasks* goals, f32* value, u8* status,
                  Invalid invalid = Invalid::Throw, const char* what = "RowHeuristic") const;

    [[nodiscard]] const TaskSuitePtr& suite() const noexcept;
    [[nodiscard]] const RowHeuristicOptions& options() const noexcept;
    [[nodiscard]] const std::shared_ptr<ThreadPool>& pool() const noexcept;
    /// The grounding of instance g, and the unit of its integer costs, 1 / scale(g).
    [[nodiscard]] const heuristics::RelaxedTask& grounding(u32 instance) const noexcept;
    [[nodiscard]] f64 scale(u32 instance) const noexcept;

    struct Counters
    {
        u64 propositions = 0, operators = 0, ground_actions = 0;  // summed over the instances
        f64 grounding_seconds = 0;                                // of create(), including the wait for the pool
    };
    [[nodiscard]] const Counters& counters() const noexcept;

private:
    struct Impl;
    explicit RowHeuristic(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> m;
};
}  // namespace mymyr::rl
