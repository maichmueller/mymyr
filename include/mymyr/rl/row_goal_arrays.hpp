#pragma once
// The goals of a suite's instances as flat arrays, which a device copies to test the goals of state rows
// (rl/row_goals_view.hpp, cuda/row_goals.hpp).

#include "mymyr/rl/row_goals_view.hpp"
#include "mymyr/rl/task_suite.hpp"

#include <vector>

namespace mymyr::rl
{
struct RowGoalArrays
{
    std::vector<dev::RowGoalInstance> instances;  // [I + 1]
    std::vector<dev::GoalWord> fluent, derived;   // the words of each goal that have a literal, in order
    std::vector<u32> code;                        // [instructions, 4]
    std::vector<f64> consts;
    std::vector<u32> checks;                      // [numeric constraints, 5]

    /// The goals of the suite's instances (global ids).
    explicit RowGoalArrays(const TaskSuite& suite);

    /// Whether the goal of instance g has derived literals.
    [[nodiscard]] bool uses_derived(u32 g) const { return instances[g].derived < instances[g + 1].derived; }
    /// These arrays, in host memory.
    [[nodiscard]] dev::RowGoalView view() const noexcept;
};
}  // namespace mymyr::rl
