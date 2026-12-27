#pragma once
// Heuristics of state rows on the host: row i is valued by the heuristic of the instance that task_ids[i] names. The
// delete-relaxation heuristics run over that instance's grounding (heuristics/grounded.hpp), which the object builds
// once; the perfect heuristic looks the row up in the instance's state space.
//
//   auto h = rl::RowHeuristic::create(suite, {.kind = heuristics::Kind::FF}, pool);
//   h->evaluate(rows, task_ids, nullptr, values, status, rl::Invalid::Throw);
//   auto perfect = rl::RowHeuristic::perfect(suite, {rl::distance_space(space)}, heuristics::Costs::Auto, pool);
//
// LM-cut breaks ties by the order of the goal's atoms: under the instances' own goals a row has the value of
// search.Heuristic over the task's goal, and under goal masks that of the same goal listed with its atoms in ascending
// order (the grounding's), so the two can differ for one and the same goal.
//
// A row's value is its integer cost divided by the instance's cost scale, in float32 (rl/row_status.hpp: row_value),
// +inf for a dead end of the relaxation, NaN for a row with a status. The status of a row is that of the row
// functions (rl/row_goals.hpp) and, for a state or a goal outside the relaxed grounding, k_row_outside. The perfect
// heuristic gives a state's goal distance in its state space (+inf: no goal is reachable), and k_row_outside for a
// state that the space does not hold and for an instance without a space.
//
// An object is immutable after create() and may be called from any number of threads at once.

#include "mymyr/core/thread_pool.hpp"
#include "mymyr/datasets/knowledge_base.hpp"
#include "mymyr/datasets/state_space.hpp"
#include "mymyr/heuristics/heuristic.hpp"
#include "mymyr/rl/row_goals.hpp"

#include <memory>
#include <vector>

namespace mymyr::rl
{
/// The state space whose goal distances value the rows of one instance (RowHeuristic::perfect): a host space
/// (distance_space) or a device one (cuda::distance_space, cuda/row_heuristics.hpp).
class DistanceSpace
{
public:
    virtual ~DistanceSpace() = default;
    [[nodiscard]] virtual const TaskPtr& task() const noexcept = 0;
    /// The space whose distances these are: two objects with the same one are interchangeable.
    [[nodiscard]] virtual const void* source() const noexcept = 0;
    /// Whether every transition of the space costs 1.
    [[nodiscard]] virtual bool unit_costs() const noexcept = 0;
    /// The space in host memory; a space that lives on a device downloads itself on the first use. Thread-safe.
    [[nodiscard]] virtual datasets::StateSpacePtr host() const = 0;
};
using DistanceSpacePtr = std::shared_ptr<const DistanceSpace>;
/// Null for a null space.
[[nodiscard]] DistanceSpacePtr distance_space(datasets::StateSpacePtr space);

struct RowHeuristicOptions
{
    heuristics::Kind kind = heuristics::Kind::FF;  // Max, Add, FF, SetAdditive, H2 or LmCut (perfect(): Perfect)
    heuristics::Costs costs = heuristics::Costs::Auto;
    heuristics::GroundingBudget budget;
    u64 max_scratch_bytes = u64{512} << 20;  // the most global memory a call on a device uses for its searches
};

class RowHeuristic
{
public:
    /// Grounds every instance of `suite` (in parallel on `pool`, which the object keeps and also uses for its calls;
    /// null: the calling thread) and checks that its kind runs on it. Throws std::invalid_argument for a kind that is
    /// not one of the six, for costs that the relaxation cannot count, for h² over more than 8191 propositions and
    /// for a grounding beyond the budget; the message names the instance, and the error of the lowest instance is the
    /// one thrown, whatever the number of threads.
    static std::shared_ptr<const RowHeuristic> create(TaskSuitePtr suite, const RowHeuristicOptions& options,
                                                      std::shared_ptr<ThreadPool> pool);
    /// The perfect heuristic: the value of a row is the goal distance of its state in spaces[task id], in the space's
    /// cost distances (Costs::Real; Auto unless the space has unit costs) or unit distances. A null space: the rows of
    /// that instance have no value. A space must be of its instance's task, or of an equal task with the same atom
    /// encoding. Instances of one space share it: its host copy and its device tables are made once per object.
    /// Throws std::invalid_argument, naming the instances, for spaces of other tasks, and for another number of spaces
    /// than the suite has instances.
    static std::shared_ptr<const RowHeuristic> perfect(TaskSuitePtr suite, std::vector<DistanceSpacePtr> spaces,
                                                       heuristics::Costs costs, std::shared_ptr<ThreadPool> pool);
    /// The perfect heuristic over the state spaces of a knowledge base: instance g takes the first of its spaces that
    /// is of g's task, and none if no space is. Throws std::invalid_argument if no instance has a space.
    static std::shared_ptr<const RowHeuristic> perfect(TaskSuitePtr suite, const datasets::KnowledgeBase& spaces,
                                                       heuristics::Costs costs, std::shared_ptr<ThreadPool> pool);
    ~RowHeuristic();
    RowHeuristic(const RowHeuristic&) = delete;
    RowHeuristic& operator=(const RowHeuristic&) = delete;

    /// Values the rows: value[i] and status[i] (each of `in.rows` entries; status may be null) of row i, under the goal
    /// of instance task_ids[i] (null: the suite of one instance) or under the masks `goals`, which replace it. A row
    /// with task id -1 is padding. Other invalid rows throw std::invalid_argument before anything is written
    /// (Invalid::Throw) or get NaN and their status (Mark). A row outside the grounding or the state space gets NaN and
    /// k_row_outside either way. The perfect heuristic refuses `goals` (std::invalid_argument). `what` names the call
    /// in the messages.
    void evaluate(StateBatchView in, const i32* task_ids, const RowGoalMasks* goals, f32* value, u8* status,
                  Invalid invalid = Invalid::Throw, const char* what = "RowHeuristic") const;

    [[nodiscard]] const TaskSuitePtr& suite() const noexcept;
    [[nodiscard]] const RowHeuristicOptions& options() const noexcept;
    [[nodiscard]] const std::shared_ptr<ThreadPool>& pool() const noexcept;
    /// The state space of instance g under the perfect heuristic (null: none).
    [[nodiscard]] const DistanceSpacePtr& space(u32 instance) const noexcept;
    /// Whether the perfect heuristic reads the cost distances of instance g's space, not the unit ones.
    [[nodiscard]] bool real_distances(u32 instance) const noexcept;
    /// The grounding of instance g (not for the perfect heuristic), and the unit of its integer costs, 1 / scale(g).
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
