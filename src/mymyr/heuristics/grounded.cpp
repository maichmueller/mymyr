#include "mymyr/heuristics/grounded.hpp"

#include <limits>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <tuple>

namespace mymyr::heuristics
{
std::unique_ptr<GroundedEvaluator> make_grounded_evaluator(const Task& task, const Options& options)
{
    task.require_deterministic("heuristics");
    const Kind k = options.kind;
    if (k != Kind::Max && k != Kind::Add && k != Kind::FF && k != Kind::SetAdditive && k != Kind::H2 &&
        k != Kind::LmCut)
        throw std::invalid_argument(std::string("mymyr: no grounded evaluation of the heuristic '") + to_string(k) + "'");
    Options o = options;
    o.evaluation = Evaluation::Grounded;
    std::unique_ptr<Heuristic> h = make_heuristic(task, o);
    GroundedEvaluator* e = dynamic_cast<GroundedEvaluator*>(h.get());
    if (!e)
        throw std::logic_error("mymyr: a relaxation heuristic without a grounded evaluator");
    h.release();
    return std::unique_ptr<GroundedEvaluator>(e);
}

namespace
{
/// What a grounding needs from its task: the task stays alive as long as the grounding is held.
struct Held
{
    TaskPtr task;
    std::shared_ptr<const RelaxedTask> relaxed;
};

using Key = std::tuple<const Task*, u64, u64>;  // the task, max_operators, max_bindings
std::mutex g_lock;
std::map<Key, std::weak_ptr<const RelaxedTask>> g_groundings;
}  // namespace

std::shared_ptr<const RelaxedTask> shared_grounding(const TaskPtr& task, const GroundingBudget& budget,
                                                    GroundingStats* stats)
{
    const Key key{task.get(), budget.max_operators, budget.max_bindings};
    {
        std::lock_guard guard(g_lock);
        if (auto it = g_groundings.find(key); it != g_groundings.end())
        {
            if (auto held = it->second.lock())
                return held;
            g_groundings.erase(it);
        }
    }
    // not under the lock: two threads may ground one task, and the first result is kept
    GroundingBudget b = budget;
    b.max_seconds = std::numeric_limits<f64>::infinity();
    auto relaxed = RelaxedTask::build(*task, b, stats);
    if (!relaxed)
        return nullptr;
    auto holder = std::make_shared<Held>(Held{task, std::move(relaxed)});
    const std::shared_ptr<const RelaxedTask> mine(holder, holder->relaxed.get());
    std::lock_guard guard(g_lock);
    auto& slot = g_groundings[key];
    if (auto held = slot.lock())
        return held;
    slot = mine;
    // forget the entries whose groundings are gone
    for (auto it = g_groundings.begin(); it != g_groundings.end();)
        it = it->second.expired() ? g_groundings.erase(it) : std::next(it);
    return mine;
}
}  // namespace mymyr::heuristics
