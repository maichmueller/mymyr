#pragma once
// Heuristics.
//
//   auto h = mymyr::heuristics::make_heuristic(*task, {.kind = mymyr::heuristics::Kind::FF});
//   double v = h->evaluate(state);  // +inf: dead end of the relaxation
//
// Kinds:
//   Blind      0 in every state.
//   GoalCount  how many parts of the goal do not hold (Successors::unsatisfied_goals): its distinct fluent and derived
//              literals, its numeric constraints, and one part for a goal that is statically false. 0 exactly in the
//              goal states. The goal-count layer order and SIW use the same number.
//   Max, Add   h_max and h_add over the delete relaxation (relaxed_task.hpp): generalized Dijkstra with per-operator
//              counters of unsatisfied preconditions; an axiom combines its preconditions by max in both ; unit action costs by default.
//   FF         the relaxed plan: best supporters by h_max cost, a derived atom takes over the supporter of its axiom's
//              precondition one level below it, every ground action counts once. Among the operators that reach an atom
//              at its final cost, the one of lowest level (1 + the largest level of its preconditions; atoms that cost 0
//              from the start have level 0) supports it, and of those the smallest operator id: no queue order decides.
//              The grounded evaluation of every backend follows this rule; the lifted evaluation (states outside the
//              grounding) keeps its own order.
//   SetAdditive  the set-additive heuristic (after Keyder and Geffner 2008): every proposition gets the achiever
//              set of its h_max best supporter (the operator of the rule of h_FF) plus the
//              member (supporter, proposition), a unary action; an operator's set is the union of its
//              preconditions' sets, and an axiom adds no member of its own. h is the number of members of the union of
//              the goal's sets (unit costs) or the sum of the costs of their actions (real costs). An action that
//              supports two needed propositions is two members, so h >= h_FF for the same supporters; the relaxed plan
//              (preferred operators) is the set of the members' ground actions.
//   H2         h² (Haslum and Geffner 2000): the cost of the most expensive pair of goal literals, from a fixpoint over the
//              costs of all pairs of propositions in which a pair is reached by an operator adding both, or adding one
//              while the other held before and is not deleted (mutexes count). Admissible, and h_max <= h² <= h*. Over the
//              same grounding as h_max: negative literals are the "false" propositions, axioms are 0-cost operators,
//              and a conditional effect is an operator of its own whose pairs also combine with the effects of the same
//              action (a pair added by two effects needs both conditions; only effects without a condition count as
//              deleting for sure). Grounded only: memory and time grow with the
//              square of the number of propositions (make_heuristic refuses more than 8191).
//   LmCut      LM-cut (Helmert and Domshlak 2009) over the same grounding: h_max with supporters, then repeatedly a
//              cut of the justification graph between the state and the goal zone, whose cheapest operator cost is
//              added to h and subtracted from the cut's actions, until h_max of the goal is 0. Admissible: an action's
//              cost is shared by all of its effects (a cut lowers each of its actions once, however many of their
//              conditional effects it holds), and axioms are free operators, which no cut contains. With conditional
//              effects, lowering an action lowers its other effects too and the cuts can sum to less than h_max: h is
//              then h_max. h_max <= LM-cut <= h*. Ties: an operator's h_max supporter is the last of its most
//              expensive preconditions in the grounding's order; while the goal zone is marked, a zero-cost
//              achiever's supporter moves to an equally expensive precondition without zero-cost achievers, else to
//              one already in the goal zone (Fast Downward's border and goal-zone detection).
//   LmCount    the landmark count heuristic of LAMA (Richter and Westphal 2010) over approximate fact landmarks
//              (landmarks/approximate.hpp, possibly-before first achievers): the landmarks the path to a state has not
//              reached, plus the reached ones that must become true again (false goals, and landmarks greedy-necessarily
//              ordered before an unreached one). Unit costs count them, real costs sum the cheapest achiever of each.
//              The landmarks are those of the task's initial state, where paths start; the status of another start
//              state s holds what every path from the initial state to s reaches as far as s shows it (marked as
//              inferred: a landmark needed again only for an ordering and without an achiever is then left out).
//              Path-dependent (below); not admissible. Preferred operators: applicable actions that add a needed one.
//   Perfect    h* from a state space (heuristics/perfect.hpp: heuristics::perfect); make_heuristic refuses it.
//   Custom     a Heuristic subclass of the caller (BestFirstOptions::evaluator), e.g. a learned value function.
// Numeric tasks. The relaxation heuristics ignore numeric conditions
// (of actions, effects and the goal) and numeric effects: they see the task's atoms only.
// Statically false goals (plan::Goal::unsatisfiable: a static literal or a constraint over static functions fails, or
// the goal wants an atom both true and false) are a dead end: every heuristic over the relaxation is +inf in every
// state.
// Costs. Auto (the default): the task's objective, i.e. Unit for a task without action costs and metric, Real
// otherwise. Unit: every action costs 1 and every axiom 0. Real: the task's action costs as the
// relaxation sees them (ActionCosts::relaxed_cost, heuristics/action_costs.hpp): exact for integral and decimal costs
// (zero and fractional costs included), rounded down for others, and 0 for an action whose cost depends on the state
// (and for every action under a state metric), so h_max and h² stay admissible for non-negative costs. A heuristic
// with unit costs on a task whose actions cost less than 1 overestimates: A* is then not optimal.
// Evaluation. Grounded (the relaxed task is built on first use, within the budget) or lifted (a cost-bucketed semi-naive
// fixpoint over lifted matchers; the fallback beyond the budget and for states outside the grounded relaxation). h_max,
// h_add and h_FF have both; set-additive and h² are grounded only: make_heuristic throws std::invalid_argument for
// Evaluation::Lifted and std::runtime_error when the grounding exceeds the budget, and an evaluation throws
// std::runtime_error for a state outside the grounding (which only a state not reachable from the initial state is)
// and for a goal of evaluate(s, goals) with a negative literal over an atom that holds in s and that no operator or goal
// of the task uses negatively (the grounding has no proposition for its negation).
//
// LM-cut and landmark count are grounded only, like set-additive and h².
//
// Path-dependent heuristics (path_dependent(): landmark count). The value of a state depends on the path that reached
// it, through a status a search keeps per node (status_words() words):
//   - the start state s:                    initial_status(s, out)
//   - a transition s --a--> t:               progress(status(s), s, a, t, out) is t's status through this transition
//   - t reached again through another path:  merge(status(t), other) combines the two (landmark count: a landmark is
//                                            reached only if every known path reached it, as in Fast Downward)
//   - h of t:                                 evaluate(t, status(t))
// evaluate(s) without a status takes s as the start of the path (evaluate(s, initial_status(s))). The best-first searches
// (search/best_first.hpp, search/astar_iw.hpp) keep the statuses; heuristics that are not path-dependent ignore them.
//
// A Heuristic holds per-thread scratch: create one per search thread. Heuristics made from the same Options share the
// grounding when Options::relaxed is set (use ground() to build it once).

#include "mymyr/core/types.hpp"
#include "mymyr/heuristics/relaxed_task.hpp"
#include "mymyr/search/control.hpp"
#include "mymyr/state/state.hpp"
#include "mymyr/successor/action.hpp"

#include <functional>
#include <limits>
#include <stdexcept>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace mymyr
{
class Task;
}

namespace mymyr::heuristics
{
using Value = f64;
inline constexpr Value k_dead_end = std::numeric_limits<f64>::infinity();

enum class Kind : u8
{
    Blind,
    GoalCount,
    Max,
    Add,
    FF,
    Custom,  // a Heuristic the caller implements (a learned value function, a Python callable); make_heuristic refuses it
    SetAdditive,
    H2,
    Perfect,  // h* from a state space: heuristics::perfect (heuristics/perfect.hpp); make_heuristic refuses it
    LmCut,
    LmCount,
};

enum class Costs : u8
{
    Unit,  // every action 1, axioms 0
    Real,  // the task's action costs (ActionCosts::relaxed_cost)
    Auto,  // the task's objective: Unit for a task without action costs and metric, else Real
};

/// Costs::Auto resolved for `task` (Unit or Real); Unit and Real as they are. Throws std::invalid_argument for a
/// metric mymyr refuses (ActionCosts).
[[nodiscard]] Costs resolve_costs(const Task& task, Costs costs);
/// Whether heuristic values with `costs` are lower bounds in the units of the task's objective: Real and Auto, and
/// Unit on a task whose objective counts actions (no action costs and no metric). Unit costs on a task whose actions
/// cost less than 1 can overestimate.
[[nodiscard]] bool objective_costs(const Task& task, Costs costs);

enum class Evaluation : u8
{
    Auto,      // grounded within the budget, lifted beyond it and for states the grounding does not cover
    Grounded,  // grounded; throws std::runtime_error if the grounding exceeds the budget
    Lifted,    // lifted only
};

[[nodiscard]] const char* to_string(Kind k) noexcept;
/// "blind", "goal_count", "max", "add", "ff", "set_additive", "h2", "lmcut", "lmcount" (to_string's names). Throws
/// std::invalid_argument for other names, including "perfect" (made by heuristics::perfect).
[[nodiscard]] Kind parse_kind(std::string_view name);

struct Options
{
    Kind kind = Kind::FF;
    Costs costs = Costs::Auto;
    Evaluation evaluation = Evaluation::Auto;
    GroundingBudget budget;
    /// A grounding to use instead of building one (share it between heuristics and threads).
    std::shared_ptr<const RelaxedTask> relaxed;
};

/// Builds the grounding for `task` (nullptr beyond the budget), to share through Options::relaxed.
[[nodiscard]] std::shared_ptr<const RelaxedTask> ground(const Task& task, const GroundingBudget& budget = {}, GroundingStats* stats = nullptr);

/// Thrown by an evaluation that the interrupt hook (Heuristic::set_interrupt) stopped.
struct Interrupted : std::runtime_error
{
    Interrupted() : std::runtime_error("mymyr: heuristic evaluation interrupted") {}
};

struct HeuristicStats
{
    u64 evaluations = 0;
    u64 grounded = 0;  // evaluations by the grounded relaxation
    u64 lifted = 0;    // evaluations by the lifted fallback
    u64 dead_ends = 0;
    double grounding_seconds = 0;
};

class Heuristic
{
public:
    virtual ~Heuristic() = default;

    [[nodiscard]] virtual Kind kind() const noexcept = 0;
    /// h of s for the task's goal. +inf marks a dead end of the relaxation.
    virtual Value evaluate(StateView s) = 0;
    /// h of s for "any of these goals": the minimum over the goals (search GoalSpec::AnyOf).
    virtual Value evaluate(StateView s, std::span<const search::GoalSpec::AtomGoal> goals) = 0;
    /// h of every state of `states` into `out` (the same length), for the task's goal. The default evaluates them one
    /// by one. An evaluator whose cost is dominated by the call itself (a learned model on an accelerator) overrides
    /// it together with batched().
    virtual void evaluate_batch(std::span<const StateView> states, std::span<Value> out)
    {
        for (usize i = 0; i < states.size(); ++i)
            out[i] = evaluate(states[i]);
    }
    /// Whether searches should hand states over in batches: eager A* and eager GBFS the new successors of each
    /// expansion, beam search those of each layer. False for the library's heuristics (one call per state).
    [[nodiscard]] virtual bool batched() const noexcept { return false; }

    /// FF and set-additive: the ground actions of the relaxed plan of the last evaluation (set-additive: those of the
    /// members of the union of the goal's achiever sets). An applicable action is a preferred operator when it is one
    /// of them.
    [[nodiscard]] virtual bool provides_preferred() const noexcept { return false; }
    [[nodiscard]] virtual bool preferred(const ActionLabel& /*action*/) const { return false; }
    [[nodiscard]] virtual std::vector<Action> relaxed_plan() const { return {}; }

    // ------------------------------------------------------------------------------------ path-dependent heuristics
    /// Whether the value of a state depends on the path to it (see above).
    [[nodiscard]] virtual bool path_dependent() const noexcept { return false; }
    /// Words of a node's status (0 for heuristics that are not path-dependent).
    [[nodiscard]] virtual u32 status_words() const noexcept { return 0; }
    /// The status of the start state s of a path into `out` (status_words() words).
    virtual void initial_status(StateView /*s*/, std::span<u64> /*out*/) {}
    /// The status of `child` reached from `parent` (whose status is `parent_status`) by `action`, into `out`.
    virtual void progress(std::span<const u64> /*parent_status*/, StateView /*parent*/, const ActionLabel& /*action*/,
                          StateView /*child*/, std::span<u64> /*out*/)
    {
    }
    /// Combines the status `into` of a state with the status `other` of the same state through another path; returns
    /// whether `into` changed. The default keeps what both have (bitwise and).
    virtual bool merge(std::span<u64> into, std::span<const u64> other) const
    {
        bool changed = false;
        for (usize i = 0; i < into.size(); ++i)
        {
            const u64 x = into[i] & other[i];
            changed |= x != into[i];
            into[i] = x;
        }
        return changed;
    }
    /// h of s reached on a path with the given status (heuristics that are not path-dependent: evaluate(s)).
    virtual Value evaluate(StateView s, std::span<const u64> /*status*/) { return evaluate(s); }

    /// Whether h is admissible for the task's goal and objective: h(s) <= h*(s), the cost of a cheapest plan from s,
    /// in every state s, when action costs are non-negative. True for blind, h_max, h² and LM-cut with objective costs
    /// (objective_costs), and for the perfect heuristic with them; false for the others and for a caller's heuristic.
    /// h = +inf is then a dead end on every path. Searches prune by g + h against a cost bound only with an admissible
    /// heuristic (search/best_first.hpp).
    [[nodiscard]] virtual bool admissible() const noexcept { return false; }

    [[nodiscard]] const HeuristicStats& stats() const noexcept { return m_stats; }
    /// Long evaluations (the lifted fallback's enumeration) poll `stop` and throw Interrupted once it returns true.
    /// Searches set it to their deadline and cancellation token. Empty: never interrupted.
    void set_interrupt(std::function<bool()> stop) { m_interrupt = std::move(stop); }
    /// The grounding in use (nullptr for blind, goal count, lifted evaluation or a grounding beyond the budget).
    [[nodiscard]] virtual std::shared_ptr<const RelaxedTask> relaxed() const { return nullptr; }

protected:
    HeuristicStats m_stats;
    std::function<bool()> m_interrupt;
};

/// Throws std::invalid_argument for unsupported combinations (real costs of 2^31 units or more, Evaluation::Lifted for
/// set-additive, h², LM-cut and landmark count) and for Kind::Custom and Kind::Perfect, std::runtime_error when the
/// grounding of a grounded-only kind exceeds the budget.
[[nodiscard]] std::unique_ptr<Heuristic> make_heuristic(const Task& task, const Options& options = {});
}  // namespace mymyr::heuristics
