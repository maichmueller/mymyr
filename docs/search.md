# Search

`mymyr.search` provides layer-based searches, best-first searches (A*, weighted A*, GBFS and a heuristic beam),
enforced hill-climbing and an anytime search, and a plan validator. Every search returns a result with the same
fields, `status`, `solved`, `plan`, `cost`, `goal_state`, `stats` (a `search.Statistics`) and `message`, beside fields
of its own; its options follow the [API conventions](conventions.md) (`threads=`, `seed=`, the budgets, `width=` and
`max_width=`).

```python
from pathlib import Path

import mymyr
from mymyr import search

data = Path("tests/data/pddl/counters")
task = mymyr.Task.from_pddl(data / "domain.pddl", data / "p01.pddl")

result = search.brfs(task, layer_order="goal_count", beam_width=8)
print(result.status, result.solved, len(result.plan), result.cost, result.stats.expanded)

best_first = search.astar(task, heuristic="max")
print(best_first.status, best_first.cost, len(best_first.plan), best_first.stats)
```

## Layer-based search

`brfs` is breadth-first search. `iw`, `iw_pass` and `siw` use novelty pruning; `liw` restricts novelty with fact
landmarks. `abstracted_iw` and `projective_iw` use abstracted features. `rollout_iw` samples a rollout. The largest
novelty width of a ladder of IW passes is `max_width` (`iw`, `siw`, `liw`, the rollouts); a single pass takes `width`
(`iw_pass`, `abstracted_iw`, `astar_iw`). `astar_iw` is weighted A* with minimum-g novelty
pruning; it requires a classical task with unit action costs and does not guarantee an optimal plan.

For `iw(max_width=1)`, `iw_pass(width=1)`, `abstracted_iw(width=1)` and `projective_iw`,
`incremental_first_applicability=True` processes a ground action only until its add features have been
novelty-tested. Below the root, bindings are discovered from added positive preconditions and deleted negative
preconditions. Numeric or derived applicability, witness pruning, noncanonical order and blocked states retain
full enumeration with the same action filter. Incremental discovery runs on one thread and supports every layer
order, including beams with `beam_novelty="all_tested"`. It refuses `max_next_layer_states`, whose cut leaves
expansions incomplete, and the survivors-only beams, which mark only the kept successors, so that an action whose
successor the beam dropped can be novel again elsewhere.
`precheck_add_effects=True` rejects a successor before constructing its state when all its add features are already
marked, including with an observer. Abstracted IW checks abstracted features; plain IW checks atoms. The unobserved
fast path uses the precheck automatically, also on the threads of a beam's layer step, falling back on
conditional-effect tasks for abstracted IW.

Both options preserve admitted states, parents, actions, depths and node id order, including the optimized IW(1)
root rule. They omit skipped transitions from `on_generate`, `on_prune`, `on_transition` and recorded transition
trees. `generated` counts processed actions; a prechecked action counts as generated but has no transition row.
`on_progress` still runs immediately after `on_expand`, before generating successors. In the width-0 pass of the
ladder, either option skips generation below the root, where every successor is pruned. Conditional effects,
widths above one, landmark novelty and transition ordering raise `ValueError` when either option is requested.

Layer orderings are `"queue"`, `"in_order"`, `"reverse"`, `"randomized"` and `"goal_count"`, which ranks states by their
[goal count](conventions.md#names), the value of the heuristic of that name: fewest unsatisfied goals first
(`prefer_more_satisfied_goals=False`: most first). `seed=` fixes randomized orders.
`max_next_layer_states=` caps a generated layer. Ordered IW-family and BrFS searches can use `beam_width=` (not with
`max_next_layer_states=`) to keep the best states of each next layer; `beam_novelty="all_tested"` marks every
novelty-tested successor, while `"survivors_only"` commits novelty only for retained states. The latter is not
supported by LIW, and the two modes are equivalent for BrFS. `randomize_ties=True` uses `seed=` for equal scores. Every
search that takes these options raises `ValueError` for a combination it does not support (a `beam_width=` or a
`max_next_layer_states=` with `"queue"`, the default, both together, a zero width or limit, `randomize_ties=True`
without `"goal_count"`) before it starts. A layer beam is different from `search.beam`, which is heuristic best-first
search with a fixed queue width.

LIW requires `beam_novelty="all_tested"`. The IW family raises `ValueError` for `threads > 1` without a beam,
and a relaxed survivor beam rejects an observer, blocked states, a successor order or `tree="transitions"`.
Native C++ entry points throw `std::invalid_argument` for these layer and thread option errors.

`threads=` runs a layer beam's step (successor generation, scoring and read-only novelty tests) on that many threads
(`0`: one per hardware thread) for `brfs` and the IW family. With `"all_tested"` and `"survivors_only"` the plan and
every count equal the single-threaded search's, ties and seeds included; an observer or blocked states keep the
step on the calling thread. `threads > 1` without a beam is refused, except by the plain `brfs`, which has its own
parallel layers.

`beam_novelty="relaxed_survivors_only"` (with `layer_order="goal_count"`; not supported by LIW) is the relaxed
survivors-only beam: a layer's transitions, in generation order, are split into `min(threads, ceil(n / beam_chunk))`
contiguous parts (`beam_chunk=1024` by default). Each part keeps its best `beam_width` successors by the read-only
novelty test; the kept ones of all parts enter in rank order, skipping states seen before, until `beam_width` entered;
then the survivors-only replay commits novelty. Since the parts follow the thread count, so can the result: it is
deterministic for a given thread count and seed, and does not depend on the thread count when a layer has at most
`beam_chunk` transitions.

```python
exact = [search.iw(task, max_width=2, layer_order="goal_count", beam_width=4, threads=t) for t in (1, 4)]
print(exact[0].status == exact[1].status, exact[0].passes[-1].expanded == exact[1].passes[-1].expanded)

relaxed = search.brfs(task, layer_order="goal_count", beam_width=4,
                      beam_novelty="relaxed_survivors_only", beam_chunk=64, threads=4)
print(relaxed.status, len(relaxed.plan))
```

`astar` and `gbfs` accept `lazy=True` for lazy successor scoring, a heuristic, and its costs: `costs="auto"` (the
default: the task's objective), `"unit"` or `"real"` (see the heuristics guide). The
best-first `beam` also takes a heuristic and `beam_width=`. IW, SIW and LIW support numeric tasks, but their novelty
counts atoms only: a successor that changes numeric fluents alone is not novel, so a goal that needs numeric progress
without new atoms is out of their reach (they end `EXHAUSTED` where BrFS and the best-first searches find a plan). The
other best-first algorithms also handle numeric conditions, effects and metric costs. AStarIW does not accept numeric tasks.

## Weighted A*, enforced hill-climbing and the anytime search

```python
weighted = search.astar(task, heuristic="ff", weight=2)
climbed = search.ehc(task)                       # h_FF, helpful actions first, GBFS when hill-climbing fails
print(weighted.status, weighted.cost, climbed.status, climbed.ehc.lookaheads)

anytime = search.anytime_astar(task, heuristic="ff", max_seconds=10)
print([(s.cost, s.weight) for s in anytime.solutions], anytime.optimal)
```

### Weighted A*

`astar(task, weight=w)` is A* with f = g + w·h in place of g + h, eager or lazy (`lazy=True`); it is the same search as
A*, and `weight=1` (the default) is A* with the same expansions. The weight is finite and at least 1; it need not be an
integer (`queue="auto"` then uses a heap; `queue="bucket"` refuses a fractional weight). Ties are broken as in A*:
lower h first, then first in, first out, and goal states first among equal f, so the search is deterministic.

The plan costs at most w times the optimal cost C\* when the heuristic is admissible (`blind`, `max`, `h2`, `lmcut`,
`perfect`, with `costs="auto"`), the goal is the task's (or a list of alternatives; not a callable) and action costs
are non-negative:

- eager weighted A* with reopening (`reopen=True`, the default) for every admissible heuristic;
- eager weighted A* without reopening for a consistent heuristic (`blind`, `max`): a state is then expanded at most
  once and the bound still holds;
- lazy weighted A* with `lazy_requeue=True` (the default) for a consistent heuristic.

Real and unit costs, zero-cost actions and numeric metrics behave as in A*. A path-dependent heuristic (`lmcount`)
gets the status of each node as in A*: a state reached on several paths keeps the merge of their statuses, and eager
search evaluates a state again when a cheaper path reaches it.

`cost_bound=c` restricts the search to plans cheaper than `c`: a state whose g is at least `c` is not opened, and with
an admissible heuristic of the task's goal neither is a state whose g + h is. `EXHAUSTED` then means that the search
space holds no plan cheaper than `c`. The bound needs non-negative action costs: a transition that lowers g makes the
search fail (`FAILED`). The weight and the bound are A*'s: `gbfs` and `beam` do not take them.

### Enforced hill-climbing

`ehc(task)` is enforced hill-climbing (Hoffmann and Nebel 2001). From the current state, the start state first, a
breadth-first lookahead looks for a state with a strictly smaller h; the search commits to the first one it finds,
appends the path to it to the plan and continues from there. The lookahead evaluates a state when it pops it: a state
with h = ∞ is a dead end and is dropped, a state with a smaller h ends the lookahead, any other state is expanded. A
goal state ends the search as soon as it is generated. Within one lookahead every state is entered once, by the first
path that reaches it; a later lookahead may enter it again. The lookahead counts actions (it is breadth-first, also
with action costs), while g and the plan cost are the task's metric.

| Option | Default | Meaning |
| --- | --- | --- |
| `heuristic` | `"ff"` | any heuristic of `astar`, also one written in Python |
| `helpful_actions` | `"auto"` | `"first"`: expand with the heuristic's preferred operators only, and repeat a lookahead that finds no better state with every action; `"only"`: preferred operators only; `"off"`: every action; `"auto"`: `"first"` when the heuristic gives preferred operators, `"off"` otherwise |
| `fallback` | `"gbfs"` | when hill-climbing fails, eager greedy best-first search from the start state with the same heuristic and the rest of the budget; `"none"`: return `EXHAUSTED` (hill-climbing failed, which does not prove the task unsolvable) |

The preferred operators (FF's helpful actions) are the applicable actions of h_FF's relaxed plan (and of
set-additive's), evaluated grounded; the landmark count's are the actions that add an atom of a landmark the state
still needs; a heuristic written in Python gives them with `preferred_actions()`. `"first"` and `"only"` with a heuristic that
has none return `FAILED` with a message.

Hill-climbing is incomplete: it fails in a dead end it commits to, and with helpful actions also on a plateau whose
exits are not helpful. With the default fallback the search is complete on finite state spaces (GBFS is). `result.ehc`
counts the lookaheads, the improvements, the retries with every action, the longest lookahead, and tells whether
hill-climbing failed and the fallback ran; `stats`, `evaluations` and `dead_ends` count both phases.

A path-dependent heuristic (`lmcount`) gets, for every state of a lookahead, the status progressed along the path the
lookahead took from the current state, without merging other paths: the committed state's status is the status of
the plan up to it.

On a GPU, [`cuda.ehc`](cuda.md#device-searches) runs the same hill-climbing with the lookaheads expanded and evaluated
in batches.

### Anytime search

`anytime_astar(task)` is restarting weighted A* (Richter, Thayer and Ruml 2010; the iterated searches of LAMA).
Iteration k runs weighted A* from the start state with the weight `weights[min(k, len(weights) - 1)]` and the cost
bound of the best plan found so far, so every plan it finds is cheaper than the one before. Every iteration starts
afresh; the heuristic is built once and shared.

| Option | Default | Meaning |
| --- | --- | --- |
| `weights` | `(5, 3, 2, 1)` | the weight schedule: non-empty, finite, at least 1 and non-increasing; the last weight repeats |
| `heuristic` | `"ff"` | any heuristic of `astar` |
| `lazy` | `False` | lazy weighted A* iterations (with `lazy_requeue`, `preferred_operators` and the list weights of `astar`) |
| `cost_bound` | `None` | the bound of the first iteration |

The other options are those of `astar` and apply to every iteration. `max_seconds`, `max_states` and `max_expanded`
bound the whole search (an iteration gets what the earlier ones left), `max_expanded_local` the expansions of each
iteration and `max_depth` the depth within each iteration. The search ends when

- an iteration exhausts its search space: no plan is cheaper than the best one. With `reopen=True` (the default) and
  no `max_depth` this proves the plan optimal (`result.optimal`);
- an eager iteration with weight 1 and an admissible heuristic of the task's goal finds a plan with reopening: A*'s
  plan is optimal (`result.optimal`);
- a budget, the cancellation or an observer stops an iteration.

The status is `SOLVED` when any iteration found a plan, also when a budget stopped the search later; `plan` and `cost`
are the best plan's. `result.solutions` lists every improved plan in the order found with its cost, time, weight and
iteration, and `result.iterations` every iteration with its weight, bound, status and statistics. An observer gets
`on_solution(plan, cost)` for every improved plan as it is found and `on_pass(iteration, stats)` after every iteration,
besides the events of the iterations themselves (with each iteration's own state ids).

A cost bound prunes by g, and with an admissible heuristic also by g + h, so an iteration that cannot improve ends
when its open list runs dry; with an inadmissible heuristic such as h_FF the last iteration expands every state
cheaper than the best plan before it proves the plan optimal, and a time budget usually ends the search first.

On a GPU, [`cuda.astar`](cuda.md#device-searches) takes `weight=` and `cost_bound=` with the same meaning, and
`cuda.anytime_astar` runs the same schedule (without `lazy=True`).

### Differences from Fast Downward and FF

- Weighted A*: Fast Downward's `eager_wastar(..., w=...)` orders by f = g + w·h, then h, first in first out, as
  mymyr does, and reopens closed states by default, but its weight is an integer. It tests the goal when it expands a
  state; mymyr recognizes a goal state when it is generated and returns it when it is the minimum, goal states first
  among equal f, so on the last f-layer it can stop earlier. Fast Downward searches the task its translator produces:
  facts and operators that cannot matter are gone, so states that differ only in them are one state there (see the
  LM-cut differences above), and the expansions differ also with the same heuristic values.
- Enforced hill-climbing: Fast Downward's `ehc(h, preferred=[h])` orders the lookahead by g, so with action costs it
  is a uniform-cost lookahead, not a breadth-first one. It keeps one search space for the whole run: a state seen in an
  earlier lookahead is never entered again, while every mymyr lookahead starts afresh. It tests the goal when it
  commits to a state, mymyr when it generates one. Its `preferred_usage=PRUNE_BY_PREFERRED` (the default) is
  `helpful_actions="only"`; `RANK_PREFERRED_FIRST` expands every action and orders the preferred successors first, which
  mymyr does not offer. When hill-climbing fails Fast Downward stops (`fallback="none"`).
- FF's helpful actions are the applicable actions that add a goal of the relaxed plan's first layer, also those the
  relaxed plan did not choose; mymyr's are the actions of the relaxed plan itself, as Fast Downward's preferred
  operators of h_FF. FF restricts the lookahead to helpful actions and, when hill-climbing fails, starts a complete
  best-first search from the initial state; `helpful_actions="only"` with the default fallback is the closest mode,
  and the default `"first"` retries a failed lookahead with every action before it gives up.
- Anytime search: LAMA runs Fast Downward's `iterated` search over lazy GBFS and lazy weighted A* with the weights 5,
  3, 2, 1, repeating the last, with h_FF and the landmark count together, preferred operators and action costs plus
  one in the heuristics. mymyr's anytime search is the restarting weighted A* core with one heuristic: eager by
  default, `lazy=True, lazy_requeue=False` keys successors as Fast Downward's lazy search does. Fast Downward prunes a
  successor whose g reaches the bound; mymyr also prunes by g + h with an admissible heuristic. A Fast Downward
  iteration that finds no plan passes on to the next weight; in mymyr an exhausted iteration ends the search, since no
  cheaper plan exists.

## LM-cut and the landmark count

`"lmcut"` (also `"lm_cut"`) and `"lmcount"` (also `"lm_count"`, `"landmark_count"`) are heuristic kinds of
`search.Heuristic`, of every search's `heuristic=` and of the CLI's `--heuristic`.

```python
from pathlib import Path

import mymyr
from mymyr import search

data = Path("tests/data/pddl/gripper")
task = mymyr.Task.from_pddl(data / "domain.pddl", data / "p01.pddl")
s = task.initial_state

print(search.Heuristic(task, "max")(s), "<=", search.Heuristic(task, "lmcut")(s))
optimal = search.astar(task, heuristic="lmcut")
print(optimal.cost, optimal.stats.expanded, optimal.expanded_until_last_jump)

lmcount = search.Heuristic(task, "lmcount")
status = lmcount.initial_status(s)
a = task.applicable_actions(s)[0]
t = task.apply(s, a)
status = lmcount.progress(status, s, a, t)  # the landmarks reached on the path s, t
print(lmcount(t, status), lmcount(t))       # along the path, and with t as its start
print(search.gbfs(task, heuristic="lmcount", lazy=True).status)
```

Both evaluate the grounded delete relaxation that `max`, `add` and `ff` use (`share=` reuses one grounding). They have
no lifted evaluation: `evaluation="lifted"` raises `ValueError`, and a state outside the grounding (only a state that
the initial state cannot reach) raises `RuntimeError`. Like the other relaxation heuristics they ignore numeric
conditions and effects. Negative preconditions count through a proposition per atom used negatively, true when the
atom is false. [`rl.RowHeuristic`](heuristics.md#batches-of-rows) values rows of states with `"lmcut"` on every backend,
and the CUDA device searches take it, with the values of `search.Heuristic`; both refuse `"lmcount"`.

### LM-cut

LM-cut (Helmert and Domshlak 2009) is admissible, `h_max <= LM-cut <= h*`, so A* with it finds optimal plans. It
computes h_max with a supporter per operator (a most expensive precondition), marks the goal zone (the propositions
that reach the goal through zero-cost operators and their supporters), takes the cut (the operators reachable from the
initial state without entering the goal zone that have an effect in it), adds the cut's cheapest cost to the value and
subtracts it from the cut's operators, and repeats until the goal costs 0.

- Ties: an operator's supporter is the last of its most expensive preconditions in the grounding's order (the
  action's precondition, then the condition of the effect, each in the order of the schema). While the goal zone is
  marked, a zero-cost achiever's supporter moves to an equally expensive precondition without zero-cost
  achievers, else to one in the goal zone (Fast Downward's border and goal-zone detection).
- The goal is an operator of cost 0 too, with the goal's atoms as its preconditions: in the task's order for the task's
  goal, and in ascending order (the grounding's) for a goal given in its place (a search's `goal=`, the goal masks of
  rows). The order decides ties, so one goal given in these two ways can have two values.
- Costs: unit costs, or the task's action costs on the relaxation's integer scale (`costs="real"`): zero and
  fractional costs are exact up to 6 decimal places.
- Conditional effects: the relaxation has an operator per effect, but an action's cost is charged once. A cut lowers
  each of its actions once, however many of the action's effects it holds: every plan applies some action of the cut,
  so the cuts form a cost partitioning over actions. Effects of one action with the same conditions are one operator,
  and an effect whose static condition fails is left out. Lowering an action lowers its other effects too, so the cuts
  can sum to less than h_max; the value is then h_max.
- Derived predicates: the axioms are operators of cost 0, which no cut contains.
- A search goal of several alternatives (`goal=[...]`): the smallest value over them.

### Landmark count

The landmark count of LAMA (Richter and Westphal 2010), with Fast Downward's landmark progression. The landmarks are
`approximate_fact_landmarks` with sound first achievers (`first_achievers="possibly_before"`), derived atoms
(`include_derived_atoms=True`), greedy-necessary orderings and disjunctive landmarks of up to four atoms, one level
deep. Every plan makes each of them true at some point.

The value of a state depends on the path to it, through the landmarks the path reached (true in one of its states).
The needed landmarks are those not reached, and the reached ones that are false in the state and either a goal atom
or ordered greedy-necessarily before a landmark not reached. With unit costs the value is their number. With real
costs it adds, per needed landmark, the cheapest cost of its first achievers (not reached yet) or of all its achievers
(needed again); a landmark with a derived atom costs the cheapest action. A needed landmark without such an achiever
makes the state a dead end. The landmark count is not admissible (one action can achieve several landmarks).

The best-first searches (`astar`, `gbfs`, `beam`, `astar_iw`) keep the reached landmarks per node: a transition adds
those true in the successor, and a state reached on several paths keeps the landmarks all of them reached. The eager
searches evaluate a new state after generating every successor of its parent, so its status holds the other paths
from that parent too; the lazy searches evaluate when they pop it. Eager A* evaluates a state again when a cheaper path
reaches it. `initial_status`, `progress`, `merge` and `h(state, status)` give the same steps to a search written in
Python.

The landmarks are those of the task's initial state, where the paths start. A search started in another state
(`start=`), and a `Heuristic` called on a state alone, infer the start's status from the state: the landmarks true in
it or in the initial state, and those ordered greedy-necessarily before a landmark true in it but not initially, since
every path from the initial state reached them. Such a status (and every status merged with it) is marked inferred, and
a landmark that it needs again only for an ordering and that no action achieves does not make the state a dead end: the
path to the state may have reached the later landmark.

Preferred operators (the lazy searches' preferred list, `preferred_actions(state, status)`): the applicable actions
with an effect that fires in the state and adds an atom of a needed landmark that is false there.

A search goal of several alternatives fails (`Status.FAILED`): the landmarks are those of the task's goal. There is no
admissible variant (cost partitioning over the landmarks).

### Differences from Fast Downward

Fast Downward (`lmcut()`, and `landmark_sum(lm_factory=lm_rhw())` for the landmark count) works on the SAS+ task its
translator produces; mymyr works on the PDDL atoms. This accounts for most of the differences:

- State space: the translator drops facts and operators that cannot matter for the goal, and states that differ only
  in them are one state for Fast Downward. A* can then expand far fewer states there, also with the same heuristic
  values (and even without a heuristic).
- Language: Fast Downward's LM-cut refuses conditional effects and axioms that its translator does not simplify away.
  mymyr's LM-cut supports both: conditional effects through action-level cost sharing (each cut lowers an action
  once), derived predicates as free operators. Effects whose static condition fails never fire and are left out, as
  the translator does; the other relaxation heuristics (`max`, `add`, `ff`) keep them.
- LM-cut ties: Fast Downward takes the first of an operator's most expensive preconditions in the order of its SAS+
  variables, mymyr the last in the order of the grounding. On ties the cuts can differ, and so can the value (both are
  admissible) and the number of states A* expands before its last f-layer, in either direction.
- Negated atoms: Fast Downward has a fact for an atom being false, so a negative goal (snake: `(not (ispoint ?p))`) is
  a landmark there. mymyr's landmarks are positive atoms; a negative precondition costs 0 in LM-cut when the atom is
  false and is otherwise achieved by an action deleting it.
- Landmark generation: Fast Downward's RHW factory also follows the domain transition graphs of the SAS+ variables
  (lookahead landmarks) and finds reasonable orderings. On some tasks it finds many more landmarks (rubiks cube: about
  twice as many, which lets its greedy search solve tasks that mymyr's landmark count alone does not). mymyr finds
  derived atoms as landmarks too.
- Landmark progression: Fast Downward also stores the landmarks still needed per state (joined over the paths into a
  state) and requires a landmark again through its reasonable orderings. mymyr computes the needed landmarks from the
  reached ones and the state; for goals and greedy-necessary orderings, mymyr's only orderings, both give the same
  landmarks.
- States off the path: Fast Downward assumes its heuristic sees states reached from the initial state; mymyr infers the
  status of another start state (above).

### Landmark graphs

A `FactLandmarkGraph` (from `approximate_fact_landmarks`, `lifted_fact_landmarks`, or given atoms) names its atoms by
canonical id, a property of the task's content: the same in every process and under lazy atom slots. It pickles as
its task, the task's content fingerprint and its arrays; loading checks the fingerprint and validates the arrays, and
nothing is computed again. `to_arrays()` gives the same arrays (NumPy, documented on the method) and
`FactLandmarkGraph.from_arrays(task, arrays)` reads them back, validated against the task, for a cache of your own:

```python
import pickle

g = search.approximate_fact_landmarks(task, first_achievers="possibly_before")
blob = pickle.dumps(g)                    # with the task; or np.savez(path, **g.to_arrays())
g = pickle.loads(blob)
g.achievers(g.landmarks[0])               # the achiever index travels with the graph
```

The arrays include `fingerprint`, a `uint64[1]` array containing the task's content fingerprint. Loading into a task
with a different fingerprint raises `ValueError`, even when its objects and predicates match. Arrays without this
entry are accepted with structural validation only; their task identity cannot be checked.

The achiever index dominates the size: a row of 4 (W + 1) bytes per ground action of the grounding (W: the widest
schema) plus the achiever lists.

A graph made from given atoms has no achiever index unless `achiever_index=True`: then the task is grounded as
`approximate_fact_landmarks` grounds it. Both accept `max_operators=5_000_000`, `max_bindings=100_000_000`,
`max_seconds=60.0` (`None`: unlimited), and `max_ground_actions=None` (unlimited; bounds the ground actions the index
lists); exceeding any limit raises `RuntimeError`. The index is computed for the given landmarks, with first
achievers by `first_achievers=` (`"hmax"` or `"possibly_before"`):

```python
subgoals = search.FactLandmarkGraph(task, ["(at ball1 roomb)", "(free left)"], achiever_index=True)
subgoals.unique_achiever("(at ball1 roomb)")
```

First achievers are computed from the task's initial state, including for hand-made subgoal sets taken from later
states. The constructor accepts fluent and derived atoms in landmarks, disjunctive sets and orderings. Derived atoms
have no action achievers because axioms derive them; the graph's `achieved` / `unachieved` queries see fluent atoms
only.

On the landmarks of `approximate_fact_landmarks` with the same `first_achievers`, the rebuilt index equals the
generator's, with one exception: with `"possibly_before"` the generator lists first achievers only for the atoms it
expanded, the rebuild for every fact landmark and disjunctive member, so `first_achievers()` of an atom that is not a
fact landmark can differ. To keep a computed index exactly, pickle the graph (or keep its arrays).

## Goals, budgets and callbacks

Common search options include `start=`, `goal=`, `blocked_states=`, `max_states=`, `max_expanded=`, `max_depth=`,
`max_seconds=` and `max_bytes=`. Budgets bound the whole search, every pass of an IW ladder, every SIW subproblem
and every anytime iteration together (`max_bytes=` excepted, see below); the searches made of several passes take `max_expanded_local=` for the expansions of each pass
([API conventions](conventions.md)). `max_states=` counts the states a search stores, the start state included (IW:
the nodes of the passes' trees): the search stops with `OUT_OF_STATES` at the new state that fills them, inside its parent's expansion, so it
never stores more ([API conventions](conventions.md)); the deadline and the cancellation are checked inside
expansions as well (device BrFS and the numeric device A* and GBFS stop at the same state as the CPU's; the other
GPU searches check `max_states`, the deadline and the cancellation between chunks, and stop once a chunk's new states
reach `max_states`). The IW-family passes keep their trees in storage that never moves, so growing a tree costs no
whole-tree copy between two of those checks (past a memory limit such a copy runs at swap speed). A tree stores each
state as the list of its true atoms when that is smaller than its words (in dense atom mode a state sets few of many
words: 600 true atoms of 200,000 take about 1.2 KB instead of 25 KB), and a tree of
256 MiB or more is freed on a background thread once the search has returned. The same holds for the state stores,
search nodes, open lists and buffered transitions of single-threaded BrFS and the best-first searches: a search stopped
by its deadline or token returns at once instead of returning tens of GB to the system first. At most one such free
runs per process: a search that ends while one is still running frees its own structures before it returns, so
back-to-back searches never hold the memory of several finished searches on top of the running one.

`max_bytes=` bounds the memory a search's own structures hold at once, as `stats.memory_bytes` counts it: the states
and tree nodes, the novelty tables, the open lists, the seen-state sets, the transitions of the expansion being
buffered and the candidates the members of a beam's thread team buffer, as they are filled (`brfs` takes it with the
flat, chunked and compact stores and refuses it with the concurrent one). A buffer emptied for the next expansion
keeps counting the most it has held, since its pages stay resident. With `tree=` the search also holds, from its
start, the dense size the tree's export will allocate (every node as a row of the task's words; with `"transitions"`
also the transition rows and columns), so the budget covers the tree the result carries. It is checked where the
deadline is, also by each member of a beam's thread team as it buffers, and the search then stops with
`OUT_OF_MEMORY`, a status distinct from `OUT_OF_TIME`, `OUT_OF_STATES`, `EXHAUSTED` and `UNSOLVABLE`. Unlike the other
budgets it is not consumed by earlier passes: every pass of a ladder, SIW subproblem and anytime iteration may hold
all of it, less the trees earlier passes recorded, which the result keeps; the parallel searches split it between the
workers that run at once.

`max_bytes=` does not count, and no check sees, the memory a search uses outside its own structures:

- the heuristic of `astar`, `gbfs`, `beam`, `ehc`, `anytime_astar` and `astar_iw`: its structures and what its
  evaluations allocate. A delete-relaxation heuristic (`"max"`, `"add"`, `"ff"`, ...) grows with the ground actions
  it reaches and can hold far more than the search: `gbfs` with `"ff"`, its default, on a task whose start state has
  4 million applicable bindings of one binary schema holds about 1 GB while `memory_bytes` reaches 35 MB at the
  search's stop. (The landmark status that `"lmcount"` keeps per node is the search's and counted.)
- the successor generator's buffers. In canonical order (the default; with `canonical_order=False`, where a search
  takes it, the generator buffers nothing) a schema of two or more parameters that is not bound in parameter order has
  the bindings it has in one state buffered and sorted before they are emitted: every such schema under forward
  checking (`matching="fc"`, and `"auto"` with more than `fc_free_params` free parameters) and, under fixed matching,
  one whose binding order, which the task chooses from the schema's constraints, is not its parameter order
  ([State encodings](parsing-and-tasks.md#state-encodings) lists these task options). The buffer holds each
  binding's object ids, 4 bytes per parameter, and a 64-bit sort key, two for the radix sort of 65,536 bindings or
  more (32-bit positions instead of keys when the ids do not pack into 64 bits): up to about `4 * arity + 16` bytes
  per binding, roughly 100 MB for 4 million bindings of a binary schema. Each thread a search runs on has its own
  buffer (each thread of a `brfs` or of a beam's layer step run with `threads=`, of `find_rollouts_parallel` and of
  `atomic_goal_portfolio`). The buffers live in the task's workspaces, which keep them after the search, at the size
  they reached, for the next search on the same thread, and free them with the task;
- the widening of recorded trees as `iw`, `iw_pass`, `siw`, `liw`, `abstracted_iw`, `projective_iw` or a rollout of
  `find_rollouts_parallel` returns: when the task's state words (lazy atom slots) grew after a tree was recorded,
  through a later pass of the search or through another search running on the same task at the same time, the tree
  is copied with its rows at the final width, after the last check. While a tree is copied the search holds it twice
  plus its wider rows, and the trees the result carries exceed what `memory_bytes` counted by their wider rows;
- in `find_rollouts_parallel`, the trees of the rollouts that have ended: the result carries every rollout's trees,
  while each rollout's share of the budget (`max_bytes` divided by the result's `threads_used`) counts only its own,
  so with `tree=` the trees can reach `len(seeds) / threads_used` times `max_bytes`;
- what the caller's callbacks allocate while the search runs: an evaluator given as `layer_order=` (given as
  `heuristic=` it is the heuristic above), a callable `goal=` and the methods of an `observer=`; in C++ also a scored
  layer order's `scorer` and an `IwOptions::successor_order` hook.

To keep a search inside a job's memory limit, subtract from the limit what the process holds besides the search (the
task, the interpreter, the caller's data) and a margin for what `max_bytes=` does not see: what one check interval
stores on each thread; the generator's buffers, one per thread the search runs on, each for the most bindings one
schema has in one state; the widening of recorded trees (their wider rows, and while one is copied a second copy of
it); what the callbacks allocate; and, for a search with a heuristic, the heuristic's working memory. Pass what
remains as `max_bytes=`, except to `find_rollouts_parallel` with `tree=`: its trees can reach
`len(seeds) / threads_used` times `max_bytes`, so pass it what remains times `threads_used / len(seeds)`. Measure the
heuristic's working memory on a task of the size the job runs (the process's peak resident set against
`memory_bytes`), or give a heuristic search a job limit with room for it and use `max_bytes=` only to bound the
search's own structures.

On CPU, `goal=` accepts the task goal (`None`), a callable `state -> bool`, one
`mymyr.formalism.GroundCondition`, or a sequence of goals. Each goal in that sequence is a `GroundCondition` or a
sequence of ground atoms and literals; any one that holds ends the search. See [Formula values](formulas.md) for
construction examples. CUDA multi-IW, batched IW(1) and rollouts accept `GroundCondition` goals with fluent/derived
literals and numeric constraints; each batched goal selects one conjunction per search. Callable goals and any-of
alternatives within one device search are not supported; device A*/GBFS use the task goal.
For the task's goal and for goal alternatives the heuristic estimates the goal the search tests, and an infinite value
proves a dead end (the state is pruned; an infinite value at the start state makes the result `UNSOLVABLE`). A
callable goal is opaque to the heuristic, which keeps estimating the task's goal: its values then only order the
states. No state is pruned for an infinite value (such states come after all others), no search reports
`UNSOLVABLE`, A* gives no optimality guarantee, and `anytime_astar` claims `optimal` only when an iteration exhausts
its search space.
`search.CancelToken` supports cancellation from another thread. A search that does not solve the task returns an
empty `plan`; an unsolved `siw` keeps the subplans of the subproblems it solved in `partial_plan`.

`brfs` takes the common options too. It stops at the first goal state it expands and returns a shortest plan
(`SOLVED`); with `threads > 1` it searches layer-synchronously with the same result: status, plan, statistics and
state ids do not depend on the thread count. The layer in which the goal, `max_states` or `max_expanded` stops the
search is settled in id order: its threads stop claiming states and finish only the expansions the result can need,
so the layer briefly holds the successors of at most one chunk of 256 expansions per thread beyond `max_states`,
and worker observers can see the events of those expansions past the stop (an observer without `make_worker` runs the
search on one thread, with the same result and no such events). `max_depth=d`
expands the states of depth below `d` and stores those of depth `d`. `stop_at_goal=False` goes on through the whole
reachable space (for counts such as `num_goal_states`); a goal state reached on the way still makes it `SOLVED` with
that plan, and `exhausted` tells whether every state was expanded. Under `stop_at_goal`, a task goal that no state can
satisfy (statically false) makes the search `UNSOLVABLE` at once, with the start state alone and no expansion; without
it the search still goes through the whole space.

## Negative action costs

A* and its variants (weighted A* with or without a cost bound, lazy A*, the anytime search) need non-negative action
costs: with a negative one, reopening a state can lower its g value without end (a cycle of negative cost is cheaper
on every lap). They check every transition and stop with `FAILED` at the first one that lowers the metric value,
naming both values in `message`. Greedy best-first search, the heuristic beam, enforced hill-climbing and the
layer-based searches close each state once, so they terminate on such tasks; the plan they return is valid, and its
`cost` is the metric value it reaches, which may be negative. The device A*, GBFS and anytime search (and the GBFS
fallback of device enforced hill-climbing) need non-negative costs: they stop with `FAILED` and a `message` at the first
action of negative cost they generate.

```python
domain = """(define (domain d) (:requirements :strips :negative-preconditions :action-costs)
  (:predicates (a) (goal)) (:functions (total-cost))
  (:action refund :parameters () :precondition (not (a)) :effect (and (a) (decrease (total-cost) 1)))
  (:action finish :parameters () :precondition (a) :effect (and (goal) (increase (total-cost) 3))))"""
problem = "(define (problem p) (:domain d) (:init (= (total-cost) 0)) (:goal (goal)) (:metric minimize (total-cost)))"
negative = mymyr.Task(mymyr.Domain.from_string(domain).instantiate_string(problem))
refused = search.astar(negative, heuristic="blind")
print(refused.status, refused.message)  # failed: A* needs non-negative action costs, ...
print(search.gbfs(negative, heuristic="blind").cost)  # 2.0
```

## Validating plans

`search.validate_plan(task, plan)` replays a plan and returns a `PlanValidation`. The plan is IPC plan text (a `str`,
as `format_plan` writes it and the CLI reads it), the path of a plan file (an `os.PathLike`), or a list of `Action`s
as the searches return them; `start=` replays it from another state. Each action must name an action of the task
with as many arguments as its parameters, objects of the parameters' types, and be applicable in the state the ones
before it reached (its precondition holds, derived atoms through the axioms, its effects are defined); its effects
are then applied, conditional and numeric ones included. The goal must hold at the end. The result is truthy when
the plan is valid and carries the plan's `cost` under the task's metric (as the searches report it), the reached
`state` and the parsed `plan`; otherwise `error` (a `search.PlanError`) says why, `step` is the 0-based index of the
first failing action (`len(plan)` when the goal does not hold at the end), `line` its line in plan text, `action`
and `condition` the action and the unsatisfied condition, and `message` all of it in one line.

```python
result = search.gbfs(task)
check = search.validate_plan(task, result.plan)
assert check and check.cost == result.cost

text = search.format_plan(task, result.plan)
broken = search.validate_plan(task, "\n".join(text.splitlines()[1:]))  # drop the first action
print(broken.error, broken.step, broken.message)
```

`mymyr validate DOMAIN PROBLEM PLAN` runs the same check from the [command line](cli.md#validating-a-plan).

## Search trees

Pass `tree="nodes"` or `tree="transitions"` to `iw`, `iw_pass`, `siw`, `liw`, `abstracted_iw`,
`projective_iw` or `find_rollouts_parallel`. The default is `None`; booleans are not accepted. Each recorded
`IwPass.tree` is a `search.SearchTree`. The optimized IW(1) placeholder pass has `tree is None`.
For SIW the passes are in `result.subproblems[i].passes`; for parallel rollouts they are in
`result[i].passes`. Trees use the pass's node ids, which are also the observer ids.

```python
result = search.iw(task, max_width=2, tree="transitions", max_states=10000)
tree = result.passes[-1].tree
print(tree.num_nodes, tree.num_transitions)
print(tree.parent, tree.depth, tree.row_goal)
for node in range(tree.num_nodes):
    begin, end = tree.offsets[node:node + 2]
    successors = tree.rows[tree.t_row[begin:end]]
```

All array attributes are read-only, zero-copy NumPy views. Each view retains the native storage after the result
or tree is deleted. `tree.task` owns the task that interprets the labels and rows. The scalar attributes are
`width`, `words`, `numeric_words`, `label_width`, `num_nodes` and `num_transitions`.

| Arrays | Shape and meaning |
| --- | --- |
| `rows` | uint64 `[R, words + numeric_words]`: distinct state rows, with numeric words last |
| `parent`, `depth`, `schema` | int32 `[N]`: parent node, depth and incoming action schema; root parent/schema are -1 |
| `binding` | int32 `[N, label_width]`: incoming full action bindings, padded with -1; root binding is all -1 |
| `node_flags` | uint8 `[N]`: bit 0 enumerated successors, bit 1 goal, bit 2 skipped expansion, bit 3 dropped by layer selection, bit 4 repeated queue entry |
| `expansion_order` | int32 `[E]`: the nodes with bit 0 or bit 2 set, in the order they were expanded; `E` is the pass's `expanded` count, or one less when `on_progress` stopped the pass (its last expansion is counted but its node is neither flagged nor listed, as it generated no successors) |
| `offsets` | int64 `[N + 1]`: transition CSR offsets; empty for node recording |
| `t_schema`, `t_binding` | int32 `[T]`, `[T, label_width]`: transition action labels with -1 padding |
| `t_row`, `t_child` | int32 `[T]`: successor row and admitted node id (-1 when rejected) |
| `t_outcome` | uint8 `[T]`: numeric `TransitionOutcome` values as [observers](#observers) get them: `OPENED`, `DUPLICATE`, `BLOCKED`, `SELF_LOOP` or `PRUNED` |
| `row_goal` | uint8 `[R]`: the pass's goal test for every row |

Node `i` occupies row `i`. In transition recording, additional distinct successors follow the nodes in
first-generation order. Transitions of each node occupy `offsets[i]:offsets[i + 1]` in generation order.
A width-0 duplicate queue entry refers to the existing node and sets its repeated-entry flag; it does not add
a second row or node. Thus `generated_in_tree + 1` equals the node count for ordinary untruncated passes without
duplicate entries, while beams retain admitted candidates even when selection later drops them.
Node ids follow admission, so with ordered layers (a beam among them) the expansion order differs from the id order:
each layer is expanded in its selected order, which `expansion_order` records.

`tree.states()` returns all rows as `State` objects. `tree.labels()` returns incoming node `Action` objects,
with `None` for the root. Following `parent` and these labels reconstructs the path to any node. These convenience
methods allocate Python objects; array access does not. Trees, passes and results support pickling with the task,
its fingerprint, its lazy slot numbering and the arrays. Lazy rows are zero-padded to the task's word width at the
end of the search; the task's slot numbering interprets them.

Node recording keeps the fast novelty path and moves the retained node storage into the result. Transition
recording materializes every successor and interns distinct rows in native code. Its transition arrays require
`T * (17 + 4 * label_width)` bytes, in addition to distinct rows at `R * 8 * (words + numeric_words)` bytes and
node metadata. Numeric rows retain at least one fluent word, matching the task's numeric row encoding. Existing state and expansion budgets bound exploration; transitions and distinct rejected rows
can still greatly outnumber admitted nodes, so size those budgets for the task's branching factor.

Goal flags always use the search's goal: task, alternatives, a custom callable, or the current SIW subproblem's
goal. A callable is also invoked once for each recorded row whose goal was not tested by the search. Errors in
these calls propagate like other callback errors. Skipped nodes are counted expansions without successor generation;
goal nodes are not expansions. Budget, time and cancellation stops retain each pass's partial tree.

Parallel rollouts record independently on their workers and return trees in seed order, identical at every thread
count for a fixed seed on tasks with fixed atom slots. Array wrappers are created on the calling thread after the
workers join. A recorded IW beam runs its serial step even if `threads > 1` is requested. Transition recording has
the same restrictions as observers for `beam_novelty="relaxed_survivors_only"`.

## Observers

For harvesting IW training data, [search trees](#search-trees) retain native arrays without per-event Python callbacks.

`search.Observer` is the base class of search observers: subclass it, override the events you need and pass an instance
as `observer=` to `brfs`, `iw`, `siw`, `astar`, `gbfs`, `beam`, `ehc`, `anytime_astar`, `astar_iw` or the IW family
variants. The events are `on_start(state)`, `on_expand(id, state)`, `on_generate(parent, action, child, state, is_new)`,
`on_prune(parent, action, state)`, `on_pass(width, stats)` (after an IW pass, a BrFS layer with its depth, an EHC
lookahead or an anytime iteration with its index),
`on_solution(plan, cost)`, `on_progress(stats)` (every `progress_interval` expansions; returning False stops the search
with status `CANCELLED`) and `on_end(status, stats)`. A search never calls an event the subclass does not override,
and an observer that overrides none is not installed. `on_expand` and `on_generate` are called once per expanded and
generated state, so their counts equal the result's statistics; `on_prune` follows the `on_generate` of the successor
it rejects (a blocked successor's `on_generate` has `child` None and `is_new` False).

`iw`, `iw_pass`, `siw`, the IW family variants, `astar_iw`, `rollout_iw`, `find_rollouts_parallel` and
`atomic_goal_portfolio` also send `on_transition(parent, action, child, state, outcome)` for every generated
transition, after its `on_generate` and `on_prune`; `child` is None when the successor got no id. The outcome is the
most specific `TransitionOutcome`, the same in all of them:

| Outcome | The successor |
| --- | --- |
| `OPENED` | entered the search as a new node or open state |
| `REOPENED` | was reached on a cheaper path and re-entered the open list (`astar_iw`) |
| `DUPLICATE` | is already known and nothing changed: a width-0 duplicate queue entry, a state already in the tree or among the next layer's candidates, a stored state not reached on a cheaper path |
| `BLOCKED` | is one of `blocked_states` (checked first) |
| `SELF_LOOP` | equals the state it was generated from |
| `DEAD_END` | has an infinite heuristic value (`astar_iw`) |
| `GOAL` | is a goal found on generation (`rollout_iw`) |
| `PRUNED` | was rejected for any other reason: not novel, beyond a depth or incumbent bound, or cut by a budget |

The other searches (`brfs`, `astar`, `gbfs`, `beam`, `ehc`, `anytime_astar`) do not send `on_transition`.

```python
from pathlib import Path

import mymyr
from mymyr import search


class Counter(search.Observer):
    def __init__(self):
        self.expanded = self.generated = 0

    def on_expand(self, id, state):
        self.expanded += 1

    def on_generate(self, parent, action, child, state, is_new):
        self.generated += 1


data = Path("tests/data/pddl/logistics00")
task = mymyr.Task.from_pddl(data / "domain.pddl", data / "probLOGISTICS-6-1.pddl")
counter = Counter()
result = search.astar(task, heuristic="max", observer=counter)
assert (counter.expanded, counter.generated) == (result.stats.expanded, result.stats.generated)
```

The first exception an event raises stops the search and is raised when it returns. The search runs with the Python
thread state detached, and the events run with it attached on the thread that called the search. The parallel searches
(`brfs` with `threads > 1`, `find_rollouts_parallel`, `atomic_goal_portfolio`) first call `make_worker(k)` once per
worker; worker `k` then sends its `on_expand`, `on_generate`, `on_prune`, `on_transition` and `on_progress` events to
the observer it got, from its own thread, while `on_start`, `on_pass`, `on_solution` and `on_end` stay on the root
observer and the calling thread. On free-threaded Python the worker observers run at the same time, so each keeps its
own counts. Without `make_worker` (or when it returns None) these searches run on the calling thread alone. A goal
callable may provide `make_worker(k)` the same way.

```python
import threading


class Worker(search.Observer):
    def __init__(self):
        self.expanded = 0
        self.threads = set()

    def on_expand(self, id, state):
        self.expanded += 1
        self.threads.add(threading.get_ident())


class PerThread(search.Observer):
    def __init__(self):
        self.workers = []

    def make_worker(self, k):
        self.workers.append(Worker())
        return self.workers[-1]


observer = PerThread()
result = search.brfs(task, threads=4, observer=observer)
assert sum(w.expanded for w in observer.workers) >= result.stats.expanded  # workers may expand past the goal
print(len(result.plan), "steps;", len(set().union(*(w.threads for w in observer.workers))), "threads")
```

## Learned heuristics and scores

A heuristic written in Python is an *evaluator* (`mymyr._typing.Evaluator`): a callable `state -> float`, or an object
with `evaluate(state)` and/or `evaluate_batch(batch)`. Wherever a search evaluates several states at once it calls
`evaluate_batch` with a `search.StateBatch`, the states as arrays rather than State objects:

| Field | Content |
|---|---|
| `batch.rows` | read-only `uint64 [N, words + numeric_words]`: the packed state rows (the layout of encoders, datasets and `rl`) |
| `batch.task_ids`, `batch.tasks` | `int32 [N]`: the task of each row, `batch.tasks[batch.task_ids[i]]` |
| `batch.encoded` | the rows encoded by the evaluator's `encoder`, or None |
| `batch.states` | the rows as States, made on first use |

`evaluate_batch` returns one value per row: a NumPy array, a CPU tensor (`[N]` or `[N, 1]`, any real or integer dtype)
or a sequence. Heuristic values are `>= 0`, with `math.inf` for a dead end (under a callable goal it only ranks last);
NaN and negative values raise ValueError. An evaluator that sets `encoder` to a [`mymyr.encoding`](encoding.md) encoder
(over the search's task, or over a `rl.TaskTable` holding it) receives `batch.encoded = encoder.encode(batch.rows,
batch.task_ids, **encode_options)`, encoded natively from the rows; `encode_options` (a dict, optional) picks the
framework of its arrays and the threads, and the arrays export to NumPy, torch or JAX without a copy. With a table
encoder, `task_ids` are the instances of the table, so one model serves instances of every size.

```python
import numpy as np
from mymyr import encoding


class TupleCounts:
    """A stand-in for a trained model: a linear function of each graph's tuple counts per relation."""

    def __init__(self, task):
        self.encoder = encoding.FlatRelationEncoder(task)
        names = self.encoder.schema.relation_names
        self.weights = np.array([1.0 if name.endswith("[g][unsat]") else 0.0 for name in names])  # the open goals

    def evaluate_batch(self, batch):
        counts = np.diff(np.asarray(batch.encoded.relation_offsets)).reshape(len(batch), -1)
        return np.maximum(counts @ self.weights, 0.0)


logistics = mymyr.Task.from_text("tests/data/tasks/logistics00__probLOGISTICS-6-1.txt")
model = TupleCounts(logistics)
greedy = search.gbfs(logistics, heuristic=model, expansion_batch=16)
assert greedy.solved
```

**Batched expansions.** Eager A* and eager GBFS evaluate the new successors of one expansion per call; with
`expansion_batch=k` they pop and expand up to `k` open states per round and evaluate the new successors of all of them
in one call, so that a model sees hundreds of states per call. The transitions are then handled expansion by
expansion as before. What changes with `k > 1`: the states of a round are popped before the successors of the earlier
ones are known, so up to `k - 1` states per round are expanded that the one-expansion search would expand later or
never; node order, plans among equal-cost ones and the counts (`expanded`, `generated`, `evaluations`) differ from
`k = 1`. What holds: A* returns an optimal plan with an admissible heuristic as long as it reopens states (`reopen=True`,
the default; a goal is accepted only before a round's first pop), weighted A* keeps its `w * C*` bound under the same
condition, and GBFS stays complete on finite spaces; a consistent heuristic no longer makes reopening unnecessary.
Budgets are checked before every pop (`max_expanded` is exact). Lazy searches and path-dependent heuristics
(`lmcount`) refuse `k > 1`. Beam search already evaluates a whole layer per call.

**Scored layers.** IW, SIW, `iw_pass`, `brfs` and the IW family take an evaluator as `layer_order`: every next layer is
scored in one `evaluate_batch` call at the layer boundary and ranked by the scores, lower first (any number but NaN;
`inf` ranks last), with ties as for `"goal_count"` (generation order, or random tokens with `randomize_ties`). The rest
is the same as for `"goal_count"`: `beam_width`, `max_next_layer_states`, `beam_novelty="all_tested"` and
`"survivors_only"`, `tree=` recording, and `threads` (the layer is generated on the threads, scored on the calling
thread, with the single-threaded result). `"relaxed_survivors_only"` ranks per part during generation and refuses an
evaluator.

```python
beam = search.brfs(logistics, layer_order=model, beam_width=32)
assert beam.solved
```

**One model for many searches.** `search.SharedEvaluator(evaluator, max_batch=1024, max_wait=0.001)` is passed as
`heuristic=` or `layer_order=` to searches running on several threads (free-threaded Python runs them in parallel;
every search runs with the thread state detached). Each search hands over its batch and waits; one of the waiting
searches calls `evaluate_batch` once on the batches of all of them (`batch.task_ids` tells the rows apart), in arrival
order, never splitting a search's batch. A call is made when the waiting batches hold `max_batch` states, when every
search using the evaluator is waiting, or when the oldest has waited `max_wait` seconds; `evaluate_batch` never runs on
two threads at once. A search's result is the result it has alone whenever the model computes each row's value from
that row alone; only the number and composition of the calls depend on the timing. An exception in a call fails every
search with a batch in it (each re-raises it); a cancelled search or one past its deadline stops once its batch is
answered, so waiting is bounded by `max_wait` plus the running call. `shared.calls`, `shared.rows` and
`shared.largest_batch` count the calls.

```python
from concurrent.futures import ThreadPoolExecutor

shared = search.SharedEvaluator(model, max_batch=2048, max_wait=0.002)
with ThreadPoolExecutor(4) as pool:
    results = list(pool.map(lambda seed: search.brfs(logistics, layer_order=shared, beam_width=32,
                                                     randomize_ties=True, seed=seed), range(4)))
assert all(r.solved for r in results) and shared.calls > 0
```

In C++ the same pieces are `BestFirstOptions::expansion_batch`, `LayerOrdering::Kind::Scored` with
`LayerOrdering::scorer`, and `heuristics::SharedEvaluator` with a `heuristics::SharedHeuristic` per search
(`mymyr/heuristics/shared.hpp`). [`examples/learned_search.py`](../examples/learned_search.py) runs a model in A* and
over instances of three sizes on three threads.

## Encoding the states of a search

The states a search meets, expanded or still on its frontier, encode into relational graphs for a learned heuristic or
policy ([native encoding](encoding.md)). The encoder takes the rows of state words that a search and a state space
already hold, so nothing is converted on the way.

**Frontier states.** A search observer sees every generated state; collecting them and encoding the batch once encodes
the frontier with one call:

```python
import mymyr
import numpy as np
from mymyr import datasets, encoding, search


class Frontier(search.Observer):
    def __init__(self):
        self.states = []

    def on_generate(self, parent, action, child, state, is_new):
        if is_new:
            self.states.append(state)


puzzle = mymyr.Task.from_text("tests/data/tasks/depot__p02.txt")
frontier = Frontier()
search.astar(puzzle, heuristic="max", observer=frontier)
encoder = encoding.FlatRelationEncoder(puzzle)
batch = encoder.encode(frontier.states[:256])                       # the states of the frontier, one graph each
assert batch.num_graphs == min(256, len(frontier.states))
```

**State spaces.** `StateSpace.arrays()` holds the rows of the states (`state_words`, one row per state id) and the
edges of the transition graph (`forward_offsets`, `forward_targets` and the action labels `label_schemas`,
`label_bindings`). Rows encode directly, and rows and edges together are the nodes and edges of a *horizon*: a state
and the states within a few actions of it, as one graph, so that a model sees a state and its candidate successors
together. `encoding.horizon_of_space(space, ids, depth)` builds the horizons of the states `ids` (merged by state, in the
order they are reached) from the space's arrays, and the horizon encoder encodes them:

```python
space = datasets.generate(puzzle, max_states=100_000, remove_if_unsolvable=False).space
arrays = space.arrays()
ids = [0, 5, 17]

# the rows of states encode directly
rows = arrays["state_words"][ids]
states = encoding.FlatRelationEncoder(puzzle).encode(rows)

# the neighbourhood of state 17 from the arrays: its row, its successors' rows, and one edge per transition
lo, hi = int(arrays["forward_offsets"][17]), int(arrays["forward_offsets"][18])
view = encoding.HorizonView(
    nodes=np.concatenate([arrays["state_words"][17:18], arrays["state_words"][arrays["forward_targets"][lo:hi]]]),
    node_offsets=np.array([0, hi - lo + 1], np.int32),
    edge_offsets=np.array([0, hi - lo], np.int32),
    edge_src=np.zeros(hi - lo, np.int32),
    edge_dst=np.arange(1, hi - lo + 1, dtype=np.int32),
    edge_schema=arrays["label_schemas"][lo:hi].astype(np.int32),
    edge_binding=arrays["label_bindings"][lo:hi].astype(np.int32),
)
horizon_encoder = encoding.FlatHorizonEncoder(puzzle, horizon_mode="full", parent_relation=True)
by_hand = horizon_encoder.encode(view)

# the same horizon from the space, and from expanding the state: all three give the same graph
from_space = horizon_encoder.encode(encoding.horizon_of_space(space, [17], depth=1, merge=False))
expanded = horizon_encoder.encode(encoding.horizon(puzzle, arrays["state_words"][17:18], depth=1, merge=False))
for other in (from_space, expanded):
    assert np.array_equal(by_hand.relation_args, other.relation_args)
    assert np.array_equal(by_hand.entity_offsets, other.entity_offsets)
```

A horizon's graph lists its edges in a canonical order (by destination node, then action schema and objects), so a view
that comes from a space, from an expansion or from a search's own bookkeeping gives the same batch whatever order its
edges are in.

## Searches in a batch

`rl.BatchSearch` runs many searches at once, over the instances of a table or suite, and calls a function of
yours once per step for the values of all of them: one call of a model sees the states of a thousand searches, and no
search is a Python object. It runs on the host and takes and returns NumPy arrays;
[`mymyr.rl.torch.BatchSearch`](#searches-of-a-batch-with-torch) is the same search with torch tensors, and
[`mymyr.rl.jax.BatchSearch`](#searches-of-a-batch-with-jax) with JAX arrays as functions of a state, both on the CPU or a
GPU.

```python
import numpy as np
import mymyr
from mymyr import rl, search

blocks = "tests/data/pddl/blocks"
tasks = [mymyr.Task.from_pddl(f"{blocks}/domain.pddl", f"{blocks}/{name}.pddl")
         for name in ("smedium", "probBLOCKS-8-0")]
table = rl.TaskTable(tasks)
goal_count = rl.RowHeuristic(table, "goal_count")

batch = rl.BatchSearch(table, "gbfs", searches=64, width=4, max_states=5000)
ids = np.arange(64, dtype=np.int32) % len(table)  # the instance of each search
result = batch.run(lambda b: goal_count(b.states, b.task_ids).value, task_ids=ids)
result.check()                                    # raises for a search that failed
assert (result.status == result.SOLVED).all()
plans = result.plans()                            # one list of actions per search

# a search of the batch is the search of mymyr.search with the same options and evaluator
alone = search.gbfs(tasks[0], heuristic="goal_count", lazy=False, expansion_batch=4, max_states=5000)
assert [str(a) for a in plans[0]] == [str(a) for a in alone.plan]
assert (result.expanded[0], result.generated[0], result.states[0]) == (
    alone.stats.expanded, alone.stats.generated, alone.stats.states)
```

The algorithms are `"beam"` (`width` is the beam width), `"gbfs"` and `"astar"` (`width` is the `expansion_batch`;
`weight=` and `reopen=` as for `search.astar`). `max_states`, `max_expanded` and, for beam search and GBFS, `max_depth`
bound each search. `states=` of `run` gives other start states and `goals=(goal_pos, goal_neg)` other goals per search,
as masks over the fluent atoms. The result holds per search the `status` (`result.SOLVED`, `EXHAUSTED`, `OUT_OF_STATES`,
`UNSOLVABLE`, `FAILED`), `cost`, `expanded`, `generated`, `evaluations`, `reopened`, `states` and `goal_node`;
`result.plans()` gives the actions of every search (empty where it did not solve its instance), and `result.paths(T)`
arrays of `T` steps: `schema`, `binding`, `index` (the action's position among the successors) and `length`. The arrays
hold the actions that the search took, where a plan of beam search or GBFS may name a cheaper action between the same
two states.

**What the function returns** is chosen by `scores=`:

| `scores=` | the function sees | and returns |
|---|---|---|
| `"state"` | the new states that wait for a value | float32 `[E]`: their heuristic values, `inf` for a dead end |
| `"action"` | the states being expanded, with their successors' actions | float32 `[M]`: the value of the state each action leads to |
| `"policy"` | the same | float32 `[M]`: a log-probability per action |

With `"action"` a state keeps the value of the action that reached it first. With `"policy"` a search minimizes the sum
of `-log p` along a path: beam search keeps the `width` most probable paths and `"gbfs"` expands the most probable open
state first; action costs are only added up for `result.cost`, and `"astar"` is refused. A state value costs one graph
of the model per new state, an action value one per expanded state: prefer `"action"` when the model is the
bottleneck.

A NaN or negative value (a log-probability above 1e-5) ends the search that got it with status `FAILED`. A state with
value `inf` is not expanded. With `"state"` and `"action"` values a goal of beam search and GBFS counts as reached
whatever the value of the action that leads to it, `inf` included.

**Masked actions.** With `"policy"`, an action of log-probability `-inf` has probability 0 and is never taken. A state
that only such actions lead to is not reached, a goal included: it is not stored, it does not count among the `states`,
and a later action of nonzero probability that leads to it reaches it as a new state. No plan of a policy search
contains an action of probability 0; where several actions lead from a state of the plan to the next one, `plans()`
names the cheapest one of nonzero probability.

The function gets an `rl.SearchBatch`. With an `observation` encoder (over a suite one per domain)
`batch.obs` is the encoding of the rows, with `scores="action"` or `"policy"` together with their actions, which
`batch.actions` lists as [`rl.ActionRows`](rl.md). `batch.scores_of_targets(values)` turns the values of the target
slots of a policy head into one value per action row. The arrays have the same shapes on every call; only the first
`batch.count[0]` rows are live.

```python
from mymyr import encoding

encoder = encoding.FlatRelationEncoder(table, targets=("action",))


def policy(b):
    """A stand-in for a trained model: the same probability for every action of a state."""
    # a row without a target of its own repeats an action of its state and gets -inf: probability 0
    logits = b.scores_of_targets(np.zeros(len(b.obs.target_entity), np.float32))
    return rl.segment_log_softmax(logits, b.actions.offsets)


batch = rl.BatchSearch(table, "beam", searches=2, width=64, max_states=2000, scores="policy", observation=encoder)
result = batch.run(policy, task_ids=[0, 1])
assert (result.evaluations > 0).all()
```

**Capacities.** A step expands at most `parents` states and `successors` successor rows and values at most
`evaluations` states; what does not fit waits for the next step, so they change the number of steps and nothing about
the results of a function that gives a row the same value in every batch. The states of a round are valued once all its
parents are expanded, as the searches of `mymyr.search` value them, so `evaluations` too depends on the search alone.
All arrays are allocated by the constructor (`batch.nbytes`). A state with more than `successors` successors fails its
search. An observation that does not fit `obs_capacities` (by default the encoder's `capacity_bounds`) raises
ValueError; set larger capacities and go on with `batch.step`.

**Differences to the searches of `mymyr.search`.** With the values of states, status, plan, cost and counts are those of
`search.beam`, `search.gbfs(lazy=False)` or `search.astar(lazy=False)` with the same options (`evaluations`: with an
evaluator that values states in batches). One case differs: with `max_expanded`, an open-list entry of A* that a cheaper
path replaced still counts against the budget until it is passed, and a search of the batch keeps at most `max_states`
such entries. Beyond that it gives up those of the largest g, and can then go on, and solve its instance, where
`search.astar` ends with `OUT_OF_STATES`. The batch has no lazy
searches, preferred operators, path-dependent heuristics, cost bounds, time or memory limits, observers or goal
conditions other than masks. A state with more successors than a search's table has room for (at least `max(max_states,
4096)`) fails the search unless they fill `max_states`. `costs="unit"` counts every action as 1, while `costs=` of the
searches above chooses the costs of their heuristic only; `costs="auto"`, the default, takes the action costs of the
task, and refuses negative costs and costs that depend on the state.

In a training loop that owns the steps, `batch.reset(task_ids)`, `batch.step(fn)` while `batch.running`, and
`batch.result()` do what `run` does.

### Searches of a batch with torch

`mymyr.rl.torch.BatchSearch` takes the arguments of `rl.BatchSearch` and `device=` (`"cuda"` by default), and from
the same values its searches, results and plans are the same, byte for byte, on every device. A network's float32
values can differ in the last bits between the CPU and CUDA and between batch shapes: then ties and near-ties can be
broken differently, while the plans stay valid. Rounding the values (`torch.round(v * 1024) / 1024`) keeps the ties,
up to values at a rounding boundary. The function sees an `rl.SearchBatch` of
tensors on the device, with `batch.obs` as the encoder gives it there; it runs under `torch.no_grad` and returns a
tensor of values on the device (`batch.scores_of_targets` takes and gives tensors, too). The tensors of a batch are the
search's memory, which the next step overwrites.

```python needs-torch
import torch
from mymyr.rl.torch import BatchSearch


def model(b):
    """A stand-in for a trained model: a value per state, as tensor operations on the device."""
    return (b.states.sum(1) % 97).to(torch.float32)


on_cpu = BatchSearch(table, "gbfs", searches=64, width=4, max_states=5000, device="cpu")
result = on_cpu.run(model, task_ids=torch.arange(64, dtype=torch.int32) % len(table))

# the searches of rl.BatchSearch with the same values
want = rl.BatchSearch(table, "gbfs", searches=64, width=4, max_states=5000).run(
    lambda b: (b.states.sum(1) % 97).astype(np.float32), task_ids=ids)
assert np.array_equal(result.expanded.numpy(), want.expanded) and result.plans() == want.plans()
```

On a CUDA device the searches and their trees stay on the device, and a step waits for nothing:

```python skip-if-no-cuda
ids = torch.arange(64, dtype=torch.int32, device="cuda") % len(table)
on_gpu = BatchSearch(table, "gbfs", searches=64, width=4, max_states=5000)  # device="cuda"
there = on_gpu.run(model, task_ids=ids)          # reads every 8 steps whether searches still run
assert torch.equal(there.expanded.cpu(), result.expanded)

captured = on_gpu.capture(model, steps=8)        # 8 steps as one CUDA graph
again = captured.run(task_ids=ids)               # a reset, then replays until no search runs
assert torch.equal(again.expanded, there.expanded)
assert again.plans() == result.plans()
```

| Call on a CUDA device | Waits for the device |
|---|---|
| `step`, `result()`, `result().paths(T)`, `captured.replay()` | no |
| `reset` | yes: it checks its inputs on the host |
| `running`, and `run` every `check_every` steps | yes: it reads how many searches run |
| `result().plans()`, `result().check()` | yes |
| `step` over a table whose expansion needs the host (CPU-fallback schemas, axioms with numeric comparisons, numeric rows of more than 64 words, numeric instances of more than 512 objects, an instance with numeric conditions or effects and no numeric value) | yes, in every step |
| `step` with more `parents` than one pass of the expansion takes | yes, in every step |
| `capture` | yes: a CUDA graph capture begins with an idle device |

**What differs from the CPU** follows from the steps that do not wait:

- A step calls the function once per domain on every step, also for a batch without a row to value (`batch.count` is 0).
- An observation that does not fit `obs_capacities` raises nothing in `step`. The searches of its domain halt and stay
  as they are, and `running` and `run` raise the ValueError; set larger capacities and go on with `step`.
- The default `parents` is cut to what one pass of the expansion takes, so it can be smaller than on the CPU. A larger
  `parents=` is kept: every step then waits for the number of successors, and `capture` is refused with the largest
  `parents` that it takes.
- A successor of a numeric table whose value is not an int32 (i32 storage) raises `OverflowError` in the step on the
  CPU. A step on the device that does not wait ends the searches with status `FAILED` instead, and `result().check()`
  raises the `OverflowError`; lookaheads do the same in `trees.check()`.
- `pool=` is for `device="cpu"`.

The observation of a step has the shapes of `obs_capacities`, and a network computes over all of them. The default
bounds the largest batch that there can be, often several times what the searches reach: for speed and memory, set
`obs_capacities` near the sizes that they do reach (`batch.obs.sizes`).

**`capture(fn, steps=8)`** returns the steps as a graph. `replay()` runs them on torch's current stream with one launch,
and `run(task_ids=, states=, goals=, check_every=)` resets and replays until no search runs. The function and the
encoder must be capturable: tensor operations of fixed shapes that read nothing on the host. They run twice on a side
stream before the capture, on searches that are all stopped, so that the searches stay as they are. The graph reads the
parameters of the model where they are, so an optimizer's in-place updates act on the next replay, while Python values
and branches are those of the capture. A suite needs a `reset` before `capture`; the capture stays valid while the
searches of a reset have the same number of instances of each domain and goals given or not, and until
`obs_capacities` are set. Tables whose expansion needs the host are refused, as are more `parents` than one pass of
the expansion takes: `run` steps them.

### Searches of a batch with JAX

`mymyr.rl.jax.BatchSearch` takes the arguments of `rl.BatchSearch` and `device=` (JAX's default device by default), and
from the same values its searches, results and plans are the same, byte for byte, on every device. It holds no searches:
`init` returns their state, a pytree, and `step`, `run`, `running` and `result` take it, inside `jax.jit` too. The
function sees an `rl.SearchBatch` of JAX arrays, with `states` as uint32 halves `[rows, 2 W]` (the low half of each word
first), and returns an array of values, a NumPy or a JAX one; `batch.scores_of_targets` takes and gives JAX arrays. A JAX
array of values that is committed to another device than the search's is refused. No gradient passes through the values.

```python needs-jax
import functools
import jax
import jax.numpy as jnp
from mymyr.rl.jax import BatchSearch


def model(scale, b):
    """A stand-in for a trained model with a parameter: a value per state."""
    return jnp.bitwise_count(b.states).sum(1).astype(jnp.float32) * scale


jax_search = BatchSearch(table, "gbfs", searches=64, width=4, max_states=5000)
ids = np.arange(64, dtype=np.int32) % len(table)
state = jax_search.init(ids)                              # the searches of the start states
state = jax_search.run(state, functools.partial(model, 1.0))  # until no search runs
result = jax_search.result(state)
result.check()

# the searches of rl.BatchSearch with the same values
want = rl.BatchSearch(table, "gbfs", searches=64, width=4, max_states=5000).run(
    lambda b: np.bitwise_count(b.states).sum(1).astype(np.float32), task_ids=ids)
assert np.array_equal(np.asarray(result.expanded), want.expanded) and result.plans() == want.plans()


# inside a compiled function, here with the parameters as its argument
@jax.jit
def solved(scale, state):
    state = jax_search.run(state, functools.partial(model, scale))
    return jax_search.result(state).status == want.SOLVED


assert np.array_equal(np.asarray(solved(1.0, jax_search.init(ids))), want.status == want.SOLVED)
```

**The loops.** `run(state, fn)` is a `lax.while_loop` over `step`, and `run(state, fn, max_steps=R)` a `lax.scan` of `R`
steps, whose steps after the last search ended change no result. `step(state, fn)` makes one step of every running
search, for a loop of your own. Outside of a compiled function `run` compiles its loop on every call: wrap it in
`jax.jit` to run it repeatedly. A compiled function runs on the device that its inputs are on, which has to be the
search's `device`. JAX keeps the program of an eager `lax.scan` or `lax.while_loop` of your own over `step`, and with it
the engines of the searches and their device memory, until `jax.clear_caches()`: compile such a loop with `jax.jit`.

**What a state is.** The arrays of the searches: `nbytes` of them per object, as for `rl.BatchSearch`, in the order that
`init` gave them. A state is a value: a step returns a new one and the old one stays valid. The loops update the arrays of
their state in place; a state passed into a compiled function is copied once, unless it is donated
(`jax.jit(..., donate_argnums=...)`), and an eager `step` copies, too.

**Differences to `rl.BatchSearch`** follow from the steps of compiled loops:

- A step calls the function once per domain on every step, also for a batch without a row to value (`batch.count` is 0).
- A suite splits the searches by domain when the state is made, so `task_ids` must be concrete there; over a table of one
  domain they may be traced. `jax.vmap` is refused: `searches` is the batch.
- An observation that does not fit `obs_capacities` raises nothing in `step`. The searches of its domain halt and stay as
  they are: eager `running` and `run` raise the ValueError, and so does `result(state).check()`, while a compiled loop
  ends with them still running. Set larger capacities, call `state = search.resume(state)` and step on.
- `result(state)` is a pytree of JAX arrays; `cost` is float32, with the exact float64 bits in `cost_bits`.

On a CUDA device the searches and their trees stay on the device, XLA may record the steps in its command buffers, and a
step waits for nothing:

| Call on a CUDA device | Waits for the device |
|---|---|
| `step`, `result()`, `result().paths(T)` | no |
| the first runs of a compiled function | yes: its command buffers get a device engine of their own |
| `init` | yes: it computes the start states on the host |
| `run` without `max_steps` | XLA reads in every iteration whether searches still run |
| eager `running`, and eager `run` with an observation encoder | yes: they read the control words |
| `result().plans()`, `result().check()` | yes |
| `step` over a table whose expansion needs the host (CPU-fallback schemas, axioms with numeric comparisons, numeric rows of more than 64 words, numeric instances of more than 512 objects, an instance with numeric conditions or effects and no numeric value) | yes, in every step |

The default `parents` is cut to what one pass of the expansion takes. A larger `parents=` is kept: every step then waits
for the number of successors, outside command buffers. `pool=` is for the CPU.

## Lookaheads with IW(1)

`rl.IwLookahead` runs IW(1) from many states at once and returns the trees themselves, for a policy that chooses a state
several actions ahead ([the whole loop](rl.md#lookahead-with-iw1)). It runs on the host with NumPy arrays;
`mymyr.rl.torch.IwLookahead` and `mymyr.rl.jax.IwLookahead` give the same trees, byte for byte, with torch tensors and
JAX arrays on the CPU or a CUDA device.

```python
import numpy as np
import mymyr
from mymyr import rl, search

blocks = "tests/data/pddl/blocks"
task = mymyr.Task.from_pddl(f"{blocks}/domain.pddl", f"{blocks}/probBLOCKS-8-0.pddl")
look = rl.IwLookahead(task, searches=8, max_nodes=100)
trees = look()                                    # from the initial state, 8 times
assert (trees.count > 1).all()

# a tree of the lookahead is the tree of mymyr.search from the same state
alone = search.iw(task, max_width=1, max_states=100, tree="nodes").passes[-1].tree
assert np.array_equal(trees.parent[0, :trees.count[0]], alone.parent)

path = trees.paths(trees.count - 1, max_length=16)  # the actions to the last node of every tree
view = trees.horizon()                              # for a horizon encoder
```

**The tree.** From each start a tree of at most `max_nodes` states grows breadth first. A successor enters it if it has a
fluent or derived atom that no state of the tree has had, one successor after the other in the order of the expansion.
Every distinct successor of the start enters, and those without a new atom are not expanded: that is
`search.iw(max_width=1, tree="nodes")`. `root_successors=False` filters the start's successors as all others, which is
`search.iw_pass(1, tree="nodes")`. Goals are tested on the nodes: the instances' goals, or
`goals=(goal_pos, goal_neg)`, masks over the fluent atoms per start. With `stop_at_goal` (the default) a tree ends once
the nodes before its first goal node are expanded. Nodes at depth `max_depth` are not expanded.

**The result.** `look(states, task_ids, goals=)` takes a state row, an instance and optionally a goal per start and
returns `rl.IwTrees`; over a suite of several domains a tuple with the trees of each domain (`None` without a start of
it). Per node: `states`, `parent`, `schema`, `binding`, `index` (the action's position among the parent's successors),
`depth`, `goal` and `flags` (the bits of `search.TreeNodeFlag`); per tree: `count`, `status`, `expanded`, `generated`,
`task_ids` and `search`, the position of its start in the call. Node ids are the order in which the nodes entered the
tree. The `status` is one of `rl.BatchSearchResult`: `SOLVED`, `EXHAUSTED` (the tree is complete), `OUT_OF_STATES` (the
tree is full), `UNSOLVABLE`, `FAILED` (`trees.check()` raises and says why) or `RUNNING`. `SOLVED` and `UNSOLVABLE`
occur only with `stop_at_goal`: a tree is `SOLVED` once the nodes before its first goal node are expanded. Without
`stop_at_goal` a tree with goal nodes is `EXHAUSTED` or `OUT_OF_STATES`; `goal` tells which nodes satisfy the goal. The
arrays of the nodes are views of the lookahead's memory, which its next call overwrites; those of the trees and `goals`
are copies (all JAX arrays are values).

- `trees.paths(node, max_length)` gives the actions from each start to `node[i]` of its tree (-1: no move) as
  `rl.BatchPaths`: `schema`, `binding`, `index` and `length`, the arguments of
  [`step_path`](rl.md#stepping-along-a-path). `length` is the node's depth, also past `max_length`.
- `trees.horizon()` (NumPy, torch) is the trees as the view of a [horizon encoder](encoding.md): graph i is tree i, its
  node k the tree's node k, with one edge from each node's parent. On a CUDA device the edge arrays have room for
  `max_nodes - 1` edges per tree, and `edge_offsets` says how many there are.
- `trees.tree(most=None)` (JAX) is the same as the padded `tree` input of a horizon encoder, with room for `most` nodes
  per tree. A tree with more nodes is invalid for the encoder (the batch's `invalid_input`).

The encodings of numeric state rows are not supported: the lookahead itself takes tables with numeric fluents.

**Steps and capacities.** Without `steps`, a call runs until every tree has ended. `steps=R` runs exactly `R` steps: a
tree that has not ended then is a prefix of its full tree, with status `RUNNING`. A step expands at most `parents` nodes
and `successors` successor rows, shared over the trees, and at most 1024 nodes of one tree; these change the number of
steps and nothing about the trees. `steps=max_nodes` ends every tree when each step has room for all that the trees
select: `parents >= searches`, and `successors` at least `parents` times the most successors of a state. With less room,
trees late in the batch wait for a later step and can still be `RUNNING` after `max_nodes` steps, which `status` shows.
All arrays are allocated by the constructor (`look.nbytes`).

**torch.** `mymyr.rl.torch.IwLookahead(table, ..., device="cuda")` waits for nothing when `states`, `task_ids` and
`goals` are tensors on the device (or `None`), the table is of one domain and `steps` is given; without `steps` it reads
every few steps whether trees still run. `look.capture(states, task_ids, goals, steps=R)` is the lookahead as one CUDA
graph that is called with new inputs of the same shapes, also over a suite of several domains, whose `task_ids` fix the
number of starts of each domain. A graph of your own can hold a call with `steps` after one call outside of it, with the
encoding and the network. A start that is not read on the host and whose instance is unknown, or whose state sets atoms
that its instance does not have, has status `FAILED`.

**JAX.** A call of `mymyr.rl.jax.IwLookahead` is compiled, and may be used under `jax.jit` and in a `lax.scan`; without
`steps` it is a `lax.while_loop`, in which XLA reads in every iteration whether trees still run. `states` are uint32
halves or NumPy uint64 rows. `jax.vmap` is refused: `searches` is the batch. Over a suite of several domains `task_ids`
must be concrete. Arrays of a GPU and traced values are not read, and a start that is not valid has status `FAILED`.
NumPy `task_ids` are always checked (`ValueError`); NumPy states and goals are checked when no input is such an array.

Tables with numeric fluents, one instance or several, are stepped like classical ones. A table whose expansion needs
the host (CPU-fallback schemas, axioms with numeric comparisons, numeric rows of more than 64 words, numeric instances
of more than 512 objects, an instance with
[numeric conditions or effects and no numeric value](cuda.md)) is stepped with a wait for the device in each step, and
`capture` is refused for it.

## Tree searches with a network

`rl.TreeSearch` runs a Monte Carlo tree search from many states at once and returns for each the action to take and the
improved policy to learn. It is Gumbel MuZero (Danihelka, Guez, Schrittwieser, Silver,
[Policy improvement by planning with Gumbel](https://openreview.net/forum?id=bERaNdoegnO), ICLR 2022) with the planning
task itself as the model: the successors of a state, their goal tests and their labels are exact, and a function of
yours gives a policy and a value. `rl.TreeSearch` runs on the host with NumPy arrays,
[`mymyr.rl.torch.TreeSearch`](#tree-searches-with-torch) with torch tensors and
[`mymyr.rl.jax.TreeSearch`](#tree-searches-with-jax) with JAX arrays, both on the CPU or a CUDA device. Where one step
of lookahead is enough, no tree is needed ([improved policies](rl.md#improved-policies)). For JAX there is also the
[mctx adapter](rl.md#the-mctx-adapter); [how the two differ](#treesearch-or-mctx).

```python
import numpy as np
import mymyr
from mymyr import rl

blocks = "tests/data/pddl/blocks"
table = rl.TaskTable([mymyr.Task.from_pddl(f"{blocks}/domain.pddl", f"{blocks}/probBLOCKS-8-0.pddl")])


def fn(batch):
    """A stand-in for a network: the same probability for every action, and a value from the unmet goals."""
    logits = np.zeros(len(batch.actions.schema), np.float32)          # [M], one per action
    unmet = rl.num_unsatisfied_goals(table, batch.states, batch.task_ids)
    return logits, (0.97 ** unmet).astype(np.float32)                 # [P], one per state


search = rl.TreeSearch(table, searches=16, simulations=32)
pool = rl.CpuEnvPool(table, num_envs=16, seed=0, max_steps=50)        # step_reward 0, goal_reward 1
step = pool.reset()
targets = []
for t in range(4):
    states, ids = step.states.copy(), step.task_ids.copy()
    result = search.run(fn, task_ids=ids, states=states, seed=0, env_ids=pool.env_ids[step.env_ids],
                        draws=np.full(16, t))
    result.check()
    targets.append((states, ids, result.offsets, result.policy, result.value))
    step = pool.step(step.env_ids, result.action)

sums = np.add.reduceat(result.policy, result.offsets[:-1])
assert np.allclose(sums, 1)
```

**The search.** A search has a tree of at most `simulations + 1` nodes, the start and one node per simulation.

- At the start, `considered` actions (or as many as have nonzero probability) are drawn without replacement as the
  largest `g(a) + logits(a)`, where `g` is Gumbel noise, and share the simulations by sequential halving.
- Below the start a node takes the action with the largest `improved(a) - N(a) / (1 + sum N)`, `N` the visit counts.
  `improved` is the softmax of `logits + sigma(q)`: `q` of a visited action is its reward plus `gamma` times the mean
  return of the state it leads to, and an action without a visit is completed with the mixed value of the node, as in
  [`rl.segment_improve`](rl.md#improved-policies), whose `visit_offset` and `value_scale` scale the values here too, with
  its rule for values that count as equal.
- A simulation ends at a state that is not in the tree, which the function values, or at a goal, a dead end (a state
  without successors), a node all of whose actions have probability 0, or a node of depth `max_depth`. A goal and a dead
  end end an episode: nothing is added after their reward, and a goal needs no value of the function.
- The action returned has the largest `g(a) + logits(a) + sigma(q(a))` among the most visited actions of the start.
  With `noise=False` there is no `g`: the search is deterministic.

The reward of an action is `step_reward`, plus `goal_reward` into a goal, plus `dead_end_reward` into a dead end, as the
environments give them, minus `cost_weight` times the action's cost (0 by default; costs that depend on the state are
refused). The defaults are `gamma=0.99`, `step_reward=0`, `goal_reward=1`, `dead_end_reward=0`.

**Actions back to a state of the path.** Most actions of a planning task can be undone. With `revisits="mask"`, the
default, an action whose successor equals a state on the path from the start to its node has probability 0, a no-op
included: with `step_reward <= 0`, `gamma <= 1` and no negative action costs no way to a goal gets better by a loop, and no simulation is spent on
walking back. Only where every other way ends in a penalty worse than going round for ever does this hide the loop. A
positive `step_reward` is refused, and with a `cost_weight` a search that meets an action whose negative cost makes
its reward positive is `FAILED`. `revisits="keep"` searches such successors as new nodes. A state reached on two
different paths has two nodes either way.

**The function** gets an [`rl.SearchBatch`](#searches-in-a-batch) as `rl.BatchSearch` with `scores="policy"` gives it, of
at most one state per search, and returns `(logits, value)`: float32 `[M]`, one per action row of `batch.actions`, of any
scale, `-inf` for an action of probability 0, and float32 `[P]`, the expected discounted return of each state. Only the
first `batch.count[0]` states are live, and a step on which every simulation ends inside its tree does not call the
function. With an `observation` encoder `batch.obs` is the encoding of the states and their actions, and
`batch.scores_of_targets` turns a score per target of a policy head into one per action row:

```python
from mymyr import encoding

encoder = encoding.FlatRelationEncoder(table, targets=("action",))


def policy_and_value(batch):
    scores = batch.scores_of_targets(np.zeros(len(batch.obs.target_entity), np.float32))  # a network's two heads
    return scores, np.full(len(batch.states), 0.5, np.float32)


search = rl.TreeSearch(table, searches=2, simulations=8, observation=encoder)
result = search.run(policy_and_value, task_ids=[0, 0], seed=1)
assert (result.simulations == 8).all()
```

**The result** is an `rl.TreeSearchResult` of arrays over the `searches`:

| field | |
|---|---|
| `action` `[B]`, `schema` `[B]`, `binding` `[B, L]` | the chosen successor's position and label; -1 without an action |
| `value`, `raw_value` `[B]` | the value of the start after the search, and the function's |
| `offsets` `[B + 1]`, `policy`, `visits`, `q` `[M]` | over the successors of each start, the rows of `rl.expand` in the same order: the improved policy (probabilities), the visit counts and the completed values |
| `goal_node` `[B]`, `paths(T)` | the first goal in the tree (-1) and the actions to it, as `rl.BatchPaths` |
| `status` `[B]`, `simulations` `[B]`, `check()` | see below |
| `truncated` `[B]` | the search has no rows in `policy`, `visits` and `q`: only with [torch](#tree-searches-with-torch) and [JAX](#tree-searches-with-jax), all False here |

| event | status |
|---|---|
| all simulations done, a goal in the tree; or the start is a goal (`action` -1, `value` 0, `policy` 0; `max_edges` and `successors` do not apply to it) | `SOLVED` |
| all simulations done, no goal; or every action of the start has probability 0 (`action` -1) | `EXHAUSTED` |
| the start has no successor (`action` -1, `value` `dead_end_reward`) | `UNSOLVABLE` |
| a state's successors do not fit `max_edges`: the result of the `simulations` done, fewer than asked (`check()` warns) | `OUT_OF_STATES` |
| the start's successors do not fit `max_edges`; a state has more than `successors`; a logit of NaN or `+inf`, or a value that is not finite; a negative action cost as above | `FAILED` |
| a result read while a search runs: that of its simulations so far | `RUNNING` |

`max_edges` is the number of successors that the expanded states of one search have in all (a node of depth
`max_depth` keeps none). A search never runs out of them if `max_edges >= (simulations + 1) * A`, `A` the most
successors of a state. The default takes for `A` the successors of the widest initial state of the table's instances,
and is at least `max(16 * (simulations + 1), 1024)`. Later states, and starts given by `states=`, can be wider than the
initial ones: a search that runs out is `OUT_OF_STATES` and its policy rests on fewer simulations, down to a sample of
the function's own policy, so read `status` or `simulations`, or call `check()`, and pass a larger `max_edges`.
`successors` bounds the rows of one step over all
searches; what does not fit waits for the next step, so it changes the number of steps and nothing about the results. All
arrays are allocated by the constructor (`search.nbytes`): about `searches * max_edges` times `8` bytes per word of a
state row, `4` per argument of the longest action, and 29 more.

**Steps.** `run` is `reset(task_ids, states, goals, seed=, env_ids=, draws=, noise=)`, `step(fn)` while
`search.running`, and `result()`; where no search waits for room that is `simulations + 1` steps. `states=` gives the
start of each search and `goals=(goal_pos, goal_neg)` its goal, as for `rl.BatchSearch`. Over a suite of several domains
the function is called for one domain at a time.

**Noise and equal results.** The noise of search `i` is a function of `seed`, `env_ids[i]` (default `i`), `draws[i]`
(default 0) and the action, the names that `rl.segment_sample` uses: in a loop over environments pass their seed, env ids
and draw counters. A search's result depends on nothing else in its batch, not on the capacities of a step and not on the
number of threads (`pool=`); the one exception is a numeric successor value that is not an int32, which ends the step for
other searches too ([below](#tree-searches-with-torch)). The search computes with IEEE additions, multiplications and
divisions and with its own `exp` and `log`, so equal logits and values give equal results byte for byte. A network's
last bits can differ between batches and machines, as for [the searches in a batch](#searches-in-a-batch).

### Tree searches with torch

`mymyr.rl.torch.TreeSearch` takes the arguments of `rl.TreeSearch` and `device=` (`"cuda"` by default), and from the
same logits and values its searches and results are the same, byte for byte, on every device. The function sees an
`rl.SearchBatch` of tensors on the device, runs under `torch.no_grad` and returns `(logits, value)` there; values in
`float16` or `bfloat16` count as equal within the error of that precision, as in the NumPy search.

```python needs-torch
import torch
from mymyr.rl.torch import TreeSearch


def two_heads(b):
    """A stand-in for a network: a logit per successor row and a value per state, as tensors on the device."""
    logits = torch.zeros(len(b.actions.schema), device=b.states.device)
    value = 1 / (1 + (b.states.sum(1) % 97).to(torch.float32))
    return logits, value


on_cpu = TreeSearch(table, searches=16, simulations=32, device="cpu")
result = on_cpu.run(two_heads, task_ids=torch.zeros(16, dtype=torch.int32), seed=3)
result.check()
```

On a CUDA device the trees stay on the device, and `step`, `result()` and `result().paths(T)` wait for nothing:

```python skip-if-no-cuda
on_gpu = TreeSearch(table, searches=16, simulations=32)     # device="cuda"
there = on_gpu.run(two_heads, seed=3)
assert torch.equal(there.action.cpu(), result.action)

captured = on_gpu.capture(two_heads)                        # the simulations + 1 steps as one CUDA graph
again = captured.run(seed=3)                                # a reset, then replays of the graph
assert torch.equal(again.visits, there.visits)
```

| Call on a CUDA device | Waits for the device |
|---|---|
| `step`, `result()`, `result().paths(T)`, `captured.replay()` | no |
| `reset` | yes: it checks its inputs on the host (`env_ids` and `draws` tensors on the device are not read) |
| `running`, and `run` after `simulations + 1` steps | yes: it reads whether searches still run |
| `result().check()` | yes |
| `capture` | yes: a CUDA graph capture begins with an idle device |
| `step` over a table whose expansion needs the host | yes, in every step |

**The rows of a result.** No wait tells a device search how many successors the starts have, so `policy`, `visits` and
`q` have a fixed number of rows, `result_rows`, and those past `offsets[-1]` are 0. The default is `successors`, and at
least `searches` times the most successors of an initial state. Starts given by `states=` can be wider than the initial
states. A search whose successors end past the rows gets 0 in all three and True in `truncated`, a tensor on the device,
so a training batch can leave it out without a wait (`offsets` stay exact and then point past the arrays); its action and
value are as always. `run`, which waits, warns about such searches (RuntimeWarning), and `result().check()` raises a
ValueError. Pass a larger `result_rows`: unlike `successors` it sizes only the result. The CPU torch search does the
same, so that code runs on both; `rl.TreeSearch` accepts the option and returns exactly `offsets[-1]` rows.

Over a suite of several domains every step calls the function once per domain on a device, also for a domain without a
row to value (`batch.count` is 0). An observation that does not fit `obs_capacities` and tables that need the host behave
as in [the batch searches with torch](#searches-of-a-batch-with-torch).

A successor of a numeric table whose value is not an int32 (i32 storage) is found by the expansion of all searches
together, which does not say which search it belongs to. `rl.TreeSearch` and the CPU torch search raise OverflowError in
`step`. A device search, whose step does not wait, ends every search that expands a state in that step with status
`FAILED`, also those of other instances, and `result().check()` raises the OverflowError. Since a running search expands
a state in nearly every step, one such start usually costs the results of its whole batch.

The steps and the reset of a search use torch's current stream. A step on another stream must wait for the reset's
(`torch.cuda.Stream.wait_stream`). A search whose arrays hold no tree, as after a missing wait, is `FAILED`, and
`check()` says so.

`capture(fn, steps=None)` captures `steps` steps (default `simulations + 1`) into one graph; its `run(task_ids, states,
goals, seed=, env_ids=, draws=, noise=)` gives what `run` gives, with the conditions on `fn` and the encoder of
[`BatchSearch.capture`](#searches-of-a-batch-with-torch). Where searches wait for room in `successors`, it replays
further and reads after each replay whether searches still run.

**Training.** The improved policy of a search is a target over the successors of its start, while a network scores the
target slots of an encoding. `encoding.action_rows` gives the successor of each slot, in the order of `result.policy`
within the states that were encoded together. A loop that acts with the search, keeps the states and targets, and then
fits the policy by cross-entropy and the value by its squared error:

```python needs-torch
from mymyr import encoding, rl
from mymyr.rl.torch import BatchedEnv

encoder = encoding.FlatRelationEncoder(table, targets=("action",))


class Net(torch.nn.Module):
    """Two rounds of messages between the tuples and the entities of an encoding: a score per target, a value per graph."""

    def __init__(self, relations, width=32, places=8):
        super().__init__()
        self.relations = relations
        self.relation = torch.nn.Embedding(relations, width)
        self.place = torch.nn.Embedding(places, width)
        self.update = torch.nn.Linear(width, width)
        self.policy, self.value = torch.nn.Linear(width, 1), torch.nn.Linear(width, 1)

    def forward(self, obs):
        columns = encoding.tuple_columns(obs)
        entities, live = obs.relation_args.long(), columns.live[:, None]
        graphs = obs.entity_offsets.shape[0] - 1
        h = self.relation.weight.new_zeros((obs.entity_role.shape[0], self.relation.embedding_dim))
        for _ in range(2):
            said = torch.where(live, h[entities] + self.place(columns.position) + self.relation(columns.relation), 0)
            tuples = said.new_zeros((len(entities) + graphs * self.relations, said.shape[1]))
            tuples = torch.relu(self.update(tuples.index_add(0, columns.tuple, said)))
            h = h + torch.zeros_like(h).index_add(0, entities, torch.where(live, tuples[columns.tuple], 0))
        pooled = h.new_zeros((graphs, h.shape[1])).index_add(0, encoding.entity_graph(obs).long(), h)
        return self.policy(h[obs.target_entity.long()])[:, 0], torch.sigmoid(self.value(pooled / 16))[:, 0]


def train(device, captured=False, envs=8):
    torch.manual_seed(0)
    env = BatchedEnv(table, envs, seed=0, max_steps=20, device=device)
    search = TreeSearch(table, searches=envs, simulations=8, observation=encoder, device=device)
    net = Net(encoder.encode(env.states, env.task_ids, actions=True).num_relations).to(device)
    optimizer = torch.optim.Adam(net.parameters(), lr=1e-2)

    def fn(batch):
        scores, value = net(batch.obs)
        return batch.scores_of_targets(scores), value

    graph = search.capture(fn) if captured else None  # reads the parameters where the optimizer updates them
    seen = []
    for t in range(4):
        states, ids = env.states.clone(), env.task_ids.clone()
        options = dict(seed=env.seed, env_ids=env.env_ids, draws=env.draws)
        r = graph.run(ids, states, **options) if captured else search.run(fn, ids, states, **options)
        r.check()  # a wait; raises for failed searches and for searches without their rows (r.truncated)
        seen.append((states, ids, r.policy, r.value))
        env.step(r.action)

    def loss():
        total = 0.0
        for states, ids, policy, value in seen:
            obs = encoder.encode(states, ids, actions=True)
            scores, v = net(obs)
            rows = encoding.action_rows(obs)  # the successor of each target slot, -1 without one
            target = torch.where(rows >= 0, policy[rows.clamp(min=0)], 0.0)
            log_p = rl.segment_log_softmax(scores, obs.target_offsets)
            cross_entropy = -torch.where(target > 0, target * log_p, 0.0).sum() / envs
            total = total + cross_entropy + (v - value).square().mean()
        return total / len(seen)

    before = loss().item()
    for _ in range(20):
        optimizer.zero_grad()
        loss().backward()
        optimizer.step()
    assert loss().item() < before


train("cpu")
```

On a CUDA device the same loop runs with the searches captured in one graph:

```python skip-if-no-cuda
train("cuda", captured=True)
```

### Tree searches with JAX

`mymyr.rl.jax.TreeSearch` takes the arguments of `rl.TreeSearch` and `device=` (JAX's default device by default), and
from the same logits and values its searches and results are the same, byte for byte, on every device. It holds no
searches: `init(task_ids, states, goals, seed=, env_ids=, draws=, noise=)` returns their state, a pytree, and `step`,
`run`, `running`, `resume` and `result` take it, inside `jax.jit` too, as those of
[`mymyr.rl.jax.BatchSearch`](#searches-of-a-batch-with-jax). `seed` is an int or a JAX key (the seed of an environment
with that key), `draws` can be the uint32 halves of an `EnvState`, and all of them can be traced. The function sees an
`rl.SearchBatch` of JAX arrays, returns `(logits, value)` and is called in every step, once per domain; no gradient
passes through what it returns.

`run(state, fn, max_steps=search.simulations + 1)` is a whole search as a `lax.scan`, which reads nothing from the
device; a search that waits for room in `successors` is still `RUNNING` after it. Without `max_steps`, `run` is a
`lax.while_loop` until no search runs.

```python needs-jax
import jax
import jax.numpy as jnp
from mymyr.rl import jax as rj


def uniform(batch):
    """A stand-in for a network: a logit per successor row and a value per state, as JAX arrays."""
    value = 1 / (1 + (batch.states.sum(1) % 97).astype(jnp.float32))
    return jnp.zeros(batch.actions.schema.shape[0], jnp.float32), value


jax_search = rj.TreeSearch(table, searches=16, simulations=32, device="cpu")


@jax.jit
def plan(state):
    state = jax_search.run(state, uniform, max_steps=jax_search.simulations + 1)
    return jax_search.result(state)


result = plan(jax_search.init(np.zeros(16, np.int32), seed=3))
result.check()
assert (np.asarray(result.simulations) == 32).all()
```

The result is as [that of torch](#tree-searches-with-torch), of JAX arrays: `policy`, `visits` and `q` have
`result_rows` rows, those past `offsets[-1]` are 0, `truncated` marks the searches that did not fit, and
`result.paths(T)` waits for nothing. On a CUDA device `step`, `result` and `paths` wait for nothing, `init` waits (it
computes the start states on the host), and so does `result.check()`. Call a compiled function whose inputs are not on
the search's device under `jax.default_device(search.device)`. `jax.vmap` is refused: `searches` is the batch.

A successor of a numeric table can have a value that is not an int32 (i32 storage). On a CUDA device this ends as
[in the torch search](#tree-searches-with-torch): every search that expands a state in that step ends `FAILED`, and
`result.check()` raises the OverflowError. On the CPU the call that runs the step, eager or compiled, raises
`jax.errors.JaxRuntimeError` with the message of that error (not an `OverflowError`), and there is no result for any
search of the batch.

**In `jax.shard_map`** every device searches its own rows: make the object with `searches` equal to the rows of one
device, and pass `env_ids`, whose default counts from 0 on every device. With the `env_ids` of the whole batch, each
search and its rows of `policy` are those of one device that searches them all; `offsets` count the rows of one device.
Put `jax.jit` around the `shard_map`.

**Training.** The loop of [the torch search](#tree-searches-with-torch) in JAX: the environments step inside a
`lax.scan` with the action of a search, and the states, policies and values that they collect are the targets.

```python needs-jax
import functools
from mymyr import encoding, rl

encoder = encoding.FlatRelationEncoder(table, targets=("action",))
caps = encoder.capacity_bounds(table, 8)                     # no observation of 8 states exceeds them
env = rj.Env(table, max_steps=20)
search = rj.TreeSearch(table, searches=8, simulations=8, observation=encoder, obs_capacities=caps, successors=1024)
relations = encoding.jax.encode(encoder, env.reset(0, 8)[0].states, np.zeros(8, np.int32), actions=True,
                                capacities=caps).relation_counts.shape[1]
keys = jax.random.split(jax.random.key(0), 6)
params = dict(zip(("relation", "place", "update", "policy", "value"), (
    0.1 * jax.random.normal(k, shape) for k, shape in zip(keys, ((relations, 32), (8, 32), (32, 32), (32,), (32,))))))


def net(params, obs):
    """Two rounds of messages between the tuples and the entities of an encoding: a score per target, a value per
    graph."""
    columns = encoding.tuple_columns(obs)
    entities, live = obs.relation_args, columns.live[:, None]
    graphs = obs.entity_offsets.shape[0] - 1
    h = jnp.zeros((obs.entity_role.shape[0], 32))
    for _ in range(2):
        said = h[entities] + params["place"][columns.position] + params["relation"][columns.relation]
        tuples = jnp.zeros((entities.shape[0] + graphs * relations, 32))
        tuples = jax.nn.relu(tuples.at[columns.tuple].add(jnp.where(live, said, 0)) @ params["update"])
        h = h + jnp.zeros_like(h).at[entities].add(jnp.where(live, tuples[columns.tuple], 0))
    pooled = jnp.zeros((graphs, 32)).at[encoding.entity_graph(obs)].add(h)
    return h[obs.target_entity] @ params["policy"], jax.nn.sigmoid(pooled @ params["value"] / 16)


def policy_and_value(params, batch):
    scores, value = net(params, batch.obs)
    return batch.scores_of_targets(scores), value


def act(params, state, key):
    searched = search.init(state.task_ids, state.states, seed=0, env_ids=state.env_ids, draws=state.draws)
    searched = search.run(searched, functools.partial(policy_and_value, params), max_steps=search.simulations + 1)
    r = search.result(searched)
    stepped = env.step(key, state, r.action)[0]
    left_out = r.truncated | (r.status == r.FAILED) | (r.status == r.RUNNING)
    return stepped, (state.states, state.task_ids, r.policy, r.value, left_out)


@jax.jit
def collect(params, state, key):
    return jax.lax.scan(functools.partial(act, params), state, jax.random.split(key, 4))


def loss(params, seen):
    def one(states, ids, policy, value, left_out):
        obs = encoding.jax.encode(encoder, states, ids, actions=True, capacities=caps)
        scores, v = net(params, obs)
        rows = encoding.action_rows(obs)                     # the successor of each target slot, -1 without one
        target = jnp.where(rows >= 0, policy[jnp.maximum(rows, 0)], 0.0)
        log_p = rl.segment_log_softmax(scores, obs.target_offsets)
        cross_entropy = -jnp.where(target > 0, target * log_p, 0.0).sum() / 8
        return cross_entropy + jnp.where(left_out, 0.0, jnp.square(v - value)).mean()

    return jax.vmap(one)(*seen).mean()


@jax.jit
def update(params, seen):
    value, gradient = jax.value_and_grad(loss)(params, seen)
    return jax.tree_util.tree_map(lambda p, g: p - 0.1 * g, params, gradient), value


state, _ = env.reset(0, 8)
state, seen = collect(params, state, jax.random.key(1))
assert not np.asarray(seen[4]).any()                         # every search ended and has its rows
before = loss(params, seen)
for _ in range(20):
    params, _ = update(params, seen)
assert loss(params, seen) < before
```

### TreeSearch or mctx

In JAX a Gumbel search can also be run with mctx through [the mctx adapter](rl.md#the-mctx-adapter). Use
`TreeSearch` for a search over the states of a planning task; use mctx for what `TreeSearch` does not offer: PUCT
(`muzero_policy`) and the other policies of mctx, a `qtransform` or a `recurrent_fn` of your own, such as a learned
model, or a discount that changes from step to step.

| | `mymyr.rl.jax.TreeSearch` | the mctx adapter |
|---|---|---|
| actions of a node | the successors of its state, however many | `num_actions=K` slots: successors past K are not searched |
| a state's policy | does not depend on a padding size | can depend on whether K exceeds the number of successors |
| actions back to a state of the path | probability 0 (`revisits="keep"` searches them) | searched as new nodes |
| goals | known when the parent is expanded; they cost no call of the function | known once the node is stepped to |
| dead ends | known when the state itself is expanded; the function's value for it is not used | the same |
| noise | of `seed`, `env_ids` and `draws`, the same on every device and framework | of the JAX key that the policy gets |
| equal inputs on other devices | the same bytes | XLA's sums, `exp` and `log` can differ in the last bits |
| frameworks | NumPy, torch and JAX | JAX |
| costs of actions, goals per search, paths to a goal | `cost_weight`, `goals=`, `paths` | what you build |
| out of room | `max_edges` bounds the successors of a search's nodes: `OUT_OF_STATES` | the arrays hold K slots for every node |

With `revisits="keep"` and without noise, both give the same visit counts and actions at the start from the same logits
and values, where no padding slot takes part.

