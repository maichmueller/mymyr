# Heuristics

Create a heuristic with `mymyr.search.Heuristic(task, kind)`. Built-in kinds are `"blind"`, `"goal_count"`, `"max"`,
`"add"`, `"ff"`, `"h2"`, `"set_additive"`, `"lmcut"` and `"lmcount"`, one name each. `"goal_count"` is the
[goal count](conventions.md#names): how many parts of the goal do not hold. Call the object on a state for its value.
Positive infinity means the heuristic proves the state is a dead end. LM-cut and the landmark count, whose value depends
on the path to a state, have their own section in the [search guide](search.md#lm-cut-and-the-landmark-count). Option
names and defaults follow the [API conventions](conventions.md).

```python
from pathlib import Path

import mymyr
from mymyr import datasets, search

data = Path("tests/data/pddl/counters")
task = mymyr.Task.from_pddl(data / "domain.pddl", data / "p01.pddl")
state = task.initial_state

for kind in ("max", "add", "ff", "h2", "set_additive"):
    heuristic = search.Heuristic(task, kind)
    print(kind, heuristic(state))

space = datasets.state_space(task, remove_if_unsolvable=False)
perfect = search.Heuristic.perfect(space)
result = search.astar(task, heuristic=perfect)
print(perfect(state), result.cost)
```

`max`, `add`, `ff`, `h2` and `set_additive` are delete-relaxation heuristics. They ignore numeric conditions and
effects. Set-additive sums the costs of its union of supporting actions. A goal that is statically false (a literal over
a static predicate or a constraint over static functions fails, or an atom is wanted both true and false) is a dead end
for every one of them, and for `lmcut` and `lmcount`: the value is infinity in every state.

`ff` and `set_additive` choose, among the operators that reach a proposition at its final cost, the one of lowest level
(1 + the largest level of its preconditions; propositions that cost 0 from the start have level 0), and of those the
smallest operator id. No queue order decides, so the CPU and the CUDA heuristics give equal values. A state outside the
grounding is valued by the lifted evaluation, which keeps its own order.

Costs follow the task's objective by default (`costs="auto"`): every action costs 1 in a task without action costs and
metric, and its action cost otherwise. `costs="unit"` and `costs="real"` override this. Real costs are exact for zero
and fractional costs with up to 6 decimal places (the relaxation counts them in units of 10^-k) and rounded down
beyond; an action whose cost depends on the state, and every action under a metric over numeric fluents, costs 0 in
the relaxation, and an action whose cost is undefined is never applicable and left out. So `max` and `h2` never
overestimate the cost of reaching a goal (nor does `lmcut`), and A* with them finds an optimal plan. `costs="unit"` is
not admissible on a task with zero-cost actions or actions that cost less than 1: unit costs count every action as 1, so
a goal reached through zero-cost actions (true cost 0) gets a positive estimate, and A* need not find an optimal
plan. The h² and set-additive
implementations use grounded evaluation; they do not support `evaluation="lifted"`.

The perfect heuristic stores goal distances from a complete `mymyr.datasets.StateSpace`. Use
`search.Heuristic.perfect(space)` (the task's objective; `costs="unit"` or `"real"` to override) to reuse a space, or
pass `heuristic="perfect"` to A* or GBFS to have search generate it within the supplied state and time budgets. A state
outside the space is rejected.
