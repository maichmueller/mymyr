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

## Batches of rows

`mymyr.rl.RowHeuristic(table, kind)` values the rows of many instances at once: row i is a state of instance
`task_ids[i]` of a [table or suite](rl.md), and its value is `max`, `add`, `ff`, `set_additive`, `h2` or `lmcut` of that
state under that instance's goal. The values equal `search.Heuristic`'s, rounded to float32, whatever the framework of
the rows is. `"goal_count"` and `"blind"` are kinds of it too, and `RowHeuristic.perfect` makes the [heuristic of goal
distances](#goal-distances-of-state-spaces). `"lmcount"` depends on the path to a state and stays with
`search.Heuristic`. The object grounds every instance when it is made, in parallel on `pool=` (a `mymyr.rl.ThreadPool`,
which the calls use as well), and shares what it grounded with others that value the same task. An instance whose
grounding exceeds `max_operators` raises `ValueError` with its number. The object pickles by its arguments without
`pool=`, so unpickling grounds again. Between calls it keeps up to 64 MiB of search arrays on the host, those of the
instances valued last (and always those of one instance per thread of the pool).

```python
import numpy as np

from mymyr import rl

suite = rl.TaskSuite.group([task])
rows = np.stack([np.asarray(task.encode([state]))[0]] * 3)
h = rl.RowHeuristic(suite, "ff", pool=rl.ThreadPool(2))
value, status = h(rows, np.array([0, -1, 0], np.int32))
assert value[0] == value[2] == search.Heuristic(task, "ff")(state)
assert np.isnan(value[1]) and status.tolist() == [0, 1, 0]
assert rl.RowHeuristic(suite, "goal_count")(rows, np.zeros(3, np.int32)).value.tolist() == [1.0] * 3
```

A call gives `(value, status)`, both of length N. A row has a value (float32, +inf for a dead end of the relaxation) or
else NaN and a [status](conventions.md#rows-of-states): the bits of `rl.row_status`, and 64 for a state or a goal that
lies outside the relaxed grounding of its instance, which this heuristic does not value by a lifted fallback. A row with
task id -1 is padding. In host memory another invalid row raises `ValueError`. `goals=(goal_pos, goal_neg)` values the
rows under masks over the fluent atoms in place of the instances' goals, as in `rl.is_goal`. A negative literal needs a
"false" proposition of its atom to be valued; the `h2` value also counts the negative literals that do not hold. The
call takes NumPy arrays, `State` objects, torch tensors and JAX arrays on the CPU and on CUDA, and traces under
`torch.compile`, `torch.func.vmap`, `jax.jit`, `jax.vmap` and `lax.scan`. An object can be called from several threads at
once.

**On CUDA** the rows are valued on the device, with the host's values and status bit for bit, on torch's current stream
or XLA's. A JAX function's calls run inside XLA's command buffers with a scratch that is XLA's; tracing uploads nothing,
and a compiled function keeps the tables that it uses. The first call on a device uploads the groundings and waits for
the upload; later calls wait for nothing and capture into CUDA graphs (the first use inside a capture raises
`ValueError`, and the object must live as long as the graph). There an invalid row never raises: it gets NaN and its
status. Instances of different size are launched in different forms (a warp or a block of threads per row, scratch in
shared or in global memory); `counters` reports the number of these launch classes and the bytes of the uploaded tables
(torch and JAX upload their own).

`max_scratch_bytes` (default 512 MiB) bounds the global memory that one call uses for its searches, which only large
groundings and `h2` need; with less room than every resident block would take, fewer run at a time, and an instance
that does not fit one block raises `ValueError` at the first use on the device. The call takes the scratch from torch's
allocator or from XLA. `h2` is the case to watch: every row in work has two triangular cost tables beside its
proposition and operator arrays, `4 * P * (P + 1) + 4 * P + 4 * O` bytes, rounded up to 16 bytes, for `P` propositions
(at most 8191, as on the CPU) and `O` operators, and `4 * P` bytes more under goals given as masks.

On a device, `lmcut` runs one thread per row, and each row in work keeps its search in global memory: about
`28 * P + 12 * O + 4 * G` bytes for `P` propositions, `O` operators and `G` ground actions. `max_scratch_bytes` bounds
the rows in work at once, and an instance whose single row does not fit raises `ValueError`.

`ff` and `set_additive` choose among the supporters of a proposition as `search.Heuristic` does: of the operators that
reach it at its final cost, the lowest level and then the smallest operator id. [LM-cut](search.md#lm-cut) breaks its
ties by the order of the goal's atoms: under the instances' own goals a row has the value of `search.Heuristic`, and
under `goals=` that of the same goal listed with its atoms in ascending order, as a search with `goal=` values it. The
two can differ for one and the same goal.

## Goal distances of state spaces

`mymyr.rl.RowHeuristic.perfect(table, spaces)` is the perfect heuristic of rows: the value of a row is the goal distance
of its state in the state space of its instance, the value of `search.Heuristic.perfect` in float32, and +inf where no
goal is reachable. Use it for the targets of a value or policy network while instances are small enough to enumerate.

```python
from pathlib import Path

import numpy as np

from mymyr import datasets, rl

domain = Path("tests/data/pddl/gripper")
table = rl.TaskTable.from_pddl(domain / "domain.pddl", [domain / "p01.pddl", domain / "p02.pddl"])
spaces = datasets.generate_many(table.tasks, remove_if_unsolvable=False)  # the states that cannot reach a goal stay
perfect = rl.RowHeuristic.perfect(table, spaces)

ids = np.arange(len(table), dtype=np.int32)
first = rl.expand(table, rl.initial_states(table, ids), ids)
states, ids = first.succ, ids[first.parent]  # a batch of states, and the instance of each

value = perfect(states, ids).value  # [N]
x = rl.expand(table, states, ids)
q = 1 + perfect(x.succ, ids[x.parent]).value  # [M]: the action's cost, 1 here, and the successor's goal distance
optimal = (q == value[x.parent]) & np.isfinite(q)  # [M]: the actions that a cheapest way to a goal takes
count = x.offsets[1:] - x.offsets[:-1]
best = -rl.segment_max(-q, x.offsets)  # [N]: the smallest q of each state
goal = rl.is_goal(table, states, ids)
assert np.array_equal(best[~goal], value[~goal]) and count.min() > 0
assert (rl.segment_max(optimal.astype(np.float32), x.offsets)[~goal] == 1).all()
target = optimal / np.maximum(1, np.add.reduceat(optimal, x.offsets[:-1]))[x.parent]  # [M]: uniform over the optimal
```

`spaces` has one `mymyr.datasets.StateSpace` or `mymyr.cuda.DeviceStateSpace` per instance, or None for an instance
without one. One space alone serves a table of one instance, a `mymyr.datasets.KnowledgeBase` gives each instance the
space that it has of its task, and the results of `mymyr.datasets.generate_many` or
`mymyr.cuda.generate_state_spaces` are taken as they are. `ValueError` names the instances whose space is of another task
(a space of an equal task with the same atom encoding serves) or whose generation was cut off by `max_states` or
`max_seconds`. A row whose state its space does not hold, and every row of an instance without a space, gets NaN and
status 64. A space generated with `remove_if_unsolvable=True` (the default) is None for an instance whose initial state
cannot reach a goal; `remove_if_unsolvable=False` keeps such a space.

`costs="auto"` (default) takes the cost distances of a space unless it has unit costs, `"real"` always the cost
distances and `"unit"` the numbers of actions. With action costs, `q` above is the cost of the action plus the value of
the successor, compared with `value` up to float32 rounding: the values are the float32 of the spaces' float64
distances. For states of a space, the costs of their actions are those of its transitions, `space.arrays()["costs"]`
from `forward_offsets[i]` to `forward_offsets[i + 1]` for state `i`, in the order of the successors of `rl.expand`.

The distances are those to the goals of the instances' tasks: `goals=` raises `ValueError`. The object is called like
the other row heuristics, with NumPy, torch and JAX arrays on the CPU and on CUDA, eager, captured, compiled and mapped,
and pickles with its spaces (a device space as its host copy). The first use on a CUDA device builds a hash table over
the state rows of the spaces there, and a row is found by comparing its atom words and numeric words in full. The rows of
a `DeviceStateSpace` are copied on the device, not through the host; calls on host rows read a host copy of it, which is
downloaded once.

