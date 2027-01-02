# Reinforcement learning

Options follow the [API conventions](conventions.md): `threads=` (default 1, `0`: one per hardware thread), `seed=`,
`max_steps=` (`None`: no truncation; one limit, or [one per instance](#episode-records)).

`mymyr.rl.expand(table, states)` batches action expansion. It returns successor rows and CSR offsets, along with
parent ids and action labels (`schema` and `binding`). NumPy, CPU torch and CPU JAX arrays use the CPU path; the output
uses the input array's framework and word encoding. Inputs are read in place and outputs are views over a mymyr-owned
buffer.

```python
from pathlib import Path

import mymyr
from mymyr import rl

data = Path("tests/data/pddl/counters")
task = mymyr.Task.from_pddl(data / "domain.pddl", data / "p01.pddl")
states = [task.initial_state]
expansion = rl.expand(task, states, goal=True)

print(expansion.succ.shape, expansion.schema, expansion.binding, expansion.offsets)
pool = rl.CpuEnvPool(task, num_envs=4, seed=0, max_steps=20)
pool.reset()
step = pool.step()
print(step.states.shape, step.reward, step.terminated)
```

`TaskTable` groups instances of one domain and `TaskSuite` groups tables from different domains. Pass `task_ids` with a
batch over a table or suite. The `CpuEnvPool` provides asynchronous CPU environments with `send`/`recv`; `step` is a
convenience for enqueueing and waiting for one batch. The environment action is an index into each state's canonical
successor order.

States travel as rows of atom words followed by numeric words, in the encoding of
[State encodings](parsing-and-tasks.md#state-encodings). Tables refuse tasks with lazy atom slots and use one numeric
storage for all instances. A batch's rows are as wide as their widest instance (`words=` fixes the width); each row
costs its own instance's width, and the words past it are zero padding. `rl.numeric_values` decodes numeric words, to
float64 in NumPy and torch and, unless `jax_enable_x64` is on, to float32 in JAX, which has no float64 without it.
`rl.decode(table, rows, task_ids)` turns rows of any framework, JAX's uint32 halves included, back into States
(`Task.decode` reads rows in the task's own layout, with only its own numeric words last).

`rl.is_goal(table, states, task_ids)` tells whether each row satisfies the goal of its instance, with its fluent and
derived literals and its numeric constraints (bool `[N]`), and `rl.num_unsatisfied_goals` gives each row's goal count,
how many parts of that goal do not hold (int32 `[N]`, 0 exactly at the goal): the number that the heuristic
`"goal_count"` and the searches' `layer_order="goal_count"` use. With `goals=(goal_pos, goal_neg)`, masks over the
fluent atom slots with one row per state or one row for all, both test each row against its masks instead of the
instance's goal; `rl.goal_masks` gives the masks of the instances' goals. A row with task id -1 is **padding**: it gives
False and -1. In host memory another row that does not fit its instance raises `ValueError`; on a device and in a traced
JAX function, where nothing waits for the rows, it gives False and -1, too. `rl.row_status(table, states, task_ids)`
never raises for a row and says what is wrong with each one (uint8 `[N]`, 0 for a valid row): the bits are those of
[Rows of states](conventions.md#rows-of-states), the rules of all functions of rows.

```python
import numpy as np

goals = rl.is_goal(task, states)
assert (goals == (rl.num_unsatisfied_goals(task, states) == 0)).all()
gpos, gneg = rl.goal_masks(task, np.zeros(len(states), np.int32))  # one goal per row, to edit
gpos[0], gneg[0] = 0, 0  # the empty goal holds in every state
assert rl.is_goal(task, states, goals=(gpos, gneg))[0]
padded = rl.num_unsatisfied_goals(task, states, np.where(goals, -1, 0).astype(np.int32))
assert ((padded == -1) == goals).all()
```

The three functions take NumPy arrays, torch tensors on the CPU and CUDA and JAX arrays on the CPU and a GPU, and trace
under `torch.compile`, `jax.jit`, `torch.func.vmap` and `jax.vmap`, with the same results everywhere:

```python needs-torch
import torch

rows = torch.from_numpy(task.encode(states).view(np.int64))  # .to("cuda"): the same calls give the same results
potential = -rl.num_unsatisfied_goals(task, rows).to(torch.float32)  # on the device of the rows
assert ((potential == 0) == rl.is_goal(task, rows)).all() and (potential == 0).numpy().tolist() == goals.tolist()
```

A device evaluates the axioms of a goal with derived literals for each row. It cannot run axioms with a rule of more
than 16 parameters or with numeric constraints, nor those of an instance with more than 2048 objects: the rows of a
table with such a goal go to the host and back, which waits, and a CUDA graph capture refuses the call. Tests of
`goals=` masks and `rl.row_status` never do.

For a potential from a delete-relaxation heuristic, `rl.RowHeuristic(table, "ff")` values the rows of many instances at
once, with the values of `search.Heuristic` and the same row rules (task id -1 is padding, a status says why a row has no
value). It takes the framework of the rows, values CUDA rows on the device, and traces in compiled functions:

```python
heuristic = rl.RowHeuristic(task, "ff")
potential = -heuristic(states).value  # float32; NaN where a row has no value
assert (potential[goals] == 0).all() and (potential <= 0).all()
```

For instances whose state spaces can be generated, `rl.RowHeuristic.perfect(table, spaces)` gives the exact
[goal distance](heuristics.md#goal-distances-of-state-spaces) of every row in the same way: the target of a value
network, and with the values of the successors the optimal actions of a batch.

### Heuristic values as potentials and features

**Reward shaping with a potential.** `gamma * potential(reached) - potential(before)` added to the reward leaves the
optimal policies as they are if the potential of a terminal state is 0. The reached state of a step is in `final_states`,
before an autoreset, and its instance in `final_task_ids`: `task_ids` of the environment are those of the next episode
where the step reset a row. The state after an autoreset is the initial state of its instance, so the potentials of all
initial states are computed once and a step values one batch:

```python needs-torch
import torch

from mymyr.rl.torch import BatchedEnv

data = Path("tests/data/pddl/gripper")
train = rl.TaskTable([mymyr.Task.from_pddl(data / "domain.pddl", data / name) for name in ("p01.pddl", "p02.pddl")])
env = BatchedEnv(train, 8, device="cpu", max_steps=20)
h = rl.RowHeuristic(train, "ff")
gamma, bound = 0.99, 100.0


def potential(states, task_ids):
    return -h(states, task_ids).value.clamp(max=bound)  # +inf, a dead end of the relaxation, is `bound` away


every = torch.arange(len(train), dtype=torch.int32)
start = potential(rl.initial_states(train, every), every)  # [I], once
env.reset()
before = potential(env.states, env.task_ids)
for _ in range(30):
    result = env.step()
    after = potential(result.final_states, result.final_task_ids)
    shaped = result.reward + gamma * after * ~result.terminated - before
    done = result.terminated | result.truncated
    before = torch.where(done, start[env.task_ids.long()], after)
    assert torch.equal(before, potential(env.states, env.task_ids))
```

A truncated step is not terminal and keeps its potential. With goals per environment (`goals=True`), clone the masks
before the step, pass them as `goals=`, and value the reset rows with a second call under the new masks instead of
`start`. The loop body waits for nothing on a device after one call there, so it works in a CUDA graph capture and under
`torch.compile`. In JAX it is the same inside `lax.scan`:

```python needs-jax
import jax
import jax.numpy as jnp

from mymyr.rl.jax import Env

jax_env = Env(train, device="cpu", max_steps=20)


def jax_potential(states, task_ids):
    return -jnp.minimum(h(states, task_ids).value, bound)


jax_every = jnp.arange(len(train), dtype=jnp.int32)
jax_start = jax_potential(rl.initial_states(train, jax_every), jax_every)


def shaped_step(carry, key):
    state, before = carry
    state, _, reward, terminated, truncated, info = jax_env.step(key, state, jnp.full(8, -1, jnp.int32))
    after = jax_potential(info["final_states"], info["final_task_ids"])
    shaped = reward + gamma * after * ~terminated - before
    before = jnp.where(terminated | truncated, jax_start[state.task_ids], after)
    return (state, before), shaped


jax_state, _ = jax_env.reset(0, 8)
first = jax_potential(jax_state.states, jax_state.task_ids)
(jax_state, last), shaped = jax.jit(lambda c: jax.lax.scan(shaped_step, c, jnp.arange(30)))((jax_state, first))
assert shaped.shape == (30, 8) and jnp.array_equal(last, jax_potential(jax_state.states, jax_state.task_ids))
```

**A feature or a target of a value network.** `h(states, task_ids).value` is a column of the rows;
`torch.log1p(value.clamp(max=bound))` keeps its scale small and `status == 0` is the mask of a loss. A rollout stacks its
steps, `[K, N, row words]`: flatten the first two axes, or map the call with `torch.func.vmap` or `jax.vmap`.

**Values of successors.** The successors of an expansion are rows of the instance of their parent. A padding row has the
parent -1, and `task_ids[-1]` would be the last row's id, so it needs an id of -1 of its own:

```python needs-torch
x = rl.expand(train, env.states, env.task_ids)
q = h(x.succ, env.task_ids[x.parent.long()]).value  # every row of this expansion is a successor
assert q.shape == x.parent.shape and not torch.isnan(q).any()

padded = torch.cat([x.parent, x.parent.new_full((3,), -1)])  # as a fixed-capacity expansion pads its rows
rows = torch.cat([x.succ, x.succ.new_zeros((3, x.succ.shape[1]))])
ids = torch.where(padded >= 0, env.task_ids[padded.clamp(min=0).long()], -1)
q = h(rows, ids).value  # NaN in the padding rows
assert torch.isnan(q[-3:]).all() and not torch.isnan(q[:-3]).any()
```

```python needs-jax
flat = jax_env.expand_flat(jax_state.states, 256, jax_state.task_ids)
ids = jnp.where(flat.parent >= 0, jax_state.task_ids[jnp.clip(flat.parent, 0)], -1)
q = h(flat.succ, ids).value
assert jnp.array_equal(jnp.isnan(q), flat.parent < 0)
```

With goals per row, take the masks of the parents, `goals=(goal_pos[parent], goal_neg[parent])`, with the same clamp.

`rl.initial_states(table, task_ids)` gathers the initial states of the rows' instances (`table.initial_states()` has
those of all instances, `[I, W + NN]`), `rl.goal_masks(table, task_ids)` their goals as masks, `rl.object_offsets` the
offsets of their objects and `rl.task_domains` their domains. These arrays and
`rl.numeric_values(table, states, task_ids)` are in the framework and on the device of the ids or the states: NumPy,
torch on the CPU and CUDA, JAX on the CPU and a GPU, and traced arrays of `torch.compile`, `jax.jit`,
`torch.func.vmap` and `jax.vmap`. The rows have `table.words` atom words whatever their ids are, so a compiled function
has one shape. A padding row (task id -1) is zero, has no objects and the domain -1, and its numeric values are NaN. In
host memory every other id outside the table raises `ValueError`; on a device and in a traced JAX function, where
nothing waits for the values, its row is a padding row.

```python
table = rl.TaskTable([task, task])
ids = np.array([1, -1, 0], np.int32)
starts = rl.initial_states(table, ids)
assert starts.shape == (3, table.words + table.numeric_words) and not starts[1].any()
assert rl.is_goal(table, starts, ids).tolist() == [False] * 3
assert rl.object_offsets(table, ids).tolist() == [0, *np.cumsum([task.num_objects, 0, task.num_objects])]
values = rl.numeric_values(table, starts, ids)  # [3, S], in the order of task.numeric_names
assert np.isnan(values[1]).all() and (values[0] == task.initial_state.numeric_values()).all()
```

A function that reads the arrays of a table on a CUDA device uploads them with its first use there, by the rules of
[CUDA](cuda.md): that call waits, the device keeps the arrays while the table lives, and it comes before a CUDA graph
capture.

`rl.expand`, the action masks below, `rl.decode`, `rl.match_first`, `rl.novelty_update`, `rl.prefix_masks`,
`rl.schema_masks` and the hindsight helpers read the elements of their arrays in native code. A tensor without memory,
such as the fake tensors `torch.compile` traces with, raises `TypeError` there, and a tensor that `torch.func.vmap` maps
over is an error; compiled code calls the custom ops in `torch.ops.mymyr` instead. The helpers that are made of torch
operations trace as they are: `rl.popcount`, the `rl.segment_*` functions and `rl.gae`. So do `rl.visited_mask` and the
functions of rows, `rl.is_goal`, `rl.num_unsatisfied_goals`, `rl.row_status`, `rl.initial_states`, `rl.goal_masks`,
`rl.object_offsets`, `rl.task_domains`, `rl.numeric_values` and [`rl.action_costs`](#costs-of-expanded-actions), which
call their ops, and `torch.func.vmap` maps the functions of rows.

## Action masks without an expansion

`rl.applicable_schemas(table, states, task_ids=None, *, pool=None)` returns bool `[N, S]`, where
`S` is the maximum schema count across the table's domains. A schema is true when it has an applicable full binding.
`rl.applicable_objects(table, states, schema, prefix, depth, task_ids=None, *, num_objects=None, pool=None)`
returns bool `[N, O]`: object `o` is true exactly when `(schema, prefix[:depth], o, ...)` has an applicable completion.
`O` defaults to the maximum object count of the table; `num_objects` can increase it with false padding.
`rl.is_applicable(table, states, schema, binding, task_ids=None, *, pool=None)` returns bool `[N]` for full labels.

```python
schemas = rl.applicable_schemas(task, states)
objects = rl.applicable_objects(task, states, schema=0, prefix=None, depth=0)
# Choose objects, extend an int32 prefix [N, depth], then ask for the next parameter.
```

Schemas are domain-local indices, passed as an integer for all rows or int32 `[N]`. Objects are instance-local
indices. Prefixes are int32 `[N, >= depth]` (`None` at depth zero); bindings are int32 `[N, >= arity]`, with
ignored padding past each schema's arity. Invalid schemas (including `-1` padding), objects and bindings produce
false rows. The scalar depth must be below the arity of every valid selected schema, or the call raises
`ValueError`. A binding width below any valid selected schema's arity also raises `ValueError`.
Zero-parameter schemas participate in `applicable_schemas` and
`is_applicable` with binding shape `[N, 0]`.

These functions take a Task, TaskTable or TaskSuite and the same state inputs as `expand`: NumPy, torch or JAX
arrays, a State, or a list of States. Outputs use the state array's framework (States produce NumPy arrays).
Calls release the GIL, accept `pool=ThreadPool(T)` and support concurrent callers. CUDA state arrays run on their
device with the same results (see [Action masks and label steps on the device](#action-masks-and-label-steps-on-the-device)).
Inside `jax.jit`, `jax.vmap` and `lax.scan`, use the [masks of `mymyr.rl.jax`](#action-masks-and-label-steps-in-jax).

The masks equal `schema_masks(rl.expand(...))` and `prefix_masks(rl.expand(...), ...)` with witness pruning off.
Full-label checks equal membership in that expansion's labels, including derived and numeric preconditions and
numeric effect applicability. Matchers compile lazily per schema and parameter; each candidate needs one witness
for its remaining parameters. Numeric effects may require several witnesses before a candidate is accepted. Each
workspace caches its most recently prepared row, reusing its view and axiom closure for consecutive equal rows.
This supports parameter-by-parameter decoding with one-row calls.
The witness search can backtrack exponentially in the number of remaining parameters; it avoids storing or
visiting the full applicable set when a witness can be found early.

### Stepping by label

With `actions="label"` the environments take labels as actions:

| Environment | A step |
|---|---|
| `mymyr.rl.torch.BatchedEnv(table, N, actions="label")` | `env.step((schema, binding))`, int32 tensors on the environments' device |
| `rl.CpuEnvPool(table, N, actions="label")` | `pool.step(actions=(schema, binding))`, `send` likewise, integer arrays |
| `mymyr.rl.jax.Env(table, actions="label")` | `env.step(key, state, (schema, binding))`, integer arrays, under `jit` too |

`schema` is `[N]` and `binding` is `[N, L]`, with at least the suite's largest schema arity (`label_width`) columns. A
pool's `send` and `step` take a row per env id they are given. Schema ids belong to each row's domain and object ids to
its instance; columns past an action's arity are ignored. The result's `schema` and `binding` report the applied
action, with `-1` padding and all `-1` for a row that did not move. An inapplicable or malformed label in a nonterminal
state with applicable actions leaves the state unchanged, sets `invalid`, and earns `step_reward`. The same labels give
the same states and results, bit for bit, in all three.

Label mode checks and applies the chosen action directly. Its `count` is int32 0/1: whether the observation has
any applicable action, found with witness pruning. This also applies to reset, refresh, and `core.initial_counts`.
Dead ends, absorbing goals, rewards, costs, truncation, goal masks, visited tables, input providers,
`next_task_ids` and instance sampling, same-step autoreset, episode records and `final_states` have the same semantics
as `actions="index"` (the default), and so have [`step_path`](#stepping-along-a-path), with `schema` `[N, T]` and
`binding` `[N, T, L]`, saved states and snapshots (which load into environments of the same `actions`). Labels include
every applicable binding, regardless of `witness_pruning` and `canonical_order`, and so do the action rows of
`obs_actions` and the JAX environment's `expand`. A step without labels and `random_actions()` raise `ValueError` in
label mode, since a uniform random action requires enumerating the action space; for the same reason a rollout and
[`evaluate`](#evaluating-a-policy) need a policy, which returns `(schema, binding)`. The mctx adapter searches over
successor slots and takes `actions="index"` only.

A policy gets its labels from an expansion, or parameter by parameter from the
[action masks](#action-masks-without-an-expansion):

```python
from pathlib import Path

import numpy as np
import mymyr
from mymyr import rl

data = Path("tests/data/pddl/blocks")
task = mymyr.Task.from_pddl(data / "domain.pddl", data / "probBLOCKS-8-0.pddl")
pool = rl.CpuEnvPool(task, 4, actions="label", max_steps=8)
batch = pool.reset()
expansion = rl.expand(task, batch.states)
first = expansion.offsets[:-1]  # the first action of each row
result = pool.step(actions=(expansion.schema[first], expansion.binding[first]))
assert not result.invalid.any() and np.array_equal(result.schema, expansion.schema[first])
assert (pool.step(actions=(np.full(4, -1), result.binding)).invalid).all()  # no schema: nothing moves
```

`label_width` is the largest schema arity, so a table or suite whose schemas are all nullary (for instance once
[unused parameters collapse](parsing-and-tasks.md#unused-parameters)) has `label_width` 0, and every binding array has zero columns:
`rl.expand` (`[M, 0]`), the `CpuEnvPool`, the torch `BatchedEnv` on the host and the device (step results `[N, 0]`,
label steps take `binding` `[N, 0]`, captured steps alike), the JAX env (`info["binding"]` `[N, 0]`, `expand`
`[N, K, 0]`, `expand_flat` `[M, 0]`), the plan rows of `mymyr.datasets` and the labels of state spaces and their files.

Label stepping runs on the host (NumPy, torch and JAX on the CPU, including `torch.compile` and `jax.jit`) and on a
CUDA device (see [Action masks and label steps on the device](#action-masks-and-label-steps-on-the-device)). The C++
API selects `EnvConfig::actions = rl::ActionSpace::Label` and passes `rl::Labels{schema, binding, stride}` to
`HostEnv::step`, `CpuEnvPool::send`, `step` and `step_path`, and `cuda::DeviceEnv::step`; `stride` is the binding row
width in int32 elements.
Index mode uses `rl::ActionSpace::Index` and `rl::Actions`.

## Derived words

Derived atoms are never stored in states. `rl.expand(..., derived=True)` also returns, for every successor, the bitset of
its derived atoms (`expansion.derived`, `[M, D]` words in the encoding of the states, bit `d` of the row for derived slot
`d`), from one axiom evaluation of the successor row; the same evaluation yields the goal flag. `D` is
`table.derived_words` (`suite.derived_words`: the widest domain; `task.derived_words` for one task), and 0 for tasks
without derived atoms, whose arrays are zero-width. An instance with fewer derived words has zeros past its own. The
words are exactly what the [relational encoder](encoding.md) evaluates itself, so they can replace its evaluation.
On the device, `expand_into(..., status=, stream=)` (`status` an int32 device array `[1]`) does not wait for the device
and needs `stream=`, the stream that reads its outputs (for instance `torch.cuda.current_stream()`): the expansion runs
on it, so the outputs are ready in that stream's order, and without `stream` the call raises `ValueError`. The total
stays in `offsets[N]` (true counts), and `status[0]` gets bit 0 when the successors exceed the capacity and bit 1 when a
row is invalid (a task id outside the table, bits its instance has no slot for, a successor wider than `succ`; nothing
is written then); successor rows past the total are zero. Bit 2 (value 4), set with bit 1, says that a successor of a
numeric table has a value that is not an int32 (i32 storage), which makes the batch invalid; a call that waits raises
`OverflowError` for it. The result holds only `capacity`, unless the table's expansion needs the host (instances
expanded apart, CPU-fallback schemas or axioms beyond the device's evaluator, numeric rows of more than 64 words,
numeric instances of more than 512 objects,
[numeric conditions or effects without a numeric value](cuda.md) in one instance, suites of several domains, batches
beyond one chunk of views), which waits as without `status` and returns the usual keys (`total` among them): then rows
past the total keep what the destination held, and an invalid row raises `ValueError` instead of setting bit 1.
A table of several numeric instances, mixed widths included, expands in one batch, as a classical table does.
The optional `row_count=` is a contiguous int32 or uint32 CUDA array `[1]`, read as an unsigned count clamped to
`N`. Only that prefix is expanded or validated; offsets past it repeat the live total. This needs `status=` and an
asynchronous device table: host expansion is rejected when a device live count is supplied.
Capacity and overflow follow `succ`: rows past the capacity are counted, not written; `derived=False` leaves every other
output unchanged and costs nothing. `expand_into` takes a `derived=` destination (it needs `succ=`), `exp.pad(k)` /
`k=` carry `padded.derived` `[N, k, D]` with zero padding, and device inputs fill the words on the device (every device
expansion path, including tables of instances with axioms and suites). The torch ops `expand` and
`expand_flat` return the words as their seventh result with `derived=True`, and `expand` and `expand_flat` of
`mymyr.rl.jax` and of its `Env` fill the `derived` field (uint32 pairs).

```python
from pathlib import Path

import mymyr
from mymyr import rl

data = Path("tests/data/pddl/features")
task = mymyr.Task.from_pddl(data / "domain.pddl", data / "p01.pddl")
expansion = rl.expand(task, [task.initial_state], derived=True)
print(expansion.derived.shape)
```

## Successor hashes and no-op actions

On host and CUDA arrays, `rl.expand(..., hashes=True, noops=True)` returns `succ_hash` (uint64; torch uses int64 bit patterns)
and `noop` (bool), one per successor. The hash is the native state hash: trimmed atom words seeded by the numeric
words. For instances with the same numeric width it equals
`mymyr.hash_rows(exp.succ, numeric_words=exp.numeric_words)`. For mixed numeric widths, use each instance's numeric
prefix, omitting its padding, when hashing rows separately. `mymyr.hash_rows(states)` over a list of States hashes
each with its own numeric words. It excludes derived atoms and differs from Python's task-aware `hash(state)`. No-op equality includes the numeric words bit for bit: changing the sign of
zero or a NaN payload is a change. Derived words do not enter equality.

`drop_noops=True` removes no-op successors separately for each parent, keeping all successors when every one is a
no-op. Parents with no successors stay empty. Kept rows retain their order, and `exp.index` gives each row's position
in its parent's full successor order, so that it can be used as an environment action. With `canonical_order=False`
or witness pruning, it refers to that expansion's own order. Filtering also returns `noop` even without `noops=True`.

```python
import numpy as np
import mymyr
from mymyr import rl

task = mymyr.Task.from_pddl("tests/data/pddl/blocks/domain.pddl",
                           "tests/data/pddl/blocks/probBLOCKS-8-0.pddl")
full = rl.expand(task, [task.initial_state], hashes=True, noops=True)
assert np.array_equal(full.succ_hash, mymyr.hash_rows(full.succ, numeric_words=full.numeric_words))
kept = rl.expand(task, [task.initial_state], hashes=True, drop_noops=True)
assert np.array_equal(kept.succ, full.succ[full.offsets[kept.parent] + kept.index])
assert kept.generated == full.total
padded = kept.pad()
assert np.array_equal(padded.succ_hash[padded.mask], kept.succ_hash)
assert np.array_equal(padded.canonical[padded.mask], kept.index)
```

`generated` counts successors before filtering; `total` and `offsets` count kept successors. A fixed `capacity` bounds
`generated`, so filtering cannot hide an overflow (`generated > capacity`). On that overflow with filtering, `total`
and `offsets` are the counts before filtering (`offsets[N] == total == generated`) on every platform, and the rows
and per-successor outputs are unspecified: size `capacity` from `generated` or `offsets[N]`.
`expand_into` accepts `succ_hash=`, `noop=` and `index=` destinations; `drop_noops=True` requires `index=` when it
writes any per-successor array. With `offsets=` alone the capacity is 0, so the offsets are the counts before
filtering. Digests work with `succ=None`, without
storing successor rows; they are exact for every stored row, also one too wide for `words` (`words_needed`), and the
width bounds stored rows only, so a label-only call never reports a width overflow. A single `Task` may use lazy atom slots: expansion
uses its live slot layout, counts new atoms as changes, and grows output rows automatically unless `words=` fixes
the width. Tables require fixed atom slots. Every requested array is filtered alike, including goal
flags and derived words. The padded view adds zero-padded hashes and no-op flags and, when filtering, `canonical`:
each kept successor's position in its parent's full order, -1 padding. Its `index` is always the flat row.
Padding preserves the flat expansion's capacity and atom-word width overflow, even when `K` fits every parent's count.

The [JAX expansions](#jax-expansions) accept `hashes`, `noops` and `drop_noops` under `jit` and `vmap`; hashes
use uint32 pairs (low word first), the padded result names the positions `canonical` and the flat one `index`, and
`generated` is a scalar pre-drop count. The capacity bounds the pre-drop count there too.
Absent digests are `None` and cost no digest work.

On CUDA arrays, `rl.expand` and `rl.expand_into` compute the same hashes, no-op flags and filtered rows bit for bit,
also without a `succ=` destination (the label-only form), and `mymyr.hash_rows(rows, numeric_words=..., stream=...)`
hashes device rows. With `status=` and `stream=` the filtering stays on the stream and captures in CUDA graphs; an
overflowing filtered call reports the offsets before filtering, as on the host, so `offsets[N]` sizes the next
capacity. The JAX expansions take the same flags on a CUDA device. The torch ops `mymyr::expand` and
`mymyr::expand_flat` take `derived`, `rows`, `hashes`, `noops` and `drop_noops` and return eleven tensors `(succ,
parent, schema, binding, goal, offsets, derived, succ_hash, noop, index, status)`, empty where absent; the padded
op's `index` slot holds the canonical positions. `rows=False` selects label-only output, `capacity=` keeps counts and
status on the device, and both trace with `torch.compile(fullgraph=True)`. See [CUDA](cuda.md#driver).

## JAX and PyTorch

The optional `mymyr.rl.jax.Env` is a functional environment whose `reset` and `step` methods work under
`jax.jit`, `jax.vmap` and `jax.lax.scan`. JAX device arrays can use the CUDA path. `mymyr.rl.torch.BatchedEnv` provides
batched tensor environments; `mymyr.rl.torch.PlanningEnv` adapts them to TorchRL and needs `torchrl` and `tensordict`.

On the CPU, `mymyr.rl.jax.Env(..., track_visited=H)` carries per-episode tables in `state.visited` (uint32 `[N, 2H]`,
low/high halves of 64-bit hashes), `state.visited_count` (int32 `[N]`) and `state.visited_status` (int32 `[N]`, sticky
bit 0 once the row's table overflowed; every state array leads with the rows, so states split and join by rows). `H` and
`track_visited=True` follow the capacity rules in [Revisit avoidance](#revisit-avoidance). `info["revisited"]` tests the
reached state before insertion and autoreset. Reset clears selected histories and inserts initial states;
`env.clear_visited(state, mask=None)` returns a state with selected histories cleared and current states inserted,
retaining overflow status. `refresh(state)` preserves histories. Disabled tracking uses `[N, 0]` table/status arrays and
reports false revisit flags. A JAX `Env` on a CUDA device keeps the same tables on the device.
`mymyr.rl.jax.visited_mask` (also dispatched by `rl.visited_mask`) accepts these uint32 halves, or (u)int64
hashes with JAX x64 enabled (64-bit inputs raise `TypeError` without it; `x.view(np.uint32)` gives the halves), and
equals the NumPy membership operation under jit without host reads. The successor hashes in that layout are
`env.expand_flat(state.states, capacity, hashes=True).succ_hash`, and `flat.parent` their parents.

```python needs-jax
import jax
import jax.numpy as jnp
from mymyr.rl.jax import Env

jax_visit_data = Path("tests/data/pddl/blocks")
jax_visit_task = mymyr.Task.from_pddl(jax_visit_data / "domain.pddl", jax_visit_data / "probBLOCKS-8-0.pddl")
jax_visits = Env(jax_visit_task, device="cpu", max_steps=20, track_visited=True)
jax_state, _ = jax_visits.reset(0, 4)
jax_next, _, _, _, _, jax_info = jax.jit(jax_visits.step)(0, jax_state, jnp.full(4, -1, jnp.int32))
assert jax_info["revisited"].all()
jax_state = jax.jit(jax_visits.clear_visited)(jax_next)
assert (jax_state.visited_count == 1).all()
jax_flat = jax_visits.expand_flat(jax_state.states, 64, hashes=True)
jax_seen = mymyr.rl.jax.visited_mask(jax_state.visited, jax_state.visited_count, jax_flat.succ_hash, jax_flat.parent)
assert jax_seen.shape == jax_flat.parent.shape
```

A torch environment and a pool keep their seed; a JAX environment holds no random state, so its key is an argument:
`reset(key, task_ids)` seeds the instance draws, whose counters travel in the state, and `step(key, state)` the random
policy. The same key in every step continues one random stream, because the state counts the draws. `BatchedEnv` and
`PlanningEnv` live on `device=`, by default torch's default device (`torch.set_default_device`, `with
torch.device("cuda")`), a JAX `Env` on JAX's.

Goal states and terminal dead ends are absorbing until reset. Stepping them preserves the state and episode step
counter, returns zero reward and a terminal flag, and reports no action label (`schema=-1`). Reaching a goal or dead
end from a nonterminal state still receives the configured transition reward once. Draw counters advance once per
native step, including absorbing steps.

Every environment reports the reset states that are goals already: solved initial states, and states that satisfy the
goals given to `reset(goal_pos=..., goal_neg=...)`. `CpuEnvPool.reset()` sets `goal` and `terminated`; TorchRL resets
set `terminated` (also for terminal dead ends); torch `BatchedEnv` and JAX `Env` keep a per-environment `at_goal` flag,
which reset, step and `refresh()` write and observations and step results carry. A step reads the flag instead of
testing the current state again, so the next step absorbs those rows. Writing states, instances or goal masks directly
needs `refresh()`. An environment with `goals=True` tests masks alone, so it refuses a table with a goal that masks over
the fluent atoms do not decide: one with derived literals, numeric constraints, a statically false part or a positive
literal over an atom that no reachable state has. Each row's masks must refer only to fluent atom slots of its current
instance; all bits past those slots, including padding words and unused bits in the last word, must be zero. A direct
write that changes `task_ids` keeps the supplied masks: move or replace that row's `goal_pos` and `goal_neg` as needed
before refreshing. A kept mask that fits the new instance is interpreted in its slot layout, even if it came from
another instance; goals are not inferred from a mask's origin. Use `reset(task_ids=...)` to restore the selected
instances' default goals.

Refresh, resets with custom or kept goals, and explicit goal queries validate mask bounds. Ordinary steps rely on
the masks validated by reset or refresh. Invalid masks raise `ValueError` on the host (including `CpuEnvPool.reset`
with custom goals); a rejected host reset leaves the environment unchanged. On CUDA they set a
sticky environment error, reported as `ValueError` by `check_errors()`; the general path also reports pending errors
at its next step or refresh. JAX uses the same checks on its CPU and CUDA backends (CPU validation errors surface
through the FFI). After a device error,
supply valid masks and refresh before using the observation or stepping; results produced with invalid masks are
unusable. Refresh preserves visit histories; use `clear_visited()` when a direct write starts a new history.
Both environments use successor indices as discrete actions. JAX, PyTorch and TorchRL are optional dependencies.
A padded action space of K slots (`PlanningEnv(max_actions=K)`, padded expansions) holds a state's first K successors
in canonical order: later successors are out of reach even when only they lead to a goal (a padded expansion reports
such states by `count > K`).

### The mctx adapter

`mymyr.rl.jax.mctx_root` and `mctx_recurrent_fn` give [mctx](https://github.com/google-deepmind/mctx) the root and the
model of a batched tree search over `num_actions=K` successor slots. The adapter reads the terminal test of the root and
of each node from `at_goal` and the successor count, without a step; it preserves the entire embedding at absorbing
nodes and sets reward, discount and value to zero. Zero-successor tree nodes are terminal even when the environment
disables dead-end termination. With an observation encoder and `obs_actions=True` its value and prior functions read the
encoding and the action rows of every node; `encoding.target_of_action(obs.encoding, actions)` with the actions
`0..num_actions-1` of each row brings the scores of the action targets into the order of the slots.

[`mymyr.rl.jax.TreeSearch`](search.md#tree-searches-with-jax) searches the states' own action sets without mctx
([which to use](search.md#treesearch-or-mctx)). Two things differ from it:

- **Padding.** mctx sees K actions in every node. A slot past the state's successors has no prior probability to speak
  of and is never tried, but mctx's completed Q values give it the mixed value of the node and include it in the
  smallest and largest value by which they scale. While an action of the node is untried, that value is among them
  anyway; once all are tried, it can widen the range. So the action and the improved policy (`action_weights`, the
  training target) of a state can depend on whether K exceeds its number of successors.
  [`rl.segment_improve`](#improved-policies), over ragged action sets, has no padding.
- **Cycles.** Nodes are paths, not states: a successor that is a state further up the path, as after an action that
  undoes the one before it, is searched like a new one. Where most actions can be undone, a good part of the
  simulations walks back.

### JAX expansions

`mymyr.rl.jax.expand_flat(table, states, task_ids=None, capacity=M)` is `rl.expand` inside `jax.jit`, `lax.scan` and
`jax.vmap`: the successors of `states` (uint32 halves `[N, 2 * row_words]`) of a table, suite or task as a
`FlatExpansion` of `M` rows, the same bits on the CPU, on CUDA and from torch. It takes `derived`, `hashes`, `noops`,
`drop_noops`, `canonical_order` and `witness_pruning` as `rl.expand` does, `rows=False` for labels and digests alone and
`live=` for a number of leading states (an integer, eager or traced, clamped to `[0, N]`). `task_ids` are required for
the states of a table of several instances. `expand(table, states, k, capacity=M)` gives the same successors as a
`PaddedExpansion` of `k` per state. `Env.expand_flat(states, M)` and `Env.expand(states, k, capacity=M)` are these calls
over the environment's table in its own successor order, so that a row's position is an action (without `capacity`,
`Env.expand` reads the number of successors back).

`status` (int32 `[1]`) tells what a traced call cannot raise. Bit 0: there are more than `M` successors before
`drop_noops` drops any, or a state has more than `k`; the first `M` are there, none with `drop_noops`, and `generated`
counts them all. Bit 1: a state or a task id is invalid, and the expansion is empty. Bit 2 (value 4), set with bit 1:
a successor's numeric value is not an int32 (i32 storage). A missing or malformed capacity raises `ValueError` when the
call is traced.

On a CUDA device an expansion waits for nothing and XLA may record it in its command buffers, unless the table needs
the host: `expand_unsupported(table, N)` says why (numeric state rows of more than 64 words, numeric instances of more
than 512 objects, several instances with schemas that the CPU expands, an instance with numeric conditions or effects
and no numeric value, a batch above one chunk of the device's scratch, a suite of several domains), and `""` where the
call does not wait. An expansion with a reason runs all the same, as a call that reads the number of successors back
every time. `expand_unsupported` answers for rows of the table's width; state rows with more atom words than the table
wait where, with the numeric values, they are wider than 64 words.
A trace does not know where JAX will run it, so it holds for the CPU and for CUDA, whatever JAX's default device is.
Where JAX has a CUDA device, the trace uploads the table there to ask for the reason; `device="cpu"` leaves that out for
a function that runs on the CPU only.

```python needs-jax
import mymyr.rl.jax as rj

jax_states = jnp.asarray(np.asarray(jax_visit_task.encode([jax_visit_task.initial_state])).view(np.uint32))
assert rj.expand_unsupported(jax_visit_task, len(jax_states), device="cpu") == ""


@jax.jit
def successors(states):
    return rj.expand_flat(jax_visit_task, states, capacity=32, hashes=True, drop_noops=True)


jax_kept = successors(jax_states)
host_kept = rl.expand(jax_visit_task, [jax_visit_task.initial_state], hashes=True, drop_noops=True)
assert int(jax_kept.status[0]) == 0 and int(jax_kept.offsets[-1]) == host_kept.total
assert np.array_equal(jax_kept.index[: host_kept.total], host_kept.index)
```

## Several GPUs in JAX

One program can step environments on all the GPUs of a process: split the rows of a global batch over a mesh and run the
loop in `jax.jit(jax.shard_map(...))`. `mymyr.rl.jax` works there with JAX's default settings (the default partitioner
and `check_vma=True`): environments, banks of starts, random walks, encoders and `mymyr.encoding.wl`, the row functions,
`BatchSearch`, `TreeSearch` and `IwLookahead`. Each device runs the calls on its own rows, so a call's counts are those
of one device: `env.rollout` over a state of `N / R` rows, a `BatchSearch(searches=B / R)` over its `B / R` tasks. The
encoders' capacities are per device too.

The `jax.jit` around the `shard_map` is required. Without it, or under `jax.disable_jit`, JAX runs the mapped function
one operation at a time, where XLA cannot compile the arrays without elements of an environment's state: the calls of
`Env`, `BatchSearch`, `TreeSearch`, `IwLookahead` and `RandomWalks`, and other calls with such an array, raise a
`ValueError` there.

The loop below gives the same environment states and episode statistics on any number of devices, and the same
parameters up to the rounding of the gradients' mean. It runs on one device too.

```python needs-jax
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec as P

from mymyr import rl
import mymyr.rl.jax as rj

mesh_data = Path("tests/data/pddl/blocks")
mesh_table = rl.TaskTable.from_pddl(mesh_data / "domain.pddl",
                                    [mesh_data / "probBLOCKS-8-0.pddl", mesh_data / "smedium.pddl"])
mesh_env = rj.Env(mesh_table, max_steps=10, step_reward=-0.1)
R, N, K, SLOTS = len(jax.devices()), 16, 8, 32  # devices, environments (a multiple of R), steps, action slots
mesh = jax.make_mesh((R,), ("rows",))


def masked(weights, count):
    return jnp.where(jnp.arange(SLOTS) < count[..., None], weights, -1e9)


def update(weights, state, key):
    ids = state.env_ids  # the rows' ids in the global batch

    def policy(obs, step_key):
        logits = masked(weights, obs.count)
        offsets = jnp.arange(logits.shape[0] + 1) * SLOTS
        action = rl.segment_sample(logits.reshape(-1), offsets, seed=step_key, env_ids=ids,
                                   draws=jnp.zeros_like(ids))
        return action.astype(jnp.int32)

    state, out = mesh_env.rollout(key, state, K, policy)
    seen = out.observed()  # the K * N observations that the policy acted on

    def loss(weights):
        logp = jax.nn.log_softmax(masked(weights, seen.count))
        chosen = jnp.take_along_axis(logp, jnp.maximum(out.action.reshape(-1, 1), 0), -1)[:, 0]
        return jax.lax.pmean(-(chosen * out.reward.reshape(-1)).mean(), "rows")  # the mean over all rows

    weights = weights - 0.1 * jax.grad(loss)(weights)  # equal on every device
    table = rj.EpisodeStats(mesh_env.num_instances).update(out).sum("rows").table  # of the episodes of all rows
    return weights, state, table


step = jax.jit(jax.shard_map(update, mesh=mesh, in_specs=(P(), P("rows"), P()), out_specs=(P(), P("rows"), P())))

mesh_state, _ = mesh_env.reset(0, N)  # the rows of the global batch
mesh_state = jax.device_put(mesh_state, NamedSharding(mesh, P("rows")))  # one block of them per device
weights, episodes = jnp.zeros(SLOTS), 0
for it in range(3):
    weights, mesh_state, table = step(weights, mesh_state, jax.random.key(it))
    episodes = episodes + np.asarray(table).view(np.int64)[..., 0]  # [instances, ends, columns]
assert mesh_state.env_ids.shape == (N,) and episodes[..., 0].sum() > 0
```

**The rows.** Reset the global batch outside `shard_map` and split it, as above, or reset inside with each device's
rows: `env.reset(key, N // R, first_env=jax.lax.axis_index("rows") * (N // R))`. Without a `first_env` of its own every
device resets the same environments. `env_ids` travel in the state, so the random policy, `Env`'s instance draws and
`rl.segment_sample` with those ids give each row what it gets on one device. `rj.her_relabel` does with
`env_ids=state.env_ids`, and `rj.RandomWalks` with the place of a device's rows among all `N` walks,
`first_row=jax.lax.axis_index("rows") * (N // R), total_rows=N`; without them both number the rows of their own call,
and every device draws the same. A [`TreeSearch`](search.md#tree-searches-with-jax) needs `env_ids=state.env_ids` in
`init`: the default counts from 0 on every device, so that all of them would draw the same noise. The key that a policy
gets from `env.rollout` is the same on every device as well: draw with the ids, as above, or make it the device's own
(`jax.random.fold_in(key, jax.lax.axis_index("rows"))`).

**What devices exchange** is what the program says. In the loop, the loss is the mean over all rows, and `jax.grad` of
it with respect to parameters that are equal on every device is the whole gradient: with JAX's type check (the default)
`jax.grad` sums over the devices itself, so a `jax.lax.pmean` of the gradient of a device's own loss would give the sum,
not the mean. Rows are exchanged with `jax.lax.all_gather` (a bank of starts that all devices share is
`env.make_starts` of the gathered walks), and statistics with `EpisodeStats.sum(axis_name)`,
which adds the tables exactly (their sums are pairs of uint32, which a plain `psum` would add without the carry). An
`EpisodeStats` carried through a loop inside `shard_map` starts from zeros that the type check wants marked as differing
between devices: `jax.tree.map(lambda x: jax.lax.pcast(x, "rows", to="varying"), rj.EpisodeStats(n))`. A call's
`status` words and counts are per device; `env.check_errors()` covers all devices of its process.

**A state that all devices share.** The loops of `env.rollout`, `BatchSearch.run` and `TreeSearch.run` take from the
state and the arguments of the call over which axes their state differs between devices. Where the state is equal on all
devices and only the policy or the value function differs (weights or a key that it closes over), JAX's type check
refuses the loop: mark the state first, `state = jax.tree.map(lambda x: jax.lax.pcast(x, "rows", to="varying"), state)`.

**Arrays without elements.** XLA's compiler crashes (a segmentation fault, also in programs without mymyr) when an
input of `shard_map` without elements reaches a result, or the carry of a loop, as it is. `EnvState` has such columns
(`goal_pos` without `goals=True`, `costs`, visit tables and so on). The states that `mymyr.rl.jax` returns hold new
arrays, so the loop above needs nothing. A function of your own that carries or returns a state it was given, without a
mymyr call in between, makes those columns anew first:

```python needs-jax
def anew(tree):
    return jax.tree.map(lambda x: x if x.size else jnp.zeros_like(x), tree)


def steps(state):
    return jax.lax.scan(lambda s, _: (mesh_env.step(0, s)[0], None), anew(state), None, length=4)[0]


mesh_state = jax.jit(jax.shard_map(steps, mesh=mesh, in_specs=P("rows"), out_specs=P("rows")))(mesh_state)
```

**Several processes.** With `jax.distributed.initialize`, each process makes its `Env` on one of its own devices (the
default: JAX's default device), resets its rows with `first_env=` its first row, and joins them into the global state
with `jax.make_array_from_process_local_data(NamedSharding(mesh, P("rows")), np.asarray(x))` for each array `x` of the
state. The mesh is over the devices of all processes, and the program is the one above.

**Copies between GPUs.** `jax.device_put` of an array of one GPU onto the mesh copies it from GPU to GPU, and so do
operations on sharded arrays outside of `jax.jit`. Where a machine's IOMMU gets such copies wrong
([Failures and hangs](#failures-and-hangs)), place host arrays: `jax.device_put(jax.tree.map(np.asarray, state), ...)`.
A device that runs out of memory leaves the others waiting for it.

**Tested** with several CPU devices and two processes of them, and with one and two GPUs. Not supported: GPUs of
different models in one program.

## Transition ownership and replay

Environment and HER defaults use a sparse reach-goal objective: `step_reward=0`, `goal_reward=1`,
`dead_end_reward=0`. Successful episodes therefore beat early failures instead of paying a negative cost for each
additional step toward success. Discounting below one favours earlier success; undiscounted sparse returns do not
distinguish successful plan lengths. For unit-cost shaping, configure `step_reward=-1` explicitly and choose goal
bonuses/failure penalties consistently with the episode horizon and discount. These rewards do not automatically
optimize a PDDL action-cost metric.

Torch `BatchedEnv.observation()` snapshots states, task ids, counts and per-environment goals. `step()` returns those
next-observation tensors in `StepResult`, along with `final_states`, the reached states before autoreset, and the
[record of the episode](#episode-records). With an observation encoder (see [Encoded observations](#encoded-observations)), `Observation.encoding` and
`StepResult.obs` / `final_obs` hold their encodings, in new arrays of every call; without one these fields are None,
so iterate the fields by name rather than treating either tuple as all tensors. These snapshots survive subsequent
steps and resets. The public environment tensors are live buffers for native calls and
CUDA graphs: use `observation(copy=False)` or `step(copy=False)` only when intentionally borrowing them, and consume
or copy them before the next mutation. `BatchedEnv.rollout` returns new tensors; the results of a captured rollout are
the graph's own and the next replay overwrites them (see [Rollouts with a policy](#rollouts-with-a-policy)).

In a function under `torch.compile` take copies of an environment's tensors with `observation()`, not with
`env.states.clone()`: when a function writes a tensor in several steps, torch's default backend, inductor, may drop a
`clone()` between them that the function only returns, and the result then has the values of a later step.

JAX `transition_item` records the source observation's instance and goals and uses the reached state, not the
autoreset observation, as its next state. Autoreset replay requires the step's final states (`final=True`, the default); the
helper raises rather than recording an unrelated reset row when a step was made with `final=False`. An environment
without autoreset may leave them out because its next observation is the reached state. Goal-conditioned observations propagate
their source masks automatically; initialize replay with `transition_example(env, goals=True)` for those items.

HER helpers recompute `achieved` and `reward` from the transitions' reached states. Under a relabelled goal the episode
ends at its first state that satisfies the goal, so `valid` marks the relabels whose transition is still part of that
episode: no reached state of the episode's earlier steps in the window satisfies the goal. With `prev_states` (the
states the steps started from: the observations) the episode's first state, its reset state or the state before the
window, is tested too; without them a goal that already held there goes undetected. Drop the relabels with `valid`
false.

The Python 3.14t CI lane installs `ci/rl-requirements.txt` before building, verifies that the framework imports and
XLA FFI support are present, and runs the ordinary suite with those adapters enabled. The pinned file records the
CPU framework bundle used for validation; those packages remain optional runtime dependencies for users.

## Episode records

Every step of `CpuEnvPool`, the torch `BatchedEnv` and the JAX `Env` (in `info`) reports the episode that it was taken
in, up to and including the step and before an autoreset, as the name `final_` says:

| field | dtype, shape | meaning |
|---|---|---|
| `outcome` | uint8 `[N]` | how the step ended the episode (`rl.Outcome`): 0 `ONGOING`, 1 `GOAL`, 2 `DEAD_END`, 3 `STEP_LIMIT` |
| `final_task_ids` | int32 `[N]` | the episode's instance (`task_ids` holds the next episode's after an autoreset) |
| `final_steps` | int32 `[N]` | its steps |
| `final_return` | float32 `[N]` | the sum of its rewards |

The fields are written in every row, whatever the argument `final=` of a step is (it decides about `final_states`);
where the episode goes on they hold its running values. `outcome` is nonzero in exactly one step of an episode, the one
that ends it. With autoreset, `outcome != 0` is `terminated | truncated`. Without it, `terminated` and `truncated`
repeat in the steps after the end, `outcome` does not, and the return keeps the value that it had at the end. A dead end
that does not terminate (`dead_end_terminal=False`) runs into the step limit and counts as `STEP_LIMIT`. An episode that
starts in a goal, or in a terminal dead end, ends with its first step: no steps, return 0.

The running values are columns beside `steps`: `episode_return` float32 `[N]`, and `episode_over` bool `[N]`, which says
that an earlier step ended the episode and the environment was not reset since (with autoreset it stays false). They are
tensors of `BatchedEnv`, leaves of JAX's `EnvState`, and `episode_return` is in the pool's batches. A program that
starts an episode by writing `states` itself sets `steps`, `episode_return` and `episode_over` to 0 in those rows, too,
before `refresh()`.

`max_steps` is one limit for all instances or one per instance (a sequence or an array of `num_instances` ints), in every
environment: an episode is truncated after the limit of its own instance. The property `max_steps` returns the int, an
int32 array or None, and `track_visited=True` sizes its tables by the largest limit.

```python
walls = Path("tests/data/pddl/linking")
problems = rl.TaskTable.from_pddl(walls / "domain.pddl", [walls / f"p0{i}.pddl" for i in (1, 2, 3)])
pool = rl.CpuEnvPool(problems, num_envs=32, seed=0, max_steps=[6, 8, 10], step_reward=-1)
pool.reset()
longest = np.zeros(len(problems), np.int32)
for _ in range(100):
    step = pool.step()
    ended = step.outcome != rl.Outcome.ONGOING
    np.maximum.at(longest, step.final_task_ids[ended], step.final_steps[ended])
assert (longest <= pool.max_steps).all()
```

The Gymnasium environments have `episode_return` beside `steps` in their infos, and `final_info` holds the `task_id`,
`is_goal`, `steps` and `episode_return` of the ended episode. In the TensorDicts of `PlanningEnv` the keys `outcome`,
`steps`, `episode_return` and `task_id` of `td["next"]` describe the step's episode, because TorchRL resets in a step of
its own; the rows that a reset starts have outcome, steps and return 0.

### Action costs

With `costs=True` every environment also reports what the steps cost under the objective of their instance, the costs
that the searches count:

| field | dtype, shape | meaning |
|---|---|---|
| `cost` | float32 `[N]` | the cost of the step |
| `final_cost` | float32 `[N]` | the sum of the episode's costs, up to and including the step and before an autoreset |

The running sum is the column `episode_cost`, which starts, ends and keeps its value like `episode_return`. Without
`costs` the fields of `CpuEnvPool` and `BatchedEnv` are None, and JAX's `info` does not have them. The infos of the
Gymnasium environments have `cost` and `episode_cost` (`final_info` the `episode_cost` of the ended episode), the
TensorDicts of `PlanningEnv` the same keys.

- An action costs the sum of its `increase` effects on `total-cost`, those of its conditional effects that fire
  included. In a task without action costs every action costs 1.
- Under a metric over the state's numeric fluents a step costs the change of the metric's value, which may be negative.
- A step that does not move costs 0: an action outside the applicable ones, or a goal or terminal dead end.
- The costs are computed in float64 and reported as float32. A cost without a value (a metric that divides by a fluent
  that is 0) is NaN, and so are the sums from there on.
- The reward does not include the cost. A training loop computes `reward - w * cost` with any weight `w`.

The constructor raises ValueError, which names the metric or the action, where a step has no cost of its own: a metric
that is maximized or that combines `total-cost` with other terms, a negative constant cost, and an action that changes
`total-cost` by something else than an increase.

```python
domain = Path("tests/data/pddl/counters")
counters = rl.TaskTable.from_pddl(domain / "domain.pddl", [domain / "p01.pddl", domain / "p02.pddl"])
pool = rl.CpuEnvPool(counters, num_envs=8, seed=0, max_steps=20, costs=True)
running = pool.reset().episode_cost.copy()
for _ in range(50):
    step = pool.step()
    running += step.cost
    assert np.array_equal(step.final_cost, running)
    running[step.outcome != rl.Outcome.ONGOING] = 0
    assert np.array_equal(step.episode_cost, running)
```

On a CUDA device `costs=True` keeps an environment on the path that it takes without costs: the costs of the fast path
and of label steps are functions of the instance and the action, which the step evaluates on the device, so it waits
for nothing and can be captured. Costs that depend on the state come from conditional effects and numeric fluents. The
fast path of a numeric table computes them on the device as well; classical tables with such costs take the general
path, where the host evaluates them.

### Costs of expanded actions

`rl.expand(..., costs=True)` gives every successor the cost of its action, the step cost of the environments:
`Expansion.cost` float32 `[M]` and, with `k=`, `padded.cost` `[N, K]` (zeros in the padding). It takes NumPy arrays,
torch tensors and JAX arrays, on the CPU and on CUDA, and raises ValueError for an objective without step costs. Without
`costs=True` there is no `cost`. After an overflow of an expansion with `drop_noops=True`, whose rows are unspecified,
every entry of `cost` is NaN. On the CPU the members of `pool=` or `threads=` share the costs as they share the
expansion.

`rl.action_costs(table, states, schema, binding, task_ids, parent=...)` gives the costs of actions that you have already:

- with `parent` `[M]`, the flat arrays of an expansion: action `i` starts in state `parent[i]`;
- without it, `schema` `[N]` or `[N, K]` and `binding` `[N, L]` or `[N, K, L]`, the first axis that of the states: the
  padded view, or the action that a policy chose in every state.

```python
expansion = rl.expand(counters, rl.initial_states(counters, np.array([0, 1])), np.array([0, 1]), costs=True, k=8)
padded = expansion.padded
again = rl.action_costs(counters, rl.initial_states(counters, np.array([0, 1])), padded.schema, padded.binding,
                        np.array([0, 1]))
assert np.array_equal(again, padded.cost)
print(expansion.cost)  # an inc costs the counter's step, a dec 1
```

A schema or a parent of -1, which pads expansions, costs 0. `action_costs` also runs inside compiled functions: it
traces under `torch.compile` and `jax.jit`, maps under `vmap` and captures into CUDA graphs, where `rl.expand`, which
reads the number of successors, cannot. Take the labels of `mymyr.rl.torch.expand_flat`, `rj.expand_flat` or
`rj.expand`, which have their own capacity:

```python needs-jax
from mymyr.rl import jax as rj


@jax.jit
def expansion_costs(states, ids):
    flat = rj.expand_flat(counters, states, ids, capacity=64)
    return rl.action_costs(counters, states, flat.schema, flat.binding, ids, parent=flat.parent)


ids = jnp.arange(2, dtype=jnp.int32)
print(expansion_costs(rl.initial_states(counters, ids), ids)[:8])
```

On a CUDA device the costs that do not depend on the state are one kernel, which waits for nothing; the first use of a
table there uploads its costs. Costs that depend on the state (conditional effects on `total-cost`, costs over numeric
fluents, a metric over them) are evaluated on the host: the call waits for the device, and a CUDA graph capture
refuses it.

The actions are taken to be applicable in their states, as those of an expansion are. `action_costs` raises for no
other action, on any backend: where the cost of its schema does not depend on the state it gives the cost of the
binding, and where it does, NaN. Ask [`rl.is_applicable`](#action-masks-without-an-expansion) which actions of a
policy are applicable.

### Statistics per instance

`EpisodeStats(num_instances)` sums up the finished episodes of every instance by their outcome: how many they were, and
their steps, returns and costs. `mymyr.rl.EpisodeStats` keeps NumPy arrays, `mymyr.rl.torch.EpisodeStats` tensors on
the `device` of the environments, and `mymyr.rl.jax.EpisodeStats` is a pytree whose `update` returns the new statistics,
for the carry of a `lax.scan`.

```python
stats = rl.EpisodeStats(pool.num_instances)
for _ in range(200):
    stats.update(pool.step())
episodes, steps, returns, costs = stats.totals()  # each [num_instances, 3]: goal, dead end, step limit
solved = episodes[:, rl.Outcome.GOAL - 1]
print(solved / episodes.sum(1))                   # the success rate per instance
print(returns.sum(1) / episodes.sum(1))           # the mean return per instance
assert (steps[:, rl.Outcome.STEP_LIMIT - 1] == episodes[:, rl.Outcome.STEP_LIMIT - 1] * pool.max_steps).all()
```

`update` takes the result of a step (`PoolBatch`, `StepResult`, JAX's `info`), all steps of a rollout at once
(`Rollout`, eager or replayed, or the stacked `info` of a `scan`), or a mapping of the columns `outcome`,
`final_task_ids`, `final_steps`, `final_return` and `final_cost` (which may be missing). In the TensorDicts of
`PlanningEnv` and of TorchRL's collectors these are `outcome`, `task_id`, `steps`, `episode_return` and `episode_cost`
of `td["next"]`: `stats.update({"outcome": td["next", "outcome"], "final_task_ids": td["next", "task_id"], ...})`.

- `table` holds the sums in int64, `[num_instances, 3, 4]`: instance, outcome (`Outcome - 1`), and the episodes, steps,
  return and cost. Returns and costs count in units of 2^-20, each rounded to the nearest, at most 2^31 in magnitude and
  NaN as 0. Integer sums do not depend on the order, so every backend and every way to update give the same table.
  (JAX has it as pairs of uint32, low word first, because it has no int64 by default; `totals()` then gives int32,
  at most 2^31 - 1, and float32.)
- Tables of several processes add up, `torch.distributed.all_reduce` included: reduce a clone of `stats.table`, since a
  table that is reduced in place and goes on being updated counts the episodes twice at the next exchange
  ([Several GPUs](#several-gpus)). The statistics of the last
  iterations are the difference to a copy that was made before them: `stats.table - before`.
- On a CUDA device nothing waits, and an update may be part of a captured graph or of a compiled function. An update is
  a few dozen array operations, whatever the number of rows: one eager update for all steps of a rollout costs much less
  than one for each of its steps.
- An episode of an instance outside the table (an `EpisodeStats` with the wrong number of instances) raises ValueError in
  NumPy and in eager calls of torch on the CPU. Elsewhere it is not counted and sets bit 0 of `status`, until `reset()`.

## Saving, restoring and branching

`snapshot()` copies the state of environments and `restore(snapshot)` continues from it: the rows, instances, step and
draw counters, goal masks, visited tables, episode sums and the input providers' arrays. The steps that follow are those
that followed the snapshot, bit for bit. `mymyr.rl.torch.BatchedEnv` keeps an `EnvSnapshot` of tensors on its device and
`CpuEnvPool` one of NumPy arrays; both have the columns by name.

`index` says which row of the snapshot each environment continues from, so a snapshot of N environments starts K
continuations of each of them in an environment with N * K rows, and `mask` which environments take part:

```python needs-torch
import mymyr
import torch
from mymyr import rl
from mymyr.rl.torch import BatchedEnv

N, K = 8, 4
problems = rl.TaskTable.from_pddl("tests/data/pddl/gripper/domain.pddl", ["tests/data/pddl/gripper/p01.pddl"])
env = BatchedEnv(problems, N, seed=0, max_steps=50)
wide = BatchedEnv(problems, N * K, seed=0, max_steps=50)  # the same options, any number of environments
for _ in range(5):
    env.step()
saved = env.snapshot()
wide.restore(saved, index=torch.arange(N).repeat_interleave(K))
ahead = wide.rollout(10)
best = ahead.reward.sum(0).reshape(N, K).argmax(1)            # the best of the K continuations of each environment
env.restore(wide.snapshot(), index=torch.arange(N) * K + best)  # goes on from its end
env.restore(saved, mask=env.at_goal)                          # the solved ones go back
```

- **Random numbers.** An environment keeps its seed and its id, so rows that continue from one source draw different
  random actions and instances. The draw counters are part of the state: a rollout from the same snapshot is the same
  again. With `restore(snapshot, rng=False)` the environments keep their own counters, and repeated rollouts from one
  snapshot differ.
- **What a snapshot fits.** Environments over the same tasks with the same options that decide about the state: goals,
  visited tables, autoreset, costs, input providers, and on a device the same path. The `ValueError` names the first
  difference. Rewards, `max_steps` and the dead-end options may differ.
- **Where an index is outside the snapshot**, the host raises `ValueError` and changes nothing. On a CUDA device that
  environment stays as it is and `check_errors()` reports it.
- **On a CUDA device** `snapshot` and `restore` wait for nothing with tensors on the device. Both may be part of a
  captured graph, where `snapshot(out)` writes into the tensors of an earlier snapshot, and of a compiled function. A
  policy of [`capture`](#rollouts-with-a-policy) that looks ahead in a second environment begins with its `restore`,
  because only its own environment is put back after the capture.
- **States written by hand** need `refresh()` before a snapshot, which copies the successor counts and the cache as they
  are.
- `CpuEnvPool.restore(snapshot, env_ids, index=...)` selects environments by their ids, as its other calls do, and
  returns their observations. The environments must be idle. The providers of a pool are an object of their own,
  `rl.HostInputs`, with the same two methods.

To save a run, `state_dict()` gives a dict of tensors (of a pool: NumPy arrays) and plain values that `torch.save` and
`torch.load(..., weights_only=True)` take. `load_state_dict(state)` continues it in environments over the same tasks, in
another process, on another device or another path: the parts that follow from the others (successor counts, goal flags,
the device's cache) are left out and computed again.

```python needs-torch
from io import BytesIO

file = BytesIO()
torch.save(env.state_dict(), file)
file.seek(0)
resumed = BatchedEnv(problems, N, seed=123, max_steps=50)
resumed.load_state_dict(torch.load(file, weights_only=True))
assert torch.equal(resumed.rollout(20).reward, env.rollout(20).reward)
```

The state of the JAX environment is a pytree of arrays that nothing changes, so keeping an old `EnvState` is a snapshot.
`env.restore(state, source, index=..., mask=...)` gives `state` with environments that continue from the rows of
`source`, under `jit`, `vmap` and `scan`. Indexing the arrays of a state alone does not do that: branches of one row
would share its `env_ids` and with them all random actions, and an index outside the rows would be clamped in silence.

```python needs-jax
import jax
import jax.numpy as jnp
from mymyr.rl.jax import Env

branching = Env(problems, device="cpu", max_steps=50)
state, _ = branching.reset(0, 8)
wide_state, _ = branching.reset(0, 8 * 4)
wide_state = branching.restore(wide_state, state, index=jnp.repeat(jnp.arange(8), 4))
wide_state, ahead = jax.jit(lambda s: branching.rollout(0, s, 10))(wide_state)
saved = branching.state_dict(wide_state)  # arrays and a dict of plain values, for any checkpoint library
assert jnp.array_equal(branching.load_state_dict(saved).states, wide_state.states)
```

- The seed and the instance weights are in a state dict (not in a snapshot); `first_env`, the options of the constructor
  and the arrays of external inputs are not. Build the environments with the ones you want, and as many of them.
- A pool and a `BatchedEnv` load each other's state dicts. JAX's hold the words as pairs of uint32 and the environments'
  ids and keys, not the seed and the weights, which are arguments of its calls.
- `PlanningEnv` saves as the `torch.nn.Module` that it is, also as a part of another module. TorchRL's `TransformedEnv`
  saves its transforms only: save `env.base_env.state_dict()` beside them. `env.observe()` returns the TensorDict of the
  present states, with which a rollout goes on after loading or after a `restore` of `env.batched`:
  `env.rollout(steps, auto_reset=False, tensordict=env.observe())`.
- The [Gymnasium environments](#gymnasium) have `state_dict()` and `load_state_dict(state)`, which returns the current
  observations and infos. The state holds what the next calls depend on: the seeds, the fixed and the next instances and
  the pending resets of the autoreset mode `"next_step"`.

## Stepping along a path

A policy that looks ahead chooses a state several actions away. `step_path(schema, binding, index, length)` plays the
actions up to it in every environment of a `mymyr.rl.torch.BatchedEnv`, a `CpuEnvPool` or a `mymyr.rl.jax.Env`:
environment `i` takes `min(length[i], T)` steps with the actions `[i, 0]`, `[i, 1]`, ..., each a step as `step` makes
it, with its counters, costs, visited table and input providers.

- **The actions** are successor indices `index` `[N, T]`, numbered as for `step`, or, with `actions="label"`, the labels
  `schema` `[N, T]` and `binding` `[N, T, L]`. The arrays that the environment does not read may be `None`.
- **Where a path ends.** An environment stops after the step that ends its episode, in which it autoresets, or that got
  an inapplicable action (`invalid`); the rest of its path is not played. A length of 0 or less makes no step.
- **An environment whose path is over keeps its whole state**: rows, counters, costs, visited table, random draws and
  recorded histories.

The result is an `rl.PathStep` with a row per environment:

| Field | Value |
| --- | --- |
| `reward` | the sum of `gamma**k` times the reward of step `k` = 0, 1, ... (`gamma=1.0` by default) |
| `steps` | the steps made, int32: a value of the state reached counts `gamma**steps` times |
| `terminated`, `truncated`, `goal`, `invalid` | those of the last step made; `False` without a step |
| `final_states` | with `final=True`, the state reached, before any autoreset (else `None`) |
| `cost` | with `costs=True`, the sum of the steps' costs (not discounted) |
| `outcome`, `final_task_ids`, `final_steps`, `final_return`, `final_cost` | the [episode record](#episode-records) of the last step made |

An episode ends at most once along a path, so `EpisodeStats.update(path)` counts it. The observation after the paths is
`env.observation()` (JAX: `env.observation(state)`).

A loop that looks ahead, chooses a path per environment and steps along it. The lookahead here walks down the successor
with the fewest unsatisfied goals and chooses the first state on the walk with the lowest count, even one that is no
better than the present state:

```python needs-torch
import torch
from mymyr import rl
from mymyr.rl.torch import BatchedEnv


def lookahead(env, depth):
    """Per environment the path of a greedy walk up to its best state: (index [N, depth], length [N])."""
    states, task_ids, N = env.states, env.task_ids, env.num_envs
    best = torch.full((N,), 2**30, dtype=torch.int32, device=env.device)  # the lowest count on the walk
    index = torch.full((N, depth), -1, dtype=torch.int64, device=env.device)
    length = torch.ones(N, dtype=torch.int64, device=env.device)
    for d in range(depth):
        expansion = rl.expand(env.table, states, task_ids)
        count = rl.num_unsatisfied_goals(env.table, expansion.succ, task_ids[expansion.parent.long()])
        choice = rl.segment_argmax(-count.float(), expansion.offsets)  # -1 without successors
        index[:, d] = choice
        value = rl.segment_take(count, expansion.offsets, choice, fill=2**30)
        length = torch.where(value < best, d + 1, length)
        best = torch.minimum(best, value)
        succ = rl.segment_take(expansion.succ, expansion.offsets, choice)
        states = torch.where(choice[:, None] >= 0, succ, states)
    return index, length


grippers = rl.TaskTable.from_pddl("tests/data/pddl/gripper/domain.pddl", ["tests/data/pddl/gripper/p01.pddl"])
ahead = BatchedEnv(grippers, 8, seed=0, max_steps=50)
stats = rl.torch.EpisodeStats(ahead.num_instances, device=ahead.device)
for _ in range(20):
    index, length = lookahead(ahead, 4)
    path = ahead.step_path(None, None, index, length, gamma=0.99)
    discount = 0.99 ** path.steps.float()  # the factor of a value of the states reached now
    stats.update(path)
print(stats.totals().episodes)
```

- **Cost.** `BatchedEnv` and the JAX `Env` make `T` steps of all environments and copy their state before each, whatever
  the lengths, so the call costs as much as `T` steps and `T` snapshots (on the CPU a `BatchedEnv` stops once no path
  goes on). Arrays of a larger `T` than needed cost time.
- **Devices and traces.** It waits for nothing that a step does not wait for. On a device's fast path it captures into a
  CUDA graph, also together with the lookahead and the encoding, and it traces under `torch.compile`. `gamma` is a
  Python or NumPy number: a tensor, which would have to be read from its device, raises TypeError.
- **JAX** returns `(state, path)` and runs under `jit`, `vmap` and `lax.scan`.
- **`CpuEnvPool`** steps only the environments whose paths go on; `env_ids` selects environments, and `path.batch` is a
  `PoolBatch` of their observations after the paths, as `reset` returns them. The providers of a pool are an object of
  their own: `inputs=` takes the pool's `rl.HostInputs`, which then follows every step.

```python needs-jax
import jax
import jax.numpy as jnp
from mymyr.rl.jax import Env

planning = Env(grippers, device="cpu", max_steps=50)
state, _ = planning.reset(0, 8)
index, length = jnp.zeros((8, 3), jnp.int32), jnp.full(8, 2)
state, path = jax.jit(lambda s: planning.step_path(s, None, None, index, length, gamma=0.99))(state)
assert path.steps.tolist() == [2] * 8
```

```python
import numpy as np
import mymyr
from mymyr import rl

grippers = rl.TaskTable.from_pddl("tests/data/pddl/gripper/domain.pddl", ["tests/data/pddl/gripper/p01.pddl"])
pool = rl.CpuEnvPool(grippers, num_envs=8, seed=0, max_steps=50)
path = pool.step_path(None, None, np.zeros((8, 3), np.int64), np.full(8, 2))
print(path.reward, path.steps, path.batch.states.shape)
```

## Revisit avoidance

`CpuEnvPool(..., track_visited=H)` and torch `BatchedEnv(..., track_visited=H)`, on the CPU or a CUDA device, keep one
fixed-capacity hash table per environment. `H` is a power of two from 2 to 2²⁰. With `track_visited=True`, set
`max_steps`: the capacity is the next power of two at least `2 * (max_steps + 1)` (of the largest limit, where every
instance has its own), up to 2²⁰. Tracking is disabled by default. Disabled tracking reports all-false `revisited`
flags, including the `[K, N]` tensor in captured torch rollouts. `PlanningEnv(..., track_visited=H)` adds the key
`revisited` to its TensorDicts, false in the rows that a reset starts; its tables are those of `env.batched`.

Reset inserts the initial state. Each step reports `revisited`, whether the reached state was present before that
step, then inserts it. This includes invalid actions that stay in place. Absorbing rows without autoreset report
false and insert nothing. An autoreset first records the reached state's membership, then clears its table and inserts
the new initial state. Tables are independent across environment rows, including rows from different domains.

The keys are the state content hashes, numeric words included: the successor hashes `succ_hash` of `rl.expand(...,
hashes=True)`, equal to `mymyr.hash_rows(rows, numeric_words=k)` with the rows' numeric width `k` (`hash_rows` without
`numeric_words` keys classical rows only). Equal 64-bit hashes count as one entry; zero shares the reserved key
`0x9E3779B97F4A7C15`. An insertion above ¾ occupancy is skipped, saturates the row's count to `H`, and sets bit 0 of the
sticky overflow status. Stored entries remain searchable: overflow can miss a revisit but cannot invent one, apart from
hash collisions. A full table also costs more per step: the probe sequence of every new state runs through a table
at ¾ occupancy, so a capacity of at least twice the episode length (`track_visited=True`) is also the fast choice. On a
CUDA device with autoreset, tables of 8192 words or more restart in a kernel of their own, which adds about 1 µs to
every step, also to steps in which no episode ends. The torch tensors `env.visited` (int64 `[N, H]`), `env.visited_count` (int32 `[N]`) and
`env.visited_status` (int32 `[N]`) expose the live storage on the environments' device; treat the table and counts as
read-only. A CUDA environment keeps them with one thread per environment, so they hold the same words as the CPU's
after the same calls, on every device path (the fast path, the general path and label steps). Reset, step,
autoreset and `clear_visited` update them on torch's current stream without a host synchronization; overflow sets the
status on the device. On the fast path they are captured with the steps (`capture`, `torch.cuda.graph`,
`torch.compile`). The pool's `pool.visited_status` is a copy of its environments' statuses (int32 `[N]`), which may be
taken while steps run. Resets and clears leave status set; torch callers can acknowledge it with
`env.visited_status.zero_()`.

`refresh()` keeps visit history. After writing state rows directly, use `env.clear_visited(mask=None)` to clear all
or selected rows and insert their current states. The pool's `clear_visited(env_ids=None)` accepts selected idle
environments, like `reset`. Table storage uses `8 * N * H` bytes plus counts and status (8 MiB for N = H = 1024).

`rl.visited_mask(table, count, succ_hash, parent, rows=None)` returns a boolean per successor. `parent` is int32;
`-1` denotes padding. With a subset expansion, `rows` maps its parent ids to environment rows (mapped `-1` is also
padding). NumPy and torch inputs are supported, CPU or CUDA tensors, including `mymyr::visited_mask` under
`torch.compile`. CUDA tensors run one thread per successor on torch's current stream without a host synchronization,
so the call is captured with a rollout; a parent or mapped row outside the table, which raises `ValueError` on the
host, reads as not visited there.

For a soft policy, suppress visited successors' scores. The example takes the successor hashes of the expansion:

```python needs-torch
import torch
from mymyr.rl.torch import BatchedEnv

visit_task = mymyr.Task.from_text("tests/data/tasks/gripper__prob05.txt")
visit_env = BatchedEnv(visit_task, 4, max_steps=20, track_visited=True, autoreset=False)
visit_exp = rl.expand(visit_task, visit_env.states, framework="torch", hashes=True)
action_visited = rl.visited_mask(visit_env.visited, visit_env.visited_count, visit_exp.succ_hash, visit_exp.parent)
q = torch.zeros(len(action_visited))
soft_scores = q.masked_fill(action_visited, -1e6)
assert soft_scores.shape == action_visited.shape
```

For hard avoidance, take the highest-ranked unvisited action in each parent's canonical successor order. A row with
none is trapped; the caller decides how to end that rollout:

```python needs-torch
chosen = torch.full((4,), -1, dtype=torch.int64)
trapped = torch.zeros(4, dtype=torch.bool)
for i in range(4):
    lo, hi = int(visit_exp.offsets[i]), int(visit_exp.offsets[i + 1])
    available = (~action_visited[lo:hi]).nonzero().flatten()
    trapped[i] = len(available) == 0
    if not trapped[i]:
        chosen[i] = available[q[lo:hi][available].argmax()]
assert torch.all((chosen >= 0) | trapped)
```

Encoded observations carry the mask for the policy's action targets. With `obs_actions=True` and an encoder whose
`targets` name some, `Observation.action_visited` and `StepResult.action_visited` (bool `[targets]`,
aligned with the batch's `target_entity`; over a suite of several domains a tuple, one mask per domain batch) say for
each target whether it is an action entity whose successor (its `actions.succ_hash`) is in the environment's table.
Targets that are not action entities, the unused tail of a capacity batch and the targets of an overflowed
observation are false. The tables are those after the step and its autoreset: the next observation's, in which a
no-op successor is visited. One kernel per domain batch computes the mask on the environments' device (a thread per
target, `mymyr::target_visited` under `torch.compile`), so it is part of captured and compiled steps; a `Rollout`
holds one mask per step in `action_visited`.

```python needs-torch
from mymyr import encoding

visit_encoder = encoding.FlatRelationEncoder(rl.TaskTable([visit_task]), targets=("action", "goal"))
seen_env = BatchedEnv(visit_task, 4, max_steps=20, track_visited=True, observation=visit_encoder, obs_actions=True)
seen_step = seen_env.step()
targets = torch.as_tensor(seen_step.obs.as_dict("torch")["target_entity"])
assert seen_step.action_visited.shape == targets.shape
target_scores = torch.zeros(targets.shape).masked_fill(seen_step.action_visited, -1e6)
seen_env.close()
```

Cycle detection can use the reached-state flag directly, without expanding successors. Compute any successor masks
for the next policy observation after the step: its table already includes the reached state, or its new initial
state following autoreset.

```python needs-torch
visit_result = visit_env.step()  # random policy
cycle = visit_result.revisited & ~visit_result.goal
assert cycle.shape == (4,)
visit_env.clear_visited()
assert torch.all(visit_env.visited_count == 1)
visit_env.close()
```

On a CUDA device the same environment captures its steps with the tables; replays continue from the tables' current
contents:

```python skip-if-no-cuda
cuda_visits = BatchedEnv(visit_task, 4, device="cuda", max_steps=20, track_visited=True, autoreset=False)
cuda_rollout = cuda_visits.capture(3)
cuda_out = cuda_rollout.replay()
assert cuda_out.revisited.shape == (3, 4)
cuda_hashes = rl.expand(visit_task, cuda_visits.states, framework="torch", hashes=True,
                        stream=torch.cuda.current_stream())
cuda_seen = rl.visited_mask(cuda_visits.visited, cuda_visits.visited_count, cuda_hashes.succ_hash, cuda_hashes.parent)
assert cuda_seen.device == cuda_visits.visited.device
cuda_visits.clear_visited()
assert torch.all(cuda_visits.visited_count == 1)
cuda_visits.close()
```

## Lifted hindsight relabelling

Lifted hindsight relabelling uses parts of an instance's goal, with the objects replaced by variables, as goals for
the states a trajectory reaches. `rl.lifted_goal_templates(source)` makes these goal templates for every instance of a
Task, TaskTable or TaskSuite. An instance's templates come from its goal literals, `task.goal_condition.literals`
(both polarities and all predicate kinds; numeric constraints are skipped):

1. Two literals are joined when their atoms share an object. The components of this graph are ordered by their
   smallest literal index.
2. Each component lists its first `max_subsets_per_size` connected subsets of each size up to `max_size`, in
   lexicographic order of their literal indices.
3. For c = 1 up to `max_size` components, up to `max_component_samples` uniform draws of c components are taken, and
   each draw contributes the first `max_products` combinations of one subset per drawn component. The draws use a
   counter-based random generator keyed by `seed` and the instance's index in the source.
4. Subgoals with more than `max_size` literals are dropped. The first `max_subgoals_per_size` of each size are kept,
   largest first.
5. Each subgoal is lifted. Every object, constants included, becomes a variable `?x<i>`, numbered by first appearance.

With `distinct=True` (the default) distinct variables must bind distinct objects, and the condition carries one
disequality per pair of variables. `distinct=False` lets variables share an object, and `distinct="equality"` behaves
like `True` when the domain declares `:equality` and like `False` otherwise. The templates of an instance depend only
on its task, its index in the source and the options, not on the other instances.

```python
from pathlib import Path
import pickle

import mymyr
from mymyr import rl

data = Path("tests/data/pddl/gripper")
task = mymyr.Task.from_pddl(data / "domain.pddl", data / "p02.pddl")
templates = rl.lifted_goal_templates(task, seed=0)
for literals, condition in zip(templates.goal_literals(0), templates.conditions(0)):
    print(literals, condition)
# (0, 1) (?x0 ?x1 ?x2) (and (at ?x0 ?x1) (at ?x2 ?x1) (!= ?x0 ?x1) (!= ?x0 ?x2) (!= ?x1 ?x2))
# (0,) (?x0 ?x1) (and (at ?x0 ?x1) (!= ?x0 ?x1))
# (1,) (?x0 ?x1) (and (at ?x0 ?x1) (!= ?x0 ?x1))

largest = templates.conditions(0)[0]
assert largest.binding_order(task) == (0, 1, 2)
binding = next(iter(task.bindings(largest, task.initial_state, limit=1)))
assert [obj.name for obj in binding] == ["ball1", "rooma", "ball2"]
assert str(rl.lifted_goal_templates(task, distinct=False).conditions(0)[0]) == "(?x0 ?x1 ?x2) (and (at ?x0 ?x1) (at ?x2 ?x1))"

arrays = templates.arrays()
assert arrays["instance_offsets"].tolist() == [0, 3]
assert arrays["template_size"].tolist() == [2, 1, 1]
assert arrays["order"].tolist() == [[0, 1, 2], [0, 1, -1], [0, 1, -1]]
assert arrays["terms"].tolist() == [[0, 1], [2, 1], [0, 1], [0, 1]]

fixed = rl.GoalTemplates.from_conditions(task, [[largest]])
assert fixed.options is None and fixed.goal_literals(0) == [()]
restored = pickle.loads(pickle.dumps(templates))
assert [str(c) for c in restored.conditions(0)] == [str(c) for c in templates.conditions(0)]
```

`templates.conditions(i)` returns instance i's templates as `ConjunctiveCondition`s, and `templates.goal_literals(i)`
returns the goal literal indices each template came from. `condition.binding_order(task)` lists the free variables in
the order `task.bindings` binds them: the bindings come in lexicographic order over those variables by object index,
so a state's first binding is the smallest in that order. `templates.arrays(framework=None)` is the packed form, with
the templates of instance i at `[instance_offsets[i], instance_offsets[i + 1])`. Each template has a `template_size`,
`num_vars`, `distinct` flag, `literal_offsets` and an `order` row (its binding order, padded with -1). Each literal has
a `predicate` (the domain table's predicate id), `polarity`, `kind` (0 static, 1 fluent, 2 derived), `arity`, a `terms`
row (variable indices, padded with -2**31) and `goal_literal`. The arrays also hold a literal index: instance object
counts and tuple offsets in `literal_inst`, predicate ranges in `literal_ranges`, and sorted fluent, derived and
static tuples in `literal_slots`, `literal_derived` and `literal_static`. This index covers instance-owned derived
predicates as well as domain predicates, contributes to `nbytes`, and is part of the same device upload.

`GoalTemplates.from_conditions(source, conditions)` packs your own templates, one list per instance in match order.
Each condition needs literals, untyped variables and no numeric constraints. It carries either no equalities or one
disequality per pair of variables, as `GroundCondition.lift(True)` makes them. Terms may be objects. Templates pickle
with their source, options and arrays; nothing is generated again. Like tables, templates refuse tasks with lazy
atom slots (load with `atoms="auto"`, `"reachable"` or `"dense"`).

`rl.match_first(rows, task_ids, templates, first=False, derived=None, status=None, capacity=None, pool=None,
max_steps=100_000_000)` matches each row against its instance's templates. Static literals use the instance's facts, fluent literals the row's bits, derived
literals the supplied derived words, and negative literals absence. Supply contiguous NumPy arrays or torch tensors;
rows are `[N, RW]` words, task ids are int32 `[N]` (or `None` for a single instance). Derived words `[N, DW]` are
required whenever any template has a derived literal. The first binding is exactly
`task.bindings(condition, state, limit=1)`: compiler binding order, objects ascending. Distinctness belongs to the
templates and is selected when building them.

The result has `found` bool `[N, C]`, `binding` int32 `[N, C, V]`, `template` int32 `[N, C]`, `count` int32 `[N]` and
`status` int64 scalar. `V = templates.max_vars`, `C = templates.capacity` (the most templates of any instance), or the
explicit capacity. Slot j is instance-local template j, while `template` stores its global packed id. Failed matches
and padding have `found=False`, template id -1 and binding -1. Binding entries are indexed by variable id and padded
with -1. `first=True` stops at the first matched template, removing the C axis: `[N]`, `[N,V]`, `[N]`.

```python
import numpy as np
import mymyr
from mymyr import rl

match_task = mymyr.Task.from_text("tests/data/tasks/gripper__prob05.txt")
match_templates = rl.lifted_goal_templates(match_task)
match_rows = np.asarray(match_task.encode([match_task.initial_state]))
matched = rl.match_first(match_rows, None, match_templates, first=True)
assert matched.found.tolist() == [True] and matched.count.tolist() == [1]
condition = match_templates.conditions(0)[int(matched.template[0])]
expected = next(iter(match_task.bindings(condition, match_task.initial_state, limit=1)))
assert matched.binding[0, :condition.arity].tolist() == [o.index for o in expected]
assert int(matched.status) == 0
bounded = rl.match_first(match_rows, None, match_templates, max_steps=0)
assert not bounded.found.any() and int(bounded.status) & 8
```

Counts include successful matches beyond capacity. Status is cleared each call: bit 0 (value 1) reports truncated
matches, bit 1 (value 2) a template exceeding the device limit of 64 variables, bit 2 (value 4) an invalid instance
id and bit 3 (value 8) an exhausted search budget. Invalid rows have no matches. A supplied `status` scalar is reused
and returned. Host calls can reuse an `rl.ThreadPool` with `pool=` to partition rows across workers. The
destination-passing C++ form
`rl::match_first(MatchTemplates, MatchBatch, ThreadPool*)` also accepts caller-owned output buffers and a thread pool;
`GoalTemplates::view(block)` resolves the packed pointers on either host or device memory.

Matching is a backtracking search whose work is exponential in the number of variables in the worst case. With distinct
variables, two counting tests prune it. A pigeonhole test: there must be at least as many objects as variables, and the
variables whose candidates lie inside the projection of a positive literal on one argument (filtered by its constant and
bound arguments; a unary predicate projects a type) must fit into that projection. A supporter test: a variable that s
literals of one predicate share with s distinct unbound variables, such as a location in `(at ?p1 ?l) (at ?p2 ?l)`,
needs a value with s distinct supporting objects, and the variables that need at least s must fit into the values that
have that many. The tests run at the start once the first variable has candidates and, after the search has met a
failure, at every partial binding with more than two unbound variables. They only reject partial bindings that have no
completion, so the first binding stays that of the binding order. Satisfiable templates can still need exponential work.
`max_steps` bounds it for each row and template, on the host and the device alike: a step is a binding trial or a scan
of a 32-object candidate tile over the template's literals and their tuples, the tests' scans included (`None`: no
bound; otherwise an integer in `[0, 2**63)`). A scan of a predicate with more than 256 tuples reads only those that
agree with the literal's leading constant and bound arguments. When a template of the table has more than two variables,
a tile without candidates also looks up, within its step, the next tile that every positive literal of the variable may
reach, and the search moves there: exactly for a predicate of at most 256 tuples, and otherwise from the next sorted
tuple of the literal when the variable follows its leading constant and bound arguments. The host and the device count
the same steps. The default leaves room for the templates that `lifted_goal_templates` makes for the IPC benchmarks in
`tests/data/ipc`, matched in the states of random walks. An exhausted search leaves its template unmatched and sets
status value 8; the other templates are still searched with their own budgets, so counts include only completed matches,
and with `first=True` an exhausted earlier template can precede the returned match. Retry with a larger budget when
value 8 is set. The torch custom op takes the same `max_steps=`; in C++, set `MatchBatch::max_steps` and supply the
`MatchBatch::status` scalar, which is required.

For CUDA, upload once with `templates.to("cuda:0")` or `templates.upload(torch.cuda.current_stream())`. Uploads include
the sorted literal index and reject templates above the variable limit. Warm matching on the capture stream before
capture and retain uploaded templates and graph buffers through the last replay. Outputs, counts and status remain
on the device; there is no host synchronization. `mymyr::match_first` on a registered template handle has a fake for
`torch.compile` and `torch.export`. [JAX arrays](#lifted-matching-and-relabelling-in-jax) have their own form.

```python needs-torch skip-if-no-cuda
import torch
from mymyr.rl.torch import register

uploaded_templates = match_templates.to("cuda:0")
device_match_rows = torch.tensor(match_rows.view(np.int64), device="cuda:0")
handle = register(uploaded_templates)
found, binding, template_id, count, status = torch.ops.mymyr.match_first(handle, device_match_rows, first=True)
assert found.cpu().tolist() == matched.found.tolist()
assert binding.cpu().tolist() == matched.binding.tolist()
assert status.item() == 0
```

`rl.her_relabel_lifted(states, done, task_ids, templates, *, prev_states, max_segments,
max_generated=None, step_reward=0.0, goal_reward=1.0, words=None, derived=None, prev_derived=None,
status=None, max_steps=100_000_000, pool=None)` extracts disjoint hindsight segments. `states` is a contiguous
`[T,N,RW]` window of reached states **before autoreset**; `prev_states` has the same shape and holds the states the
transitions started from. `done` bool `[T,N]` splits each environment column into episodes. Partial episodes at
window edges are processed as given. Task ids are contiguous int32 `[N]` or `[T,N]` for changing assignments at
resets; an instance stays constant within each episode. Use `None` for a single instance.

Within each episode, begin at its last transition, ground the first matching template using its canonical first
binding, and scan backwards. Stop before the first transition whose starting state already satisfies the goal or
equals a reached state visited during this scan. Row equality includes numeric words, with hashes used only to
prefilter comparisons. Emit the nonempty suffix, then continue before the excluded transition. With no match, try
the preceding endpoint. Episodes are processed in window order, environments in ascending order; segments within
an episode are generated backwards. There are no random draws.

The returned `HerLiftedBatch` has fixed padded shapes:

| Field | Shape | Meaning |
|---|---|---|
| `segment` | int32 `[T,N]` | segment slot, or -1 outside retained segments |
| `reward`, `achieved` | float32/bool `[T,N]` | `goal_reward` and True at a segment's last transition; `step_reward` and False elsewhere inside; zero/False outside |
| `seg_start`, `seg_end` | int32 `[N,S]` | inclusive window indices |
| `seg_valid`, `seg_template` | bool/int32 `[N,S]` | live segment and global packed template id |
| `seg_binding` | int32 `[N,S,V]` | objects indexed by variable id, padded with -1 |
| `goal_pos`, `goal_neg` | word `[N,S,W]` | grounded fluent goal masks |
| `goal_pos_derived`, `goal_neg_derived` | word `[N,S,DW]` | grounded derived masks, zero width without derived inputs |
| `count` | int32 `[N]` | retained segments |
| `status` | int64 scalar | flags cleared at the start of each call |

`S=max_segments` is the capacity per environment, `V=templates.max_vars`, and `W` defaults to `templates.words`, the
normalized table/suite's fluent width (at least one). State rows must include this padding even for static-only
tasks whose `Task.encode` rows have zero fluent words. An explicit `words` must cover the normalized width and fit
the row width. Supply matching `derived` and `prev_derived` windows `[T,N,DW]` whenever templates use derived
literals; `DW` follows the supplied window's width in 64-bit words, or is zero without derived inputs. Satisfied
static literals are dropped from the goals. Masks are uint64 for NumPy and int64 bit patterns for torch. Invalid
segment metadata and bindings are -1; padding masks and rewards are zero.

An environment exceeding S keeps its first S generated segments and sets status bit 0. `max_generated` caps total
generation in environment, episode, then backward scan order; it includes segments lost to capacity overflow.
Zero retains no segments. `count` counts retained segments. Status bits 1 and 2 report the device variable limit
and invalid instance ids, as in the matcher. Bit 3 reports an exhausted `max_steps` matcher budget per reached row
and template: that template is skipped, later ones may match, and the segments then describe only completed
searches. Retry with a larger budget to resolve an incomplete search. A supplied status scalar is reused.

```python
# A goal that is first achieved by a pickup, then achieved again in the next episode.
s0 = match_task.initial_state
s1 = next(s for s in match_task.successor_states(s0)
          if any(a.predicate.name == "carry" for a in s.atoms()))
carry = match_task.condition(["?ball", "?grip"], ["(carry ?ball ?grip)"])
carry_templates = rl.GoalTemplates.from_conditions(match_task, [[carry]])
her_prev = np.asarray(match_task.encode([s0, s1, s0]))[:, None, :]
her_states = np.asarray(match_task.encode([s1, s0, s1]))[:, None, :]
her_done = np.array([[False], [True], [False]])
h = rl.her_relabel_lifted(her_states, her_done, None, carry_templates,
                          prev_states=her_prev, max_segments=2)
assert h.count.tolist() == [2] and h.segment[:, 0].tolist() == [0, -1, 1]
assert h.seg_start.tolist() == [[0, 2]] and h.seg_end.tolist() == [[0, 2]]
assert h.achieved[:, 0].tolist() == [True, False, True] and int(h.status) == 0
```

CUDA uses uploaded templates and fixed scratch determined by T, N, S, V and the word widths. Upload before capture,
warm relabelling on the capture stream, and retain templates and graph buffers through the last replay. All counts
and flags stay on the device. Host calls can partition matching and scans with `pool=rl.ThreadPool(...)`.
`rl::her_relabel_lifted(MatchTemplates, HerLiftedBatch, HerLiftedConfig, ThreadPool*)` and
`cuda::launch_her_relabel_lifted` accept caller-owned outputs and scratch.

For torch compilation, register templates once and call `mymyr.rl.torch.her_relabel_lifted(handle, states, done,
task_ids, prev_states, max_segments, ...)`. Eager calls run the implementation directly; compilation uses
`mymyr::her_relabel_lifted` and its fake implementation. The returned list follows `HerLiftedBatch`'s field order.
A caller can gather segment goals per transition and scatter into its own replay storage with fixed shapes,
retaining a validity mask for unused entries:

```python needs-torch skip-if-no-cuda
from mymyr.rl.torch import her_relabel_lifted, register, unregister

device_carry = carry_templates.to("cuda:0")
carry_handle = register(device_carry)
x = torch.tensor(her_states.view(np.int64), device="cuda:0")
p = torch.tensor(her_prev.view(np.int64), device="cuda:0")
d = torch.tensor(her_done, device="cuda:0")
result = rl.HerLiftedBatch(*her_relabel_lifted(carry_handle, x, d, None, p, 2))
T, N = result.segment.shape
envs = torch.arange(N, device="cuda:0").expand(T, N)
live = result.segment >= 0
slot = result.segment.clamp_min(0)
goals = result.goal_pos[envs, slot]
goals = torch.where(live[..., None], goals, 0)
# Each transition has a fixed destination; validity decides which entries the caller samples.
positions = torch.arange(T * N, device="cuda:0")
replay_goals = torch.empty((T * N, goals.shape[-1]), dtype=torch.int64, device="cuda:0")
replay_rewards = torch.empty(T * N, device="cuda:0")
replay_valid = torch.empty(T * N, dtype=torch.bool, device="cuda:0")
replay_goals.index_copy_(0, positions, goals.reshape(T * N, -1))
replay_rewards.index_copy_(0, positions, result.reward.reshape(-1))
replay_valid.index_copy_(0, positions, live.reshape(-1))
assert replay_valid.cpu().tolist() == [True, False, True]
unregister(carry_handle)
```

### Lifted matching and relabelling in JAX

`rl.match_first` and `rl.her_relabel_lifted` of JAX arrays are `mymyr.rl.jax.match_first` and
`mymyr.rl.jax.her_relabel_lifted`: the same matcher and relabelling as XLA FFI calls, on the CPU and on CUDA, with the
same results, under `jax.jit`, `jax.vmap` and `lax.scan`. Pass the host templates: a call uploads them once per device,
and a call after that waits for nothing. Rows are uint32 `[..., 2 RW]`, the halves of their words with the low half
first, as environments and rollouts hold them; derived words and the goal masks of the results are halves too
(`goal_pos` uint32 `[N, S, 2W]`), and `status` is an int32 scalar. There is no `status=` or `pool=`: JAX arrays are not
written, and `mymyr.rl.jax`'s functions take `threads=` for the CPU. The capacities (`capacity`, `max_segments`),
`words`, `max_generated`, `max_steps` and the rewards are static arguments of a compiled function.

```python needs-jax
import jax
import mymyr.rl.jax

match = jax.jit(lambda rows: rl.match_first(rows, None, match_templates, first=True))
traced = match(match_rows.view(np.uint32))
assert traced.found.tolist() == matched.found.tolist() and traced.binding.tolist() == matched.binding.tolist()

relabel = jax.jit(lambda states, previous: rl.her_relabel_lifted(states, her_done, None, carry_templates,
                                                                 prev_states=previous, max_segments=2))
relabelled = relabel(her_states.view(np.uint32), her_prev.view(np.uint32))
assert relabelled.segment.tolist() == h.segment.tolist()
assert np.array_equal(np.asarray(relabelled.goal_pos).view(np.uint64), h.goal_pos)
```

## Instance sampling and curricula

The torch `BatchedEnv`, the JAX `Env` and `CpuEnvPool` share the default `sampler="auto"`: uniform sampling across a
table or suite at each reset, unless constructor `task_ids` pin the assignment (only `BatchedEnv` takes them).
`sampler="uniform"` enables sampling even with an explicit initial assignment. JAX `Env.reset(key, N)` samples N
instances; `reset(key, ids)` overrides the initial draw. In every environment, `sampler=None` disables sampling and
`sampler=rl.InstanceSampler(num_instances, weights=[...])` selects a weighted distribution. Weights must be finite,
nonnegative and not all zero; zero-weight instances are excluded.

A distribution is one table, `InstanceSampler.thresholds`: uint32 `[num_instances]`, the cumulative distribution over
2^32. Instance `i` has the share `(thresholds[i] - thresholds[i - 1]) / 2**32`, and a draw is the first instance whose
threshold is above a 32-bit hash of the seed, the environment and its reset counter. The table is computed from the
weights with integers only: scaled so that the largest weight takes 32 bits, summed exactly and divided by the sum,
rounded up. So every backend, float32 and float64 weights give the same table and the same draws, and equal weights
draw what uniform sampling draws. An instance with less than about 2^-32 of the largest weight is never drawn.

Instance draws use the seed, environment id (`first_env + i`) and a per-environment uint32 reset counter, independent
of action selection. Masked resets advance only reset rows, so splitting a batch or resetting another row cannot
change a stream. Torch `set_seed(seed)` restarts both action and sampling counters and writes the new seed into
`BatchedEnv.seed`. JAX keeps sampling keys and counters in `EnvState`; `reset_where(state, mask, key=new_key)` reseeds
only the reset rows. Its sampler contains no mutable host RNG and works with `jit`, `vmap` and `scan`.

External curricula override a draw with `reset(task_ids=ids)` or `step(..., next_task_ids=ids)`. A TorchRL reset
TensorDict uses `next_task_id`, not the observation's `task_id`: collectors therefore do not accidentally pin each
new episode to the preceding one. Likewise custom reset goals use `next_goal_pos` / `next_goal_neg` or explicit
`reset(goal_pos=..., goal_neg=...)` kwargs; observed goal masks do not override a new instance's default goals.
`CpuEnvPool(sampler=...)` takes the same samplers (`None` starts every env at instance 0 and keeps its instance) and
draws what a torch `BatchedEnv` with the same seed, sampler and `first_env` draws: the pool's env id is `first_env`
plus its index, and each reset and each autoresetting step of an env advances that env's counter, whichever send or
thread steps it. `reset(task_ids=ids)` and `send(..., next_task_ids=ids)` override the draws. The three environments
also take the same `canonical_order` and `witness_pruning` options (the successor order that actions index), and
`first_env`, the env id of the first environment (a constructor argument; of `reset` for JAX), so that the
environments of several workers draw distinct streams; env ids fit in 32 bits, so `first_env + num_envs` is at most
2^32.

**Weights that change while environments run.** `set_instance_weights(weights)` of `BatchedEnv`, `CpuEnvPool`,
`gym.Env` and `gym.VectorEnv` gives the environments a new distribution, one weight per instance. Later resets and
autoresets draw from it; the running episodes, the seed and the reset counters stay, so the draws are those of
environments made with that sampler. `env.sampler` is the current distribution and cannot be assigned. The weights are
finite, not negative and not all zero: other weights raise ValueError on the host and leave the distribution as it is.

- `BatchedEnv` on a CUDA device: the update runs in stream order and waits for nothing when the weights are on the
  device. Steps enqueued before it draw with the old weights, later ones and every later replay of a captured rollout
  with the new ones, and the policy of a capture may call it itself. Invalid weights leave the distribution as it is
  there, too, and set an error that `check_errors()` reports. `env.sampler.thresholds` is the live int32 tensor (the
  bits of the uint32 values); the op behind it is `mymyr::set_instance_weights`.
- `CpuEnvPool`: a step in flight draws from the distribution that it was sent with.
- The JAX environment holds no state, so its table is an argument: `env.instance_thresholds(weights)` makes it, inside
  `jit`, `vmap` and `scan`, too, and `reset`, `reset_where` and `step` take it as `instance_thresholds=` in the place
  of the constructor's `sampler`. `InstanceSampler(num_instances, weights).thresholds` is the same table.

A curriculum that prefers the instances with the most failures, from [statistics](#statistics-per-instance) on the
environments' device:

```python needs-torch
import torch

from mymyr import rl
from mymyr.rl.torch import BatchedEnv, EpisodeStats

data = "tests/data/pddl/linking"
problems = rl.TaskTable.from_pddl(f"{data}/domain.pddl", [f"{data}/p0{i}.pddl" for i in (1, 2, 3)])
env = BatchedEnv(problems, 64, seed=0, max_steps=8)  # device="cuda" runs the same code without waiting
stats = EpisodeStats(env.num_instances, device=env.device)
for _ in range(5):
    stats.update(env.rollout(8))
    episodes = stats.totals().episodes.float()  # by instance and outcome: goal, dead end, step limit
    failed = (episodes[:, 1:].sum(1) + 1) / (episodes.sum(1) + 2)
    env.set_instance_weights(0.1 + failed)  # every instance keeps a share
shares = env.sampler.thresholds.to(torch.int64) & 0xFFFFFFFF
assert shares[-1] == 2**32 - 1 and bool((shares[1:] > shares[:-1]).all())
```

A curriculum over the difficulty of generated problems has [random walks](#random-walks) fill a
[bank of starts](#a-bank-of-starts) and counts the episodes per walk length, which `final_start_length` reports: the
walks are made longer as the policy solves the shorter ones throughout. In torch:

```python needs-torch
from mymyr.rl.torch import RandomWalks

data = "tests/data/pddl/blocks"
blocks = rl.TaskTable.from_pddl(f"{data}/domain.pddl", [f"{data}/probBLOCKS-8-0.pddl", f"{data}/smedium.pddl"])
B, longest_walk = 128, 16
env = BatchedEnv(blocks, 64, seed=0, max_steps=8, goals=True, starts=B)  # device="cuda" runs the same code
walks = RandomWalks(blocks, B, max_prefix=8, max_length=longest_walk, seed=1, device=env.device)
stats = EpisodeStats(longest_walk + 1, device=env.device)  # one row per walk length, 0 to 16 moves
length = torch.ones(B, dtype=torch.int32, device=env.device)
for _ in range(8):
    env.set_starts(walks(prefix=8, length=length, atoms=2))
    out = env.rollout(16)  # a policy here; this one is random
    stats.update({"outcome": out.outcome, "final_task_ids": out.final_start_length,
                  "final_steps": out.final_steps, "final_return": out.final_return})
    episodes = stats.totals().episodes  # [17, 3]: by walk length, solved episodes first
    solved = episodes[:, 0] / episodes.sum(1).clamp(min=1) > 0.8
    longest = (1 + solved[1:].long().cumprod(0).sum()).clamp(max=longest_walk)  # one more than it solves throughout
    length.copy_(1 + (torch.rand(B, device=env.device) * longest).long())  # for the next filling
assert bool((length >= 1).all()) and int(stats.totals().episodes.sum()) > 0
```

Nothing in the loop waits for a CUDA device, so it may be part of a captured graph. A walk's length is only an upper
bound of the distance from the start to the goal, so the lengths order the problems roughly.

In JAX the walks and the bank are values of one jitted iteration, and `length` is an array that it takes, so changing
the curriculum compiles nothing again:

```python needs-jax
import jax
import jax.numpy as jnp
import numpy as np
import mymyr.rl.jax as rj

env = rj.Env(blocks, goals=True, starts=B, max_steps=8)  # device="cuda" runs the same code
walks = rj.RandomWalks(blocks, max_prefix=8, max_length=longest_walk)


@jax.jit
def iteration(key, state, bank, stats, length):
    walk_key, step_key = jax.random.split(key)
    bank = env.make_starts(walks(walk_key, B, prefix=8, length=length, atoms=2), bank)  # bank: where not valid

    def body(carry, _):
        state, stats = carry
        state, obs, reward, terminated, truncated, info = env.step(step_key, state, starts=bank)  # a policy here
        stats = stats.update(dict(info, final_task_ids=info["final_start_length"]))  # one row per walk length
        return (state, stats), None

    (state, stats), _ = jax.lax.scan(body, (state, stats), None, length=16)
    return state, bank, stats


key = jax.random.key(0)
bank = env.make_starts()  # the instances' own problems, until the walks replace them
state, _ = env.reset(key, 64, starts=bank)
stats = rj.EpisodeStats(longest_walk + 1)
length = jnp.ones(B, jnp.int32)
for _ in range(8):
    key, use, draw = jax.random.split(key, 3)
    state, bank, stats = iteration(use, state, bank, stats, length)
    episodes = np.asarray(stats.totals().episodes)
    solved = episodes[:, 0] / episodes.sum(1).clip(1) > 0.8
    longest = min(1 + int(solved[1:].astype(int).cumprod().sum()), longest_walk)
    length = jax.random.randint(draw, (B,), 1, longest + 1)
assert int(np.asarray(stats.totals().episodes).sum()) > 0
```

## A bank of starts

Episodes begin in the initial states of the table's instances. With `starts=B` and `goals=True`, `CpuEnvPool`,
`mymyr.rl.torch.BatchedEnv` and `mymyr.rl.jax.Env` begin them from a bank of `B` starts that you write while the
environments run: states of a data set, of a search or a [random walk](#random-walks), goals relabelled from
transitions, or whatever a curriculum chooses. An entry is a `mymyr.rl.Starts` row:

| Field | Value |
| --- | --- |
| `states` | `[B, row_words]` 64-bit words: the start state |
| `task_ids` | `[B]`: its instance |
| `goal_pos`, `goal_neg` | `[B, words]` 64-bit words: the atoms of the goal that must hold, and those that must not |
| `length` | `[B]`: the moves of a plan that you know to exist (`None`: 0), reported with the episodes |
| `valid` | `[B]` bool: the rows that hold a problem (`None`: all) |

`set_starts(starts, mask=None)` replaces entry `b` with row `b` where `valid[b]` and `mask[b]`; the others stay ([the
JAX environments](#a-bank-in-jax) make a new bank value instead). The bank begins as the instances' own problems (entry
`b`: instance `b % num_instances`). `task_ids` and `length` are integers of any width, and a length that int32 cannot
hold is refused; a `BatchedEnv` does not read the values of a device tensor or of a tensor under `torch.compile`, whose
`length` must be int32 or narrower.

```python
import numpy as np
from mymyr import rl

data = "tests/data/pddl/blocks"
blocks = rl.TaskTable.from_pddl(f"{data}/domain.pddl", [f"{data}/probBLOCKS-8-0.pddl"])
B = 64
# problems of four moves at most: what a walk of four steps made true, from where it started
walkers = rl.CpuEnvPool(blocks, num_envs=B, seed=1)
before = walkers.reset()
states = before.states.copy()
for _ in range(4):
    after = walkers.step()
goal_pos = after.states[:, : blocks.words] & ~states[:, : blocks.words]
starts = rl.Starts(states, before.task_ids.copy(), goal_pos, np.zeros_like(goal_pos),
                   length=np.full(B, 4), valid=goal_pos.any(1))  # a walk that only returned makes no problem

pool = rl.CpuEnvPool(blocks, num_envs=16, seed=0, max_steps=8, goals=True, starts=B)
pool.set_starts(starts)
batch = pool.reset()
assert np.array_equal(batch.start_length, np.where(starts.valid[batch.start_ids], 4, 0))
batch = pool.step()
print(batch.final_start_ids, batch.final_start_length)  # of the episodes of this step
```

- **Draws.** A reset or autoreset draws an entry where it would draw an instance: `sampler` and
  `set_instance_weights` are over the `B` entries, so a curriculum weighs entries. With `sampler=None` an environment
  keeps its entry.
- **Naming entries.** `reset(start_ids=)` and `step(next_start_ids=)` (of a pool also `send` and `step_path`; of a
  `BatchedEnv` also `step_path`, `rollout` and `capture`) name them; `task_ids=` and `next_task_ids=` are refused.
- **What an episode reports.** `start_ids` and `start_length` (of a `BatchedEnv` tensors, of a pool batch arrays) are
  the entry that the episode began from and its length, copied at the reset, and a step reports
  `final_start_ids` and `final_start_length` of the episode of that step. `task_ids` stay the instances of the rows.
- **Running episodes keep their states and goals**, whatever `set_starts` writes. A pool's sends made before the call
  read the old entries, and no environment has to be idle.
- **Entries that are no problem.** A task id outside the table, or a state or goal with atom slots that its instance
  does not have, is refused: the host raises `ValueError` and writes nothing; a CUDA device leaves that entry as it was
  and `check_errors()` reports it. A goal that holds in its start, or that cannot be reached, is not an error: the reset
  reports `at_goal`, and the search for the goal is yours. Mark such rows invalid to keep them out.
- **On a CUDA device** `set_starts` runs in stream order and, on the fast path with arrays on the device, waits for
  nothing. It may be captured, alone or with what makes the starts, and it changes what later replays of a captured
  rollout begin from. A bank takes `B` rows of the size of the environments' in device memory.
- **Saving.** `state_dict()` holds the bank; a `snapshot()` holds the entries of its rows, not the bank.
- **TorchRL.** `PlanningEnv(..., goals=True, starts=B)` has `start_id` and `start_length` in its observation and takes
  `next_start_id` in a reset TensorDict.
- **Goals** are masks, so a table whose goals masks cannot express (derived atoms) is refused, as `goals=True` refuses
  it. The [Gymnasium environments](#gymnasium) and [`evaluate`](#evaluating-a-policy) take no bank.

The same bank in torch, on the CPU or a CUDA device:

```python needs-torch
import torch
from mymyr.rl.torch import BatchedEnv

env = BatchedEnv(blocks, 16, seed=0, max_steps=8, goals=True, starts=B)  # device="cuda" runs the same code
env.set_starts(starts)  # tensors on the device, or NumPy arrays as here
env.reset()
rollout = env.rollout(16)
assert int(env.start_ids.max()) < B and env.start_length.shape == (16,)
```

### A bank in JAX

`mymyr.rl.jax.Env(..., goals=True, starts=B)` holds no bank: the bank is a value of yours, a pytree of arrays
(`mymyr.rl.jax.StartBank`), so it changes inside `jit` and `scan` without a new trace. `env.make_starts(starts,
previous, mask)` is `previous` with the rows of `starts` where `valid` and `mask` say so, as `set_starts` writes them;
without `previous` it starts from the instances' own problems, which `env.make_starts()` gives. `reset`, `reset_where`,
`step`, `step_path` and `rollout` take the bank as `starts=`, and name entries with `start_ids=` or `next_start_ids=`;
a step needs it with autoreset. `starts` holds JAX arrays with states and goals as uint32 halves, or the NumPy arrays
of the other backends:

```python needs-jax
import mymyr.rl.jax as rj

env = rj.Env(blocks, goals=True, starts=B, max_steps=8)
bank = env.make_starts(starts)
state, obs = env.reset(0, 16, starts=bank)
state, out = env.rollout(0, state, 16, starts=bank)
assert int(state.start_ids.max()) < B and out.final_start_length.shape == (16, 16)
```

`state.start_ids` and `state.start_length` are part of the state, and `info["final_start_ids"]` and
`info["final_start_length"]` those of a step's episode. A state dict holds the entries of its rows; the bank is saved
with whatever saves your pytrees, and `rl.Starts(*bank[:5])` carries it to another environment, which computes the
rest with `make_starts`. A `jax.vmap` over environments shares one bank (the calls then loop over the batch).

## Random walks

`mymyr.rl.RandomWalks(table, rows, max_prefix, max_length, seed=7)` fills a [bank of starts](#a-bank-of-starts) with
problems that the instances' own moves make. A call walks `rows` rows at once, each from the initial state of its
instance through `prefix` moves to a start and then through `length` further moves; its goal is made of atoms of the
state reached there. `mymyr.rl.torch.RandomWalks(..., device=)` is the same walk on torch tensors, on the CPU or a CUDA
device, and [`mymyr.rl.jax.RandomWalks`](#walks-in-jax) on JAX arrays, bit for bit. The result is a `Starts`, so
`set_starts` (in JAX `make_starts`) takes it:

```python
walks = rl.RandomWalks(blocks, B, max_prefix=8, max_length=16, seed=7)
among = rl.predicate_atoms(blocks, ["on"])  # [1, words]: the atoms of `on`; goals are made of these
starts = walks(prefix=8, length=4, atoms=2, among=among)
pool.set_starts(starts)
assert starts.valid.any() and (starts.length[starts.valid] == 4).all()
value = rl.RowHeuristic(blocks, "ff")(starts.states, starts.task_ids, goals=(starts.goal_pos, starts.goal_neg)).value
assert np.isfinite(value[starts.valid]).all()
```

`walks(prefix, length, atoms=None, among=None, task_ids=None, new=True)`:

| Argument | Meaning |
| --- | --- |
| `prefix`, `length` | moves to the start and on to the goal's state: int or int32 `[rows]`, at most `max_prefix` / `max_length` |
| `atoms` | how many atoms of the reached state make the goal, drawn without replacement; `None`: all of them |
| `among` | the atoms a goal may have: 64-bit words `[words]` or `[rows, words]` |
| `task_ids` | `[rows]`: the instance of each row (`None`: row `r` walks in instance `r % num_instances`) |
| `new` | `True`: only atoms that do not hold in the start; `False`: any, and the goal must still not hold there |

`rl.predicate_atoms(table, predicates, task_ids=None)` gives `among` by name: the atoms of fluent predicates as masks
`[n, words]`, row `i` those of instance `task_ids[i]` (`None`: of every instance, row `g` instance `g`). Atom slots
differ between instances, so over several instances give it the rows' `task_ids`.

- **Result.** `goal_neg` is zero, so goals have positive atoms only. `length` is the moves made towards the goal: fewer
  than asked for where the walk met a dead end. `valid` marks the rows whose goal is not empty and does not hold in the
  start; `set_starts` leaves the entries of the others as they are.
- **A walk's length is only an upper bound of the distance.** A plan of `length` moves reaches the goal from the start,
  and often a much shorter one does: a walk undoes its own moves, and a goal of few atoms holds in many states. A
  [heuristic](heuristics.md#batches-of-rows) of the entries, as `RowHeuristic` above, estimates the distance more
  closely.
- **Draws.** The moves and the atoms are draws of `seed`, the row and the number of the call: two walkers with the same
  arguments give the same results call by call, on every backend.
- **Parts of a batch.** `first_row=a, total_rows=N` make a walker of `rows` rows the rows `a .. a + rows - 1` of a
  batch of `N`: it walks what these rows of one walker over all `N` rows walk, call by call, so the walkers of several
  processes walk one batch together ([Several GPUs](#several-gpus)). Without `task_ids` row `r` walks in instance
  `(a + r) % num_instances`, and arrays of arguments hold the walker's own rows. `first_row` needs `total_rows`.
- **Tasks.** Numeric tasks, axioms, conditional effects and suites walk as they step. Goals are atoms, so an instance
  without fluent atoms is refused.

On a CUDA device a call of the torch walks runs in stream order and, where the environments' steps can be captured,
waits for nothing: it may be captured together with `set_starts`, or alone with `capture()`. `prefix`, `length`,
`among` and `task_ids` that are tensors on the device are read at every replay, so a schedule changes them between
replays. Arrays in host memory are copied to the device, once by `capture()` and by every eager call, which waits for
the device (`mymyr.cuda.sync_debug_mode` reports it):

```python needs-torch skip-if-no-cuda
import torch
from mymyr.rl.torch import BatchedEnv, RandomWalks

env = BatchedEnv(blocks, 256, device="cuda", goals=True, starts=1024, max_steps=16)
walks = RandomWalks(blocks, 1024, max_prefix=8, max_length=16, seed=7, device="cuda")
length = torch.full((1024,), 2, dtype=torch.int32, device="cuda")
filling = walks.capture(prefix=8, length=length, atoms=2)  # one call as one CUDA graph
rollout = env.capture(16)
for moves in (2, 4, 8):
    length.fill_(moves)
    env.set_starts(filling.replay())  # nothing waits; the captured rollout begins from the new entries
    out = rollout.replay()
env.check_errors()
walks.check_errors()
assert int(env.start_length.max()) <= 8
```

The torch walks do not trace under `torch.compile`.

### Walks in JAX

`mymyr.rl.jax.RandomWalks(table, max_prefix=32, max_length=16, device=None)` is a pure function of its arguments:
`walks(key, task_ids, prefix, length, atoms=None, among=None, new=True, call=0, first_row=None, total_rows=None)`.
`task_ids` is int32 `[rows]` or the number of rows, and `key` says which walks: give every filling a key of its own.
`call` numbers further walks of one key, and call `c` with the seed `s` is the `c + 1`-th call of an `rl.RandomWalks`
with `seed=s`. `first_row` and `total_rows` are those of [`rl.RandomWalks`](#random-walks), given per call. `prefix`,
`length`, `among`, `call`, `first_row` and `total_rows` may be traced:

```python needs-jax
import jax
import jax.numpy as jnp
import mymyr.rl.jax as rj

env = rj.Env(blocks, goals=True, starts=B, max_steps=8)
walks = rj.RandomWalks(blocks, max_prefix=8, max_length=16)
bank = env.make_starts()


@jax.jit
def fill(key, bank, length):
    return env.make_starts(walks(key, B, prefix=8, length=length, atoms=2), bank)


for moves in (2, 4, 8):
    bank = fill(jax.random.key(moves), bank, jnp.int32(moves))
assert fill._cache_size() == 1
env.check_errors()
walks.check_errors()
```

On a CUDA device a call waits for nothing where the environments' steps take the fast path. A number of moves outside
its range in a JAX array walks as the nearest number in it.

## Encoding the pool's states

The [relational encoder](encoding.md) reads the arrays of a `CpuEnvPool` batch where they are. A pool created with
`goals=True` carries the goal of every environment as masks (`goal_pos`, `goal_neg`), and the expansion of the batch's
states, which `rl.expand` makes, is what the policy's actions index. Goals of the caller's own, such as a manager's
subgoals decoded as literals, become such masks with `encoding.goal_masks(table, literals, task_ids)`
([Goals](encoding.md#goals)), and the goal targets that a manager picks in its own graphs with
`encoding.goal_masks_of(table, encoding.goal_of_target(batch, slots), task_ids, fluent_only=True)`
([Goals a policy chooses](encoding.md#goals-a-policy-chooses)). The goals of every environment are masks over the fluent
atoms, so a goal over a derived predicate can be encoded (`encode(goals=)`) but not given to an environment:
`fluent_only=True` refuses it, where its fluent masks alone would be the empty goal. One call encodes all of it:

```python
import numpy as np
import mymyr
from mymyr import encoding, rl

task = mymyr.Task.from_text("tests/data/tasks/gripper__prob05.txt")
table = rl.as_table(task)
encoder = encoding.FlatRelationEncoder(task, targets=("action",))
pool = rl.CpuEnvPool(task, num_envs=4, seed=0, max_steps=20, goals=True)
step = pool.reset()

expansion = rl.expand(table, step.states, step.task_ids)
batch = encoder.encode(step.states, step.task_ids, goals=(step.goal_pos, step.goal_neg), actions=expansion)
assert batch.num_graphs == 4

# the same call on copies of everything gives the same batch
copies = encoder.encode(
    np.array(step.states), np.array(step.task_ids), goals=(np.array(step.goal_pos), np.array(step.goal_neg)),
    actions=rl.expand(table, np.array(step.states), np.array(step.task_ids)),
)
assert all(np.array_equal(batch.as_dict()[k], copies.as_dict()[k]) for k in batch.as_dict())
```

Nothing is copied on the way in: the states, task ids and goal masks are read in place, and the encoder takes the
action rows (schemas and bindings) from the expansion instead of computing the applicable actions again. A table of
several instances needs the batch's `task_ids`, which the pool provides. The batch owns its memory, so it stays valid
when the pool moves on.

### Action entities

With action relations (`include_actions=True`, the default) and `actions=`, every distinct action of a state is an
entity of its graph, listed as a target when the encoder has `targets=("action",)`. A policy that scores the
action targets chooses a target of each graph, and `mymyr.encoding` maps it to the action and back:

- `encoding.action_of_target(batch, slots)` is the action of target `slots[g]` of each graph `g`: the position among the
  state's successors, which is what `CpuEnvPool.step` (and every environment of `mymyr.rl`) takes. `target_offsets[g] +
  slots[g]` is the target's place in the batch. **The place of a target in its graph is not its action**: targets are
  ordered by the names of their relations, successors by the table's schemas;
- `encoding.target_of_action(batch, actions)` is the inverse, the target of each graph's action (-1 for none);
- `encoding.action_indices(batch)` is the action of every target slot, `encoding.target_graph(batch)` its graph;
- `encoding.action_rows(batch, expansion)` is the row of `expansion` of every target slot, so `expansion.succ[row]` is
  the successor the action leads to and `expansion.action(row)` the action.

They answer in the batch's framework and wait for nothing on a device; [Targets, actions and
rows](encoding.md#targets-actions-and-rows) has their contract, and the maps of entity ids.

Encoded from an expansion that dropped its no-op actions (`rl.expand(..., drop_noops=True)`), the batch has no entity
for them, and every other entity keeps its position in the full canonical order as `entity_ref` (the expansion's
`index`): `action_indices` gives the same environment actions as with the full expansion, and `action_rows` finds the
entity's row by its `index`.

The labels of behaviour cloning are actions of this kind: `datasets.plan_rows` replays a plan into its states and,
per step, the canonical successor index of the plan's action, and `target_of_action` gives the target to predict
([Plans for behaviour cloning](datasets.md#plans-for-behaviour-cloning)).

An expansion lists an action once per action schema that produces it (a disjunctive precondition splits a schema), and
an entity stands for the first of those rows. The small loop below encodes the pool's states, lets a random policy
pick one action target per graph, and steps the pool with it; the state each environment reaches is the successor in
the target's expansion row.

```python
rng = np.random.default_rng(0)
total_reward = np.zeros(4)
for _ in range(25):
    expansion = rl.expand(table, step.states, step.task_ids)
    batch = encoder.encode(step.states, step.task_ids, goals=(step.goal_pos, step.goal_neg), actions=expansion)

    actions = encoding.action_indices(batch)                       # -1 for the targets that are not actions
    owner, first = encoding.target_graph(batch), np.asarray(batch.target_offsets)[:-1]
    chosen = np.array([rng.choice(np.flatnonzero((owner == g) & (actions >= 0))) for g in range(batch.num_graphs)])

    rows = encoding.action_rows(batch, expansion)[chosen]
    step = pool.step(step.env_ids, encoding.action_of_target(batch, chosen - first))
    reached = np.asarray(step.final_states)[:, : expansion.succ.shape[1]]
    assert np.array_equal(reached, np.asarray(expansion.succ)[rows])
    total_reward += np.asarray(step.reward)
print(total_reward)
```

### Reusing a batch's memory

`encode(..., capacities=...)` gives every array the same size from call to call, which `jax.jit` and a fixed-shape
model need. A call takes new memory for its batch by default. Passing an earlier batch of the same capacities
as `into=` (the same schema and table, the same number of rows) writes the encoding into that batch's arrays instead,
and returns the batch. Every array of the batch is rewritten as a fresh encode would make it: the Simple graph, the
numeric values and, with `statics="shared"`, the static blocks of the call's instances, which change with the instance
set of each call:

```python
capacities = dict(graphs=4, entities=600, args=6000, targets=300)
expansion = rl.expand(table, step.states, step.task_ids)
reused = encoder.encode(step.states, step.task_ids, actions=expansion, capacities=capacities)
exported = reused.relation_args                     # a view of the batch's memory
before = np.array(exported)

step = pool.step(step.env_ids, np.zeros(4, np.int32))
expansion = rl.expand(table, step.states, step.task_ids)
encoder.encode(step.states, step.task_ids, actions=expansion, capacities=capacities, into=reused)
assert not np.array_equal(exported, before)         # the exported view shows the new batch
```

Reuse is opt-in because it aliases: every array and every tensor exported from the batch before the call (NumPy views,
`as_dict("torch")`, `as_dict("jax")`) shares the memory that the call overwrites, and nothing waits for readers or
copies on write. Use it when the previous contents are no longer read (a model that has consumed the tensors, a rollout
step that is finished), and copy what must survive. The call raises `ValueError` before writing if the batch does not
fit (another schema or table, another number of rows, other capacities, or a batch encoded without capacities). A
batch that does not fit its capacities becomes all zero, as it does without `into=`, and `batch.sizes` says so.

### Tensors and arrays

The batch's arrays export without a copy to PyTorch and to JAX on the CPU; the tensors share the memory of the batch
and keep it alive:

```python needs-torch
import torch

tensors = batch.as_dict("torch")
assert isinstance(tensors["relation_args"], torch.Tensor)
assert tensors["relation_args"].data_ptr() == batch.relation_args.__array_interface__["data"][0]
```

```python needs-jax
import jax

arrays = batch.as_dict("jax")
assert isinstance(arrays["relation_args"], jax.Array)
assert arrays["relation_args"].unsafe_buffer_pointer() == batch.relation_args.__array_interface__["data"][0]
```

### Several domains

Relation ids are scoped to a domain, so the rows of a suite of several domains have no common catalog. A
`encoding.SuiteEncoder` holds one encoder per domain and encodes a mixed batch as a dictionary of batches, one per
domain, together with each row's index in its batch. CUDA rows and global task ids are grouped on the device and
produce device batches. Exact calls over several domains download only their row counts; one domain uses the known
input row count. Each domain then sizes its outputs as a flat encode does. Capacities for every domain (`graphs >= N`) avoid all count downloads and include domains with zero
rows; `device_graphs` counts each batch's live prefix and `rows[d]` is padded with -1. This example uses host rows:

```python
suite = rl.TaskSuite.group([task, mymyr.Task.from_text("tests/data/tasks/blocks__probBLOCKS-8-0.txt")])
suite_encoder = encoding.SuiteEncoder(suite, targets=("action",))
initial = [np.pad(np.asarray(t.encode([t.initial_state])), ((0, 0), (0, suite.words - t.words))) for t in suite.tasks]
rows = np.concatenate([initial[1], initial[0], initial[1]])      # a row of the second domain, the first, the second
result = suite_encoder.encode(rows, np.array([1, 0, 1], np.int32), actions=True)

assert set(result) == {0, 1}                                   # the batches by domain; a domain without rows has none
assert list(result.domain) == [1, 0, 1] and list(result.index) == [0, 0, 1]
assert result[1].num_graphs == 2 and result[0].num_graphs == 1
domain, graph = result.graph(2)                                # row 2 is graph 1 of the batch of domain 1
assert (domain, graph) == (1, 1) and result.rows[1][graph] == 2
```

`result.domain[i]` and `result.index[i]` are the domain and the graph of row `i` of the call, `result.rows[d]` the rows
of the call in domain `d`'s batch, and `result.expansions[d]` the expansion that domain's action entities index
(`encoding.action_rows(result)[d]`). `encoding.action_of_target(result, slots)` and `encoding.target_of_action(result,
actions)` take and give one value per row of the call, the actions a step of the suite's environments takes. The inputs
of `encode` (`goals`, `derived`, `subgoals`, `history`) are given for all rows of the call and split by domain; the
actions of history steps
(`history_actions`) name each row's schema in its own domain's table, as `history_masks(suite_encoder.encoders[d],
...)` gives them. A `CpuEnvPool` over a suite takes this path with
`suite_encoder.encode(step.states, step.task_ids, goals=(step.goal_pos, step.goal_neg), actions=True)`.

## Gymnasium

`mymyr.rl.gym` provides `Env`, a `gymnasium.Env` over a task, a `TaskTable` or a `TaskSuite`, and `VectorEnv`, a
`gymnasium.vector.VectorEnv` that steps N environments in one native `CpuEnvPool`. Gymnasium (1.1 or later) is an
optional dependency, installed by the extra `mymyr[gym]`. `import mymyr` does not import it, and importing
`mymyr.rl.gym` without it raises an ImportError that names the extra.

```python needs-gymnasium
from pathlib import Path

import gymnasium as gym
from mymyr.rl import gym as mg

data = Path("tests/data/pddl/gripper")
env = gym.make("mymyr/PDDL-v0", domain=data / "domain.pddl", problems=data, max_steps=50, render_mode="ansi")
env.action_space.seed(0)
obs, info = env.reset(seed=0)
print(env.render())
while True:
    action = env.action_space.sample(mask=info["action_mask"])  # one of the applicable actions
    obs, reward, terminated, truncated, info = env.step(action)
    if terminated or truncated:
        break
print(sorted(map(str, obs.atoms)), reward, terminated, info["is_goal"])
```

`examples/rl_gym.py` runs a greedy agent on symbolic observations and collects a rollout batch from a `VectorEnv` in
the layout that PPO-style trainers take.

### Observations

`observation=` selects one of three observation modes:

| mode | observation | space |
| --- | --- | --- |
| `"symbolic"` (default) | `SymbolicObservation(atoms, objects, goal, static, numeric)` | `SymbolicSpace` |
| `"graph"` | the relational graph of `mymyr.encoding.FlatRelationEncoder`: a dict of its arrays | `Dict` of `Box` and `Sequence` |
| `"bits"` | the state's fluent atom slots as int8 0/1 | `MultiBinary(n)`; numeric tasks: `Dict(atoms=..., numeric=Box)` |

A symbolic observation holds the state's true fluent atoms as a frozenset of mymyr `GroundAtom`s (`derived=True` adds
the derived atoms). The other fields are optional: the instance's object names (`objects=True`, the default), its
`GroundCondition` goal (`goal=True`, the default), its static atoms, types included (`static=True`), and the numeric
fluent values as a tuple of floats (`numeric=`, by default on for numeric tasks). A field that is turned off is
`None`. Observations are immutable and hashable, and they pickle together with their task. Atoms compare equal within
one `Task` object, so an observation that crossed a process boundary (as in Gymnasium's `AsyncVectorEnv`) belongs to a
restored copy of the task; compare such observations by the atoms' text. `SymbolicSpace` is a custom space because no
standard Gymnasium space holds sets of atoms. `Text` would reduce the atoms to strings, and `Graph` holds binary
edges, not atoms of any arity. Its `contains` checks the fields and that the atoms are fluent atoms. Its `sample`
returns the initial observation of a random instance.

The graph mode builds observations with the native encoder (with `include_actions=False`, `emit_counts=False` and
`entity_arrays="auto"` by default; `graph_options=` passes other encoder options), so the arrays are the ones that
[native encoding](encoding.md) documents. The graph holds the instance's goal, split into the literals that hold in the
state and those that do not; `graph_options={"targets": ("goal",)}` gives every goal literal a node and lists it as a
target (`"goal_unsatisfied"`: the open ones alone), and `{"goal_derivations": ()}` leaves the goal out. An observation
holds the state and the goal (with the parts of the goal against the [previous
state](#observations-that-compare-the-goals-with-the-previous-state) also what the last step did to it), not the state's
applicable actions: with `include_actions=True` its action relations are empty and `"action"` among the targets lists
none, and `env.applicable_actions()` has the actions. A [relation definition](encoding.md#relation-definitions) that
reads `spec.actions` gets them: its nodes and relations of actions are those of the state's applicable actions. The
space is a `Dict` of `Box` for the arrays of fixed length and of `Sequence(..., stack=True)` for the arrays whose length
depends on the state, such as `relation_args`. With a relation definition (`graph_options={"spec": spec}`) it also holds
each collection's `<name>_offsets` (a `Box`), `<name>_entity` (batch-global entity ids up to the encoder's
`capacity_bounds` for the providers' capacities) and `<name>_<field>` (int32 values; with nodes of facts, goal literals
or actions `entity_ref` is any int32 too), and the batch's size words `sizes`. A Gymnasium `Graph` space has nodes and
binary edges, while the encoder's relations have any arity. It supports the classical tasks of one domain. The bits mode
gives a fixed-size vector for standard networks; slot `i` is atom slot `i` of the current instance, and the instances of
a table number their atoms independently.

### Actions

`action=` selects how an action is given:

- `"index"` (the default): `Discrete(max_actions)`, an index into the state's applicable actions in their canonical
  order (by schema, then by binding; `env.unwrapped.applicable_actions()` lists them). `info["action_mask"]` (int8,
  the mask `Discrete.sample(mask=...)` takes) and `action_masks()` (bool, the method maskable policy-gradient
  implementations call) mark the valid indices. `max_actions` defaults to the largest `rl.successor_bounds(table)`:
  the ground actions of an instance's delete relaxation, which bound the applicable actions of every reachable state, so
  every applicable action has an index. A smaller `max_actions` truncates the action list as a padded expansion does.
- `"ground"`: the ground action itself, as pddlgym's literal actions: a mymyr `Action` of the current instance, or
  its text `"(pick ball1 rooma left)"` or `("pick", ["ball1", "rooma", "left"])`. `GroundActionSpace.sample()` draws
  an applicable action, and `contains` accepts the actions of the current instance.

The index mode is the default because standard RL code works with a `Discrete` space directly: it needs no custom
wrapper, the same network output layer serves every state, and an index that the mask rules out is still a
well-defined step. An index past the state's actions, or an action that is not applicable, does not move. It sets
`info["invalid"]`, pays `step_reward` and counts as a step. A state without applicable actions (`num_actions == 0`) is
a dead end, which `dead_end=` and `dead_end_terminal=` configure as in `CpuEnvPool`. A step there does not move
whatever the action, and it does not set `info["invalid"]`.

### Contract, problems and seeding

Transitions are `CpuEnvPool` steps with the same keywords (`max_steps`, `step_reward`, `goal_reward`, `dead_end`,
`dead_end_reward`, `dead_end_terminal`), and the defaults are the same sparse reach-goal rewards. `terminated` holds at
goals and terminal dead ends, and `truncated` holds after `max_steps` steps of an episode (`max_steps=None`, the
default, never truncates). Goals and terminal dead ends are absorbing: a further step does not move, pays nothing and
stays terminated. A reset into a goal (a solved instance) reports `info["is_goal"]` and `info["terminated"]`, and its
first step is absorbing. `info` also carries `task_id`, `num_actions`, `steps`, `episode_return` (the sum of the
episode's rewards) and `action_mask`, and with `costs=True` the step's `cost` and the episode's `episode_cost` ([Action
costs](#action-costs)). `max_steps` may hold one limit per instance.

The problems are a task, a table or a suite, or `domain=` and `problems=` (a file, a directory, a glob or a list), which
build `TaskTable.from_pddl(domain, problems)`. Each reset draws the instance with `sampler=`: uniform (`"auto"`,
`"uniform"`), weighted (`rl.InstanceSampler(n, weights=[...])`), or `None`, which keeps the instance;
`set_instance_weights(weights)` changes the weights of the later draws. Like pddlgym,
`fix_problem_index(i)` fixes the instance of every later episode (`None` releases it), and
`reset(options={"task_id": i})` picks the instance of one episode.

`reset(seed=s)` seeds `np_random` and the instance draws, which are counter-based as in the pool: episode `k` after the
seed starts in the sampler's draw for `(s, env_id, k)`. Transitions are deterministic, so the same seed and the same
actions give the same trajectory in every process. As in Gymnasium, `action_space.sample()` uses the space's own
generator (`action_space.seed(s)`).

### Vector environment

`VectorEnv(table, num_envs, threads=1, ...)` takes the keywords of `Env` and steps all environments in one native call.
It does not step N Python environments. Its observations are batched: a tuple of N symbolic observations, an int8
`[N, n]` array, or one encoder batch of the N graphs (entity ids global over the batch, the input of a message-passing
model). Index actions are an int array `[N]` with `info["action_mask"]` `[N, max_actions]`. Env `i` is environment
`first_env + i` of the RL contract's streams, so after `reset(seed=s)` its episodes start in the instances of the
episodes of `CpuEnvPool(seed=s)` and of the torch `BatchedEnv(seed=s)`, whose construction starts episode 0; a list
of N seeds seeds the environments one by one.

`autoreset_mode=` follows Gymnasium's definitions. In `"next_step"`, the default, a step that ends an episode returns
its final observation, and the next step resets that environment, ignores its action and returns reward 0. In
`"same_step"`, the native autoreset, an ending step returns the next episode's first observation, with the final ones
in `info["final_obs"]` and `info["final_info"]`. In `"disabled"`, finished environments stay absorbing until
`reset(options={"reset_mask": mask})`. For curricula, `set_next_task_ids(ids)` chooses the instance of each
environment's next autoreset, in whichever step it comes (-1 keeps an environment's draw), and
`reset(options={"task_ids": ids})` chooses the instances of a reset.

`state_dict()` saves an environment or a vector of them in the middle of its episodes, and `load_state_dict(state)`
continues it in another one, before or after its first reset
([Saving, restoring and branching](#saving-restoring-and-branching)).

### Registration

Importing `mymyr.rl.gym` registers `mymyr/PDDL-v0`: `gymnasium.make("mymyr/PDDL-v0", domain=..., problems=...,
**keywords)` builds an `Env`, and `gymnasium.make_vec` builds a `VectorEnv`. `mg.register_pddl(domain, problems,
**keywords)` registers one domain's problems as `mymyr/<name>-v0`, named after the domain file or its directory.
PDDL environments are defined by files, not by a fixed catalog, so registration takes the paths as keywords instead of
shipping a list of ids.

### Differences to pddlgym

- The Gymnasium API: `reset` returns `(observation, info)`, and `step` returns `terminated` and `truncated`; pddlgym
  never truncates.
- pddlgym pays 1 at the goal and continues stepping after it. Here the rewards are configurable, goals and terminal
  dead ends are absorbing, dead ends can end episodes, and `max_steps` truncates.
- Observations hold mymyr values: `GroundAtom`s, the object names and a `GroundCondition` goal (negative literals and
  numeric constraints included). Static atoms are a separate, optional field rather than part of the state's atoms.
  Derived atoms (axioms) and numeric fluents are supported.
- Actions are indices with a mask by default. The ground mode takes the domain's actions as they are, where pddlgym
  needs action predicates in the domain unless `operators_as_actions=True`. pddlgym's action spaces leave out the
  ground actions that bind one object to several parameters, while mymyr keeps them as PDDL defines them.
- Instance draws are counter-based per environment id and seed, weighted or uniform, and can be overridden for
  curricula. A `VectorEnv` steps N environments natively.
- `render` is text only (`render_mode="ansi"`); pddlgym's domain-specific image renderers have no counterpart.

## CUDA

On CUDA, array exchange uses DLPack without copying and follows the producer/consumer stream protocol. Host and device
environments and expansion support numeric fluents, preconditions, effects and goals, preserving the CPU I32/F64 row
encoding. A table of numeric instances expands in one batch, and its environments step on the fast path, without a
wait, as classical ones do (see [the CUDA guide](cuda.md) for the tables that take the general path, which
synchronizes); CUDA graph capture requires the fast path. mymyr supplies expansion, environment and interoperability
primitives and [native classical encodings](encoding.md), not replay buffers.

The following JAX rollout uses CUDA and the JAX/CUDA package in the optional CUDA environment:

```python skip-if-no-cuda
from pathlib import Path

import jax
import mymyr
from mymyr.rl.jax import Env

data = Path("tests/data/pddl/blocks")
task = mymyr.Task.from_pddl(data / "domain.pddl", data / "probBLOCKS-8-0.pddl")
env = Env(task, device="cuda", max_steps=4)
key = jax.random.key(0)
state, observation = env.reset(key, 4)
state, observation, reward, terminated, truncated, info = jax.jit(env.step)(key, state)
print(state.states.shape, reward.shape)
env.check_errors()
```

The torch environment can also run a batch of discrete successor choices directly on CUDA:

```python skip-if-no-cuda
from pathlib import Path

import mymyr
import torch
from mymyr.rl.torch import BatchedEnv

data = Path("tests/data/pddl/blocks")
task = mymyr.Task.from_pddl(data / "domain.pddl", data / "probBLOCKS-8-0.pddl", atoms="dense")
env = BatchedEnv(task, 4, device=torch.device("cuda", 0), max_steps=4, seed=0)
step = env.step(final=True)
print(env.states.shape, step.reward.shape)
```

Derived predicates and the axioms that universal or disjunctive preconditions and quantified goals compile into run
on the fast path too: the device closes the derived atoms of every reached state (the same evaluator as the device
expansion and encoder), so derived preconditions of either sign, derived goals and the observations' derived
relations need no host round trip, and the steps capture into CUDA graphs. State rows, their hashes and the visited
tables hold the fluent atoms only, as on the CPU. Only axioms beyond the device's evaluator keep the general path: a
body of more than 16 parameters, or numeric constraints in a body; `fast_unsupported(table)` then names the derived
predicate of the first such axiom.

```python skip-if-no-cuda needs-torch
from pathlib import Path

import mymyr
import torch
from mymyr import rl
from mymyr.rl.torch import BatchedEnv, fast_unsupported

data = Path("tests/data/pddl/linking")  # a universal precondition with an implication, a quantified goal
table = rl.TaskTable([mymyr.Task.from_pddl(data / "domain.pddl", data / f"p0{i}.pddl", atoms="dense") for i in (1, 2, 3)])
assert fast_unsupported(table) == ""
env = BatchedEnv(table, 8, device="cuda", max_steps=6, seed=0, track_visited=True)
cpu = BatchedEnv(table, 8, max_steps=6, seed=0, track_visited=True)
graph = env.capture(4)  # four random steps, replayed without host synchronization
rollout = graph.replay()
cpu_steps = [cpu.step() for _ in range(4)]
assert torch.equal(rollout.reward.cpu(), torch.stack([s.reward for s in cpu_steps]))
assert torch.equal(env.states.cpu(), cpu.states) and torch.equal(env.visited.cpu(), cpu.visited)
```

On the fast path `step`, `rollout`, `reset`, `refresh`, `clear_visited`, `snapshot`, `restore`, `state_dict`,
`random_actions`, `is_goal`, the updates of `EpisodeStats` and the observations with `obs_capacities` enqueue their work
and return without waiting for the device.
`check_errors`, observations without capacities, and `step`, `rollout`, `refresh` and `is_goal` of the general path
wait. So does a call that is given host values (`task_ids`, masks, actions or goals as lists, NumPy arrays or CPU
tensors), because torch waits when it copies them, and `capture`, because a CUDA graph capture begins with an idle
device; its replays do not wait. `mymyr.cuda.sync_debug_mode("error")` raises in place of a wait and names the call; a
refused step or rollout has not moved the environments ([Host waits](cuda.md#host-waits)).

### Action masks and label steps on the device

`rl.applicable_schemas`, `rl.applicable_objects` and `rl.is_applicable` take CUDA state arrays (torch or JAX, the
atom words and then the numeric words of each row). `task_ids`, a per-row `schema`, `prefix` and `binding` are then
int32 CUDA arrays on the same device; a scalar schema stays an integer. The masks equal the host's bit for bit and
come back as device arrays of the states' framework. These calls wait for the device and raise the host's errors.
The kernels run tasks without axioms whose schemas have at most 16 parameters. Over numeric values they evaluate the
numeric preconditions and the applicability rules of numeric effects (conflicting effects, undefined values, division
by zero) as the host does, for states of at most 64 words, numeric instances of at most 512 objects and no schema on the
CPU fallback. Rows of other tasks are copied to the host, computed there and copied back.

The torch custom ops `mymyr.rl.torch.applicable_schemas(handle, states, task_ids=None)`,
`applicable_objects(handle, states, schema, prefix, depth, task_ids=None, num_objects=None)` and
`is_applicable(handle, states, schema, binding, task_ids=None)` take a table handle (`mymyr.rl.torch.register`) and
return `(mask, status)`. On a device they run on torch's current stream and do not wait. They allocate only their
outputs and scratch, so they trace under `torch.compile` (fake implementations) and capture into CUDA graphs once
warmed. Instead of raising, they OR bits into the int32 `status` scalar: 1 for a task id outside the table, 2 for a
row with atom slots its instance does not have, 4 for rows narrower than an instance's atom words, 8 for a depth not
below a selected schema's arity, 16 for a binding narrower than a selected schema's arity, and 128 for an applicable
action whose successor has a numeric value that is not an int32 (i32 storage), where the host raises `OverflowError`.
The mask rows these inputs concern are unspecified. Over tasks the kernels do not run, the ops take the host path, which
waits and raises.

`BatchedEnv(table, N, actions="label", device="cuda")` steps labels on the device without a host round trip, with the
same states, rewards, flags, autoresets, final states and goal masks as the CPU environment. Its 0/1 `count` comes from
each schema's existence matcher. Label steps capture into CUDA graphs: `env.capture(K, policy)` with a
[policy](#rollouts-with-a-policy) `policy(env, obs)` that returns `(schema, binding)` keeps the policy's labels in the
rollout's `action_schema` and `action_binding`. Label mode needs tables without axioms whose schemas have at most 16
parameters: classical ones without conditional effects, or a numeric table with a numeric value in every instance,
states of at most 64 words, numeric instances of at most 512 objects and no schema on the CPU fallback (its conditional
effects included). `mymyr.rl.torch.fast_unsupported(table, actions="label")` explains why a table does not qualify, and
the constructor raises `ValueError` for it.

#### Action masks and label steps in JAX

`mymyr.rl.jax.applicable_schemas(table, states, task_ids=None)`,
`applicable_objects(table, states, schema, prefix, depth, task_ids=None, num_objects=None)` and
`is_applicable(table, states, schema, binding, task_ids=None)` take uint32 state rows `[N, 2 row_words]` (an
observation's `states`) and return `(mask, status)`, with the status bits of the torch ops. They run under `jax.jit`,
`jax.vmap` and `lax.scan`; `depth` and `num_objects` are Python ints. On a CUDA device they wait for nothing and compile
into command buffers. Over tables the kernels do not run, the rows are copied to the host and computed there, which
waits and raises. On the CPU they are the host functions, whose errors the call raises.

`Env(table, actions="label", device="cuda")` steps labels on the device as `BatchedEnv` does, in command buffers, with
the states and results of the CPU environment; it needs the same tables, and the constructor raises `ValueError` for
others. This rollout chooses the schema and then each argument at random among those that the masks allow, on a GPU
(`device="cuda"`) as on the CPU:

```python needs-jax
from pathlib import Path

import jax
import jax.numpy as jnp
import mymyr
from mymyr.rl import jax as rj

data = Path("tests/data/pddl/blocks")
task = mymyr.Task.from_pddl(data / "domain.pddl", data / "probBLOCKS-8-0.pddl")
env = rj.Env(task, actions="label", max_steps=8, device="cpu")  # or device="cuda"
arity = jnp.asarray([schema.arity for schema in task.formalism.schemas])


def choose(mask, key):
    """A set column of each row of a bool mask [N, C], at random; -1 for a row without one."""
    scores = jnp.where(mask, jax.random.uniform(key, mask.shape), -1.0)
    return jnp.where(mask.any(axis=1), scores.argmax(axis=1), -1).astype(jnp.int32)


def policy(obs, key):
    keys = jax.random.split(key, env.label_width + 1)
    schemas, _ = rj.applicable_schemas(env.table, obs.states, obs.task_ids)
    schema = choose(schemas, keys[0])
    binding = jnp.full((schema.shape[0], env.label_width), -1, jnp.int32)
    for depth in range(env.label_width):  # each argument among the objects with an applicable completion
        selected = jnp.where(arity[schema] > depth, schema, -1)  # rows whose schema has this parameter
        objects, _ = rj.applicable_objects(env.table, obs.states, selected, binding, depth, obs.task_ids)
        binding = binding.at[:, depth].set(choose(objects, keys[depth + 1]))
    return schema, binding


state, _ = env.reset(0, 16)
collect = jax.jit(lambda key, state: env.rollout(key, state, 32, policy))
state, rollout = collect(jax.random.key(1), state)
assert not rollout.invalid.any() and (rollout.action_schema >= 0).all()
```

#### Decoding one label in torch

The example decodes one applicable label per row from the masks and steps it:

```python skip-if-no-cuda
from pathlib import Path

import mymyr
import torch
from mymyr import rl
from mymyr.rl.torch import BatchedEnv, applicable_objects, applicable_schemas, register

data = Path("tests/data/pddl/blocks")
task = mymyr.Task.from_pddl(data / "domain.pddl", data / "probBLOCKS-8-0.pddl")
env = BatchedEnv(task, 4, device="cuda", actions="label", max_steps=8, seed=0)
handle = register(task)
schemas, status = applicable_schemas(handle, env.states)
assert int(status) == 0
assert torch.equal(schemas.cpu(), rl.applicable_schemas(task, env.states.cpu()))
schema = schemas.int().argmax(1).int()  # the first applicable schema of each row
arity = torch.tensor([s.arity for s in task.formalism.schemas], device="cuda")
binding = torch.zeros((4, task.label_width), dtype=torch.int32, device="cuda")
for depth in range(task.label_width):
    selected = torch.where(arity[schema.long()] > depth, schema, -1)  # rows whose schema has this parameter
    objects, status = applicable_objects(handle, env.states, selected, binding, depth)
    binding[:, depth] = objects.int().argmax(1).int()  # the first object with an applicable completion
assert rl.is_applicable(task, env.states, schema, binding).all()
result = env.step((schema, binding))
assert not result.invalid.any() and torch.equal(result.schema, schema)
```

## Encoded observations

Both environments can hand the policy the [relational encoding](encoding.md) of what it observes instead of the raw
state words: pass `observation=` a `mymyr.encoding.FlatRelationEncoder` of the environments' table, or a
`SimpleEncoder`. Every step then encodes the rows after the step and the autoreset, on the environments'
device: the device encoder on CUDA, the host encoder on the CPU, with the same arrays bit for bit as `encoder.encode` of
those rows on the host. A `mymyr.rl.jax.Env` raises `ValueError` when it is made with an encoder whose batches have [no
form in JAX](encoding.md#encoding-inside-jax): the Simple graph with numeric relations, `index_dtype='int64'` or
`numeric_dtype='float64'` without `jax_enable_x64`, or, in a mymyr built with the CUDA backend and on every JAX device,
derived atoms whose axioms the device encoder cannot evaluate (an environment does not pass `derived=`). The device
encodes no actions with [the Simple graph](encoding.md#the-simple-graph): a `mymyr.rl.jax.Env` with `obs_actions=True`
refuses such an encoder when it is made (where JAX has a CUDA device), and a torch environment on CUDA at its first
observation.

- **What is encoded.** The next observation's states, instances and, with `goals=True`, the per-environment goal
  masks as the goal relations (`goals=(goal_pos, goal_neg)` of `encode`). The reached states before the autoreset are
  encoded too, with the instances and goal masks they were reached in: torch `StepResult.final_obs` (with
  `final=True`) and JAX `info["final_obs"]` (with `final=True`), for bootstrapping truncated episodes. Without
  autoreset the final observation is the observation itself.
- **Capacities.** `obs_capacities=dict(entities=, args=)` (plus `targets=` for a schema with targets and
  `static_instances=, static_args=` with [shared statics](encoding.md#shared-statics); `graphs=` defaults to the number
  of environments) gives every array a fixed size, so nothing waits for the device and the encoding is
  captured with the step (`CapturedRollout`, `torch.cuda.graph`, `torch.compile`, `jax.jit`, `lax.scan`). The true
  sizes are in the batch's `device_sizes` (`sizes` reads them on the host); a batch that does not fit is all zero with
  its overflow flag set (a torch [`Rollout`](#rollouts-with-a-policy) stacks these words in `obs_sizes`). Without
  capacities every encoding is exact: on a device it waits for the batch's sizes once, and it cannot be captured or
  jitted. `obs.nbytes` and `obs.nbytes_by_array` report the allocated output payload,
  including unused capacity and device counters, without waiting. The same API covers `SuiteObservation`, including
  its domain/index mappings. See
  [observation bytes](encoding.md#observation-bytes) and [device status](encoding.md#capacities-status-and-synchronization).
  `encoder.capacity_bounds(table, num_envs, drop_noops=obs_drop_noops)` computes capacities that no observation of the
  table's rows exceeds, without a warm-up rollout ([Capacity bounds](encoding.md#capacity-bounds)); pass them as
  `obs_capacities` (with `actions=False` when the observations hold no actions).
- **Actions** are off by default: an observation holds no action tuples even when the schema has action relations.
  `BatchedEnv(..., obs_actions=True)` adds them from the expansion of the observed states: on the CPU, and on a device
  with or without `obs_capacities`. Exact device expansion waits for its total, and the encoding waits for its
  sizes. Capacity observations allocate bounded action buffers and keep the total and status on the device; they
  wait for nothing and capture with the step. The buffers have the rows that the most actions of the batch can stand
  for (`entities` action entities, or for actions without nodes as many as `args` has arguments for, times the largest
  number of schemas that share an action relation): they bound the kept rows. `obs_capacities["successors"]` bounds
  the successors before `obs_drop_noops` drops the no-op rows (default: the same rows), so with the drop set it to the
  most successors an observed state batch has; it is at most 2**31 - 1, and with the drop a device holds that many
  working rows of about `38 + 8 * label_width` bytes each.
  A numeric table observes its actions the same way, with its numeric values, on the CPU and on a device, with and
  without `obs_capacities`.
  More kept rows or more successors is an overflow, and the CPU environment reports it as a device does, for the same
  capacities: the capacity overflow flag, every output array and the batch's sizes zero (the encoding does not run).
  This requires a table whose expansion runs asynchronously on the device; tables needing host expansion are rejected
  before expansion. Insufficient encoding capacity sets the batch's capacity overflow flag and zeroes every output
  array, with the true sizes. Successful capacity calls zero unused output tails. These buffers store labels only;
  successor state rows are not allocated.
  A captured graph owns an exclusive expansion workspace per table; eager calls and other captures use their own.
  The workspace stays alive until the graph is destroyed and its last replay has completed, also for a manual
  `torch.cuda.CUDAGraph`. Callers may drop every result without releasing the workspace. Two instantiations of one
  capture share its workspace, so do not launch them concurrently.
  Warm on the capture stream with the same shapes and options. All expansions over one table within a graph must
  keep them fixed; unwarmed calls and changes to these shapes or options are refused during capture.
  The [encoding buffer requirements](encoding.md#streams-and-cuda-graphs) also apply to expansion inputs and
  caller-provided destinations: keep them alive at their captured addresses until the final replay completes, and
  synchronize the replay stream before freeing or reusing them.
  External CUDA streams must remain valid while arrays produced on them are retained.
  The JAX `Env` takes the same `obs_actions`, `obs_drop_noops` and `obs_capacities` with the same results; its
  expansion belongs to the compiled step and needs no warm-up. Over a table that needs the host for its expansion
  (`mymyr.rl.jax.expand_unsupported`), its observations wait for the device instead of being refused.
- **Action rows and no-op actions.** With `obs_actions=True` the observation's expansion rows come along as
  `Observation.actions` and `StepResult.actions` (`mymyr.rl.ActionRows`; over a suite of several domains a tuple, one
  per domain batch; `Rollout.obs_actions` for a captured rollout): `parent`, `schema`, `binding`, `offsets`, the
  successor hash `succ_hash` (int64 bit patterns of `State.hash()`, uint32 halves in JAX) and `noop` of every row,
  `index` and the device `status`. The rows are the environment's actions: `witness_pruning=True` applies to them as to
  `step`, so an action entity's `entity_ref` is always the index that `step` takes. An encoding lists actions in
  canonical order, so `obs_actions=True` refuses `canonical_order=False`, whose indices are in another order. In label
  mode the rows are every applicable binding, whatever the two options. `encoding.action_of_target(obs, slots)` gives
  the action to step with for a chosen target of each environment, over a suite too, and `encoding.action_rows(obs,
  actions)` the row of every target, so a policy reads the label (Label mode) or the hash of the state an action reaches
  without a second expansion; neither waits for the device ([Targets, actions and
  rows](encoding.md#targets-actions-and-rows)). `obs_drop_noops=True` leaves out the actions whose successor equals the
  state, unless every successor of the state is one: their entities are absent, `actions.index` is each kept row's index
  in the full successor order, and `encoding.action_indices` are still the actions that `step` takes. It costs one
  compaction pass of the label-only expansion and captures like it; under `torch.compile` the observation is traced as
  `mymyr::bounded_actions` followed by `mymyr::encode_flat` with those rows, neither tagged `cudagraph_unsafe`, so
  `mode="reduce-overhead"` keeps the step in CUDA graphs. With `obs_capacities` the row arrays have the capacity's rows
  on the CPU and on a device alike, every array zero past `offsets[-1]` (so that `parent` there still names a state);
  `offsets` has N + 1 entries, over a suite the total repeated past a domain batch's graphs. Without capacities the row
  arrays have exactly the rows. After an overflow the rows and `offsets` are unspecified.
- **Suites.** The domains of a `TaskSuite` have relation catalogs of their own, so over a suite of several domains
  `observation=` takes one encoder per domain and an observation is a `SuiteObservation`: `batches[d]` is the batch of
  domain `d`'s rows in row order (with the domain's instance numbers as task ids), `domain[i]` the domain of row `i`
  and `index[i]` its graph in that batch. With capacities a domain's batch has an entry for every environment in its
  per-graph arrays and counts its rows on the device (`device_graphs`; `num_graphs` reads it).
  Multi-domain torch observations capture with `BatchedEnv.capture` or `torch.cuda.graph`; their domain dispatch
  is not traced by `torch.compile`. Grouping, status and the live-row bound on action expansion follow the
  [device-suite contract](encoding.md#several-domains-and-resident-datasets).

A torch environment on the CPU, whose observations are the host encoder's batches:

```python needs-torch
from pathlib import Path

import mymyr
from mymyr import encoding, rl
from mymyr.rl.torch import BatchedEnv

data = Path("tests/data/pddl/blocks")
tasks = [mymyr.Task.from_pddl(data / "domain.pddl", data / p, atoms="dense") for p in ("probBLOCKS-8-0.pddl", "smedium.pddl")]
table = rl.TaskTable(tasks)
encoder = encoding.FlatRelationEncoder(table)
env = BatchedEnv(table, 8, seed=0, max_steps=6, observation=encoder, obs_capacities=dict(entities=4096, args=16384))
step = env.step()
print(step.obs.num_graphs, step.obs.sizes["tuples"], step.final_obs.sizes["overflow"])
```

On CUDA the same environment encodes on the device, and a captured rollout returns the observation of each of its
steps; `encoding.collate` concatenates them into one batch of all its rows (a policy network reads them inside the
rollout: [Rollouts with a policy](#rollouts-with-a-policy)):

```python skip-if-no-cuda needs-torch
import torch

env = BatchedEnv(table, 1024, device=torch.device("cuda", 0), seed=0, max_steps=6, observation=encoder,
                 obs_capacities=dict(entities=1 << 16, args=1 << 18))
rollout = env.capture(4)
result = rollout.replay()
batch = encoding.collate(result.obs)
print(len(result.obs), batch.num_graphs, result.obs[0].device)
assert result.obs[0].nbytes == sum(result.obs[0].nbytes_by_array.values())
```

Without no-op actions, a policy that picks an action target steps to the successor whose hash the observation names:

```python needs-torch
import numpy as np
import torch

floortile = Path("tests/data/ipc/floortile-ipc/train")
tiles = mymyr.Task.from_pddl(floortile / "domain.pddl", floortile / "p01.pddl", atoms="dense")
tile_encoder = encoding.FlatRelationEncoder(tiles, targets=("action",))
tile_env = BatchedEnv(tiles, 4, seed=1, observation=tile_encoder, obs_actions=True, obs_drop_noops=True)
observation = tile_env.observation()
batch, rows = observation.encoding, observation.actions
slots = torch.zeros(4, dtype=torch.int64)                      # the first action target of each graph
row = encoding.action_rows(batch, rows)[batch.target_offsets[:-1] + slots]
assert not rows.noop[row].any()
reached = rows.succ_hash[row]
step = tile_env.step(encoding.action_of_target(batch, slots))
assert torch.equal(mymyr.hash_rows(step.final_states), reached)
```

Action observations use the same capacity form, including the reached states before an autoreset:

```python skip-if-no-cuda needs-torch
encoder_actions = encoding.FlatRelationEncoder(table, targets=("action",))
action_env = BatchedEnv(table, 8, device=torch.device("cuda", 0), seed=3, max_steps=4,
                        observation=encoder_actions, obs_actions=True,
                        obs_capacities=dict(entities=4096, args=16384, targets=4096))
action_rollout = action_env.capture(3, final=True)
action_result = action_rollout.replay()
torch.cuda.synchronize()
assert len(action_result.obs) == len(action_result.final_obs) == 3
assert all(not batch.sizes["overflow"] for batch in (*action_result.obs, *action_result.final_obs))
assert all(batch.nbytes == sum(batch.nbytes_by_array.values()) for batch in action_result.obs)
```

The JAX environment carries the encoding in its observations, under `jax.jit` and `lax.scan`:

```python needs-jax
from pathlib import Path

import jax
import mymyr
from mymyr import encoding, rl
from mymyr.rl.jax import Env

data = Path("tests/data/pddl/blocks")
tasks = [mymyr.Task.from_pddl(data / "domain.pddl", data / p, atoms="dense") for p in ("probBLOCKS-8-0.pddl", "smedium.pddl")]
table = rl.TaskTable(tasks)
encoder = encoding.FlatRelationEncoder(table)
env = Env(table, device="cpu", max_steps=6, observation=encoder, obs_capacities=dict(entities=4096, args=16384))
state, observation = env.reset(jax.random.key(0), 8)
state, observation, reward, terminated, truncated, info = jax.jit(env.step)(jax.random.key(1), state)
print(observation.encoding.num_graphs, int(observation.encoding.overflow))
assert observation.encoding.nbytes == sum(observation.encoding.nbytes_by_array.values())
```

With `obs_actions=True` an actor loop is one compiled function: it reads the observation, scores the action targets,
samples one per environment with the [policy helpers](#policy-helpers-over-action-sets), maps it to its action and
steps. The encoding of every next observation is part of the step, and on a CUDA device nothing in the loop waits for
the device ([`sync_debug_mode("error")`](cuda.md#host-waits) checks it). `Observation.action_visited` marks the targets
whose successor the episode has [visited](#revisit-avoidance):

```python needs-jax
import jax.numpy as jnp

actor_encoder = encoding.FlatRelationEncoder(table, targets=("action",))
capacities = actor_encoder.capacity_bounds(table, 8)            # no observation of 8 environments exceeds them
actor_env = Env(table, device="cpu", max_steps=16, observation=actor_encoder, obs_capacities=capacities,
                obs_actions=True, track_visited=True)
params = dict(schema=jnp.zeros(len(table.schema_names)), visited=jnp.float32(-4.0))


def scores_of(params, obs):
    """A score per action target of the observation; other targets and unused slots are no actions of any state."""
    row = encoding.action_rows(obs.encoding, obs.actions)       # the row of the expansion for each target
    score = params["schema"][obs.actions.schema[row]] + params["visited"] * obs.action_visited
    return jnp.where(row >= 0, score, -jnp.inf)


def actor(params, key, carry, _):
    state, obs = carry
    logits, offsets = scores_of(params, obs), obs.encoding.target_offsets
    slot = rl.segment_sample(logits, offsets, seed=key, env_ids=state.env_ids, draws=state.draws)
    log_prob = rl.segment_take(rl.segment_log_softmax(logits, offsets), offsets, slot)
    state, obs, reward, terminated, truncated, info = actor_env.step(key, state,
                                                                     encoding.action_of_target(obs.encoding, slot))
    return (state, obs), (reward, log_prob, terminated | truncated, info["invalid"], obs.encoding.overflow)


@jax.jit
def rollout(params, key, carry):
    return jax.lax.scan(lambda c, x: actor(params, key, c, x), carry, None, length=32)


key = jax.random.key(0)
carry, (reward, log_prob, done, invalid, overflow) = rollout(params, key, actor_env.reset(key, 8))
assert reward.shape == (32, 8) and not invalid.any() and not overflow.any()
assert jnp.isfinite(log_prob).all()
```

## Rollouts with a policy

`BatchedEnv.rollout(steps, policy)` runs K steps with a policy and stacks their outputs in a `Rollout`, on the CPU and
on every device path. `BatchedEnv.capture(steps, policy)` takes the same arguments and records the same rollout, the
policy's forward passes included, into one CUDA graph: `replay()` runs it from the environments' current state with a
single launch and gives what `rollout` gives, byte for byte.

- **The policy** is called as `policy(env, obs)`. `obs` is the `Observation` of the current rows, and its `encoding` is
  the one that the step before made: a rollout encodes each observation once, K + 1 of them in all. (Without an
  observation encoder `encoding` is None.) It returns the actions, int64 `[N]`, or in label mode the labels
  `(schema, binding)`, int32 `[N]` and `[N, L]`. Without a policy the random policy acts.
- **Extras.** `return action, {"log_prob": log_prob, "value": value}` keeps tensors `[N, ...]` of every step: they
  come back stacked in `Rollout.extras`. Every call returns the same names, shapes and dtypes. `bootstrap(env, obs)` is
  called with the observation after the last step, and what it returns, such as that observation's values, is
  `Rollout.bootstrap`. Both functions run under `torch.no_grad()`.
- **Which step a row belongs to.** `action[k]` and `extras[...][k]` belong to the observation before step k: `initial`
  for `k = 0`, otherwise the one after step `k - 1`. All other fields describe step k and the observation after it.
  `Rollout.observed()` gives the K observations that the policy acted on, as K * N rows in the order of
  `action.flatten()`.
- **Inputs.** With [input providers](#rollout-inputs-of-relation-definitions), `inputs` holds every step's own copy of
  their arrays, `[K, N, ...]`, and `final_inputs` those of the final observations (with `final=True`).
- **Next instances.** `next_task_ids` takes one id per environment, `[N]`, for every step or an id per step,
  `[K, N]`; an environment whose episode ends in step k restarts on the id of that step.
- **Memory.** A rollout holds K + 1 encodings, and K more with `final=True`. `record_obs=False` keeps none of them:
  each is freed once the policy has read it, and a captured rollout then needs the memory of one. The state rows, task
  ids, goal masks and inputs stay, and encoding them again gives the same arrays.
- **Overflow.** An observation that exceeds `obs_capacities` is an all-zero batch for the policy too, and nothing
  raises. `Rollout.obs_sizes` tells, with `record_obs=False` as well: int64 `[K + 1, 6]`, the
  [`device_sizes`](encoding.md#capacities-status-and-synchronization) of the K + 1 observations, `initial` first (a
  definition's collections and numeric values add columns; over a suite there is one array per domain). Column 5 is the
  status, nonzero for an observation that did not fit. The other columns are the sizes it needs, or zero when already
  the expansion of its actions did not fit. The row of an observation that is not encoded, because neither the policy
  nor `bootstrap` nor the recording reads it, is zero. The batches of `final_obs` tell their own overflow (`sizes`,
  on a device also `device_sizes`).

**The update.** The tensors of a rollout, eager or replayed, carry no autograd history: `extras` are the numbers of the
policy that acted. An update therefore runs the network again on what the policy saw. Either collate the recorded
encodings, `encoding.collate([out.initial.encoding, *out.obs[:-1]])`, or encode the rows of
`seen = out.observed(rows)`, where `rows` picks a minibatch (only its rows are copied): pass
`**rl.encode_inputs(encoder, seen.inputs)` for the inputs of a relation definition and the [previous
states](#observations-that-compare-the-goals-with-the-previous-state), `goals=(seen.goal_pos, seen.goal_neg)` with
`goals=True`, and the expansion of the rows as `actions=` when the observations hold actions. A suite's rows are encoded
by a [`SuiteEncoder`](encoding.md#several-domains-and-resident-datasets).

The actor-critic below scores the first 64 successors from the number of tuples of each relation. It computes returns
that continue from the values of truncated states and of the last observation, and takes one policy gradient step per
rollout:

```python needs-torch
from pathlib import Path

import mymyr
import torch
from mymyr import encoding, rl
from mymyr.rl.torch import BatchedEnv
from torch import nn

data = Path("tests/data/pddl/blocks")
problems = ("probBLOCKS-8-0.pddl", "smedium.pddl")
table = rl.TaskTable([mymyr.Task.from_pddl(data / "domain.pddl", data / p, atoms="dense") for p in problems])
encoder = encoding.FlatRelationEncoder(table)


class ActorCritic(nn.Module):
    def __init__(self, relations, width=64, actions=64):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(relations, width), nn.Tanh())
        self.pick, self.value = nn.Linear(width, actions), nn.Linear(width, 1)

    def forward(self, batch):
        hidden = self.body(torch.log1p(torch.as_tensor(batch.relation_counts).float()))
        return self.pick(hidden), self.value(hidden).squeeze(1)

    def act(self, env, obs):
        logits, value = self(obs.encoding)
        scores = log_probs(logits, obs.count)
        action = (scores - torch.rand_like(scores).log().neg().log()).argmax(1)  # a sample of the softmax
        return action, {"log_prob": scores.gather(1, action[:, None]).squeeze(1), "value": value}

    def critic(self, env, obs):
        return self(obs.encoding)[1]


def log_probs(logits, count):
    """The log-softmax over the ``count`` successors of each row."""
    legal = torch.arange(logits.shape[1], device=logits.device) < count[:, None]
    return logits.masked_fill(~legal, -1e9).log_softmax(1)


def returns(out, reached, discount=0.99):
    future, steps = out.bootstrap, []
    for k in reversed(range(len(out.reward))):
        ended = torch.where(out.truncated[k], reached[k], 0)  # nothing follows a goal or a dead end
        future = out.reward[k] + discount * torch.where(out.terminated[k] | out.truncated[k], ended, future)
        steps.append(future)
    return torch.stack(steps[::-1])


K, N = 8, 16
env = BatchedEnv(table, N, seed=0, max_steps=6, observation=encoder)
net = ActorCritic(encoder.schema.num_relations)
optimizer = torch.optim.Adam(net.parameters(), lr=1e-3)
for update in range(3):
    out = env.rollout(K, net.act, final=True, bootstrap=net.critic)
    with torch.no_grad():
        reached = net(encoding.collate(out.final_obs))[1].reshape(K, N)  # the states before an autoreset
    target = returns(out, reached).flatten()
    batch = encoding.collate([out.initial.encoding, *out.obs[:-1]])  # what the policy saw: K * N graphs
    logits, value = net(batch)
    chosen = log_probs(logits, out.observed().count).gather(1, out.action.flatten()[:, None]).squeeze(1)
    advantage = target - out.extras["value"].flatten()
    loss = (value - target).square().mean() - (chosen * advantage).mean()
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

# without recorded observations: encode a minibatch of the rows
out = env.rollout(K, net.act, record_obs=False)
rows = torch.randperm(K * N)[:32]
seen = out.observed(rows)
logits, value = net(encoder.encode(seen.states, seen.task_ids))
assert out.obs is None and torch.allclose(value, out.extras["value"].flatten()[rows], atol=1e-5)
```

**In JAX** `Env.rollout(key, state, steps, policy)` is a `lax.scan`: `(state, Rollout)`, with the same field names.
Three things follow from JAX. The policy is called as `policy(obs, key)` with a key of its own for each step,
`jax.random.fold_in(key, k)`: give each rollout of a random policy a new key. The observations, which need
`obs_capacities`, are one batch whose arrays lead with the steps, `rollout.obs.relation_counts[k]`, instead of a tuple
of batches. And the function that calls it is the one to compile:

```python needs-jax
import jax
import jax.numpy as jnp
from mymyr import encoding, rl
from mymyr.rl.jax import Env, EpisodeStats

data = Path("tests/data/pddl/blocks")
blocks = rl.TaskTable.from_pddl(data / "domain.pddl", [data / "smedium.pddl"])
jax_encoder = encoding.FlatRelationEncoder(blocks)
jax_env = Env(blocks, device="cpu", max_steps=6, observation=jax_encoder,
              obs_capacities=dict(entities=1 << 12, args=1 << 14))
weights = jnp.zeros((jax_encoder.schema.num_relations, 32))


def act(weights, obs, key):
    logits = jnp.log1p(obs.encoding.relation_counts) @ weights
    logits = jnp.where(jnp.arange(32) < obs.count[:, None], logits, -jnp.inf)
    action = jax.random.categorical(key, logits)
    return action, {"log_prob": jnp.take_along_axis(jax.nn.log_softmax(logits), action[:, None], 1)[:, 0]}


@jax.jit
def collect(weights, key, state, stats):
    state, out = jax_env.rollout(key, state, 16, lambda obs, key: act(weights, obs, key))
    return state, out, stats.update(out)


state, _ = jax_env.reset(0, 8)
stats = EpisodeStats(jax_env.num_instances)
for key in jax.random.split(jax.random.key(1), 3):
    state, out, stats = collect(weights, key, state, stats)
assert out.extras["log_prob"].shape == (16, 8) and not out.obs_sizes[:, 5].any()
assert stats.totals().episodes.sum() >= 8 * 48 // 6
```

**Captured rollouts.** `capture` needs an environment on the fast path (`env.capturable`; otherwise the `ValueError`
names the reason, and `rollout` still runs), `obs_capacities` when it encodes observations, and a policy of torch
operations with fixed shapes that never wait for the device. Read the arrays of a batch as attributes
(`batch.relation_counts`): `as_dict()` and `sizes` read counts on the host.

- Building a capture calls the policy and `bootstrap` twice on the current observation to warm them up, then records.
  It steps nothing: the environments' tensors (counters, visited tables and provider buffers among them), an external
  input's arrays and torch's random number generators are afterwards what they were. State that the policy keeps for
  itself, such as a counter in a buffer of the module, is not put back.
- The graph reads the parameters where they are. An optimizer's in-place updates and `load_state_dict` act on the next
  replay; a parameter replaced by another tensor does not. Under `torch.autocast` the graph casts the weights again at
  every replay.
- Python values and branches of the policy, such as an exploration rate, a temperature or `module.training`, are
  recorded as they were at the capture: changing them later changes `rollout`, but no replay. Keep a schedule in a
  tensor on the device and write it in place (`epsilon.fill_(0.1)`) between replays. `set_seed` and
  `set_instance_weights` do so for the environments' seed and instance weights: the next replay reads the new ones.
- `replay()` returns the same tensors every time, and the next replay overwrites them: finish or copy what an update
  needs before it. `rollout` returns new tensors.
- Random numbers that the policy draws on the device come from torch's CUDA generator, as they do in `rollout`.
- Some CUDA kernels of torch add floating-point numbers in any order (`index_add_`, `scatter_add_`), so two runs of a
  network that uses them may differ in the last bits of its outputs, replayed or not.

```python skip-if-no-cuda needs-torch
gpu = torch.device("cuda", 0)
N = 1024
env = BatchedEnv(table, N, device=gpu, seed=0, max_steps=6, observation=encoder,
                 obs_capacities=dict(entities=1 << 16, args=1 << 18))
net = ActorCritic(encoder.schema.num_relations).to(gpu)
optimizer = torch.optim.Adam(net.parameters(), lr=1e-3)
graph = env.capture(K, net.act, record_obs=False, bootstrap=net.critic)
sizes = dict(graphs=2048, entities=1 << 17, args=1 << 19)  # of a minibatch
overflow = torch.zeros((), dtype=torch.bool, device=gpu)
for update in range(3):
    out = graph.replay()  # acts with the parameters of the last update
    target = returns(out, torch.zeros_like(out.reward)).flatten()  # a truncated episode ends here
    rows = torch.randint(K * N, (sizes["graphs"],), device=gpu)
    seen = out.observed(rows)
    batch = encoder.encode(seen.states, seen.task_ids, capacities=sizes)
    overflow |= out.obs_sizes[:, 5].any() | (batch.device_sizes[5] != 0)  # read after the loop: a read waits
    logits, value = net(batch)
    chosen = log_probs(logits, seen.count).gather(1, out.action.flatten()[rows, None]).squeeze(1)
    advantage = target[rows] - out.extras["value"].flatten()[rows]
    loss = (value - target[rows]).square().mean() - (chosen * advantage).mean()
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
assert not overflow  # every observation fitted, the policy's and the update's
```

## Evaluating a policy

`mymyr.rl.evaluate(table, policy, max_steps=...)` says how good a policy is on a set of instances: a Task, a TaskTable
or a TaskSuite. It runs **every pair (instance, episode) exactly once**, `episodes` of them per instance, in `num_envs`
environments (None: one per pair, at most 1024); pairs wait for a free environment. Sampling instances and stopping
after a number of finished episodes would instead count short episodes more often than long ones, and so give a success
rate that is off. A policy without randomness gets the same result whatever `num_envs` is.

```python
from pathlib import Path

import numpy as np
from mymyr import rl

test_set = Path("tests/data/pddl/blocks")
test_table = rl.TaskTable.from_pddl(test_set / "domain.pddl", [test_set / "smedium.pddl", test_set / "probBLOCKS-8-0.pddl"])


def last_action(pool, obs):
    return np.maximum(obs.count.astype(np.int64) - 1, 0)


report = rl.evaluate(test_table, last_action, max_steps=50, episodes=2)
print(report)
report.validate()  # replays the plans of the solved pairs
assert report.outcome.shape == report.steps.shape == report.cost.shape == (2, 2)
assert report.coverage == (report.outcome == rl.Outcome.GOAL).mean()
first_plan = report.plan(0)  # the actions of pair (0, 0)
scores = report.score(np.array([20.0, np.nan]))  # per instance, against known plan costs
assert scores.shape == (2,) and set(report.as_dict()) >= {"coverage", "mean_cost_solved", "seconds"}
```

**The policy** is that of the framework's rollout, and the environment options that change what it sees pass through:

| Call | Policy | Environments, their options |
|---|---|---|
| `mymyr.rl.evaluate` | `policy(pool, obs)`, `obs` a `PoolObservation` | `CpuEnvPool` |
| `mymyr.rl.torch.evaluate` | `policy(env, obs)`, as [`BatchedEnv.rollout`](#rollouts-with-a-policy) | `BatchedEnv` (`device=`) |
| `mymyr.rl.jax.evaluate` | `policy(obs, key)`, as `Env.rollout` | `Env` (`device=`) |

It returns the actions, indices into the successors, or `(actions, extras)`, whose extras are ignored; `None` is the
random policy of `seed`. With `actions="label"`, which all three take, it returns the labels
[`(schema, binding)`](#stepping-by-label), and there is no random policy. `observation` and `obs_actions` give the
policy encodings; the NumPy observation has the exact sizes, so `obs_capacities` is for torch and JAX. In JAX, encoded
observations need `obs_capacities`. An observation that exceeds them raises ValueError. The options that `evaluate`
chooses itself (`autoreset`, `sampler`, `task_ids`) are refused.

The NumPy loop and the other two take [`track_visited`](#revisit-avoidance): with `obs_actions` and an encoder that
lists targets, `obs.action_visited` marks the actions whose successor the episode has visited. For an
[external input](#rollout-inputs-of-relation-definitions), NumPy and torch read the arrays of `ExternalInput(value)`;
`mymyr.rl.jax.evaluate` takes them as `inputs=`, the same in every step, row `i` for environment `i`, whatever pair
that environment runs.

**The result**, an `Evaluation`, holds NumPy arrays `[instances, episodes]`: `outcome` ([`rl.Outcome`](#episode-records)),
`steps`, `returns` and `cost` (the sum of the episode's [action costs](#action-costs); `costs=False` for an objective
that environments refuse, which leaves NaN). The cost that the [searches](search.md) report for a plan also counts the
value of the metric or of `total-cost` in the initial state: `initial_cost[instance] + cost[instance, episode]`, where
`initial_cost` is float64 `[instances]`, 0 without such a value. A pair that starts in a goal is solved with an empty plan; dead ends and the
step limit `max_steps`, one or one per instance, end an episode as in the [episode records](#episode-records).

- `plan(instance, episode=0)`: the actions of the episode that moved. `validate()` replays the plan of every solved pair
  with [`search.validate_plan`](search.md#validating-plans) and raises if one is not valid or costs something else than
  `initial_cost + cost` says, to float32 precision.
- `coverage`, the fraction of solved pairs; `solved`, per instance whether any episode solved it.
- `score(reference)`: the IPC satisficing score per instance. `reference` holds the cost of a known plan per instance
  as the searches report it, NaN where none is known, and the cost of a solved episode is `initial_cost + cost`. The
  best cost of an instance is the smallest of the reference and its solved episodes; a solved episode scores the best
  cost divided by its own (1 if its own is no larger to float32 precision, so also if both are 0), an unsolved one 0,
  and an instance the mean over its episodes. `score(reference).sum()` is the score of the set.
- `seconds`, `env_steps` (the steps of all episodes together), `str(result)` for a summary, `as_dict()` for logging;
  the result pickles.

**Parts.** `part=(r, R)`, which all three take (`Evaluator` too), runs one of `R` parts of the evaluation, for example
one in each of `R` processes: the pairs whose number `instance * episodes + episode` is `r` modulo `R`. The parts are
interleaved because instances are often sorted by size. `rl.Evaluation.merge(parts)` joins the results of all parts to
the result of one evaluation:

```python
parts = [rl.evaluate(test_table, last_action, max_steps=50, episodes=2, part=(r, 3)) for r in range(3)]
merged = rl.Evaluation.merge(parts)
assert np.array_equal(merged.outcome, report.outcome) and merged.plan(0) == report.plan(0)
```

- A policy without randomness gets the same result in parts as at once, on any backend.
- The random policy of part `r` draws with the env ids from `first_env + r * num_envs`, and so does a NumPy or torch
  policy that draws with `env.env_ids`. Every part takes as many environments as the largest (`num_envs=None`), so that
  the ids of the parts do not overlap. If you give `num_envs` or `first_env` for a policy that draws, give every part
  the same: with others the ids of two parts can overlap, their episodes repeat each other, and `merge` does not notice.
- A JAX policy draws from the key that it gets. The key of step `t` is `fold_in(key(seed), t)`, and in part `r` of
  `R > 1` parts `fold_in(fold_in(key(seed), t), r)`, so that no two parts draw the same noise.
- The result of a part has the arrays of all pairs, with `Outcome.ONGOING`, no steps and the cost NaN for the pairs of
  other parts, and `part == (r, R)`. Its `coverage`, `score` and `as_dict()` count its own pairs only: the coverage of
  a part without pairs is NaN, and so is the score of an instance without a pair in the part. A part's score takes the
  best cost from its own episodes, so merge before you score.
- With more parts than pairs some parts are empty, which is no error.
- A result holds its table and pickles it, which for a large suite is hundreds of megabytes. `part.without_table()` is
  the part without it, to send to another process; `rl.Evaluation.merge(parts, table=test_table)` puts the table back.
- `merge` raises ValueError for a missing or repeated part, for parts of different tables, `episodes`, `max_steps`,
  `costs`, `seed` or environment options, and for a `table=` that is not theirs.

**Waits.** `mymyr.rl.torch.evaluate` and `mymyr.rl.jax.evaluate` take `chunk` steps at a time (32) without a
[host wait](cuda.md#host-waits) of their own and then read the device once, to record the steps and see whether all
pairs have ended; at most `chunk - 1` steps run past the last end. In JAX the chunk is one function, which every call
of `evaluate` compiles and an [`Evaluator`](#evaluating-during-training-in-jax) compiles once. Encodings without
`obs_capacities` (torch) and tables whose steps wait anyway still wait in every step. At the end both read the
environments' errors (`check_errors()`), one more wait: a step on a device only marks a numeric value that is not an
int32 (i32 storage), and the evaluation raises `OverflowError` for it.

```python needs-torch
from pathlib import Path

from mymyr import rl
from mymyr.rl.torch import evaluate

test_set = Path("tests/data/pddl/blocks")
test_table = rl.TaskTable.from_pddl(test_set / "domain.pddl", [test_set / "smedium.pddl"])
report = evaluate(test_table, lambda env, obs: (obs.count - 1).clamp(min=0).long(), max_steps=20, chunk=8)
assert report.outcome.shape == (1, 1)
```

```python needs-jax
from pathlib import Path

import jax.numpy as jnp
from mymyr import rl
from mymyr.rl.jax import evaluate

test_set = Path("tests/data/pddl/blocks")
test_table = rl.TaskTable.from_pddl(test_set / "domain.pddl", [test_set / "smedium.pddl"])
report = evaluate(test_table, lambda obs, key: jnp.maximum(obs.count.astype(jnp.int32) - 1, 0), max_steps=20,
                  device="cpu")
assert report.outcome.shape == (1, 1)
```

### Evaluating during training in JAX

`mymyr.rl.jax.Evaluator(table, policy, max_steps=..., ...)` is `evaluate` built once and called often. It takes the
arguments of `evaluate` without `seed` and `inputs`, makes its environments, and its policy gets the parameters of the
call: `policy(params, obs, key)`, where `params` is any pytree that a jitted function takes. `evaluator(params, *,
seed=0, inputs=None)` returns the `Evaluation` that `evaluate` gives for `lambda obs, key: policy(params, obs, key)`.
The first call compiles the chunk of steps; later calls with parameters of the same structure, shapes and dtypes compile
nothing. JAX traces the policy's Python code at the first call, so whatever changes between calls belongs in `params`.

Without `device=` the environments are on JAX's default device, a GPU where there is one and else the CPU:

```python needs-jax
from pathlib import Path

import jax
import jax.numpy as jnp
from mymyr import rl
from mymyr.rl.jax import Evaluator

test_set = Path("tests/data/pddl/blocks")
test_table = rl.TaskTable.from_pddl(test_set / "domain.pddl", [test_set / "smedium.pddl"])


def policy(params, obs, key):
    """The successor with the highest weight; here a weight per position in the list of successors."""
    weights = params["weights"]
    scores = jnp.where(jnp.arange(weights.shape[0]) < obs.count[:, None], weights, -jnp.inf)
    return scores.argmax(axis=1).astype(jnp.int32)


evaluator = Evaluator(test_table, policy, max_steps=20, episodes=2)
for update in range(3):  # your training loop, with an evaluation now and then
    params = {"weights": jax.random.normal(jax.random.key(update), (64,))}
    report = evaluator(params)  # the first call compiles, the others run
    assert report.outcome.shape == (1, 2) and 0.0 <= report.coverage <= 1.0
```

## Searches in a batch

`rl.BatchSearch(table, "beam" | "gbfs" | "astar", searches=B, ...)` runs B searches at once on the host and calls a
function once per step for the values of all of them: heuristic values of new states, or action values or
log-probabilities over the successors of the expanded states, with the encodings of an observation encoder.
`mymyr.rl.torch.BatchSearch` is the same with torch tensors, on the CPU or on a GPU, where a step waits for nothing and
`capture` runs steps as one CUDA graph. `mymyr.rl.jax.BatchSearch` is the same as functions of a state, with JAX arrays
on the CPU or on a GPU: `init`, `step`, `run` (a `lax.while_loop`, or a `lax.scan` of `max_steps` steps) and `result`,
inside `jax.jit` too. See [`search.md`](search.md#searches-in-a-batch).

## Lookahead with IW(1)

`rl.IwLookahead(table, searches=B, max_nodes=N)` grows B trees at once, one from each given state, so that a policy can
choose a state several actions ahead. A tree is that of IW(1), breadth first: a successor whose state has no atom that
some node of the tree has not had yet is not expanded. Each tree is the one of
`search.iw(max_width=1, tree="nodes")` from its start (`root_successors=False`: of `search.iw_pass(1)`), node for node,
on every backend. `mymyr.rl.torch.IwLookahead` and `mymyr.rl.jax.IwLookahead` are the same with torch tensors and JAX
arrays, on the CPU or a CUDA device, where a lookahead of a fixed number of `steps` waits for nothing. See
[`search.md`](search.md#lookaheads-with-iw1) for the arguments and the statuses.

A call returns `rl.IwTrees`, B trees of N rows with the states, the parent and the action of every node:

- `trees.paths(node, T)` is the actions from each start to the node `node[i]` of its tree, the arguments of
  [`step_path`](#stepping-along-a-path);
- `trees.horizon()` (NumPy, torch) is the trees as the view of a [horizon encoder](encoding.md), in which graph i is tree
  i and its node k the tree's node k; `trees.tree()` (JAX) is the `tree` input of such an encoder under `jit`.

The whole loop: a lookahead from the states of the environments, the encoding of the trees, a network that scores the
nodes, a chosen node per environment and `step_path` along the path to it. With torch it is one CUDA graph, and the
loop that replays it waits for nothing:

```python needs-torch skip-if-no-cuda
import torch
import mymyr.cuda
from mymyr import encoding, rl
from mymyr.rl.torch import BatchedEnv, IwLookahead

blocks = rl.TaskTable.from_pddl("tests/data/pddl/blocks/domain.pddl", ["tests/data/pddl/blocks/probBLOCKS-8-0.pddl"])
B, N, T = 16, 64, 8  # environments, nodes per tree, the longest path
env = BatchedEnv(blocks, B, device="cuda", seed=0, max_steps=200)
env.reset()
look = IwLookahead(blocks, searches=B, max_nodes=N, max_depth=T, device="cuda")
encoder = encoding.FlatHorizonEncoder(blocks, horizon_mode="full")
capacities = {"graphs": B, "entities": B * (N + 32), "args": 96 * B * N, "targets": B * N}
weights = torch.tensor([1.0, 0.125], device="cuda")  # stands for the parameters of a network


def choose_and_step():
    trees = look(env.states, env.task_ids, steps=N)  # N steps: every step here has room for all trees
    batch = encoder.encode(trees.horizon(), capacities=capacities)
    # a score per target; the targets are the state entities, and their entity_ref is the node of the tree
    entities = batch.entity_ref.shape[0]
    args = batch.relation_args.long().clamp(0, entities - 1)
    degree = torch.zeros(entities, device="cuda").index_add_(0, args, torch.ones(args.shape[0], device="cuda"))
    targets = batch.target_entity.long().clamp(0, entities - 1)
    nodes = batch.entity_ref[targets]
    scores = torch.where(nodes > 0, degree[targets] * weights[0] + nodes * weights[1], -torch.inf)  # not the root
    best = rl.segment_argmax(scores, batch.target_offsets)  # -1: a tree of the root alone
    chosen = torch.where(best >= 0, nodes[(batch.target_offsets[:-1] + best.clamp(min=0)).long()], -1)
    path = trees.paths(chosen, T)
    return env.step_path(path.schema, path.binding, path.index, path.length), batch


# one run on the stream of the capture sizes the buffers
stream = torch.cuda.Stream()
stream.wait_stream(torch.cuda.current_stream())
with torch.cuda.stream(stream):
    choose_and_step()
torch.cuda.current_stream().wait_stream(stream)
env.reset()

stream.wait_stream(torch.cuda.current_stream())
graph = torch.cuda.CUDAGraph()
with torch.cuda.graph(graph, stream=stream):
    taken, batch = choose_and_step()
torch.cuda.current_stream().wait_stream(stream)

with mymyr.cuda.sync_debug_mode("error"):
    for _ in range(4):
        graph.replay()
assert not batch.sizes["capacity_overflow"]
assert (taken.steps > 0).all()
```

With JAX the loop is one `lax.scan`, on the CPU or a GPU. A compiled function takes the trees as padded rows,
`trees.tree()`, and the capacities of the definition's node sets:

```python needs-jax
import jax
import jax.numpy as jnp
from mymyr import encoding, rl
from mymyr.encoding import jax as encoding_jax
from mymyr.rl.jax import Env, IwLookahead

blocks = rl.TaskTable.from_pddl("tests/data/pddl/blocks/domain.pddl", ["tests/data/pddl/blocks/probBLOCKS-8-0.pddl"])
B, N, T = 4, 32, 8
planning = Env(blocks, device="cpu", max_steps=200)
state, _ = planning.reset(0, B)
look = IwLookahead(blocks, searches=B, max_nodes=N, max_depth=T, device="cpu")
encoder = encoding.FlatHorizonEncoder(blocks, horizon_mode="full")
capacities = {"graphs": B, "entities": B * (N + 32), "args": 96 * B * N, "targets": B * N,
              "collections": {"tree": B * N}}


def choose_and_step(state, _):
    trees = look(state.states, state.task_ids, steps=N)
    batch = encoding_jax.encode(encoder, task_ids=trees.task_ids, inputs={"tree": trees.tree()},
                                capacities=capacities)
    entities = batch.entity_ref.shape[0]
    args = jnp.clip(batch.relation_args, 0, entities - 1)
    degree = jnp.zeros(entities).at[args].add(1.0)
    targets = jnp.clip(batch.target_entity, 0, entities - 1)
    nodes = batch.entity_ref[targets]
    scores = jnp.where(nodes > 0, degree[targets] + 0.125 * nodes, -jnp.inf)
    best = rl.segment_argmax(scores, batch.target_offsets)
    chosen = jnp.where(best >= 0, nodes[batch.target_offsets[:-1] + jnp.maximum(best, 0)], -1)
    path = trees.paths(chosen, T)
    return planning.step_path(state, path.schema, path.binding, path.index, path.length)


state, taken = jax.jit(lambda s: jax.lax.scan(choose_and_step, s, None, length=2))(state)
assert (taken.steps > 0).all()
```

## Policy helpers over action sets

The states of a batch have different numbers of actions, so a policy's scores are one flat array with CSR offsets, as
expansions (`expansion.offsets`) and encodings (`batch.target_offsets`) give them: state `g` owns
`scores[offsets[g]:offsets[g + 1]]`. The helpers work on such arrays without padding them. They take NumPy arrays,
torch tensors on any device and JAX arrays, and return arrays of the same framework and device:

| Function | Result |
| --- | --- |
| `rl.segment_max(values, offsets)` | the largest value of each segment `[G]`, `-inf` for an empty one |
| `rl.segment_logsumexp(values, offsets)` | `log(sum(exp(values)))` `[G]`, `-inf` for an empty one |
| `rl.segment_log_softmax(values, offsets)` | log-probabilities `[T]` of the softmax over each segment |
| `rl.segment_entropy(logits, offsets)` | the entropy of that softmax in nats `[G]`, 0 for an empty segment |
| `rl.segment_argmax(values, offsets)` | the position of the largest value within its segment `[G]`: the lowest on ties |
| `rl.segment_topk(values, offsets, k)` | `(values, index)`, both `[G, k]`, in descending order, ties by position |
| `rl.segment_sample(logits, offsets, *, seed, env_ids, draws)` | one draw per segment from its softmax `[G]` |
| `rl.segment_improve(logits, q, offsets, visits=None, value=None)` | the [improved policy](#improved-policies), log-probabilities `[T]` |
| `rl.segment_take(values, offsets, index, fill=0)` | the entries at such positions `[G]`, `fill` where there is none |
| `rl.segment_unique(keys, offsets)` | `(index, mask)`, both `[T]`: the first entry with the same key, and the entries that are the first ([Equivalent actions](#equivalent-actions)) |
| `rl.segment_pad(offsets, width, *, size=None)` | `(index, mask, overflow)`: the segments as rows of `width` slots |
| `rl.gae(rewards, values, terminated, truncated, final_values, *, gamma, lam)` | `(advantages, returns)`, both `[K, N]` |
| `rl.popcount(x)` | the number of set bits of each integer |

```python
from pathlib import Path

import numpy as np

import mymyr
from mymyr import rl

data = Path("tests/data/pddl/blocks")
blocks = mymyr.Task.from_pddl(data / "domain.pddl", data / "probBLOCKS-8-0.pddl")
schema_score = np.linspace(0, 1, len(rl.as_table(blocks).schema_names), dtype=np.float32)   # the "model"
blocks_pool = rl.CpuEnvPool(blocks, num_envs=4, seed=0, max_steps=20)
step = blocks_pool.reset()
for t in range(8):
    expansion = rl.expand(blocks, step.states)
    scores, offsets = schema_score[expansion.schema], np.asarray(expansion.offsets)
    ids = blocks_pool.env_ids[step.env_ids]  # of the batch's rows
    action = rl.segment_sample(scores, offsets, seed=0, env_ids=ids, draws=np.full(4, t))
    step = blocks_pool.step(step.env_ids, action)
log_p = rl.segment_log_softmax(scores, offsets)
print(rl.segment_take(log_p, offsets, action), rl.segment_entropy(scores, offsets), rl.segment_argmax(scores, offsets))
```

**Indices.** An index is the position within the segment, so over the rows of an expansion it is the action that `step`
takes. It is -1 where there is nothing to choose: a segment that is empty or all `-inf`. Indices are int64 (JAX without
x64: int32). Read the entries they name with `segment_take`: `values` `[T, ...]` are any flat arrays over the same
offsets (log-probabilities, labels, embeddings) and an index `[G]` gives `[G, ...]`, one `[G, K]` of `segment_topk`
`[G, K, ...]`. Where a segment has no such entry it returns `fill` and passes no gradient. Do not index the flat arrays
with `offsets[g] + index[g]` instead: for a state without actions this is an entry of another state or lies past the
end.

**States without actions.** An environment observes them where a dead end does not end the episode
(`dead_end_terminal=False` or `dead_end="none"`), with `autoreset=False`, and at the start of an instance whose initial
state has no action. `step` does not move such a row whatever action it gets, and does not mark it `invalid`; it marks a
-1 only where the state has actions. So find the rows without a choice by `action < 0`, not by `step.invalid`.

**Masks and padding.** A logit of `-inf` masks its entry: its log-probability is `-inf`, it adds nothing to the entropy
or a gradient, and no index names it. Entries outside every segment, such as the unused tail of a bounded expansion or
encoding, are ignored whatever they hold, NaN included; their log-probability is `-inf`. Offsets past the end of the
values, which an overflowed expansion has, are cut to it. A NaN inside a segment makes the segment's floats NaN and its
`segment_argmax` and `segment_sample` -1; it does not reach other segments. float16 and bfloat16 scores are normalized
in float32, which is what the normalizing functions return for them.

**Equality.** Indices are equal in every framework and on every device for equal scores. Floats agree up to rounding.

**Gradients.** `segment_max`, `segment_logsumexp`, `segment_log_softmax`, `segment_entropy`, the values of
`segment_topk` and `gae` are differentiable in torch and JAX; entries that share a segment's maximum share its gradient
equally. Torch gives first derivatives. Masked entries, empty segments and padding have zero gradients, never NaN.

**Devices.** On CUDA no helper waits for the device, forward or backward; arguments that are Python numbers (`k`,
`width`, `size`, `fill`, `gamma`, `lam`, `visit_offset`, `value_scale`) are therefore refused as arrays. The helpers are
compositions of ordinary torch operations, so they trace under `torch.compile(fullgraph=True)`, with dynamic numbers of
entries and environments too, capture with `torch.cuda.graph` and in the policy of a captured rollout, and replay with
new contents. In JAX they are pure functions for `jit`, `vmap` and `scan`.

### Equivalent actions

Picking up one of five balls that lie in the same room is one decision, not five. `segment_unique` finds such repetitions
in an action set, given a key per action: its `mask` keeps the first action with each key, and its `index` says for
every action which one stands for it. The colours of the [Weisfeiler-Leman hierarchy](wl.md) are such keys, for the
encoding that the policy reads:

```python
from mymyr import encoding
from mymyr.encoding import wl

data = Path("tests/data/pddl/gripper")
gripper = mymyr.Task.from_pddl(data / "domain.pddl", data / "p02.pddl")
policy_encoder = encoding.FlatRelationEncoder(gripper, targets=("action",))


def merged(batch):
    """The action targets of a batch without those that repeat another one of their graph."""
    colors = wl.stable(batch, tuples=False).entity
    return rl.segment_unique(colors[batch.target_entity], batch.target_offsets)


states = [gripper.initial_state, *gripper.successor_states(gripper.initial_state)]
batch = policy_encoder.encode(states, actions=True)
unique = merged(batch)
print(int(unique.mask.sum()), "of", len(unique.mask), "actions differ")
logits = np.zeros(len(unique.mask), np.float32)                             # the "model"
logits[~unique.mask] = -np.inf
print(np.exp(rl.segment_log_softmax(logits, batch.target_offsets)))

taught = np.zeros(len(states), np.int64)                                    # a teacher's actions, as step takes them
slot = encoding.target_of_action(batch, taught)
slot = rl.segment_take(unique.index, batch.target_offsets, slot, fill=-1)   # the target that stands for each of them
taught = encoding.action_of_target(batch, slot)                             # and as an action again
```

- **Policies.** Mask the logits before the draw, the log-probability and the entropy alike: the entropy then counts
  decisions and not names. An action from elsewhere, the one of a teacher for example, is trained as the action that
  stands for it. The positions here are those of the targets, which are not in the order of the successors:
  [`target_of_action` and `action_of_target`](encoding.md#targets-actions-and-rows) translate, as above.
- **Searches.** A `BatchSearch` with `scores="policy"` takes no action of log-probability `-inf`, so a mask prunes it.
  Mask the logits before the softmax, so that the action that stands for others gets their share too:

  ```python
  def distinct_actions(b):
      logits = np.zeros(len(b.obs.target_entity), np.float32)               # the "model"
      logits[~merged(b.obs).mask] = -np.inf
      return rl.segment_log_softmax(b.scores_of_targets(logits), b.actions.offsets)


  found = rl.BatchSearch(gripper, "beam", searches=1, width=64, max_states=2000, scores="policy",
                         observation=policy_encoder).run(distinct_actions)
  assert (found.status == found.SOLVED).all()
  ```

- **Other keys.** `wl.stable(...).graph` of the encoded successors, with the offsets of the expansion, merges the actions
  whose successors the refinement does not tell apart, at the price of a graph per successor. The successor rows
  themselves (`rl.segment_unique(expansion.succ, expansion.offsets)`) merge those that lead to the same state. Such
  actions can have different costs, and the first one is kept, not the cheapest.

**Equal colours are no proof that two actions are equally good.** The refinement does not tell them apart, but one of the
two may be cheaper or lead closer to the goal, and the mask can remove just that one. So a search with it is neither
complete nor optimal in general. Check first what the encoding leaves out:

- Static numeric functions and action costs are in no preset encoding. If roads have different lengths, or trucks
  different capacities, the actions over them can still have one colour.
- [Constants of the domain](wl.md#what-a-colour-sees) look like any other object. Mark them if an action schema or an
  axiom names one: with `constant_labels=True` and the `'simple'` output, or with a relation of a definition.

`k=2` tells more actions apart, and `wl.hierarchy(batches, labels, of="target")` says on solved tasks whether equal
colours ever have different labels.

`wl.stable` and `segment_unique` run on tensors and JAX arrays too, in captured rollouts, under `torch.compile` and in
`jit`. There a graph that is too large for the refinement raises no error: its colours are 0, so that all its actions
seem equal, and the [`status`](wl.md#tensors-and-devices) of the colours is not 0. Check it, or keep the actions without
a colour: `unique.mask | ((keys == 0) & (unique.index >= 0))`, in JAX with `(keys == 0).all(-1)`.

`wl.refine(batch, L)` runs `L` rounds and no more. The last row of its entity colours merges what a policy with `L`
layers cannot tell apart, if its layers start from the roles of the entities and its head reads the entity of the action
alone. [Other networks](wl.md#which-call-for-which-network) see more, and need another round or another colour.

### Sampling actions

`segment_sample` draws with the counter-based generator of the environments (Philox-4x32-10): the random bits of row
`g` are a function of `seed`, `env_ids[g]` and `draws[g]` alone. So a rollout does not depend on how environments are
batched or on which device they run, and it can be replayed from any step. Pass the environments' own values:
`BatchedEnv.seed`, `BatchedEnv.env_ids` as the ids (`first_env + i`) and `BatchedEnv.draws` as the counters (JAX: the
key, `EnvState.env_ids` and `EnvState.draws`). `CpuEnvPool.env_ids` and the gym `VectorEnv.env_ids` are the ids of
their environments; a batch of a pool holds its environments in the order of `batch.env_ids`, so the ids of its rows
are `pool.env_ids[batch.env_ids]`. Rows numbered from 0 (`arange(N)`) repeat the draws of other processes that hold
other rows of the same batch ([Several GPUs](#several-gpus)). Every step advances the counters, so the next draw is a
new one. The draws are for a purpose of their own: they share no bits with the random policy, relabels or resets of
environments with the same seed. Two draws at equal counters are equal; a policy that samples twice per step needs a
second seed.

The seed is an int or, in torch, an int64 tensor `[]` on the device of the logits. A captured rollout and a compiled
function keep an int as it was when they were made. They read a tensor on every run, without waiting for it.
`BatchedEnv.seed` is such a tensor and `set_seed` changes it in place, so a captured policy that samples with it draws
with the new seed from the next replay on, as the random policy does. For a second stream derive a tensor from it, such
as `env.seed ^ 1`.

The drawn entry comes from integer cumulative weights, not from noise added to the logits, which is what makes it equal
everywhere. An entry's probability is its softmax probability up to the rounding of a float32; an entry whose logit is
more than about 21.5 below the largest of its segment has a weight below one unit and is never drawn.

`mymyr.rl.torch.rng.block(seed, env, draw, purpose)` gives the generator's words as torch tensors for draws of your own,
on the device of its arguments and without waiting. `env` and `draw` are integer tensors that broadcast, `seed` is an int
or a tensor as above. `mymyr.rl.jax.rng.block` is its counterpart. The purpose says what is drawn: mymyr keeps those
whose low byte is 0 (the random policy's successors, `PURPOSE_SUCCESSOR`), 1 (hindsight relabels, `PURPOSE_HER`), 2
(lifted goal templates), 3 (`segment_sample`, `PURPOSE_POLICY`), 4 (tree search) or 5 (the outcomes of probabilistic
tasks, `PURPOSE_OUTCOME`). Draws of your own take a purpose from 6 to 255; with one of mymyr's and the environments'
seed and counters they would repeat its bits.

An actor-critic update in torch, with a value from the number of goal atoms that hold:

```python needs-torch
import torch

from mymyr.rl.torch import BatchedEnv

envs = 16
actor_env = BatchedEnv(blocks, envs, seed=0, max_steps=6)
goal = torch.as_tensor(np.array(rl.goal_masks(blocks)[0]).view(np.int64))
schema_logit, value_head = torch.nn.Embedding(len(schema_score), 1), torch.nn.Linear(1, 1)


def state_value(states):
    return value_head(rl.popcount(states & goal).sum(-1, keepdim=True).float()).squeeze(-1)


record = []
for _ in range(8):
    states = actor_env.states.clone()
    rows = rl.expand(blocks, states)
    logits = schema_logit(rows.schema.long()).squeeze(-1)
    action = rl.segment_sample(logits, rows.offsets, seed=actor_env.seed, env_ids=actor_env.env_ids,
                               draws=actor_env.draws)
    taken = rl.segment_take(rl.segment_log_softmax(logits, rows.offsets), rows.offsets, action)
    step = actor_env.step(action)
    record.append((step.reward, state_value(states), step.terminated, step.truncated, state_value(step.final_states),
                   taken, rl.segment_entropy(logits, rows.offsets)))
rewards, values, terminated, truncated, final_values, taken, entropy = map(torch.stack, zip(*record))
with torch.no_grad():
    advantages, returns = rl.gae(rewards, values, terminated, truncated, final_values, gamma=0.99, lam=0.95)
loss = (returns - values).square().mean() - (advantages * taken).mean() - 0.01 * entropy.mean()
loss.backward()
print(loss.item(), schema_logit.weight.grad.squeeze(-1))
```

`gae` takes the rows of a rollout whose environments restart within the step. `values[t]` are the values of the states
that step `t` started from and `final_values[t]` those of the states it reached, before the autoreset. A terminated step
bootstraps from nothing and a truncated one from its final value; any other step continues with `values[t + 1]`, and the
last row with its final value. So `final_values` is read only where `truncated` is set and in the last row; the other
entries may hold anything.

The scores of an encoding's action targets are segments of `target_offsets`. The drawn target is an action entity, whose
`entity_ref` is the action to step with:

```python needs-torch
from mymyr import encoding

target_encoder = encoding.FlatRelationEncoder(blocks, targets=("action",))
target_env = BatchedEnv(blocks, 8, seed=0, observation=target_encoder, obs_actions=True)
arrays = target_env.observation().encoding.as_dict("torch")
target_offsets, target_entity = arrays["target_offsets"], arrays["target_entity"]
target_scores = torch.zeros(len(target_entity))                                               # one score per target
slot = rl.segment_sample(target_scores, target_offsets, seed=target_env.seed, env_ids=target_env.env_ids,
                         draws=target_env.draws)
entity_action = arrays["entity_ref"][target_entity]                                          # of each target
step = target_env.step(rl.segment_take(entity_action, target_offsets, slot, fill=-1).long())
assert not step.invalid.any()
```

In JAX the same functions run inside a jitted step (the [actor loop](#encoded-observations) is one), and draw what NumPy
and torch draw:

```python needs-jax
import jax
import jax.numpy as jnp

drawn = jax.jit(rl.segment_sample)(jnp.asarray(scores), jnp.asarray(offsets), seed=jax.random.key(0),
                                   env_ids=jnp.arange(4), draws=jnp.full(4, 7))
expected = rl.segment_sample(scores, offsets, seed=0, env_ids=np.arange(4), draws=np.full(4, 7))
assert np.array_equal(drawn, expected)
```

### Improved policies

`rl.segment_improve(logits, q, offsets, visits=None, value=None, *, visit_offset=50.0, value_scale=0.1)` is the improved
policy of Gumbel MuZero (Danihelka, Guez, Schrittwieser, Silver,
[Policy improvement by planning with Gumbel](https://openreview.net/forum?id=bERaNdoegnO), ICLR 2022) over ragged action
sets. From the prior policy's `logits` `[T]` and a value `q` `[T]` of every action it returns the log-probabilities
`[T]` of `softmax(logits + sigma(completed_q))` in each segment:

- `visits` `[T]` (int32 or int64) says how often an action was tried, None once each; a negative count counts as 0. With
  `visits`, `value` `[G]` is the value of each state itself: an action without a visit is completed with the mixed
  value, `value` and the mean `q` of the visited actions weighted by their prior probabilities, in the ratio 1 to the
  number of the state's visits (equation 33). Its own `q` is not read.
- The completed values of a state are scaled to [0, 1] by their smallest and largest. Where these differ by at most
  `2**-16` of the larger magnitude, all count as equal, so that equal values leave the prior as it is. Where `q` or
  `value` is half precision, as networks under autocast return them, the share is one unit in the last place of that
  type (`2**-10` for float16, `2**-7` for bfloat16); compute them in float32 to keep finer differences.
- `sigma` multiplies the scaled values by `(visit_offset + the state's largest visit count) * value_scale`. The defaults
  are those of mctx and of the paper's Atari experiments. For Go and chess the paper uses `value_scale=1.0`, which
  trusts `q` more against the prior.
- An entry with a logit of `-inf` stays masked: neither its `q` nor its visits are read. A NaN or an infinity that is
  read (a logit of NaN or `+inf`, a `q` or `value` that is not finite) makes its segment NaN, so give the `q` of a
  dead end a finite value, not `-inf`.

The result is a training target without a gradient, in the widest dtype of `logits`, `q` and `value` (at least float32).
It takes the arrays of all three frameworks, waits for nothing, captures, compiles and jits like the other helpers.
Frameworks agree up to rounding, which the scaling enlarges where the values of a state lie close together.

**One step of lookahead.** Because the model is exact, `q` needs no tree: expand every state, value all successors in one
forward pass, and improve the policy. An action drawn from the improved policy is distributed as the one that Gumbel
MuZero takes when it has tried every action once, and the improved policy is the target of the policy's training (the value's target is
what an actor-critic update takes, such as the returns of [`gae`](#policy-helpers-over-action-sets)). Use it when a
network call over all successors of all states is affordable, a graph per successor, and one step of lookahead is
enough. It sees no further than the successors, so where the value function cannot tell them apart the policy stays
the prior, and nothing keeps it from walking back and forth: draw actions rather than take the best one, or give
successors that the episode has [visited](#revisit-avoidance) a logit of `-inf`.

With the rewards of the environments, `q` is

- `step_reward + goal_reward` for a successor that is a goal,
- `step_reward + dead_end_reward` for a dead end, a successor without actions that is no goal, where dead ends end the
  episode (the default),
- `step_reward + gamma * value` for any other.

Do not leave a dead end to the value function: the episode ends there, so training never fits its value, and the
target can then lead the policy into it. [`rl.applicable_schemas`](#action-masks-without-an-expansion) finds them
without a second expansion: a state has no action when no schema is true. It still matches every schema against every
successor. A captured or compiled step calls `mymyr.rl.torch.applicable_schemas` or
`mymyr.rl.jax.applicable_schemas` [on the device](#action-masks-and-label-steps-on-the-device) instead. Where dead ends
do not end the episode (`dead_end_terminal=False`), add `gamma * value` to their `step_reward + dead_end_reward`.

Here a score by the schema stands for the policy, and `gamma` to the number of unsatisfied goal atoms for the value:

```python
table = rl.TaskTable([blocks])
gamma = 0.97


def value_of(states, task_ids):
    return (gamma ** rl.num_unsatisfied_goals(table, states, task_ids)).astype(np.float32)


one_pool = rl.CpuEnvPool(table, num_envs=4, seed=0, max_steps=20)          # step_reward 0, goal_reward 1
rows = one_pool.reset()
for t in range(8):
    x = rl.expand(table, rows.states, rows.task_ids, goal=True)            # every successor of every state
    task_ids = rows.task_ids[x.parent]
    dead = ~x.goal & ~rl.applicable_schemas(table, x.succ, task_ids).any(axis=1)
    q = np.where(x.goal, 1.0, np.where(dead, 0.0, gamma * value_of(x.succ, task_ids))).astype(np.float32)
    target = rl.segment_improve(x.schema.astype(np.float32) / 8, q, x.offsets)
    choice = rl.segment_sample(target, x.offsets, seed=1, env_ids=one_pool.env_ids[rows.env_ids],
                               draws=np.full(4, t))
    rows = one_pool.step(rows.env_ids, choice)
assert np.array_equal(np.bincount(x.parent, np.exp(target)).round(5), np.ones(4))
```

The loss of the policy that is trained towards the target is the cross-entropy `-sum(exp(target) * log_p)` over the
actions, where `log_p` is `segment_log_softmax` of the policy's current logits (equation 12 is this up to a constant).
Leave out the masked entries, whose product is `0 * -inf`.

Blocks has no dead ends, so the examples in torch and JAX leave that case out.

In torch the same calls run on the environments' device. A CUDA graph needs arrays of a fixed size:
`mymyr.rl.torch.expand_flat` with a capacity gives them, and the rows past the successors lie outside every segment, so
whatever the network says of them changes nothing. Its `status` tells when the capacity was too small; the segments are
then cut to it. Here the rollout keeps the targets as rows of a fixed width, with
[`segment_pad`](#rectangular-batches):

```python needs-torch
from mymyr.rl.torch import BatchedEnv, expand_flat, register

N, capacity, width = 8, 512, 32
handle = register(table)


def one_step(env, obs):
    succ, parent, schema, _, goal, offsets, *_, status = expand_flat(handle, env.states, env.task_ids, capacity)
    q = torch.where(goal, 1.0, gamma * value_of_tensor(succ, env.task_ids[parent.long()]))
    target = rl.segment_improve(schema.float() / 8, q, offsets)
    action = rl.segment_sample(target, offsets, seed=env.seed, env_ids=env.env_ids, draws=env.draws)
    pad = rl.segment_pad(offsets, width, size=capacity)
    kept = torch.where(pad.mask, target[pad.index], -torch.inf)
    return action, {"target": kept, "cut": pad.overflow | (status & 1).bool()}


def value_of_tensor(states, task_ids):
    return gamma ** rl.num_unsatisfied_goals(table, states, task_ids).float()


one_env = BatchedEnv(table, N, seed=0, max_steps=20)
out = one_env.rollout(4, one_step)
assert out.extras["target"].shape == (4, N, width) and not out.extras["cut"].any()
```

```python skip-if-no-cuda needs-torch
cuda_env = BatchedEnv(table, N, seed=0, max_steps=20, device="cuda")
graph = cuda_env.capture(4, one_step)                    # expansion, value, target, draw and step: one CUDA graph
replayed = graph.replay()
assert torch.equal(replayed.action.cpu(), out.action)
assert torch.allclose(replayed.extras["target"].cpu(), out.extras["target"])
```

In JAX the expansion with a capacity is `Env.expand_flat`, and the step is one compiled function:

```python needs-jax
import mymyr.rl.jax as rj

one_jax = rj.Env(table, device="cpu", max_steps=20)


@jax.jit
def one_jax_step(key, state):
    x = one_jax.expand_flat(state.states, 512, state.task_ids)
    value = gamma ** rl.num_unsatisfied_goals(table, x.succ, state.task_ids[x.parent])
    q = jnp.where(x.goal, 1.0, gamma * value)
    target = rl.segment_improve(x.schema / 8, q, x.offsets)
    action = rl.segment_sample(target, x.offsets, seed=key, env_ids=state.env_ids, draws=state.draws)
    state, obs, reward, terminated, truncated, info = one_jax.step(key, state, action)
    return state, (reward, info["invalid"], x.status)


key = jax.random.key(0)
state, _ = one_jax.reset(key, 8)
for t in range(4):
    state, (reward, invalid, status) = one_jax_step(key, state)
    assert not invalid.any() and not status.any()
```

For a search over several steps there are [`rl.TreeSearch`](search.md#tree-searches-with-a-network) on the host,
[`mymyr.rl.torch.TreeSearch`](search.md#tree-searches-with-torch) and
[`mymyr.rl.jax.TreeSearch`](search.md#tree-searches-with-jax) on the CPU and CUDA.

### Rectangular batches

Models that need a rectangle, such as attention over a state's actions, gather it with `segment_pad`: `index` `[G, W]`
holds the positions of each segment's entries in the flat arrays, `mask` the slots in use, and `overflow` `[G]` the
segments that are not listed as a whole. Of a segment with more than `W` entries the first `W` are listed. Unused slots
have index 0, so mask them after the gather. For a bounded expansion or encoding pass the capacity as `size`: the
indices then stay inside the arrays also after an overflow, and `overflow` marks the segments with entries that the
arrays do not hold too.

```python
pad = rl.segment_pad(offsets, 16)
padded = np.where(pad.mask, scores[pad.index], -np.inf)
assert padded.shape == (4, 16) and np.array_equal(padded.argmax(1), rl.segment_argmax(scores, offsets))
```

## Probabilistic tasks

`mymyr.Task.from_pddl` and `Domain.from_file` read PPDDL: actions with [probabilistic
effects](parsing-and-tasks.md#probabilistic-effects), whose outcomes the task knows with their probabilities. A
`TaskTable` or `TaskSuite` takes such tasks, and the environments step them: `CpuEnvPool` and the Gymnasium environments
on the CPU, `mymyr.rl.torch.BatchedEnv` and `PlanningEnv` and `mymyr.rl.jax.Env` on the CPU and on CUDA. A policy
chooses an **action** of the task; chance chooses its outcome. On CUDA a step draws on the device, on the fast and on
the general path, and the same seed and actions give the CPU's arrays bit for bit; captures and jitted steps hold it as
they hold a deterministic step. Action masks and encoders take the rows in device memory too.

```python
import numpy as np

import mymyr
from mymyr import rl

data = "tests/data/probabilistic/"
chance = mymyr.Task.from_pddl(data + "tires.pddl", data + "tires-p1.pddl")
table = rl.TaskTable([chance])
assert table.probabilistic and table.schema_names == chance.schemas      # actions, not outcomes

pool = rl.CpuEnvPool(table, 256, seed=0, max_steps=20)
pool.reset()
batch = pool.step()                                   # the random policy: a uniform action
assert batch.schema.max() < table.num_schemas         # the action's label
assert set(np.unique(batch.drawn)) <= {0, 1}          # which of its outcomes the step drew
```

- **Actions.** Successor indices, counts, labels, action masks, `applicable_objects` and `is_applicable` are about the
  actions, in the order of `task.applicable_actions`; `table.num_schemas` and `schema_names` name the actions, and a
  label of another schema is `invalid`. `successor_bounds` bounds the actions of a state.
- **Encodings of actions.** Encoders take the table, and their action relations are the actions. `obs_actions=True` and
  `encode(actions=True)` list the actions of each state, one row each however many outcomes it has, on the CPU and on
  CUDA, over suites too; the action index of an environment is the position of an action among them, and the WL colours
  and `action_rows` of a batch are over them. The rows hold labels alone: which state an action leads to is decided by
  chance, so `succ_hash`, `noop` and `action_visited` are None, and `drop_noops` (`obs_drop_noops`), definitions that
  read `spec.actions.after`, and the transition and horizon encodings of successors are refused. `rl.expand` itself
  stays refused: its rows are states.
- **The draw.** A move draws the outcome with the probabilities of `task.outcomes`, from Philox of (seed, env id, draw
  counter), the counter of the random policy. It is reported as `drawn`: int32, the index of the outcome within the
  action, -1 for no move (`PoolBatch.drawn`, `StepResult.drawn`, `Rollout.drawn`, `PathStep.drawn`, `info["drawn"]` in
  JAX and Gymnasium; None, or no entry, for deterministic tasks). The reward, the cost, the goal test and the episode's
  end are those of the state reached.
- **Reproducing and branching.** Every step advances the draw counters, also with actions given, so a seed and the
  actions fix a trajectory. A draw belongs to (seed, environment id, counter), and a saved state holds the counters, not
  the ids. An environment that takes its own row of a saved state again repeats the outcomes, and two actions tried from
  that row there see the same random number. A row restored into other environments
  (`restore(snapshot, index=...)`) draws independently in each, and so does a restore with `rng=False`, which keeps the
  present counters. For independent samples in the same environment, use `rng=False` or change the seed (`set_seed`, or
  the key in JAX, of which an `EnvState` is a snapshot).
- **Paths.** `step_path` takes labels (`actions="label"`), or one successor index (T = 1): a later index would name a
  successor of a state that chance decides. A label that is not applicable in the reached state ends the path as
  `invalid`. The JAX `step_path` needs `key=`, as `step` does.
- **Gymnasium.** `reset(seed=s)` also starts the outcome draws of the reset environments afresh under `s`: env
  `env_id` (`first_env + i`) then draws as env `env_id` of a `CpuEnvPool(seed=s)`, step for step. The ids are below
  2**32 for these tasks.
- **Goals** are per instance or per environment as for other tasks. With hindsight relabelling, note that relabelled
  goals favour states that luck reached.
- **Refused**, with a `ValueError`: what plans or enumerates (`rl.expand`, `rl.random_walks`, `BatchSearch`,
  `TreeSearch` and the mctx adapter, `IwLookahead`, `action_costs`, heuristics of rows, the state spaces and searches of
  `mymyr.cuda`), `canonical_order=False`, and what is listed under *Encodings of actions*. Where the expected value of
  an action is wanted, expand the determinization (next section).

### Evaluating a policy

[`rl.evaluate`](#evaluating-a-policy), `mymyr.rl.torch.evaluate` and `mymyr.rl.jax.evaluate` run a probabilistic task as
they run any other; every pair (instance, episode) is then one sample of the run with chance. The environment of a pair
has the env id `first_env` plus the pair's number and counts its draws from 0, so a seed fixes the outcomes of every
pair: the result does not depend on `num_envs`, on the parts (`part=(r, R)`, one per GPU or process) or on the backend,
for a policy without randomness. `coverage` estimates the probability of reaching the goal, and `costs` those of the
solved runs. `Evaluation.plan` holds the actions of a run and `Evaluation.drawn` their outcomes; `validate()` replays
them in the determinization with the outcomes drawn. The actions alone are not a plan of the task. Give every part the
same `first_env`, as it decides the draws (`merge` refuses others); `num_envs` may differ between the parts, also for
the random policy.

```python
from mymyr import encoding

encoder = encoding.FlatRelationEncoder(table)


def first_action(pool, obs):
    assert obs.actions.succ_hash is None          # the actions' labels, without the states they reach
    return np.zeros(len(obs.task_ids), np.int64)


result = rl.evaluate(table, first_action, episodes=100, max_steps=20, seed=0, observation=encoder, obs_actions=True)
result.validate()
print(result.coverage, result.plan(0, 0), result.drawn(0, 0))
```

[`examples/rl_probabilistic.py`](../examples/rl_probabilistic.py) learns a policy on such a task and compares its
coverage with the optimal probability of reaching the goal.

### Walks, training targets and planning

- [`RandomWalks`](#random-walks) draw the outcome of every move (with the walker's seed), on every backend the same.
  Their goals were reached by one run; the `length` of a walk is no bound of the distance, since chance has to draw the
  outcomes again.
- For training targets that weigh all outcomes there are [`rl.outcomes` and
  `rl.outcome_mean`](#expected-values-over-outcomes), the [improved policy](#improved-policies) from them with
  `segment_improve`, and exact values of whole state spaces with
  [`datasets.action_values`](datasets.md#values-over-outcomes), also as teacher values.
- The planners take `task.determinized()`, in which each outcome is an action of its own. It is a task in which one
  chooses the outcomes: its plans, distances and heuristic values are **optimistic**. They bound the cost of the best
  run and say nothing about the probability of it; a plan of it may drive into a state that no policy leaves.

### Limits

At most 256 outcomes of one action; choices inside `forall`, `oneof`, a probabilistic initial state, and numeric effects
inside a choice other than `total-cost` amounts that depend on no fluent are refused; PPDDL's rewards are refused unless
`rewards="ignore"` drops them ([reading PPDDL](parsing-and-tasks.md#probabilistic-effects)). Tasks with conditional
effects step on the general path of a CUDA device, not on its fast path.

## Expected values over outcomes

An action of a task with probabilistic effects has several outcomes. `rl.expand` takes `task.determinized()`, in which
each outcome is an action of its own, so an expansion over it has one row per outcome: every successor of every action.
Two calls turn values of these rows into the exact expected value of each action, with no sampling:

- `o = rl.outcomes(table, x, task_ids=None)` says what each row of the expansion `x` is: `o.action_row` `[T]`, the row
  of the action it is an outcome of (an action's own row points to itself), `o.probability` `[T]` and `o.is_action`
  `[T]`. Of a state's rows the first are its actions, in the order of the actions of the probabilistic task, so the
  position of such a row within its state is the index of the action there. `task_ids` are the instances of the expanded
  states; they are needed only where instances differ in their outcomes, as in a suite of several domains.
- `q = rl.outcome_mean(value, o)` takes one value per row, of the state that the row reaches, and returns `[T]`: the sum
  of `probability * value` over an action's outcomes in the action's row, and `-inf` in every other row. So
  `rl.segment_argmax(q, x.offsets)` is the best action of each state.

```python
import numpy as np

import mymyr
from mymyr import datasets, rl

data = "tests/data/probabilistic/"
chance = mymyr.Task.from_pddl(data + "tires.pddl", data + "tires-p1.pddl")
det = chance.determinized()
chance_table = rl.TaskTable([det])

x = rl.expand(chance_table, [det.initial_state], goal=True)    # one row per outcome
o = rl.outcomes(chance_table, x)
assert o.is_action.sum() == len(chance.applicable_actions(chance.initial_state)) < len(x.parent)
assert np.allclose(np.bincount(o.action_row, o.probability, minlength=len(x.parent))[o.is_action], 1)

# here the teacher's exact values stand for the network: 1 for a goal, else the discounted value of the state
space = datasets.state_space(det, remove_if_unsolvable=False)
v = datasets.action_values(space, gamma=0.95)
reached = v.state[[space.find(s) for s in det.decode(x.succ)]]
value = np.where(x.goal, 1.0, 0.95 * reached).astype(np.float32)
q = rl.outcome_mean(value, o)
best = rl.segment_argmax(q, x.offsets)                          # the action's index in the probabilistic task
assert np.allclose(q[o.is_action], v.action[: o.is_action.sum()], atol=1e-6)   # state 0 is the initial state
```

The expansion must hold all successors of its states in canonical order, as `rl.expand`, `expand_flat` and
`Env.expand_flat` give them by default. `drop_noops=True` is refused. `witness_pruning=True` keeps or drops an action
with all its outcomes, because the outcomes of an action share the parameters that the pruning looks at; the actions'
rows are then those of the pruned expansion, without the actions that only repeat another one. Where rows of an action
are missing, because the capacity of the expansion is below the number of successors, or out of order, its probabilities
and its value are NaN.
Padding rows have `action_row` -1 and probability 0, and their values are not read. `probability` is float64 (float32
in JAX without x64); `q` has the dtype of `value`, at least float32, and frameworks agree up to rounding. In a suite,
the rows of a domain without probabilistic effects are actions of their own with probability 1. In JAX without 64-bit
integers, the number of states times the number of schemas must stay below `2**31`.

**With `segment_improve`.** The [improved policy](#improved-policies) over the actions, with exact chance, is the
one-step lookahead with `q = rl.outcome_mean(...)` instead of the values of successors. The further outcomes are rows of
the same segments, so mask them with a logit of `-inf`; their `q` is then not read, but keep it finite:

```python
logits = np.where(o.is_action, x.schema.astype(np.float32) / 8, -np.inf)    # a score by the schema stands for a policy
dead = ~x.goal & ~rl.applicable_schemas(chance_table, x.succ).any(axis=1)
value = np.where(x.goal, 1.0, np.where(dead, 0.0, 0.95 * reached)).astype(np.float32)
q = rl.outcome_mean(value, o)
target = rl.segment_improve(logits, np.where(o.is_action, q, 0.0), x.offsets)
assert np.isneginf(target[~o.is_action]).all() and np.isclose(np.exp(target).sum(), 1)
```

Both calls take NumPy arrays, torch tensors and JAX arrays, on the CPU and on CUDA, and wait for nothing on a device;
the first call for a table on a CUDA device uploads its outcomes, so make it before a CUDA graph capture. With torch's
`expand_flat`, the op `mymyr.rl.torch.outcomes` takes its handle and arrays and returns the three tensors of
`rl.OutcomeRows`. The calls trace under `torch.compile`:

```python needs-torch
import torch

from mymyr.rl.torch import expand_flat, outcomes, register

chance_handle = register(chance_table)
states = torch.from_numpy(np.array(space.arrays()["state_words"])[:8].view(np.int64))
ids = torch.zeros(8, dtype=torch.int32)

succ, parent, schema, binding, goal, offsets, *_, status = expand_flat(chance_handle, states, ids, 256)
rows = rl.OutcomeRows(*outcomes(chance_handle, parent, schema, binding, offsets))
heuristic = 0.95 ** rl.num_unsatisfied_goals(chance_table, succ, ids[parent.long()]).float()
q_torch = rl.outcome_mean(torch.where(goal, 1.0, 0.95 * heuristic), rows)
assert rl.segment_argmax(q_torch, offsets).shape == (8,) and not status.any()
```

In JAX the call stands in the jitted function with the expansion:

```python needs-jax
import jax
import jax.numpy as jnp

import mymyr.rl.jax as rj


@jax.jit
def expected_values(states, task_ids):
    x = rj.expand_flat(chance_table, states, task_ids, capacity=256)
    o = rl.outcomes(chance_table, x)
    value = 0.95 ** rl.num_unsatisfied_goals(chance_table, x.succ, task_ids[x.parent])
    return rl.outcome_mean(jnp.where(x.goal, 1.0, 0.95 * value), o), o.is_action


words = jnp.asarray(np.array(space.arrays()["state_words"])[:8].view(np.uint32))
q_jax, is_action = expected_values(words, jnp.zeros(8, jnp.int32))
assert not jnp.isnan(q_jax).any() and is_action.sum() > 0
```

For exact values over a whole state space, as a teacher or a reference, there is
[`datasets.action_values`](datasets.md#values-over-outcomes). The environments take the determinization too: there the
index of an outcome's row chooses that outcome, so they play the optimistic task; those of the probabilistic task
([above](#probabilistic-tasks)) draw it.

## Rollout inputs of relation definitions

A [relation definition](encoding.md#relation-definitions) can read inputs beside the states: state words aligned
with the row's task, and rows such as candidates or the steps of a trace. In a rollout the environment supplies them
through **providers** attached once, by input handle, when it is built: `obs_inputs={handle: provider}` of the torch
`BatchedEnv` and the JAX `Env`, `graph_inputs=` of the Gymnasium environments (with `graph_options={"spec": spec}`), and
`rl.HostInputs` over the batches of a `CpuEnvPool`. Every required input of the observation encoder's definition needs a
provider (the environment refuses to start without one), and a handle of another definition is refused. The providers
keep their state per environment, update it with fixed array operations at every reset and step (no callback per fact or
step) and give the encoder ready arrays; `Observation.inputs` and `StepResult.inputs` / `final_inputs` (JAX:
`info["final_inputs"]`) hold them as `{input name: arrays}`, so a replay buffer can store them and an offline call
can pass the same arrays explicitly (`encode(states, task_ids, **rl.encode_inputs(encoder, inputs))`: an encode call
takes them by input name, a recorder's `rl.Trace` as it is, on the host and on a device). A torch `Rollout` stacks every
step's arrays in `inputs` / `final_inputs`. `env.input_attachments` lists the resolved attachments (`rl.Attachment`: the
row mapping `"env"`, the task mapping `"row"`, the dtypes, the device and the time of observation).

- **`rl.PreviousObservation()`** (a `state_words` input): each environment's previous observed state words on its
  task. A step makes the observed state the previous one, moving or not; a reset (partial, autoreset, into another
  instance or domain) sets `previous` to the new state, so that the first observation of an episode has no newly true
  facts. A refresh does the same for rows whose task id the caller changed.
- **`rl.TransitionRecorder(H, fields=..., words=..., action=...)`** (an input of `rows`): a ring of each
  environment's last `H` executed transitions in the episode, oldest first. A step appends exactly the transitions
  it executes, those whose emitted label `schema` is not -1: a legal action that leaves the state unchanged counts;
  an invalid action, a stuck state and an absorbing goal or dead end leave the ring as it is. For the transition from
  `s_t` to `s_{t+1}` the pre-step state and the chosen action are appended, then `s_{t+1}` is encoded against the
  resulting window: a terminal observation (`final_obs`) sees its terminal transition, and the observation after an
  autoreset sees an empty ring, also when both come from one step. `fields` maps each column of the rows to a
  column of the recorder. An int32 field takes a clock: `"clock"` (the transition's index among the episode's executed
  transitions, the default age clock), `"age"` (executed transitions from it to the observation, 1 for the newest) or
  `"timestamp"` (the episode's step counter when it was taken, invalid actions included). A column of literals
  (`signed_masks`) takes `"effects"`: `pos` the atoms the transition made true and `neg` those it made false, in
  the state words of the environment's task (no derived masks). A column of actions (`bindings`) takes
  `"action"`: the transition's label. A column of [states](encoding.md#rows-that-refer-to-each-other) takes `"state"`:
  the state before the transition. With effects and actions, a recorder feeds an event log declared by `event_relations`, under
  names of its own or the history relations' (`EventNames.history()`). `words=True` (or a `"state"` column, which shares
  their storage) stores the pre-step state words and
  `action=True` the label (schema id and binding, `-1` past the arity) that the step emitted; the JAX environment then
  emits the bindings even with `labels=False`. The arrays are in the ring layout: `count` [N], `head` [N] (the
  physical slot of the oldest item) and per column `[N, H, ...]`, logical item `j` at slot `(head + j) % H`; a full
  ring overwrites its oldest item without moving the others, and the encoder numbers items by their logical position
  in the window (the `entity_ref` of its node), never by physical slot.
- **`rl.ExternalInput(value)`** (any input): arrays the caller produces, padded or a `RowRing`, a row per environment.
  Rows with [references](encoding.md#rows-that-refer-to-each-other) come this way: the notes of a planner about its
  actions and goals, or the padded nodes and edges of a [tree](encoding.md#trees), one provider for each of its two
  inputs. The torch and host environments read `value` at every observation: the producer writes into it in
  place before each step (on a device on the environments' stream, so the encoding depends on it in stream order and
  captures with it). The JAX environment is functional and takes them with each call (`inputs=` of `reset`,
  `reset_where`, `step` and `observation`; attach `ExternalInput()` without arrays), keyed by the input's handle (of
  the observation encoder's definition) or its name; a key of another definition, of an input without an external
  provider or of no input, and two keys of one input, are refused.

On the in-place torch environment the providers' buffers belong to the environment, and the step's operation takes
and updates them: after the step's own work (on the CPU one loop over the rows; on a GPU one more kernel on its stream) it
appends each executed transition from the pre-step columns (state words and step counter) staged by the step before
(or by a reset or refresh), writes the views of the final observation (the appended rings, `previous` = the pre-step
words), starts the reset rows over and stages the reached rows for the next step. `final_obs` is encoded from these
views, the reached states and their old tasks; the next observation from the live buffers on its own task. Nothing
synchronizes with the host and every buffer keeps its address, so `capture`, `torch.cuda.graph` and `torch.compile`
record the updates with the step and a replay equals the eager steps byte for byte. `StepResult.final_inputs`, like
`inputs`, is owned with `copy=True`, an external input's arrays too (cloned through their tuples, lists and dicts);
with `copy=False` the environment lends its buffers until the next step, reset or refresh, and the external arrays
are the caller's.

In JAX the staged pre-step columns, previous words, rings, heads, counts and clocks are array leaves of
`EnvState.inputs` (`rl.jax.InputState`). The step's own FFI call updates them in place, as operands with aliased
results (on the CPU one loop over the rows after the step, on CUDA the device kernel above, captured with the step into
XLA's command buffers), and returns the final observation's views as further results; resets and refreshes update them
with array operations. A step returns new leaves, so `jit`, `lax.scan`, `vmap`, buffer donation and branching rollouts
from a saved state treat them like the environment's own state; both backends run the same row update. A jitted step
that does not donate its state (`donate_argnums`) leaves the old leaves alive, so XLA copies the aliased ones before
the call; inside `lax.scan` the carry is updated in place. An environment records at most four inputs of rows.

**Bytes per environment.** A recorder keeps `12 + H * (8 * words [words=True or a state field] + 16 * words [an effects field] +
4 * (1 + label_width) [action=True or an action field] + 4 [a clock or age field] + 4 [a timestamp field])` bytes
(`TransitionRecorder.bytes_per_env`); the environment adds 4 for the task its providers' state is numbered by,
`8 * words` for the previous words (with a `PreviousObservation` or a recorder of words or effects) and 4 for the
pre-step step counter (with a timestamp field).
`rl.bytes_per_env(attachments, words, label_width, row_words)` gives the total (`row_words`: the words of a state row,
which are kept with the numeric ones for an encoder that compares the goals with the previous state); external arrays
are the caller's. The providers of an environment allocate more than this state: `rl.HostInputs` keeps the current words
(that a step takes the previous ones from) beside the previous words; a torch environment the staged pre-step words, the
final observation's previous words and ring counters and an age column in place of an unread clock column; a JAX
environment's `InputState` the staged pre-step words beside the previous words and the age column in place of an unread
clock column. `HostInputs.nbytes_per_env` and `env.input_bytes_per_env` report the bytes allocated per environment.
Without providers an environment keeps nothing and its step does no extra work.

**Where the observation is encoded.** The observation encoder reads the providers' arrays wherever the environment
encodes it: on the CPU; on a device, eagerly, under `torch.compile(fullgraph=True)` and captured by `env.capture` or
`torch.cuda.graph`; in JAX under `jit`, `lax.scan` and `vmap`; and over a suite with an encoder per domain (each of
its own definition), where each domain's rows are encoded with their own arrays of the inputs its definition
declares. Definitions that declare an input of one name share its provider, so they declare it alike (its kind,
fields and arity; their windows may differ), and the input is required when any of them requires it. With `obs_capacities` the torch
environment encodes on a device (and on the CPU under `torch.compile`) through the op `mymyr::encode_flat_v2`, the
providers' tensors among its operands, and a suite's domains as the live rows of their calls; the JAX environment
through the target `mymyr_encode_flat_v2` (see [the call of a relation
definition](encoding.md#the-call-of-a-relation-definition)). No host round trip happens in either: the replayed or
compiled step reads the providers' buffers in place. The expansion rows of the observation (`obs_actions`) are operands
of the same call, with the [states that they lead to](encoding.md#the-states-after-the-actions) if the definition reads
those.

```python
import numpy as np
import mymyr
from mymyr import encoding, rl

data = "tests/data/pddl/rollout"
walk = rl.TaskTable.from_pddl(f"{data}/domain.pddl", [f"{data}/p01.pddl", f"{data}/p02.pddl"])
spec = encoding.EncodingSpec()
previous = spec.input.state_words("previous")
trace = spec.input.rows("trace", keep_last=4)
step = spec.entities("step", trace, fields={"age": trace.field("age")})
spec.freeze()
providers = {previous: rl.PreviousObservation(),
             trace: rl.TransitionRecorder(8, fields={"age": "age"}, action=True)}

pool = rl.CpuEnvPool(walk, 4, seed=0, max_steps=10, sampler=None)
inputs = rl.HostInputs(providers, num_envs=4, words=walk.words, label_width=pool.label_width, autoreset=True)
inputs.reset(pool.reset(task_ids=np.array([0, 1, 0, 1], np.int32)))
for t in range(3):
    batch = pool.step(actions=np.array([0, 1, 99, 0]))  # 99: an invalid action, which leaves its ring as it is
    final = inputs.step(batch)
ring = inputs.arrays()["trace"]
assert ring.count.tolist() == [3, 3, 0, 3]
assert ring.logical(ring.fields["age"])[0, :3].tolist() == [3, 2, 1]
# the providers' state, and the current words a step takes the previous ones from
assert inputs.nbytes_per_env == rl.bytes_per_env(inputs.attachments, walk.words, pool.label_width) + 8 * walk.words

# the encoder reads the recorder's ring like the plain arrays of the window, oldest first
encoder = encoding.FlatRelationEncoder(walk, spec=spec)
rows, task_ids = np.asarray(batch.states)[:, : walk.words], np.asarray(batch.task_ids)
words = inputs.arrays()["previous"]
from_ring = encoder.encode(rows, task_ids, inputs=inputs.arrays())
plain = encoder.encode(rows, task_ids, inputs={
    previous: words, trace: {"count": ring.count, "age": ring.logical(ring.fields["age"])}})
windows = from_ring.nodes(step).decode()
assert [g["age"].tolist() for g in windows] == [[3, 2, 1], [3, 2, 1], [], [3, 2, 1]]
assert all((a["entity"] == b["entity"]).all() for a, b in zip(windows, plain.nodes(step).decode()))
```

With a predicate family the previous observation gives the facts of every fluent predicate a step made true, one
relation per predicate of the domain (see [every predicate of a domain](encoding.md#every-predicate-of-a-domain)). The
first observation of an episode has none:

```python
newly = encoding.EncodingSpec()
before = newly.input.state_words("previous")
fluent = newly.each_domain_predicate(static=False, derived=False)
added = newly.state.facts(fluent) - before.facts(fluent)
newly.relation("added_" + fluent.name, each=added, slots=added.objects)
newly_encoder = encoding.FlatRelationEncoder(walk, spec=newly)
assert newly_encoder.relation_names == ["added_at", "added_marked"]

pool = rl.CpuEnvPool(walk, 4, seed=0, max_steps=10, sampler=None)
watched = rl.HostInputs({before: rl.PreviousObservation()}, num_envs=4, words=walk.words,
                        label_width=pool.label_width, autoreset=True)


def added_counts(batch):
    rows, task_ids = np.asarray(batch.states)[:, : walk.words], np.asarray(batch.task_ids)
    observed = newly_encoder.encode(rows, task_ids, inputs=watched.arrays())
    return [observed.relation(name).counts().tolist() for name in newly_encoder.relation_names]


batch = pool.reset(task_ids=np.array([0, 1, 0, 1], np.int32))
watched.reset(batch)
assert added_counts(batch) == [[0, 0, 0, 0], [0, 0, 0, 0]]
batch = pool.step(actions=np.array([0, 1, 2, 0]))
watched.step(batch)
assert added_counts(batch) == [[1, 0, 0, 1], [0, 0, 1, 0]]  # two moves and a mark
```

### Observations that compare the goals with the previous state

An encoder with the parts `added_satisfied`, `added_unsatisfied`, `kept_satisfied` or `kept_unsatisfied` of the goals
([goals newly reached and undone](encoding.md#goals-newly-reached-and-undone), `encoder.reads_previous`) shows what the
last step did to the goal: which literals are newly satisfied, newly unsatisfied, still satisfied and still
unsatisfied. It needs the state before each row, and the environments keep it themselves. Nothing is attached: the
torch `BatchedEnv` and the JAX `Env` with such an `observation=`, the graph observations of the Gymnasium environments
(`graph_options={"goal_derivations": ("satisfied", "added_satisfied")}`) and `rl.HostInputs(None, encoders=[encoder],
...)` over a `CpuEnvPool` have a `PreviousObservation` under the name `previous`, on the terms of the list above:

- a step, moving or not, makes the observed state the previous one; at a reset, an autoreset and for a row whose task id
  the caller changed before a refresh the previous state is the state itself, so that nothing is newly satisfied or
  undone at the start of an episode;
- `final_obs` compares the reached state with the state before the step: the step that satisfies the goal shows its
  last literals as newly satisfied;
- a goal that a reset sets (`goals=True`) is compared in both states like the instance's own.

`inputs["previous"]` of an observation, a step and a rollout holds the states as whole rows, `[N, row_words]`, in the
word format of `states`: the numeric words of a numeric task decide its derived atoms (give `HostInputs` the
`numeric_words=` of the table then). `rl.encode_inputs(encoder, inputs)` turns the inputs into the keywords of an
encode call, `previous=` among them, also for the rows of a suite and its `SuiteEncoder`. In a suite the domains
whose encoders have such parts get the previous states of their rows and the others none. An encoding without these
parts keeps nothing and costs nothing more. In `env.input_attachments` the attachment has the kind `"state_rows"`. A
relation definition that extends a preset with these parts can have further inputs, with providers as above, but none
of the name `previous`; one in another domain of the suite is refused as well.

**Snapshots.** `snapshot`, `restore`, `state_dict` and `load_state_dict` of the environments, and `snapshot` and
`restore` of a `HostInputs`, hold the previous states like the other providers' arrays, so a restored environment
observes what it did.

**Replay and relabelling.** Store `inputs["previous"]` with each state. The state before the reached one
(`final_states`) is the source state of the transition, so a reached state needs no column of its own. The previous
states do not depend on the goal: under a relabelled goal encode the same rows with `goals=` and the same `previous=`,
and the parts are those of the new goal. The transitions of JAX (`transition_spec`, `transition_item`) hold a `previous`
column when the environment has the attachment.
[`examples/rl_goal_progress.py`](../examples/rl_goal_progress.py) counts the goal literals that random steps satisfy
and undo.

```python
progress = encoding.FlatRelationEncoder(
    walk, goal_derivations=("added_satisfied", "added_unsatisfied", "kept_satisfied", "kept_unsatisfied"),
    targets=("goal_added_satisfied",), include_actions=False)
pool = rl.CpuEnvPool(walk, 4, seed=0, max_steps=10, sampler=None)
kept = rl.HostInputs(None, encoders=[progress], num_envs=4, words=walk.words, label_width=pool.label_width,
                     autoreset=True)
batch = pool.reset(task_ids=np.array([0, 1, 0, 1], np.int32))
kept.reset(batch)
transitions = []
for _ in range(3):
    states, task_ids = np.array(batch.states), np.array(batch.task_ids)
    previous = kept.arrays()["previous"]
    batch = pool.step(actions=np.zeros(4, np.int64))
    final = kept.step(batch)
    assert np.array_equal(final["previous"], states)  # what was before the reached states
    transitions.append((states, task_ids, previous, np.array(batch.final_states)))
states, task_ids, previous, reached = (np.stack(column) for column in zip(*transitions))

# the last reached state of each environment as the goal of its transitions: which of them made parts of it true?
goals = np.broadcast_to(reached[-1], reached.shape).reshape(12, -1)
observed = progress.encode(reached.reshape(12, -1), task_ids.reshape(12), previous=states.reshape(12, -1),
                           goals=(goals, np.zeros_like(goals)))
assert observed.relation("[+]at[g][sat+]").counts().reshape(3, 4)[-1].tolist() == [1, 1, 1, 1]
```

## Several GPUs

mymyr starts no processes and exchanges nothing between them. To train on several GPUs with torch, run one process per
GPU (`torchrun`), give each process its rows of one global batch, and add up what the processes share with torch's
collectives. This is tested with several processes on the CPU and with two GPUs. One process can also drive the GPUs of
a machine with [JAX's `shard_map`](#several-gpus-in-jax).

Give every GPU enough environments. The steps of a batch are submitted to the GPU one after another, and below some ten
thousand environments of a small task that takes longer than the steps themselves: `N` environments on two GPUs then
step as fast as on one, and `2 * N` twice as fast. A network's forward and backward passes usually dominate a training
loop, and those split well at smaller sizes.

### Rows of one batch

Of `N` environments, process `r` of `R` holds the rows `a = r * N // R` up to `b = (r + 1) * N // R`. The random numbers
are functions of the seed, a draw counter and the row's id, so a process draws what one process with all rows draws for
these rows, if each passes where its rows are:

| Draws | What process `r` passes |
|---|---|
| resets, sampled instances, the random policy | `first_env=a` to `BatchedEnv`, `CpuEnvPool` or the gym `VectorEnv` |
| a policy's draws ([`segment_sample`](#sampling-actions)) | `env_ids=env.env_ids` |
| hindsight goals (`rl.her_relabel`) | `env_ids=env.env_ids`, or `first_env=a` |
| [random walks](#random-walks) | `first_row=a, total_rows=N` |
| your own noise (`torch.rand`, dropout) | a different torch seed in each process |

Searches and lookaheads draw nothing: give each process its roots. A [bank of starts](#a-bank-of-starts) is drawn from
as a whole, so every process holds all of it: walk the rows `a .. b - 1` of the entries, gather the `Starts` of all
processes, and `set_starts` them everywhere.

**What does not depend on `R`.** For a fixed `N`, seed and policy outputs, the rows' states, instances, draws, walks
and episode statistics are the same whatever the number of processes, and so is the [evaluation](#evaluating-a-policy)
of a policy without randomness. Network weights are not: gradients are added in another order, so weights differ by
rounding, and once a rounding changes a sampled action, the runs part ways.

### A training loop with torch

`torchrun --nproc-per-node=R train.py` runs this on `R` GPUs, and `python train.py` in one process:

```python needs-torch
import os
from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

from mymyr import rl
from mymyr.rl.torch import BatchedEnv, EpisodeStats, evaluate

cuda = torch.cuda.is_available()
if dist.is_torchelastic_launched():  # by torchrun
    dist.init_process_group("nccl" if cuda else "gloo")
else:
    dist.init_process_group("gloo", store=dist.HashStore(), rank=0, world_size=1)
rank, R = dist.get_rank(), dist.get_world_size()
if cuda:
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", 0)))  # before the first call of mymyr
device = "cuda" if cuda else "cpu"

N, K, ACTIONS = 32, 8, 64  # environments of all processes, steps per update, successors that get a score
assert N % R == 0  # else the mean of the processes' mean losses is not the mean over N environments
a, b = rank * N // R, (rank + 1) * N // R
data = Path("tests/data/pddl/blocks")
table = rl.TaskTable.from_pddl(data / "domain.pddl", [data / "probBLOCKS-8-0.pddl", data / "smedium.pddl"],
                               threads=max(1, os.cpu_count() // R))
env = BatchedEnv(table, b - a, first_env=a, seed=0, device=device, max_steps=20)

torch.manual_seed(0)
net = torch.nn.Linear(64 * env.words, ACTIONS).to(device)
model = DistributedDataParallel(net)
optimizer = torch.optim.SGD(model.parameters(), lr=0.05)
stats = EpisodeStats(env.num_instances, device=env.device)


def scores(network, states, count):
    bits = (states[:, :, None] >> torch.arange(64, device=states.device)) & 1
    missing = torch.arange(ACTIONS, device=states.device) >= count[:, None]
    return network(bits.flatten(1).float()).masked_fill(missing, -1e9)


def policy(env, obs):
    logits = scores(net, obs.states, obs.count)  # the network itself: its forward exchanges nothing
    offsets = torch.arange(env.num_envs + 1, device=env.device) * ACTIONS
    return rl.segment_sample(logits.flatten(), offsets, seed=env.seed, env_ids=env.env_ids, draws=env.draws)


for update in range(3):
    out = env.rollout(K, policy)
    env.check_errors()
    stats.update(out)
    total = stats.table.clone()  # the process's own table stays what it counted
    dist.all_reduce(total)
    episodes = total[:, :, 0].double()  # [instances, outcomes] of all processes, the goals first
    env.set_instance_weights(1.1 - (episodes[:, 0] + 1) / (episodes.sum(1) + 2))  # the same in every process

    seen = out.observed()  # the K * (b - a) states that the policy acted on
    log_probability = scores(model, seen.states, seen.count).log_softmax(1)
    taken = log_probability.gather(1, out.action.flatten().clamp(min=0)[:, None])[:, 0]
    loss = -(taken * out.reward.flatten()).mean()
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()


def greedy(env, obs):
    return scores(net, obs.states, obs.count).argmax(1)


part = evaluate(table, greedy, max_steps=20, device=device, part=(rank, R))
parts = [None] * R
dist.all_gather_object(parts, part.without_table())  # every process has the table
result = rl.Evaluation.merge(parts, table=table)
assert result.outcome.shape == (2, 1)
dist.destroy_process_group()
```

### What the processes exchange

Every exchange is a sum or a concatenation of arrays that mymyr hands out, with the collectives of torch:

| What | Exchange |
|---|---|
| [`EpisodeStats`](#statistics-per-instance) | `all_reduce` of a clone of `stats.table`: int64 sums, exact. A table reduced in place counts its episodes again at the next exchange |
| instance weights, curricula | none, if every process computes them from the summed table |
| [evaluation](#evaluating-a-policy) | `evaluate(..., part=(r, R))`, `all_gather_object` of `part.without_table()`, `rl.Evaluation.merge(parts, table=table)` |
| teacher labels, searches over many roots | concatenate the rows |
| datasets of rows (`datasets.StateRows`) | torch's `DistributedSampler`, or a permutation from a common seed cut into `R` parts |
| novelty and visited tables | none: each belongs to one environment |

**Parts without their table.** A part of an evaluation pickles its table with it, hundreds of megabytes for a large
suite, and each of the `R` processes would load all `R` copies. Every process has the table: exchange the results only.

**Loading.** Every process parses and grounds its tasks, which `from_pddl(..., threads=)` does on several threads
(default: one). State spaces can be expensive: generate them in one process, save them with `datasets.save` and load
them in the others.

### Failures and hangs

mymyr adds no timeouts and no collectives, so a process that leaves the others waiting is up to your program:

- An error of the device work surfaces at `env.check_errors()`, in its process only. Call it before an exchange. An
  exception that ends the process makes `torchrun` stop the others. If you catch it instead, `all_reduce` an error flag
  and stop in every process, or the others wait at their next collective.
- Rollouts cannot give uneven batches: finished environments restart, so every process has `K * (b - a)` rows.
  Choose `N` divisible by `R`. Data loaders of uneven length need `drop_last=True` or DDP's `join()`.
- A process that finishes its part of an evaluation early waits in the gather, which is right. A policy that calls the
  `DistributedDataParallel` wrapper can hang there, as the parts take different numbers of steps: call the network
  itself.
- On a machine whose IOMMU translates addresses, direct copies between GPUs over PCIe can give wrong bytes without an
  error, in every framework, and collectives can hang: NVIDIA does not support them there. Check a machine once with
  `x = torch.arange(1 << 20, device="cuda:0"); assert (x.to("cuda:1").cpu() == x.cpu()).all()`, and the other way
  round. If it fails, the machine needs its IOMMU off or in pass-through mode (`iommu=pt`). Until then
  `NCCL_P2P_DISABLE=1` keeps NCCL off that path, and copies of your own (`.to("cuda:1")`, `jax.device_put` of an array
  on another GPU) must go through host memory.

### NumPy and C++

With NumPy, each process (of `multiprocessing` or MPI, say) makes its own
`rl.CpuEnvPool(table, b - a, first_env=a, seed=0, threads=...)`, and the processes add their
`rl.EpisodeStats` tables; `rl.evaluate(..., part=(r, R))` and `rl.Evaluation.merge` work as above. In one process,
`threads=` of one pool does the same work without any of this. In C++, give each GPU a thread with its own context and
`cuda::DeviceEnv`, whose `rl::EnvConfig::first_env` is `a`, and sum what the GPUs share in your program.

## A training run on the GPU

[`examples/rl_training_cuda.py`](../examples/rl_training_cuda.py) puts the pieces of this page together: a relational
network learns to solve blocks problems with 4 to 6 blocks and is tested on others with 7 to 10. Everything runs on the
device: [random walks](#random-walks) of growing length make the problems, a [captured rollout](#rollouts-with-a-policy)
steps the environments, encodes their states with an entity per action and runs the network, and the updates encode
minibatches of the recorded rows again. Host memory is read every ten updates, for the report and the length of the
walks. `torchrun --nproc-per-node=2` runs it on two GPUs.

With 1024 environments an NVIDIA L4 trains at about 39 thousand steps per second. After 100 updates, 1.6 million steps in
some 40 seconds, the greedy policy solves nearly all test problems; the untrained network and the random policy solve
none. The network takes most of the time, not the environments, so two choices decide the speed:

- **Capacities.** A network computes on all entries of a batch, used or not. `encoder.capacity_bounds` never overflow, but
  here they are 18 times the arguments that the states have. The example measures batches of a random rollout, takes
  twice their size, and checks the overflow status that rollouts and encodings report.
- **Small tables.** Read parameters with a few rows, such as one per argument position, with `index_select` and not by
  indexing: [the backward pass](encoding.md#the-batch) of the latter is many times slower.

## A learning smoke example

Run `python examples/rl_learning.py` for a NumPy REINFORCE successor scorer. It scores each applicable action by an
action-schema one-hot and by the agent's position in the native relational encoding of the successor state. It trains on three chain instances with 3–5 objects, then evaluates on held-out 8- and
12-object instances against a random policy. The report includes success, solved plan length, instance coverage,
truncations, elapsed time and a counted subset of live array storage (not process peak memory).
The scorer is intentionally small: the position is the object index of the successor's `at` tuple, which equals the
chain position because the example declares its cells in chain order. It is not object-level relational reasoning. It exercises the path from collection through native encoding to a policy update, not general planning ability.

`torch.BatchedEnv.encode_transitions(encoder, *, actions=None, capacities=None)` encodes its current rows and
successors with a `FlatTransitionEncoder` or `FlatTransitionEffectsEncoder` on the environment's device. Device
expansion labels and depth-one horizons are encoded into torch arrays on the current stream; with `capacities` the call
does not wait for the device (see [the encoding](encoding.md)).

An environment's device observation rows can be passed directly to `encoder.encode(obs.states, obs.task_ids)`.
The table may mix row widths; each instance reads only its own words. `statics="shared"` keeps one static block per
instance in the resulting CUDA batch. The same observation tensors can back `datasets.StateRows` for encoding on load.

States and rows from another parse must be translated before use. `source.translate(states_or_rows, target)` matches
predicate, function and object names and returns target-owned States or target-layout rows. For a table, use
`source_table.translate(rows, task_ids, target_table)`; instance i maps into instance i. `mymyr.SlotMap` reuses the
mapping across batches. `missing='drop'` also returns a per-row lossless mask; the default raises on a missing true
atom or numeric value. CUDA arrays support `status=` and graph capture; see
[Moving states between parses](parsing-and-tasks.md#state-encodings) for the status layout and buffer lifetimes.
