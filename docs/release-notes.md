# Release notes

What changes for code and stored data that worked with an earlier release. The other pages describe the library as it
is.

## After 0.4.2

### The encoders split the goal

The default of `goal_derivations` is `("satisfied", "unsatisfied")`, in place of `("plain", "satisfied")`: a goal
literal is in `[+]on[g][sat]` if it holds in the state and in `[+]on[g][unsat]` if it does not, and the relation
`[+]on[g]` of every goal literal is there only when `"plain"` is named. See [Goals](encoding.md#goals). The new default
applies to every encoder and to `EncodingSchema`, `EncodingSpec.preset`, `SuiteEncoder` and the observations of the
environments, and gives default encoders new relation names and a new `schema_fingerprint`.

**Weights stored without a schema record load without an error and mean something else.** For each predicate and sign
the old and the new default have two goal relations, so a network has as many relation weights as before and
`load_state_dict` accepts the file, but the weights of `[+]on[g]` and `[+]on[g][sat]` are then used for
`[+]on[g][sat]` and `[+]on[g][unsat]`. For a model trained with the old default, name its relations:

```python
import json

import mymyr
from mymyr import encoding

task = mymyr.Task.from_text("tests/data/tasks/gripper__prob05.txt")
encoder = encoding.FlatRelationEncoder(task, goal_derivations=("plain", "satisfied"))      # the old default
split = encoding.FlatRelationEncoder(task)
assert len(encoder.relation_names) == len(split.relation_names)                            # the sizes do not tell
assert encoder.schema_fingerprint != split.schema_fingerprint
```

Store the schema beside the weights and build the encoder from the record, so that it means the same whatever the
defaults are:

```python
record = json.dumps(encoding.schema_to_dict(encoder.schema))                               # beside the weights
schema = encoding.schema_from_dict(json.loads(record), task)                               # refuses another catalog
of_horizons = {"horizon_mode", "root_policy", "parent_relation", "sibling_relation", "cousin_relation",
               "unsatisfied_at"}                                                           # FlatHorizonEncoder's own
restored = encoding.FlatRelationEncoder(
    task, **{name: value for name, value in schema.options.items() if name not in of_horizons})
assert restored.schema_fingerprint == encoder.schema_fingerprint
```

The other encoders take the options of a record too, less those that they fix or have no use for. `SimpleEncoder` takes
no `outputs` and none of `of_horizons`. The horizon encoders take `of_horizons` but not `history`, `history_max_steps`,
`history_actions` and `history_order`; of them `FlatTransitionEncoder` and `FlatTransitionEffectsEncoder` do not take
`horizon_mode`, `sibling_relation` and `cousin_relation` either.

Schema records, pickled encoders and relation definitions that were stored by an earlier release keep their relations,
arrays and fingerprints: reading them translates the options below.

### Horizons name their nodes and targets

`FlatHorizonEncoder` and its kin take `nodes=` and `targets=`, so goals and subgoals can be nodes and targets of a
horizon ([goal nodes of a horizon](encoding.md#goal-nodes-of-a-horizon)). The options of an encoder without them now
read `("object",)` and `("state",)`, in place of `None` and `()`; its relations, arrays and fingerprint are unchanged.
`EncodingSpec.preset(horizon_mode=...)` gives the definition of a horizon, and `mymyr.encoding.jax.encode` takes horizon
and transition encoders.

### Nodes and targets

| Before | Now |
|---|---|
| `target_sources=("action",)` | `targets=("action",)` |
| `target_sources=("goal",)`: a node and a target for every goal, in the tuples of `[+]on[g]` alone | `targets=("goal",)`: a node and a target for every goal, in the tuples of every goal relation, with the role and target group of its part |
| the same arrays as before | `goal_derivations=("plain", "satisfied"), targets=("goal",), goal_node_in="plain"` |
| `entity_ref` of a goal: the index of its tuple | its [literal key](encoding.md#nodes-and-targets), the same in every state; with `goal_node_in="plain"` the index |
| `FlatOptions::target_sources` (C++) | `FlatOptions::targets`, `nodes`, `goal_node_in` |

`nodes=` chooses which items have an entity of their own: goals, subgoals, one of their parts, actions, history items.
`targets` lists the open goals alone with `"goal_unsatisfied"`. [Goals a policy
chooses](encoding.md#goals-a-policy-chooses) has the functions that make a chosen target the goal of another encoder. An
encoder whose goals are split and have nodes lists the roles and target groups of the parts after the ones of other
encoders: read `schema.entity_role_names` and `schema.target_group_names` rather than codes. The node labels of a
[Simple graph](encoding.md#the-simple-graph) are the entity roles followed by the relations, so with these encoders the
label of a tuple is `24 + relation id` instead of `9 + relation id`: use `len(schema.entity_role_names)`, or the names
in `schema.simple_label_names`.

The goals can be divided further by the state before each row: the parts `added_satisfied` and `added_unsatisfied`
(newly satisfied, newly unsatisfied) are open to every encoder, not only to `delta` horizons, and `kept_satisfied` and
`kept_unsatisfied` are the rest. They are names of `goal_derivations`, and with `goal_` or `subgoal_` of `nodes` and
`targets`; `encode(previous=)` gives the states. See [Goals newly reached and
undone](encoding.md#goals-newly-reached-and-undone). The environments of every framework keep the previous states of an
observation encoder with these parts themselves and give them as `inputs["previous"]` ([Observations that compare the
goals with the previous state](rl.md#observations-that-compare-the-goals-with-the-previous-state)), and the streams and
device rings keep them with their rows (`append(previous=)`). `rl.encode_inputs(encoder, inputs)` makes the keywords of
an encode call from the inputs of an observation.

### Relation definitions

A definition declares [node sets](encoding.md#node-sets) over facts, goal and subgoal literals, actions and the rows of
its inputs, and a relation takes any number of nodes of any of them, on the CPU, on CUDA devices, in torch and in JAX.
One declaration, `spec.input.rows(name)`, stands for lists of objects, sequences and [rows that refer to each
other](encoding.md#rows-that-refer-to-each-other), to actions and to goal literals; `spec.input.tree()` for [search
trees](encoding.md#trees), so that a tree encoding can be written as a definition; and
[`spec.actions.after`](encoding.md#the-states-after-the-actions) for what each action changes. Rows may be padded,
ragged or a ring, and environments give them to their observations
([rollout inputs](rl.md#rollout-inputs-of-relation-definitions)); `encoding.pad_rows` pads ragged ones for the calls of
compiled functions, and `capacity_bounds(input_totals=)` bounds batches in which few graphs have many rows.
Definitions stored by an earlier release load with the same fingerprint, relations and batches.

The [call of an encoder](encoding.md#the-call-of-a-relation-definition) with goals or subgoal layers has the optional
operands `goal_constants` and `subgoal_constants`, the constant literals of the masks: `encoder.signature["operands"]`
lists them before the inputs of a definition, so find the operands of `mymyr::encode_flat_v2` by their names. An input
of a definition can no longer have one of these two names.

| Before | Now |
|---|---|
| `spec.relation(name, each=, slots=spec.slots(a, b))` | `spec.relation(name, each, a + b)`, or a tuple of slots |
| `spec.input.object_rows(name, arity=2)`, `rows.objects` | `rows = spec.input.rows(name)`, `rows.objects("objects", 2)` |
| `spec.input.sequence(name, keep_last=)`, `seq.item` in a node | `spec.input.rows(name, keep_last=)`, the rows themselves |
| `signed_atom_masks`, `tagged_bindings(...).bindings(...)` of a sequence | `signed_masks`, `bindings(...).of(...)` |
| `SequenceRing(count, head, **fields)` | `RowRing(count, head, **columns)`, with `first=` for references |
| `event_relations(...)` with a target per tuple | also `event="name"`: a node per literal and action of the log |
| `step = spec.entities(...)`, `step[...]` of the item of a sequence | the same; `step` is a `NodeSet`, and `step[facts]` names the node of a literal's item, too |
| `spec.collection(name)`, `batch.collection(name)` | `spec.nodes[name]`, `batch.nodes(name)`, with the sets of a preset |
| `source_index` as a field | the `entity_ref` of the nodes |
| `spec.predicate_slots(...)`, `spec.binding_slots(...)` | `facts.objects`, `actions.objects`; `objects_as("arity0")` for another nullary policy |
| `relation.prepend_tuple_target(group)` | `event_relations(..., targets=True)` for an event log; else `spec.targets(group, nodes)` |
| `ItemFacts`, `ItemBindings`, `Collection`, `EntityRef` | `Facts`, `BindingItems`, `NodeSet`, `NodeRef` |

### Sizes

Goal literals that hold and that do not are in different relations now, and goal nodes add an argument to each tuple
of theirs. Fixed capacities (`capacities=`, `obs_capacities=`) that were measured with the old default can be too
small or too large: take them from `encoder.capacity_bounds(...)` or measure them again, and check
`batch.sizes["overflow"]`.

### Horizons

A `horizon_mode="full"` horizon lists the unsatisfied goal literals only at its root. `unsatisfied_at="states"` lists
them at every node, as with `"unsatisfied"` in the old `goal_derivations`.

### Environments and operators

- `mymyr.rl.gym` with `observation="graph"` shows the split goal; `graph_options={"goal_derivations": ()}` gives the
  graph without the goal.
- `literal_slots` of JAX arrays gives JAX arrays and a status, `(kinds, slots, status)`, and `literal_masks` of them
  JAX masks; both need an encoder as their source and an explicit `num_layers` with layers, and work under `jax.jit`.
- The argument `entities` of the torch operator `mymyr::bounded_actions` is named `actions`: a bound on the encoded
  actions, which need no entities. The operator has a seventh result, `succ`: the states that the actions lead to, for a
  definition that reads them.

### Names and fields of the environments

| Before | Now |
|---|---|
| `EnvState.task_id`, `env_id`, `sampling_seed` (JAX) | `task_ids`, `env_ids`, `sampling_seeds` |
| `Observation.state`, `task_id` (JAX) | `states`, `task_ids` |
| `Env(final_state=False)`, `info["final_state"]` (JAX) | `env.step(..., final=False)`, `info["final_states"]` |
| `InstanceSampler.weights` | `InstanceSampler.thresholds`, the cumulative distribution as uint32 |
| one `visited_status` for all environments of a `BatchedEnv` or a `CpuEnvPool` | one per environment, int32 `[N]`; the pool's is a copy, `None` without `track_visited` |
| `EnvBatch::visited_status_per_row` (C++) | gone: `visited_status` has a word per row |
| `EnvConfig::sampling` (C++) | `EnvConfig::instance_thresholds` |

`StepResult`, `Rollout` and JAX's `EnvState` have new fields among the old ones ([episode
records](rl.md#episode-records) and [action costs](rl.md#action-costs)): read them by name, not by position. For the
same reason the torch operators `mymyr::reset`, `mymyr::step` and `mymyr::step_sync` have new arguments.

### Behaviour of the environments

- `BatchedEnv` and `PlanningEnv` without `device=` are on torch's default device (`torch.set_default_device`), as
  torch's own functions are.
- An `InstanceSampler` with weights draws from one table of 32-bit integers on every backend. With the same seed about
  `num_instances` in 2^32 of the weighted draws give another instance than before; uniform draws are the same.
- An action whose `total-cost` effect has no value in a state is [not
  applicable](parsing-and-tasks.md#semantics) there, in environments, expansions and searches alike.
- Every `when` of an action counts for its cost, also when several have the same condition: the cost of
  `(when (p) (increase (total-cost) 3)) (when (p) (increase (total-cost) 4))` is 7 where `(p)` holds.
- Under `torch.compile` with its default backend, inductor, a function of two or more steps returned the `states`,
  `task_ids`, `count`, `at_goal` and goal masks of a later step in the results of an earlier one. The results of
  `step` and `observation` are now those of their own step on every backend. A `clone()` of your own is
  still subject to it: see [Transition ownership and replay](rl.md#transition-ownership-and-replay).

### Goals and values of state rows

The [functions of state rows](conventions.md#rows-of-states) take NumPy arrays, torch tensors on the CPU and CUDA and
JAX arrays on the CPU and a GPU, trace under `torch.compile`, `jax.jit` and `vmap`, and give their results where the
arrays are.

| Before | Now |
|---|---|
| `rl.goal_test(states, gpos, gneg)` | `rl.is_goal(table, states, task_ids, goals=(gpos, gneg))` |
| `rl.goal_count(states, gpos, gneg)` | `rl.num_unsatisfied_goals(table, states, task_ids, goals=(gpos, gneg))` |
| `rl.is_goal(..., framework=)`, `rl.numeric_values(..., framework=)` | no `framework`: the result is in the framework and on the device of the rows |
| `table.initial_states(task_ids)`, `suite.initial_states(task_ids)` | `rl.initial_states(table, task_ids)`, whose rows have `table.words` atom words whatever the ids are |
| `rl::goal_test`, `rl::goal_count`, `rl::is_goal` in `rl/expand.hpp` (C++) | `rl::row_goals` in `rl/row_goals.hpp` |
| `cuda::ChunkGenerator::goal_count` (C++) | `count_goal_states`: it counts goal states |

- The [goal count](conventions.md#names) has one meaning: a repeated literal counts once, and numeric constraints and a
  statically false goal count too. The heuristic `"goal_count"`, `layer_order="goal_count"` and SIW can expand other
  states and find other plans for tasks with such goals than before.
- `max`, `add`, `ff`, `set_additive`, `h2`, `lmcut` and `lmcount` are infinite for a goal that is statically false, and
  `heuristic="perfect"` ends with `UNSOLVABLE` there in place of an error.
- `ff` and `set_additive` choose among the operators that reach a proposition at its final cost by the lowest level and
  then the smallest operator id, as the CUDA heuristics did, in place of the order of the search queue. Values, relaxed
  plans, preferred operators and the plans and node counts of searches that use them can differ from before where a tie
  decides: in random relaxed tasks 8 to 10 % of the unit-cost values and 1 to 2 % of the others. `max`, `add`, `h2` and
  `lmcut` keep their values. The lifted evaluation of states outside the grounding keeps its own order.
- `rl.RowHeuristic(table, kind)` values rows of many instances at once with `max`, `add`, `ff`, `set_additive`, `h2`,
  `goal_count` or `blind`, as float32 and a status, on NumPy arrays, torch tensors on the CPU and on CUDA (eager,
  `torch.compile`, `vmap`, CUDA graph capture) and JAX arrays on the CPU and on a GPU (`jax.jit`, `vmap`, `lax.scan`,
  inside XLA's command buffers), without a wait after the first use. Its values
  equal `search.Heuristic`'s. `rl.row_status` and the other functions of rows keep their bits; the heuristic adds 64 for
  a state outside the relaxed grounding.
- `mymyr.cuda.Heuristic` is removed. `rl.RowHeuristic(task, kind)` takes its place:

  | `mymyr.cuda.Heuristic` | `rl.RowHeuristic` |
  |---|---|
  | `Heuristic(task, kind, costs=, max_operators=, max_scratch_bytes=)` | `RowHeuristic(task, kind, ...)`; a table or suite in place of the task |
  | `h.evaluate(cuda_words)`: uint32, `DEAD_END` for a dead end | `h(rows).value`: float32, `+inf` for a dead end |
  | `h.evaluate(states)`: NumPy float64, waits | `h(states).value`: float32 on the host, or give device rows |
  | `evaluate(..., stream=)` | the current torch stream, or XLA's |
  | `ctx=` | the default context of the rows' device |
  | `variant=`, `block_threads=`, `warp_groups=`, `max_blocks=`, `force_global=` | gone: none changed a value |

  `cuda.astar` and `cuda.gbfs` keep their options.
- `rl.goal_masks` and the `goal_masks()` of a task, a table and a suite raise `ValueError` for every goal that masks
  over the fluent atoms do not decide: also for numeric constraints, a statically false part and a positive literal over
  an atom that no reachable state has, not for derived literals alone. Environments with `goals=True` refuse those goals
  in the same way. `rl.is_goal` decides every goal, and `encoding.goal_masks` makes the goal inputs of encoders.
- Task id -1 is a padding row for the functions of rows, also in host memory: it does not raise there.
- State rows and goal masks that repeat one row in memory (`np.broadcast_to`, `torch.expand`) are read as what they show
  in host memory. On a device calls such as `rl.expand` raise `TypeError` for them: pass a contiguous copy.

### Numeric tasks in JAX

`mymyr.encoding.jax.encode`, `register` and `mymyr.rl.jax.Env(observation=)` take an encoder of a table with numeric
functions, on the CPU and on CUDA, in place of raising `ValueError` ("no numeric output buffer"): the rows are
`[N, 2 (W + NN)]` halves, `batch.numeric_values` is `float32` (`float64` with `numeric_dtype='float64'`, which needs
`jax_enable_x64` as `index_dtype='int64'` does), and `capacities` takes the key `numeric` as the torch op does. The
size words of a batch with numeric values are one more, `device_sizes` `[7, 2]`: the seventh is the number of
numeric values. Code that unpacks `device_sizes` of such batches by its length sees the new word; the six before it are
as they were. The target `mymyr_encode_flat` has one more attribute (`numeric`) and one more result
(`numeric_values`, after `history_dt`), so a call written against the target itself needs both. See
[Numeric functions](encoding.md#numeric-functions) and [Encoding inside JAX](encoding.md#encoding-inside-jax).

### Action rows of numeric tables on CUDA and in JAX

`encoder.encode(rows, actions=...)` on CUDA (torch tensors, the torch op, environments with `obs_actions=True`) and
`mymyr.encoding.jax.encode(..., actions=...)` encode the action rows of a table with numeric functions, in place of
raising `ValueError` ("do not encode numeric state rows"), exact and with capacities, and equal to the CPU's batch. A
definition that reads the states after the actions takes `succ` rows with their numeric words; the device evaluates the
derived atoms of those states where no axiom reads a numeric value, and otherwise asks for `derived=` (the message
names the states after the actions). The expansion of numeric rows still waits for the host: a call with capacities that
expands the rows itself, and an environment with `obs_capacities` and `obs_actions=True`, over a numeric table in torch
on CUDA, are refused with a message that says to encode without capacities or to expand first and pass the labels.
