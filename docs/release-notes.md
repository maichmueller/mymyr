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
  actions, which need no entities.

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
