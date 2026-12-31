# Native relational encoding

`mymyr.encoding` encodes states of classical and numeric tasks into relational graphs: one graph per state, with the
task's objects as entities and, for every relation of an `EncodingSchema`, the tuples of the state's atoms (and, for
numeric tasks, of its numeric function terms with their values). It runs in C++, reads native state words directly, and
needs no model framework. The result is a batch of flat arrays that every framework imports without a copy. Options
follow the [API conventions](conventions.md).

A graph holds only what its state, its instance and the inputs of the call have: an entity per object of the instance,
a tuple per atom, the auxiliary entity and a predicate's virtual node only when a tuple of the graph uses them, and a
goal, action or history entity only for a goal literal, an action or a step that the graph has. No entity or tuple
stands for something absent, and no node is reserved for a catalog entry that the state does not fill, so the graphs
of a small instance and of a large one differ only in how much they hold. A model that is
trained on the graphs of small instances reads those of larger ones of the same domain unchanged: the relation ids are
a function of the domain and the options alone.

```python
import numpy as np
import mymyr
from mymyr import encoding

task = mymyr.Task.from_text("tests/data/tasks/gripper__prob05.txt")
encoder = encoding.FlatRelationEncoder(task)
state = task.initial_state
batch = encoder.encode([state])
assert batch.num_graphs == 1

at = encoder.relation_id("at")
assert batch.relation_counts[0, at] == sum(str(atom).startswith("(at ") for atom in state.atoms())
assert not batch.relation_args.flags.writeable
assert np.array_equal(encoder.encode(state).relation_args, batch.relation_args)
```

The encoder is used by the other modules as well:

- [Reinforcement learning](rl.md#encoding-the-pools-states): the states of a CPU environment pool, mapping a chosen
  action entity back to the expansion row and to the environment's action, reusing a batch's memory with `into=`, and
  [the rows of a suite](rl.md#several-domains) as one batch per domain.
- [Datasets that encode on load](datasets.md#training-data-encoded-on-load) with a collate function, and the storage of
  [encoders, schemas and batches](datasets.md#encoders-schemas-and-batches).
- [State spaces and search frontiers](search.md#encoding-the-states-of-a-search) as encoder input, and horizons built
  from a state space's arrays.
- [The Weisfeiler-Leman hierarchy](wl.md) of the graphs of any encoder: what a network can tell apart in them, for the
  [batches of NumPy, torch and JAX](wl.md#tensors-and-devices).

## Encoders and options

Every encoder is built from a `Task`, a `TaskHandle` or a one-domain `rl.TaskTable` and keyword options:

| Class | Encodes | Options |
|---|---|---|
| `FlatRelationEncoder` | one graph per state | all but the horizon options |
| `SimpleEncoder` | one [Simple graph](#the-simple-graph) per state | those of `FlatRelationEncoder` but `outputs` (fixed to `('simple',)`) |
| `FlatHorizonEncoder` | one graph per [horizon](#horizons-and-transitions) | all but the history options; `horizon_mode` is required |
| `FlatRootedHorizonEncoder` | a horizon seen from its root | those of `FlatHorizonEncoder`, with other defaults |
| `FlatTransitionEncoder`, `FlatTransitionEffectsEncoder` | the [transitions](#transitions) of states | all but the history and the horizon mode (fixed), `sibling_relation` and `cousin_relation` |
| `EncodingSchema` | nothing: the [relation catalog](#the-relation-catalog) | all; none is required |

| Option | Values | Default | What it changes |
|---|---|---|---|
| `goal_derivations` | a collection of `'plain'`, `'satisfied'`, `'unsatisfied'`, `'added_satisfied'`, `'added_unsatisfied'`, `'kept_satisfied'`, `'kept_unsatisfied'` | `('satisfied', 'unsatisfied')` | which [goal relations](#goals) a predicate has |
| `nodes` | a collection of the [node names](#nodes-and-targets), or `None` | `None`: the objects, the actions of `include_actions` (not in a horizon) and what `targets` names | which items have an entity of their own |
| `targets` | a collection of the node names but `'object'`, and `'state'` in a horizon | `()`; `('state',)` with a horizon | which of these entities the batch lists as targets |
| `goal_node_in` | `'every'`, `'plain'` | `'every'` | whether a goal's node is in [every relation of the goal](#nodes-and-targets) or in the plain one alone |
| `max_goal_level` | 0 to 3 | 0 | the [subgoal](#subgoals) levels beyond the goal |
| `repeated_literals` | `"every"`, `"lowest"`, `"highest"` | `"every"` | placement of literals listed at several goal levels |
| `include_static` | bool | `True` | the state relations of the static predicates (the types included) |
| `include_derived` | bool or `'domain'` | `True` | the state relations of the derived predicates; `'domain'` removes every relation of the [helpers](#the-relation-catalog) normalization introduces and keeps the declared ones |
| `include_numeric` | bool | `True` | the [numeric](#numeric-functions) relations and `numeric_values` |
| `nullary` | `'auxiliary'`, `'arity0'`, `'omit'` | `'auxiliary'` | the relations of nullary predicates: tuples over the [auxiliary entity](#lanes), tuples without an argument, or none |
| `equality` | bool | `False` | the relations of the equality predicate `=` |
| `predicate_virtual_nodes` | bool | `False` | a [virtual node](#predicate-virtual-nodes) per predicate in its tuples |
| `include_actions` | bool | `True` | one relation per action schema, filled from `actions` ([Actions](#actions)) |
| `history` | bool | `False` | the [history](#history) relations |
| `history_max_steps` | `None` or an int of at least 1 | `None` (all steps) | how many of a row's newest history steps are encoded |
| `history_actions` | bool | `False` | a history relation per action relation: the [action of each step](#actions-of-history-steps) |
| `history_order` | bool | `False` | the `_hist_next_` relation of [consecutive steps](#actions-of-history-steps) |
| `layout` | `'graph'`, `'relation'` | `'graph'` | the order of the cells ([Layouts](#layouts-and-omitted-arrays)) |
| `index_dtype` | `'int32'`, `'int64'` | `'int32'` | the dtype of the index arrays |
| `numeric_dtype` | `'float32'`, `'float64'` | `'float32'` | the dtype of `numeric_values` |
| `emit_counts` | bool | `True` | whether the batch has `relation_counts` |
| `entity_arrays` | `'always'`, `'auto'` | `'always'` | `'auto'` omits `entity_role` and `entity_ref` when they carry no information |
| `statics` | `'repeat'`, `'shared'` | `'repeat'` | `'shared'` stores the static tuples once per instance ([Shared statics](#shared-statics)) |
| `outputs` | a collection of `'relations'`, `'simple'` | `('relations',)` | the relation arrays, the [Simple graph](#the-simple-graph) or both |
| `constant_labels` | bool | `False` | a Simple node label of its own for each constant of the domain |
| `horizon_mode` | `'full'`, `'delta'`, `'action'`, `None` | per encoder | the [horizon](#horizons-and-transitions) variant; `None` is no horizon |
| `root_policy` | `None`, `'include'`, `'encode_only'`, `'exclude'` | `None` without a horizon; `'include'` with one | whether a horizon's root is a state entity and a target |
| `parent_relation` | bool | `False` | the `_parent_` relation of a horizon's edges |
| `sibling_relation`, `cousin_relation` | bool | `False` | the [kinship](#rooted-horizons) relations of a horizon's nodes |
| `unsatisfied_at` | `'root'`, `'states'` | `'root'` | where a full horizon lists the [unsatisfied goals](#horizons-and-transitions): at its root alone, or at every node |

`FlatRootedHorizonEncoder` defaults to `horizon_mode='full'`, `root_policy='encode_only'` and `parent_relation=True`;
the transition encoders to `root_policy='exclude'`. For `EncodingSchema` without a horizon, `root_policy` reads `None`
(`None` and `'include'` are accepted, and `'encode_only'` and `'exclude'` raise `ValueError`). A value outside its choices
raises `ValueError` naming the allowed ones, an option a class does not take `TypeError`
(`FlatRelationEncoder(task, horizon_mode='full')`), and a `FlatHorizonEncoder` with `horizon_mode=None` raises
`ValueError`: a horizon encoder has no mode without a horizon.

**Invalid combinations** raise `ValueError` when the schema is made:

- nodes or targets of a kind the encoding has no relation of (subgoals without `max_goal_level >= 1`, actions without
  `include_actions`, history items without `history`, goals whose [part](#nodes-and-targets) has no relation), targets
  without nodes, and two names for the same goals; `goal_node_in='plain'` with divided goals; `history_max_steps`,
  `history_actions` or `history_order` without `history`;
- in a horizon mode, kept derivations, and added ones unless the mode is `delta`; `nodes` or `targets` other than
  states, objects, goals and subgoals, added parts of the goals among them ([goal nodes of a
  horizon](#goal-nodes-of-a-horizon)), and `goal_node_in='plain'` with goal nodes; `state` targets without a horizon
  mode; `history` together with a horizon mode; the action horizon mode without `include_actions`; `parent_relation`,
  `sibling_relation`, `cousin_relation` or a `root_policy` other than `include` without a horizon mode; a horizon mode
  over a domain with fluent numeric functions, whatever `include_numeric` says;
- `statics='shared'` together with a horizon mode or with the `'simple'` output; no `outputs`; `constant_labels`
  without the `'simple'` output, with a definition (`spec=`), or for a table whose instances have no common constants;
  the `'simple'` output with `predicate_virtual_nodes` or `entity_arrays='auto'`; and, without the `'relations'` output,
  a `layout` other than `'graph'` or `emit_counts=False`.

An encoder has the properties of its schema (`schema`, `options`, `relation_names`, `relation_id(name)`,
`relation_lanes`, ...), its `table` and the `table_fingerprint` of that table.

### The relation catalog

`mymyr.encoding.EncodingSchema(table_or_task, **options)` is the relation catalog of an encoding: which relations a
batch holds, with their arities, lanes and slot roles. It is a function of the domain and the options, never of the
instances of a table, so tables over one domain give the same relation ids to the same relations.

- **Names and order.** Relations are named `[+]on[g][sat]`: a sign for goal and history relations, the predicate or
  action schema name, `[hist]`, a goal level (`[g]`, `[sg]`, `[ssg]`, `[sssg]`) and a derivation (`[sat]`, `[unsat]`,
  `[sat+]`, `[sat-]`). State relations carry the plain name, numeric relations the prefix `[num]`. The history
  relations of the steps' actions (`history_actions`) are named for their action relation with `[hist]` and no sign
  (`move[hist]`, `name#arity[hist]`), the order of the steps `_hist_next_`. The catalog is
  sorted by name, bytewise, with the numeric relations last; a relation's id is its position. `relation_lanes`,
  `relation_signs`, `relation_levels`, `relation_derivations`, `relation_predicates`, `relation_compiled` and
  `relation_schemas` describe each relation, `relation_arities` the encoded arity of its tuples and
  `relation_slot_roles` each position of them; `schema.schema_history_relations` gives the history relation of each
  action schema (empty without `history_actions`).
- **What is listed.** Every domain predicate and action schema, the helper predicates of quantified conditions
  (`@domain-<k>`, see [helper predicates](parsing-and-tasks.md#helper-predicates)) included; the predicates only a
  problem's axioms define (`@problem-<k>`) are not. Goal relations exist for every
  predicate except the types `object` and `number`. The equality predicate `=` is left out unless `equality=True`; the
  state relations of the static predicates (the types included) and of the derived predicates can be dropped
  (`include_static`, `include_derived=False`); their goal and history relations stay. `include_derived='domain'`
  removes every relation of the helpers, the derived predicates that normalization introduces for universal
  quantifiers and quantified effect conditions: their state relations (the truth of the condition a helper stands
  for, an action's applicability, say) and every goal, subgoal, history and horizon relation the options would give
  them. Every other predicate keeps all the relations the options ask for, the derived predicates the domain declares
  (`:derived`) included. An instance's goal never names a helper of the domain: a goal part that is not a literal
  becomes a derived predicate of the problem alone, which no catalog lists under any `include_derived`, and the
  instance's goal is its [encoding goal](#goals). A goal, subgoal layer or history step of a row (`goals=`,
  `subgoals=`, `history=`) that sets a helper's atom bit has no relation to hold that literal under `'domain'` and is
  refused ([Goals](#goals)). The front end marks the helpers where it creates them and names them `@domain-<k>`, a name
  no declared predicate can have; `relation_compiled` tells their relations apart, and a task read from the text format
  keeps the mark (predicate kind `C`). Nullary predicates have relations of
  arity 1 (slot role `auxiliary_slot`); with `nullary='arity0'` they have no argument slot, only the leading slots of
  their relation (a state relation without predicate virtual nodes has arity 0); with `nullary='omit'` they have none.
  `slot_role_names` and `entity_role_names` list the nine basic roles each, whether or not a relation has them; with
  nodes or targets of a [part](#nodes-and-targets) of the goals they list all built-in ones, 12 slot and 24 entity
  roles. An action relation holds the schema's full parameter list (the written parameters and the ones normalization
  adds for existential variables). Schemas of one name and arity (a disjunctive precondition splits an action) share one
  relation; a name with several arities has one relation `name#arity` per arity. The catalog lists only relations a
  graph can have tuples in.
- **Fingerprint.** `schema_fingerprint` hashes the catalog (names, lanes, arities, slot roles) and the options that
  shape the output but not the catalog (`targets`, with `nodes` and `goal_node_in` where the targets alone do not say
  them, layout, index type, `numeric_dtype` where values are stored, history, `history_max_steps`, `history_actions` and
  `history_order`, horizon mode, root policy and, for a full horizon that lists the unsatisfied goals,
  `unsatisfied_at`), `repeated_literals` (always with subgoal relations, otherwise only for a nondefault value),
  `statics='shared'` (the repeated form adds nothing to the hash), the outputs and, with `constant_labels`, the names of
  the constants, and which arrays are omitted: `relation_counts` (`emit_counts=False`) and `entity_role` / `entity_ref`
  (implicit entity arrays); an encoding that stores every array has one fingerprint however it was asked for. It does
  not depend on declaration order, on predicate ids, on the process or on the build.

The philosophers domain declares the derived predicates `blocked` and `blocked-trans`; its universal quantifiers
become the helpers `@domain-0` and `@domain-1`:

```python
phil = mymyr.Task.from_pddl("tests/data/pddl/philosophers/domain.pddl", "tests/data/pddl/philosophers/p03-phil4.pddl")
every = encoding.EncodingSchema(phil)
declared = encoding.EncodingSchema(phil, include_derived="domain")
derived = lambda s: [n for n, lane in zip(s.relation_names, s.relation_lanes) if lane == "derived"]
assert derived(every) == ["@domain-0", "@domain-1", "blocked", "blocked-trans"]
assert derived(declared) == ["blocked", "blocked-trans"]
assert {n for n, c in zip(every.relation_names, every.relation_compiled) if c} == \
    set(every.relation_names) - set(declared.relation_names)  # [+]@domain-0[g][sat], @domain-0, ...
assert declared.options["include_derived"] == "domain"
```

## Encoding states

`encoder.encode(states, task_ids=None, *, derived=None, goals=None, actions=None, subgoals=None, history=None,
previous=None, previous_derived=None, framework=None, threads=1, pool=None, capacities=None, into=None,
drop_noops=False, witness_pruning=False)` returns a `FlatBatch`. It is reentrant: one encoder serves any number of
concurrent calls. `actions` is an expansion of the rows, or `True` to expand them here, with `drop_noops` and
`witness_pruning`.

- **`states`:**
  - an array of state words `[N, W]` of any DLPack framework: u64 words, or u32 halves `[N, 2W]` that are reinterpreted
    as the little-endian halves of the words (the layout JAX uses);
  - or a `State` or a list of `State`s, which are packed first (the output is then NumPy).

  The rows of a numeric table are `[N, W + NN]`: the atom words, then the table's `numeric_words` numeric words
  ([Numeric functions](#numeric-functions)); `State`s of a numeric task are packed that way. A row may be wider than
  its instance needs: the words past the instance's own are padding and are not read. A row narrower than its
  instance, or one that sets an atom bit its instance does not have, raises `ValueError`.
  `FlatRelationEncoder(lazy_task)` and `SimpleEncoder(lazy_task)` use `lazy_task.frozen()` as their table source.
  They accept the lazy task's `State`s and translate their set atom bits into one scratch row per worker. A flat
  encoder over a table of frozen twins also accepts those lazy States with the corresponding `task_ids`. Raw arrays,
  `derived`, `goals`, `subgoals`, `history` and `actions` use the twin's slots and table. Literal mask helpers called
  with the encoder use these slots too. The batches have the twin table's fingerprint, equal to an independent parse
  with the same frozen options. `encoder.table` exposes the twin; pickling the encoder preserves the lazy source and
  rebuilds its twin. An atom absent from a reachable twin raises `ValueError` naming the atom. Lazy States retain
  their compact storage; only the scratch row has the twin's width. Horizon and transition encoders require fixed rows.
- **`task_ids`:** the instance of each row, an int32 array or a sequence of ints. It is required for a table of several
  instances. A `State` must be a state of the task of its row (the table's instance named by its task id): a `State`
  of another `Task` object is accepted when that task has the same `fingerprint()` and `encoding_fingerprint()` (for
  example a second parse of the same file), and refused with a `ValueError` naming the row and the instance otherwise.
- **`derived`**, **`goals`**, **`actions`**, **`subgoals`** and **`history`** are the inputs of the
  [derived atoms](#derived-atoms), [goals](#goals), [actions](#actions), [subgoals](#subgoals) and
  [history](#history) of the rows; each applies to every row of the call.
- **`previous`**, with **`previous_derived`**, is the state before each row, for an encoder that [compares the goals
  with it](#goals-newly-reached-and-undone), and for no other one.
- **`framework`:** `"numpy"`, `"torch"`, `"jax"` or `"dlpack"`; by default the framework of `states` (NumPy for
  `State`s).
- **`threads`:** the threads that encode the batch (default 1; 0 means one per hardware thread; at most 64 or four per
  hardware thread, whichever is more). The result does not depend on it: a batch is byte-identical for every thread
  count. Threads pay off for large batches only: waking a thread costs as much as encoding hundreds of graphs, so every
  thread gets at least 1024 graphs, and a batch of up to 1024 graphs (a single state included) is encoded on the calling
  thread whatever the count. The encoder keeps pools of worker threads of the last count used: calls in sequence reuse
  one, and calls that run at once (from several Python threads) each take a pool of their own, so they encode in
  parallel. A change of the count rebuilds them (calls of one encoder with different counts, from several threads,
  rebuild them back and forth: give each such caller its own `pool`). The pools belong to the process that made them:
  after `os.fork()` the child makes its own.
- **`pool`:** a `mymyr.rl.ThreadPool` that you hold, like `rl.expand`'s: it is used instead of `threads` and shared by
  the calls that name it (one batch runs on it at a time).
- **`capacities`** and **`into`:** fixed array sizes and the reuse of a batch's memory
  ([Capacities and buffer reuse](#capacities-and-buffer-reuse)).

Rows in CUDA memory are encoded on the GPU ([Encoding on the device](#encoding-on-the-device)). Every invalid input (a
task id out of range, a missing `task_ids`, a `State` of another task, a malformed `derived` array, rows of a numeric
table without their numeric words) raises `ValueError`; a batch that needs more indices than the index type holds
raises `OverflowError` (`index_dtype='int64'` lifts the limit).

## The batch

For `G` graphs and `R = schema.num_relations` relations, with `I` the index type (`int32` by default, `int64` with
`index_dtype='int64'`); entity ids are batch-global, and graph `g`'s first entity is `entity_offsets[g]`:

| Array | dtype, shape | Meaning |
|---|---|---|
| `task_ids` | int32 `[G]` | the instance of each row |
| `num_objects` | I `[G]` | the objects of the instance (the auxiliary entity is not counted) |
| `entity_offsets` | I `[G + 1]` | graph `g`'s entities are `[entity_offsets[g], entity_offsets[g + 1])` |
| `entity_role` | uint8 `[E]` | the role of each entity ([below](#entities)); omitted when implicit |
| `entity_ref` | I `[E]` | what each entity stands for ([below](#entities)); omitted like `entity_role` |
| `relation_counts` | I `[G, R]` | the tuples of cell `(g, r)`, in both layouts; omitted with `emit_counts=False` |
| `relation_offsets` | I `[G * R + 1]` | segment `s` holds the tuples `[offsets[s], offsets[s + 1])`; cell `(g, r)` is `s = g * R + r`, or `r * G + g` in the relation layout |
| `relation_arg_offsets` | I `[G * R + 1]` | the same offsets into `relation_args` |
| `relation_args` | I `[A]` | the entities of the tuples, tuple after tuple, `relation_arities[r]` per tuple |
| `goal_complete` | uint8 `[G]` | 1 iff the goal relations hold the whole goal; present iff the schema has goal relations |
| `target_offsets` | I `[G + 1]` | graph `g`'s targets are `[target_offsets[g], target_offsets[g + 1])`; present iff the schema has targets |
| `target_entity` | I `[T]` | the entity of each target, graph after graph, in entity order |
| `target_group` | uint8 `[T]` | the group of each target, an index into `encoder.target_group_names`: 0 goal, 1 subgoal, 2 action, 3 history, 4 state, and with goals [divided](#nodes-and-targets) by whether they hold the groups of their parts, from 5 |
| `history_offsets` | I `[G + 1]` | graph `g`'s history steps are `[history_offsets[g], history_offsets[g + 1])`; present iff the schema has history |
| `history_entity` | I `[S]` | the entity of each history step, graph after graph, oldest first |
| `history_dt` | int32 `[S]` | the `dt` of each history step |
| `numeric_values` | float32 or float64 `[T_num]` | the value of each numeric tuple ([Numeric functions](#numeric-functions)) |
| `static_task_ids`, `static_offsets`, `static_arg_offsets`, `static_args`, `static_relations` | | the shared static tuples; present iff `statics='shared'` ([Shared statics](#shared-statics)) |

With `outputs` holding `'simple'`, a batch also has the [Simple graph](#the-simple-graph)'s arrays, and without
`'relations'` it has none of the `relation_*` arrays.

The scalars `version`, `num_graphs`, `num_relations`, `layout` (0: graph, 1: relation), `index_dtype` (0: int32,
1: int64), `schema_fingerprint` (the schema's fingerprint as a signed 64-bit value), `table_fingerprint` (the table's
`TaskTable.fingerprint`, likewise: the task ids of two batches name the same instances iff the values agree),
`statics` (0: the static tuples are repeated in every graph, 1: [shared](#shared-statics)), with `numeric_values`
`numeric_dtype` (0: float32, 1: float64) and `numeric_relations` (the number of numeric relations, the last ones of the
catalog), and with the Simple graph `simple_node_labels` and `simple_edge_labels` come with `batch.as_dict()`.

The tuples of a cell are the atoms of its predicate in the lexicographic order of their objects, so the atom slot
layout of a task (`atoms='auto'`, `'reachable'`, `'dense'`) never reaches a model. A static tuple appears once per
graph (with `statics='shared'`, once per instance of the batch). In the graph layout, encoding a slice of a batch gives
the slice of the batch's encoding with the offsets rebased (`entity_ref` needs no rebase); in the relation layout a
slice's cells lie in `R` separate runs, so it is encoded, not cut.

`batch.as_dict(framework)` exports the scalars and arrays without a copy; `batch.<array name>` exports one array in the
batch's framework. NumPy arrays are read-only; do not mutate the shared buffers through frameworks whose tensor APIs
cannot enforce that flag. The batch owns its memory and stays valid after the encoder, the task and the inputs are
gone. `batch.schema` is its `EncodingSchema`, and `batch.sizes` is `None` unless the batch was encoded with
[capacities](#capacities-and-buffer-reuse).

The metadata helpers in `mymyr.encoding` work in the batch's NumPy, torch or JAX framework, including batches from
streams and suites. Passing a `SuiteBatch` returns a dict of results by domain, a `SuiteObservation` of an environment
a tuple; entity and graph ids are local to each domain's batch. They compute arrays on request and add nothing to
`as_dict()` or `nbytes`.

| Function | Shape, dtype | Meaning |
|---|---|---|
| `entity_counts(batch)` | `[G]`, I | entities per graph |
| `tuple_counts(batch)` | `[G]`, I | tuples per graph, in either layout, including with `emit_counts=False`; shared static blocks are separate |
| `entity_graph(batch)` | `[E]`, I | the graph of each entity, for pooling |
| `entity_roles(batch)` | `[E]`, uint8 | stored roles, or the implicit object and auxiliary roles |
| `object_mask(batch)` | `[E]`, bool | whether each entity is an object |
| `object_entities(batch)` | `[sum(num_objects)]`, I | batch-global object entity ids, graph after graph |
| `target_graph(batch)` | `[targets]`, int64 | the graph of each target slot, for a softmax or a sum over each graph's targets |
| `target_mask(batch, *names)` | `[targets]`, bool | whether each target slot is one of the targets `names` ([Goals a policy chooses](#goals-a-policy-chooses)) |
| `tuple_columns(batch)` | four arrays `[args]` | `TupleColumns(tuple, position, relation, live)`: the tuple, the position in it and the relation of each entry of `relation_args` (int64), and whether the entry is used (bool) |
| `tuple_graph(batch)` | `[T]`, I | the graph of each tuple, in either layout |
| `tuple_relation(batch)` | `[T]`, I | the relation id of each tuple |
| `target_tuples(batch)` | `[N]`, I | the tuple that each entry of `target_entity` stands for: a goal literal, subgoal, action or history tuple |

```python
from mymyr.encoding import entity_counts, entity_graph, object_entities, object_mask, tuple_graph, tuple_relation

sizes = entity_counts(batch)
pooling_index = entity_graph(batch)
objects = object_entities(batch)  # graph g contributes num_objects[g] ids
is_object = object_mask(batch)
relation, graph = tuple_relation(batch), tuple_graph(batch)  # the cell of each tuple
```

All but `object_entities` support `jax.jit`, `torch.compile` and CUDA graph capture without reading device values on the
host. Inside `torch.compile` the batch must be a `DeviceFlatBatch`, not a `FlatBatch` in host memory. Their
shapes include capacity: per-graph entries past the live graph count are zero; unused entity entries point to the last
live graph (live count − 1, or -1 with no live graphs), with role 0 and object mask False. `E` is the stored entity
extent, or the scalar entity capacity retained by a device/JAX batch with implicit arrays. Host batches with
implicit arrays have no entity capacity storage, so their per-entity results cover only the live entities.
When wrapping the raw torch op's outputs with `DeviceFlatBatch.from_arrays`, supply `entity_capacity=` if entity
arrays are implicit and per-entity helpers will be used. Unused target slots map to the last live graph too, or to
graph 0 with none, so `target_graph` is always an index; unused argument slots have `live` False and 0 elsewhere. int64
results are int32 in JAX without 64-bit types. `object_entities` has a data-dependent result length:
it cannot run under `jax.jit` or CUDA graph capture, and selecting objects on CUDA waits to allocate the result.
Use `object_mask` inside compiled or captured computations.

The tuple indices of `tuple_columns`, `tuple_graph`, `tuple_relation` and `target_tuples` count the batch's tuples in
its order, whatever the layout and with or without the counts. `T` is the number of tuples of a host batch. For a device
or JAX batch it is a bound that the shapes give: the extent of `relation_args`, and that of `num_objects` for every
relation without arguments. An index without a tuple has relation 0 and the last live graph, and a target past the live
ones the tuple -1. The tuples of [shared static blocks](#shared-statics) have no index. A goal node that stands in
several relations, in `[+]on[g]` and `[+]on[g][sat]` say, stands for its first tuple in the order of the batch.
`target_tuples` raises `ValueError` for a batch without targets and for a horizon batch, whose targets, states and
goals, are in many tuples.

Per-graph object sizes are already `batch.num_objects`; the source of each relation is `batch.schema.relation_lanes`
([Lanes](#lanes)).

`tuple_columns` turns the relation arrays, in either layout, into the edges between tuples and entities that a
message-passing network computes on. `tuple` numbers the tuples of the batch as `relation_offsets` counts them (the
tuples of cell `c` are `relation_offsets[c]` up to `relation_offsets[c + 1]`), so its values are below the argument
capacity plus one per graph and relation without arguments. A layer of a relational network, with shapes that depend
on the capacities only, so that it compiles and captures:

```python needs-torch
import torch


class RelationalLayer(torch.nn.Module):
    """Every tuple combines its relation and the entities at its positions; every entity sums its tuples' answers."""

    def __init__(self, relations, width, positions=8):
        super().__init__()
        self.relation = torch.nn.Embedding(relations, width)
        self.read = torch.nn.Parameter(torch.randn(positions, width))
        self.write = torch.nn.Parameter(torch.randn(positions, width))
        self.combine = torch.nn.Sequential(torch.nn.Linear(width, width), torch.nn.ReLU())

    def forward(self, entities, args, columns, tuples):
        used = columns.live[:, None]
        given = entities.index_select(0, args) * self.read.index_select(0, columns.position)
        given = given + self.relation(columns.relation)
        read = torch.where(used, given, 0)
        messages = self.combine(read.new_zeros((tuples, read.shape[1])).index_add(0, columns.tuple, read))
        answer = messages.index_select(0, columns.tuple) * self.write.index_select(0, columns.position)
        answer = torch.where(used, answer, 0)
        return entities + torch.zeros_like(entities).index_add(0, args, answer)


torch_batch = encoder.encode([state], framework="torch")
columns = encoding.tuple_columns(torch_batch)
layer = RelationalLayer(torch_batch.num_relations, 16)
tuples = len(torch_batch.relation_args) + torch_batch.num_graphs * torch_batch.num_relations  # an upper bound
embedding = layer(torch.zeros(len(torch_batch.entity_role), 16), torch_batch.relation_args.long(), columns, tuples)
assert embedding.shape == (len(torch_batch.entity_role), 16)
assert torch.equal(torch.bincount(columns.relation[columns.position == 0], minlength=torch_batch.num_relations),
                   (torch_batch.relation_counts.sum(0) * (torch.tensor(encoder.relation_arities) > 0)).long())
```

### Observation bytes

`batch.nbytes` is the total payload bytes; `batch.nbytes_by_array` is a fresh dictionary of array names to bytes.
They use shape and dtype metadata, without exporting tensors, allocating device memory or waiting for the device.
The API is the same for CPU, torch and JAX batches, including relations, Simple, numeric values, actions, horizons,
shared statics and capacity outputs. Capacity reports include unused entries; JAX scan/vmap reports include stacked
axes. Device counts are included under `device_sizes`, `device_static_sizes` and `device_graphs` when exposed.
Scalars, alignment, allocator overhead, inputs, schemas and scratch are excluded.

An HGraph view reports its backing batch, including capacity; arrays produced on request by `ptr` or `edge_index`
are separate allocations. Suite batches and observations include their domain batches and row mappings, with names
such as `batches.0.relation_args`. `datasets.EncodedRows` includes `graphs.*`, task ids and labels. Named aliases are
counted separately; retained input action expansions are excluded. These are payload sizes, not allocator or process
memory measurements.

```python
sizes = batch.nbytes_by_array
assert sizes == {name: array.nbytes for name, array in batch.as_dict().items() if isinstance(array, np.ndarray)}
assert batch.nbytes == sum(sizes.values())
print(batch.nbytes, batch.nbytes / batch.num_graphs, sizes)  # total, bytes per state, breakdown
```

### Entities

A graph's entities come in blocks, each present only when the options and the inputs give it entities:

| Block | Role (`entity_role`) | `entity_ref` |
|---|---|---|
| the objects of the instance, in the task's object order | 0 `object` | the instance-local object id: `task.objects[entity_ref]` is its name |
| the auxiliary entity, when the graph has a tuple over it (a nullary atom with `nullary='auxiliary'`, or a nullary numeric function with `'auxiliary'` or `'omit'`) | 8 `auxiliary` | -1 |
| the goal nodes | 2 `goal`, or by [part](#nodes-and-targets) 9 `goal_satisfied` to 14 `goal_kept_unsatisfied` | the [literal key](#nodes-and-targets) of the goal |
| the subgoal nodes | 3 `subgoal`, or by part 15 `subgoal_satisfied` to 20 `subgoal_kept_unsatisfied` | the literal key of the subgoal |
| the action entities | 4 `action` | the action's canonical successor index: its row among its state's rows of `actions`, or the row's `index` |
| the history step entities | 5 `history` | the step's index among the row's valid steps |
| the history target entities | 6 `history_target` | the tuple's index among the graph's tuples in graph-major order |
| the state entities of a horizon | 7 `state` | the graph-local node index |
| the predicate virtual nodes | 1 `predicate_virtual` | the id of the predicate's key relation |

Every `entity_ref` is graph-local or a property of the catalog: it is the same in either layout, whatever the graph's
place in the batch, so slices, streams and collation need no rebase. An object's instance-local id is also
`entity - entity_offsets[g]`.

The **graph-major tuple index** of a history target entity counts the tuples of its graph cell after
cell in relation order, so the graph's first tuple has index 0 in either layout. In the graph layout the tuple is
`relation_offsets[g * R] + entity_ref`; in the relation layout, subtract the counts `relation_counts[g, 0]`,
`relation_counts[g, 1]`, ... from `entity_ref` until the rest `j` falls into a cell `(g, r)`, and the tuple is
`relation_offsets[r * G + g] + j`. Such an entity is the first argument of its tuple. With `goal_node_in='plain'` the
goal and subgoal nodes refer to their tuples in the same way.

### Layouts and omitted arrays

`layout='graph'` (the default) stores the tuples graph by graph; `layout='relation'` stores them relation by relation
across the graphs, so one relation's tuples of the whole batch are contiguous (a good fit for per-relation message
passing). Both hold the same tuples in the same order within a cell; only the order of the cells differs: a permutation
of the segments. `relation_counts`, the entity arrays (`entity_ref` included) and the target arrays are equal in both.

`emit_counts=False` drops `relation_counts`; the count of a cell is the difference of two consecutive
`relation_offsets`. `entity_arrays='auto'` drops `entity_role` and `entity_ref` when they carry no information: every
entity is an object (role 0, `entity_ref` the instance-local id) or the auxiliary entity (role 8, ref -1), which holds
without goal, subgoal, action and history nodes, `predicate_virtual_nodes`, `history` and a horizon mode
(`schema.implicit_entities` and `encoder.implicit_entities` tell, `batch.implicit_entities` is the batch's flag).
Omitted arrays raise `AttributeError` on the batch and are absent from `as_dict()`.

## Lanes

A relation's lane (`schema.relation_lanes`) says what fills its tuples:

- **fluent**, **derived** and **static**: the atoms of the row, the [derived atoms](#derived-atoms) (given or
  evaluated) and the atoms of the instance, each atom in the relation of its predicate, with its arguments as the
  tuple. The types are static unary predicates, so `object` has one tuple per object. The `=` predicate has relations
  only with `equality=True`.
- the **nullary** atoms, as `nullary` chooses. With `'auxiliary'` (the default) all nullary atoms of a graph share one
  auxiliary entity, and each one is the unary tuple over it; the graph has the auxiliary entity exactly when it has such
  a tuple. With `'arity0'` a nullary atom is a tuple without an argument: its cell counts it in `relation_counts` and
  has no entry in `relation_args`, and no graph has an auxiliary entity. With `'omit'` there are no nullary predicate
  relations; a graph has the auxiliary entity only for the tuple of a nullary [numeric function](#numeric-functions).
  The nullary literals of goals, subgoal layers and history steps follow the same choice: tuples over the auxiliary
  entity, or tuples of their leading slots alone (the node of a goal that has one, the step entity of a history tuple,
  the predicate's virtual node).
- **goal**, **goal_derivation** and **goal_satisfaction**: the [goal](#goals) and [subgoal](#subgoals) literals;
- **action**: one tuple per action of the state ([Actions](#actions));
- **history**: the literals of the row's [history](#history) steps, their [actions and order](#actions-of-history-steps);
- **numeric**: one tuple per numeric slot of the instance ([Numeric functions](#numeric-functions));
- **parent**, **sibling** and **cousin**: the edges of a horizon and the kinship of its nodes
  ([Horizons and transitions](#horizons-and-transitions)).

A call without `subgoals`, `history` or `actions` has no tuples in their relations.

```python
blocks = mymyr.Task.from_text("tests/data/tasks/blocks__probBLOCKS-8-0.txt")  # handempty is nullary
choices = {v: encoding.FlatRelationEncoder(blocks, nullary=v) for v in ("auxiliary", "arity0", "omit")}
encoded = {v: e.encode(blocks.initial_state) for v, e in choices.items()}
assert choices["auxiliary"].describe(encoded["auxiliary"], 0).relations["handempty"] == (("auxiliary",),)
assert choices["arity0"].describe(encoded["arity0"], 0).relations["handempty"] == ((),)
assert "handempty" not in choices["omit"].relation_names

# an arity-0 cell counts its tuples and has no arguments; no graph has the auxiliary entity
handempty = choices["arity0"].relation_id("handempty")
assert choices["arity0"].relation_arities[handempty] == 0 and encoded["arity0"].relation_counts[0, handempty] == 1
assert int(encoded["arity0"].entity_offsets[-1]) == int(encoded["auxiliary"].entity_offsets[-1]) - 1 == 8
```

### Goals

The goal of an instance is `Task.encoding_goal` read as a set of ground literals (a conjunction, with `forall`
expanded where the front end can). `goal_complete` is 0 for an instance whose goal had a conjunct it could not expand
and for one with a literal that the options leave out although a state can change its truth (a nullary literal under
`nullary='omit'`); a left-out literal of a static predicate has a fixed truth and leaves the goal complete.
A literal is placed in the relations of its predicate, `[+]` for a positive and `[-]` for a negative one. With the
default `goal_derivations=("satisfied", "unsatisfied")` the goal is split in two, per predicate and sign:

- `[+]on[g][sat]` holds the literals that hold in the state (a positive literal whose atom is true, a negative one
  whose atom is false);
- `[+]on[g][unsat]` holds the literals that do not.

`"plain"` in `goal_derivations` gives the relation `[+]on[g]` of every goal literal, whether it holds or not. Together
the two parts are the whole goal, so the plain relation is there only when it is named: `("plain", "satisfied")` lists
every goal and marks those that hold.

The literals of fluent and derived predicates are evaluated against the state words with the goal's masks; those of
static predicates and of atoms without a slot (not reachable by any state) have a fixed truth and form the constant part
of the goal. A statically false literal is still emitted: in `[unsat]` for a positive literal over a false atom, or in
`[sat]` for a negative one, and in its plain relation if there is one. Goal literals whose predicate has no goal
relation (equality without `equality=True`, nullary atoms with `nullary='omit'`, the types) are not encoded. A cell
lists its tuples in the lexicographic order of their arguments, constant part and masked literals merged.

#### Goals newly reached and undone

The parts `added_satisfied`, `added_unsatisfied`, `kept_satisfied` and `kept_unsatisfied` divide the literals that hold
and those that do not by the **previous state** of the row: whether the literal had the same truth there.

| Part | Holds in the state | Held in the previous state | Relation |
|---|---|---|---|
| `added_satisfied`: newly satisfied | yes | no | `[+]on[g][sat+]` |
| `kept_satisfied`: still satisfied | yes | yes | `[+]on[g][sat=]` |
| `added_unsatisfied`: newly unsatisfied | no | yes | `[+]on[g][sat-]` |
| `kept_unsatisfied`: still unsatisfied | no | no | `[+]on[g][unsat=]` |

Each part is chosen on its own, for the relations (`goal_derivations`), the nodes (`nodes=("object",
"goal_added_satisfied")`) and the targets (`targets=("goal_added_unsatisfied",)`), of the goal and of the subgoal
levels. The satisfied and the unsatisfied literals stay the division without them.

- **`previous=`** gives the state before each row, in the form of `states` (an array of as many words, or `State`s of
  the row's instance). An encoder with one of these parts needs it (`encoder.reads_previous`), and any other encoder
  refuses it. At the first state of an episode pass the state itself: every literal is then a kept one. The previous
  state is not a step of the [history](#history), and nothing else of it is encoded. The reinforcement learning
  environments keep the previous states of such an observation encoder
  [themselves](rl.md#observations-that-compare-the-goals-with-the-previous-state).
- The goal and the subgoal layers are the row's own, and their literals are compared in the two states. A constant
  literal has the same truth in both.
- Derived literals are compared by their truth in each state: the encoder evaluates the axioms of both, unless
  `previous_derived=` gives the words of the previous state as `derived=` does those of the row.
- In a [`delta` horizon](#horizons-and-transitions) the added parts compare a node with its root, which takes the place
  of the previous state.

```python
gripper_goals = mymyr.Task.from_text("tests/data/tasks/gripper__prob05.txt")
progress = encoding.FlatRelationEncoder(
    gripper_goals, goal_derivations=("satisfied", "unsatisfied", "added_satisfied"),
    targets=("goal_added_satisfied", "goal_kept_unsatisfied"))
assert progress.reads_previous and "[+]at[g][sat+]" in progress.relation_names
before = gripper_goals.initial_state
after = gripper_goals.successor_states(before)[0]
changed = progress.encode([before, after], previous=[before, before])
assert encoding.target_mask(changed, "goal_kept_unsatisfied").all()      # one move reaches no goal
```

#### Nodes and targets

`nodes` says which items of a graph have an entity of their own, and `targets` which of these entities the batch lists
in `target_offsets`, `target_entity` and `target_group` as the candidates of a model's choice. An item has one node,
whatever the relations that hold it.

| Name | Items | Role code | Target group |
|---|---|---|---|
| `'object'` | the objects; every encoder has them | 0 `object` | no target |
| `'goal'` | every literal of the goal, divided into the parts that `goal_derivations` names | those of its parts, or 2 `goal` | those of its parts, or 0 `goal` |
| `'goal_satisfied'`, `'goal_unsatisfied'` | the literals that hold, that do not | 9, 10 | 5, 6 |
| `'goal_added_satisfied'`, `'goal_added_unsatisfied'` | those [newly satisfied, newly unsatisfied](#goals-newly-reached-and-undone) | 11, 12 | 7, 8 |
| `'goal_kept_satisfied'`, `'goal_kept_unsatisfied'` | those still satisfied, still unsatisfied | 13, 14 | 9, 10 |
| `'goal_plain'` | every literal of the goal, undivided | 2 `goal` | 0 `goal` |
| `'subgoal'` | the literals of the [subgoal levels](#subgoals), divided like the goal's | those of its parts, or 3 `subgoal` | those of its parts, or 1 `subgoal` |
| `'subgoal_satisfied'`, `'subgoal_unsatisfied'`, `'subgoal_plain'` | their parts, or all of them undivided | 15, 16, 3 | 11, 12, 1 |
| `'subgoal_added_satisfied'`, `'subgoal_added_unsatisfied'`, `'subgoal_kept_satisfied'`, `'subgoal_kept_unsatisfied'` | their parts against the previous state | 17 to 20 | 13 to 16 |
| `'action'` | the ground actions of the [expansion](#actions) | 4 `action` | 2 `action` |
| `'history'` | the literals and actions of the [history](#history) steps | 6 `history_target` | 3 `history` |

- **`nodes=None`**, the default, gives nodes to the objects, to the actions of an encoder with action relations, and to
  whatever `targets` names. A target of a part of the goals gives nodes to all goals that `goal_derivations` has a
  relation of: `targets=("goal_unsatisfied",)` lists the open goals, and the satisfied ones are nodes that are no
  targets. Name the nodes yourself for another choice.
- **`'goal'` is every goal.** With the split of the default it stands for both parts, each goal in the role and the
  group of its part. With the four added and kept parts in `goal_derivations` it stands for the four; a part named
  beside the one that it divides (`("satisfied", "unsatisfied", "added_satisfied")`) adds its relation and leaves the
  division of `'goal'` as it is. With `"plain"` in `goal_derivations` the goals are one undivided group, with the role
  and the group `goal`; the names of the parts divide them there too. A schema has the codes of the parts only if its
  nodes or targets are divided; the codes of the names are the same in all schemas (`schema.entity_role_names`,
  `schema.target_group_names`).
- **A goal has one node and is listed once**, so the names of one option divide the goals: `"goal_satisfied"` together
  with `"goal_added_satisfied"` raises `ValueError`, `"goal_kept_satisfied"` is the rest. `nodes` and `targets` may
  divide them differently.
- **Which relations start with the node.** A relation starts with the node of its item exactly when all its items have
  one: with nodes for every goal `[+]on[g][sat]`, `[+]on[g][unsat]` and `[+]on[g]` do, with nodes for the open goals
  alone only `[+]on[g][unsat]` does. So the arity of a relation is a matter of the options and never of a state. A state
  relation never holds a goal's node: the atom `on(a, b)` and the goal `on(a, b)` are two items. Without `'action'` in
  `nodes` an action tuple holds its objects alone, and a schema without parameters follows `nullary` as a nullary
  predicate does.
- **Order.** The goal nodes follow the objects and the auxiliary entity and are numbered by the names of their plain
  relations (`[+]at[g]` before `[-]at[g]`), then by the objects, whatever part they are in; the subgoal nodes follow
  them. The targets of a graph are in the order of their entities.
- **`entity_ref` is the literal key**, `16 * slot + 4 * level + 2 * derived + negative`: the literal's slot among the
  fluent or derived atoms of its instance, its level (0 for the goal, `l` for the subgoal level `l`), whether the atom
  is derived and whether the literal is negative. The key of a goal is the same in every state. A constant literal has
  no slot and the reference `-2 - k`, `k` its row among the constant literals of its graph and level (those of the
  instance's goal, or the row's own `GoalMasks.constants`).

```python
split = encoding.FlatRelationEncoder(task, targets=("goal",))
split_batch = split.encode([task.initial_state])
assert split.options["nodes"] == ("object", "goal_satisfied", "goal_unsatisfied", "action")
assert set(np.asarray(split_batch.target_group).tolist()) <= {5, 6}

open_goals = encoding.FlatRelationEncoder(task, targets=("goal_unsatisfied",))        # the same nodes, fewer targets
assert open_goals.relation_names == split.relation_names
undivided = encoding.FlatRelationEncoder(task, goal_derivations=("plain", "satisfied"), targets=("goal",))
assert undivided.options["nodes"] == ("object", "goal", "action")
```

`goal_node_in="plain"` puts the node of an undivided goal into the plain relation alone, as its first argument, and
leaves the tuples of `[sat]` and `[unsat]` to their objects. The goal's `entity_ref` is then the index of its tuple
among the graph's tuples in [graph-major order](#entities) instead of a key. It needs `"plain"` in `goal_derivations`
and undivided goals.

**`goals=`** gives every row a goal of its own instead of its instance's: `(goal_pos, goal_neg)` or
`(goal_pos, goal_neg, goal_derived_pos, goal_derived_neg)`, masks over the fluent (derived) atom slots, the fluent pair
as `rl.goal_masks` returns it. The arrays are `[N, W]` (`[N, D]` for the derived pair), u64 words or u32 halves, or
`[1, W]` for one goal that every row shares. These masks and the row's constant literals (below) define the row's whole
goal, and its `goal_complete` is 1. Under `include_derived='domain'` the helpers that normalization introduces have no
relation, so a derived mask bit of a helper atom (in a row's goal, its subgoal layers or the history steps it encodes)
would leave part of the goal out: the host raises `ValueError` naming the literal and saying that `'domain'` leaves the
helpers out, the device and the JAX targets flag the row invalid (`invalid_input`); `goal_masks`, `subgoal_masks`,
`history_masks` and `literal_masks` of such an encoder raise for the literal at once (CUDA `literal_masks` sets status 4
and skips it). Masks built from a `Task` or `TaskTable` know no options and hold the helper's bit; under
`include_derived=True` it is encoded. With subgoal layers, `repeated_literals` decides which [levels](#subgoals) hold
these literals. The masks of a row may be wider than its instance needs (the extra words are padding); a mask that is
narrower, or one that sets an atom bit its instance does not have, raises `ValueError`. Without the derived pair a row's
derived goal part is empty. The masks of `rl.goal_masks` (`table.goal_masks()`) are the instance's goal over fluent
slots, for the goals that such masks decide: they raise `ValueError` for a goal with derived literals, numeric
constraints, a statically false part or a positive literal over an atom that no reachable state has. A call with these
masks gives the same batch as a call without `goals` for an instance whose goal is complete and has no literal over a
static predicate or over an atom without a slot (literals that hold in every state, its constant part); `goal_masks`
below makes the masks of any goal, with its constant part.

**Goals from literals.** `mymyr.encoding.goal_masks(source, goals, task_ids=None, fixed="decide")` builds the goals of
rows from lists of literals (anything `Task.literal` takes, read in the task of the row's instance) as a `GoalMasks`:
`pos`, `neg` `[N, W]`, `derived_pos`, `derived_neg` `[N, D]` (`None` for a table without derived predicates) and
`unsatisfiable` bool `[N]`; it is the sequence `(pos, neg[, derived_pos, derived_neg])` that `goals=` takes. The source
is an encoder, a `TaskTable` or a `Task`. A literal over a static predicate, or over a fluent or derived atom without a
slot, has a fixed truth and no bit in the masks: `fixed="decide"` leaves it out when it holds and marks its row
unsatisfiable when it fails, `fixed="raise"` raises `ValueError`, and `fixed="encode"` keeps it as a **constant
literal** of its row (and marks the row unsatisfiable when it fails, as `"decide"`). The constant literals are
`GoalMasks.constants`, int32 `[N, K, 3 + A]` (`A` the widest domain predicate's arity): per row up to `K` literals, each
its layer (0 for a goal), its table predicate id, 1 for a negative literal (else 0) and its instance-local objects
padded with -1; a row's literals are strictly ascending, they end at its first row with a negative predicate, and
from that row on all of its rows are -1 (`[1, K, 3 + A]` is one list for every row). Arrays wider than `3 + A` are
fine, narrower ones raise `ValueError`. They are encoded as the instance's goal encodes its constant part: in the plain relation, and in `[sat]` or
`[unsat]` by their fixed truth, merged with the masked literals of their cell. `instance_constants=True` adds the constant part of each row's instance goal to the row's constant
literals (a part that fails marks the row unsatisfiable), so that the instance's own goal literals as a row goal encode
as the instance's goal does. With `"decide"` a
row goal differs from the instance's goal in its constant part: the instance's goal lists its static literals as
constant tuples, such a row goal lists the slotted literals only; both have `goal_complete` 1. `encode(goals=)` takes
the constant literals from the masks object (`goals.constants`), on the host, the device and in JAX alike; a plain
tuple of masks has none. A constant literal that is not ascending, has a layer other than 0, a sign other than 0 or 1,
an id out of range or a slot (the masks hold such a literal), and a row that is not all -1 after the end of a row's
literals, raise `ValueError` on the host and are invalid input on the device. `literal_masks(source, predicates, objects, positive, rows, num_rows, task_ids=None, fixed="decide",
instance_constants=False)` builds the same from arrays: table predicate ids `[K]` (indices into
`table.predicate_names`), instance-local object ids `[K, k]` padded with -1, the sign and the row of each literal, and
the instance of each row. `literal_slots(source, predicates, objects, task_ids=None)` is the lookup itself: the
`LiteralKind` of each literal (`FLUENT`, `DERIVED`, `STATIC_TRUE`, `STATIC_FALSE`, `UNREACHABLE` for an atom without a
slot, `INVALID` for ids out of range) and its slot (-1 for the kinds without one).

```python
from mymyr import rl

goal_task = mymyr.Task.from_pddl("tests/data/pddl/goals/domain.pddl", "tests/data/pddl/goals/static_true.pddl")
row_goals = encoding.goal_masks(goal_task, [["(lit a)", "(heavy t1)"], ["(lit b)", "(heavy t2)"]])
assert row_goals.unsatisfiable.tolist() == [False, True]  # (heavy t1) holds, (heavy t2) fails: both are static
lit = rl.as_table(goal_task).predicate_names.index("lit")  # a table predicate id
a = goal_task.atom("(lit a)")
kind, slot = encoding.literal_slots(goal_task, [lit], [list(a.object_indices)])
assert kind.tolist() == [encoding.LiteralKind.FLUENT] and slot.tolist() == [a.slot]

# the instance's goal literals as a row goal, the static ones kept as constant literals: the instance's encoding
own_goal = encoding.goal_masks(goal_task, [["(lit a)", "(heavy t1)", "(not (heavy t2))"]], fixed="encode")
heavy = rl.as_table(goal_task).predicate_names.index("heavy")
t1, t2 = goal_task.atom("(heavy t1)").object_indices[0], goal_task.atom("(heavy t2)").object_indices[0]
assert own_goal.constants.tolist() == [[[0, heavy, 0, t1, -1], [0, heavy, 1, t2, -1]]]
goal_encoder = encoding.FlatRelationEncoder(goal_task)
as_instance = goal_encoder.encode([goal_task.initial_state])
as_rows = goal_encoder.encode([goal_task.initial_state], goals=own_goal)
expected = as_instance.as_dict()
assert all(np.array_equal(expected[k], array) for k, array in as_rows.as_dict().items())
# another fluent goal, with the instance's constant part
other_goal = encoding.goal_masks(goal_task, [["(lit b)"]], instance_constants=True)
assert np.array_equal(other_goal.constants, own_goal.constants)
```

#### Goals a policy chooses

The `entity_ref` of a goal node is the [key](#nodes-and-targets) of its literal, so a policy that picks a goal target
names a literal, and that literal can be the goal of another encoder, of an environment or of a subgoal. These
functions go from a choice to its literal and back:

| Function | Result | Meaning |
|---|---|---|
| `target_mask(batch, *names)` | bool `[targets]` | the target slots of the kinds `names`: any name of `targets`, `"goal"` standing for every goal in whichever groups the batch has them, and `"goal_satisfied"` also for the newly and the still satisfied ones; also `"state"` for a horizon and the target groups of a [relation definition](#relation-definitions) |
| `goal_of_target(batch, slots)` | int64 `[G]` or `[G, K]` | the key of the goal or subgoal at slot `slots[g]`, counted within graph `g` as for [`action_of_target`](#targets-actions-and-rows); -1 for a slot of -1, past the graph's targets or of another kind |
| `goal_masks_of(source, keys, task_ids=None, fluent_only=False)` | `GoalMasks` of `[N]` rows | the literal of each key as the whole goal of its row, for `encode(goals=)`, or with `fluent_only=True` for the `reset(goal_pos=goals.pos, goal_neg=goals.neg)` of environments with `goals=True`; an empty goal for a key of -1 |
| `literal_keys(source, predicates, objects, positive=True, level=0, task_ids=None)` | int32 `[N]` | the keys of literals given as arrays, as `literal_slots` takes them; -1 for a literal without a slot |
| `literal_text(source, keys, task=0)` | list of `str` | the literals as `Task.literal` reads them, for keys of instance `task` |

A key names the same literal of its instance in every state, so keys of different steps can be compared, stored and
counted. It is no position in `Task.encoding_goal`, and the keys of two instances are not related. A goal literal of
fixed truth has no slot and no action changes it: its reference is -2 or less, `goal_of_target` gives it as it is,
`goal_masks_of` refuses it, and `encoder.entity_names` names its node. `targets=("goal_unsatisfied",)` keeps the
literals that hold out of the choice; a constant literal that fails is then still a target. With
`goal_node_in="plain"` the goal nodes have no keys, and `goal_of_target` raises `ValueError`.

`source` is an encoder, a `TaskTable`, a `Task`, a `SuiteEncoder` or a `TaskSuite`; for a suite `task_ids` and `task`
are global and the predicate ids those of each row's domain. The level of a key does not matter to `goal_masks_of`.
Without `task_ids` it checks a key against the largest instance of the source; `encode` refuses a bit that the row's
instance does not have. The goals of environments have literals of fluent predicates only: the bit of a derived literal
is in `goals.derived_pos` or `goals.derived_neg`, which no environment takes, and `goals.pos` and `goals.neg` alone are
then an empty goal. `fluent_only=True` refuses its key instead, as it refuses one that names no literal.

```python
gripper_task = mymyr.Task.from_text("tests/data/tasks/gripper__prob05.txt")
high = encoding.FlatRelationEncoder(gripper_task, targets=("goal_unsatisfied",))   # chooses one of the open goals
low = encoding.FlatRelationEncoder(gripper_task, targets=("action",))              # acts towards one goal
gripper_states = [gripper_task.initial_state, gripper_task.successor_states(gripper_task.initial_state)[0]]
choices = high.encode(gripper_states)
assert encoding.target_mask(choices, "goal").all()
picked = np.array([0, 3])                                   # a target of each graph, by its place in the graph
keys = encoding.goal_of_target(choices, picked)
texts = encoding.literal_text(high, keys)
print(texts)                                                # two of the balls, at the other room
acting = low.encode(gripper_states, goals=encoding.goal_masks_of(low, keys), actions=True)
goal_tuples = [n for n in low.describe(acting, 0).relations if "[g]" in n]
assert goal_tuples == ["[+]at[g][unsat]"]                   # the chosen literal is the whole goal

atom = gripper_task.literal(texts[0]).atom                  # the same key from the literal's arrays
predicate = rl.as_table(gripper_task).predicate_names.index(atom.predicate.name)
assert encoding.literal_keys(high, [predicate], [list(atom.object_indices)]).tolist() == keys[:1].tolist()
```

The results are arrays of the framework and device of the batch, or of the keys and literals given. Arrays in host
memory raise `ValueError` for a key or literal that is invalid. On a device and in JAX nothing is read on the host:
`literal_keys` returns `(keys, status)` and `goal_masks_of` sets `GoalMasks.status`, a scalar that is 4 if a key or
literal was invalid, whose row then has the key -1 or an empty goal. `literal_text` runs on the host and waits for keys
on a device. See [Encoding on the device](#encoding-on-the-device) for CUDA graphs and `torch.compile`, and
[Encoding inside JAX](#encoding-inside-jax) for `jax.jit`.

### Actions

**`actions=`** is the `rl.Expansion` of the same states over the same table (`rl.expand(table, states, task_ids)`), on
the host: the encoder reads its action rows, the labels of the successors, instead of recomputing the applicable
actions. The expansion must hold the states of the call in order (`actions.num_states` equals the rows), with every
row's actions in the canonical order that `rl.expand` writes (ascending action schema, then ascending binding), and
must not have overflowed. It must be over the encoder's own table, or over a table whose instance for each row has the
same `fingerprint()` and `encoding_fingerprint()`; any other expansion, a label narrower than the table's, or a schema
or object the instance lacks raises `ValueError`. `actions` needs the action relations (`include_actions=True`, the
default). **`actions=True`** expands the rows in the call instead: the batch equals the encoding of
`rl.expand(table, states, task_ids, drop_noops=..., witness_pruning=...)` with the call's `drop_noops` and
`witness_pruning`, which are the options of the environment that takes the actions
([Expanding and encoding in one call](#expanding-and-encoding-in-one-call)). An expansion that `rl.expand` pruned (a
witness expansion, which keeps the rows of a subset of the actions) encodes exactly the rows it has.

Every distinct action of the state is one tuple of the action relation of its schema `name`, and the tuple is always
`(action entity, o_1, ..., o_k)`: the **action entity** (after the goal and subgoal entities) followed by the binding
`(o_1, ..., o_k)`. The binding holds the parameters the schema binds: a parameter that normalization collapsed
([Unused parameters](parsing-and-tasks.md#unused-parameters)) is not an argument, as its object would be the same
representative in every tuple. A schema with no parameters has the unary tuple `(action entity)` and takes no auxiliary entity. A
schema that the front end split in several (a disjunctive precondition) shares one relation, and an action that two of
its schemas both give is one tuple: the relation lists each binding once. There is no limit on the schemas of a
relation.

The action entities exist whenever the batch has action tuples, unless [`nodes`](#nodes-and-targets) leaves `'action'`
out; `targets` says whether they are also targets. They are
numbered in the order of the action relations (relation id, then tuple). The entity's `entity_ref` is the **canonical
successor index** of the action: its row among the rows of its own state in the expansion (the first one for a binding
listed by several schemas), which is the action an environment takes. The row of the expansion is
`actions.offsets[g] + entity_ref`, so `actions.action(row)` is the action and `actions.succ[row]` its successor: a
policy that picks an action entity picks that row ([Targets, actions and rows](#targets-actions-and-rows) has the maps).

An expansion that dropped its no-op successors (`rl.expand(..., drop_noops=True)`: the actions whose successor equals
the state, unless every successor of the state is one) lists a subsequence of the canonical rows and carries `index`,
each row's position in the full order. The encoder reads it: the entity of a kept action has the `entity_ref` it has
in the encoding of the full expansion, so `action_indices` gives the same environment actions, and the dropped
actions have no entity. `action_rows` finds the row of graph `g` whose `index` is the entity's reference. Streams store
`index` with the labels, and the rows of every state must have a strictly ascending `index` (else `ValueError`).

```python
from pathlib import Path

import numpy as np
import mymyr
from mymyr import encoding, rl

floortile = Path("tests/data/ipc/floortile-ipc/train")
tiles = mymyr.Task.from_pddl(floortile / "domain.pddl", floortile / "p01.pddl")
table = rl.as_table(tiles)
states = [tiles.initial_state, *tiles.successor_states(tiles.initial_state)]
full = rl.expand(table, states, noops=True)
kept = rl.expand(table, states, drop_noops=True)          # without the actions that change nothing
encoder = encoding.FlatRelationEncoder(table, targets=("action",))
batch = encoder.encode(states, actions=kept)               # as encoder.encode(states, actions=True, drop_noops=True)
indices = encoding.action_indices(batch)                   # canonical successor indices, as for `full`
rows = encoding.action_rows(batch, kept)
assert np.array_equal(kept.index[rows], indices)
assert np.array_equal(kept.schema[rows], full.schema[full.offsets[encoding.target_graph(batch)] + indices])
print(full.total, kept.total, len(indices))
```

With `targets=("action",)` the batch also lists the action entities as targets of group 2, after the goal and
subgoal targets of their graph; without it they are entities and tuple arguments only. A call without `actions` has no
action tuples and no action entities.

`actions=` also takes the labels alone, as int32 arrays where the rows are: the `mymyr.rl.ActionRows` of another batch
(`batch.action_rows`) or of an environment's observation, or `(schema, binding, offsets)`. Rows past `offsets[-1]` are
padding. Labels do not name the table they were expanded over: the call checks that they are actions of its rows'
instances, in canonical order. A definition that reads the states after the actions (`actions.after`) needs them beside
the labels: an object with `offsets`, `schema`, `binding` and `succ`, the successor state words `[M, W]` of the rows (and
`derived`, their derived words, where they are at hand). A `status` that is not 0 says that they are not complete. With
`capacities` the batch of an expansion that overflowed (bit 0) is all zero with `sizes['capacity_overflow']`; host calls without them and host
streams raise `ValueError`, and so does every host call with rows of an invalid expansion (bit 1).

Device rows accept a CUDA expansion as `actions=`, its labels in these forms as device tensors, or `expand_flat`'s six
or eleven outputs (with its `index` and `status`). Split-schema runs use the same k-way merge as the host, and action
targets, graph-local references, canonical indices, both layouts and both index widths have identical output. The torch
`encode_flat` op accepts `action_schema`, `action_binding`, `action_offsets` and optional `action_parent`,
`action_index` (the canonical index of each row) and `action_status` (the expansion's device status word, which the
batch's overflow flags report) keyword tensors. In JAX, `actions=` takes the rows that `mymyr.rl.jax.expand_flat` lists
and the labels in the same forms, inside `jit` as well ([Encoding inside JAX](#encoding-inside-jax)). The device takes
action rows only for the relation arrays of a classical table, and so does JAX on either platform.

#### Expanding and encoding in one call

`encoder.encode(states, task_ids, actions=True)` takes host rows (words, or the `State`s that `encode` takes, those of a
lazy task included) and CUDA rows. An exact call sizes the expansion and the encoding by the rows. With `capacities`
both are bounded: the kept action rows by the rows that the most actions of the batch can stand for (`entities` action
entities, or for [actions without nodes](#nodes-and-targets) as many as `args` has arguments for, times the largest
number of schemas that share an action relation), the successors before `drop_noops` drops the no-op ones by the
optional key `successors` (default: the same rows). A batch whose expansion exceeds them has
`sizes['capacity_overflow']` and is all zero, on the CPU exactly when on a device. `SuiteEncoder.encode(...,
actions=True)` does the same per domain, and `EncodingCollate(encoder, actions=True, capacities=...)` for the rows of a
dataset.

The batch keeps the labels of its expansion as `batch.action_rows` (a `mymyr.rl.ActionRows`: `parent`, `schema`,
`binding`, `offsets`, `status` and, with `drop_noops`, `noop` and `index`; `succ_hash` is an environment's), in the
batch's framework and on its device, so the label of a chosen action needs no second expansion. It holds no successor
rows: expand with `rl.expand` where they are needed, or take `EncodedRows.actions`. A batch encoded with an expansion
that the caller made keeps none (`batch.action_rows` is None): `into=` takes such an expansion, not `actions=True`.

A device call with capacities waits for nothing and can be captured after one call on the capture stream; the table's
expansion must then run asynchronously on the device, which the call checks. Inside `torch.compile`, use the op
`encode_flat` with `expand_actions=True` or a `BatchedEnv` with `obs_actions=True`. In JAX,
`mymyr.encoding.jax.encode(..., actions=True, capacities=...)` is the same call under `jax.jit`.

#### Targets, actions and rows

A graph's action targets follow the order of the action relations: relations by name, then their tuples. The actions of
an environment are the positions of the canonical successor order: the table's schemas, then their bindings. **The
place of a target in its graph is therefore not its action, and `target_offsets[g] + action` is not its target.** In
a domain where the two orders agree (blocks) the mistake goes unnoticed; in gripper, whose schemas are not declared in
alphabetical order, it takes another action for most targets, and goal or subgoal targets in front of the action targets
shift the places as well. These maps convert:

| Function | Result | Meaning |
|---|---|---|
| `action_indices(batch, entities=None)` | `[targets]` | the action of each target slot, -1 for other targets and unused slots; of given entity ids, in their shape |
| `action_of_target(batch, slots)` | `[G]` or `[G, K]` | the action of slot `slots[g]`, counted within graph `g`; what `env.step` takes for a sampled target |
| `target_of_action(batch, actions)` | `[G]` or `[G, K]` | the slot, within graph `g`, of action `actions[g]`: the class of a cross-entropy over the graph's targets |
| `action_rows(batch, actions=None, entities=None)` | `[targets]` | the row of the expansion for each target slot; `actions` defaults to `batch.action_rows` |
| `action_entities_of(batch, indices, graphs=None)` | `[N]` or `[N, K]` | the action entity of each action of graph `graphs[i]` (default graph `i`) |
| `action_entities(batch)` | `[action entities]` | the ids of the action entities; its length depends on the data |

Results are int64 (int32 in JAX without 64-bit types) in the batch's framework and on its device, and so are the
arguments: a CUDA batch takes tensors on its device, a host batch any host array or sequence. -1 stands for none in
arguments and results: an action that the state does not have, that the expansion dropped or that is another schema's
duplicate, a slot past the graph's targets, a graph past the live ones. Two targets never have the same action, so
`action_of_target(batch, target_of_action(batch, a))` is `a` wherever the slot is not -1. A schema without action
relations or without action nodes, and for the first three without `"action"` in `targets`, raises `ValueError`.

Only `action_entities` of a device batch waits for the device, to size its result. The other maps have shapes given by
the capacities and the arguments and read nothing on the host, so they run in CUDA graph capture, `torch.compile` and
`jax.jit`. They also check less: a host `FlatBatch` raises `ValueError` for a given entity that is not an action entity
and for an action the expansion lacks, where a device batch answers -1. `torch.func.vmap` and `jax.vmap` map them over
their actions, slots and entities, of host and of device batches (without these checks). The maps and metadata of a
batch of JAX arrays run on the batch's device, whatever JAX's default device is. `target_of_action` of one action per
graph and `action_of_target` do not sort; `[G, K]` actions and `action_entities_of` sort the batch's targets or entities
once.

Over a suite, `action_of_target` and `target_of_action` of a `SuiteBatch` or a `SuiteObservation` take and give one
value per row of the call (per environment), whatever its domain. `action_indices` and `action_rows` give the results by
domain, as the metadata helpers do, -1 throughout for a domain that was encoded without an expansion; entity ids belong
to one batch, so take `batches[d]` for them.

```python
gripper = mymyr.Task.from_text("tests/data/tasks/gripper__prob05.txt")
gripper_encoder = encoding.FlatRelationEncoder(gripper, targets=("action",))
here = [gripper.initial_state, *gripper.successor_states(gripper.initial_state)]
batch = gripper_encoder.encode(here, actions=True)
graphs = encoding.target_graph(batch)
places = np.arange(len(graphs)) - batch.target_offsets[graphs]
print((places != encoding.action_indices(batch)).mean())   # most targets stand at another place than their action

taken = np.zeros(len(here), np.int64)                      # action 0 of every state
slots = encoding.target_of_action(batch, taken)
assert np.array_equal(encoding.action_of_target(batch, slots), taken)
expansion = rl.expand(gripper, here)
rows = encoding.action_rows(batch, expansion)[batch.target_offsets[:-1] + slots]
assert np.array_equal(rows, expansion.offsets[:-1] + taken)
```

Read the few rows of such tables with `index_select` (or `Embedding`): the backward pass of `self.read[position]` adds
every tuple's gradient into the same rows one by one, which on a GPU takes longer than the rest of the network.

A policy over the action targets of device rows, in a step that can be captured: a score per target, a categorical
sample per graph by the Gumbel trick, and the action the environment takes with its log-probability:

```python needs-torch skip-if-no-cuda
import torch


def act(batch, scores):
    """The sampled action of each graph and its log-probability, from a score per target slot."""
    actions, owner = encoding.action_indices(batch), encoding.target_graph(batch)
    graphs = batch.target_offsets.shape[0] - 1
    scores = torch.where(actions >= 0, scores, -torch.inf)              # other targets and unused slots
    perturbed = scores - torch.log(-torch.log(torch.rand_like(scores)))
    best = scores.new_full((graphs,), -torch.inf).scatter_reduce(0, owner, perturbed, "amax")
    slots = torch.arange(len(actions), device=actions.device) - batch.target_offsets[owner]
    winner = torch.where(perturbed == best[owner], slots, 0)
    chosen = owner.new_zeros((graphs,)).scatter_reduce(0, owner, winner, "amax")
    most = scores.new_full((graphs,), -torch.inf).scatter_reduce(0, owner, scores, "amax")
    total = scores.new_zeros(graphs).index_add(0, owner, torch.exp(scores - most[owner]))
    picked = scores.new_zeros(graphs).index_add(0, owner, torch.where(slots == chosen[owner], scores, 0))
    return encoding.action_of_target(batch, chosen), picked - most - total.log()


words = torch.as_tensor(np.asarray(gripper.encode(here)).view(np.int64).copy(), device="cuda:0")
fixed = dict(graphs=len(here), entities=4096, args=16384, targets=1024)
device_batch = gripper_encoder.encode(words, actions=True, capacities=fixed)
action, log_probability = act(device_batch, torch.zeros(1024, device="cuda:0"))
counts = torch.as_tensor(np.diff(expansion.offsets), device="cuda:0")
assert ((action >= 0) & (action < counts)).all() and torch.allclose(log_probability, -counts.float().log())
labels = device_batch.action_rows
row = labels.offsets[:-1] + action                                      # no action was dropped
print(labels.schema[row].tolist(), labels.binding[row].tolist())
```

### Predicate virtual nodes

With `predicate_virtual_nodes=True` a graph has one **predicate virtual node** (the last entities of the graph,
before the node sets of a [definition](#node-sets) that extends the preset) for each predicate that one of its tuples
has a relation of: the relations of a predicate are its state relation, its goal relations (`[+]on[g]`,
`[+]on[g][sat]`, ...) and its history relations. A tuple of such a relation has the node as an
extra argument right before the predicate's own arguments (after the goal entity of a goal tuple that has one); action
tuples have no predicate slot. A node exists only if some tuple uses it, so a predicate without tuples in the graph has
no node, and the nodes are numbered by the name of their predicate (ascending, bytewise), whatever relations the schema
keeps. The node's `entity_ref` is the id of the predicate's key relation: its plain state relation, or for a predicate
without one (a static or derived predicate whose state relation is dropped) its first relation in the catalog (C++:
`EncodingSchema::virtual_key`). The nullary atoms of a predicate are the tuple over its node and the auxiliary entity,
or over its node alone with `nullary='arity0'`.

### Derived atoms

The derived atoms of a row (the atoms that the task's axioms define) fill the derived state relations and decide which
derived goal and subgoal literals hold (`[sat]`, `[unsat]`). By default the encoder evaluates them, and only for rows
whose instance has derived relations in the schema. **`derived=`** gives them instead: the derived atom words of each
row, `[N, D]` u64 (or u32 halves), as `rl.expand(..., derived=True)` computes them for the successors ([Derived
words](rl.md#derived-words)). The given words take precedence over the evaluation.

### Subgoals

With `max_goal_level = L` the schema has, for every predicate and sign, goal relations of the levels 1 to `L` besides
the goal's: `[+]on[sg]`, `[+]on[ssg]`, `[+]on[sssg]` and the variants of their parts (`[sat]`, `[unsat]`, `[sat+]`,
...), as `goal_derivations` says. **`subgoals=`** gives the layers of every row, `(pos, neg)` or `(pos, neg,
derived_pos, derived_neg)`: masks over the fluent (derived) atom slots, `[N, L', W]` (`[N, L', D]` for the derived pair)
with `L'` at most `max_goal_level`, or `[1, L', W]` for layers that every row shares; u64 words or u32 halves. It needs
`max_goal_level >= 1` and goal relations. Layer `l` of a row (`l = 0, 1, ...`) fills the relations of level `l + 1`; a
row may have fewer layers than the schema has levels (the missing ones are empty). Masks narrower than the instance, or
with a bit the instance does not have, raise `ValueError`, as for `goals`. `mymyr.encoding.subgoal_masks(source, layers,
task_ids=None, fixed="raise")` builds them from lists of literals (per row, per layer) as a `LayerMasks`: `pos`, `neg`
`[N, L', W]`, the derived pair and `unsatisfiable` bool `[N, L']`, the sequence `subgoals=` takes. A subgoal of fixed
truth (static, or an atom without a slot) raises `ValueError` by default; `fixed="decide"` leaves it out or marks its
layer unsatisfiable, as `goal_masks` does for a row, and `fixed="encode"` keeps it as a constant literal of its layer
(`LayerMasks.constants`, the form of `GoalMasks.constants` with the layer `l` of each literal; it fills level `l + 1`).
`literal_masks(..., layers=, num_layers=)` builds the layers from arrays.

```python
layer_encoder = encoding.FlatRelationEncoder(goal_task, max_goal_level=1)
layers = encoding.subgoal_masks(layer_encoder, [[["(lit b)", "(heavy t1)"]]], fixed="encode")
assert layers.constants.tolist() == [[[0, heavy, 0, t1, -1]]] and not layers.unsatisfiable.any()
layered = layer_encoder.encode([goal_task.initial_state], subgoals=layers)
heavy_sg = layer_encoder.schema.relation_names.index("[+]heavy[sg][sat]")
assert layered.relation_counts[0, heavy_sg] == 1  # (heavy t1) holds: at level 1, from the constant literal
```

`repeated_literals` decides where a literal listed at several levels is encoded. The goal is level 0, below all
subgoal layers; the sign is part of the literal, so positive and negative literals are placed independently.

| Value | Placement | Literal in the goal and layers 0 and 2 |
|---|---|---|
| `"every"` (default) | each level holds exactly its input; the goal holds its whole goal | levels 0, 1 and 3 |
| `"lowest"` | once, at the lowest level that lists it | level 0 |
| `"highest"` | once, at the highest level that lists it; lower levels lose it | level 3 |

For a literal in layers 0 and 2 only, `"every"` puts it at levels 1 and 3, `"lowest"` at level 1, and `"highest"`
at level 3. The policy applies to every literal, the constant literals of the goal and of the layers included, using
a row's own `goals` when given. `goal_complete` is unchanged by placement:
a goal literal moved to a subgoal level is still represented in the graph. With no subgoal layers the option has
no effect. History steps are independent of goal levels.

Every cell is a set of strictly ascending tuples: a literal listed twice in one layer is one tuple. The `[sat]` and
`[unsat]` variants follow the placement and contain the level's literals that hold, or do not hold, in the row's
state. The numbers of goal and subgoal nodes follow the numbers of literals placed at their levels.

With `'subgoal'` in `nodes` or `targets` every literal of the subgoal levels gets a **subgoal node** (after the goal
nodes), numbered by the names of the plain subgoal relations (`[+]at[sg]`, `[+]at[ssg]`, `[+]on[sg]`, ...), then by the
objects. The node is like a goal's: its role and group are those of its part, its `entity_ref` is the [literal
key](#nodes-and-targets) with the level, and it is the first argument of every subgoal tuple of its literal. The targets
follow the goal targets of their graph. A literal listed at two levels is two subgoals with a node each, unless
`repeated_literals` places it once.

### History

With `history=True` the history relations `[+]on[hist]` and `[-]on[hist]` of the schema hold the literals of the steps
of a row's history. **`history=`** gives it: `(pos, neg, dt)`, `(pos, neg, dt, count)` or `(pos, neg, dt, count,
derived_pos, derived_neg)`: masks `[N, H, W]` (`[N, H, D]`) of the steps of a row, oldest first, `dt` an integer array
`[N, H]` (the time of each step relative to the state, as the caller defines it; the encoder only stores it) and
`count` an integer array `[N]` with the valid steps of each row, a prefix of its `H` (`None`: all `H`). Steps past a
row's count are padding and never read. `mymyr.encoding.history_masks(source, steps, task_ids=None)` builds the
arrays from lists of `(dt, literals)`: `(pos, neg, dt, count)`, or `(pos, neg, dt, count, derived_pos, derived_neg)`
when the table has derived predicates; a literal of fixed truth says nothing about a step and raises `ValueError`.

Of a row's valid steps only the **newest** `history_max_steps` are encoded (`None`, the default: all of them). Each
encoded step is one **history step entity** (after the action entities), in step order, oldest first; the batch lists
them in `history_offsets` `[G + 1]`, `history_entity` `[S]` (the entity of each step) and `history_dt` int32 `[S]` (its
`dt`). The `entity_ref` of a step entity is the step's index among the row's valid steps (not among the encoded ones:
step `entity_ref` of the row's `history` is `history[2][g, entity_ref]` for its `dt` and `history[0][g, entity_ref]`
for its positive mask, whatever `history_max_steps` is).

A history tuple is `(history step, [predicate node,] o_1, ..., o_k)`, and with `'history'` in `nodes` or `targets`
it starts with a **history target entity** (after the history steps) of its own: `(history target, history step,
...)`. The tuples of a cell are in the order of the steps, then of the atom slots (which is the lexicographic order of
the objects). History target entities are numbered in the order of the history relations (relation id, then tuple) and
their `entity_ref` is the tuple's [graph-major index](#entities). That is the order in which the tuples are filled, not
the order of the steps, so the target of a literal is found through its tuple. With `'history'` in `targets` the batch
lists them as targets of group 3, after the action targets of their graph.

```python
layered = encoding.FlatRelationEncoder(task, max_goal_level=1, history=True, targets=("subgoal", "history"))
subgoals = encoding.subgoal_masks(layered, [[["(carry o2 o14)", "(not (at-robby o0))", "(at o2 o1)"]]])
history = encoding.history_masks(layered, [[(-1, ["(at-robby o1)"]), (0, ["(at-robby o0)"])]])
layered_batch = layered.encode([state], subgoals=subgoals, history=history)

names = layered.entity_names(layered_batch, 0)
assert [n for n in names if n.endswith("[sg]")] == ["[+](at o2 o1)[sg]", "[+](carry o2 o14)[sg]", "[-](at-robby o0)[sg]"]
assert names[-4:] == ["history:-1#0", "history:0#1", "history:-1#0:[+](at-robby o1)", "history:0#1:[+](at-robby o0)"]
assert layered_batch.history_dt.tolist() == [-1, 0]
assert layered_batch.target_group.tolist() == [12, 12, 12, 3, 3]  # three subgoals that do not hold, two history items

lowest = encoding.FlatRelationEncoder(task, max_goal_level=1, repeated_literals="lowest", targets=("subgoal",))
lowest_batch = lowest.encode([state], subgoals=encoding.subgoal_masks(lowest, [[["(carry o2 o14)", "(at o2 o1)"]]]))
assert [n for n in lowest.entity_names(lowest_batch, 0) if n.endswith("[sg]")] == ["[+](carry o2 o14)[sg]"]
```

`(at o2 o1)` is also a literal of the task's goal. Under the default `repeated_literals="every"` it is in the goal
relations and in level 1, so it has a subgoal entity; under `"lowest"` it stays in the goal relations alone.

#### Actions of history steps

With `history_actions=True` a step may also carry the action taken at it. Each action relation of the schema has a
history relation of the same name with `[hist]` (`move[hist]`; a name of several arities `move#2[hist]`), whose tuple
is `([history target,] history step, o_1, ..., o_k)`: the objects are those of the step's action as its action relation
holds them (the schema's full parameter list, without the parameters that the unused-parameter collapse drops). A
schema without parameters follows `nullary` as a nullary predicate does: the step and the auxiliary entity, the step
alone (`'arity0'`), or no relation (`'omit'`). A step's action is a tuple of its own with a history target of its
own, named for the action (`history:-1#0:(move o0 o1)`) and numbered with the other history targets, in the order of
the history relations.

`history=` then takes eight arrays, `(pos, neg, dt, count, derived_pos, derived_neg, action_schema, action_binding)`:
`action_schema` an integer array `[N, H]` with the table's schema id of each step's action (-1: the step has none)
and `action_binding` `[N, H, B]` its objects, instance-local, the schema's arity of them and then -1 (`B` at least the
table's `label_width`; the binding of an expansion row, `rl.Expansion.binding`, as it is). A padding step has no
action. Steps of actions alone need no masks: `pos`, `neg` and the derived masks may be `None`, and `H` comes from
`dt`. `history_masks` takes a triple `(dt, literals, action)` per step, the action an `Action`, its text, `(schema,
objects)` by name or index, or `(expansion, row)`, and returns the eight arrays when any step is such a triple
(`derived_pos` and `derived_neg` are `None` when the table has no derived predicates). With an encoder without
`history_actions` as its source it raises `ValueError` for a step whose action is not `None` and takes triples whose
actions are all `None` as pairs. An action schema outside the table, an object outside the row's instance, an object
past the schema's arity or an action on a padding step raises `ValueError` (`invalid_input` on the device and in JAX);
the actions of a schema without `history_actions` raise too.

With `history_order=True` the relation `_hist_next_` holds `(step, next step)` for every two consecutive encoded
steps of a row (no target): the order of the steps is visible in the tuples as well as in `history_dt`.

```python
acting = encoding.FlatRelationEncoder(task, history=True, history_actions=True, history_order=True,
                                      targets=("history",))
steps = [(-1, ["(at-robby o1)"], "(move o0 o1)"), (0, [], "(move o1 o0)")]
acting_history = encoding.history_masks(acting, [steps])
pos, neg, dt, count, _, _, action_schema, action_binding = acting_history
assert action_schema.tolist() == [[0, 0]] and action_binding[0].tolist() == [[0, 1, -1], [1, 0, -1]]

acting_batch = acting.encode([state], history=acting_history)
relations = acting.describe(acting_batch, 0).relations
assert relations["move[hist]"] == (("history:-1#0:(move o0 o1)", "history:-1#0", "o0", "o1"),
                                   ("history:0#1:(move o1 o0)", "history:0#1", "o1", "o0"))
assert relations["_hist_next_"] == (("history:-1#0", "history:0#1"),)
assert acting.entity_names(acting_batch, 0)[-3:] == [
    "history:-1#0:[+](at-robby o1)", "history:-1#0:(move o0 o1)", "history:0#1:(move o1 o0)"]

# the steps of actions alone: no masks
alone = acting.encode([state], history=(None, None, dt, count, None, None, action_schema, action_binding))
assert acting.describe(alone, 0).relations["move[hist]"] == relations["move[hist]"]
assert acting.schema.schema_history_relations[0] == acting.relation_id("move[hist]")
```

## Horizons and transitions

Goal and subgoal levels use `repeated_literals` as above, with satisfaction evaluated at each horizon node.

`FlatHorizonEncoder(table_or_task, *, horizon_mode, <options>)` encodes **horizons**: one graph per root state, holding
the root and the nodes below it (states reached from the root by actions) as state entities, so that a model sees a
root and its candidate successors in one graph. `horizon_mode` is required (`'full'`, `'delta'` or `'action'`), and
`root_policy`, `parent_relation`, `sibling_relation` and `cousin_relation` are its own options. It shares the batch
format, `schema`, `table`, `entity_names`, `describe` and pickling of the flat encoder, and a `FlatBatch` of a horizon
encoder has `batch.schema.options['horizon_mode']` set. `encoder.encode(view, *, derived=None, goals=None,
subgoals=None, framework=None, threads=1, pool=None, capacities=None)` returns a `FlatBatch` of `G` graphs, one per
root.

**The view.** The nodes and edges are given as a `mymyr.encoding.HorizonView` (or any object with its attributes),
the rows of one batch of states plus offsets and edges, as `rl.expand` produces them:

| Attribute | Meaning |
|---|---|
| `nodes` | state words `[M, W]` of any DLPack framework (u64, or u32 halves), or a list of `State`s |
| `node_offsets` | int32 `[G + 1]`, from 0, strictly ascending: graph `g`'s nodes are the rows `[node_offsets[g], node_offsets[g + 1])`; the first is its root, and **node `k` of graph `g` is row `node_offsets[g] + k`** |
| `edge_offsets` | int32 `[G + 1]`, from 0, ascending: the edges of graph `g` |
| `edge_src`, `edge_dst` | int32 `[E]`: graph-local node indices of an edge's ends |
| `edge_schema` | int32 `[E]`: the action schema of an edge |
| `edge_binding` | int32 `[E, L]`: the objects of an edge's ground action (`L` at least the table's `label_width`; only the schema's arity entries of a row are read) |
| `task_ids` | int32 `[G]`: the instance of each graph (required for a table of several instances) |
| `truncated` | uint8 `[G]`: set where `encoding.horizon` stopped a graph at `max_nodes`; `None` when not known |
| `parent_offsets`, `parent_edges` | optional int32 `[G + 1]` and `[P]`: graph-local edge indices representing the distinct parent pairs, sorted by `(src, dst)` within each graph |

The builders prepare the parent arrays so the encoder can reuse their canonical pairs. Supply both arrays together,
with one edge per distinct pair and offsets from zero, or omit both to canonicalize arbitrary edges during encoding.
Prepared pairs must describe the complete pair set of the unchanged edge arrays; omit them when editing edges.

**The edges.** The graph is a dag: a node may have several parents, an edge may lead back to the root or to its own
source, and the edges may come in any order and more than once. The **action tuples** of a relation are the distinct
`(dst node, objects)` of the edges whose schema belongs to it, ordered by destination node and then objects, and the
**`_parent_` tuples** are the distinct `(src, dst)` pairs in ascending order; so reordering or repeating the edges does
not change the batch, a node that several edges reach with the same action has one action tuple, and a node with
several parents has one `_parent_` tuple for each. (The tuples of every other relation are in the canonical order of
the flat encoder.) `rl.expand` rows are a valid edge list: the rows of a state's successors, `schema`, `binding`, with
`edge_src` the state's node and `edge_dst` the node you made of the successor. The edge arrays a schema does not read
(all of them without action and parent relations, `edge_schema` and `edge_binding` without action relations) and the
arrays of a batch without any edge may be `None`. `derived` is per node row `[M, D]`; `goals` and `subgoals` are per
graph (`[G, ...]`, or one row for all graphs) and replace the instance's goal and layers for that graph. Invalid views
raise `ValueError` naming the graph (`graph 3 of the horizon has no nodes`, `edge 2 of graph 0 of the horizon has an
endpoint outside the graph's nodes`, `node 1 of graph 2 sets an atom bit its instance does not have`).

**State entities.** The graph has an entity of role 7 (`state`) per node, after the objects, the auxiliary entity and
the [goal nodes](#goal-nodes-of-a-horizon) and before the predicate virtual nodes. Its `entity_ref` is the **graph-local
node index** `k`, so the node is row `horizon.node_offsets[g] + entity_ref` of the view's `nodes`, whatever the layout
or the graph's place in the batch. Names are `target:k` (`encoder.entity_names`). The nodes that are candidates for a
model's choice (`target_group` 4) are all state entities under `root_policy='include'` and all but the root otherwise;
the batch lists them in `target_entity` unless `targets` names other nodes, so the schema has targets (the capacity form
needs `targets`).

**Root policies.** `include` (the default) makes the root node 0 a state entity and a target candidate. `encode_only`
gives it a state entity but does not list it as a target. `exclude` has no state entity for the root: the graph's
entities are the nodes 1 and up, and the root's relations are the plain ones (no state slot): the root's atoms are
tuples without a state argument. An edge into the root gives no action tuple (the action tuples start with the state of
their destination) and an edge that touches the root no `_parent_` tuple; an edge out of the root keeps its action
tuple, which names the node it leads to. The root has no entity at all; its relations say what it holds.

**Modes.** Every relation of a node has the node's state entity as its first argument (the slot role `state`):

- `full`: the atoms of every node, `on(node, a, b)`, the root included under `include` and `encode_only`; under
  `exclude` the root's atoms are the plain relations `on(a, b)` and the nodes' `on[state](node, a, b)`. The static
  atoms are the root's only (the same for every node): `object(target:0, a)`, or plain under `exclude`. The relations
  `[g][sat]` hold the goal literals that hold, for every node, and `[g][unsat]` those that do not hold in the root,
  once. So the root shows the whole goal and every node the part it satisfies: **a node without an `[unsat]` tuple may
  still have open goals**. `unsatisfied_at='states'` lists the unsatisfied goals of every node instead (the other modes
  have no such relations, and the option changes nothing there). A plain goal relation holds the goal's tuples once, at
  the root.
- `delta`: the facts the node adds to or deletes from its **root** (not its parent): `[+]on(node, a, b)` for an atom
  that holds in the node and not in the root, `[-]on(node, a, b)` for one that holds in the root and not in the node.
  The root's own atoms are in the plain relations (with the root's state entity unless it is excluded). With
  `goal_derivations` `added_satisfied` and `added_unsatisfied`, the relations `[+]on[g][sat+]` and `[sat-]` hold the
  goal literals that the node makes true and those it makes false, relative to the root. A node equal to its root (a
  self-loop's end) has no delta tuples.
- `action`: the root's state and, for every edge, the action that leads to its target node: the action relation of the
  schema holds `(dst node, o_1, ..., o_k)`. The nodes carry no facts of their own.

The catalog lists only relations a graph can have tuples in: a static predicate has no delta relation and no relation
of the nodes (its atoms are the root's), and the added-satisfaction relations exist per goal level. The atoms and goal
literals of nullary predicates are tuples over the graph's auxiliary entity, in front of which stands the state entity
(`handempty(node, auxiliary)`); the graph has the auxiliary entity exactly when a nullary tuple exists. With
`nullary='arity0'` the state entity is their only argument (`handempty(node)`), and the root's nullary atoms under
`exclude` are tuples without an argument.

Streams do not encode horizons (a horizon is a batch of graphs with offsets, not a row): the horizon and transition
encoders have no `stream`, and C++ `FlatStream(encoder)` refuses them with `std::invalid_argument`. Shared statics are
refused with a horizon mode (the static tuples of a horizon graph are anchored by its root's state node and so are not
the instance's), and so are fluent numeric functions. The device encodes horizons of any depth and transitions
([Horizons on the device](#horizons-on-the-device)).

```python
from mymyr import rl

table = rl.as_table(task)
roots = np.ascontiguousarray(task.encode([task.initial_state]))
exp = rl.expand(table, roots)
n = int(exp.offsets[1])                                # the root's successors
view = encoding.HorizonView(
    nodes=np.concatenate([roots, np.asarray(exp.succ)]),            # node 0 is the root, nodes 1..n its successors
    node_offsets=np.array([0, n + 1], np.int32), edge_offsets=np.array([0, n], np.int32),
    edge_src=np.zeros(n, np.int32), edge_dst=np.arange(1, n + 1, dtype=np.int32),
    edge_schema=np.asarray(exp.schema), edge_binding=np.asarray(exp.binding),
)
horizon = encoding.FlatHorizonEncoder(task, horizon_mode="full", parent_relation=True)
horizon_batch = horizon.encode(view)
assert horizon.entity_names(horizon_batch, 0)[-n - 1:] == [f"target:{k}" for k in range(n + 1)]
```

### Goal nodes of a horizon

`nodes` and `targets` give the goals and subgoals of a horizon [nodes of their own](#nodes-and-targets), as in the flat
encoder: `targets=("goal", "state")` makes both the goals and the candidate states targets, `targets=("goal",)` the
goals alone, and `nodes=("object", "goal")` gives them nodes that are no targets. A graph has **one node per literal**,
whichever of its states list it, with the literal key as `entity_ref`:

- Every tuple of the literal starts with the state and the node, `[+]on[g][sat](state, goal, a, b)`, and with the node
  alone where the relation has no state (`exclude`). The goals that hold at a state are thus the edges from the state
  to the goals of the graph.
- The node belongs to the whole graph, so its part is the one at the **root**: `goal_unsatisfied` is a goal that is open
  at the root, whichever node below reaches it. The parts of the relations stay those of each state. The added parts
  are relations between a state and its root and no part of a node.
- A relation has the nodes when every literal it can list has one. The satisfied relation of a `full` horizon lists the
  goals that hold at any of its states, also ones that are open at the root, and needs the nodes of all goals; with
  `nodes=("object", "goal_unsatisfied")` only the relation of the root's open goals has them. Nodes that would be in no
  relation are refused.
- The goal nodes come before the states, and the targets are in the order of their entities: the goals, the subgoals,
  the states. `target_mask(batch, "state")` tells them apart, and `goal_of_target` gives the keys of the goals.

```python
goal_tree = encoding.horizon(rl.as_table(task), task.encode([task.initial_state]), depth=1)
goal_horizon = encoding.FlatHorizonEncoder(task, horizon_mode="full", targets=("goal", "state"))
goal_batch = goal_horizon.encode(goal_tree)
states = encoding.target_mask(goal_batch, "state")
assert states.sum() == len(goal_tree.nodes) and encoding.target_mask(goal_batch, "goal").sum() > 0
```

### Building horizons

`encoding.horizon(table_or_task, roots, depth=1, *, task_ids=None, max_nodes=None, truncate=False, merge=True,
threads=1, pool=None)` builds the `HorizonView` of states by expanding them in C++ (`rl.expand`), so you need not write
the loop of the example above. `roots` are states (`State`s or an array `[N, W]`); graph `g` is the horizon of
`roots[g]`, an instance `task_ids[g]` of the table. `encoding.horizon_of_space(space, roots=None, depth=1, *,
max_nodes=None, truncate=False, merge=True)` does the same over a `datasets.StateSpace` generated with its transition
labels (`roots`: state ids, `None` for every state): the nodes and edges follow the space's recorded transitions, and
`FlatHorizonEncoder(space.task, ...)` encodes the view.

- **Order.** A graph is built breadth first. The root is node 0; then, level by level, the successors of the nodes of
  the level before, in node order, each node's successors in the canonical order of `rl.expand` (by action schema,
  then by objects). The nodes of the last level (`depth`) are not expanded; `depth=0` gives root-only graphs. Edge `e`
  of a graph goes from a node to one of its successors: one edge per (node, successor row), so two actions that lead to
  the same state are two edges. The edges are ordered by destination node, then by action schema, then by objects;
  edges that agree keep the order of their source nodes and of `rl.expand`. In a tree (`merge=False`) that is the
  order the nodes are numbered in.
- **Dedupe.** With `merge=True` a state is one node per graph: the first time it is reached it gets the next node
  number, and every later successor row with the same state words is an edge to that node. A state with several
  predecessors is one node with several incoming edges, a cycle is an edge to an earlier node, and a successor equal to
  its state is a self-loop. Graphs do not share nodes. With `merge=False` every successor row is a node of its own and
  the graph is a tree (the horizon of the example above).
- **Determinism.** The view does not depend on `threads`, on `pool` or on the process: expansion is deterministic and
  merging and numbering follow the fixed order above. `threads=0` uses one per hardware thread; `pool` is a
  `mymyr.rl.ThreadPool`.
- **Memory.** All the graphs of a call are built at once and held in memory. While they are built every node takes
  `8 * W + 8` bytes (`W` state words, its graph and number) and, when merging, `8` more for its hash and `8` to `16`
  for the hash table; every edge takes `4 * (4 + L)` bytes (`L` action label columns). The view (`8 * W * nodes + 4 *
  (3 + L) * edges + 4 * (P + G + 1)` bytes, with `P` distinct parent pairs and `G` graphs) is then written from them,
  so the peak is about the sum of the two; expansion runs in chunks of 4096 states, so nothing else grows with the
  number of nodes. The nodes of a graph are the states within `depth`
  actions of its root, which grows exponentially with `depth`, so bound it: `max_nodes` is the most nodes of a graph
  (the root included; `None` is unbounded). A graph that would have more raises `ValueError` ("mymyr: encoding: graph 3
  of the horizon would have more than `max_nodes = 100` nodes"), or, with `truncate=True`, stops growing: a successor
  that is not yet a node is left out together with its edge (successors that are nodes already still get their edges),
  and `view.truncated[g]` is 1. A result of more than 2^31 - 1 nodes or edges raises `ValueError`.

### Rooted horizons

`FlatRootedHorizonEncoder(table_or_task, *, horizon_mode='full', root_policy='encode_only', parent_relation=True,
sibling_relation=False, cousin_relation=False, <options>)` is a `FlatHorizonEncoder` (same `encode`, same view) with
the defaults of a graph seen from its root: the root is the state entity `target:0`, encoded but not a target
candidate, and `_parent_` holds the edges. `FlatHorizonEncoder` takes `sibling_relation` and `cousin_relation` too, as
does `EncodingSchema`; each needs a horizon mode.

The relations `_sibling_` and `_cousin_` (slot roles `state`, `state`) relate the nodes of a graph through its
`_parent_` edges, as sets over the merged nodes. The parents of a node `x` are the sources of the `_parent_` edges into
`x`: parallel edges count once, every distinct parent counts, a self-loop does not (a node is never its own parent),
and under `root_policy='exclude'` the root has no entity, so its edges are no parent edges: it is nobody's parent and
nobody's child.

- `_sibling_(i, j)` holds iff `i != j` and `i` and `j` have a parent in common.
- `_cousin_(i, j)` holds iff `i != j` and some parent `p` of `i` and some parent `q` of `j` are different siblings
  (`p != q`, `_sibling_(p, q)`).

Both relations list each pair in both orders, in ascending `(i, j)` order of the nodes' indices. A tree has the usual
meaning: siblings share a parent, cousins have parents that are siblings; edges that give a node a second parent make
more siblings and cousins (a node is related through each of its parents). The pair lists grow with the square of a
node's parents' fan-out: a dense dag (a wide horizon of a task with many applicable actions) can give `_sibling_` and
`_cousin_` far more tuples than it has edges, and the encoding time grows with them. An example, the dag with the
edges `0->1, 0->2, 0->1 (again), 1->3, 2->3, 1->4, 2->5, 3->6, 4->0`:

| | parents | children |
|---|---|---|
| 0 | 4 | 1, 2 |
| 1 | 0 | 3, 4 |
| 2 | 0 | 3, 5 |
| 3 | 1, 2 | 6 |
| 4 | 1 | 0 |
| 5 | 2 | |
| 6 | 3 | |

`_sibling_` is `(1,2) (2,1) (3,4) (3,5) (4,3) (5,3)`: 1 and 2 share the parent 0; 3 has the parents 1 and 2, so it is a
sibling of 1's other child 4 and of 2's other child 5, and 4 and 5 (parents 1 and 2) are not siblings. `_cousin_` is
`(0,6) (3,4) (3,5) (4,3) (4,5) (5,3) (5,4) (6,0)`: the siblings 1 and 2 make a child of 1 and a different child of 2
cousins (children of 1: 3 and 4; of 2: 3 and 5; so `(3,5)`, `(4,3)`, `(4,5)` and their reverses), and the siblings 3
and 4 make their children 6 and 0 cousins; 5 has no children. With `root_policy='exclude'` the edges `0->1`, `0->2` and
`4->0` are not parent edges: `_sibling_` is `(3,4) (3,5) (4,3) (5,3)` and `_cousin_` is empty. A self-loop does not
make relatives: with the edge `4->4` added, nothing above changes.

### Transitions

`FlatTransitionEncoder(table_or_task, *, root_policy='exclude', parent_relation=False, <options>)` and
`FlatTransitionEffectsEncoder(...)` encode the **transitions** of states: the graph of a state is its horizon of depth
one, with one node per successor (no merging: a successor that equals its state is a node of its own) and one edge per
successor, in the order of `rl.expand`. `FlatTransitionEncoder` is the `full` mode, each successor with its facts;
`FlatTransitionEffectsEncoder` the `delta` mode, each successor with what it adds to and deletes from its state (a
self-loop, or any transition that changes nothing, has no tuples). By default the state is not encoded as an entity
(`root_policy='exclude'`: its facts are the plain relations). The goal and action options are those of the horizon
encoder, [goal nodes](#goal-nodes-of-a-horizon) included; the horizon mode is fixed.

`encoder.encode(states, task_ids=None, *, derived=None, goals=None, actions=None, subgoals=None, framework=None,
threads=1, pool=None, capacities=None)` takes the parent states: the expansion is made here (on the pool), or given as
`actions=` (the `rl.expand` of the same states; `derived` then needs an expansion made with `derived=True`). The batch
equals what `FlatHorizonEncoder` with the same options (`horizon_mode='full'` or `'delta'`) encodes of
`encoding.horizon(table, states, depth=1, merge=False)`, bit for bit.

```python
roots = np.ascontiguousarray(task.encode([task.initial_state]))
view = encoding.horizon(task, roots, depth=2, max_nodes=10_000)        # merged by state, bounded
assert view.truncated[0] == 0 and view.node_offsets[-1] == len(view.nodes)

rooted = encoding.FlatRootedHorizonEncoder(task, sibling_relation=True, cousin_relation=True)
rooted_batch = rooted.encode(view)
assert {"_parent_", "_sibling_", "_cousin_"} <= set(rooted.describe(rooted_batch, 0).relations)

transitions = encoding.FlatTransitionEncoder(task)
tree = encoding.horizon(task, roots, depth=1, merge=False)
same = encoding.FlatHorizonEncoder(task, horizon_mode="full", root_policy="exclude").encode(tree)
assert np.array_equal(transitions.encode([task.initial_state]).relation_args, same.relation_args)
```

### Horizons on the device

A `HorizonView` whose arrays are on a CUDA device encodes on the device into a torch `DeviceFlatBatch`, equal to the
host batch: full, delta and action horizons of any depth, every root policy, parent relations and rooted kinship,
both layouts and both index types. The device does not read prepared parent pairs (`parent_offsets`, `parent_edges`):
it canonicalizes the edges itself, and it validates the offsets and the graph-local endpoints, task ids, labels and
node bits before it fills anything (an invalid view raises `ValueError` without capacities and sets `invalid_input`
with them). Equal node rows of an uploaded view stay distinct nodes. Cousin relations gather each node's cousins on
demand, in scratch linear in the graph's nodes and edges.

There are three ways to a device view. Upload a host view (its arrays as CUDA tensors).
`encoding.horizon_of_space(device_space, roots, depth=k, *, max_nodes=None, truncate=False)` builds the view of a
`cuda.DeviceStateSpace` generated with its transition labels by traversing its recorded state ids on the current torch
stream: the nodes and edges are those of `horizon_of_space` over `device_space.to_host()`, in the same order. `roots`
are host state ids, CUDA int32 state ids or `None` (every state); the roots are traversed in parallel, each one breadth
first. It needs `merge=True` (the recorded ids are the merged states) and refuses numeric spaces; it reserves `G *
min(max_nodes or N, N)` node rows and `G * E` edge rows for `G` roots, `N` states and `E` transitions, and the offsets
delimit the rows it uses. A device root outside the space, or a graph past `max_nodes` without `truncate`, gives invalid
offsets, which the encoder refuses. `encoding.horizon(table, cuda_rows, depth=1)` builds the compact view on the device
from an expansion, with `merge` as on the host; it needs `depth=1` (deeper views come from a state space or an upload),
and `max_nodes`, `truncate` and `pool` raise `ValueError`. That builder runs every graph and successor in parallel
(merging by a hash table over each graph's rows): its time grows with the successors, not with the square of a graph's
fanout.

The transition encoders expand CUDA parent rows and encode them on the current stream; `actions=` a device expansion
reuses its successor rows. With `capacities` the expansion is bounded by the entity capacity (every successor is a
node with a state entity), and nothing waits for the device unless the table's expansion needs the host (instances
expanded apart, CPU-fallback schemas or axioms beyond the device's evaluator, lazy atom slots, batches beyond one chunk of views; `expand_into` in
[rl.md](rl.md)): an expansion past the capacity makes the batch report `capacity_overflow`, an invalid parent row
`invalid_input`. That expansion is sized by `capacities["entities"]`, not by the successors the rows have: the
successor rows, the builder's nodes and scratch and the encoder's horizon scratch each hold that many rows (about
`16 + 8 * W` bytes a row, `8 * D` more with derived words), and the expansion zeroes and goal-checks all of them, so a
generous entity capacity costs memory and time in proportion; an expansion of your own as `actions=` bounds it by its
own capacity. The automatic expansion does not run during CUDA graph capture: capture an encode with `actions=` an
expansion that an encode used before the capture (that warm-up imports its columns), or with its columns as torch
tensors; other forms raise `ValueError` before anything is enqueued.

The device refuses horizons and transitions of a numeric table (`"device horizons do not encode numeric state rows"`) and the
Simple graph of a horizon (`"the device does not encode Simple horizons"`). `BatchedEnv.encode_transitions` encodes the
rows of an environment ([rl.md](rl.md)). The [torch op](#the-torch-op) takes node and edge offsets, endpoints and
labels, or parent rows with `action_succ` and expansion labels to build the transitions, and the JAX function [padded
trees](#horizons-and-transitions-inside-jax).

### Horizons and transitions inside JAX

`mymyr.encoding.jax.encode` takes a horizon or transition encoder and encodes the [definition of its
options](#rows-that-refer-to-each-other), `EncodingSpec.preset(...)`, on the CPU and on CUDA. The graphs are those of
the encoder; the batch is that of the definition, whose node set `batch.nodes("tree")` has the entities of the states.
A compiled function needs shapes that do not depend on values, so it takes the trees as padded rows:

- a view: `inputs={"tree": encoding.pad_rows(view, (nodes, edges))}`, with `task_ids=view.task_ids`;
- the transitions of rows: `ej.successor_tree(rows, expansion, most)` makes the trees from the rows and their
  `mymyr.rl.jax.expand_flat`, for at most `most` successors of a row. A row with more, and an expansion that
  overflowed, set `invalid_input`.

`capacities["collections"]` holds the room of each node set by its name, `tree` with one entry per state entity. Outside
of compiled functions `ej.encode(encoder, view)` and `ej.encode(transitions, rows, task_ids)` take the arguments of the
encoder's own `encode`.

```python needs-jax
import jax
import jax.numpy as jnp
import mymyr.encoding.jax as ej
from mymyr.rl.jax import expand_flat

gripper = mymyr.Task.from_text("tests/data/tasks/gripper__prob05.txt")
moves = encoding.FlatTransitionEncoder(gripper, targets=("goal", "state"))
parents = np.asarray(gripper.encode([gripper.initial_state]))
expected = moves.encode(parents)
room = dict(entities=256, args=2048, targets=64, collections={"goal": 64, "tree": 64})
of_moves = rl.as_table(gripper)                            # a compiled function does not keep its table alive


@jax.jit
def of_transitions(rows):
    reached = expand_flat(of_moves, rows, capacity=64)
    return ej.encode(moves, inputs={"tree": ej.successor_tree(rows, reached, 32)}, capacities=room)


found = of_transitions(jnp.asarray(parents.view(np.uint32)))
assert int(found.overflow) == 0 and found.sizes["targets"] == len(expected.target_entity)
assert np.array_equal(np.asarray(found.relation_args)[: found.sizes["args"]], expected.relation_args)
```

## The HGraph view

`encoding.hgraph(batch)` views a **relation-major** batch (`layout='relation'`) as one heterogeneous graph, the form
that relational graph networks take: a node type for every relation of the schema, whose nodes are the relation's
tuples (the atoms), and the node type `_symbol_`, whose nodes are the entities of the graphs. The view and every
array it hands out keep the batch alive and copy no tuple; creating a device view waits once for its metadata.

- **Node types**: `view.node_types` lists the names of the schema's relations in relation order, then `_symbol_`.
  `view.num_nodes(node_type)` counts the nodes in the whole batch (the relation's tuples, or the entities) and
  `view.ptr(node_type)` is the first node of each graph and the end, `[G + 1]`. The atoms of a relation are numbered
  from 0 across the batch, graph after graph, in the order of the batch's tuples (`ptr` is a new array of `G + 1`
  entries). The `_symbol_` nodes are numbered by the batch's entity ids, so `ptr('_symbol_')` is `batch.entity_offsets`
  itself and an edge's entity needs no renumbering. Every entity is a `_symbol_` node: the objects, the auxiliary
  entity and the goal, subgoal, action, history and state entities. The node feature `view.entity_role` is the
  `entity_role` of the batch (made from `num_objects` when the batch's entity arrays are implicit).
- **Edge types**: there is one edge type `(relation, position, '_symbol_')` for every relation and position of its
  tuples (`view.edge_types`; the position is the slot's number as text, the slots of `relation_slot_roles`). Its edge
  `i` leads from tuple `i` of the relation to the entity at that position of the tuple. `view.reverse_edge_types` are
  the same edges the other way round, `('_symbol_', position, relation)`. A nullary relation has one position, its
  auxiliary slot, so its edge leads to the graph's auxiliary entity, which a graph has exactly when it has a nullary
  tuple. A relation of arity 0 (a nullary state relation with `nullary='arity0'`) is a node type without an edge type:
  its atoms are nodes that no edge touches.
- **Edge index**: `view.edge_index(edge_type)` is the pair `(edge_index_0, edge_index_1)` of the edge type (also
  `view.edge_index_0(...)` and `view.edge_index_1(...)`; `view.num_edges(edge_type)` is the length). For a forward
  type, row 0 is the tuple numbers `0 .. n - 1`, made when asked for, and row 1 is the entity at the position of each
  tuple: a **strided view** of `batch.relation_args` (its stride is the relation's arity, read-only on the host), not a
  copy. The reverse type has the rows swapped. A framework that cannot import a strided DLPack tensor copies row 1 on
  import; NumPy and torch share the memory.
- **Other batches**: the view works on the batches of the horizon, rooted-horizon and transition encoders as on those
  of `FlatRelationEncoder`; their action, parent, sibling and cousin relations are node and edge types like the others,
  and their state entities are `_symbol_` nodes.
- **On the device**: of a relation-major `DeviceFlatBatch`, `hgraph` gives a `DeviceHGraphView` with the same types,
  methods and arrays as torch tensors on the batch's device, equal to the host view of the same rows. Row 1,
  `ptr('_symbol_')` and the stored `entity_role` are the batch's own device memory (a strided slice of `relation_args`:
  no copy, no kernel); row 0, a relation's `ptr` and implicit entity roles are made on request by torch on the current
  stream. Making the view reads the graph count, sizes and relations' offsets on the host in one transfer, so it waits
  for the device exactly once; create it outside CUDA graph capture. Its methods never wait.
  `framework='numpy'` copies to the host. Writing into a row writes into the batch. The view keeps the counts it read:
  a batch whose arrays are rewritten in place (a CUDA graph replay) needs a new view.
- **Refusals**: `ValueError` for a graph-major batch (the strided run needs the relation's tuples to be contiguous
  across the graphs), for `predicate_virtual_nodes` (the node type already is the predicate), for shared statics (the
  view needs the static tuples of every graph) and for a batch that overflowed its capacities; `TypeError` for a
  `JaxFlatBatch` (a JAX array has no strided views: every slice is a new array).

```python
relation_encoder = encoding.FlatRelationEncoder(task, layout="relation", include_actions=False)
relation_batch = relation_encoder.encode([task.initial_state])
view = encoding.hgraph(relation_batch)

at = ("at", "1", "_symbol_")              # (relation, position, '_symbol_'): the room of an `at` atom
assert at in view.edge_types and ("_symbol_", "1", "at") in view.reverse_edge_types
atoms, entities = view.edge_index(at)
assert np.shares_memory(entities, relation_batch.relation_args) and entities.strides == (2 * entities.itemsize,)
assert len(atoms) == view.num_edges(at) == view.num_nodes("at")
rooms = set(view.edge_index(("room", "0", "_symbol_"))[1].tolist())
assert set(entities.tolist()) <= rooms
assert view.ptr("_symbol_").tolist() == relation_batch.entity_offsets.tolist()
```

## The Simple graph

`SimpleEncoder(table_or_task, *, <options>, constant_labels=False)` encodes states into an ordinary homogeneous graph
with integer node and edge labels, the form that standard graph neural networks consume (label embeddings with GIN-E,
GATv2, PNA or a plain GCN). It is lossless with respect to the relational encoding: the graph is built from the same
tuples, nothing is merged or renumbered, and a graph holds only its own entities and atoms. `SimpleEncoder` takes the
options of `FlatRelationEncoder` and is one (`outputs=('simple',)`); `encode`, the streams and the capacity form are
the same. Any encoder can store the Simple graph next to the relation arrays with `outputs=('relations', 'simple')`
(`'relations'` alone is the default), and the horizon, rooted horizon and transition encoders take `outputs` as well.

```python
simple = encoding.SimpleEncoder(task, include_actions=False)
simple_batch = simple.encode([state])
full = encoding.FlatRelationEncoder(task, include_actions=False, outputs=("relations", "simple")).encode([state])

# one node per entity, then one per tuple; two edges per tuple position
assert simple_batch.node_offsets[-1] == full.entity_offsets[-1] + full.relation_offsets[-1]
assert simple_batch.edge_offsets[-1] == 2 * full.relation_arg_offsets[-1]
labels = simple.schema.simple_label_names
objects = int(simple_batch.num_objects[0])
assert [labels[i] for i in simple_batch.node_label[:objects]] == ["object"] * objects
assert {labels[i] for i in simple_batch.node_label[objects:]} <= set(simple.relation_names)

# the first `at` atom is joined to its two objects, by the edges 0 and 1 into its node
at = simple.relation_id("at")
atom = int(np.flatnonzero(simple_batch.node_label == len(simple.entity_role_names) + at)[0])
into = simple_batch.edge_index[1] == atom
assert simple_batch.edge_label[into].tolist() == [0, 1]
first = int(full.relation_arg_offsets[at])
assert simple_batch.edge_index[0][into].tolist() == full.relation_args[first : first + 2].tolist()
assert not hasattr(simple_batch, "relation_args") and hasattr(full, "relation_args")
```

**Nodes.** Graph `g` has one node per entity in entity order, so the node of entity `j` is `node_offsets[g] + j`,
followed by one node per tuple in graph-major tuple order (relation id, then tuple order). So `node_offsets[g + 1] -
node_offsets[g]` is the graph's entities plus its tuples. The label of an entity node is its role (`entity_role`), and
the label of a tuple's node is `len(schema.entity_role_names)` plus the relation id: 9 plus it, or 24 plus it for a
schema with nodes or targets of a [part](#nodes-and-targets) of the goals. With `constant_labels=True` an object that is
a constant of the domain has the label `len(schema.entity_role_names) + R + c` instead of 0, `c` the constant's index in
the domain's constant list (`schema.constants`, `schema.simple_constants` of them), so that the label means the same
object in every problem of the domain. `schema.simple_label_names` lists the name of every label, the roles, then the
relations, then the constants; its length is the vocabulary size of `node_label`.

**Edges.** For every tuple `t` (its node `a`) and every position `k` of its relation (the encoded arity, so a nullary
atom has one position, its auxiliary entity, and none with `nullary='arity0'`, where its node has no edges), the entity
`e` at that position gives two edges: `e -> a` with the label `k` and `a -> e` with the label `K + k`, `K` the largest
encoded arity of a relation. A graph's edges are all its forward edges in (tuple, position) order, then all its reverse
edges in the same order, so `edge_label % K` is the position (`relation_slot_roles` interprets it) and
`edge_offsets[g + 1] - edge_offsets[g]` is twice the graph's tuple arguments. `schema.simple_edge_label_names` lists
`'0' .. 'K-1'` and `'0^-1' .. '(K-1)^-1'`. Static, type, goal (with their derivation), subgoal and history atoms are
tuple nodes like any other, and target, action, history and state entities are entity nodes joined through their
slots, so a goal literal's status is in its label, for example `[+]on[g][unsat]`.

| Array | dtype, shape | Meaning |
|---|---|---|
| `node_offsets` | I `[G + 1]` | graph `g`'s nodes are `[node_offsets[g], node_offsets[g + 1])`: `entity_offsets[g] +` the tuples of the graphs before it |
| `node_label` | int32 `[V]` | the label of each node |
| `node_value` | float32 `[V]` | with numeric relations: the value of each numeric atom's node (NaN for a term without a value), 0 for every other node |
| `edge_offsets` | I `[G + 1]` | graph `g`'s edges are `[edge_offsets[g], edge_offsets[g + 1])`: twice the tuple arguments before it |
| `edge_index` | I `[2, E]` | row 0 the source, row 1 the target node of each edge (batch-global node ids) |
| `edge_label` | int32 `[E]` | the label of each edge |

A Simple-only batch has `task_ids`, `num_objects`, `entity_offsets`, `entity_role` and `entity_ref` (to map a node
back to its entity), `goal_complete` and the target and history arrays when its schema has them, the scalars of every
batch, and `simple_node_labels` and `simple_edge_labels` (the vocabulary sizes), and none of the `relation_*` arrays;
with `outputs=('relations', 'simple')` it has them as well. The Simple arrays are the same in both layouts, and
encoding rows alone, in a batch, in a stream or with capacities gives the same graphs: a graph encoded alone is the
slice of the batch's arrays with the node ids shifted by `node_offsets[g]`. With
capacities the Simple arrays have `entities + args + G * Z` nodes, `G` the rows of the call and `Z` the relations
without argument slots (`relation_arities` 0, which only `nullary='arity0'` gives; a cell of one holds at most one
tuple), and `2 * args` edges; the first `sizes['entities'] + sizes['tuples']` nodes and `2 * sizes['args']` edges hold the graphs and the
rest is zero. `edge_index` is then `[2, 2 * args]`.

**Refusals.** `predicate_virtual_nodes` (a tuple's node already names its predicate), `entity_arrays='auto'` (the
graph keeps the entity arrays) and `statics='shared'` (the graph holds the static tuples among its own) raise
`ValueError` with Simple, and so do `layout='relation'` and `emit_counts=False` without the `'relations'` output, since
the batch has no relation arrays for them to shape. `constant_labels` needs the `'simple'` output and the constants of
the domain, the same names in the same order in every instance of the table: `schema.constants` lists them, and is
`None` when the instances have no common constants (`schema.constants_fault` says why). A task text without a section of
the constants ([the text format](parsing-and-tasks.md#the-text-format)) does not record them, and domain files that
agree in their predicates and actions can still declare different constants; a table with such tasks raises `ValueError`
with `constant_labels=True`, naming the instance and the difference (a PDDL domain without constants has none to label).
A [definition](#relation-definitions) has no Simple graph and refuses `constant_labels`: a relation of its own can say
which objects are constants. `entity_names` and `describe` read the relation arrays and raise `ValueError` for a
Simple-only batch, and `hgraph` views relation arrays.

Rows in CUDA memory give the same Simple arrays ([Encoding on the device](#encoding-on-the-device)), for both index
types, in exact and capacity calls, the torch op, device row streams and collation; the fill kernels write the Simple
graph from the tuples they fill, and a Simple-only batch fills them into private storage that it does not keep. The
device and the encoder in JAX refuse the Simple graph with numeric relations (`node_value`) and the Simple graph of a
horizon or transition encoder (the CPU encoder makes both). A `SimpleEncoder` is a `FlatRelationEncoder` with
`outputs=('simple',)`, so it goes wherever such an encoder does, as the `observation=` of a torch
[`BatchedEnv`](rl.md#encoded-observations) or of a JAX [`Env`](rl.md) too.

**Actions** with the Simple graph are encoded on the host alone: the device encodes actions into the relation arrays
only, so a call with `actions=` (`True` or an expansion) and `outputs` holding `'simple'` raises `ValueError` for rows
in CUDA memory, and so do, on a CUDA device, the observations of a torch `BatchedEnv` with `obs_actions=True` and of a
torch `BatchSearch` with `scores='action'` or `'policy'`. The encoder in JAX refuses them where JAX has a CUDA device,
on either platform: `encode` when the function is traced, an [`Env`](rl.md) with `obs_actions=True` and a `BatchSearch`
with those scores when they are made. Without `actions=` a `SimpleEncoder` encodes on every backend; its action
relations then have no tuples, and `include_actions=False` leaves them out of the schema. A policy over actions takes
the relation arrays (`outputs=('relations',)`).

```python needs-torch_geometric
import torch_geometric

states = [task.initial_state] + task.successor_states(task.initial_state)[:2]
torch_batch = encoding.SimpleEncoder(task, include_actions=False).encode(states, framework="torch")

graphs = []
for g in range(torch_batch.num_graphs):
    nodes = slice(int(torch_batch.node_offsets[g]), int(torch_batch.node_offsets[g + 1]))
    edges = slice(int(torch_batch.edge_offsets[g]), int(torch_batch.edge_offsets[g + 1]))
    graphs.append(torch_geometric.data.Data(
        x=torch_batch.node_label[nodes].long(),
        edge_index=torch_batch.edge_index[:, edges].long() - int(torch_batch.node_offsets[g]),
        edge_attr=torch_batch.edge_label[edges].long()))
collated = torch_geometric.data.Batch.from_data_list(graphs)
assert collated.num_graphs == 3 and collated.x.shape == (int(torch_batch.node_offsets[-1]),)
```

In JAX the arrays are those of a `jraph.GraphsTuple` as they are: `nodes=node_label`, `edges=edge_label`,
`senders=edge_index[0]`, `receivers=edge_index[1]`, `n_node=jnp.diff(node_offsets)` and
`n_edge=jnp.diff(edge_offsets)`. With capacities the entries past the graphs are zero; a model that needs the counts to
add up to the array lengths takes them as one more graph of padding.

```python needs-jax
import jax
import jax.numpy as jnp
import mymyr.encoding.jax as ej

simple = encoding.SimpleEncoder(task, include_actions=False)
words = np.asarray(task.encode([task.initial_state] + task.successor_states(task.initial_state)[:2]))
rows = jnp.asarray(words.view(np.uint32))                 # uint32 halves of the u64 words
host = simple.encode(words)
capacities = dict(graphs=3, entities=int(host.entity_offsets[-1]) + 5, args=int(host.edge_offsets[-1]) // 2 + 5)

@jax.jit
def graphs(rows):
    batch = ej.encode(simple, rows, capacities=capacities)
    senders, receivers = batch.edge_index
    used = batch.node_offsets[-1], batch.edge_offsets[-1]
    n_node = jnp.append(jnp.diff(batch.node_offsets), batch.node_label.shape[0] - used[0])  # the last graph pads
    n_edge = jnp.append(jnp.diff(batch.edge_offsets), senders.shape[0] - used[1])
    return batch.node_label, batch.edge_label, senders, receivers, n_node, n_edge

nodes, edges, senders, receivers, n_node, n_edge = graphs(rows)
assert np.array_equal(np.asarray(nodes)[: int(host.node_offsets[-1])], host.node_label)
assert int(n_node.sum()) == nodes.shape[0] and int(n_edge.sum()) == senders.shape[0]
```

## Numeric functions

A numeric task is encoded like any other: its `State`s are packed, and its rows `[N, W + NN]`
(`rl.initial_states`, `rl.expand`, `rl.CpuEnvPool`) are read as they are. For every **fluent** numeric function
`f` of the domain (a function that effects change and that states give values to; `total-cost` is no part of a state,
and a static function never changes) the schema has a relation `[num]f` (lane `numeric`). The numeric relations follow
all other relations of the catalog, sorted by name among themselves, so a schema without numeric functions has the
relation ids it would have without the lane. It has one tuple for each numeric slot of `f` in the instance, over the
objects of the ground term `(f o1 ... ok)`, or over the auxiliary entity for a nullary function, in the lexicographic
order of the objects. With `nullary='arity0'` the tuple of a nullary function has no argument; `nullary='omit'` leaves
out the nullary predicates, not the nullary functions. The tuples are the same in every graph of an instance: a state
changes their values, not their number.

`numeric_values` holds the value of every numeric tuple of the batch, in the order in which the numeric tuples appear
in `relation_args` (graph after graph in the graph layout, relation after relation in the relation layout), as
`float32` (`numeric_dtype='float32'`, the default) or `float64`; a function term without a value is NaN. It is present
iff the schema has numeric relations and the `'relations'` output; with the [Simple graph](#the-simple-graph) the
values are in `node_value`. Values stored as `int32` pairs (`task.numeric_storage == 'i32'`) are decoded exactly, so
the values are those of `state.numeric_values()` and `rl.numeric_values`. A table has one set of functions: all its
instances declare the same ones, and an instance without slots of `f` has no tuples in its relation.

```python
counters = mymyr.Task.from_text("tests/data/numeric_tasks/cs-counters.txt")  # four counters, value(o0..o3)
numeric_encoder = encoding.FlatRelationEncoder(counters)
first = counters.initial_state
second = counters.successor_states(first)[0]
numeric_batch = numeric_encoder.encode([first, second])

value = numeric_encoder.relation_id("[num]value")
assert numeric_encoder.relation_lanes[value] == "numeric" and numeric_batch.relation_counts[0, value] == 4
assert np.array_equal(numeric_batch.numeric_values, np.concatenate([first.numeric_values(), second.numeric_values()]))
assert numeric_batch.numeric_values.dtype == np.float32

# the tuple of a slot is the term's object, the value comes with it
args = np.asarray(numeric_batch.relation_args)[numeric_batch.relation_arg_offsets[value]:][:4]
assert [counters.objects[a - numeric_batch.entity_offsets[0]] for a in args] == ["o0", "o1", "o2", "o3"]

# float64 values, and nullary functions: tuples over the auxiliary entity, or without one under nullary='arity0'
drone = mymyr.Task.from_text("tests/data/numeric_tasks/cs-drone.txt")
wide = encoding.FlatRelationEncoder(drone, numeric_dtype="float64")
assert wide.encode([drone.initial_state]).numeric_values.dtype == np.float64
assert wide.relation_names.count("[num]battery-level") == 1
battery = wide.relation_id("[num]battery-level")
flat = encoding.FlatRelationEncoder(drone, numeric_dtype="float64", nullary="arity0")
assert wide.relation_arities[battery] == 1 and flat.relation_arities[flat.relation_id("[num]battery-level")] == 0
flat_batch, wide_batch = flat.encode([drone.initial_state]), wide.encode([drone.initial_state])
assert np.array_equal(flat_batch.numeric_values, wide_batch.numeric_values)
assert int(flat_batch.entity_offsets[-1]) == int(wide_batch.entity_offsets[-1]) - 1
```

`include_numeric=False` leaves the numeric relations and `numeric_values` out (the rows of a numeric table still carry
their numeric words). The numeric lane is the one lane that reads the numeric part of a row: goals, subgoals, history
and actions are over atoms, and a numeric constraint of the goal is no goal literal (`goal_complete` is 0 for a goal
with one). The numeric relations are never static, so `statics='shared'` leaves them in the graphs. Horizon encoders
refuse a domain with fluent numeric functions.

The device ([Encoding on the device](#encoding-on-the-device)) encodes numeric rows into the same tuples, order and
values as the CPU, for both layouts, both index types and both numeric dtypes, in exact and capacity calls, the torch
op, device streams and collation; the conversion of a value to `float32` rounds to nearest, ties to even, on both
processors. Capacity calls of a schema that stores `numeric_values` take the capacity `numeric`. The JAX FFI
([Encoding inside JAX](#encoding-inside-jax)) encodes them on both platforms with the same arrays: the rows are
`[N, 2 (W + NN)]` halves, `numeric_values` is `float32`, or `float64` with `jax_enable_x64`, the capacity `numeric` is
named as here, and `device_sizes` has the numeric count as its seventh word.

The action rows of a numeric table (`actions=True`, or the labels of an expansion) are encoded on the device and in JAX
as they are on the CPU, exact and with capacities: the rows of the states and the states after the actions (`succ`, read
by a definition through `spec.actions.after`) have their numeric words, and the actions are over atoms, so that the
numeric values and the action rows of a batch come from the same rows. A call with capacities expands the rows itself
without waiting, also in a captured graph. A successor value that is not an int32 (i32 storage) raises `OverflowError`
in an exact call; a capacity call on a device reports it as an invalid input (status 6 of `batch.action_rows`). The
derived atoms
of the states after the actions are evaluated on the device where no axiom of the table reads a numeric value; where one
does, the call asks for the derived words of the expansion (`rl.expand(..., derived=True)`). An environment with
`obs_actions=True` over a numeric table observes the actions of its states, with or without `obs_capacities`.

## Shared statics

The static tuples of an instance are the same in every state, yet by default every graph holds its own copy: a batch of
a thousand states of one gripper task repeats the `ball`, `room` and `gripper` tuples a thousand times.
`statics='shared'` stores them once per instance of the batch instead. The static relations (the relations of lane
`static`, as `schema.relation_lanes` tells) are then empty in every graph (`relation_counts` is 0 in their cells), and
five more arrays hold the tuples. With `S` static relations (`R_s = S`) and `I_b` distinct instances in the batch:

| Array | dtype, shape | Meaning |
|---|---|---|
| `static_task_ids` | int32 `[I_b]` | the instances of the batch, ascending |
| `static_relations` | I `[R_s]` | the relation ids of the static relations, ascending |
| `static_offsets` | I `[I_b * R_s + 1]` | the tuples of the `k`-th static relation in the block of the `b`-th instance are the segment `b * R_s + k` |
| `static_arg_offsets` | I `[I_b * R_s + 1]` | the same offsets into `static_args` |
| `static_args` | I `[A_s]` | the entities of the static tuples, tuple after tuple, `relation_arities[r]` per tuple |

The blocks come instance after instance in ascending order of the instance, relation after relation in the order of
`static_relations`; the tuples of a cell are in the order they have in the repeated form, so the arrays are
deterministic and do not depend on the threads, the pool or the order of the rows (a batch that permutes its rows gives
the same blocks). The blocks of a batch are those of its distinct instances: a slice of the rows has the blocks of
the instances it holds, so `block(task_ids[g])` is `searchsorted(static_task_ids, task_ids[g])`.

The entities in `static_args` are **graph-local**, because the block belongs to the instance and not to a graph: an
object is its instance-local id (`task.objects[id]`), the auxiliary entity of a nullary tuple is `num_objects` (a
nullary tuple has no argument with `nullary='arity0'`), and the predicate slot of a predicate relation (with
`predicate_virtual_nodes`) holds the predicate's key, the `entity_ref` of its virtual node. A model that wants the
repeated form adds `entity_offsets[g]` to the object and auxiliary ids of every graph `g` that uses the block of
`task_ids[g]`, and looks the key up among the virtual nodes of `g`. A graph's entities are the same as in the repeated
form: an object, auxiliary or virtual node that only a static tuple uses still exists in the graph. The `entity_ref` of
a history target entity (and of a goal or subgoal node with `goal_node_in='plain'`) is its tuple index among the graph's
own tuples, which in the shared form does not count the static tuples. Subgoal layers and history steps need nothing of
the static blocks: their relations are not static.

```python
shared = encoding.FlatRelationEncoder(task, statics="shared")
repeated = encoding.FlatRelationEncoder(task)
states = [task.initial_state, task.successor_states(task.initial_state)[0]]
small, whole = shared.encode(states).as_dict(), repeated.encode(states).as_dict()

arities = shared.schema.relation_arities
k = 0                                               # the first static relation
relation = int(small["static_relations"][k])
for g in range(small["num_graphs"]):
    block = int(np.searchsorted(small["static_task_ids"], small["task_ids"][g]))
    lo, hi = small["static_arg_offsets"][block * len(small["static_relations"]) + k :][:2]
    local = small["static_args"][lo:hi].reshape(-1, arities[relation])
    rebuilt = local + small["entity_offsets"][g]    # no predicate slots without predicate_virtual_nodes
    cell = g * small["num_relations"] + relation
    lo, hi = whole["relation_arg_offsets"][cell : cell + 2]
    assert np.array_equal(rebuilt, whole["relation_args"][lo:hi].reshape(-1, arities[relation]))
    assert small["relation_counts"][g, relation] == 0   # the graph's own cell is empty
```

The rest of the batch follows the same rules as a repeated one:

- **Layouts and index types** are those of the repeated form; the static arrays are in the batch's index type.
- **Slices.** Encoding a slice of a shared batch gives the slice of its graphs, rebased as in the repeated form, with
  the blocks of the instances the slice holds. The block of an instance is the same in the slice and in the batch.
- **Capacities** take the keys `static_instances` and `static_args`
  ([Capacities and buffer reuse](#capacities-and-buffer-reuse)).
- **Streams** flush the same batch as `encode` over the rows; [collation](#collation) of host batches gives the batch
  of one encode of all their rows, blocks included.
- **Names.** `entity_names` and `describe` give the same names and tuples as for the repeated batch; the static tuples
  of a graph are listed in their relations, in the order of the repeated form.
- **Validation.** The C++ `validate` also checks the blocks: the instances, the offsets, the entities against the
  instance's objects and the sort order of the tuples.
- **Refusals.** Horizons, the Simple graph and the HGraph view refuse shared statics (their graphs hold the static
  tuples among their own). The device and the encoder in JAX encode them
  ([What the device encodes](#what-the-device-encodes)).
- **In JAX** ([encoding inside JAX](#encoding-inside-jax)) the batch has the five arrays under the same names, and
  `device_static_sizes`, uint32 `[3, 2]`, holds the sizes of its blocks (instances, static tuples and static arguments
  as uint32 halves, low first) beside `device_sizes`; `sizes` has them as `static_instances`, `static_tuples` and
  `static_args`.

## Capacities and buffer reuse

**`capacities=None`** (the default) sizes every array to the batch. A dict gives the capacity of the variable-size
arrays instead, so that batches of different sizes share array shapes (for example under `jax.jit` or a fixed-shape
model):

| Key | Required | Bounds |
|---|---|---|
| `graphs` | always | the number of input rows |
| `entities` | always | `entity_role`, `entity_ref` (the Simple graph: `entities + args + G * Z` nodes, [Z](#the-simple-graph) the relations without argument slots) |
| `args` | always | `relation_args` (the Simple graph: `2 * args` edges) |
| `targets` | iff the schema has targets | `target_entity`, `target_group` |
| `history` | iff the schema has history | `history_entity`, `history_dt` |
| `numeric` | iff the batch stores `numeric_values` | `numeric_values` |
| `static_instances`, `static_args` | iff `statics='shared'` (refused otherwise) | the static blocks (`I_b`) and `static_args` (`A_s`) |

Constant literals count as the masked literals do (a tuple, its arguments and, with goal or subgoal nodes, an
entity, and a target if it is one). The offset arrays keep their sizes (`G + 1`, `G * R + 1`, `G` the rows of the call).
Exceeding the graph capacity raises
before encoding; tuple counts have no separate capacity: a tuple has an argument, or is the one tuple of a cell of a
relation without argument slots. The batch fills the first entries of each array and the rest is zero (`static_offsets`
and `static_arg_offsets` repeat their last value). `batch.sizes` holds the true sizes: `entities`, `tuples`, `args`,
`targets`, with history `history`, with numeric values `numeric`, with shared statics `static_instances`,
`static_tuples` and `static_args`. A batch that does not fit (a capacity too small, or an index type too narrow) leaves
every array zero and sets `sizes['overflow']`; `sizes['capacity_overflow']` and `sizes['index_overflow']` tell which.
Nothing raises.

```python
fixed_encoder = encoding.FlatRelationEncoder(task)
capacities = dict(graphs=8, entities=64, args=512)
one = fixed_encoder.encode([state], capacities=capacities)
three = fixed_encoder.encode([state] * 3, capacities=capacities)
assert one.relation_args.shape == three.relation_args.shape == (512,)
assert three.entity_offsets.shape == (4,) and three.sizes["entities"] == 3 * one.sizes["entities"]
exact = fixed_encoder.encode([state])
assert np.array_equal(one.relation_args[: one.sizes["args"]], exact.relation_args) and not one.sizes["overflow"]

tight = fixed_encoder.encode([state] * 3, capacities=dict(graphs=8, entities=16, args=512))
assert tight.sizes["capacity_overflow"] and not tight.relation_args.any()
```

### Capacity bounds

`encoder.capacity_bounds(table_or_suite, graphs, *, actions=True, drop_noops=False, history=0, input_shapes=None,
input_totals=None)` computes capacities (the last two for the [inputs of a definition](#sizes-and-capacities))
that no batch of `graphs` rows exceeds, from the instances and the schema alone (no rollout, nothing encoded):
`table_or_suite` is a `Task`, `TaskHandle` or `TaskTable` of the encoder's domain, or a `TaskSuite` (its tables whose
catalog is the encoder's). The bounds of one graph are the largest over the instances, whether a row has its
instance's goal or a goal of its own (`goals=` masks), and those of `graphs` rows are `graphs` times them. With
`actions` the rows bring expansion rows (`actions=` of `encode`, `obs_actions=True`); `history` is the most steps a
row's history has (0: `history_max_steps`, which a schema that encodes every step needs). Rows with constant literals
of their own (`goal_constants`, `subgoal_constants`) are not covered.

The result, a `CapacityBounds`, is a dict of the keys that `capacities` take (`graphs`, `entities`, `args`, and
`targets`, `history`, `numeric`, `static_instances` and `static_args` where the schema has them), so it goes directly
into `encode(..., capacities=...)` and `BatchedEnv(..., obs_capacities=...)`; with `drop_noops` it also has the
`successors` that `obs_capacities` takes for `obs_drop_noops=True` (without the drop the kept rows are all the
successors, which the most actions of the batch bound already). `relation_tuples` holds the tuples of each relation by
name, in catalog order, `exact` and `relation_exact` tell which bounds some batch reaches and which are upper bounds:

| Bound | Per graph | Kind |
|---|---|---|
| `graphs` | the rows | exact |
| a static relation | the instance's static tuples (none under `statics='shared'`) | exact |
| a numeric relation, `numeric` | the instance's numeric slots | exact |
| `history` | the steps of a row | exact |
| `static_instances`, `static_args` | the largest static blocks, one per instance among the rows | exact |
| a fluent or derived state relation | the atom slots of its predicate | upper bound |
| a goal relation (any level and derivation) | the atom slots of its predicate, plus the instance goal's literals of fixed truth | upper bound |
| a history relation | the steps times the atom slots of its predicate | upper bound |
| the history relation of an action relation, `_hist_next_` | the steps (one action a step), the steps less one | upper bound |
| an action relation | the ground actions of its schemas that the delete relaxation reaches and whose static preconditions hold | upper bound |
| `successors` | those ground actions of every schema: the expansion rows of a state | upper bound |
| `entities`, `args`, `targets` | counted from the relations as the encoder counts them | upper bound |

The atom slots are the instance's (`atoms='reachable'` and `'auto'` give only the relaxed-reachable atoms one, which
tightens every bound but the static ones). The action bounds come from a grounding of the delete relaxation; past its
budget they are unknown: the value is None, `unbounded` names the keys and relations without a bound, `reason` says
why, and such a dict is refused as capacities. A relation without tuples in every instance has the exact bound 0.

relmo's per-relation capacities map by name: `FlatCapacities.for_relations(dict(zip(encoder.relation_names,
encoder.relation_arities)), tuples=bounds.relation_tuples, nodes=bounds["entities"], graphs=bounds["graphs"])`.

```python
bounds = fixed_encoder.capacity_bounds(task, 8)
assert set(bounds) == {"graphs", "entities", "args"} and bounds["graphs"] == 8
assert bounds.exact == {"graphs": True, "entities": False, "args": False} and not bounds.unbounded
walk = [task.initial_state]
for _ in range(20):
    walk.append(task.successor_states(walk[-1])[-1])
for start in range(0, len(walk), 8):
    batch = fixed_encoder.encode(walk[start : start + 8], capacities=bounds)
    assert not batch.sizes["overflow"]
    counts = batch.relation_counts.sum(axis=0)
    assert all(n <= bounds.relation_tuples[r] for r, n in zip(fixed_encoder.relation_names, counts))
lanes = dict(zip(fixed_encoder.relation_names, fixed_encoder.relation_lanes))
assert all(bounds.relation_exact[r] == (lanes[r] == "static") for r in lanes if bounds.relation_tuples[r])
```

**`into=`** writes the encoding into an earlier batch instead of new memory: a `FlatBatch` that a call with the same
capacities made for the same number of rows of this schema, physical options (layout, index type, stored arrays) and
table. Every array of the batch is rewritten as a fresh
encode would make it (the Simple graph, the numeric values and the static blocks of the call's instances included), and
the call returns the batch with its `sizes` updated. It needs capacities and host rows, and raises `ValueError` before
writing if the batch does not fit the call. Reuse aliases: every array and tensor exported from the batch before the
call shares the memory that the call overwrites, and nothing waits for readers or copies on write, so use it once the
batch's previous contents are no longer read ([Reusing a batch's memory](rl.md#reusing-a-batchs-memory) shows it on
an environment pool).

**Memory of batches.** A batch is one block of memory. Fresh memory costs a kernel page fault per 4 KiB page, which
for a batch of tens of megabytes is several times the work of filling it, so released blocks are kept and handed out
again with their pages still mapped. The same cache serves the other batch outputs (`mymyr.rl.expand`, table batches).
It is bounded:

| Block size | Served by | Bound |
|---|---|---|
| up to 128 KiB | the system allocator | not cached by mymyr |
| up to 4 MiB | a cache private to the thread that releases the block | 4 blocks per thread |
| above 4 MiB | a cache shared by all threads | 8 blocks and 512 MiB in all; a block above 256 MiB is never kept |

A block returns to the cache of the thread that drops its last reference, whichever thread made it. Blocks are
anonymous memory mappings, so dropping one gives its memory back to the operating system. A shared block that no
acquire takes within the 256 acquires of blocks above 128 KiB that follow its release is dropped by itself, so a one-off
huge batch does not stay resident. `mymyr.block_cache_bytes()` reports what the calling thread's cache and the shared
cache hold, and `mymyr.trim_block_cache()` frees all of it; other threads' private caches are freed when those threads
end. Arrays that a batch still owns keep their memory either way.

```python
big = fixed_encoder.encode([state] * 20000)  # a batch of several megabytes
del big  # its block goes back to the cache
assert mymyr.block_cache_bytes() > 0
mymyr.trim_block_cache()  # and back to the system
assert mymyr.block_cache_bytes() == 0
```

## Streams and collation

Rows that arrive one by one (a search expanding states, an actor stepping several environments) are encoded in one call
by collecting them in a stream. `encoder.stream(*, framework=None)` returns an append-only `FlatStream`,
`encoder.mutable_stream(*, framework=None)` a `FlatMutableStream` whose rows have indices you choose. A stream copies
the rows it is given, so the caller's arrays can be reused at once, and `flush` encodes all rows it holds in a single
`encode` call: the batch equals `encoder.encode(rows, ...)` over the same rows bit for bit, whatever the way the rows
arrived.

```python
stream_encoder = encoding.FlatRelationEncoder(task, targets=("goal", "action"))
table = rl.as_table(task)
states = [task.initial_state]
for _ in range(3):
    states.append(task.successor_states(states[-1])[0])

stream = stream_encoder.stream()
stream.append(states[:2], actions=rl.expand(table, states[:2]))
stream.append(states[2:], actions=rl.expand(table, states[2:]))
assert len(stream) == 4
flushed = stream.flush()                     # the stream is empty again
assert len(stream) == 0 and flushed.num_graphs == 4
expected = stream_encoder.encode(states, actions=rl.expand(table, states))
assert np.array_equal(flushed.relation_args, expected.relation_args)
assert np.array_equal(flushed.entity_ref, expected.entity_ref)

mutable = stream_encoder.mutable_stream()
mutable.append([7, 3], states[:2], actions=rl.expand(table, states[:2]))
mutable.update(3, states[2], actions=rl.expand(table, states[2:3]))
mutable.remove(7)
assert list(mutable.indices()) == [3] and 3 in mutable
assert mutable.flush().num_graphs == 1       # the rows are kept
assert len(mutable) == 1
```

- **`FlatStream.append(states, task_ids=None, *, derived=None, goals=None, actions=None, subgoals=None, history=None,
  inputs=None, previous=None, previous_derived=None)`** takes the arguments of `encode` and adds the rows. `flush(*,
  framework=None, threads=1, pool=None, capacities=None)` takes the remaining arguments of `encode`, encodes the rows in
  the order of the appends and **empties** the stream. A flush that raises, or whose batch overflowed its `capacities`,
  keeps the rows. `clear()` drops the rows, `len(stream)` counts them, `stream.encoder` is the encoder.
- **`FlatMutableStream`** stores each row under an index: `append(indices, states, task_ids=None, *, ...)` adds rows
  under new indices, `update(indices, states, ...)` replaces the rows under held ones (with all their inputs), and
  `remove(indices)` drops them. An index is an int, an integer array or a sequence of ints; any 64-bit integer,
  negative ones included. `flush` encodes the rows in **ascending order of their indices** and **keeps** them, so
  graph `j` of the batch is the row of `indices()[j]`; `index in stream` tells whether a row is held. An index that is
  repeated within a call or already held raises `ValueError` on `append`; an index that is not held raises `KeyError`
  on `update` and `remove`. A call that raises changes nothing.
- **Subgoals and history.** `subgoals` and `history` are as in `encode` and are optional per row: a row without them
  has empty layers and no history, the same batch as `encode` gives for it. A stream stores `max_goal_level` layers per
  row and the valid steps of each history, and a flush pads the histories to the longest, so rows with histories of
  every length can share a stream.
- **Previous states.** Every append and update of an encoder that `reads_previous` gives the [state before each
  row](#goals-newly-reached-and-undone) (`previous=`), which the stream keeps with the row; `previous_derived=` is
  given with every row or with none.
- **Per-row inputs.** `derived`, `goals` and `actions` are as in `encode`, with one rule: every row of a stream gives
  the same inputs. The first rows appended to a stream without rows decide (a stream with `goals` keeps a goal for
  every row, a stream with `actions` the action rows of every state, a single `[1, W]` goal is copied for every row),
  and a later `append` or `update` that gives other inputs raises `ValueError`. A stream that holds no rows again takes
  any inputs. Rows narrower than their instance are refused when appended, with the same errors as `encode`; errors
  that need the encoder (a goal bit with no atom slot, action labels of another instance, an action order that is not
  canonical) are raised by `flush`, which keeps the rows.
- **Inputs of a definition.** With a custom schema (`spec=` with inputs), `append` and `update` take `inputs=` as
  `encode` does, and every row of a stream gives the same inputs (an optional input is given by all rows or none).
  They are checked when appended, with the errors of `encode`. The stream copies what the definition reads of each
  row: its state words and the retained rows of each input of rows (the newest `keep_last`, or all of them), oldest
  first, so an `encoding.RowRing` is captured in logical order whatever its head and the ring's arrays can be reused at
  once. A flush gives the definition the rows at their places in the input, so the `entity_ref`
  of its node (the position) is the one appended; `capacities` take the node sets' capacities as in `encode`.
- **Action rows.** The action rows of the appended expansions are copied and joined in row order, so a flushed batch
  is that of one expansion over all rows: the `entity_ref` of an action entity is what `encode` gives for the same
  states and action rows. The row of an action entity in the expansion it was appended with is `x.offsets[k] +
  entity_ref`, where `x` is the expansion given to the `append` (or `update`) that stored the state and `k` is the
  state's row in that call, so `x.action(x.offsets[k] + entity_ref)` is the entity's action. The flushed batch does not
  number its graphs as `x` does: graph `j` of a flush is the `j`-th row appended, and of a mutable flush the row of
  `indices()[j]`.
- **Threads.** The methods of one stream take turns (a flush holds the stream until its batch is encoded); a stream is
  not a way to encode concurrently, use one stream per producer or `encode` itself.
- **Shared statics** and **capacities** work as in `encode`; batches and streams are not picklable.

### Collation

`encoding.collate(batches)` concatenates host or CUDA batches in list order. Empty slices retain their schema; the
list must contain at least one batch. The result equals one encode of all rows in the same order. Entity references
stay local to their graph; entity ids and offsets receive the appropriate prefixes. Relation-major cells are
interleaved by relation across the slices. Mixed schemas, tables (`table_fingerprint`), layouts, index types,
static representations or devices raise `ValueError`. Batches with subgoal layers and history steps (their actions
and order included) collate on the host and on the device alike: the history arrays are concatenated as the target
arrays are, and a device collation's `capacities` bound the steps with `history`. Host collation also takes batches with [shared statics](#shared-statics): the result holds one static
block per instance of its graphs, in ascending instance order, as one encode of all rows does; slices whose static
relations differ, or whose blocks of one instance differ in their tuples or arguments, raise `ValueError`. It takes
`numeric_values` (each value follows its tuple into the result's segment order; the slices agree on
`numeric_relations` and `numeric_dtype`) and the [Simple graph](#the-simple-graph) (the node ids in `edge_index` are
shifted by the nodes of the batches before).
Overflowed inputs are refused. Host collation allocates exact arrays; device collation accepts
`capacities=` and reports overflow through `device_sizes`. All accumulated totals use uint64 before index checks.

## Relation definitions

An `EncodingSpec` declares what the relations of an encoding are made of: the facts of the encoded state and of the
previous one, the literals of the goal and of the subgoals, the applicable actions, inputs that a call passes beside
the states, and views over them. It declares [node sets](#node-sets) over any of these, and a relation takes any number
of nodes of any of the sets beside the objects. `FlatRelationEncoder(table, spec=definition)` binds it to a
table, and the encoder then works like any other: its batch has the arrays described on this page plus the node sets
of the definition, and every path of the encoder takes it (the CPU encoder, device calls, the torch op, the JAX target,
collation, streams and the rollout environments; [what a definition encodes](#what-a-definition-encodes) has the
exceptions). A definition is logical only: it names sources, relations and
entities and nothing about how a batch is laid out, so the physical options (`layout`, `index_dtype`, `emit_counts`,
...) stay the encoder's. The scripts `examples/relations_state.py`, `examples/relations_candidates.py` and
`examples/relations_rows.py` show one source type each, `examples/relations_nodes.py` nodes of facts, goals and actions
in one definition, `examples/relations_tree.py` a search tree, and `examples/relations_effects.py` the effects of the
actions, a tree below each state and rows that join the two.

```python
blocks = mymyr.Task.from_text("tests/data/tasks/blocks__probBLOCKS-8-0.txt")
definition = encoding.EncodingSpec()
previous = definition.input.state_words("previous")  # each row's previous state, on the row's task
kept = definition.state.facts("on", arity=2) & previous.facts("on", arity=2)  # the `on` facts both states have
definition.relation("kept_on", each=kept, slots=kept.objects)
candidates = definition.input.rows("candidates", optional=True)
definition.relation("proposed", each=candidates, slots=candidates.objects("objects", 2))
trace = definition.input.rows("trace", keep_last=3)
step = definition.entities("step", trace, fields={"dt": trace.field("dt")})
pair = trace.pairs(0, 1)
definition.relation("next_step", each=pair, slots=(step[pair.left], step[pair.right]))
defined = encoding.FlatRelationEncoder(blocks, spec=definition)

first = blocks.initial_state
rows = np.asarray(blocks.encode([first, blocks.successor_states(first)[0]]))  # uint64 [2, W]
trace_arrays = {"count": np.array([1, 4], np.int32), "dt": np.array([[9, 0, 0, 0], [1, 2, 3, 4]], np.int32)}
defined_batch = defined.encode(rows, inputs={previous: rows[[0, 0]], trace: trace_arrays})  # no candidates
assert defined.relation_names == ["kept_on", "next_step", "proposed"]
assert defined_batch.relation("proposed").counts().tolist() == [0, 0]
assert [s["dt"].tolist() for s in defined_batch.nodes("step").decode()] == [[9], [2, 3, 4]]
assert defined_batch.relation("next_step").counts().tolist() == [0, 2]
```

### Sources, inputs and views

- **State facts.** `definition.state.facts(predicate, arity=...)`: an item per fact of the predicate in the encoded
  state; for a static predicate the instance's tuples, for a derived one the row's derived words (`derived=`, or
  evaluated). The objects of an item are its arguments. A predicate family in place of the predicate gives the facts
  of each of its members (see [every predicate of a domain](#every-predicate-of-a-domain)). `definition.previous` is
  the state before it, which every call then passes as `previous=`.
- **Goal literals.** `definition.goal.facts(predicate, sign, arity=...)`: an item per literal of the sign `sign` (1 or
  -1, always written) in the goal of the row, `definition.subgoal(level)` the same of a subgoal level (1 to 3). They
  hold the literals of fixed truth as well. Static predicates have goal literals, too.
- **Actions.** `definition.actions.of(definition.each_normalized_action_family())`: an item per distinct ground action
  of the `actions` of the call, with its binding as objects.
- **State words.** `definition.input.state_words(name)`: uint64 `[G, W]`, one row of words per row on the row's task,
  read like the states; `words.facts(predicate, arity=...)` are the facts they set.
- **Conjunctions.** Facts and literals of one predicate (or family) combine to those that are in some masks and not in
  others, at most four of them, whose literals are of one sign: `a & b` are the items of both, `a - b` those of `a` that
  `b` does not have (`b` may add one mask to those of `a`), and `literals.true_in(state)` and `literals.false_in(state)`
  the literals that hold there or do not. `state` is `definition.state`, `definition.previous`, a state-words input, the
  [states of rows](#rows-that-refer-to-each-other) or [those after the actions](#the-states-after-the-actions).
  `goal.split(state)` gives both parts of all literals of the goal. The order in which a conjunction is written does not
  matter: equal ones have equal text and fingerprints.
- **Rows.** `rows = definition.input.rows(name, keep_last=None)`: a list per graph with columns of the caller, oldest
  row first and duplicates kept: the candidates of a planner, the steps of a trace, the nodes of a search tree. With
  `keep_last` the newest `min(count[g], keep_last)` rows are retained, else all. A relation over `rows` has a tuple per
  retained row. The [columns](#rows-and-their-columns) say what a row holds; `rows.pairs(a, b)` are the pairs
  `(j + a, j + b)` of retained positions (`max(retained - max(a, b), 0)` of them; equal offsets pair a position with
  itself), with the ends `pair.left` and `pair.right`.
- **Node sets.** `definition.entities(name, each, fields={...})` gives every item of a source an entity, see
  [node sets](#node-sets). A batch has `<name>_offsets`, `<name>_entity` and, for a set over rows,
  `<name>_<field>`; `batch.nodes(name)` reads them (`offsets`, `entity`, `decode()`).
- **Relations.** `definition.relation(name, each, slots)` gives a tuple per item of `each`. The slots are the
  objects of the item (`each.objects`, or a column `rows.objects(name, arity)`) and nodes (`goal[each]`, `step[trace]`,
  `step[pair.left]`), any number of both in any order: `a + b` or a tuple of slots concatenates them.
  `batch.relation(name)` reads a relation's tuples (`counts()`, `decode()`). Without a preset the relation ids are the
  relation names in sorted order.
- **Nothing to attach to.** What the objects of a literal or action without arguments are is the definition's
  `EncodingSpec(nullary=...)`: `'auxiliary'` (the default) the auxiliary entity of the graph, `'arity0'` no slot and
  `'omit'` no relation. The objects of a nullary atom are none. `x.objects_as(policy)` says it for one relation.
  In a definition that extends a preset with [predicate virtual nodes](#predicate-virtual-nodes), the objects of a
  literal start with the node of its predicate; those of an atom do not.

A call passes `inputs={handle or name: arrays}`: state words as an array, rows in one of the
[forms](#rows-and-their-columns) below. An input declared
with `optional=True` may be left out or `None`: missing rows have no items, missing state words
no set bit. A call without rows reads no input, so it may leave out any of them, on the host and on a device, in a
stream's `append`, in the torch op and inside JAX. Every input of a row is checked before it is read: words narrower
than the instance or with a bit it does not have, a count outside `[0, K]`, an object outside the instance's
objects, a ring head outside `[0, K)` or a reference to nothing. The host encoder raises `ValueError` naming the input
and the row; device
calls, the torch op and the JAX target encode the row as an empty graph and set the flag 4 of their sizes
(`sizes['invalid_input']`). In a rollout, providers attached to the environment produce the inputs at every step: see
[rollout inputs of relation definitions](rl.md#rollout-inputs-of-relation-definitions).

### Rows and their columns

The columns of an input of rows are declared by methods, in any order; a name is any identifier but those of the arrays
beside the columns (`count`, `head`, `first`, `offsets`, `entity`), and `objects` is the name of a column of objects.
With `G` graphs of at most `K` rows a call passes these arrays:

| Column | Arrays | Used as |
|---|---|---|
| `rows.field(name)` | int32 `[G, K]` | a value of the nodes over the rows (`fields={...}`) |
| `rows.objects(name, arity=1)` | int32 `[G, K, arity]`, objects of the graph's instance | slots of a relation over the rows, or over facts of them |
| `rows.signed_masks(name)` | `<name>.pos`, `<name>.neg` uint64 `[G, K, W]`, with derived predicates `<name>.derived_pos`, `<name>.derived_neg` `[G, K, D]` | the literals observed at a row: `.facts(predicate, sign, arity=...)`, an item per row and literal |
| `rows.bindings(name)` | `<name>.schema` int32 `[G, K]` (-1: no action), `<name>.binding` int32 `[G, K, B]` | the action of a row: `.of(definition.each_normalized_action_family())` |
| `rows.states(name)` | uint64 `[G, K, W]`, optional `<name>.derived` uint64 `[G, K, D]` | a state per row, [below](#rows-that-refer-to-each-other) |
| `rows.ref(name, to, optional=False)` | int32 `[G, K]` | a reference to another row, an action or a node, [below](#rows-that-refer-to-each-other) |

The arrays come in one of three forms, and equal rows give equal batches in all of them:

- **Padded:** `{"count": count, "<column>": array, ...}`, `count` int32 `[G]`: the first `count[g]` rows of graph `g`
  are its rows, and what lies past them is never read. A column of several arrays is a dict of them or its arrays by
  their names (`{"seen": {"pos": ..., "neg": ...}}` or `{"seen.pos": ..., "seen.neg": ...}`). A tuple `(count,
  *columns)` has the columns in ascending order of their names; another column moves those after it, so keep the names
  in code.
- **Ring:** the padded arrays with `"head"` int32 `[G]`: row `p` of graph `g` (0 the oldest) is at slot
  `(head[g] + p) % K`, so a full ring overwrites its oldest row without moving the others. `encoding.RowRing(count,
  head, **columns)` is the same as an object (a pytree in JAX), and the `mymyr.rl.Trace` of a `TransitionRecorder` is
  taken as it is (its `words`, `schema` and `binding` are not read). Rows are always numbered from the oldest, never by
  slot. A list of objects alone without `keep_last` takes no ring.
- **Ragged:** `{"offsets": offsets, "<column>": array, ...}`, `offsets` int32 `[G + 1]` from 0: the arrays have no
  padding, graph `g` has the rows `[offsets[g], offsets[g + 1])`. One graph of a million rows beside many empty ones
  costs its rows alone. `encode`, the streams and the device rings take this form, of host and of device arrays (a
  ring keeps the rows of its `input_shapes` for every graph). The calls inside compiled functions ([the torch
  op](#the-call-of-a-relation-definition), JAX) and the inputs of environments have a row per graph and take the other
  two: `encoding.pad_rows(rows, most)` gives the padded form of ragged rows in the framework they are in, inside a
  compiled function too, since `most`, the most rows of a graph, fixes the shapes. A graph with more rows is refused by
  the host and flagged by the calls that wait for nothing.

An input can have one column of signed masks and one of bindings, and any number of the others.

### Rows that refer to each other

A tuple can hold the nodes of different items: the parent and the child of an edge, the action that a row chose and the
goal it was chosen for. A **reference column** names one of them in every row:

- `rows.ref(name, other_rows)`: a row of another input or of the same one, by its place in its input (0 the first row
  that the call passes, whatever `keep_last` leaves out);
- `rows.ref(name, definition.actions)`: an action of the call, by its canonical successor index;
- `rows.ref(name, node_set)`: a node of a set of goal or subgoal literals, or of a set of atoms of the state, by its
  [literal key](#nodes-and-targets) (`encoding.literal_keys`).

`N[ref]` is the node that the column names in the row of the relation's item. It stands in any slot, beside others and
objects:

```python
notes = encoding.EncodingSpec()
wanted = notes.entities("goal", notes.goal)
chosen = notes.entities("move", notes.actions.of(notes.each_normalized_action_family()))
note = notes.input.rows("note")                              # "this action, for this goal, with this object"
act, aim = note.ref("act", notes.actions), note.ref("aim", wanted, optional=True)
notes.relation("note", note, chosen[act] + wanted[aim] + note.objects("about"))
noting = encoding.FlatRelationEncoder(blocks, spec=notes)

on = rl.as_table(blocks).predicate_names.index("on")
aims_of = encoding.literal_keys(noting, np.array([on, on], np.int32), np.array([[0, 4], [1, 5]], np.int32),
                                np.array([True, True]), 0, np.zeros(2, np.int32))  # the goals (on o0 o4), (on o1 o5)
noted = noting.encode(rows[:1], actions=True, inputs={"note": {
    "offsets": np.array([0, 3], np.int32), "act": np.array([0, 1, 1], np.int32),
    "aim": np.array([aims_of[0], aims_of[1], -1], np.int32), "about": np.array([[1], [2], [0]], np.int32)}})
assert noted.relation("note").counts().tolist() == [2]       # the third row names no goal
```

- **A tuple exists when every node it names does.** With `optional=True` the value -1 names nothing, and a tuple with
  that node is left out. The same holds for a literal key whose literal is not in the set, for a row that `keep_last` or
  a view leaves out, and for an action that the expansion left out (`drop_noops`).
- **A value out of range is an error:** a place outside the rows of the call, an index outside the actions, a key that
  is no literal of the instance (of a set of atoms: no atom), or -1 without `optional`. The host raises `ValueError`
  naming the input, the row, the column and the value. On a device an exact call raises `ValueError`, and one with
  capacities waits for nothing and sets `invalid_input`; nothing is read at such a value.
- **In a ring**, places would change with every row that is overwritten. A ring whose rows are referred to has
  `first` int32 `[G]`, the serial number of its oldest row, and the references hold serial numbers: a number below
  `first[g]` is a row that the ring has dropped, and names nothing.

**Views.** `rows[k:]` are the retained rows without the first `k`, as a source and as the target of a reference.
`N[rows[0]]` and `N[rows[-1]]` are the nodes of the first and of the last row of the graph, in any relation. The last
`k` rows are those of `keep_last=k`.

**States of rows.** `S = rows.states(name)` is a [state](#sources-inputs-and-views) per row: `S.facts(predicate)` has an
item per row and fact, `S.facts(p) - definition.state.facts(p)` the facts that a row's state adds to the encoded one and
`goal.true_in(S)` the goal literals that hold in it. `S[ref]` is the state of the row that a reference names, read in
the rows of the reference, so `S[dst].facts(p) - S[src].facts(p)` are the facts that an edge adds. (A reference that
names no row gives a state of the static atoms alone; a row outside the reference's view still gives its state.)
Without `<name>.derived` the encoder evaluates the axioms of each state, on a device with the
[evaluator of its other states](#what-the-device-encodes).

**Nodes of rows.** A node set over rows has a node per row, and `N[x]` is the node of the row of a fact or an action `x`
of these rows. A set over the facts of rows has a node per row and fact: with `F` over `S.facts(p)`, `F[ref, x]` is the
node that the atom of `x` has in the row that `ref` names.

**Pairs by reference.** `rows.distinct(a, b)` are the distinct pairs of rows that two columns name, ascending; with a
column of parents and one of children `.siblings()` are the pairs of different children of one parent and `.cousins()`
those whose parents are siblings, as in the [rooted horizons](#rooted-horizons) (a row that names itself is not its own
parent; on a device the rows named need a column, whose extent bounds how many there are). `actions.distinct(ref)`, for the
actions of rows, has one item per distinct (row named by `ref`, objects), whose node is `N[ref]`.

### Trees

`tree = definition.input.tree(name="tree", root=True)` declares the two inputs of rows of a search tree (or any dag from
a root): `tree.nodes` with the column `state`, node 0 the root, and `tree.edges` with the references `src` and `dst` to
the nodes and the column of bindings `actions`. `tree.state`, `tree.src`, `tree.dst` and `tree.actions` are these
columns. With `root=False` the root is no item: `tree.nodes` is the view without it.

A call passes `inputs={"tree": view}`, a [`HorizonView`](#building-horizons), or the arrays as `{"tree": {"nodes":
{...}, "edges": {...}}}`, each in any form of rows. The tree supplies the states of the call, which are those of its
roots, and a view its task ids: `states` is left out.

```python
search = encoding.EncodingSpec()
tree, p = search.input.tree(), search.each_domain_predicate(static=False)
at_node, at_edge = search.entities("state", tree.nodes), search.entities("step", tree.edges)
open_goal = search.entities("goal", search.goal)
root = search.state.facts(p)
search.relation(p.name, root, at_node[tree.nodes[0]] + root.objects)           # the facts of the root
new = tree.state[tree.dst].facts(p) - tree.state[tree.src].facts(p)
search.relation("[+]" + p.name, new, at_edge[new] + new.objects)               # what each edge adds
met = search.goal.facts(p, 1).true_in(tree.state)
search.relation("[+]" + p.name + "[met]", met, at_node[met] + open_goal[met])  # which goals hold in which node
search.relation("leads", tree.edges, at_node[tree.src] + at_edge[tree.edges] + at_node[tree.dst])
siblings = tree.edges.distinct(tree.src, tree.dst).siblings()
search.relation("sibling", siblings, at_node[siblings.left] + at_node[siblings.right])
search.targets("state", at_node[tree.nodes[1:]])                               # the root is no target
searching = encoding.FlatRelationEncoder(blocks, spec=search)

below = encoding.horizon(blocks, rows[:1], depth=2)
grown = searching.encode(inputs={"tree": below})
assert grown.relation("leads").counts().tolist() == [len(below.edge_src)]
assert len(grown.target_entity) == len(below.nodes) - 1
padded = encoding.pad_rows(below, (len(below.nodes), len(below.edge_src)))   # what a compiled function takes
assert np.array_equal(searching.encode(inputs={"tree": padded}).relation_args, grown.relation_args)
```

**The horizon encoders as definitions.** `EncodingSpec.preset(horizon_mode=..., ...)` is the definition of a [horizon
encoder](#horizons-and-transitions) over the input `tree`, for each mode, root policy and nullary policy, with kin
relations, subgoal levels and [goal nodes](#goal-nodes-of-a-horizon). It gives the graphs of the encoder with the same
options: the same relation names and tuples, entities and targets. Its node sets are `nodes["tree"]`, the states, and
`nodes["goal"]` and `nodes["subgoal"]` where the options name them, and `input.tree()` returns the handles of the tree,
so declarations extend it:

```python
judged = encoding.EncodingSpec.preset(horizon_mode="full", root_policy="encode_only", targets=("goal", "state"))
below_root = judged.input.tree()
left = judged.goal.facts("on", 1, arity=2).false_in(below_root.state)        # the open goals of every node
judged.relation("open_on", left, judged.nodes["tree"][left] + judged.nodes["goal"][left])
judging = encoding.FlatRelationEncoder(blocks, spec=judged)
assert judging.encode(inputs={"tree": below}).relation("open_on").counts()[0] > 0
```

The horizon encoders are the fast path of these definitions and take what they do not say: predicate virtual nodes,
subgoal levels with `repeated_literals` other than `"every"`, and the Simple graph.

**On devices** a view [built on the device](#horizons-on-the-device) is taken as it is, exact and with capacities. The
JAX function takes the tree as padded rows, `encode(encoder, inputs={"tree": {"nodes": ..., "edges": ...}})`,
and the torch op the operands of its two inputs: `encoding.pad_rows(view, (nodes, edges))` gives them from a view. In
JAX a [horizon or transition encoder](#horizons-and-transitions-inside-jax) takes the same trees. A tree without a node
has no root: the host raises `ValueError`, and a call of device arrays reports the row as invalid.

### The states after the actions

`definition.actions.after` is a state per action of the call: the one it leads to, from the `succ` of the expansion.
Facts over it have an item per action and fact, and a set of all actions names the action of each: what an action adds
and which goals it reaches are relations of its node. A call with actions then passes the expansion with its successor
states, or `actions=True`, by which every call expands the rows itself, in JAX too; rows of labels alone
(`rl.ActionRows`) are refused. Observations with `obs_actions=True` hold these states as well.

```python
effects = encoding.EncodingSpec()
p, acts, state = effects.each_domain_predicate(static=False), effects.actions, effects.state
move = effects.entities("move", acts.of(effects.each_normalized_action_family()))
goal = effects.entities("goal", effects.goal)
adds = acts.after.facts(p) - state.facts(p)
effects.relation("[+]" + p.name, adds, move[adds] + adds.objects)
gain = effects.goal.facts(p, 1).false_in(state).true_in(acts.after)
effects.relation("reaches_" + p.name, gain, move[gain] + goal[gain])   # this action newly satisfies this goal

affected = encoding.FlatRelationEncoder(blocks, spec=effects).encode(rows, actions=True)
assert affected.relation("reaches_on").counts().tolist() == [0, 1]
```

### Node sets

`N = definition.entities(name, each)` declares one entity per item of `each`: facts, literals or a whole
`definition.goal`, the actions, the rows of an input, a list of these, or a dictionary that gives each
its entity role. `N[x]` is the node of the item of a relation over `x`, and a relation may name nodes of several sets
beside its objects:

```python
aims = encoding.EncodingSpec()
p, a, state = aims.each_domain_predicate(static=False), aims.each_normalized_action_family(), aims.state
met, unmet = aims.goal.split(state)                         # the goal literals that hold, and the others
fact = aims.entities("fact", state.facts(p))
goal = aims.entities("goal", {"met": met, "unmet": unmet})  # one set with two entity roles
move = aims.entities("move", aims.actions.of(a))
now = state.facts(p)
aims.relation(p.name, now, fact[now] + now.objects)
for sign, mark in ((1, "[+]"), (-1, "[-]")):
    want = aims.goal.facts(p, sign)
    aims.relation(mark + p.name, want, goal[want] + want.objects)
    both = want & now                                       # the literals whose atom is a fact of the state
    aims.relation(mark + p.name + "@", both, fact[both] + goal[both])
does = aims.actions.of(a)
aims.relation(a.name + "!", does, move[does] + does.objects)
aims.targets("unmet", goal[unmet])                          # a part of a set as targets
aims.targets("move", move)

aiming = encoding.FlatRelationEncoder(blocks, spec=aims)
aimed = aiming.encode(rows, actions=True)
assert aimed.nodes("goal").offsets.tolist() == [0, 7, 14]   # a node per goal literal, whether it holds or not
assert set(aiming.schema.target_group_names) >= {"unmet", "move"}
assert aimed.relation("[+]on").counts().tolist() == [7, 7]
assert aimed.relation("[+]on@").counts().tolist() == [1, 1]  # one of them holds in each state
print(aiming.describe(aimed, 0))
slots = np.array([2, 8])                                     # of row 0 an open goal, of row 1 an action
assert (encoding.goal_of_target(aimed, slots) >= 0).tolist() == [True, False]
assert encoding.action_of_target(aimed, slots).tolist() == [-1, 2]
```

The same encoder gives the same bytes for tensors on a CUDA device, through the torch op and in JAX. The nodes and
relations of actions are those of the `actions` of the call, whatever the backend.

- **An item has one node.** Literals are items of their own, one per sign and level, and so are atoms: a goal and the
  fact that satisfies it are two nodes, in two sets. The sources of one set, and of all sets of a definition and its
  preset, share no item. A declaration that could break this is refused, with the source that has the nodes already.
- **`N[x]` needs a node for every item.** `goal[want & now]` is fine for a set of all goal literals, and `fact[want]` is
  refused, since a goal literal need not be a fact: write the intersection. A conjunction of a literal and an atom has
  a node in a set of literals and in one of atoms. The facts of rows name the node of their literal in a
  set over them, or that of their row in a set over the rows. What cannot be decided before the domain is known
  (whether a named predicate is static) is decided when the definition is bound.
- **The order.** A graph has its objects, the auxiliary entity, the nodes of a preset, then the declared sets by
  name. The nodes of a set are ordered by what they are about: the name (`at`, `[+]at[g]`, the action), the row and the
  objects. `entity_ref` is the literal key of a literal or atom (level and sign 0 for an atom; for a static one its
  place among the static atoms of the instance, those of its types included, in the order of `table.predicate_names` and
  then of their objects), the canonical successor index of an action and the position of a row in its input, also for the
  literals that the masks of the row hold. Nodes of the rows of several inputs are ordered by the names of the inputs,
  those of the states after actions behind them.
- **Targets.** `definition.targets(group, N)` lists every node of a set and `definition.targets(group, N[x])` those of
  the items of `x`, in entity order after the targets of a preset. A node is listed in one group.
- **The functions of targets** know what the nodes of a definition stand for: `goal_of_target` gives the literal key of
  a target that is a goal literal, `action_of_target`, `target_of_action`, `action_rows`, `action_entities` and
  `action_indices` read its nodes of actions, `target_mask` takes the names of its groups, and an environment with
  visited tables marks the targets that are actions (`action_visited`), on every backend.
- **The sets of a preset** are there by handle: `EncodingSpec.preset(targets=("goal",)).nodes["goal"]`, so a declared
  relation can say more about the goals, subgoals and actions that the preset gives nodes.

### Every predicate of a domain

`definition.each_domain_predicate(static=..., fluent=..., derived=..., equality=..., compiled=..., types=...)` is a
predicate family: the domain's predicates of the selected kinds (by default all but equality and the top types), named
by no domain in particular. State facts and state words take a family wherever they take a predicate,
`definition.state.facts(family)`, `definition.goal.facts(family, sign)` and `words.facts(family)`, and conjunctions
combine the facts of one family member by member. A relation over them is named by a template of the family's tokens
(`"added_" + family.name`, with `family.arity`) and binds to one relation per member of the domain it is bound to: the
relation the same declaration of that predicate alone gives, with the same slots (the member's arguments, none for a
nullary predicate) and the same tuples, sorted into the catalog like any other relation. Nothing is enumerated per call.
State words hold the fluent slots of a row, so `words.facts(family)` needs a family without static and derived
predicates (`static=False, derived=False`). The static facts of two states are the same: a static member that a
conjunction of states can hold nothing of gives no relation, and a static predicate that is named there is refused. A
generated name that another relation of the definition or its preset also has is refused when the definition binds. The
record holds the family, not its members, so it binds to domains of other vocabularies:

```python
snapshot = encoding.EncodingSpec()
seen_before = snapshot.input.state_words("previous")
fluent = snapshot.each_domain_predicate(static=False, derived=False)
newly = snapshot.state.facts(fluent) - seen_before.facts(fluent)  # the facts of every fluent predicate newly true
snapshot.relation("added_" + fluent.name, each=newly, slots=newly.objects)
snapshot_encoder = encoding.FlatRelationEncoder(blocks, spec=snapshot)
assert snapshot_encoder.relation_names == ["added_clear", "added_handempty", "added_holding", "added_on",
                                           "added_ontable"]
moved = snapshot_encoder.encode(rows, inputs={seen_before: rows[[0, 0]]})  # row 1 picked a block up
assert moved.relation("added_holding").counts().tolist() == [0, 1]
gripper = mymyr.Task.from_text("tests/data/tasks/gripper__prob05.txt")
restored = encoding.EncodingSpec.from_dict(snapshot.to_dict())
assert restored.fingerprint == snapshot.fingerprint
assert encoding.FlatRelationEncoder(gripper, spec=restored).relation_names == [
    "added_at", "added_at-robby", "added_carry", "added_free"]
```

### Records, fingerprints and explain

Binding freezes a definition. Its canonical form names every logical choice and no physical one:
`definition.fingerprint` is its 64-bit hash, `definition.to_dict()` a plain dict that `json` writes and reads back and
`EncodingSpec.from_dict(record)` rebuilds, and a definition pickles as its canonical form. Equal definitions have equal
fingerprints whatever the layout or index type of their encoders. The `schema_fingerprint` of an encoder of a definition
covers the definition and the catalog it binds to, and no physical option. Frozen definitions compare and hash by their
canonical form: a definition equals its copies restored by `pickle` or `from_dict`, and their handles of one kind and
key are equal, so either keys the same `inputs=` entry or dict (hashing a definition freezes it; an open definition
equals only itself).

`encoder.explain()` tells what a bound encoder does, with a definition or with the options of a preset: per relation a
`RelationPlan` (`id`, `name`, `lane`, `source`, `slots`, the operator `op`, the `kernel` that writes its tuples, and
`bound` / `max_tuples`, the most tuples one graph can hold); per kind of [node](#nodes-and-targets) a `NodePlan`
(`name`, `source` the items it stands for, `role`, `targets` the groups these are targets of, `bound` / `max_nodes`, the
most one graph can have, and `relations`, those whose tuples hold one); the inputs a call takes with their dtypes and
shapes; and the instances whose derived words are evaluated. `explanation.relation(name)` and `explanation.node(name)`
look one up, and `str(explanation)` prints it all. `max_nodes` of the goals is for graphs that keep the goal of their
instance, and neither maximum counts the literals of fixed truth of a row's own goals (`goal_constants`,
`subgoal_constants`).

```python
plan = defined.explain().relation("next_step")
assert (plan.op, plan.kernel, plan.max_tuples) == ("row_pairs", "left_right", 2)
record = definition.to_dict()
assert encoding.EncodingSpec.from_dict(record).fingerprint == definition.fingerprint

nodes = open_goals.explain().node("goal_unsatisfied")
assert nodes.targets == ("goal_unsatisfied",) and all(name.endswith("[unsat]") for name in nodes.relations)
print(nodes.source, nodes.max_nodes)                        # the goal literals that do not hold 12
```

### What a definition encodes

| | Supported | Refused when the encoder is built |
|---|---|---|
| Tables | a `Task` or `TaskTable` of one domain; `SuiteEncoder(suite, spec=definition)` binds it to every domain of a suite | |
| Outputs | the relation arrays and the node sets, both layouts, int32 and int64 indices, with or without counts and entity arrays | the Simple graph with its `constant_labels` and the HGraph view (`outputs=('relations',)` only), shared statics (`statics='repeat'` only) |
| Options | the physical options of the encoder | the logical options beside `spec=`: a preset goes into the definition (`EncodingSpec.preset(...)`) |
| Encoders | `FlatRelationEncoder`, `SuiteEncoder` | the horizon, transition and Simple encoders take no definition; the definition of a horizon is a preset with `horizon_mode` |
| Backends | the CPU encoder; on CUDA exact, capacity and captured calls, streams and collation; the torch op `mymyr::encode_flat_v2`; the JAX target `mymyr_encode_flat_v2` | on CUDA a definition with more than 64 input and node set arrays |

A definition may extend a preset that [compares the goals with the previous
state](#goals-newly-reached-and-undone): its calls take `previous=`, and it can have no input named `previous` or
`previous_derived` of its own. No input has the name of an [operand of the call](#the-call-of-a-relation-definition)
(`states`, `goal_pos`, `goal_constants`, ...). What a call of a bound encoder takes and its batch holds is in
`encoder.reads_goals` (the goals of the rows, with `goal_complete` in the batch), `encoder.reads_previous`,
`encoder.reads_actions` and `encoder.has_targets`.

The horizon and transition encoders and the numeric and shared-static presets keep their own paths. A definition
encodes numeric tasks as well, also on CUDA and in JAX, where the rows end with their numeric words, but holds no
numeric relations: one that extends a preset of a numeric domain is refused unless the preset has
`include_numeric=False`.

### Sizes and capacities

A graph has the entities of its objects, its auxiliary entity (when a tuple has an auxiliary slot), those of its
preset's parts, one per item of each node set (`Σ min(count[g], keep_last)` for one over rows), one target entity
per tuple of an event log declared with `targets=True` (each is also one of the call's `targets`) and the predicate
virtual entities of a preset that has them. The capacity of a node set counts its own entities only; the entity capacity
of a call counts all of them. A relation has at most its `explain()` bound of tuples per graph: the slots of the
predicate in the instance for state facts (the tuples of a static one), for a conjunction those of a mask that holds
them, with the goal's literals of fixed truth, the ground actions of a family, `min(count[g], keep_last)` for the rows
of an input and `max(min(count[g], keep_last) - max(a, b), 0)` for their pairs;
per retained item, the literals of a sign of the item's signed masks (at most the predicate's slots in the instance per
predicate relation) and one action per tagged binding (in its action family's relation); a tuple has as many arguments
as the relation has slots, its target included. For an event log with targets, a graph has at most `objects + 1 +
retained + Σ tuples of the log's relations` entities, those tuples at most `retained × (2 × Σ slots of the log's
predicates + 1)` (the literals of both signs and, with actions, the action of each retained event): sizing it from the
retained items alone overflows. `encoder.capacity_bounds(table, graphs, input_shapes={name: extent})` gives capacities
that no batch of `graphs` rows exceeds, from the most rows that a graph has in each input of rows (a definition with
such inputs needs them); they include `collections={name: ...}`, which `capacities=` of a call takes as well. Where a
few graphs have many rows and the others none, `input_totals={name: rows}` says how many rows all graphs have together,
and what is made of the rows is bounded by them instead of by `graphs` times the most rows of one graph. The
capacities of a call with `actions=True` also bound its expansion: an action needs the room of its node, or of its tuple
if it has none, and an action that the definition does not read that of an entity or of one argument. Relation-major
batches keep `G * R + 1` offsets, so the relations of a large catalog cost offsets in every graph even where they are
empty.

```python
bounds = defined.capacity_bounds(blocks, 2, input_shapes={"candidates": 4, "trace": 4})
bounded = defined.encode(rows, inputs={previous: rows[[0, 0]], trace: trace_arrays}, capacities=bounds)
assert bounded.sizes["args"] == defined_batch.relation_arg_offsets[-1] and not bounded.sizes["overflow"]
assert bounded.sizes["collections"] == {"step": 4} and bounds["collections"] == {"step": 6}

long = {"offsets": np.array([0, 5000, 5000], np.int32), "act": np.zeros(5000, np.int32),
        "aim": np.full(5000, aims_of[0], np.int32), "about": np.ones((5000, 1), np.int32)}  # 5000 rows, and none
most = noting.capacity_bounds(blocks, 2, input_shapes={"note": 5000}, input_totals={"note": 5000})
assert noting.encode(rows, actions=True, inputs={"note": long}, capacities=most).sizes["overflow"] == 0
assert most.relation_tuples["note"] == 5000
```

### Captured loops

The inputs of a definition are operands like the states, so a captured or compiled loop writes them in place and
replays. With torch on CUDA, encode once with the capacities on the capture stream (this prepares the shape), capture
the call, then write the next rows and inputs into the same tensors and replay: the batch's arrays are rewritten in
place.

```python needs-torch skip-if-no-cuda
import torch

gpu = torch.device("cuda", 0)
dev_rows = torch.from_numpy(rows.view(np.int64)).to(gpu)
dev_trace = {name: torch.from_numpy(array).to(gpu) for name, array in trace_arrays.items()}
dev_inputs = {previous: dev_rows[[0, 0]].clone(), trace: dev_trace}
capture_stream = torch.cuda.Stream(gpu)
capture_stream.wait_stream(torch.cuda.current_stream(gpu))
with torch.cuda.stream(capture_stream):
    defined.encode(dev_rows, inputs=dev_inputs, capacities=bounds)
capture_stream.synchronize()
replayed = torch.cuda.CUDAGraph()
with torch.cuda.graph(replayed, stream=capture_stream):
    captured_batch = defined.encode(dev_rows, inputs=dev_inputs, capacities=bounds)
dev_trace["count"].copy_(torch.tensor([3, 4], dtype=torch.int32))  # the next step's inputs, in place
replayed.replay()
torch.cuda.synchronize()
assert captured_batch.nodes("step").offsets.tolist() == [0, 3, 6]
```

In JAX the call is functional: `mymyr.encoding.jax.encode(encoder, rows, inputs=..., capacities=...)` takes the inputs
of a step as arrays inside `jit` or a `lax.scan` body (see [encoding inside JAX](#encoding-inside-jax)), and the
rollout environments of `mymyr.rl.jax` carry the arrays of their providers in their state.

```python needs-jax
import jax
import jax.numpy as jnp
import mymyr.encoding.jax as ej

halves = jnp.asarray(rows.view(np.uint32))
trace_counts = jnp.asarray([[1, 2], [2, 3], [3, 4]], jnp.int32)  # the trace counts of three steps


def encode_step(carry, count):
    step_inputs = {"previous": halves, "trace": {"count": count, "dt": trace_arrays["dt"]}}
    return carry, ej.encode(defined, halves, inputs=step_inputs, capacities=bounds).step_offsets


_, step_offsets = jax.jit(lambda counts: jax.lax.scan(encode_step, 0, counts))(trace_counts)
assert np.asarray(step_offsets).tolist() == [[0, 1, 3], [0, 2, 5], [0, 3, 6]]
```

### The history preset as declarations

`EncodingSpec.preset(**options)` is the catalog of keyword options as a definition: unchanged
(`definition.is_preset`) it binds to that preset's schema with its relation ids and fingerprint. Declarations extend
it into a new catalog: the preset's relations and the declared ones are assembled and sorted together, so a declared
relation may come before a preset relation and the preset's relation ids do not carry over. Resolve relations
against the bound schema, by handle or name (`encoder.relation_id(handle_or_name)`, `batch.relation(...)`), never by
the ids of the unchanged preset. The history of a preset (`history=True`, with `history_actions` and `history_order`)
is itself a definition: the rows `history` of the steps of a call's `history=` (keep_last `history_max_steps`, or
every step) with the columns `dt`, `observed` (signed masks) and, with actions, `taken` (bindings); the node set
`history` of its steps; the relations `[+]p[hist]` and
`[-]p[hist]` of every predicate and `name[hist]` of every action family, which `encoding.event_relations` declares;
and with `history_order` the relation `_hist_next_` over `pairs(0, 1)`. The device encoder executes these declarations
for the history of a preset whose batches hold the relation arrays only, with repeated statics and no numeric
relations; the host encoder, and the device for every other preset, encode the built-in history cells. Both give the
same bytes. The same recipe declares an event log of a definition's own, under names of its own. With `event="name"` the
literals and the actions of the log are the items of a node set of that name, whose node comes in front of each tuple
(`event_relations(...).nodes`), so that other relations and targets can name them:

```python
log = encoding.EncodingSpec()
events = log.input.rows("events", keep_last=2)
seen = events.signed_masks("seen")
moment = log.entities("moment", events, fields={"at": events.field("at")})
log_names = encoding.EventNames(literal=lambda p, sign: ("seen+" if sign > 0 else "seen-") + p.name,
                                action=lambda a: "did:" + a.qualified_name, group="event")
encoding.event_relations(log, moment, seen, None, names=log_names)
log_encoder = encoding.FlatRelationEncoder(blocks, spec=log)
observed = np.repeat(rows[:, None, :], 2, axis=1)  # [G, H, W]: each event observes its row's state
event_arrays = {"count": np.array([2, 1], np.int32), "at": np.zeros((2, 2), np.int32),
                "seen": {"pos": observed, "neg": np.zeros_like(observed)}}
log_batch = log_encoder.encode(rows, inputs={events: event_arrays})
plain_encoder = encoding.FlatRelationEncoder(blocks)
on_counts = plain_encoder.encode(rows).relation_counts[:, plain_encoder.relation_id("on")]
assert log_batch.relation("seen+on").counts().tolist() == (on_counts * [2, 1]).tolist()
```

A variant of the recipe that declares its relations itself takes their names from `names.literal(predicates, sign)`
and `names.action(actions)`, the name templates of a predicate family's literals of a sign and of an action family's
actions, also from `EventNames.history()`; `names.group` is the target group that `targets=True` gives the tuples of the
recipe.

## Encoding on the device

Pass CUDA rows to `encoder.encode` to run the encoder on their device and receive a `DeviceFlatBatch` of torch
tensors. This needs a CUDA build of mymyr and torch. The arrays have the host batch's names, dtypes, ordering and
values, for both layouts and index widths. Inputs must share one device. State words may be `uint64`/`int64`
`[N, W]` or `uint32`/`int32` halves `[N, 2 W]`; task ids are contiguous `int32` `[N]`.
DLPack and CUDA array interface inputs are imported in place. `framework` is `None` or `"torch"`; `pool` and `into`
are refused for device rows, and `threads` has no effect.

`literal_slots`, `literal_masks` and [`literal_keys`](#goals-a-policy-chooses) also accept CUDA torch tensors, with an
encoder as their source. They resolve
table domain predicate ids (`table.predicate_names`; `schema.relation_predicates` maps decoded relation ids to
predicates) and instance-local objects with the same semantics as the host helpers, under both `reachable` and
`dense` atom layouts. They allocate through torch on the current stream and perform no host synchronization.

| Argument or result | CUDA tensor |
| --- | --- |
| `predicates`, `objects` | contiguous int32 `[K]`, `[K, k]`, objects padded with -1 |
| `positive`, `rows`, optional `layers` | bool `[K]`, int32 `[K]`, int32 `[K]` |
| `task_ids` | int32 `[K]` for slots and keys, `[num_rows]` for masks; required for several instances |
| slots result | `(kinds, slots, status)`: uint8 `[K]`, int32 `[K]` (-1 without a slot), int64 scalar |
| keys result | `(keys, status)`: int32 `[K]` (-1 without a slot or for an invalid literal), int64 scalar |
| mask result | `GoalMasks` or `LayerMasks`, int64 words, bool `unsatisfiable`, int64 scalar `status` |

Mask shapes come from the host integer `num_rows`, the table's word counts, and an explicit host integer
`num_layers` when `layers` is supplied.
`word_dtype=torch.uint32` returns low/high halves of each word. CUDA masks require `fixed="decide"`: static and
unreachable literals that fail set `unsatisfiable`; those that hold contribute no bit. Invalid literals, task ids,
rows or layers are skipped and OR value 4 into `status`; reading that scalar is the caller's choice. Host masks
raise for invalid inputs and have `status=None`.

```python needs-torch skip-if-no-cuda
import torch
from mymyr import rl

predicate = task.atom(0)
predicates = torch.tensor([rl.as_table(task).predicate_names.index(predicate.predicate.name)],
                          dtype=torch.int32, device="cuda:0")
objects = torch.tensor([list(predicate.object_indices)], dtype=torch.int32, device="cuda:0")
encoder = encoding.FlatRelationEncoder(task)
kinds, slots, status = encoding.literal_slots(encoder, predicates, objects)
goals = encoding.literal_masks(encoder, predicates, objects,
                               torch.ones(1, dtype=torch.bool, device="cuda:0"),
                               torch.zeros(1, dtype=torch.int32, device="cuda:0"), num_rows=1)
```

Warm the helper on the capture stream before CUDA graph capture to upload and acquire its context. Keep the
encoder, input buffers and outputs alive through the last replay. Importing `mymyr.rl.torch` also registers
`torch.ops.mymyr.literal_slots` and `literal_masks`, with fake implementations for `torch.compile(fullgraph=True)`.
Their first argument is a registered encoder handle. The mask op returns six tensors: positive and negative fluent
masks, positive and negative derived masks (width zero without derived slots), `unsatisfiable`, and `status`.

A policy's choice of a goal stays on the device as well. `target_mask` and `goal_of_target` of a `DeviceFlatBatch` and
`goal_masks_of(source, keys, task_ids)` of CUDA keys (int64 words and an int64 `status`) have fixed shapes and wait for
nothing, so a step that encodes, chooses and encodes again for the chosen goal is one CUDA graph. `goal_masks_of` with
`task_ids` uploads the slot counts of the instances on its first call: make one before a capture, on any stream. Under
`torch.compile` the functions of a `DeviceFlatBatch` trace as they are, and those of a source are
`mymyr.rl.torch.goal_masks_of(handle, keys, task_ids=None, fluent_only=False)`, five tensors (the four masks, width
zero without derived slots or with `fluent_only`, and `status`; CPU tensors too), and
`mymyr.rl.torch.literal_keys(handle, predicates, objects, positive, level, task_ids)`.

```python needs-torch skip-if-no-cuda
import torch

high = encoding.FlatRelationEncoder(gripper_task, targets=("goal_unsatisfied",))
low = encoding.FlatRelationEncoder(gripper_task, targets=("action",))
high_sizes, low_sizes = (e.capacity_bounds(rl.as_table(gripper_task), len(gripper_states)) for e in (high, low))


def act_towards_a_goal(words, slots):
    """The encoding for the low-level policy of the open goal at place ``slots[g]`` of each graph."""
    choices = high.encode(words, capacities=high_sizes)
    goals = encoding.goal_masks_of(low, encoding.goal_of_target(choices, slots))
    return low.encode(words, goals=goals, actions=True, capacities=low_sizes), goals.status


words = torch.as_tensor(np.asarray(gripper_task.encode(gripper_states)).view(np.int64).copy(), device="cuda:0")
acting, status = act_towards_a_goal(words, torch.tensor([0, 3], device="cuda:0"))
assert not acting.sizes["overflow"] and status.item() == 0
```

```python needs-torch skip-if-no-cuda
import torch

encoder = encoding.FlatRelationEncoder(task)
rows = np.asarray(task.encode([task.initial_state, task.successor_states(task.initial_state)[0]]))
device_rows = torch.as_tensor(rows.view(np.int64).copy(), device="cuda:0")
batch = encoder.encode(device_rows)
assert batch.relation_args.is_cuda
assert np.array_equal(batch.as_dict("numpy")["relation_args"], encoder.encode(rows).relation_args)

capacities = dict(graphs=2, entities=256, args=2048)
fixed = encoder.encode(device_rows, capacities=capacities)
assert fixed.relation_args.shape == (2048,)
assert fixed.nbytes_by_array["relation_args"] == 2048 * 4
assert fixed.nbytes == sum(fixed.nbytes_by_array.values())  # metadata only, no device read
assert not fixed.sizes["overflow"]                       # explicitly reads device status
```

### What the device encodes

| Output or input | Torch device path | JAX FFI, CPU and CUDA |
|---|---|---|
| Relations, goals, derived atoms, subgoal layers, [nodes and targets](#nodes-and-targets) by part | Yes, also in device row streams and collation | Yes |
| The [previous states](#goals-newly-reached-and-undone) (`previous=`) | Yes: exact, capacity and captured calls, the ops, suites and collation | Yes |
| [Literals](#goals-a-policy-chooses) to slots, keys and masks, targets to goals (`literal_slots`, `literal_keys`, `literal_masks`, `target_mask`, `goal_of_target`, `goal_masks_of`) | Yes; masks with `fixed='decide'` | Yes; masks with `fixed='decide'` |
| History steps: literals, actions (`history_actions`), order (`history_order`) | Yes, also in device rows streams and collation | Yes |
| Graph/relation layouts, int32/int64 indices, omitted counts/entities | Yes | Yes; int64 needs `jax_enable_x64` |
| Numeric relations and values | Yes | Yes; `numeric_dtype='float64'` needs `jax_enable_x64` |
| Simple alone or beside relations | Yes, without actions; refused with numeric relations (`include_numeric=False` encodes it) | Yes; refused as on the device |
| Shared static blocks | Yes, including streams and collation | Yes |
| Supplied action labels, `actions=True`, `batch.action_rows` and action targets | Yes, relational output (none with [the Simple graph](#the-simple-graph)); the rows of an expansion also in device row streams | Yes, for the same tables |
| Horizons, rooted horizons, transitions | Yes, classical relational output | Yes, as the [definitions](#rows-that-refer-to-each-other) of their options over padded trees; predicate virtual nodes and `repeated_literals` other than `"every"` with subgoal levels refused |
| HGraph view | Relation-major batches, created outside capture | View a host or torch batch |
| Relation definitions (`spec=`), their inputs (`inputs=`) and relation / collection views | Yes: exact, capacity and captured calls, the op `mymyr::encode_flat_v2`, collation with their collections, and device row streams (`input_shapes=`) | Yes, through `mymyr_encode_flat_v2` |

[Action inputs](#actions), [subgoals](#subgoals), [history](#history) and [horizons](#horizons-on-the-device) use their
host forms with device arrays. Missing derived words are evaluated on the encoding stream when needed. Supply `derived=`
(and `previous_derived=` with `previous=`) for instances whose axioms exceed the device evaluator's limits; exact calls
otherwise raise, and capacity calls flag the affected rows as invalid. JAX checks the whole table when tracing a call
with rows and requires supplied words if any instance needs them. A schema exceeding a kernel's shared-memory budget is
refused before launch.

### Capacities, status and synchronization

An exact call counts its outputs, downloads the counts and waits before allocating and filling exact arrays. It
cannot run during CUDA graph capture. [Capacities](#capacities-and-buffer-reuse) allocate variable arrays at their
host-known bounds and keep counts and status on the device. After context setup, the capacity path has no
device-to-host wait. Ordinary calls use
`N` graph slots even if `capacities['graphs']` is larger. Live stream and suite batches reserve slots for every
possible input row and expose their current count as `device_graphs`.

`device_sizes` is `int64 [6]`: entities, tuples, args, targets, history and status; numeric batches append a seventh
word, the numeric value count. Shared statics add `device_static_sizes`, the three counts instances, tuples and args.
The status is a bitmask, with bits that may be combined:

| Value | Meaning | Host `sizes` key |
|---|---|---|
| 1 | An output or upstream action/ring capacity was exceeded | `capacity_overflow` |
| 2 | An index does not fit the chosen index dtype | `index_overflow` |
| 4 | Invalid task id, row/mask width or atom bit, history count, action label or horizon structure | `invalid_input` |

Any nonzero status makes `sizes['overflow']` true. Ordinary encodes zero every output array on failure; rings have
the separate tail contract below. A batch with an invalid row keeps the sizes of its valid rows in its size words (an
invalid row counts as an empty graph), with the bit 4 and the bits 1 and 2 of those sizes: the device encoder, the
torch ops and both JAX targets (CPU and CUDA) report it alike. Successful ordinary capacity calls
zero unused variable tails; shared static offset tails repeat the closing offset. Shape/type errors and graph counts
above the host-provided graph capacity raise before encoding. Status stays on the device until explicitly read.

| Access | Host wait |
|---|---|
| Array properties, `device_sizes`, `device_graphs`, `nbytes`, `nbytes_by_array` | None |
| `sizes`, `num_graphs` with a live device count | Reads device counters |
| `as_dict()` of a live batch | Reads counts and returns compact live arrays |
| `as_dict('numpy')`, `entity_names`, `describe`, `literal_text` | Copies requested data to the host |
| The [metadata helpers](#the-batch) but `object_entities`, the [action maps](#targets-actions-and-rows) but `action_entities`, `action_rows` of the batch, the [goals of targets](#goals-a-policy-chooses) but `literal_text` | None |
| `object_entities`, `action_entities` | Waits to size the result |
| Creating a device HGraph view | One metadata transfer; recreate it after rewriting the backing batch |

Under `mymyr.cuda.sync_debug_mode("error")` the accesses and calls that wait raise instead ([Host
waits](cuda.md#host-waits)).

### Streams and CUDA graphs

Torch encodes allocate and enqueue work on torch's current stream for the input device. Operations on that stream
are ordered. When another stream produced an input or consumes an output, establish a dependency with
`wait_stream` or an event, as with torch tensors. A device row ring and a prepared collator must be used on the
stream that constructed them. JAX FFI kernels use XLA's stream.

Warm a capacity call on the capture stream to upload the encoder's context before recording. Keep the encoder,
input arrays and their owners, and output tensors alive through completion of the final replay. Replay reads
the captured addresses: update inputs in place. Host exports, exact encoding and HGraph construction belong outside
capture. The capacity encoder allocates scratch through torch; the graph's private pool retains captured scratch.
Exact encodes reuse scratch per stream; `encoder.reserve_device(graphs, device=..., stream=...)` grows it in advance
and `encoder.release_device(...)` releases it. Reserve/release outside capture with no outstanding uses.

In a process where JAX also uses the GPU, capture with `capture_error_mode="thread_local"`. XLA synchronizes its own
streams from its own threads at times the program does not control; under torch's default mode, `"global"`, such a
call during any capture in the process fails, which invalidates the capture and leaves JAX's stream in an error state
for the rest of the process.

```python needs-torch skip-if-no-cuda
capture_stream = torch.cuda.Stream()
capture_stream.wait_stream(torch.cuda.current_stream())
with torch.cuda.stream(capture_stream):
    encoder.encode(device_rows, capacities=capacities)
capture_stream.synchronize()
graph = torch.cuda.CUDAGraph()
with torch.cuda.graph(graph, stream=capture_stream, capture_error_mode="thread_local"):
    captured = encoder.encode(device_rows, capacities=capacities)
    captured_bytes = captured.nbytes
with torch.cuda.stream(capture_stream):
    device_rows.copy_(device_rows.flip(0))
    graph.replay()
capture_stream.synchronize()
assert captured_bytes == captured.nbytes
assert not captured.sizes["overflow"]
```

Captured action expansion has its own [workspace ownership and fixed-shape requirements](rl.md#encoded-observations).

### The torch op

`torch.ops.mymyr.encode_flat` is the capacity encoder as a custom op. Import `mymyr.rl.torch` to register it and
`register(encoder)` to obtain its encoder handle. Its signature lists all 16 optional input tensors in order:

```text
torch.ops.mymyr.encode_flat(
    encoder, states, task_ids, derived, goal_pos, goal_neg, goal_derived_pos, goal_derived_neg,
    subgoal_pos, subgoal_neg, subgoal_derived_pos, subgoal_derived_neg,
    history_pos, history_neg, history_dt, history_count, history_derived_pos, history_derived_neg,
    graphs, entities, args, targets, history, numeric=0, static_instances=0, static_args=0, *,
    action_schema=None, action_binding=None, action_offsets=None, action_parent=None,
    node_offsets=None, edge_offsets=None, edge_src=None, edge_dst=None,
    edge_schema=None, edge_binding=None, action_succ=None, expand_actions=False,
    action_index=None, action_status=None, goal_constants=None, subgoal_constants=None,
    history_action_schema=None, history_action_binding=None, previous=None, previous_derived=None)
```

Absent input tensors are `None`. The capacities are `graphs, entities, args, targets, history`, with optional
`numeric`, `static_instances` and `static_args`; unused capacities are zero. Optional keyword tensors supply
`action_schema`, `action_binding`, `action_offsets`, `action_parent`, horizon node/edge columns or `action_succ`
for transitions. `action_index` gives each expansion row's canonical successor index (a no-op-dropping expansion's
`index`) and `action_status` the expansion's device status word, whose overflow and invalid-row bits the batch then
reports. `expand_actions=True` requests bounded observation actions and takes no explicit action/horizon
arrays. `goal_constants` and `subgoal_constants` are the constant literals of the goals and subgoal layers
(`GoalMasks.constants`, `LayerMasks.constants`: int32 `[N or 1, K, C]` on the rows' device), each with its masks.
`history_action_schema` int32 `[N, H]` and `history_action_binding` int32 `[N, H, B]` are the
[actions of the history steps](#actions-of-history-steps), the last two arrays of `history_masks`; with them the
history masks may be `None` (steps of actions alone). `previous` int64 `[N, W]` is the [previous
state](#goals-newly-reached-and-undone) of each row for an encoder that reads it, `previous_derived` its derived words.
Its fake implementation derives shapes from metadata, so
`torch.compile(fullgraph=True)` can trace it.

The result list is ordered by `DeviceFlatBatch.array_names`: output arrays, `static_sizes`, then `sizes`.
Absent arrays are empty tensors. Wrap it with `DeviceFlatBatch.from_arrays`. The handle registry owns the encoder
until `unregister(handle)`; keep the handle registered while compiled functions or CUDA graphs can call it.
A compiled function specializes the handle: calling it with another registered encoder traces a graph for that
encoder's schema.

```python needs-torch skip-if-no-cuda
import mymyr.rl.torch as rt

handle = rt.register(encoder)
outputs = torch.ops.mymyr.encode_flat(
    handle, device_rows, task_ids=None, derived=None, goal_pos=None, goal_neg=None,
    goal_derived_pos=None, goal_derived_neg=None, subgoal_pos=None, subgoal_neg=None,
    subgoal_derived_pos=None, subgoal_derived_neg=None, history_pos=None, history_neg=None,
    history_dt=None, history_count=None, history_derived_pos=None, history_derived_neg=None,
    graphs=2, entities=256, args=2048, targets=0, history=0)
op_batch = encoding.DeviceFlatBatch.from_arrays(encoder, outputs)
assert op_batch.nbytes == fixed.nbytes
assert not op_batch.sizes["overflow"]
rt.unregister(handle)
```

The expansion rows of an observation come from `torch.ops.mymyr.bounded_actions`, a label-only expansion of a
registered encoder's task into arrays of fixed shape, without a host wait and without the `cudagraph_unsafe` tag:

```text
torch.ops.mymyr.bounded_actions(encoder, states, task_ids, actions, successors=None, drop_noops=False,
                                witness_pruning=False)
    -> (labels, binding, offsets, succ_hash, noop, status, succ)
```

With `M` the rows that `actions` encoded actions can stand for (their number times the largest number of schemas that
share an action relation; the entity capacity bounds the actions with nodes), `labels` is int32 `[2, M]` (parent and
schema; `[3, M]` with the canonical index as its third row with `drop_noops`), `binding` int32 `[M, label_width]`,
`offsets` int32 `[N + 1]`, `succ_hash` int64 `[M]`, `noop` bool `[M]` and `status` int32 `[1]` (bit 0: more kept rows
than `M` or more successors before the drop than `successors`, which defaults to `M`; bit 1: an invalid row). Every
output is contiguous and zero past `offsets[N]`. Pass the rows to `encode_flat` as `action_parent`, `action_schema`,
`action_binding`, `action_offsets`, `action_index` and `action_status`. `succ` has the states that the actions lead to,
int64 `[M, W]`, if the encoder's [definition reads them](#the-states-after-the-actions) (its op takes them as the operand
`action_succ`), and no rows otherwise.

#### The call of a relation definition

An encoder with a [relation definition](#relation-definitions) (`spec=`) encodes inside torch through its own op,
which takes the operands of the encoder's call as one list, on CPU or CUDA tensors:

```text
torch.ops.mymyr.encode_flat_v2(encoder, operands, capacities, threads=1) -> list[Tensor]
```

`mymyr.rl.torch.encode_flat_v2` is its Python entry point: an eager call with plain tensors runs the implementation
directly and keeps torch's compiler modules unloaded (on a free-threaded interpreter, loading them through a call of the
registered op enables the GIL), while compiled functions, fake and meta tensors go through the registered op.

`operands` holds one tensor or `None` per operand of `encoder.signature["operands"]` (the states, task ids, derived
words, goal, subgoal and history masks and expansion rows, `previous` and `previous_derived` of an encoder that reads
the previous states, `goal_constants` and `subgoal_constants`, the constant literals of the
[goals](#nodes-and-targets) and of the subgoal layers, int32 `[G, K, C]` with a row per state, then the definition's
inputs by name: the state words of a `state_words` input, and of rows their `count`, the ring `head` (a list of objects
alone has none), `first` where columns refer to them, and the arrays of their
[columns](#rows-and-their-columns), those of several as `<column>.<part>`), then the live rows (int64 `[1]`, or `None`
for all rows). A live count is clamped to `[0, N]`: the call encodes the first `min(max(live, 0), N)` rows, so a
negative count encodes none and a count past the rows all of them. Every call that takes a live count reads it so, here
and in JAX, on the CPU and on CUDA, from the host or the device, and a batch's `device_graphs` is the clamped count.
Which operands are given selects the variant of the call, and a given operand may be empty. A required input is `None`
only in a call without rows, which is then a call of the variant that has it, with empty operands.
`encoding.call_signature(encoder, present)` lists a variant's operands and results with their dtypes and symbolic
extents (the version 2 call signature that the JAX target shares). Word operands are the int64 bit patterns of the u64
words, the others int32. `capacities` are entities, args, targets and history, then one per collection of the definition
in its order. The results are the arrays the schema stores in the order of the batch, each collection's offsets, entity
ids and fields, then `sizes` (int64: entities, tuples, args, targets, history, the status flags, then the entities of
each collection); `DeviceFlatBatch.from_call(encoder, outputs, entity_capacity=None, live=None)` wraps them in a batch
of their device.

On CUDA the first call of a shape prepares it (outside any capture), and every call runs the prepared encode on torch's
current stream with a scratch tensor of its own; on the CPU the op runs the host encoder (`threads` workers). Either
way the results equal the CPU executor's capacity form byte for byte: a batch past a capacity, past its index type or
with an invalid row is zero but for `sizes`, which then holds the sizes of its valid rows (an invalid row counts as an
empty graph) with the flag 4. The fake implementation derives the shapes from the signature, so
`torch.compile(fullgraph=True)` traces the op, and a CUDA graph captures it once its shape has been called. A launch
passes the addresses of the definition's input and collection arrays by value, at most 64 of them: the device encoder
refuses a definition with more.

```python needs-torch
import torch
import mymyr.rl.torch as rt

walk_task = mymyr.Task.from_text("tests/data/tasks/gripper__prob05.txt")
spec = encoding.EncodingSpec()
trace = spec.input.rows("trace", keep_last=2)
step = spec.entities("step", trace, fields={"dt": trace.field("dt")})
pair = trace.pairs(0, 1)
spec.relation("next_step", each=pair, slots=(step[pair.left], step[pair.right]))
spec_encoder = encoding.FlatRelationEncoder(walk_task, spec=spec)
words = np.asarray(walk_task.encode([walk_task.initial_state]))   # uint64 [1, W]
count, dt = np.array([3], np.int32), np.array([[7, 5, 2]], np.int32)

names = [operand["name"] for operand in spec_encoder.signature["operands"]]
operands = [None] * (len(names) + 1)                            # the logical operands, then the live rows
operands[names.index("states")] = torch.from_numpy(words.view(np.int64))
operands[names.index("trace.count")] = torch.from_numpy(count)
operands[names.index("trace.dt")] = torch.from_numpy(dt)
handle = rt.register(spec_encoder)
outputs = rt.encode_flat_v2(handle, operands, [64, 256, 0, 0, 8])  # entities, args, targets, history, step
call_batch = encoding.DeviceFlatBatch.from_call(spec_encoder, outputs)
host_batch = spec_encoder.encode(words, inputs={trace: {"count": count, "dt": dt}},
                                 capacities=dict(graphs=1, entities=64, args=256, collections={step: 8}))
assert call_batch.as_dict("numpy")["step_dt"].tolist() == host_batch.as_dict()["step_dt"].tolist()
assert call_batch.as_dict("numpy")["step_dt"][:2].tolist() == [5, 2]   # the two newest steps
rt.unregister(handle)
```

### Device row streams and collation

`encoder.device_stream(capacity, device=..., goals=False, derived=False, derived_goals=False, constant_literals=0,
history=0, history_literals=True, history_derived=False, input_shapes=None, subgoals=False, derived_subgoals=False,
actions=0)` makes a `DeviceFlatStream` ring on the current stream. Choose optional columns at construction; the appends
supply them. The ring copies rows, task ids and optional masks. With `subgoals=True` (a schema with `max_goal_level`)
each row holds that many [subgoal layers](#subgoals), over the derived slots too with `derived_subgoals=True`: an append
gives its rows' layers as `encode` takes them (`subgoals=`), or none. With `constant_literals=K` (it needs `goals` or
`subgoals`) each row holds up to `K` constant literals of its goal and up to `K` of its layers: an append gives them
with its masks (`goals.constants`, `subgoals.constants`, at most `K` per row), or none.

With `actions=M` (a schema with action relations) the ring holds up to `M` expansion rows of all its live rows
together, and every append gives the [expansion of its rows](#actions) as `encode` takes it (`actions=`, also with the
`index` of a `drop_noops` expansion). A flush encodes them as one expansion of the live rows. An append whose expansion
rows do not fit, or whose expansion exceeded its own capacity, overflows the ring; the rows of an expansion that reports
an invalid state are invalid rows of the flush.

With `history=H` (a schema with history) each row holds up to `H` [history steps](#history): an append gives them as
`encode` takes them, `[n, h, ...]` with `h` at most `H` (the steps past `h` are padding: no literals, `dt` 0, no
action), or none (its rows have no steps). The ring holds the steps' literal masks (`history_literals=False`: steps of
actions alone, which needs `history_actions`), their derived masks with `history_derived=True` and, with
`history_actions`, their actions; an append's masks are as wide as the table's words and its action bindings
`label_width` wide. The ring accepts shared statics and Simple output, but no horizons. Mutable streams are host-only.
The ring of an encoder that [compares the goals with a previous state](#goals-newly-reached-and-undone) also holds the
state before each row, and with `derived=True` its derived words: every append gives them (`previous=`,
`previous_derived=`).

With a custom schema (`spec=`) whose definition has inputs, `input_shapes` gives the most rows of a graph in each input
of rows (by handle or name, as for `capacity_bounds`), and an append gives the inputs of its rows as `encode`
takes them (`inputs=`), padded, as rings or ragged. The ring keeps each row's state words and its rows, oldest first
(those of a `RowRing` too, whose serial numbers `first` stay with them), so that a flush gives the batch of its live rows
with their inputs; an optional input that an append does not give is empty in its rows, and one with more rows than the
ring holds is an invalid row of the flush. A flush then also takes `capacities['collections']`. A definition that reads
[states of rows](#rows-that-refer-to-each-other) or [after the actions](#the-states-after-the-actions) has them in the
ring as well; with `derived=True` it holds their derived words, which every append then gives, and without it a flush
evaluates them.

```python needs-torch skip-if-no-cuda
ring = encoder.device_stream(16, device=0)
ring.append(device_rows)
stream_batch = ring.flush(capacities=dict(graphs=16, entities=512, args=4096))
assert stream_batch.device_graphs is not None
assert stream_batch.nbytes == sum(stream_batch.nbytes_by_array.values())
assert stream_batch.num_graphs == 2

# the actions of the rows, expanded on the device, go into the ring with them
target_encoder = encoding.FlatRelationEncoder(task, targets=("action",))
action_ring = target_encoder.device_stream(16, device=0, actions=512)
for part in (device_rows, device_rows[:1]):
    action_ring.append(part, actions=mymyr.rl.expand(task, part))
action_batch = action_ring.flush(capacities=dict(graphs=16, entities=1024, args=8192, targets=512))
direct = target_encoder.encode(torch.cat((device_rows, device_rows[:1])), actions=True)
targets = action_batch.sizes["targets"]
assert torch.equal(encoding.action_indices(action_batch)[:targets], encoding.action_indices(direct))
```

An append either copies every row or sets sticky `device_overflow` without changing the ring. `clear()` clears both
rows and overflow. Flush encodes the live rows, advances the ring and empties it; graph capacity must cover the ring.
`device_status` is int64 `[head, live_rows, overflow]`. `len(ring)` waits; `device_graphs` does not. Per-graph and
per-cell tails are zero, but **variable tails are unwritten**: read only the live sizes/offsets. A ring overflow
zeroes every per-graph output and reports capacity overflow. Construct the ring outside capture; append and capacity
flush can be recorded. Keep the ring, inputs and returned batches alive through the last replay's completion.

The history of an environment's rows is the caller's: arrays that a step updates in place, on the device and without a
host wait, so that a captured graph appends them to a ring with the rows. The recipe below keeps the last `H` actions
of every environment of a [`BatchedEnv`](rl.md) (its `step()` gives each row's action as `schema` int32 `[N]`, -1 for
none, and `binding` int32 `[N, label_width]`): a full row drops its oldest step, the `dt` of the older valid steps goes
down by one and the new step's is 0, padding steps keep `dt` 0 and no action, and a row whose episode ended starts
again with no steps.

```python needs-torch skip-if-no-cuda
def push_action(history, schema, binding, restart):
    _, _, dt, count, _, _, steps_schema, steps_binding = history
    steps = steps_schema.shape[1]
    full = count == steps
    for t in (dt, steps_schema, steps_binding):  # a full row drops its oldest step
        t.copy_(torch.where(full.view(-1, *[1] * (t.ndim - 1)), t.roll(-1, 1), t))
    at = torch.where(full, steps - 1, count).long()
    row = torch.arange(count.shape[0], device=count.device)
    older = torch.arange(steps, device=dt.device) < at[:, None]  # the valid steps before the new one
    dt.sub_(older.to(dt.dtype))
    dt.scatter_(1, at[:, None], 0)  # (dt[row, at] = 0 would copy the 0 from the host, a wait)
    steps_schema[row, at] = schema
    steps_binding[row, at] = binding[:, : steps_binding.shape[2]]
    count.copy_(torch.clamp(count + 1, max=steps))
    count.masked_fill_(restart, 0)
    dt.masked_fill_(restart[:, None], 0)
    steps_schema.masked_fill_(restart[:, None], -1)
    steps_binding.masked_fill_(restart[:, None, None], -1)

acting_table = rl.as_table(task)
acting_encoder = encoding.FlatRelationEncoder(task, history=True, history_actions=True, history_order=True)
envs, H = 4, 3
env = rt.BatchedEnv(acting_table, envs, device=0, seed=1)
steps = (None, None, torch.zeros((envs, H), dtype=torch.int32, device="cuda:0"),
         torch.zeros(envs, dtype=torch.int32, device="cuda:0"), None, None,
         torch.full((envs, H), -1, dtype=torch.int32, device="cuda:0"),
         torch.full((envs, H, acting_table.label_width), -1, dtype=torch.int32, device="cuda:0"))
acting_ring = acting_encoder.device_stream(envs, device=0, history=H, history_literals=False)
for _ in range(5):
    step = env.step()
    push_action(steps, step.schema, step.binding, step.terminated | step.truncated)
acting_ring.append(step.states[:, : acting_table.words].contiguous(), step.task_ids, history=steps)
acting_batch = acting_ring.flush(capacities=acting_encoder.capacity_bounds(acting_table, envs, actions=False, history=H))
assert not acting_batch.sizes["overflow"] and acting_batch.sizes["history"] == int(steps[3].sum())
env.close()
```

`encoding.collate(batches, capacities=...)` accepts CUDA batches, with subgoal layers and history steps too. Prepare
`encoding.DeviceCollator(batches)` outside capture for repeated collation, then call `collator.encode(capacities=...)`
on its construction stream. The collator fixes each input's graph count at preparation (reading a live count waits
then); replay uses those counts. Keep the collator, source tensors and outputs alive. Capacity collation has no
host wait and zeroes unused tails; exact collation downloads output sizes. Shared blocks are checked for consistent
instance contents. See [Collation](#collation) for schema/table checks.

### Several domains and resident datasets

`SuiteEncoder.encode(cuda_rows, global_task_ids)` groups rows stably on the device and returns a `SuiteBatch`: one
batch per domain, plus device `domain`, `index`, `rows` and global `task_ids` mappings. Each domain batch uses its
local instance ids. Exact multi-domain calls download the per-domain row counts once, omit empty domains and then
wait for each domain's exact encoding sizes. `previous=` holds the previous state of every row of the call, and each
domain's encoder takes those of its rows. A single-domain call knows its row count without a grouping transfer.

For asynchronous encoding, pass a capacity dict per domain, with **each** `graphs >= N`, the whole input batch size.
Every domain is returned, including empty ones. Each batch has `N` graph slots, a live `device_graphs` count and zero
unused tails; `rows[d]` is -1 past the live prefix. Invalid global ids are grouped with instance 0's domain and flag
that batch's `invalid_input`; host calls raise instead. Capacity calls and their mappings remain resident and can be
captured after warm-up. `actions=True` uses bounded device expansion, with `drop_noops` and `witness_pruning` as in
`encode`; supplied per-domain expansions require exact calls. Automatic actions require an asynchronous expansion
backend for every domain, on both exact and capacity calls. Their expansions contain labels, parents, offsets and status
with `succ=None`; successor states are not
allocated. The device live-row count bounds action expansion: staged padding contributes no successors or overflow.
Raw expansion status is preserved for the live rows. The most actions of a domain's batch bound its kept action rows
as in `encode`; the optional key `successors` bounds the successors before `drop_noops=True` drops the no-op rows
(default: the same rows). Host capacity calls with `actions=True` apply the same bounds, so a batch overflows
(`capacity_overflow`, all arrays zero) on the CPU exactly when it does on a device.
Suites take the encoders of states, Simple output included, and on the host the transition encoders; a device suite
refuses transitions (`ValueError`). A suite of horizon encoders raises `ValueError` on both, since the rows of a call
are states: encode a `HorizonView` of each domain's rows with that domain's encoder, `suite_encoder.encoders[d]`. A
suite of a relation definition (`SuiteEncoder(suite, spec=spec)`, the definition bound to every domain) takes its inputs
with the rows: `inputs={input handle or name: arrays}` over the rows of the call, each array's leading axis the rows (on
the host or on the device, like the states), and each domain's encoder reads its rows' share: exact calls the domain's
rows, capacity calls the live rows at the front (their inputs moved with them), whose collections take their capacities
from `capacities[d]["collections"]`.

[`StateRows` and `EncodingCollate`](datasets.md#training-data-encoded-on-load) use this path for resident datasets.
[`BatchedEnv`](rl.md#encoded-observations) returns the corresponding domain batches with `domain`/`index` mappings;
multi-domain torch observations support manual capture and `BatchedEnv.capture`, while `torch.compile` handles
one-domain observations.

## Encoding inside JAX

`mymyr.encoding.jax.encode(encoder, states, task_ids=None, *, derived=None, goals=None, subgoals=None, history=None,
actions=None, drop_noops=False, witness_pruning=False, capacities=None, threads=1, live=None, inputs=None,
previous=None, previous_derived=None)` is `encoder.encode` as the XLA FFI target `mymyr_encode_flat`, so a jitted
function, a `lax.scan` body or a `jax.vmap` can encode states. An encoder whose batch has the arrays of the [Simple
graph](#the-simple-graph) or of [shared statics](#shared-statics) is the target `mymyr_encode_flat_blocks`, which has
those results as well. On the CPU the target runs the host encoder, on CUDA the device kernels on XLA's stream; both return the arrays of the host encoder's capacity form bit for bit, so a function
gives the same batch wherever it runs. It needs a mymyr built with jaxlib's XLA FFI headers (as `mymyr.rl.jax`).

```python needs-jax
import jax
import jax.numpy as jnp
import mymyr.encoding.jax as ej

gripper = mymyr.Task.from_text("tests/data/tasks/gripper__prob05.txt")
gripper_encoder = encoding.FlatRelationEncoder(gripper)
words = np.asarray(gripper.encode([gripper.initial_state] + gripper.successor_states(gripper.initial_state)))
rows = jnp.asarray(words.view(np.uint32))                 # uint32 halves of the u64 words: [N, 2 W]

host = gripper_encoder.encode(words)
capacities = dict(graphs=len(words), entities=int(host.entity_offsets[-1]), args=2 * int(host.relation_arg_offsets[-1]))
jax_batch = jax.jit(lambda r: ej.encode(gripper_encoder, r, capacities=capacities))(rows)
assert isinstance(jax_batch, ej.JaxFlatBatch) and jax_batch.relation_args.shape == (capacities["args"],)
assert int(jax_batch.overflow) == 0                       # usable inside jit; jax_batch.sizes reads it on the host
assert np.array_equal(np.asarray(jax_batch.relation_args)[: jax_batch.sizes["args"]], host.relation_args)

# an encoder's open goal at a chosen place, as the only goal of a second encoder, in one compiled function
chooser = encoding.FlatRelationEncoder(gripper, targets=("goal_unsatisfied",))
sizes = chooser.capacity_bounds(rl.as_table(gripper), len(words))


@jax.jit
def towards(rows, slots):
    choices = ej.encode(chooser, rows, capacities=sizes)
    goals = encoding.goal_masks_of(gripper_encoder, encoding.goal_of_target(choices, slots))
    return ej.encode(gripper_encoder, rows, goals=goals, capacities=sizes), goals.status


acting, status = towards(rows, jnp.zeros(len(words), jnp.int32))
assert int(acting.overflow) == int(status) == 0

# two history steps per row: the row's own atoms, then none
history_encoder = encoding.FlatRelationEncoder(gripper, history=True)
steps = np.zeros((len(words), 2, words.shape[1]), np.uint64)
steps[:, 0] = words
history = (steps, np.zeros_like(steps), np.full((len(words), 2), 1, np.int32))
host = history_encoder.encode(words, history=history)
capacities = dict(graphs=len(words), entities=int(host.entity_offsets[-1]), args=int(host.relation_arg_offsets[-1]),
                  history=int(host.history_offsets[-1]))
jax_history = (jnp.asarray(steps.view(np.uint32)), jnp.zeros(steps.shape[:2] + (2 * steps.shape[2],), jnp.uint32),
               jnp.asarray(history[2]))
jax_batch = jax.jit(lambda r, h: ej.encode(history_encoder, r, history=h, capacities=capacities))(rows, jax_history)
assert jax_batch.sizes["history"] == 2 * len(words)
assert np.array_equal(np.asarray(jax_batch.history_dt), host.history_dt)

# the actions of the rows, and the rows of their expansion that the targets stand for
target_encoder = encoding.FlatRelationEncoder(gripper, targets=("action",))
host = target_encoder.encode(words, actions=True)
capacities = dict(graphs=len(words), entities=2 * int(host.entity_offsets[-1]),
                  args=2 * int(host.relation_arg_offsets[-1]), targets=2 * int(host.target_offsets[-1]))
jax_batch = jax.jit(lambda r: ej.encode(target_encoder, r, actions=True, capacities=capacities))(rows)
found = np.asarray(jax.jit(encoding.action_rows)(jax_batch))[: jax_batch.sizes["targets"]]
assert np.array_equal(found, encoding.action_rows(host))
assert np.array_equal(np.asarray(jax_batch.action_rows.schema)[found], host.action_rows.schema[found])
```

- **Rows.** JAX has no 64-bit types by default, so rows are the u64 words of each state as `uint32` halves, low half
  first (`[N, 2 W]`, or one row `[2 W]`), as `mymyr.rl.jax` takes them; `uint64` or `int64` words (`[N, W]`, with
  `jax_enable_x64` or as NumPy arrays) and `int32` halves are accepted too. `task_ids` is `int32` `[N]` (required for
  the rows of a table of several instances), `derived` the rows' derived words, and `goals` the masks `(goal_pos,
  goal_neg)` or all four, with `N` rows or one row for all, as in `encoder.encode`. `subgoals` (`(pos, neg)` or all four
  masks, `[N, L, 2 W]` halves or `[N, L, W]` words, or one row `[1, L, ...]` for all) and `history` (`(pos, neg, dt)`,
  `(pos, neg, dt, count)`, all six, or all eight with the [steps' actions](#actions-of-history-steps), masks `[N, H,
  ...]`, `dt` `int32` `[N, H]`, `count` `int32` `[N]`, `action_schema` `int32` `[N, H]` and `action_binding` `int32`
  `[N, H, B]`; the masks may be `None` beside actions) are the subgoal layers and history steps of `encoder.encode`, on
  both platforms. A wider integer `dt`, `count` or action is taken where int32 holds its values: a concrete value
  outside int32 raises `ValueError`, a traced one marks its row invalid, as does an invalid action.
  The constant literals of a `GoalMasks` or `LayerMasks` (`constants`, int32 `[N or 1, K, C]`) are two more operands,
  taken as `encoder.encode` takes them.
  With `live=`, subgoal layers and history steps are read only for the live prefix on both platforms; their unused
  per-graph entries and variable output tails are zero.
  A call runs where its arrays are, inside a jitted function and outside one, whatever JAX's default device is; that
  one takes a call without an array that is committed to a device.
- **Actions.** `actions=True` expands the rows and encodes their actions ([Expanding and encoding in one
  call](#expanding-and-encoding-in-one-call)), bounded with capacities as `encoder.encode` bounds it; the batch keeps the
  labels as `batch.action_rows`, a `mymyr.rl.ActionRows` of JAX arrays. `actions=` also takes the rows of an
  expansion that the caller made: `mymyr.rl.jax.expand_flat` in [canonical order](rl.md#jax-expansions) or an
  environment's `Observation.actions`, whose `status` the batch's flags report, or `(schema, binding, offsets)`. The
  [maps](#targets-actions-and-rows) take the batch inside `jit`. On a CUDA device the expansion waits for nothing where
  `mymyr.rl.jax.expand_unsupported(table, rows)` is empty; elsewhere the same call reads the number of successors back.
- **Capacities.** Shapes are static under `jax.jit`, so a traced call needs `capacities=dict(graphs=, entities=,
  args=, targets=, history=)` (`targets` only for a schema with targets, `history` only with history steps; `graphs` at
  least `N`): the per-graph arrays have `N` entries, the variable-size arrays (`history_entity` and `history_dt` among
  them) the capacities' sizes, zero past the batch. `batch.device_sizes` is `uint32` `[S,
  2]`, the `S` 64-bit words of `DeviceFlatBatch.sizes` (entities, tuples, args, targets, history and the overflow
  flags: 1 a capacity, 2 the index type, 4 an invalid row) as halves, low half first; `batch.overflow` is the flags as
  a `uint32` scalar for use inside the function, and `batch.sizes` reads them on the host (NumPy arrays over the
  stacked axes for a batch stacked by `lax.scan` or `jax.vmap`). A batch that does not fit, or has an invalid row, is
  all zero with its flag set; with an invalid row the size words hold the sizes of the valid rows, on the CPU as on
  CUDA. An eager call without capacities waits once for the batch's sizes (the first call for a
  number of rows also counts the batch; later ones reuse the capacities held for it, which only grow) and returns
  exact arrays (`ValueError` for an invalid row, `OverflowError` when `int32` indices do not suffice); a traced call
  without them raises `ValueError`.
- **Live rows.** With capacities, `live=` is an integer scalar, eager or traced, clamped to `[0, N]` as every live
  count is ([the call of a relation definition](#the-call-of-a-relation-definition)). Only its prefix is encoded,
  including subgoal layers and history; per-graph entries beyond it and variable output tails are zero.
  `device_graphs` retains the live scalar. Array properties and byte reports keep capacity shapes without a host
  read; `num_graphs` and compact `as_dict()` read the count.
- **Relation definitions.** An encoder with a [relation definition](#relation-definitions) (`spec=`) encodes through the
  target `mymyr_encode_flat_v2`, whose operands and results are those of the encoder's call (`encoding.call_signature`,
  the version 2 signature of the torch op `mymyr::encode_flat_v2`): the rows, task ids, derived words, goal and history
  masks as above, and the definition's inputs, `inputs={input handle or name: arrays}` in the forms of `encoder.encode`
  (state words and masks as halves `[N, 2 W]` or 64-bit words, the others int32, rows padded as `{"count": ...,
  column: ...}` oldest first or as a `RowRing`, which is a pytree like the other forms and so may be an argument of
  the jitted function). The capacities add `collections` (each collection's capacity by name or handle); the batch holds
  each collection's arrays (`batch.step_offsets`, ...) and its `device_sizes` a size word per collection after the six
  of the base arrays. The variant (which optional operands a call passes), the capacities and the encoder's handle are
  static attributes of the call, so every variant and shape compiles its own call, and a compiled call holds its encoder
  like the target above. Actions, live rows, `lax.scan`, `jax.vmap` and the invalid-row rule are as above. Where mymyr
  has the CUDA backend, a definition whose inputs and collections pass more than the 64 arrays of one launch is refused.
- **`JaxFlatBatch`** is a pytree with the arrays of `FlatBatch` under the same names, dtypes and shapes (an array the
  schema does not store raises `AttributeError`), `num_graphs`, `num_relations`, `schema`, `implicit_entities`,
  `nbytes`, `nbytes_by_array` and
  `as_dict(framework=None)` (`'jax'`, `'dlpack'` or `'numpy'`, with the scalars of `FlatBatch.as_dict`, the table's
  fingerprint included). It is returned from jitted functions and stacked by
  `lax.scan`; under `jax.vmap` every vmapped batch is encoded on its own with the same capacities (the target loops over
  the mapped axis), and every array gains the leading axis. `index_dtype='int64'` needs `jax_enable_x64`.
- **Literals and chosen goals.** `encoding.literal_slots`, `literal_masks`, `literal_keys`, `target_mask`,
  `goal_of_target` and `goal_masks_of` ([Goals a policy chooses](#goals-a-policy-chooses)) take JAX arrays and batches
  and give JAX arrays, under `jax.jit` too: uint32 halves for the masks, and a uint32 `status` that is 4 for invalid
  input. The lookup of literals is the FFI target `mymyr_literal_slots`, which takes any flat encoder, also one that the
  encode targets refuse. `literal_masks` needs an explicit `num_layers` with `layers` and makes masks with
  `fixed='decide'`; constant literals are made on the host.
- **What it encodes.** What [the device encodes](#what-the-device-encodes), on both platforms: the rows with their
  goals, subgoal layers, history steps and actions (without `actions=` the action relations have
  no tuples), and [horizons and transitions](#horizons-and-transitions-inside-jax). A call encodes the
  rows of one domain, so a `SuiteEncoder` raises `ValueError`: encode a domain's rows with
  `suite_encoder.encoders[d]`, or give the suite encoder to `mymyr.rl.jax.Env(observation=)`, which groups the rows. A
  schema or input the device refuses raises `ValueError` (`mymyr: encoding: ...`) when the function is traced. Where an
  instance of the table has axioms the device cannot evaluate, a call with rows but without `derived` raises
  `ValueError` when traced, whichever its rows (the torch path flags those rows in `invalid_input` instead). Otherwise
  the device evaluates missing derived words, as the CPU encoder does. In a mymyr built without the CUDA backend, only
  the CPU target exists, and no device refusal applies, except those of [the Simple graph](#the-simple-graph) with
  numeric relations or of a horizon or transition encoder: that target encodes actions with the Simple graph, as the CPU
  encoder does, and so does a JAX without a CUDA device.
- **Handles and lifetime.** The target finds its encoder through the handle registry of the FFI targets.
  `ej.register(encoder)` returns the encoder's handle (`encode` registers it on first use, and takes the handle in place
  of the encoder, so a function can hold the integer only). The registration lasts while the encoder lives: the
  registry does not keep the encoder alive, and collecting it (or `ej.unregister(encoder or handle)`) removes the
  handle, so encoders made in a loop are freed with their tables and device contexts. Every compiled function that
  calls the encoder holds the native encoder, so it keeps working after the encoder is collected or unregistered; the
  native encoder is freed when the last of these executables is (`jax.clear_caches()` and dropping the jitted
  functions). A function traced after that registers the encoder again, or fails if it holds only the handle (keep the
  encoder alive while such a function may be traced); one that is being traced or compiled while its encoder is
  unregistered fails with `no encoder is registered` (an executable looks its encoder up when it is created), so
  unregister an encoder only after the functions that use it are compiled. Destroying the last
  reference of an encoder on a CUDA device waits for the device; where the device cannot synchronize (CUDA refuses the
  wait while another thread captures a CUDA graph, which invalidates that capture) the encoder's device memory is kept
  rather than freed under work that may still read it.
- **On CUDA** the first call of a compiled function on a device uploads the encoder's context there (before XLA runs
  or traces the call); every call then enqueues the encoding kernels on XLA's stream (they zero what the batch leaves
  unused), with the device scratch as one more result of the call that XLA allocates, and nothing else: no allocation,
  synchronization or event. The target is registered command-buffer compatible, as the environment targets of
  `mymyr.rl.jax`, so XLA may trace it into its CUDA graphs (`--xla_gpu_enable_command_buffer` with `CUSTOM_CALL`).
- **On the CPU** `threads` sets the host encoder's worker threads (0: one per hardware thread); the arrays do not
  depend on it. A call holds the encoder's host scratch, so the CPU calls of one encoder run one at a time.

## Choosing an encoding

Choose the arrays your model consumes. [Omitting counts and implicit entity arrays](#layouts-and-omitted-arrays)
reduces the relational payload; [shared statics](#shared-statics) avoid repeating static tuples per state.
[HGraph](#the-hgraph-view) exposes typed relations, while the [Simple graph](#the-simple-graph) stores a homogeneous
graph with explicit node/edge labels. [Action targets](#actions) add selectable actions;
[horizons](#horizons-and-transitions) include successor context.
[The Weisfeiler-Leman hierarchy](wl.md) of an encoding says whether the states or actions of a set with different labels
differ in it at all, and how many layers, or which stronger kind of network, it takes to tell them apart.

The following measurements use an **NVIDIA L4 (GPU 0)** and batches of **1,024 and 8,192 states**, with int32 indices.
Rows use the **Childsnack domain, problem p16-easy**, except the numeric row, which uses
`tests/data/numeric_tasks/cs-counters.txt`. Each batch cyclically repeats eight distinct states from seeded walks
(`seed=0`); this repetition favors cache reuse compared with equally sized batches of distinct states.
Every row sets `goal_derivations=()` rather than using the default. Capacity outputs reserve 25% extra variable
entries. Byte columns are output payload per state at 1,024 rows; device capacity bytes include device counters.

Times are median CUDA-event nanoseconds per state over 3 rounds of 10 captured encodes, with prepared inputs.
They exclude expansion, HGraph metadata construction, allocation and host dispatch. At 1,024 states, a fixed cost
of roughly 40 µs per call dominates the light forms; dividing it by the row count makes per-state time fall sharply
with larger batches. These are batch latency divided by the number of states, not a per-state throughput slope.
The GPU is shared, so times are indicative.

| Form | CPU exact B/state | Device exact B/state | Device capacity B/state | Encode ns/state, 1,024 | Encode ns/state, 8,192 |
|---|---:|---:|---:|---:|---:|
| Relations | 1520.5 | 1520.5 | 1690.7 | 42.3 | 15.3 |
| Relations with omitted arrays | 1011.5 | 1011.5 | 1135.4 | 41.2 | 12.9 |
| Shared statics | 1117.1 | 1117.1 | 1186.4 | 91.7 | 16.8 |
| HGraph backing | 1520.5 | 1520.5 | 1690.7 | 48.0 | 16.4 |
| Simple graph | 3785.5 | 3785.5 | 4771.9 | 57.3 | 34.5 |
| Relations and Simple graph | 5109.0 | 5109.0 | 6219.3 | 58.5 | 36.9 |
| Action targets | 6542.3 | 6542.3 | 7966.9 | 451.9 | 200.7 |
| Full horizon | 41624.3 | 41624.3 | 51945.4 | 11533.4 | 3328.1 |
| Delta horizon | 12958.3 | 12958.3 | 16064.9 | 14753.5 | 3484.7 |
| Numeric relations (four counters) | 240.0 | 240.0 | 261.1 | 36.9 | 5.6 |

The options for each row follow; all other encoder options use their defaults, including graph-major layout except
for HGraph. Numeric values are float32. Horizons have depth one.

| Form | Encoder and options, in addition to `goal_derivations=()` |
|---|---|
| Relations | `FlatRelationEncoder` |
| Relations with omitted arrays | `FlatRelationEncoder(emit_counts=False, entity_arrays='auto', include_actions=False)` |
| Shared statics | `FlatRelationEncoder(statics='shared')` |
| HGraph backing | `FlatRelationEncoder(layout='relation')`; time covers encoding its backing arrays |
| Simple graph | `SimpleEncoder` |
| Relations and Simple graph | `FlatRelationEncoder(outputs=('relations', 'simple'))` |
| Action targets | `FlatRelationEncoder(targets=('action',))`, with a prepared expansion as `actions=` |
| Full horizon | `FlatHorizonEncoder(horizon_mode='full')`, with a prepared `horizon(..., depth=1)` |
| Delta horizon | `FlatHorizonEncoder(horizon_mode='delta')`, with a prepared `horizon(..., depth=1)` |
| Numeric relations (four counters) | `FlatRelationEncoder` over the counter fixture |

The [byte benchmark](../bench/python/bench_encoding_bytes.py) reports every encoding GPU benchmark task, CPU
capacity bytes, per-array JSON breakdowns and unsupported forms. Run it with
`--tasks blocks-p01e --rows 1024 8192` for a vendored task, or `--data` pointing to the IPC directory for the full task
set; `--numeric` adds the counter fixture. Size grows with facts, objects, action fanout and horizon nodes, so use
`nbytes` on representative batches before choosing capacities.

## Names, pickling and persistence

A batch stores no names. `encoder.entity_names(batch, graph)` returns the names of the entities of graph `graph` in
entity order, and `encoder.describe(batch, graph)` a `mymyr.encoding.GraphDescription`: `entities` lists `(role, name)`
for each entity, `relations` maps every relation with tuples to its tuples as tuples of entity names, in catalog order
and in the order of the encoding, and `str(description)` prints it. Both work on a batch of either layout, with or
without the omitted entity arrays, on a batch of the capacity form and on a device batch (copied to the host), in
the layout of the batch; the batch must come from this encoder's schema and table (the names are those of the table's
objects) and hold the relation arrays. A graph out of range raises `IndexError`; a batch of another schema or table, a
Simple-only batch or one that overflowed its capacities `ValueError`.

```python
named = encoding.FlatRelationEncoder(task, targets=("goal",))
description = named.describe(named.encode([task.initial_state]), 0)
print(description)
assert description.entities[0] == ("object", task.objects[0])
assert ("goal_unsatisfied", "[+](at o2 o1)[g]") in description.entities
```

The name of an entity follows its role:

| Entity | Name |
|---|---|
| object | its name in the task (`task.objects[entity_ref]`) |
| auxiliary | `auxiliary` |
| goal | `[+](on c b)[g]` or `[-](clear a)[g]`: the sign, then the predicate and objects of the literal, whatever its part; a nullary literal is `[+](handempty)[g]` |
| subgoal | `[+](on c b)[sg]`: like a goal, with the level of its relation (`[sg]`, `[ssg]`, `[sssg]`) |
| action | `(unstack a b)`: the action schema, then the objects of its action tuple |
| history step | `history:-2#0`: the `dt` of the step and its index among the graph's encoded steps (`history_entity`), counted from 0 |
| history target | `history:-2#0:[+](on c b)`: the step, then the sign, predicate and objects of the history tuple; of a step's action `history:-2#0:(stack c b)`, the action as its action relation holds it |
| state | `target:k`: the graph-local node index of a horizon's node |
| predicate virtual node | `predicate:on` |

The names are a function of the batch and the task: they do not depend on the layout, the process or the hash seed.
[`literal_text`](#goals-a-policy-chooses) writes the literal of a goal's key as `Task.literal` reads it
(`(not (clear a))` for `[-](clear a)[g]`), which needs no batch.

**Pickling.** A `FlatRelationEncoder` (or any other flat encoder: `SimpleEncoder`, the horizon, rooted horizon and
transition encoders) pickles as its class, its table (or task), its options and the fingerprint of its schema, so an
encoder can go to worker processes with `multiprocessing` or `torch.multiprocessing`. Loading rebuilds the encoder
from the table and the options and compares the schema fingerprint with the pickled one: an encoder that would encode
otherwise (one that a different mymyr version builds with another schema, say) raises `ValueError` instead of
producing batches that differ from the sender's. The loaded encoder's output equals the original's bit for bit.
Batches and streams are not picklable: encode in the worker, or send the arrays.

**Persistence.** A schema is stored as a record of its version, options, fingerprint and catalog
(`encoding.schema_to_dict`, `encoding.schema_from_dict(record, table)`, which checks it over a table of the domain),
and a batch as its arrays and scalars (`batch.as_dict()`, read back and checked by
`encoding.FlatBatch.from_arrays(schema, arrays, *, sizes=None, framework=None)`; the size words `sizes` of a batch of
a relation definition are its account of its sizes, status and collection entities, and a `sizes` dictionary given
beside them must agree with them, also for a batch that overflowed);
[Encoders, schemas and batches](datasets.md#encoders-schemas-and-batches) shows all three forms.

## C++

`mymyr/encoding/encoder.hpp`, linked with `mymyr::encoding`: `FlatEncoder::create(table_or_task, options)` returns the
encoder, and `encode(EncodeInput{states, task_ids, derived, derived_stride, goal_pos, goal_neg, goal_stride,
goal_words, ..., actions, subgoals, history})` returns the batch as an `rl::ArrayBundle` with the arrays and scalars
above. `mymyr/encoding/validate.hpp` checks a batch against the contract. `encode(in, pool, scratch)` takes a
`ThreadPool` (the batch is encoded by up to `ceil(graphs / k_graphs_per_member)` of its members, on the calling thread
alone for a small batch, byte-identically for any pool) and a reusable `EncodeScratch`. `EncodeInput::previous` are the
[previous states](#goals-newly-reached-and-undone) for a schema that `reads_previous()`, an `rl::StateBatchView` as
wide as `states`, with `previous_derived` and `previous_derived_stride`; `cuda::DeviceEncodeInput` has the pointers and
strides. `count(in, pool, scratch)`
returns the `FlatSizes` of a batch (entities, tuples, args, targets, history); `fill(in, sizes, buffers, pool,
scratch)` then writes it into caller-provided `FlatBuffers` (the count of the same encoder's `count` just before it on
the scratch: the count of another encoder, and another call on the scratch in between, an `encode`, `encode_into` or
`encode_capacity` of any input included, `fill` refuses), and `encode_into(in, capacities, buffers, pool, scratch)`
does both within `BatchShape{graphs, entities, args, targets, history, numeric}`, reporting `overflow` in the sizes
when a capacity is too small. `encode_capacity(in, capacities, pool, scratch, sizes)` returns a bundle whose variable
arrays have the capacity sizes, zero after the batch; `validate` accepts such a bundle. The host encoder runs on the CPU.
`mymyr/encoding/schema.hpp` is the catalog (`EncodingSchema`), `mymyr/encoding/options.hpp` the options
(`FlatOptions`). `HistoryInput` (`mymyr/encoding/layers.hpp`) carries the actions of the history steps with
`FlatOptions::history_actions` (`action_schema`, `action_binding`, `action_width`), and
`EncodingSchema::schema_history_relations()` gives the history relation of each action schema (-1 for none).

Literals resolve through the context: `detail::resolve_literal(context.view(), instance, predicate, objects, width)`
(`mymyr/encoding/detail/literals.hpp`, host and device code) gives the `LiteralKind` and slot of an atom given as a
table domain predicate id and instance-local objects, by binary search in the context's literal section (every domain
predicate's slot ranges and static rows, whatever the options leave out). `mymyr/encoding/literals.hpp` has the host
loops: `resolve_literals` over arrays of literals and `literal_masks`, the goal or layer masks of rows of literals
(`LiteralMasks` with `unsatisfiable`), with `FixedLiterals::Decide`, `Raise` or `Encode` for the literals of fixed
truth; `Encode` and `LiteralPlacement::instance_constants` fill `LiteralMasks::constants`, the rows that
`EncodeInput::goal_constants` and `subgoal_constants` take as a `ConstantInput` (`mymyr/encoding/layers.hpp`).
`mymyr/encoding/literal_key.hpp` has the key of a goal node: `literal_key(slot, level, derived, negative)` and
`parse_literal_key`; `literal_text(context, instance, key)` writes the literal a key names, and `explain(context)`
(`mymyr/encoding/explain.hpp`) the plans of the relations and nodes.
`cuda::DeviceEncoder::worst_case(graphs, history_steps, constant_literals)` and `bytes_needed` bound a batch whose
rows carry up to `constant_literals` constant literals each (of the goal and the layers together).

With `FlatOptions::statics = Statics::Shared` (`schema.shared_statics()`) the calls take the capacity
`StaticShape{instances, args}` and report `ExtraSizes::statics` (`StaticSizes{instances, tuples, args}`) after the
batch's: `count(in, pool, scratch, &extra)`, `encode_capacity(..., sizes, &static_shape, &extra)`, `encode_into(...,
scratch, &static_shape, &extra)` and the stream `flush` overloads. `FlatBuffers` has the five static arrays
(`static_task_ids`, `static_offsets`, `static_arg_offsets`, `static_args`, `static_relations`), null iff the statics
are repeated. `require_repeated_statics(options, family)` is the refusal for an encoding family whose graphs need the
static tuples among their own tuples.

The numeric lane is a cell kind of the same passes: a numeric cell has one tuple per numeric slot `[a, b)` of an
instance, written like the tuples of a static cell, and its values come from the numeric words of the row
(`RowInput::numeric`, `numeric_slot_value`, `fill_numeric_cell` in `mymyr/encoding/detail/lanes.hpp`). `GraphOut`
holds the destination of the values (`numeric_f32` or `numeric_f64`, `numeric_block`) and `SimpleOut::node_value` that
of the node values; `FillCursor::numeric_at` is the index of the next value. `FlatBuffers::numeric_values` and
`node_value` are the arrays, `BatchShape::numeric` the capacity, and `ExtraSizes::numeric` the true count: `count`,
`encode_capacity`, `encode_into` and the stream `flush` overloads take an `ExtraSizes*` last (the `FlatSizes` of a
batch do not carry it, so that the device ABI keeps its six words).

`FlatOptions::outputs` (`Output::Relations`, `Output::Simple`) and `FlatOptions::constant_labels` select the
[Simple graph](#the-simple-graph); `FlatBuffers` has its arrays (`node_offsets`, `node_label`, `edge_offsets`,
`edge_index` with the row distance `edge_stride`, `edge_label`) and `EncodingSchema` its vocabulary
(`simple_label_names()`, `simple_edge_label_names()`, `simple_max_arity()`, `simple_constants()`). The graph is written
in the count, scan and fill passes of the relation arrays, after the tuples of each graph, by `MYMYR_HD` functions over
plain views in `mymyr/encoding/detail/lanes.hpp` (`simple_fill_graph` and its parts): they read the tuples' arguments
the fill has just written, so a Simple-only encoding fills a scratch copy of the relation arrays, not the batch.
`validate` checks the Simple arrays against the contract and, when both outputs are stored, against the relation
arrays.

`mymyr/encoding/horizon_graphs.hpp` builds horizons: `build_horizon_graphs(table, roots, task_ids,
HorizonBuild{depth, max_nodes, truncate, merge}[, pool, scratch])` (and an overload over a `SuccessorGraph`, the
transitions of a state space) returns `HorizonGraphs`, the arrays of a view with `input()` the `HorizonInput`;
`transition_graphs(table, parents, task_ids, expansion)` makes the depth-one graphs of an existing expansion. The
kinship of `_sibling_` and `_cousin_` is built per graph from the canonical parent edges by `MYMYR_HD` functions over
scratch words (`mymyr/encoding/detail/horizon.hpp`: `horizon_kin_words`, `horizon_kin_prepare`,
`horizon_kin_fill_far`).

`mymyr/encoding/hgraph.hpp` has the [HGraph view](#the-hgraph-view): `HGraphView::of(batch, schema)` (a relation-major
`rl::ArrayBundle` and the `EncodingSchema` it was encoded for; `std::invalid_argument` for what the view refuses)
holds the batch alive and answers in constant time per type: `num_nodes(type)`, `symbol_ptr()`, `relation_ptr(relation,
out)`, `edge_type(i)` and `find_edge_type(relation, slot)`, `edge_index_1(i)` (an `IndexRow`: a pointer, a size and a
stride into the batch's `relation_args`, with `wide()` for int64) and `edge_index_0(i, out)`, which writes the arange.
The node types are the relations in relation order and then `symbol_type()`.

`mymyr/encoding/wl.hpp` has the [Weisfeiler-Leman hierarchy](wl.md#c) of a batch.

`mymyr/encoding/stream.hpp` has the streams: `FlatStream(encoder)` with `append(EncodeInput)`, `size()`, `clear()`
and `flush(pool)` (or `flush(pool, capacities, sizes)`), and `FlatMutableStream(encoder)` with `append(indices,
input)`, `update(indices, input)`, `remove(indices)`, `contains(index)`, `indices()` and the same `flush`. They throw
`std::invalid_argument` for invalid rows or indices and `std::out_of_range` for an index that is not held; their
methods take a mutex, and a flush encodes with the calling thread's `EncodeScratch`, which it keeps between calls.
Host `encoding::collate` is declared in `mymyr/encoding/collate.hpp` and takes a span of shared array bundles.

`mymyr/cuda/encoding.hpp`, linked with `mymyr::cuda`, has the [device encoder](#encoding-on-the-device):
`cuda::DeviceEncoder(context, encoder)` uploads the encoder's context, `reserve` and `acquire` give an
`EncodingWorkspace` per stream, and `encode(workspace, in, out)` encodes device rows within the capacities of `out`
(no allocation, no synchronization, capturable in a CUDA graph). `count(workspace, in, out)` followed by
`fill(workspace, in, out)` is the same encoding in two steps for a caller that sizes its outputs by the batch: the
count writes the `FlatSizes` of the rows to device memory, the caller waits for them and allocates, and the fill writes
the arrays.

The host and device capacity forms use `encoding::BatchShape`. `DeviceOutput::capacities.graphs` bounds all
per-graph and per-cell destinations; `encode`, `count` and `fill` reject a larger input before enqueuing work.
For runtimes that own their scratch, `DeviceEncoder::scratch_bytes(shape)` reports the required byte count. Acquire
the context with `device.context().acquire(stream)` outside capture, then call
`encode(acquisition, scratch, bytes, shape, in, out)` (or the corresponding `count` and `fill` forms). The scratch
address is aligned to 256 bytes. Keep the acquisition and buffers alive through the last captured replay, and use
separate scratch for concurrent calls. A workspace owns the same scratch and delegates to the same implementation.
The scratch layout and workspace storage are private.

`scratch_bytes(acquisition, shape)` sizes scratch for that acquired generation. Its bounds, launch classes and derived
word requirements remain attached to the acquisition across refreshes. A split count/fill uses the same acquisition,
scratch address and shape in both calls; a refresh between them preserves that layout.

`DeviceEncoder::scratch_bytes(encoder, shape)` also sizes caller scratch before constructing a device encoder.
Derived evaluation storage is included in every scratch size query, with table-width derived rows and the largest
instance view, unless the query passes `cuda::DerivedWords::Supplied`: that size holds the encodes that pass their
derived words, and an encode that would evaluate them in such scratch is refused before any launch. The Python
device encoder sizes its scratch that way when `derived=` is given. Split count/fill reuses the derived rows produced
by count. Acquired generations retain their axiom tables and scratch requirements across refreshes.

An encoder with relation definitions (`EncodingSchema::custom()`) takes the definition's inputs in
`DeviceEncodeInput::inputs` (`num_inputs` `encoding::InputArrays` over device arrays, with the layouts of the host
`EncodeInput::inputs`) and its collections in `DeviceOutput::arrays.collections`, their capacities in
`collection_capacities`; `sizes` then receives the 6 + collections size words. A count, object, ring head or state word
outside its bounds makes its row invalid (`k_overflow_input`), checked on the stream before any address is computed from
it. `DeviceEncoder::prepare(PreparedShape{graphs, operands, capacities, collections})` settles the checks, the scratch
layout and the launches of one shape on the current context generation, and
`PreparedEncode::encode(acquisition, stream, scratch, bytes, operands, results)` takes the device addresses of the
arrays of `encoding::logical_signature(schema)` in its order. Each launch passes the inputs' and collections' addresses
by value (at most `DeviceEncoder::address_limit()`; the device encoder refuses a definition with more), so a call reads
nothing back to the host, allocates nothing and may be captured. With action relations, presets and definitions alike,
the signature's operands include the expansion rows of a device expansion (`DeviceActionInput`): `action_offsets`
`[G+1]`, `action_schema` `[X]` and `action_binding` `[X, Bx]` together, and optionally `action_parent` and
`action_index` `[X]` and the expansion's int32 status word `action_status` `[1]`, whose capacity and invalid-row bits
the batch reports. Without them the graphs have no action entities; their row capacity X is part of the prepared shape,
and the offsets delimit each graph's rows within it. With shared statics the results include the static block arrays,
whose capacities are `PreparedShape::statics`, and before `sizes` their three size words `static_sizes` (instances,
tuples, args). `prepare` refuses horizons: their graphs are not operands of a signature.

Automatic device launches choose a width class from each instance's own word count, cell count and argument bound.
A graph-major row uses a thread up to 8 words, 128 cells and 128 arguments; relation-major uses the same word and cell
limits and up to 1,024 arguments. Wider work uses a warp. Count starts with four lanes and tries eight or 32 if its
shared memory does not fit. The shared-memory budget includes static kernel storage. Class launches share scans in
batch order, so a launch permutation changes the workers assigned to graphs and preserves every output position.

`bench/python/bench_encoding_gpu.py --mixed-widths --device-bench PATH` also measures small rows in a table containing
both small and wide instances. The C++ driver accepts `--secondary-problem PATH` for that table and reports the
captured thread and warp fill launches.

The device row streams and collation are `cuda::DeviceRowStream(context, encoder, capacity, stream, goals, derived,
derived_goals, constant_literals, history, input_extents, subgoals, action_rows)` with `append`, `flush(DeviceOutput)`,
`clear`, and `status()`, its history steps a `cuda::RingHistory{steps, literals, derived}`, its subgoal layers a
`cuda::RingSubgoals{layers, derived, constant_literals}`, `action_rows` the expansion rows of all live rows together
(`DeviceEncodeInput::actions` of an append) and, for a definition with inputs,
`input_extents` the most rows of a graph in each input of rows (0 for state words): an append gives
the rows' inputs in `DeviceEncodeInput::inputs`, and the ring keeps them with their rows, oldest first; and
`cuda::DeviceCollator(context, batch_views, stream)` with caller scratch sized by `scratch_bytes()`. The batch views
come from `cuda::collation_batch(encoder, arrays, sizes, graphs)`, which refuses an encoder that the device does not
encode. `DeviceOutput::graphs` optionally receives a live graph count.
`DeviceEncodeInput::graphs_device` and the `live` of `PreparedEncode::encode` are device int64 counts, clamped to
`[0, graphs]` like every live count ([the call of a relation definition](#the-call-of-a-relation-definition)).
The native Python encoder handle's `graph_count` pointer is both input and output: it reads an int64 device scalar
and writes the clamped count back into the same scalar.

For CUDA capacity encoding with shared statics, `DeviceOutput::static_capacities` bounds the instance blocks and their
arguments, and `static_sizes` points to a device `StaticSizes`. The overflow flag includes these capacities. The free
`cuda::output_layout` takes a `StaticShape`; `DeviceEncoder::output_layout` reserves blocks for the entire table.
`cuda::collation_batch` accepts the source static sizes and capacities alongside its ordinary batch sizes.
