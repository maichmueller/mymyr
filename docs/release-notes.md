# Release notes

What a release adds, and what changes for code and stored data that worked with an earlier one. The other pages describe
the library as it is.

## 0.6.0

### What is new

- [Probabilistic effects](parsing-and-tasks.md#probabilistic-effects) (PPDDL's `probabilistic`) are read. The task
  knows the outcomes of its actions and their probabilities; `task.determinized()` is the all-outcomes determinization,
  which everything that plans takes. Everything that plans or enumerates refuses the probabilistic task itself.
- [Environments of probabilistic tasks](rl.md#probabilistic-tasks): `CpuEnvPool` and the torch, TorchRL, JAX and
  Gymnasium environments step them, drawing the outcome of each action and reporting it as `drawn`. The torch and JAX
  environments do so on the CPU and on CUDA, with the same arrays.
- Policies over the actions of [probabilistic tasks](rl.md#probabilistic-tasks): `obs_actions`,
  `encode(actions=True)` and the encoders list a state's actions, without the states that chance decides;
  `rl.evaluate` (NumPy, torch and JAX, also in parts) samples every pair's outcomes in a stream of its own and reports
  them as `Evaluation.drawn`; `RandomWalks` draw the outcomes. An example, `examples/rl_probabilistic.py`.
- [Expected values over outcomes](rl.md#expected-values-over-outcomes): `rl.outcomes` gives each row of an expansion of
  a determinized task its action and its probability, and `rl.outcome_mean` the expected value of each action, for NumPy,
  torch and JAX arrays, on the CPU and on CUDA, captured, compiled and jitted.
  [`datasets.action_values`](datasets.md#values-over-outcomes) gives the exact values of all states and actions of a
  state space by policy iteration, also where goals are rare.
- [`rl.TreeSearch`](search.md#tree-searches-with-a-network): Monte Carlo tree searches (Gumbel MuZero) from many states
  at once on the host, with a policy and values of a function of yours. It returns the action to take, the improved
  policy over the ragged action set of each state, and the path to a goal that the tree holds.
  [`mymyr.rl.torch.TreeSearch`](search.md#tree-searches-with-torch) runs them on torch tensors on the CPU and on CUDA,
  also as one CUDA graph, with the same results byte for byte. Its result arrays have a fixed number of rows
  (`result_rows`), and `truncated` marks the searches that did not fit them.
  [`mymyr.rl.jax.TreeSearch`](search.md#tree-searches-with-jax) runs them on JAX arrays, under `jax.jit`, in `lax.scan`
  and in `jax.shard_map`, with the same results byte for byte; the documentation says
  [how it differs from the mctx adapter](search.md#treesearch-or-mctx).
- [`rl.segment_improve`](rl.md#improved-policies): the improved policy of Gumbel MuZero over the ragged action sets of a
  batch, for NumPy, torch and JAX arrays, on the CPU and on CUDA, captured, compiled and jitted. With the successors of
  an expansion and a value of each it is a one-step search that needs no tree. The documentation of the
  [mctx adapter](rl.md#the-mctx-adapter) now says what its padding and its cycles do to a search.
- [`rl.segment_unique`](rl.md#equivalent-actions) finds the entries of ragged arrays that repeat a key, in every
  framework. With the Weisfeiler-Leman colours of an encoding as keys, a policy or a search takes one of several
  equivalent actions.
- [`Task.from_problem`](parsing-and-tasks.md#problems-from-values) builds a task from objects, initial atoms, numeric
  values and a goal given as Python values, and `task.variant` gives the same task with another goal, initial state or
  set of objects. In C++ this is `frontend::ProblemSpec` and `Domain::instantiate`.
- [A bank of starts](rl.md#a-bank-of-starts): `CpuEnvPool`, the torch environments and the JAX environments, on the
  CPU and on CUDA, made with `starts=B` and `goals=True` begin their episodes from `B` problems (a state, a goal and a
  length) that `set_starts` replaces while they run, eager, captured and compiled. In JAX the bank is a
  [pytree](rl.md#a-bank-in-jax) that `make_starts` makes and that the calls take as `starts=`. In C++ a bank is also an
  argument: `rl::EnvBatch::bank` names one of the caller's, which `write_starts` fills.
- [Random walks](rl.md#random-walks) as generated problems: `rl.RandomWalks`, `mymyr.rl.torch.RandomWalks` and
  `mymyr.rl.jax.RandomWalks` walk from the instances' initial states, on the CPU and on CUDA (eager, one CUDA graph, or
  under `jit`), and give the `Starts` that a bank takes, with the same results bit for bit. `rl.predicate_atoms`
  restricts their goals to the atoms of named predicates.
- [Several GPUs](rl.md#several-gpus) with one process each: a guide to training one global batch with torch, and what it
  needs. `RandomWalks` takes `first_row=` and `total_rows=`, so that the walkers of several processes walk one batch.
  `evaluate(..., part=(r, R))` runs one part of an evaluation on every backend, and `rl.Evaluation.merge` joins the
  results; `Evaluation.without_table()` gives a part that is small to send, and `merge(parts, table=table)` takes it.
  `env.env_ids` on the torch environments, `CpuEnvPool` and the gym `VectorEnv` gives the ids of the random streams, for
  `segment_sample` and hindsight goals; `rl.her_relabel` takes them.
- On a machine with several GPUs, CUDA graph captures, their replays and the questions whether a graph is being captured
  refer to the device of the environments, encoders and searches, not to torch's current device.
- The [CUDA wheels](cuda.md#installing-a-cuda-wheel) are for CPython 3.14 and 3.15, standard and free-threaded, and run
  on GPUs of compute capability 8.x, 9.x, 10.x and 12.x, the A100 and Blackwell GPUs included. A wheel holds the device
  code once and is smaller than those of 0.5.1. A context on a GPU without matching code is refused with an error that
  names the device and the build's GPU code.
- The device code of a CUDA build is the shared library [`libmymyr_cuda_kernels.so`](cpp-package.md), which the Python
  extension and `mymyr::cuda` link. A C++ program that uses `mymyr::cuda` needs it at run time. A build takes a prebuilt
  one with [`MYMYR_CUDA_KERNELS_DIR`](cuda.md#building), and `MYMYR_CUDA_LINEINFO=OFF` leaves out its line information.
- [`cuda.liw`](cuda.md) runs LIW(2) (`max_width=2`) and tasks with numeric fluents, also over a `TaskSuite`, with the
  results of `search.liw`, and `cuda.rollouts(..., landmarks=...)` takes `max_width=2`.
- [`search.liw`](search.md) runs tasks with numeric fluents, as IW does: novelty counts atoms only.
- [`cuda.astar`](cuda.md#device-searches) takes `weight=` (weighted A*) and `cost_bound=`, and the CUDA backend has
  the [anytime search](cuda.md#device-searches) (`cuda.anytime_astar`) and
  [enforced hill-climbing](cuda.md#device-searches) (`cuda.ehc`) of `mymyr.search`. The four device searches take
  `cancel=`, a `search.CancelToken`.
- [`rl.BatchSearch`](search.md#searches-in-a-batch): many beam, greedy best-first and weighted A* searches at once,
  with one call of your function per step for the values of all of them (heuristic values of states, action values or a
  policy), over the instances of a table or suite, with NumPy arrays on the host.
  [`mymyr.rl.torch.BatchSearch`](search.md#searches-of-a-batch-with-torch) runs them with torch tensors on the CPU or on
  CUDA, with equal results; on a GPU a step waits for nothing and `capture` runs steps as one CUDA graph.
  [`mymyr.rl.jax.BatchSearch`](search.md#searches-of-a-batch-with-jax) runs them as functions of a state with JAX
  arrays, in `lax.while_loop` and `lax.scan` and inside `jax.jit`. A policy
  [masks actions](search.md#searches-in-a-batch) with a log-probability of `-inf`: no plan contains a masked action.
- [`rl.IwLookahead`](search.md#lookaheads-with-iw1): IW(1) from many states at once, with the trees of
  `search.iw(max_width=1)`, node for node, the paths to chosen nodes and the trees as the input of a horizon encoder.
  `mymyr.rl.torch.IwLookahead` and `mymyr.rl.jax.IwLookahead` give the same trees on the CPU and on CUDA, so that
  [a lookahead, its encoding, a network and the steps along the chosen paths](rl.md#lookahead-with-iw1) run as one CUDA
  graph or one `lax.scan`.
- [`encode(actions=)`](encoding.md#actions) of host rows takes action labels with the successor states beside
  them (`succ`), for a definition that reads the states after the actions.
- [`rl.RowHeuristic.perfect(table, spaces)`](heuristics.md#goal-distances-of-state-spaces): the goal distance of every
  row's state in the state space of its instance, over host or device state spaces, for NumPy, torch and JAX on the CPU
  and on CUDA.
- [`rl.RowHeuristic(table, "lmcut")`](heuristics.md#batches-of-rows): LM-cut of state rows of many instances, with the
  values of `search.Heuristic`, on every backend. [`cuda.astar` and `cuda.gbfs`](cuda.md) take `heuristic="lmcut"` as
  well.
- [`mymyr.rl.evaluate`](rl.md#evaluating-a-policy), with `mymyr.rl.torch.evaluate` and `mymyr.rl.jax.evaluate`: a
  policy on every instance of a table or suite, each pair (instance, episode) exactly once, with outcomes, costs,
  validated plans, coverage and the IPC satisficing score. During training,
  [`mymyr.rl.jax.Evaluator`](rl.md#evaluating-during-training-in-jax) compiles once and takes the parameters with each
  call.
- [`step_path`](rl.md#stepping-along-a-path) of `BatchedEnv`, `CpuEnvPool` and the JAX `Env`: the steps along a path of
  actions per environment, which a lookahead chose, up to the end of its episode, with the discounted reward, the steps
  made and the episode's record.
- [`rl.expand(..., costs=True)`](rl.md#costs-of-expanded-actions) gives the cost of every action beside its successor,
  and `rl.action_costs` those of actions at hand, the environments' step costs, on every backend.
- [`actions="label"`](rl.md#stepping-by-label) of `CpuEnvPool` and the JAX `Env`, as of the torch `BatchedEnv`: steps by
  schema and objects, checked and applied without an expansion, with `step_path`, rollouts and `evaluate`; the C++
  `CpuEnvPool` takes `rl::Labels`. [`mymyr.rl.jax`](rl.md#action-masks-and-label-steps-in-jax) has the action masks
  `applicable_schemas`, `applicable_objects` and `is_applicable` under `jit`, `vmap` and `scan`, on the CPU and on CUDA.
- [`rl.match_first` and `rl.her_relabel_lifted`](rl.md#lifted-matching-and-relabelling-in-jax) take JAX arrays, under
  `jit`, `vmap` and `scan`, on the CPU and on CUDA, with the results of the NumPy and torch calls.
- [`mymyr.encoding.jax.encode`](encoding.md#encoding-inside-jax) encodes the [Simple graph](encoding.md#the-simple-graph),
  alone and beside the relations, and [shared statics](encoding.md#shared-statics), with the arrays of the host and torch
  batches, so the observations of the JAX `Env` and `BatchSearch` and `encoding.wl` take them too. Actions are not
  encoded with the Simple graph on a device, in JAX as with torch.
- Expansion of numeric tables on CUDA without a wait: [`rl.expand_into` with `status=`](rl.md#derived-words),
  `mymyr.rl.jax.expand` and `expand_flat`, the searches of a batch and the lookaheads in torch and JAX, `capture`
  included, and the observations of expansion actions with `obs_capacities`. A table of several numeric instances,
  mixed widths included, expands in one batch. As over a classical table such a call returns no `total` and reports an
  invalid row in the status instead of raising; a successor value that is not an int32 (i32 storage) sets status bits 1
  and 2 (value 6), which the searches and lookaheads report as an `OverflowError` from `check()`. CPU-fallback schemas,
  axioms with numeric comparisons, numeric rows of more than 64 words, numeric instances of more than 512 objects and
  tables with an instance that has numeric conditions or effects and no numeric value still wait.
- CUDA environments over numeric tables step without a wait (the torch `BatchedEnv`, the JAX `Env` and
  `cuda::DeviceEnv`, of one or several instances): costs that depend on the state, goals with numeric conditions,
  truncation, autoresets, visited tables, `step_path`, snapshots and observations included, and `capture` runs their
  steps as one CUDA graph. A successor value that is not an int32 (i32 storage) is then reported by `check_errors()`,
  which `evaluate` and the JAX `Evaluator` call before they return.
  The JAX `Env` of a numeric table takes JAX's default device, as that of a classical one, where it took the CPU.
- The action masks `applicable_schemas`, `applicable_objects` and `is_applicable` run on CUDA over numeric tables, with
  the numeric preconditions and the applicability rules of numeric effects of the host, without a wait in torch and JAX.
  A successor value that is not an int32 sets status bit 128.
- Label steps (`actions="label"`) of the torch `BatchedEnv` and the JAX `Env` run on CUDA over numeric tables, with the
  results of the CPU environments, without a wait and in CUDA graphs.
- [Several GPUs in JAX](rl.md#several-gpus-in-jax): `mymyr.rl.jax` runs inside `jax.jit(jax.shard_map(...))` with
  JAX's default partitioner and type check (environments, banks of starts, random walks, encoders and `encoding.wl`,
  the row functions, `BatchSearch` and `IwLookahead`), with the results of one device, and across the processes of
  `jax.distributed`. `EpisodeStats.sum(axis_name)` adds the statistics of devices, and `reset(first_env=)` takes a
  scalar array, so that each device's rows get env ids of their own.

- PPDDL files are read as published: a domain with [probabilistic effects](parsing-and-tasks.md#probabilistic-effects)
  and its problems no longer need the requirements they use, and the domain no longer needs `:parameters` on every
  action, its sections in the order of the grammar, `total-cost` declared, or its last parenthesis (a problem needs its
  last parenthesis). What is read and what is refused is listed there. Errors name the lines of the file as written.
  The task lists the requirements the reading declared
  (it equals the task of the file with them declared, so goal templates see `:equality`), and the file of such a
  domain may hold the problem behind the domain.

### What is fixed

- A conjunction with two disjunctions, such as `(and (or (a) (b)) (or (c) (e)))`, lost one of them: actions applied,
  effects fired, derived atoms held and goals were reached where they must not. Preconditions, effect conditions,
  rule bodies and quantified goal parts were affected, also through negations and universal quantifiers. Stored
  plans, heuristic values and state spaces of such domains are to be computed again.
- A conditional numeric effect, such as an increase of `total-cost`, was added once per disjunct or witness of its
  condition that held; it is added once.
- `write_pddl` raised "they are no split action" for an action whose precondition has a disjunct with a variable of its
  own, such as `(or (= k u) (exists (?v - s) ...))`, when the copies of the action listed the literals of an effect in
  another order. A task read with `Task.from_text` and `collapse_unused_parameters=False` raised it too, because the
  text did not say which parameters such a disjunct added; the text of an action split like that now does.
- `write_pddl` wrote PDDL that mymyr refuses for a probabilistic action with a numeric effect on a fluent other than
  the total cost ("only total-cost may differ between outcomes"): such an effect is written around the choice, as the
  action declared it. Outcomes that differ in one cannot be written in PDDL, and `write_pddl` says so.
- `write_pddl` wrote a domain that does not read back for an action with unused parameters collapsed and a variable
  of a disjunct of its precondition; the text format now writes the number of own parameters of every action that has
  others.
- A `:derived` rule whose head has another number of arguments than the predicate's declaration crashed the process;
  it raises a `PddlError` with the line. So does a variable in the rule's body that nothing declares, which was read as
  "some object".
- `mymyr.Task(...)` took time with the fifth power of the side of a grid for domains with tens of thousands of
  schemas that name constants (the 24 x 24 room of the IPC-2006 set took 27 s); the relaxed reachability now tries an
  atom only on the rules that can match it (0.04 s, and 0.17 s at 44 x 44). Tasks are the same.
- PDDL with a goal atom or a constant in an action of a wrong type raised `vector::_M_range_check`; the
  `PddlError` now names the object, the predicate and the line.
- The JAX `Env` reads successor indices in int8 and int16 JAX arrays as the indices they hold, and `step_path` path
  lengths in them; steps flagged such indices `invalid`.
- On CUDA, a suite of numeric and propositional domains with two or more instances of a propositional one gave wrong
  successors for that domain's rows, in `rl.expand` and in the environments, without an error. Results computed with
  such a suite are to be computed again.
- `rl.jax.expand` and `expand_flat` take task ids in unsigned NumPy arrays, which raised an `OverflowError`.
- A `BatchSearch` whose observations of shared statics do not fit `static_instances` or `static_args` names the capacity
  and the size it needs, on every backend.
- On CUDA, expansions and environments of numeric tasks with more than 512 objects raised `cudaErrorInvalidValue`; such
  instances run on the host.
- On CUDA, `max_seconds` of `cuda.astar` and `cuda.gbfs` on numeric tasks holds from the call, the preparation of the
  search included, as on the other tasks and on the CPU.
- `jax.shard_map` over `mymyr.rl.jax` raised a type error or crashed XLA's compiler. It runs under `jax.jit`; without
  `jax.jit` around it, the calls that XLA cannot compile there raise a `ValueError`.
- The JAX `Env`, the encoders and their scratch sizes pick devices of this process (JAX's default device without
  `device=`), where in a process of `jax.distributed` they could name a device of another one.
- The CUDA targets of JAX set their call's device before every CUDA call, and the initialize stage makes a device's
  environment, so that no first call on a second GPU makes it inside a command buffer.
- Torch tensors on a GPU other than torch's current device raised a `BufferError`; the calls take them on any GPU.
- Torch environments on a GPU other than torch's current device gave wrong inputs without an error where a step
  updates them: `PreviousObservation`, which the encoders that compare the goals with the previous state use, and
  `TransitionRecorder`. These calls ran on the current device. Observations stored from such environments are to be
  computed again. Environments, expansions and observations of a suite, state spaces with action costs,
  `cuda.rollouts`, `cuda.to_memory` and the calls of `DeviceTask` raised an error there. All of them run on the device
  of their objects.
- `BatchedEnv`, `RandomWalks` and `EpisodeStats` of `mymyr.rl.torch` made under `torch.inference_mode()` run outside of
  it as well.
- `landmarks=` of a wrong type in `cuda.liw` and `cuda.rollouts` raises a `TypeError` that names what it takes
  (`std::bad_cast` before), and `IwTrees.paths` takes a node past the range of int32 as one outside the tree.
- The torch `BatchedEnv` reports task ids in 64-bit device tensors that int32 cannot hold as ids outside the table; it
  reset such rows into the instance of the low 32 bits.

### Before you upgrade

- **Task texts of domains with disjunctions** (`Task.to_text`) that an earlier version wrote can lack a disjunction
  that it [lost](#what-is-fixed) when it read the PDDL: they load without an error and stay wrong. Write them again
  from the PDDL. Pickled tasks and saved datasets of such domains raise a "content fingerprint mismatch"; those of other
  domains load as before.
- **Stored results** to compute again: plans, heuristic values and state spaces of such domains, successors on CUDA over
  suites that mix numeric and propositional domains, and observations with previous states or recorded transitions of
  torch environments on a GPU other than torch's current device.
- **Invalid PDDL** that was read before is refused: a variable in the body of a `:derived` rule that nothing declares.
- **The JAX `Env` of a numeric table** is on JAX's default device, as that of a classical table. Pass `device=` to
  keep it on the CPU.
- **C++ programs** that use `mymyr::cuda` need `libmymyr_cuda_kernels.so` at run time.

## 0.5.1

### What is fixed

- After the `OverflowError` of a numeric value that is not an int32 (i32 storage), expansions of other states of the
  same task could raise it as well, return wrong values or lose successors.
- On CUDA, numeric tasks lost an action whose effects on one function pass through an undefined value (infinity divided
  by or subtracted from infinity, or times zero): a modification needs a value in the state before the action only, as on
  the CPU.

## 0.5.0

### What is new

**Training on the GPU**

- [`BatchedEnv.rollout` and `capture`](rl.md#rollouts-with-a-policy) take a policy that reads the encoded observations
  and stack what it returns; a captured rollout runs the forward passes, steps and encodings of all its steps as one
  CUDA graph. `mymyr.rl.jax.Env.rollout` is the same loop as a `lax.scan`.
- [Policy helpers](rl.md#policy-helpers-over-action-sets) over the ragged action sets of a batch: softmax, entropy,
  sampling, top-k, padding and `gae`, for NumPy, torch and JAX, without a wait for the device.
- [Episode records](rl.md#episode-records) in every step, [action costs](rl.md#action-costs) (`costs=True`), a step
  limit per instance and [statistics per instance](rl.md#statistics-per-instance).
- [`snapshot`, `restore` and `state_dict`](rl.md#saving-restoring-and-branching) of environments, to save a run or to
  branch from a state, and [instance weights](rl.md#instance-sampling-and-curricula) that change while they run.
- [`mymyr.cuda.sync_debug_mode`](cuda.md#host-waits) warns of host waits or refuses them, and `sync_count` counts them.

**Encodings**

- [Goals split](encoding.md#goals) into satisfied and unsatisfied ones by default, and into newly and still satisfied
  or unsatisfied ones by [the state before](encoding.md#goals-newly-reached-and-undone).
- [`nodes=` and `targets=`](encoding.md#nodes-and-targets) choose which items have an entity of their own beside the
  objects: goals, subgoals, actions and history items, in any combination. Goals and subgoals can be nodes of
  [horizons](encoding.md#goal-nodes-of-a-horizon), too.
- [Relation definitions](encoding.md#relation-definitions) with nodes over facts, goals, actions and rows, any number of
  them in one relation, [rows that refer to each other](encoding.md#rows-that-refer-to-each-other),
  [trees](encoding.md#trees) and [the states after the actions](encoding.md#the-states-after-the-actions).
- [`encode(actions=True)`](encoding.md#expanding-and-encoding-in-one-call) expands and encodes in one call, and
  [functions between targets, actions and rows](encoding.md#targets-actions-and-rows) translate what a policy chose, up
  to [a chosen goal as the goal of another encoder](encoding.md#goals-a-policy-chooses).
- [`mymyr.encoding.wl`](wl.md): the Weisfeiler-Leman hierarchy of any encoding, folklore and oblivious, at the levels 1
  to 3, on the CPU, on CUDA and in JAX. It says which states, actions or facts a network can tell apart, and after how
  many layers.

**JAX, numeric tasks and heuristics**

- [Expansions](rl.md#jax-expansions), observations with actions, and [horizon and transition
  encoders](encoding.md#horizons-and-transitions-inside-jax) inside `jax.jit`.
- Numeric tasks in the [JAX encoder](#numeric-tasks-in-jax) and [their action
  rows](#action-rows-of-numeric-tables-on-cuda-and-in-jax) on CUDA and in JAX. Numeric A* and GBFS on CUDA expand
  several states per device step, with the plans and counts that they had.
- [`rl.RowHeuristic`](heuristics.md#batches-of-rows) values the rows of many instances at once with `max`, `add`, `ff`,
  `set_additive`, `h2`, `goal_count` or `blind`, on the CPU, on CUDA and in JAX.
- The [functions of state rows](conventions.md#rows-of-states) (goal tests, goal counts, numeric values, initial states)
  run where their arrays are, in every framework.

### Before you upgrade

- **Trained models**: the default relations of the encoders are others, and old weights load without an error. Name the
  old default or [store the schema beside the weights](#the-encoders-split-the-goal).
- **Capacities** that were measured with the old default have to be [measured again](#sizes).
- **Searches with `ff` or `set_additive`** can find [other plans and expand other numbers of states](#heuristics).
- **Removed names**: [`mymyr.cuda.Heuristic`](#heuristics), [`rl.goal_test` and
  `rl.goal_count`](#goals-and-values-of-state-rows), `target_sources=` ([nodes and targets](#nodes-and-targets)), the
  input and item classes of [relation definitions](#relation-definitions), and [fields of the
  environments](#names-and-fields-of-the-environments).
- **Stored tasks and encoders**: what 0.4.2 wrote loads as before, but 0.4.2 reads neither [the task
  texts](#the-text-format) nor the pickled encoders of this release.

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
| the classes `ObjectRows` and `SequenceInput`, `SequenceField` | `Rows`, `Field` |
| `ItemFacts`, `SignedMasks` | `Facts`, `LiteralSource` |
| `ItemBindings`, `TaggedBindings` | `BindingItems`, `Bindings` |
| `Pairs`, `PositionRef` | `Ends`, `RowRef` |
| `Collection`, `CollectionView` | `NodeSet`, `NodeSetView` |
| `EntityRef`, `spec.entities(..., ref=)` | gone: a node refers to the item that it is made for |

### The text format

`task.to_text()` writes the constants of the domain as a [section of their own](parsing-and-tasks.md#the-text-format),
so a task that is saved and loaded again keeps them. mymyr 0.4.2 refuses such a text ("unexpected section K"): write
`task.formalism.to_text(constants=False)` for it. It reads the pickled tasks, tables and states of this release, but not
the pickled encoders. A text without the section loads as before; it does not say which objects are constants, so
`constant_labels=True` refuses its task.

`constant_labels=True` also refuses a table whose instances have different constants, where the labels of 0.4.2 were
those of the first instance, and a relation definition, whose batches never had these labels.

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
- With `obs_actions=True` and `witness_pruning=True` the observed actions are the ones that `step` takes. They were the
  full expansion, so that an index could name another action. `obs_actions=True` refuses `canonical_order=False`.
- `mymyr.rl.jax` on the CPU computes with denormal numbers as the host does. XLA's threads take them for zero, where a
  numeric condition or effect could have another value and a state other successors.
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
- `rl.goal_masks` and the `goal_masks()` of a task, a table and a suite raise `ValueError` for every goal that masks
  over the fluent atoms do not decide: also for numeric constraints, a statically false part and a positive literal over
  an atom that no reachable state has, not for derived literals alone. Environments with `goals=True` refuse those goals
  in the same way. `rl.is_goal` decides every goal, and `encoding.goal_masks` makes the goal inputs of encoders.
- Task id -1 is a padding row for the functions of rows, also in host memory: it does not raise there.
- State rows and goal masks that repeat one row in memory (`np.broadcast_to`, `torch.expand`) are read as what they show
  in host memory. On a device calls such as `rl.expand` raise `TypeError` for them: pass a contiguous copy.

### Heuristics

- `max`, `add`, `ff`, `set_additive`, `h2`, `lmcut` and `lmcount` are infinite for a goal that is statically false, and
  `heuristic="perfect"` ends with `UNSOLVABLE` there in place of an error.
- `ff` and `set_additive` choose among the operators that reach a proposition at its final cost by the lowest level and
  then the smallest operator id, as the CUDA heuristics did, in place of the order of the search queue. Values, relaxed
  plans, preferred operators and the plans and node counts of searches that use them can differ from before where a tie
  decides: in random relaxed tasks 8 to 10 % of the unit-cost values and 1 to 2 % of the others. `max`, `add`, `h2` and
  `lmcut` keep their values. The lifted evaluation of states outside the grounding keeps its own order.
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
