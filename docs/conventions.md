# API conventions

Every module (`mymyr.search`, `mymyr.datasets`, `mymyr.rl`, `mymyr.encoding`, `mymyr.cuda`) and the CLI use the same
option names, defaults and result shape. A function documents only where it departs from these rules.

## Options

| Option | Meaning | Default |
| --- | --- | --- |
| `threads=` | worker threads; `0` is one per hardware thread | `1` |
| `seed=` | the seed of one run's random choices | `0` |
| `seeds=` | a sequence of seeds, one run per seed | required |
| `max_states=` | states a search stores, the start state included | `None` (no limit) |
| `max_expanded=` | states a search expands | `None` |
| `max_expanded_local=` | states each pass of a search made of passes expands | `None` |
| `max_depth=` | the length of the paths a search explores, in actions | `None` |
| `max_seconds=` | wall time of the whole call, in seconds | `None` |
| `max_bytes=` | bytes a search holds at once, as its `stats.memory_bytes` counts them | `None` |
| `max_<noun>=` | any other limit (`max_width=`, `max_next_layer_states=`, `max_steps=`, ...) | `None` or a stated value |
| `width=` | the novelty width of one pass (`iw_pass`, `astar_iw`, `abstracted_iw`, tuple graphs) | per function |
| `max_width=` | the largest novelty width of an IW ladder (`iw`, `siw`, rollouts) | per function |
| `beam_width=` | how many states a beam keeps (a layer beam, `search.beam`) | per function |
| `start=` | the state a search, a replay or a space starts from | the initial state |
| `cancel=` | a `search.CancelToken`, checked inside expansions | none |
| `observer=` | a `search.Observer` receiving the search's events | none |

The thread count never changes a result unless the function says so (the relaxed survivors-only beam does). Seeds are
integers in `[0, 2**64)`. `max_states` and `max_expanded` end a search with `OUT_OF_STATES`, `max_seconds` with
`OUT_OF_TIME`, `max_bytes` with `OUT_OF_MEMORY`; `max_depth` leaves deeper states unexpanded, so a search that runs
out of shallower ones ends with `EXHAUSTED`. `max_states`, `max_expanded` and `max_seconds` bound the whole search: a
search made of passes (the ladders of `iw`, `liw` and each rollout of `find_rollouts_parallel`, the subproblems of
`siw`, the iterations of `anytime_astar`, the fallback of `ehc`) hands each pass what the earlier passes left, and
ends with `OUT_OF_STATES` when nothing is left. Those with several passes of their own (`iw`, `siw`, `liw`,
`find_rollouts_parallel`, `anytime_astar`) also take `max_expanded_local=`, the expansions of each pass alone;
`max_depth` applies within each pass. A budget stops a search when it is reached, exactly: the new state that makes
the store hold `max_states` states stops the search inside its parent's expansion, so a stopped search holds exactly
`max(max_states, 1)` states (the start state always counts), and `max_expanded` stops it before the expansion after
that many, on every store, thread count and device. State-space generation follows the same rule: it fails with
`OUT_OF_STATES` when the space has `max(max_states, 1)` states or more, and reports that limit as its `stats.states`.

`max_bytes` bounds memory, not work: it is not handed down. Each pass of a ladder, each SIW subproblem and each
anytime iteration frees what the previous one held and may hold up to `max_bytes` itself; `find_rollouts_parallel`
and `atomic_goal_portfolio` split it evenly between the workers that run at once. It counts the bytes the search has
filled (states and tree nodes, novelty tables, open lists, seen-state sets, and the transitions and candidates an
expansion or a beam's layer step buffers), not reserved address space; a buffer emptied for reuse keeps counting the
most it has held, whose pages stay resident. A search that records a tree (`tree=`) holds from its start the dense
size the tree's export will allocate, and a pass of a ladder also the trees of earlier passes that the result keeps,
so the budget covers the recorded result. It is checked where `max_seconds` is (on a beam's thread team by each member
as it buffers), so a search can pass it by what it stores between two checks. It counts the search's own structures
only: a heuristic's structures and evaluation memory, the successor generator's buffers (one per thread), the
widening of recorded trees as a search returns, the trees of finished rollouts and what the caller's callbacks allocate
are outside it
([Goals, budgets and callbacks](search.md#goals-budgets-and-callbacks) lists them, with how to size a job's limit). A
search that does not measure its structures refuses it: `brfs` with the concurrent store (`threads > 1` without a beam)
raises `ValueError`, and the C++ searches that cannot honour it (the CUDA searches) refuse a set `Budget::max_bytes`
with `std::invalid_argument`.

`None` is the only "no limit": a limit of `0` is a limit of zero (`reachability_budget=0` gives the analysis no steps,
`max_disjunctive_landmark_depth=0` expands no layer), and a limit that cannot be zero refuses it with `ValueError`.
Boolean options name the feature they switch on (`canonical_order=`, `witness_pruning=`, `stop_at_goal=`).

## Names

Names are lower case (`k=`, `PaddedExpansion.k`), and a string option value has exactly one spelling: heuristics are
`"blind"`, `"goal_count"`, `"max"`, `"add"`, `"ff"`, `"set_additive"`, `"h2"`, `"lmcut"` and `"lmcount"`, action
orderings the names of `search.ActionOrdering` (`"direct_goal_achiever_first"`, ...); other spellings raise
`ValueError`. "Goal count" has one meaning everywhere, the number of parts of the goal that do not hold: its distinct
fluent and derived literals, its numeric constraints, and one part for a goal that is statically false, so it is 0
exactly in the goal states. The heuristic `"goal_count"`, `layer_order="goal_count"` of the searches and the subproblems
of SIW use this number. The C++ API uses the same names: `threads`, `seed`, `max_width` and `width` in its options,
`stats` (a `search::SearchStatistics`) in its results, and `search::SearchStatus` as its one status enum.

## Rows of states

A row is one state as words, its instance's atom words followed by its numeric words, and `task_ids` gives the instance
of each row. The functions of `mymyr.rl` that make a value of each row follow the same rules in every framework:

- They compute in the framework of their arrays and where the arrays are, and give the result there.
- Their arrays' shapes and types are checked before any work, and raise.
- Task id -1 is **padding**: a row of no instance, which gives the marker value of the function. One program can thus
  run on successor arrays of a fixed capacity.
- In host memory (NumPy, `State`s, torch tensors on the CPU, JAX arrays on the CPU outside a trace) every other row that
  does not fit its instance raises `ValueError`.
- On a GPU, and in a traced JAX function wherever it runs, such a row gives the marker value: nothing waits for the
  rows. `rl.row_status` tells what is wrong with them. (`rl.numeric_values` does not look at the atom words there.)
- The first use of a table on a device uploads what the function reads, and waits for it. It comes before a CUDA graph
  capture, and the table must live until the last replay.
- Nothing is kept between calls: a call reads the rows as they are when it runs, and so does each replay of a graph.
- A batch without rows is valid.

| Function | Marker |
| --- | --- |
| `rl.is_goal` | `False` |
| `rl.num_unsatisfied_goals` | -1 |
| `rl.numeric_values` | NaN |
| `rl.initial_states` | zeros |
| `rl.goal_masks` | zeros, the empty goal, which every state satisfies |
| `rl.object_offsets` | no objects |
| `rl.task_domains` | -1 |
| `rl.RowHeuristic` | NaN (and the status) |
| `rl.action_costs` | 0 for padding, NaN for an invalid action |

`rl.action_costs` makes a value of each action and has two markers. A state with task id -1, like a schema or a parent
of -1, is padding: no action, whose cost is 0. An action that its instance does not have, a parent past the states and a
task id outside the table raise `ValueError` in host memory and cost NaN on a GPU and in a traced function
([costs of expanded actions](rl.md#costs-of-expanded-actions)).

`rl.row_status` gives 0 for a row that has a value, else the sum of the bits that say why it has none:

| Bit | Meaning |
| --- | --- |
| 1 | the task id is outside the table (-1: a padding row) |
| 2 | the row sets an atom slot that its instance does not have |
| 4 | the rows have fewer atom words than the instance |
| 32 | a goal mask sets a bit outside the fluent slots of the instance |
| 64 | `rl.RowHeuristic` only: the state or the goal lies outside the relaxed grounding of its instance |

## Results

Every search result, on the CPU and on the device, has the same fields:

| Field | Value |
| --- | --- |
| `status` | a `search.Status` |
| `solved` | `status == Status.SOLVED` |
| `plan` | the list of `Action`s to the goal (empty without a plan) |
| `cost` | the plan's cost under the task's metric (`0.0` without a plan) |
| `goal_state` | the `State` the plan reaches (`None` without a plan) |
| `stats` | a `search.Statistics` |
| `message` | why a search failed or stopped early (empty when it ran to its end) |

`search.Statistics` has `expanded`, `generated`, `states` (stored), `pruned`, `seconds` (wall time) and
`memory_bytes` (the bytes the search holds when it ends: its states and tree nodes, novelty tables, open lists,
seen-state sets, buffers and recorded trees, as `max_bytes` counts them; IW ladders and SIW report their largest pass; `0` where a search does
not measure it). A search adds its
own fields beside these (`passes` for IW, `rollout` for Rollout IW, `num_goal_states` for BrFS, ...); device results add
`counters`, a dict of device counters and times, as do heuristics (`Heuristic.counters`: their evaluations). Counts
are integers, times are seconds as floats unless the name says otherwise (`*_ms`).

`search.Status` is the one status enum, also used by `datasets` (state-space generation):

| Status | Meaning |
| --- | --- |
| `SOLVED` | a goal state was reached; `plan` leads to it |
| `EXHAUSTED` | every reachable state was expanded (a generated space is complete) |
| `OUT_OF_STATES` | `max_states`, `max_expanded` or another work budget (`max_rollouts`) was hit |
| `OUT_OF_TIME` | `max_seconds` was hit |
| `OUT_OF_MEMORY` | `max_bytes` was hit |
| `CANCELLED` | the `CancelToken` was set or an observer stopped the search |
| `FAILED` | the search cannot run on this task; `message` says why |
| `UNSOLVABLE` | the goal can never hold (a static goal literal or a constraint over static functions is false), or a space without goal states was dropped |
