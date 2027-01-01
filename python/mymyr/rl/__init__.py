"""Batched RL primitives.

Tables: a :class:`TaskTable` holds many instances of one domain; every entry point takes a table plus the
instance of each row (``task_ids``, int32 [N]). A ``Task`` is accepted wherever a table is (its table of one; task_ids
may then be None)::

    table = mymyr.rl.TaskTable([task_a, task_b, task_c])   # same schemas and domain predicates; immutable, picklable
    exp = mymyr.rl.expand(table, states, task_ids)         # states [N, W]; row i is of instance task_ids[i]

Suites: a :class:`TaskSuite` holds one table per domain, and every entry point
that takes a table takes a suite (expand, expand_into, is_goal, the torch and JAX environments and ops, CpuEnvPool,
``mymyr.datasets.state_spaces``, ``mymyr.cuda.multi_iw`` / ``batched_iw1``). Task ids are global (int32 indices into
the suite), so one batch mixes domains; each domain's rows run on its table's path (on the device: grouped by domain,
each group on its own stream)::

    suite = mymyr.rl.TaskSuite([blocks_table, gripper_table])   # or TaskSuite.group(tasks): one table per domain
    exp = mymyr.rl.expand(suite, states, task_ids)               # states [N, W]; any instance of any domain
    dom = mymyr.rl.task_domains(suite, task_ids)                 # [N] the rows' domains (per-domain policy heads)

Labels keep the domain's schema ids (``suite.schema_offsets`` flattens them) and instance-local objects; the atom
metadata keeps each domain's predicate ids (``suite.atom_metadata()``: ``domain`` [I], ``pred_offsets`` [D + 1]). A
one-domain table is unchanged by all this: it runs the same code at the same speed.

The primitive is :func:`expand`: a batch of states ``[N, W]`` in, the flat CSR expansion out::

    exp = mymyr.rl.expand(task, states)          # states: NumPy / torch / JAX CPU array, a State, or a list of States
    exp.succ      # [M, W] successor words          (same framework and word encoding as the input)
    exp.parent    # [M] int32 index of the expanded state (its instance: task_ids[parent])
    exp.schema    # [M] int32 label schema           } the action label: schema, then the schema's
    exp.binding   # [M, L] int32 label objects       } full parameter list bound to objects (-1 padding; objects of
                  #                                    the row's instance: object_offsets globalizes them)
    exp.offsets   # [N + 1] int32: state i's successors are rows offsets[i]:offsets[i+1]
    exp.goal      # [M] bool, with expand(..., goal=True)
    exp.derived   # [M, D] derived-atom words of the successors, with expand(..., derived=True) (D = table.derived_words)
    exp.succ_hash # [M] native state hashes, with hashes=True (uint32 pairs for JAX)
    exp.noop      # [M] bitwise parent equality, with noops=True or drop_noops=True
    exp.index     # [M] positions in each parent's full successor order, with drop_noops=True
    exp.cost      # [M] float32 cost of each action, the environments' step cost, with costs=True (action_costs)
    exp.generated # pre-drop successor count; capacity bounds this count
    exp.pad(k)    # the padded [N, k] view: succ [N, k, W], schema, binding, index, mask, count (count > k = overflow);
                  #   exp.pad() sizes k to the next power of two at or above the largest count; expand(..., k=k)

Per state, successors come in canonical order (schema, then binding); witness pruning is off, so every applicable
ground action is one row. Outputs are sized automatically (``capacity=`` fixes the size, at most 2**31 - 1 rows: rows
past it are counted in ``generated`` and ``overflow`` is set; a batch holds at most 2**31 - 1 states and successors).
``pool=ThreadPool(T)`` splits one batch over T threads; any number of Python threads may call ``expand`` on one shared
table at once.

``hashes=True`` computes the trimmed atom/numeric state hash, matching ``hash_rows`` with the table's numeric
width when all instances have that width; otherwise omit each instance's numeric padding before hashing its rows.
``noops=True`` compares atom and numeric words bit for bit with the parent (signed zeros and NaN payloads
count as changes). ``drop_noops=True`` stably removes no-ops per parent unless all successors are no-ops, in which
case it keeps them all. ``index`` maps kept rows to positions in the full parent expansion; every requested array is
compacted alike. ``generated`` counts before filtering, ``total`` and offsets after; on capacity overflow
with dropping, ``generated`` stays exact but ``total``, offsets and the kept rows are undefined.
``expand_into`` accepts ``succ_hash=``, ``noop=`` and ``index=``; digests need no ``succ=`` destination, and dropping
requires ``index=`` when any per-successor array is written. The padded hashes/no-ops have zero padding; with dropping,
``pad().canonical`` holds the positions (-1 padding); ``pad().index`` is always the flat row.

Action masks without an expansion: :func:`applicable_schemas` returns bool [N, S], and
:func:`applicable_objects` returns bool [N, O] for the next object given a schema and a parameter prefix.
A bit is true iff an applicable full binding extends it, including numeric effect applicability rules.
:func:`is_applicable` checks full labels in bool [N]. These functions accept state arrays or States, return the input
framework's bool arrays, release the GIL and split host rows with ``pool=ThreadPool(T)``. They search for witnesses
without constructing successor rows. CUDA arrays (``task_ids``, ``schema``, ``prefix`` and ``binding`` then too) give
the same masks as arrays on their device.

State words: little-endian u64, atom slot i at word i >> 6, bit i & 63. NumPy uses uint64 [N, W], torch int64
[N, W], JAX uint32 [N, 2W] (the same bytes); inputs may use any of them, outputs follow the input. Inputs are read
in place (zero-copy); outputs are views of one mymyr-owned block per call (zero-copy DLPack for torch and JAX).

Row width: a batch's rows have W atom words, at least the widest of its rows' instances' words
(``table.instance_words``) and at most ``table.words`` (the widest instance's). A row's words past its own instance's
are padding: never read, and written zero, so the cost of a row follows its own instance's width, not the table's.
Outputs are as wide as the widest instance among the batch's rows: ``expand`` successors (``words=`` fixes the
width) and each ``CpuEnvPool`` batch (``CpuEnvPool(words=)`` fixes it). :func:`initial_states` and :func:`goal_masks`
give rows of ``table.words`` words, whatever instances they are of. The slot layout of a row is the task's encoding, a
function of the task and its options (``Task.from_pddl``: atoms, numeric_storage); tables refuse tasks with lazy
atom slots.

Numeric tasks (``task.numeric_slots > 0``): a row is ``[W + NN]``, the atom words followed by the table's
``NN = table.numeric_words`` numeric words (``task.numeric_storage``: two int32 or one float64 per word, slots in
``task.numeric_names`` order; ``State.numeric_words`` / ``State.numeric_values()``). ``expand``, ``expand_into``,
``is_goal``, ``task.encode`` and ``task.decode`` read and write such rows; ``words=`` and ``Expansion.words`` count atom
words, ``Expansion.numeric_words`` the rest. Every numeric instance of a table stores its values alike
(``table.numeric_storage``), and :func:`numeric_values` decodes the numeric words of rows into float64 values (float32
in JAX unless ``jax_enable_x64`` is on). Classical tasks are unchanged (NN = 0).

Device inputs (CUDA builds): ``expand`` and ``expand_into`` also take CUDA device arrays (torch CUDA tensors, JAX
GPU arrays, mymyr DLArrays; task_ids then an int32 device array). The expansion then runs on the device, byte-equal to
the CPU's, and its outputs (a ``mymyr.cuda.DeviceExpansion``, or the caller's device destinations) stay on the device in
the input's framework. ``stream=`` names the CUDA stream (None: the context's), ``ctx=`` the ``mymyr.cuda.Context``
(None: the table's default context on the input's device); inputs are imported and outputs exported with the DLPack
stream semantics of ``mymyr.cuda``. Host inputs take the CPU path unchanged (``stream`` and ``ctx`` are then ignored).
The action masks take CUDA arrays as described above, and the RL and policy helpers below take their inputs' device,
as do the goals and :func:`numeric_values` of rows and the arrays of the rows' instances, :func:`initial_states`,
:func:`goal_masks`, :func:`object_offsets` and :func:`task_domains`.
``expand_into(..., status=s, stream=)`` (s an int32 device array [1]) does
not wait for the device, so it needs ``stream=``, the stream that reads its outputs: the total stays in
``offsets[N]``, ``s[0]`` gets bit 0 for more successors than the capacity and bit 1 for an invalid row (nothing is
written then), with bit 2 (value 4) if a successor's numeric value is not an int32 (i32 storage), which invalidates
the batch, and the result holds only ``capacity`` (tables whose expansion needs the host wait and return the usual
keys; rows past the total then keep their contents, and an invalid row or such a value raises). Numeric tables keep
each instance's CPU encoding on the device; a table of several numeric instances is expanded in one batch.
``row_count=`` optionally bounds this asynchronous expansion to a live prefix: a contiguous int32 or uint32
CUDA array [1], read as an unsigned count and clamped to N. Padding contributes no successors or validation
errors; offsets past the prefix repeat its total. It requires ``status=`` and an asynchronous device table.
A captured graph owns an exclusive expansion workspace per table; eager calls and other captures use their own.
The workspace stays alive until the graph is destroyed and its last replay has completed, also for a manual
``torch.cuda.CUDAGraph``. Callers may drop every result without releasing the workspace. Two instantiations of one
capture share its workspace, so do not launch them concurrently. Warm ``expand_into`` on the capture stream with
identical shapes, destinations present and options; all expansions over one table within a graph must keep them
fixed. Unwarmed calls and changes to these shapes or options are refused during capture. Inputs and caller-provided
destinations must stay alive at their captured addresses until the final replay completes: synchronize the replay
stream before freeing or reusing them. External CUDA streams must remain valid while arrays produced on them are
retained.

Environments: :mod:`mymyr.rl.torch` (needs torch) has batched planning environments on the CPU or a CUDA device
(``BatchedEnv``, the TorchRL ``PlanningEnv``), torch custom ops for the step and the expansion, and the counter-based
RNG of the random policy; :mod:`mymyr.rl.jax` the functional JAX environment; :class:`CpuEnvPool` EnvPool-style
asynchronous environments on the CPU (send / recv from any number of Python threads). They continue from saved states:
``snapshot`` and ``restore`` branch and go back within a program (:class:`EnvSnapshot` for the pool), ``state_dict`` and
``load_state_dict`` make checkpoints. ``step_path`` of these environments plays a path of actions that a lookahead chose
and sums up its steps (:class:`PathStep`). An observation encoder reads arrays beside the states, the inputs of a relation
definition and the state before each row, which the environments keep (:class:`PreviousObservation`,
:class:`TransitionRecorder`, :class:`ExternalInput`; :class:`HostInputs` for the pool); :func:`encode_inputs` gives the
keywords with which ``encode`` takes them for stored rows. Made with ``starts=B`` and per-env goals, the NumPy and
torch environments begin their episodes from the entries of a bank of B start states with goals (:class:`Starts`), which
starts as the instances' own problems and which ``set_starts`` replaces while they run; in ``mymyr.rl.jax`` the bank is
a value that ``Env.make_starts`` makes and that the calls take.

RL helpers: :func:`prefix_masks` / :func:`schema_masks` (factored action masks from an expansion's labels),
:func:`novelty_update` (width-1 novelty rewards over per-environment atom tables) and :func:`her_relabel` (hindsight
relabels with atom-set goals, counter-based RNG), in the inputs' framework: NumPy and torch (CPU and CUDA) run the
native helpers, JAX arrays the jnp versions of :mod:`mymyr.rl.jax`. :func:`lifted_goal_templates` makes the goals of
lifted hindsight relabelling: per instance a few lifted conjunctions of its goal literals (:class:`GoalTemplates`).
:class:`EpisodeStats` sums up the finished episodes of every instance from the episode records of the environments'
steps, in NumPy here, on a device in :mod:`mymyr.rl.torch` and as a pytree in :mod:`mymyr.rl.jax`.

Evaluation: :func:`evaluate` runs a policy on every instance of a table or suite, each pair (instance, episode) exactly
once, and returns an :class:`Evaluation` with outcomes, costs and plans; ``mymyr.rl.torch.evaluate`` and
``mymyr.rl.jax.evaluate`` do the same in their environments, on the CPU or a CUDA device. ``part=(r, R)`` runs one of
``R`` parts of an evaluation and :meth:`Evaluation.merge` joins them, for processes on several GPUs (``docs/rl.md``,
"Several GPUs").

Policy helpers over the ragged action sets of a batch (one flat array of scores with CSR offsets, as expansions and
encodings give them), for NumPy arrays, torch tensors on any device and JAX arrays: :func:`segment_max`,
:func:`segment_logsumexp`, :func:`segment_log_softmax`, :func:`segment_entropy`, :func:`segment_argmax`,
:func:`segment_topk`, :func:`segment_sample` (draws of the counter-based RNG, equal in every framework and on every
device), :func:`segment_take` (the entries that such indices name, for states without one too) and :func:`segment_pad`
(a rectangular view). :func:`segment_unique` finds the entries that repeat a key, to merge equivalent actions.
:func:`segment_improve` is the improved policy of Gumbel MuZero from the values of the actions,
a training target. :func:`gae` makes the advantages of a rollout, :func:`popcount` counts the bits of state words.
On a device none of them waits; they trace under ``torch.compile`` and ``jax.jit`` and capture into CUDA graphs.

Goals of rows: :func:`is_goal` (whether each row satisfies the goal of its instance, or goal masks of its own),
:func:`num_unsatisfied_goals` (its goal count, how many parts of that goal do not hold) and :func:`row_status` (why a
row has no value), for NumPy arrays, torch tensors on any device and JAX arrays, and in their traces. On a device none
of them waits, except for goals over axioms that only the host can evaluate.

Probabilistic effects: the environments on the CPU step a table of probabilistic tasks, whose schemas are the actions;
each move draws the outcome of its action (``drawn`` in the step's results). What plans or enumerates refuses the table.
Over a table of ``task.determinized()`` an expansion has one row per outcome of an action;
:func:`outcomes` says which action each row belongs to and with which probability, and :func:`outcome_mean` gives the
expected value of each action from values of the reached states.

Costs of actions: :func:`action_costs` gives the step cost of each action of an expansion, or of one that a policy chose,
and ``expand(..., costs=True)`` those of its rows.

Heuristics of rows: :class:`RowHeuristic` values the rows of many instances at once with the delete-relaxation
heuristics of :class:`mymyr.search.Heuristic` (``max``, ``add``, ``ff``, ``set_additive``, ``h2``), ``goal_count`` or
``blind``, as float32 with a status like :func:`row_status`; NumPy arrays, torch tensors and JAX arrays on the CPU and
on a GPU (valued on the device), and their traces.

Searches in a batch: :class:`BatchSearch` runs many beam, greedy best-first or weighted A* searches at once, in NumPy on
the host, and calls a function of yours once per step for the values of all of them (heuristic values of states, or
action values or a policy over the successors of the expanded states).

Lookaheads in a batch: :class:`IwLookahead` builds the IW(1) trees of many states at once, the trees of
:func:`mymyr.search.iw`, for a network to choose a node in each; ``trees.horizon()`` encodes them and
``trees.paths(node, max_length)`` gives the actions to the chosen nodes.

Tree searches in a batch: :class:`TreeSearch` runs a Monte Carlo tree search (Gumbel MuZero) from each of many states
at once, with a policy and values of a function of yours, and gives the action to take and the improved policy to learn
(with torch tensors on the CPU and CUDA: :class:`mymyr.rl.torch.TreeSearch`).

For custom encoders and environments (see also :mod:`mymyr.encoding`): ``table.atom_metadata()`` (the instances'
atoms with ``atom_offsets``, table predicate ids), :func:`object_offsets` (PyG ``ptr``), :func:`goal_masks`,
:func:`initial_states`, ``task.device_arrays()``, :func:`decode` (table rows to States) and
:func:`successor_bounds` (a bound of every reachable state's successor count, e.g. for a fixed action count). There is
no replay buffer: feed these arrays to TorchRL / flashbax buffers. :mod:`mymyr.rl.gym` (needs gymnasium) has Gymnasium
environments over these primitives.
"""

from typing import Any, Optional, Union

import numpy as np

from mymyr._core import Task, TaskHandle
from mymyr._core._rl import (
    CpuEnvPool,
    Expansion,
    GoalTemplates,
    PaddedExpansion,
    PoolBatch,
    TaskSuite,
    TaskTable,
    ThreadPool,
    applicable_objects,
    applicable_schemas,
    is_applicable,
    expand,
    expand_into,
    lifted_goal_templates,
    random_walks,
    successor_bounds,
)
from mymyr._waits import on_device, wait_scope
from mymyr.rl._inputs import (
    Attachment,
    ExternalInput,
    HostInputs,
    PreviousObservation,
    Trace,
    TransitionRecorder,
    bytes_per_env,
    encode_inputs,
)
from mymyr.rl._actions import ActionRows
from mymyr.rl._paths import PathStep
from mymyr.rl._episodes import EpisodeStats, EpisodeTotals, Outcome
from mymyr.rl._evaluate import Evaluation, PoolObservation, evaluate
from mymyr.rl._heuristic import HeuristicValues, RowHeuristic
from mymyr.rl._outcomes import OutcomeRows, outcome_mean, outcomes
from mymyr.rl._ops import HerBatch, her_relabel, novelty_update, prefix_masks, schema_masks, visited_mask
from mymyr.rl._ops import host_array as _host_array
from mymyr.rl._ops import require_memory as _require_memory
from mymyr.rl._rows import (
    action_costs,
    TableLike,
    goal_masks,
    initial_states,
    is_goal,
    num_unsatisfied_goals,
    numeric_values,
    object_offsets,
    row_status,
    task_domains,
)
from mymyr.rl._sampling import InstanceSampler
from mymyr.rl._search import BatchPaths, BatchSearch, BatchSearchResult, SearchBatch
from mymyr.rl._starts import Starts
from mymyr.rl._state import EnvSnapshot
from mymyr.rl._walks import RandomWalks, predicate_atoms
from mymyr.rl._lookahead import IwLookahead, IwTrees
from mymyr.rl._tree import TreeSearch, TreeSearchResult
from mymyr.rl._segments import (
    PaddedSegments,
    UniqueEntries,
    gae,
    popcount,
    segment_argmax,
    segment_entropy,
    segment_improve,
    segment_log_softmax,
    segment_logsumexp,
    segment_max,
    segment_pad,
    segment_sample,
    segment_take,
    segment_topk,
    segment_unique,
)
from mymyr.rl._her_lifted import HerLiftedBatch, her_relabel_lifted
from mymyr.rl._match import DeviceGoalTemplates, MatchResult, match_first

__all__ = [
    "ActionRows",
    "Attachment",
    "BatchPaths",
    "BatchSearch",
    "BatchSearchResult",
    "CpuEnvPool",
    "ExternalInput",
    "HostInputs",
    "PreviousObservation",
    "Trace",
    "TransitionRecorder",
    "bytes_per_env",
    "EnvSnapshot",
    "EpisodeStats",
    "EpisodeTotals",
    "Evaluation",
    "Expansion",
    "GoalTemplates",
    "DeviceGoalTemplates",
    "MatchResult",
    "match_first",
    "HerBatch",
    "InstanceSampler",
    "IwLookahead",
    "IwTrees",
    "PaddedExpansion",
    "Outcome",
    "OutcomeRows",
    "outcome_mean",
    "outcomes",
    "PathStep",
    "PaddedSegments",
    "UniqueEntries",
    "PoolBatch",
    "PoolObservation",
    "TaskSuite",
    "TaskTable",
    "ThreadPool",
    "TreeSearch",
    "TreeSearchResult",
    "applicable_objects",
    "action_costs",
    "applicable_schemas",
    "is_applicable",
    "as_table",
    "decode",
    "encode_inputs",
    "evaluate",
    "expand",
    "expand_into",
    "gae",
    "goal_masks",
    "her_relabel",
    "her_relabel_lifted",
    "initial_states",
    "HerLiftedBatch",
    "HeuristicValues",
    "is_goal",
    "lifted_goal_templates",
    "novelty_update",
    "num_unsatisfied_goals",
    "numeric_values",
    "object_offsets",
    "popcount",
    "predicate_atoms",
    "prefix_masks",
    "random_walks",
    "RandomWalks",
    "RowHeuristic",
    "row_status",
    "schema_masks",
    "SearchBatch",
    "Starts",
    "segment_argmax",
    "segment_entropy",
    "segment_improve",
    "segment_log_softmax",
    "segment_logsumexp",
    "segment_max",
    "segment_pad",
    "segment_sample",
    "segment_take",
    "segment_topk",
    "segment_unique",
    "successor_bounds",
    "task_domains",
    "visited_mask",
]


def as_table(table: Union[TaskTable, Task, TaskHandle]) -> TaskTable:
    """A TaskTable: ``table`` itself, or the table of one instance of a Task / TaskHandle (a new TaskTable; the entry
    points take a Task directly, through its cached table)."""
    if isinstance(table, TaskTable):
        return table
    if isinstance(table, (Task, TaskHandle)):
        return TaskTable([table])
    raise TypeError(f"mymyr: expected a TaskTable, a Task or a TaskHandle, not {type(table).__name__}")


def decode(table: TableLike, rows: Any, task_ids: Optional[Any] = None) -> list:
    """The States of rows of a table or suite: row i of instance ``task_ids[i]`` (None: instance 0 of a table of
    one) in the table's layout, ``[W + NN]``: W atom words (at least the instance's) and the table's ``NN =
    table.numeric_words`` numeric words, of which an instance uses its first ``task.numeric_words``. ``Task.decode``
    reads a task's own rows (its numeric words last), so a row of a numeric table whose instances have different
    numeric word counts decodes here. ``rows``: an array (NumPy, torch or JAX) of 64-bit words [N, W + NN] or, as JAX
    holds them, 32-bit halves [N, 2 (W + NN)]; a Task or TaskHandle decodes its own rows. ``rows`` and ``task_ids`` may
    be on a CUDA device: they are read on the host, which waits."""
    if on_device(rows) or on_device(task_ids):
        for name, array in (("rows", rows), ("task_ids", task_ids)):
            _require_memory(array, name)
        with wait_scope("rl.decode", "the rows, for the host"):
            return decode(table, _host_array(rows, "rows", call="rl.decode"),
                          None if task_ids is None else _host_array(task_ids, "task_ids", call="rl.decode"))
    if isinstance(table, (Task, TaskHandle)):
        return (table.task if isinstance(table, TaskHandle) else table).decode(rows)
    if not isinstance(table, (TaskSuite, TaskTable)):
        raise TypeError(f"mymyr: expected a TaskSuite, a TaskTable or a Task, not {type(table).__name__}")
    words = _host_array(rows, "rows")
    halves = words.dtype in (np.uint32, np.int32)
    if words.ndim != 2 or not (halves or words.dtype in (np.uint64, np.int64)) or (halves and words.shape[1] % 2):
        raise ValueError("mymyr: rows must hold 64-bit words [N, W + NN] or 32-bit halves [N, 2 (W + NN)]")
    words = np.ascontiguousarray(words).view(np.uint64)
    if task_ids is None:
        if len(table) != 1:
            raise ValueError("mymyr: task_ids are needed for a table of several instances")
        ids = np.zeros(len(words), np.int64)
    else:
        ids = _host_array(task_ids, "task_ids", np.int64)
        if ids.shape != (len(words),):
            raise ValueError(f"mymyr: task_ids must have one entry per row ({len(words)})")
        if ((ids < 0) | (ids >= len(table))).any():
            raise ValueError(f"mymyr: a task id is outside the {len(table)} instances")
    numeric = int(table.numeric_words)
    width = words.shape[1] - numeric  # the batch's atom words: a batch is as wide as its widest instance
    tasks = table.tasks
    out: list = [None] * len(words)
    for t in np.unique(ids).tolist():
        where = np.flatnonzero(ids == t)
        task = tasks[t]
        if width < task.words:
            raise ValueError(f"mymyr: rows of {words.shape[1]} words are narrower than instance {t}'s "
                             f"{task.words} atom words plus the table's {numeric} numeric words")
        part = words[where]
        if numeric:
            part = np.concatenate([part[:, : max(1, task.words)], part[:, width : width + task.numeric_words]], axis=1)
        else:
            part = part[:, :width]
        for i, state in zip(where.tolist(), task.decode(np.ascontiguousarray(part))):
            out[i] = state
    return out
