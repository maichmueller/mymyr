"""Functions of batches of state rows and of task ids (use them through :mod:`mymyr.rl`): the goals of rows, their goal
counts, why a row has no value, the numeric values of rows, and the arrays of the rows' instances.

A row is one state of an instance as words, the instance's id is its task id, and a row with task id -1 is padding. A
row function has one marker value for rows that have no value: False for :func:`is_goal`, -1 for
:func:`num_unsatisfied_goals`, zeros for :func:`initial_states` and :func:`goal_masks`, NaN for
:func:`numeric_values`, no objects for :func:`object_offsets` and -1 for :func:`task_domains`. :func:`row_status` says
why a row has it.

The values come from native code (``_rl_rows``) for arrays in host memory, from :mod:`mymyr.rl.torch._rows` for CUDA
tensors and traced ones, and from :mod:`mymyr.rl.jax._rows` for JAX arrays on a device and traced ones."""

import sys
from typing import Any, Optional, Union

import numpy as np

from mymyr._core import Task, TaskHandle, _rl_rows
from mymyr._core._rl import TaskSuite, TaskTable, ThreadPool
from mymyr._waits import on_device

from ._ops import _framework, host_array

TableLike = Union[TaskSuite, TaskTable, Task, TaskHandle]

# the arrays of the instances that _rl_rows.instance_rows reads
INITIAL_STATES, GOAL_POS, GOAL_NEG, OBJECTS, DOMAINS, NUMERIC_SLOTS, WORDS = range(7)

# what the functions of the rows' goals give (_cuda._row_goals_ptrs, the FFI target mymyr_row_goals)
HOLDS, COUNT, STATUS = range(3)
_HOST_GOALS = (_rl_rows.is_goal, _rl_rows.num_unsatisfied_goals, _rl_rows.row_status)


def _goals(what: int, table: TableLike, states: Any, task_ids: Any, goals: Optional[tuple[Any, Any]],
           *pool: Any) -> Any:
    """:func:`is_goal`, :func:`num_unsatisfied_goals` or :func:`row_status`, where the arrays are."""
    masks = tuple(goals) if isinstance(goals, (tuple, list)) else ()
    if _framework_of(states) == "torch":
        from mymyr.rl.torch import _rows as ops

        plain = ops.plain(states, task_ids, *masks)
        if not plain or states.is_cuda:
            pos, neg = _goal_pair(goals)
            if plain:
                return ops.goals_of(what, table, states, task_ids, pos, neg)[0]
            out = ops.GOAL_OPS[what](ops.constant_handle(table), states, task_ids, pos, neg)
            return out if what == STATUS else out[0]
    elif _in_jax(states, task_ids, *masks):
        from mymyr.rl.jax import _rows

        return _rows.goals(what, table, states, task_ids, *_goal_pair(goals))
    return _HOST_GOALS[what](table, states, task_ids, goals, *pool)


def _goal_pair(goals: Optional[tuple[Any, Any]]) -> tuple[Any, Any]:
    """The masks (goal_pos, goal_neg) of a call; (None, None): the goals of the rows' instances."""
    if goals is None:
        return None, None
    if not isinstance(goals, (tuple, list)) or len(goals) != 2 or any(mask is None for mask in goals):
        raise ValueError("mymyr: goals must be a pair (goal_pos, goal_neg) of masks over the fluent atoms")
    return goals[0], goals[1]


def is_goal(table: TableLike, states: Any, task_ids: Optional[Any] = None, *, goals: Optional[tuple[Any, Any]] = None,
            pool: Optional[ThreadPool] = None) -> Any:
    """Whether each row satisfies its goal: bool [N], in the framework of ``states`` (NumPy for States).

    Row i is tested against the goal of instance ``task_ids[i]`` (None: a source of one instance): its fluent and
    derived literals and its numeric constraints. A statically false goal holds nowhere. With ``goals=(goal_pos,
    goal_neg)``, masks over the fluent atom slots with one row per state or one row for all (:func:`goal_masks` gives
    the instances'), row i is tested against its masks instead of the whole instance goal; they may be wider or narrower
    than the states, and missing words are zero.

    A row with task id -1 is padding and gives False. In host memory another invalid row raises ValueError: a task id
    outside the table, an atom slot that its instance does not have, fewer atom words than its instance, or a goal bit
    outside the fluent slots of its instance. The members of ``pool`` share the rows there.

    CUDA tensors and JAX arrays on a GPU or in a trace are read on their device, where every invalid row gives False, as
    nothing waits for the rows; :func:`row_status` says why. The first use of a table on a device uploads its goals,
    which waits; the device keeps them while ``table`` lives, so make that call before a CUDA graph capture and keep
    ``table`` until the last replay. The device evaluates the axioms of goals over derived atoms, unless a rule has more
    than 16 parameters or numeric constraints, or an instance has more than 2048 objects. The rows of a table with such
    a goal go to the host, which waits and which a CUDA graph capture refuses. The call traces under ``torch.compile``
    and ``jax.jit`` (the compiled function keeps the goals) and maps under ``vmap``."""
    return _goals(HOLDS, table, states, task_ids, goals, pool)


def num_unsatisfied_goals(table: TableLike, states: Any, task_ids: Optional[Any] = None, *,
                          goals: Optional[tuple[Any, Any]] = None, pool: Optional[ThreadPool] = None) -> Any:
    """The goal count of each row, how many parts of its goal do not hold: int32 [N], 0 exactly where :func:`is_goal`
    is True.

    The parts are the distinct fluent and derived literals and the numeric constraints of the goal, and one part for a
    goal that is statically false. ``Heuristic(task, "goal_count")``, ``layer_order="goal_count"`` of the searches and
    SIW use this number. With ``goals`` it counts the literals of the row's masks that do not hold. The arguments, the
    devices and the errors are those of :func:`is_goal`; a padding row (task id -1), and on a device every invalid row,
    gives -1."""
    return _goals(COUNT, table, states, task_ids, goals, pool)


def row_status(table: TableLike, states: Any, task_ids: Optional[Any] = None, *,
               goals: Optional[tuple[Any, Any]] = None) -> Any:
    """Why each row has no value: uint8 [N], 0 for a valid row, else a sum of bits. Invalid rows do not raise here.

    ===  ==================================================================
    bit  meaning
    ===  ==================================================================
    1    the task id is outside the table (-1: a padding row)
    2    the row sets an atom slot that its instance does not have
    4    the rows have fewer atom words than the instance
    32   a goal mask sets a bit outside the fluent slots of the instance
    ===  ==================================================================

    The first three are also the bits of the action masks' status. Of an atom slot past the instance's, the bit is found
    in the word of its last slot; the words after that one are padding, which nothing reads. ``goals`` are the masks
    of :func:`is_goal`. The arrays' shapes and types are checked as there, and arrays on a device and in a trace are
    read by its rules, for every table without a wait."""
    return _goals(STATUS, table, states, task_ids, goals)


def action_costs(table: TableLike, states: Any, schema: Any, binding: Any, task_ids: Optional[Any] = None, *,
                 parent: Optional[Any] = None) -> Any:
    """The cost of each action under the objective of its instance, the step cost of the environments (``costs=True``):
    float32, in the shape of ``schema`` and in the framework and on the device of ``states`` (NumPy for States). It is 1
    in a task without action costs, the sum of what the action adds to ``total-cost``, or the change of a metric over the
    state's numeric fluents. ``rl.expand(..., costs=True)`` gives the costs of an expansion's actions with it.

    ``schema`` and ``binding`` are labels as expansions give them: with ``parent`` [M], ``schema`` [M] and ``binding``
    [M, L] are actions of which action i starts in state ``parent[i]`` (the flat arrays of an expansion). Without
    ``parent`` the first axis is that of the states: ``schema`` [N] or [N, K] with ``binding`` [N, L] or [N, K, L], such
    as the padded view or the action that a policy chose for each state. ``task_ids`` [N] are the states' instances
    (None: a source of one instance).

    A padding entry costs 0: a schema or a parent of -1, and every action of a state with task id -1. The actions are
    taken to be applicable in their states. Another action raises nothing: where the cost of its schema does not depend
    on the state the call gives the cost of its binding, and where it does, NaN. An action that its instance does not
    have (a schema or an object outside it) and a parent past the states raise ValueError in host memory and cost NaN on
    a CUDA device and in a compiled JAX function.

    ValueError for an objective without step costs: a metric that is maximized or combines total-cost with other terms,
    and an action that changes total-cost other than by increasing it. CUDA tensors and JAX arrays on a GPU or in a trace
    are read on their device by one kernel, which waits for nothing; the first use of a table on a device uploads its
    costs, which waits, so make that call before a CUDA graph capture and keep ``table`` until the last replay. Costs
    that depend on the state (conditional effects on total-cost, costs over numeric fluents, a metric over them) are
    evaluated on the host: such a call waits for the device, and a CUDA graph capture refuses it. The call traces under
    ``torch.compile`` and ``jax.jit`` and maps under ``vmap``."""
    if _framework_of(states) == "torch":
        from mymyr.rl.torch import _rows as ops

        plain = ops.plain(states, schema, binding, task_ids, parent)
        if plain and states.is_cuda:
            return ops.costs_of(table, states, schema, binding, task_ids, parent)
        if not plain or parent is not None and not isinstance(parent, type(states)):
            return ops.action_costs(ops.constant_handle(table), states, schema, binding, task_ids, parent)
    elif _in_jax(states, schema, binding, task_ids, parent):
        from mymyr.rl.jax import _rows

        return _rows.action_costs(table, states, schema, binding, task_ids, parent)
    return _host_action_costs(table, states, schema, binding, task_ids, parent)


def _action_shapes(schema: tuple, binding: tuple, parent: Optional[tuple]) -> None:
    """ValueError for actions whose arrays do not fit each other."""
    if len(schema) not in ((1, 2) if parent is None else (1,)):
        raise ValueError(f"mymyr: action_costs: 'schema' must be [{'N] or [N, K' if parent is None else 'M'}], not "
                         f"{list(schema)}")
    if binding[:-1] != schema or len(binding) != len(schema) + 1:
        raise ValueError(f"mymyr: action_costs: 'binding' must be {[*schema, 'L']} like 'schema', not {list(binding)}")
    if parent is not None and parent != schema:
        raise ValueError(f"mymyr: action_costs: 'parent' must be {list(schema)} like 'schema', not {list(parent)}")


def _host_action_costs(table: TableLike, states: Any, schema: Any, binding: Any, task_ids: Optional[Any],
                       parent: Optional[Any]) -> Any:
    """:func:`action_costs` of arrays in host memory."""

    def int32(x: Any, name: str) -> np.ndarray:
        x = host_array(x, name)
        if not np.issubdtype(x.dtype, np.integer):
            raise TypeError(f"mymyr: action_costs: '{name}' must hold integers, not {x.dtype}")
        return x if x.dtype == np.int32 else np.clip(x, -1, 0x7FFFFFFF).astype(np.int32)

    schema, binding = int32(schema, "schema"), int32(binding, "binding")
    parent = None if parent is None else int32(parent, "parent")
    _action_shapes(schema.shape, binding.shape, None if parent is None else parent.shape)
    out = _rl_rows.action_costs(table, states, np.ascontiguousarray(schema).reshape(-1),
                                np.ascontiguousarray(binding).reshape(schema.size, binding.shape[-1]), task_ids,
                                None if parent is None else np.ascontiguousarray(parent), schema.shape[0])
    return out.reshape(schema.shape)


def _in_jax(*arrays: Any) -> bool:
    """Whether a call on these arrays runs in JAX: one of them is traced or on a device."""
    jax = sys.modules.get("jax")
    return jax is not None and any(
        isinstance(a, jax.core.Tracer) or (isinstance(a, jax.Array) and on_device(a)) for a in arrays)


def _framework_of(x: Any) -> str:
    """The framework of the rows of a call on ``x``: that of ``x``, NumPy for States, lists and other arrays."""
    try:
        return _framework(x)
    except TypeError:
        return "numpy"


def _instance_rows(table: TableLike, what: int, task_ids: Any) -> Any:
    """Row i: the array ``what`` of instance ``task_ids[i]``, in the framework and on the device of ``task_ids``."""
    shape = () if isinstance(task_ids, int) else getattr(task_ids, "shape", (0,))
    if len(shape) != 1:
        raise ValueError(f"mymyr: 'task_ids' must have shape [N], not {list(shape)}")
    fw = _framework_of(task_ids)
    if fw == "torch":
        from mymyr.rl.torch import _rows as ops

        if ops.plain(task_ids):
            return ops.rows_of(table, what, task_ids)
        return ops.instance_rows(ops.constant_handle(table), what, task_ids)
    if _in_jax(task_ids):
        from mymyr.rl.jax import _rows

        return _rows.instance_rows(table, what, task_ids)
    if fw == "numpy" and not isinstance(task_ids, (list, tuple, np.ndarray)):
        task_ids = host_array(task_ids, "task_ids")
    return _rl_rows.instance_rows(table, what, task_ids, fw)


def initial_states(table: TableLike, task_ids: Any) -> Any:
    """The initial state of instance ``task_ids[i]`` as row i: [N, table.words + numeric_words], in the framework and on
    the device of ``task_ids`` (NumPy for a list).

    The rows are as wide as the table's widest instance, whatever ids they have. A row with task id -1 is padding and
    zero; every other id outside the table raises ValueError. ``table.initial_states()`` has the rows of all instances.

    CUDA tensors and JAX arrays on a GPU or in a trace are read on their device: an id outside the table gives a zero
    row there, as nothing waits for the ids. Their first use of a table on a device uploads its rows, which waits; the
    device keeps them while ``table`` lives, so make that call before a CUDA graph capture and keep ``table`` until the
    last replay. The call traces under ``torch.compile`` and ``jax.jit`` (the rows are then constants of the compiled
    function) and maps under ``vmap``."""
    return _instance_rows(table, INITIAL_STATES, task_ids)


def numeric_values(table: TableLike, states: Any, task_ids: Optional[Any] = None) -> Any:
    """The numeric values of each row in its instance's slot order (``task.numeric_names``): float64 [N, S], ``S`` the
    most numeric slots of any instance of ``table``, NaN past an instance's slots, in the framework and on the device
    of ``states`` (NumPy for States).

    ``task_ids`` [N] are the rows' instances (None: a source of one instance). The numeric words are the last
    ``table.numeric_words`` columns of a row, whatever the width of its atom words. JAX has no float64 unless
    ``jax_enable_x64`` is on: without it the values are float32, each the nearest one, ties to even.

    A row with task id -1 is padding and NaN. In host memory another row that does not fit its instance raises
    ValueError, as in :func:`is_goal`. CUDA tensors and JAX arrays on a GPU or in a trace are read on their device by
    the rules of :func:`initial_states`: a row with an id outside the table or with fewer atom words than its instance
    is NaN there, and the atom words are not looked at."""
    if _framework_of(states) == "torch":
        from mymyr.rl.torch import _rows as ops

        if ops.plain(states, task_ids):
            return ops.values_of(table, states, task_ids)
        return ops.numeric_values(ops.constant_handle(table), states, task_ids)
    if _in_jax(states, task_ids):
        from mymyr.rl.jax import _rows

        return _rows.numeric_values(table, states, task_ids)
    return _rl_rows.numeric_values(table, states, task_ids)


def goal_masks(table: TableLike, task_ids: Optional[Any] = None, framework: Optional[str] = None) -> tuple[Any, Any]:
    """The goals as state-word masks ``(gpos, gneg)``.

    With ``task_ids=None``: the table's (suite's) read-only ``[I, W]`` masks (instance i's goal in row i; a Task:
    ``[1, W]``). With ``task_ids`` [N]: fresh per-env ``[N, W]`` copies (row i: the goal of instance task_ids[i]) that
    may be edited (per-env goals, e.g. relabelled ones), in the framework of ``task_ids``, or in host memory for another
    ``framework``. Raises ValueError when an instance has a goal that a mask test does not decide: a goal with derived
    literals, numeric constraints, a statically false part or a positive literal over an atom that no reachable state
    has. :func:`is_goal` decides every goal, and :func:`mymyr.encoding.goal_masks` makes the goal inputs of encoders.

    A row with task id -1 is padding and gets zero masks, the empty goal. The ids of CUDA tensors and of JAX arrays on a
    GPU or in a trace are read on their device, where every id outside the table gives them, by the rules of
    :func:`initial_states`."""
    if task_ids is None:
        return (_rl_rows.instance_rows(table, GOAL_POS, None, framework),
                _rl_rows.instance_rows(table, GOAL_NEG, None, framework))
    if framework is None or framework == _framework_of(task_ids):
        if _in_jax(task_ids):
            from mymyr.rl.jax import _rows

            return _rows.goal_masks(table, task_ids)
        return _instance_rows(table, GOAL_POS, task_ids), _instance_rows(table, GOAL_NEG, task_ids)
    ids = host_array(task_ids, "task_ids", call="rl.goal_masks")
    return (_rl_rows.instance_rows(table, GOAL_POS, ids, framework),
            _rl_rows.instance_rows(table, GOAL_NEG, ids, framework))


def object_offsets(table: TableLike, task_ids: Any) -> Any:
    """The object offsets of a batch (PyG ``ptr``): int32 [N + 1], the exclusive cumsum of the
    rows' object counts ``num_objects[task_ids]``, in the framework (and on the device) of ``task_ids``. A label's
    objects become global node ids by ``binding + object_offsets[parent]``. A row with task id -1 is padding and has no
    objects. It takes arrays on a device and in a trace by the rules of :func:`initial_states`."""
    counts = _instance_rows(table, OBJECTS, task_ids)
    fw = _framework(counts)
    if fw == "torch":
        import torch

        return torch.cat([counts.new_zeros(1), torch.cumsum(counts, 0, dtype=torch.int32)])
    if fw == "jax":
        import jax.numpy as jnp

        return jnp.concatenate([jnp.zeros_like(counts, shape=1), jnp.cumsum(counts, dtype=jnp.int32)])
    return np.concatenate([np.zeros(1, np.int32), np.cumsum(counts, dtype=np.int32)])


def task_domains(table: TableLike, task_ids: Any) -> Any:
    """The domain of each row: int32 [N], ``domain_of[task_ids]`` of a suite (all 0 over a table or a Task), in the
    framework (and on the device) of ``task_ids``; for per-domain encoder weights and policy heads. A row with task id
    -1 is padding and has domain -1. It takes arrays on a device and in a trace by the rules of
    :func:`initial_states`."""
    return _instance_rows(table, DOMAINS, task_ids)
