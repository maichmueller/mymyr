"""Functions of batches of state rows (use them through :mod:`mymyr.rl`): the goals of rows, their goal counts, and why
a row has no value.

A row is one state of an instance as words, the instance's id is its task id, and a row with task id -1 is padding. A
row function has one marker value for rows that have no value: False for :func:`is_goal`, -1 for
:func:`num_unsatisfied_goals`. :func:`row_status` says why a row has it."""

from typing import Any, Optional, Union

from mymyr._core import Task, TaskHandle, _rl_rows
from mymyr._core._rl import TaskSuite, TaskTable, ThreadPool

TableLike = Union[TaskSuite, TaskTable, Task, TaskHandle]


def is_goal(table: TableLike, states: Any, task_ids: Optional[Any] = None, *, goals: Optional[tuple[Any, Any]] = None,
            pool: Optional[ThreadPool] = None) -> Any:
    """Whether each row satisfies its goal: bool [N], in the framework of ``states`` (NumPy for States).

    Row i is tested against the goal of instance ``task_ids[i]`` (None: a source of one instance): its fluent and
    derived literals and its numeric constraints. A statically false goal holds nowhere. With ``goals=(goal_pos,
    goal_neg)``, masks over the fluent atom slots with one row per state or one row for all (:func:`goal_masks` gives
    the instances'), row i is tested against its masks instead of the whole instance goal; they may be wider or narrower
    than the states, and missing words are zero.

    A row with task id -1 is padding and gives False. Another invalid row raises ValueError: a task id outside the
    table, an atom slot that its instance does not have, fewer atom words than its instance, or a goal bit outside the
    fluent slots of its instance. The members of ``pool`` share the rows."""
    return _rl_rows.is_goal(table, states, task_ids, goals, pool)


def num_unsatisfied_goals(table: TableLike, states: Any, task_ids: Optional[Any] = None, *,
                          goals: Optional[tuple[Any, Any]] = None, pool: Optional[ThreadPool] = None) -> Any:
    """The goal count of each row, how many parts of its goal do not hold: int32 [N], 0 exactly where :func:`is_goal`
    is True.

    The parts are the distinct fluent and derived literals and the numeric constraints of the goal, and one part for a
    goal that is statically false. ``Heuristic(task, "goal_count")``, ``layer_order="goal_count"`` of the searches and
    SIW use this number. With ``goals`` it counts the literals of the row's masks that do not hold. The arguments and
    the errors are those of :func:`is_goal`; a padding row (task id -1) gives -1."""
    return _rl_rows.num_unsatisfied_goals(table, states, task_ids, goals, pool)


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
    of :func:`is_goal`. The arrays' shapes and types are checked as there."""
    return _rl_rows.row_status(table, states, task_ids, goals)
