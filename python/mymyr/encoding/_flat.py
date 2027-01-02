"""``FlatRelationEncoder.encode(actions=True)``: the expansion of the rows and their encoding in one call.

The native method encodes the rows of an expansion that the caller made. ``encode`` here is the class's method: it
hands every other call to the native one and expands the rows itself for ``actions=True``."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from mymyr._core import State
from mymyr._core._encoding import FlatRelationEncoder
from mymyr._core._rl import TaskTable
from mymyr.encoding._spec import call_inputs
from mymyr.rl._actions import ActionRows
from mymyr.rl._ops import host_array, is_probabilistic

_native = FlatRelationEncoder.encode


def on_cuda(*values: Any) -> bool:
    """Whether one of the arrays is in CUDA memory: the call then encodes on the device."""
    return any(value.__dlpack_device__()[0] == 2 if hasattr(value, "__dlpack_device__") else
               hasattr(value, "__cuda_array_interface__") for value in values)


def split_successors(capacities: Mapping[str, Any] | None) -> tuple[dict | None, int | None]:
    """The capacities of an encode call and the bound ``successors`` of its expansion, which they may name."""
    if not isinstance(capacities, Mapping):
        return capacities, None  # none, or what the encode call refuses
    from mymyr.encoding._device_actions import successors_capacity

    capacities = dict(capacities)
    return capacities, successors_capacity(capacities.pop("successors", None))


def _instances(task_ids: Any, rows: int) -> list[int] | None:
    """The instance of every row, or None for task ids that are not one integer a row."""
    if task_ids is None:
        return [0] * rows
    if hasattr(task_ids, "__dlpack__"):
        task_ids = host_array(task_ids, "task_ids")
    if not isinstance(task_ids, Sequence) and getattr(task_ids, "ndim", None) != 1:
        return None
    try:
        ids = [int(i) for i in task_ids]
    except (TypeError, ValueError):
        return None
    return ids if len(ids) == rows else None


def own_states(encoder: Any, states: Any, task_ids: Any = None) -> Any:
    """The rows of a call as ``rl.expand`` takes them over the encoder's table: a State of another Task that the encoder
    encodes (an equal task, or the lazy task whose frozen twin is in the table) becomes the State of the table's task
    with its atoms and values. Rows of words are returned as they are."""
    if isinstance(states, State):
        states = [states]
    if not isinstance(states, (list, tuple)) or not all(isinstance(state, State) for state in states):
        return states
    tasks = encoder.table.tasks if isinstance(encoder.table, TaskTable) else [encoder.table]
    ids = _instances(task_ids, len(states))
    if ids is None or not all(0 <= i < len(tasks) for i in ids):
        return states  # the expansion refuses the task ids
    out = []
    for state, i in zip(states, ids):
        task = tasks[i]
        if state.task.uid != task.uid:
            try:
                values = {"values": state.numeric_values()} if task.numeric_slots else {}
                state = task.state([str(atom) for atom in state.atoms()], **values)
            except Exception:  # an atom (its predicate, an object) or a numeric value that the task does not have
                # the encoder's own refusal names the row and the instance whose task is another one
                plain = _native if isinstance(encoder, FlatRelationEncoder) else type(encoder).encode
                plain(encoder, states, task_ids)
                raise
        out.append(state)
    return out


def check_action_rows(encoder: Any, table: Any, drop_noops: bool = False) -> None:
    """Refuses what the actions of a state of a probabilistic task cannot give: they are listed with their labels
    (``table._action_table``), and the state that an action leads to is decided by chance."""
    if not is_probabilistic(table):
        return
    if drop_noops:
        raise ValueError("mymyr: encoding: drop_noops is not available for probabilistic tasks, in which an action "
                         "changes nothing only if none of its outcomes does: leave it out")
    # (a definition that reads the successors has the operand "action_succ"; the device's layout does not exist for
    # every encoder)
    if encoder.custom and any(op["name"] == "action_succ" for op in encoder.signature["operands"]):
        raise ValueError("mymyr: encoding: a definition reads the states that the actions lead to, which chance decides "
                         "in a probabilistic task: leave those relations out, or encode task.determinized(), whose "
                         "actions are the outcomes")


def listed(table: Any, expansion: Any) -> Any:
    """What the encoding of actions takes of an expansion over ``table._action_table``: of a probabilistic table its
    labels alone (the states it reaches are those of the first outcomes, and that table is not the encoder's), else the
    expansion itself."""
    if not is_probabilistic(table):
        return expansion
    return ActionRows(expansion.parent, expansion.schema, expansion.binding, expansion.offsets)


def state_rows(table: Any, states: Any) -> Any:
    """States of the instances of ``table`` (``own_states``) as rows [N, row_words] of uint64 words, which every table
    of the same layout takes; rows of words are returned as they are."""
    if not isinstance(states, (list, tuple)) or not all(isinstance(state, State) for state in states):
        return states
    rows = np.zeros((len(states), table.row_words), np.uint64)
    for row, state in zip(rows, states):
        row[: len(state.words)] = state.words  # (trimmed: no trailing zero words)
        row[table.words : table.words + len(state.numeric_words)] = state.numeric_words
    return rows


def encode_expanded(encoder: Any, states: Any, task_ids: Any = None, *, drop_noops: bool = False,
                    witness_pruning: bool = False, capacities: Mapping[str, Any] | None = None, into: Any = None,
                    threads: int = 1, pool: Any = None, **inputs: Any) -> Any:
    """The encoding of the rows with the actions of their expansion, whose labels the batch keeps as its
    ``action_rows``."""
    if not encoder.reads_actions:
        raise ValueError("mymyr: encoding: actions are given, but the schema has no action relations")
    if into is not None:
        raise ValueError("mymyr: encoding: into takes the actions of an expansion, actions=rl.expand(...)")
    check_action_rows(encoder, encoder.table, drop_noops)
    capacities, successors = split_successors(capacities)
    if on_cuda(states, task_ids):
        return _expanded_on_device(encoder, states, task_ids, capacities, successors, drop_noops, witness_pruning,
                                   threads=threads, pool=pool, **inputs)
    from mymyr import rl

    table, rows = encoder.table, own_states(encoder, states, task_ids)
    if is_probabilistic(table):
        from mymyr.encoding._device_actions import table_of

        table = table_of(encoder)._action_table
        rows = state_rows(table, rows)
    expansion = rl.expand(table, rows, task_ids, drop_noops=drop_noops, witness_pruning=witness_pruning,
                          threads=threads, pool=pool)
    batch = _native(encoder, states, task_ids, actions=listed(encoder.table, expansion), capacities=capacities,
                    threads=threads, pool=pool, **inputs)
    return bounded_batch(encoder, batch, expansion, capacities, successors, drop_noops)


def bounded_batch(encoder: Any, batch: Any, expansion: Any, capacities: dict | None, successors: int | None,
                  drop_noops: bool) -> Any:
    """``batch``, the encoding of rows in host memory with the actions of their ``expansion``, as a device reports it:
    with the labels of the expansion as its ``action_rows``, and all zero with ``capacity_overflow`` where the expansion
    exceeds what the call's ``capacities`` and ``successors`` (``split_successors``) allow it."""
    from mymyr.encoding._device_actions import action_capacity, actions_bound, bound_status, framework_of, overflowed
    from mymyr.rl._actions import host_rows

    rows, status, framework = None, 0, framework_of(batch)
    if capacities is not None:
        actions = actions_bound(encoder, capacities)
        rows = action_capacity(encoder, actions)
        status = bound_status(encoder, expansion, actions, successors, drop_noops)
        if status:
            batch = overflowed(batch)
    batch._keep_action_rows(host_rows(expansion, framework, drop_noops, rows, status))
    return batch


def _expanded_on_device(encoder: Any, states: Any, task_ids: Any, capacities: dict | None, successors: int | None,
                        drop_noops: bool, witness_pruning: bool, **inputs: Any) -> Any:
    from mymyr.encoding import _device as d
    from mymyr.encoding._device_actions import action_states, actions_bound, bounded_actions, table_of
    from mymyr.rl.torch._observation import _action_rows

    torch, keep = d._torch(), []
    words = d._words(torch, d._cuda_tensor(torch, states, "states", keep), "states")
    ids = None
    if task_ids is not None:
        ids = d._cuda_tensor(torch, task_ids, "task_ids", keep)
        ids = (ids.reshape(1) if ids.ndim == 0 else ids).contiguous()
        if ids.dtype != torch.int32 or ids.shape != words.shape[:1] or ids.device != words.device:
            raise d._error(f"'task_ids' must be int32 [{words.shape[0]}] on {words.device}, one per row, not a "
                           f"{ids.dtype} tensor of shape {list(ids.shape)} on {ids.device}")
    if capacities is None:
        from mymyr import rl
        from mymyr.rl.torch._ops import _stream

        actions = rl.expand(table_of(encoder)._action_table, action_states(encoder, words, ids), ids, framework="torch",
                            stream=_stream(words), drop_noops=drop_noops, witness_pruning=witness_pruning)
    else:
        d._capacities(capacities, d.layout_of(encoder))  # refuses malformed ones
        actions = bounded_actions(encoder, words, ids, actions_bound(encoder, capacities), successors=successors,
                                  drop_noops=drop_noops, witness_pruning=witness_pruning)
    actions = listed(encoder.table, actions)
    batch = _native(encoder, words, ids, actions=actions, capacities=capacities, **inputs)
    batch._action_rows = _action_rows(actions, words.device, drop_noops)
    d._retain(torch, keep, words.device)
    return batch


def encode(self: FlatRelationEncoder, states: Any = None, task_ids: Any = None, *, actions: Any = None,
           drop_noops: bool = False, witness_pruning: bool = False, **inputs: Any) -> Any:
    if actions is True:
        if states is None and inputs.get("inputs") and self.signature:  # the states are those of the call's tree
            names = [given["name"] for given in self.signature["inputs"]]
            states, task_ids, inputs["inputs"] = call_inputs(states, task_ids, inputs["inputs"], names)
        return encode_expanded(self, states, task_ids, drop_noops=drop_noops, witness_pruning=witness_pruning, **inputs)
    if drop_noops or witness_pruning:
        raise ValueError(f"mymyr: encoding: {'drop_noops' if drop_noops else 'witness_pruning'} needs actions=True")
    return _native(self, states, task_ids, actions=None if actions is False else actions, **inputs)


encode.__qualname__ = "FlatRelationEncoder.encode"
encode.__doc__ = (_native.__doc__ or "") + """

actions=True expands the rows here, `rl.expand` over the encoder's table with `drop_noops` and `witness_pruning` (as
the environment that takes the actions expands them), and encodes their actions; the result equals the encoding of that
expansion. Of probabilistic tasks the actions are the task's, one row each however many outcomes it has: `drop_noops`
and definitions that read the states the actions lead to are refused, as chance decides those. With `capacities` the expansion is bounded too, on the CPU as on a device: the kept rows by the rows that
the most actions of the batch can stand for ('entities' action entities, or for actions without nodes as many as 'args'
has arguments for), the successors before `drop_noops` drops the no-op ones by the optional key 'successors' (default:
the same rows); a batch whose expansion exceeds them overflows (sizes['capacity_overflow'], all arrays zero). The batch
keeps the labels of its expansion as `batch.action_rows` (mymyr.rl.ActionRows), without the successor rows. For rows on
a CUDA device a call with capacities waits for nothing: it runs in CUDA graph capture after one call on the capture
stream. actions=False is None."""

FlatRelationEncoder.encode = encode
