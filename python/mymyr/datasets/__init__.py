"""State spaces, generalized state spaces, knowledge bases, tuple graphs and samplers (datasets/*.hpp in the C++
core), on the CPU or a CUDA device, for classical and numeric tasks.

    task = mymyr.Task.from_pddl("domain.pddl", "p01.pddl", atoms="dense")
    space = mymyr.datasets.state_space(task, threads=8)         # None if the generation failed
    a = space.arrays(framework="torch")                          # zero-copy: state_words, forward/backward CSR,
    a["forward_targets"], a["unit_goal_distances"], a["goal"]    # labels, costs, goal distances, flags
    space.state(i), space.transitions(i), space.find(state)

    results = mymyr.datasets.generate_many(tasks, threads=32)    # the instance pool: one task per thread
    gss = mymyr.datasets.GeneralizedStateSpace(mymyr.datasets.sorted_by_size([r.space for r in results]))

    sampler = mymyr.datasets.StateSpaceSampler(space, seed=0)    # deterministic for a seed on every platform
    ids = sampler.sample_states(1024)

    tasks = mymyr.rl.TaskTable.from_pddl("domain.pddl", "problems/")   # a task set: one domain, many problems
    kb = mymyr.datasets.KnowledgeBase(tasks, generalized=True, width=2) # spaces, their union, tuple graphs
    kb.state_spaces, kb.generalized_state_space, kb.tuple_graph(0, v)
    graphs = mymyr.datasets.tuple_graphs(space, width=1)         # the tuple graph of every vertex (CPU)

    mymyr.datasets.save(kb, "kb.npz"); kb = mymyr.datasets.load("kb.npz")   # files: arrays + JSON, no pickle
    pickle.dumps(space)                                          # pickles: the arrays, nothing generated again

    v = mymyr.datasets.action_values(space, discount=0.95)       # of a determinized() task: exact values over the
    v.state, v.action                                            # outcomes of its actions

On the device (CUDA builds; mymyr.cuda): ``device=`` a device ordinal or a mymyr.cuda.Context.

    space = mymyr.datasets.state_space(task, device=0)           # a mymyr.cuda.DeviceStateSpace
    a = space.arrays(framework="torch")                          # the same arrays, in device memory (zero-copy)
    host = space.to_host()                                       # the StateSpace above
    spaces = mymyr.datasets.state_spaces(table, device=0)        # every instance of a TaskTable, one pipeline
    spaces = mymyr.datasets.state_spaces(suite, device=0)        # a TaskSuite: one pipeline per domain, global order
    sampler = mymyr.datasets.StateSpaceSampler(spaces[0], seed=0)

Datasets for models store rows and encode them when a batch is loaded:

    rows = mymyr.datasets.StateRows.from_knowledge_base(kb)      # the rows and instances of every state; no graphs
    collate = mymyr.datasets.EncodingCollate(encoder)            # collate_fn: encodes the items of a batch
    loader = torch.utils.data.DataLoader(rows, batch_size=64, collate_fn=collate)

    pr = mymyr.datasets.plan_rows(task, plan_text)               # a plan's states, action labels, canonical indices
    rows = mymyr.datasets.StateRows.from_plans([pr, ...])        # labels: action, schema, binding, noop

Every applicable action is a transition, the goal distances
are computed backward from the goal states, remove_if_unsolvable (default True) drops the whole space when
the initial state cannot reach a goal, and a statically false goal gives no space at all. State ids are in
breadth-first discovery order with canonical successor order, independent of the thread count, and the device gives
the same ids and arrays. Every generation runs with the thread state detached.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, overload

from mymyr._core import Task, TaskHandle
from mymyr._core._datasets import (
    GeneralizedStateSpace,
    GenerationResult,
    KnowledgeBase,
    StateSpace,
    StateSpaceSampler,
    TupleGraph,
    generate,
    generate_many,
    sorted_by_size,
    tuple_graph,
    tuple_graphs,
)
from mymyr._core._datasets import state_space as _cpu_state_space
from mymyr._core._rl import TaskSuite, TaskTable
from mymyr.datasets._files import load, save
from mymyr.datasets._plans import PlanRows, plan_rows
from mymyr.datasets._rows import EncodedRows, EncodingCollate, StateRow, StateRows
from mymyr.datasets._values import ActionValues, action_values

if TYPE_CHECKING:
    from mymyr.cuda import Context, DeviceStateSpace


def _device_args(device: int | Context) -> dict[str, Context | int]:
    if isinstance(device, bool) or not isinstance(device, int):
        return {"ctx": device}
    return {"device": device}


def _cuda_module():
    try:
        from mymyr import cuda
    except ImportError as e:
        raise ValueError("mymyr: device= needs a CUDA build of mymyr (this one has no mymyr.cuda)") from e
    return cuda


Tasks = TaskSuite | TaskTable | Sequence[Task | TaskHandle]


def _table(tasks: Tasks) -> TaskSuite | TaskTable:
    """A table or suite of the tasks (a sequence: TaskSuite.group, global id i = tasks[i]; one domain: its table)."""
    return tasks if isinstance(tasks, (TaskSuite, TaskTable)) else TaskSuite.group(list(tasks))


def _tasks(tasks: Tasks) -> list[Task | TaskHandle]:
    return list(tasks.tasks) if isinstance(tasks, (TaskSuite, TaskTable)) else list(tasks)


@overload
def state_space(
    task: Task | TaskHandle,
    *,
    device: None = None,
    threads: int = 1,
    max_states: int | None = None,
    max_seconds: float | None = None,
    remove_if_unsolvable: bool = True,
    labels: bool = True,
) -> StateSpace | None: ...
@overload
def state_space(
    task: Task | TaskHandle,
    *,
    device: int | Context,
    threads: int = 1,
    max_states: int | None = None,
    max_seconds: float | None = None,
    remove_if_unsolvable: bool = True,
    labels: bool = True,
) -> DeviceStateSpace | None: ...
def state_space(
    task: Task | TaskHandle,
    *,
    device: int | Context | None = None,
    threads: int = 1,
    max_states: int | None = None,
    max_seconds: float | None = None,
    remove_if_unsolvable: bool = True,
    labels: bool = True,
) -> StateSpace | DeviceStateSpace | None:
    """The state space of a task, or None if the generation failed.

    device None: on the CPU (a StateSpace; threads: generation threads, default 1; 0: one per hardware thread).
    Otherwise a device ordinal or a mymyr.cuda.Context: on that device (a mymyr.cuda.DeviceStateSpace with the same ids
    and arrays, in device memory; threads: host threads for the host-side work, default 1; 0: one per hardware thread).

    Options: max_states (fail when the space has max(max_states, 1) states or more), max_seconds, remove_if_unsolvable
    (no space when the initial state cannot reach a goal), labels (keep (schema, binding) per transition).
    """
    if device is None:
        return _cpu_state_space(
            task,
            threads=threads,
            max_states=max_states,
            max_seconds=max_seconds,
            remove_if_unsolvable=remove_if_unsolvable,
            labels=labels,
        )
    return _cuda_module().state_space(
        task,
        **_device_args(device),
        threads=threads,
        max_states=max_states,
        max_seconds=max_seconds,
        remove_if_unsolvable=remove_if_unsolvable,
        labels=labels,
    )


@overload
def state_spaces(
    tasks: Tasks,
    *,
    device: None = None,
    threads: int = 1,
    max_states: int | None = None,
    max_seconds: float | None = None,
    remove_if_unsolvable: bool = True,
    labels: bool = True,
    wave_states: int | None = None,
    wave_instances: int | None = None,
) -> list[StateSpace | None]: ...
@overload
def state_spaces(
    tasks: Tasks,
    *,
    device: int | Context,
    threads: int = 1,
    max_states: int | None = None,
    max_seconds: float | None = None,
    remove_if_unsolvable: bool = True,
    labels: bool = True,
    wave_states: int | None = None,
    wave_instances: int | None = None,
) -> list[DeviceStateSpace | None]: ...
def state_spaces(
    tasks: Tasks,
    *,
    device: int | Context | None = None,
    threads: int = 1,
    max_states: int | None = None,
    max_seconds: float | None = None,
    remove_if_unsolvable: bool = True,
    labels: bool = True,
    wave_states: int | None = None,
    wave_instances: int | None = None,
) -> list[StateSpace | None] | list[DeviceStateSpace | None]:
    """The state spaces of many tasks (a TaskTable's or TaskSuite's instances, or a sequence of tasks), in input
    (global) order; None where the generation failed. Space i equals state_space(tasks[i], ...); over a suite its domain
    is suite.domain_of[i] and its labels carry that domain's schema ids.

    device None: the CPU instance pool (generate_many: one task per worker, `threads` workers, default 1; 0: one per
    hardware thread). Otherwise each domain's instances run in one device pipeline (mymyr.cuda.state_spaces; a sequence
    of tasks becomes TaskSuite.group(tasks)), the domains one after the other, admitted in waves of fewer than
    wave_states states (default 2^24) and at most wave_instances instances (default unlimited), which bound the device
    memory. Options as state_space().
    """
    if device is None:
        results = generate_many(
            _tasks(tasks),
            threads=threads,
            max_states=max_states,
            max_seconds=max_seconds,
            remove_if_unsolvable=remove_if_unsolvable,
            labels=labels,
        )
        return [r.space for r in results]
    return _cuda_module().state_spaces(
        _table(tasks),
        **_device_args(device),
        threads=threads,
        max_states=max_states,
        max_seconds=max_seconds,
        remove_if_unsolvable=remove_if_unsolvable,
        labels=labels,
        wave_states=wave_states,
        wave_instances=wave_instances,
    )


def generalized_state_space(
    tasks: Tasks,
    *,
    device: int | Context | None = None,
    threads: int = 1,
    sort_by_size: bool = True,
    max_states: int | None = None,
    max_seconds: float | None = None,
    remove_if_unsolvable: bool = True,
    labels: bool = True,
) -> GeneralizedStateSpace:
    """The generalized state space of tasks of one domain: each task's state space, failures skipped, sorted ascending
    by size (stable), then their disjoint union. device None: the CPU instance pool (`threads` workers, default 1; 0:
    one per hardware thread). Otherwise the spaces come from one device pipeline (mymyr.cuda.generate_state_spaces with
    host output); the graph is the same. A TaskSuite of several domains raises ValueError (one generalized space per
    domain: pass suite.tables[d])."""
    if isinstance(tasks, TaskSuite) and tasks.num_domains > 1:
        raise ValueError(
            f"mymyr: a generalized state space is of one domain; the suite has {tasks.num_domains} (pass suite.tables[d])"
        )
    if device is None:
        spaces = [
            s
            for s in state_spaces(
                tasks,
                threads=threads,
                max_states=max_states,
                max_seconds=max_seconds,
                remove_if_unsolvable=remove_if_unsolvable,
                labels=labels,
            )
            if s is not None
        ]
    else:
        results = _cuda_module().generate_state_spaces(
            _table(tasks),
            **_device_args(device),
            output="host",
            threads=threads,
            max_states=max_states,
            max_seconds=max_seconds,
            remove_if_unsolvable=remove_if_unsolvable,
            labels=labels,
        )
        spaces = [r.host for r in results if r.host is not None]
    if sort_by_size:
        spaces = sorted_by_size(spaces)
    return GeneralizedStateSpace(spaces)


__all__ = [
    "ActionValues",
    "action_values",
    "EncodedRows",
    "EncodingCollate",
    "GeneralizedStateSpace",
    "GenerationResult",
    "KnowledgeBase",
    "PlanRows",
    "StateRow",
    "StateRows",
    "StateSpace",
    "StateSpaceSampler",
    "TupleGraph",
    "generalized_state_space",
    "generate",
    "generate_many",
    "load",
    "plan_rows",
    "save",
    "sorted_by_size",
    "state_space",
    "state_spaces",
    "tuple_graph",
    "tuple_graphs",
]
