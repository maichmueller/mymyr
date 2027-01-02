"""Bounded observation-action expansions in the encoder's stream order."""

from __future__ import annotations

import threading
import weakref
from typing import Any

from mymyr._waits import capturing_on, first_upload
from mymyr.encoding import _device as d

_narrowest: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()
_widths: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()
_tables: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()
_lock = threading.Lock()


def table_of(encoder: Any) -> Any:
    """The TaskTable of the encoder, one object per encoder: the table of an encoder over a single Task is made once,
    so that the device expansions of every call (and every captured replay) share its device context."""
    from mymyr import rl

    with _lock:
        table = _tables.get(encoder)
        if table is None:
            table = _tables[encoder] = rl.as_table(encoder.table)
    return table


def _narrowest_instance(encoder: Any, table: Any) -> int:
    """The atom words of the instance of the encoder's table that has the fewest."""
    with _lock:
        words = _narrowest.get(encoder)
        if words is None:
            words = _narrowest[encoder] = min(table.instance_words, default=table.words)
    return words


def action_states(encoder: Any, states: Any, ids: Any) -> Any:
    """The rows with the words beyond each instance's atom width cleared, which the expansion requires of its padded
    input; only the numeric words of a numeric table, which follow its atom words, stay. Rows that no instance is
    narrower than have no padding and are returned as they are."""
    torch = d._torch()
    table, device = table_of(encoder), states.device
    width = states.shape[1]
    atoms = min(width, table.words) if table.numeric else width  # the columns that hold no numbers
    if not len(table) or atoms <= _narrowest_instance(encoder, table):
        return states.contiguous()
    if device.type == "cpu":
        column = torch.arange(width)
        own = column < _own_words(torch.tensor(table.instance_words), ids, states.shape[0])
        return torch.where(own | (column >= atoms), states, 0)
    stream = torch.cuda.current_stream(device)
    capturing = capturing_on(device)
    with _lock:
        devices = _widths.setdefault(encoder, {})
        if device not in devices:
            if capturing:
                raise d._error("warm action observations on the capture stream before CUDA graph capture")
            words = first_upload(table.instance_words, device, torch.int64)
            ready = torch.cuda.Event()
            ready.record(stream)
            devices[device] = words, ready, set()
        words, ready, streams = devices[device]
        if capturing:
            if stream.cuda_stream not in streams:
                raise d._error("warm action observations on the capture stream before CUDA graph capture")
        else:
            stream.wait_event(ready)
            streams.add(stream.cuda_stream)
    column = torch.arange(width, device=device)
    own = column < _own_words(words, ids, states.shape[0])
    return torch.where(own | (column >= atoms), states, 0)


def _own_words(words: Any, ids: Any, rows: int) -> Any:
    """The atom words [N, 1] of each row's instance (of instance 0 for an id outside the table)."""
    torch = d._torch()
    if ids is None:
        local = torch.zeros(rows, dtype=torch.int64, device=words.device)
    else:
        local = torch.where((ids >= 0) & (ids < words.shape[0]), ids, 0).to(torch.int64)
    return words[local, None]


def bounded_actions(encoder: Any, states: Any, ids: Any, capacity: int, *, successors: int | None = None,
                    live: Any = None, hashes: bool = False, noops: bool = False, drop_noops: bool = False,
                    witness_pruning: bool = False) -> Any:
    """Expand labels into caller-sized arrays on the device of ``states``, retaining the overflow and invalid-input
    flags.

    ``capacity`` bounds the encoded actions (``actions_bound`` of the encoding's capacities): the arrays have
    ``action_capacity(encoder, capacity)`` rows, as many as those can stand for. ``successors`` bounds the successors
    before ``drop_noops`` drops the no-op rows (default: the rows of the arrays), so that the arrays bound the kept rows
    only. Status bit 0 reports more successors than ``successors`` or more kept rows than the arrays have, bit 1 an
    invalid row (with bit 2: a successor's numeric value is not an int32). ``hashes``, ``noops`` and ``drop_noops`` add
    ``succ_hash``, ``noop`` and ``index`` (None when absent), digested while each successor is built. ``succ`` holds the
    successor rows if the encoder's definition reads the states that the actions lead to (else None). Every array is
    zero past the kept rows (``offsets[N]``; with ``live``, the rows of the first ``live`` states). ``labels`` is the
    block that ``parent``, ``schema`` and ``index`` are rows of (without ``live``). ``witness_pruning`` is
    ``rl.expand``'s; the order is always canonical, as an encoding needs it.
    """
    from types import SimpleNamespace
    from mymyr import rl
    from mymyr.rl.torch._ops import _stream

    torch = d._torch()
    table, device = table_of(encoder)._action_table, states.device  # (probabilistic: the actions alone)
    states = action_states(encoder, states, ids)
    rows = action_capacity(encoder, capacity)
    work = expansion_rows(encoder, capacity, successors, drop_noops)
    after = d.layout_of(encoder).reads_after
    if device.type == "cpu":
        return _bounded_on_host(table, states, ids, rows, work, live, after=after, hashes=hashes, noops=noops,
                                drop_noops=drop_noops, witness_pruning=witness_pruning)
    width = max(rows, work)
    opts = dict(dtype=torch.int32, device=device)
    # parent, schema and index in one block, so that one operation zeroes the padding the drop's compaction writes
    # past the kept rows (-1; their kept values are not negative)
    labels = torch.zeros((3 if drop_noops else 2, width), **opts)
    row_words = table.words + table.numeric_words
    x = SimpleNamespace(succ=torch.zeros((width, row_words), dtype=torch.int64, device=device) if after else None,
                        parent=labels[0], schema=labels[1], labels=labels,
                        binding=torch.zeros((width, table.label_width), **opts),
                        offsets=torch.zeros(states.shape[0] + 1, **opts), status=torch.zeros(1, **opts),
                        succ_hash=torch.zeros(width, dtype=torch.int64, device=device) if hashes else None,
                        noop=torch.zeros(width, dtype=torch.bool, device=device) if noops or drop_noops else None,
                        index=labels[2] if drop_noops else None)
    names = ("succ", "schema", "binding", "parent", "succ_hash", "noop", "index")
    if len(table):
        from mymyr._core import _cuda

        _cuda._check_async_expansion(table, states.shape[0], device.index, _stream(device), witness_pruning)
        into = {name: None if getattr(x, name) is None else getattr(x, name)[:work] for name in names}
        result = rl.expand_into(table, states, ids, offsets=x.offsets, status=x.status, stream=_stream(device),
                                drop_noops=drop_noops, witness_pruning=witness_pruning, **into,
                                row_count=None if live is None else live.clamp(0, states.shape[0]).to(torch.int32))
        x._workspace = result.get("_workspace")
        total = x.offsets[-1:] if live is None else x.offsets.gather(0, live)
        if work > rows:
            x.status = x.status | (total > rows).to(torch.int32)
        if live is not None:
            # the rows of the states past `live` are not the observation's
            x.offsets = torch.where(torch.arange(states.shape[0] + 1, device=device) <= live, x.offsets, total)
            used = torch.arange(rows, device=device) < total
            for name in names:
                array = getattr(x, name)
                if array is not None:
                    mask = used if array.ndim == 1 else used[:, None]
                    setattr(x, name, torch.where(mask, array[:rows], False if array.dtype == torch.bool else 0))
        elif drop_noops:
            # the expansion writes the rows below its total only; the compaction pads the rows past the kept ones
            # (labels -1, digests and flags 0)
            labels.clamp_(min=0)
            used = (torch.arange(rows, device=device) < total)[:, None]
            x.binding = torch.where(used, x.binding[:rows], 0)
            if after:
                x.succ = torch.where(used, x.succ[:rows], 0)
    if width > rows:
        # a contiguous block of the rows, as wide as the arrays (the working rows past them are scratch)
        labels = labels[:, :rows].contiguous()
        if live is None:
            x.parent, x.schema = labels[0], labels[1]
            x.index = labels[2] if drop_noops else None
    for name in names:
        if getattr(x, name) is not None and getattr(x, name).shape[0] != rows:
            setattr(x, name, getattr(x, name)[:rows])
    x.labels = labels
    return x


def _bounded_on_host(table: Any, states: Any, ids: Any, rows: int, work: int, live: Any, *, after: bool,
                     noops: bool, drop_noops: bool, **options: Any) -> Any:
    """:func:`bounded_actions` of rows in host memory: an exact expansion in arrays of ``rows`` rows."""
    from types import SimpleNamespace

    from mymyr import rl
    from mymyr.rl.torch._observation import _tensor

    torch = d._torch()
    if states.dtype != torch.int64 or states.ndim != 2 or states.shape[1] < max(table.instance_words, default=0):
        raise d._error(f"the rows to expand are int64 [N, {table.words}], not {states.dtype} {list(states.shape)}")
    if ids is None and len(table) > 1 and states.shape[0]:
        raise d._error("task_ids are required for a table of several instances")
    if ids is not None and (ids.dtype != torch.int32 or ids.shape != states.shape[:1]):
        raise d._error(f"'task_ids' must be int32 [{states.shape[0]}], one per row, not {ids.dtype} {list(ids.shape)}")
    n = states.shape[0]
    present = n if live is None else min(max(int(live), 0), n)
    labels = torch.zeros((3 if drop_noops else 2, rows), dtype=torch.int32)
    row_words = table.words + table.numeric_words
    x = SimpleNamespace(succ=torch.zeros((rows, row_words), dtype=torch.int64) if after else None,
                        parent=labels[0], schema=labels[1], labels=labels,
                        binding=torch.zeros((rows, table.label_width), dtype=torch.int32),
                        offsets=torch.zeros(n + 1, dtype=torch.int32), status=torch.zeros(1, dtype=torch.int32),
                        succ_hash=torch.zeros(rows, dtype=torch.int64) if options["hashes"] else None,
                        noop=torch.zeros(rows, dtype=torch.bool) if noops or drop_noops else None,
                        index=labels[2] if drop_noops else None)
    try:
        exact = rl.expand(table, states[:present], None if ids is None else ids[:present], noops=noops,
                          drop_noops=drop_noops, **options)
    except ValueError:  # the arrays are checked: a state or a task id
        x.status[0] = 2
        return x
    except OverflowError:  # a successor's numeric value is not an int32
        x.status[0] = 6
        return x
    total = int(exact.total)
    x.status[0] = int(int(exact.generated) > work or total > rows)
    x.offsets[:present + 1] = _tensor(exact.offsets, states.device)
    x.offsets[present + 1:] = total
    kept = min(total, rows)
    for name in ("succ", "parent", "schema", "binding", "succ_hash", "noop", "index"):
        if getattr(x, name) is not None:
            getattr(x, name)[:kept] = _tensor(getattr(exact, name), states.device)[:kept]
    return x


_costs: weakref.WeakKeyDictionary[Any, tuple[bool, int, int, int]] = weakref.WeakKeyDictionary()


def _action_costs(encoder: Any) -> tuple[bool, int, int, int]:
    """What the expansion rows of an encoder with a definition take of its batch's capacities: whether some are nodes,
    the fewest arguments of those that are only tuples (0: none is), the actions without parameters of a graph that are
    neither, and the most rows that one node or tuple stands for."""
    costs = _costs.get(encoder)
    if costs is None:
        costs = _costs[encoder] = encoder._action_costs(table_of(encoder).schema_arities)
    return costs


def actions_bound(encoder: Any, capacities: Any) -> int:
    """The most encoded actions that a batch of these capacities holds: an entity each, or, for actions without nodes,
    the arguments over those of the narrowest action relation, and one for each graph and action relation without
    arguments (``nullary='omit'`` leaves its tuples out of the encoding, not out of the expansion). Actions that a
    definition reads into neither nodes nor relations take no room: they count as those that are nodes and those that
    are tuples of one argument do."""
    if encoder.custom:
        nodes, narrowest, per_graph, _ = _action_costs(encoder)
        return min(0x7fffffff, (int(capacities.get("entities", 0)) if nodes else 0)
                   + (int(capacities.get("args", 0)) // narrowest if narrowest else 0)
                   + int(capacities["graphs"]) * per_graph)
    nodes = encoder.options["nodes"]
    if nodes is None or "action" in nodes:
        return int(capacities.get("entities", 0))
    arities = [encoder.relation_arities[r] if r >= 0 else 0 for r in set(encoder.schema_relations)]
    narrowest = min((arity for arity in arities if arity), default=0)
    return min(0x7fffffff, (int(capacities.get("args", 0)) // narrowest if narrowest else 0)
               + int(capacities["graphs"]) * arities.count(0))


def action_capacity(encoder: Any, actions: int) -> int:
    """The expansion rows that ``actions`` encoded actions of ``encoder`` can stand for: split schemas can yield
    several expansion rows for one encoded action."""
    if encoder.custom:
        return min(0x7fffffff, actions * _action_costs(encoder)[3])
    from collections import Counter

    multiplicity = max(Counter(encoder.schema_relations).values(), default=1)
    return min(0x7fffffff, actions * multiplicity)


def successors_capacity(value: Any) -> int | None:
    """The capacity ``successors`` of an expansion as an int (None: the default of :func:`expansion_rows`)."""
    if value is None:
        return None
    if isinstance(value, bool) or not hasattr(value, "__index__") or not 0 <= value.__index__() <= 0x7fffffff:
        raise d._error(f"the successors capacity must be an int in [0, 2**31 - 1], not {value!r}")
    return value.__index__()


def expansion_rows(encoder: Any, actions: int, successors: int | None, drop_noops: bool) -> int:
    """The successors a bounded expansion has room for before it drops no-op rows: ``successors`` (default: the
    ``action_capacity`` of the encoded actions; at most 2**31 - 1, the rows an expansion indexes); without the drop
    the kept rows are all successors, so the action capacity bounds them as well. With the drop a device holds that
    many working rows twice (the labels, digests and flags, and the compaction's copy of them): about
    ``38 + 8 * label_width`` bytes a successor."""
    rows, successors = action_capacity(encoder, actions), successors_capacity(successors)
    if successors is None:
        return rows
    return successors if drop_noops else min(rows, successors)


def bound_status(encoder: Any, expansion: Any, actions: int, successors: int | None, drop_noops: bool) -> int:
    """The status word bit 0 that ``bounded_actions`` reports for the host expansion ``expansion`` of the same rows:
    more successors than ``expansion_rows`` or more kept rows than ``action_capacity``."""
    work = expansion_rows(encoder, actions, successors, drop_noops)
    return int(int(expansion.generated) > work or int(expansion.total) > action_capacity(encoder, actions))


def framework_of(batch: Any) -> str:
    """The framework of the arrays of a host FlatBatch: "torch", "jax" or "numpy" (also for mymyr.DLArray)."""
    module = type(batch.task_ids).__module__.split(".")[0]
    return {"torch": "torch", "jax": "jax", "jaxlib": "jax"}.get(module, "numpy")


def overflowed(batch: Any) -> Any:
    """``batch`` (a host FlatBatch encoded with capacities) as a batch whose bounded expansion overflowed: all arrays
    and sizes zero (each collection's too), ``capacity_overflow`` set, as a device reports it (its encoding does not
    run on such rows). A definition's size words say the same: zero sizes and the status of the overflow flags."""
    import numpy as np

    from mymyr._core._encoding import FlatBatch

    arrays = {name: np.zeros_like(value) if isinstance(value, np.ndarray) else value
              for name, value in batch.as_dict("numpy").items()}
    sizes = {name: value if isinstance(value, bool) else dict.fromkeys(value, 0) if isinstance(value, dict) else 0
             for name, value in batch.sizes.items()}
    sizes.update(overflow=True, capacity_overflow=True)
    if "sizes" in arrays:  # the size words of a definition's batch: word 5 is its status
        arrays["sizes"][5] = (d._OVERFLOW_CAPACITY | (d._OVERFLOW_INDEX if sizes.get("index_overflow") else 0)
                              | (d._OVERFLOW_INPUT if sizes.get("invalid_input") else 0))
    return FlatBatch.from_arrays(batch.schema, arrays, sizes=sizes, framework=framework_of(batch))
