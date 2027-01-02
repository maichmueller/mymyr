"""Stable device grouping for the domain-scoped batches of a task suite."""

from __future__ import annotations

import threading
import weakref
from collections.abc import Mapping
from typing import Any

from mymyr._waits import capturing_on, first_upload, host_wait
from mymyr.encoding import _device as d
from mymyr.encoding._device_actions import action_states, actions_bound, bounded_actions
from mymyr.encoding._flat import listed

_metadata: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()
_lock = threading.Lock()


def _catalog(encoder: Any, device: Any) -> tuple:
    torch = d._torch()
    stream = torch.cuda.current_stream(device)
    capturing = capturing_on(device)
    with _lock:
        devices = _metadata.setdefault(encoder, {})
        if device not in devices:
            if capturing:
                raise d._error("warm the suite encoder before CUDA graph capture to upload its domain catalog")
            domain = first_upload(encoder.suite.domain_of, device, torch.int64)
            local = first_upload(encoder.suite.local_ids, device, torch.int32)
            ready = torch.cuda.Event()
            ready.record(stream)
            devices[device] = (domain, local, ready, set())
        domain, local, ready, streams = devices[device]
        if capturing:
            if stream.cuda_stream not in streams:
                raise d._error("warm the suite encoder on the capture stream before CUDA graph capture")
        else:
            stream.wait_event(ready)
            streams.add(stream.cuda_stream)
        return domain, local


def _input(value: Any, idx: Any, count: int, keep: list) -> Any:
    if value is None:
        return None
    if isinstance(value, (tuple, list)):
        taken = tuple(_input(v, idx, count, keep) for v in value)
        constants = getattr(value, "constants", None)
        if constants is None:
            return taken
        # the constant literals of the rows (GoalMasks, LayerMasks), on the rows' device
        c = d._constant_tensor(d._torch(), constants, "constants", idx.device)
        out = d._ConstantMasks(taken)
        out.constants = c if c.shape[0] == 1 and count != 1 else c[idx]
        return out
    torch = d._torch()
    value = d._cuda_tensor(torch, value, "per-row input", keep)
    if value.shape[0] == 1 and count != 1:
        return value
    return value[idx]


def _inputs(encoder: Any, inputs: Any, idx: Any, count: int, keep: list, live: Any = None) -> Any:
    """The rows `idx` of the inputs of the encoder's definition ({input handle or name: arrays}), part by part;
    ``live``: the first rows of `idx` that count (rows without padding of the others would not fit their arrays)."""
    if inputs is None:
        return None
    if not isinstance(inputs, Mapping):
        raise d._error(f"inputs must be a dict {{input handle or name: arrays}}, not {type(inputs).__name__}")
    return {key: _ragged_part(encoder, key, value, idx, count, keep, live)
            if isinstance(value, Mapping) and value.get("offsets") is not None
            else _input_part(value, idx, count, keep) for key, value in inputs.items()}


def _ragged_part(encoder: Any, key: Any, value: Mapping, idx: Any, count: int, keep: list, live: Any) -> dict:
    """The rows `idx` of an input of rows without padding, in arrays of as many rows (those past the new offsets
    are not read). A graph whose offsets are no range of the rows gets offsets that the encode refuses."""
    from mymyr._core import _encoding

    torch = d._torch()
    columns = {field for field, _ in d.layout_of(encoder).inputs[_encoding.definition_index(encoder, key, False)][3]}
    offsets = d._ints(torch, value["offsets"], "offsets", (count + 1,), keep)
    first, last = offsets[:-1][idx].to(torch.int64), offsets[1:][idx].to(torch.int64)
    out: dict = {}
    rows = None

    def take(x: Any) -> Any:
        nonlocal rows
        if isinstance(x, Mapping):
            return {name: take(part) for name, part in x.items()}
        if isinstance(x, (tuple, list)):
            return tuple(take(part) for part in x)
        if x is None:
            return None
        x = d._cuda_tensor(torch, x, "per-row input", keep)
        if rows is None:
            rows = _taken_rows(torch, first, last, x.shape[0], live)
        return x[rows[0]] if x.shape[0] else x

    for name, part in value.items():
        if name == "offsets":
            continue
        out[name] = _input(part, idx, count, keep) if name in {"count", "head", "first"} - columns else take(part)
    if rows is None:  # no column: any number of rows
        rows = _taken_rows(torch, first, last, None, live)
    out["offsets"] = rows[1]
    return out


def _taken_rows(torch: Any, first: Any, last: Any, total: int | None, live: Any) -> tuple:
    """The rows [first, last) of each graph one after the other as indices into `total` rows, and their offsets."""
    size = last - first
    bad = (first < 0) | (size < 0)
    if total is not None:
        bad |= last > total
    if live is not None:
        taken = torch.arange(first.shape[0], device=first.device) < live
        bad &= taken
        size = torch.where(taken, size, 0)
    ends = torch.where(bad, 0, size).cumsum(0)
    offsets = torch.cat((ends.new_zeros(1), ends))
    index = None
    if total:
        at = torch.arange(total, device=first.device)
        graph = torch.searchsorted(ends, at, right=True).clamp(max=max(first.shape[0] - 1, 0))
        index = (first[graph] + at - offsets[graph]).clamp(0, total - 1) if first.shape[0] else at
    # an offset past the rows or below the one before it: no range
    refused = torch.cat((bad.new_zeros(1), bad))
    return index, torch.where(refused, -1, offsets).clamp(max=0x7fffffff).to(torch.int32)


def _input_part(value: Any, idx: Any, count: int, keep: list) -> Any:
    from mymyr.encoding._spec import RowRing

    if isinstance(value, RowRing):
        return RowRing(_input_part(value.count, idx, count, keep), _input_part(value.head, idx, count, keep),
                       None if value.first is None else _input_part(value.first, idx, count, keep),
                       **{name: _input_part(f, idx, count, keep) for name, f in value.fields.items()})
    if isinstance(value, Mapping):
        return {name: _input_part(part, idx, count, keep) for name, part in value.items()}
    return _input(value, idx, count, keep)


def _definition(encoder: Any, inputs: Any, caps: Mapping, rows: int, device: Any, keep: list) -> tuple[list, tuple]:
    """The device arrays of a domain's definition inputs (``inputs``: its rows' share, by handle or name) and the
    capacities of its collections (``caps['collections']``: by name or handle, or in definition order)."""
    from mymyr._core import _encoding

    layout = d.layout_of(encoder)
    if not layout.inputs and not layout.collections:
        if inputs:
            raise d._error("inputs are given, but the encoder's schema binds no relation definition with inputs")
        return [], d._collection_capacities(caps, layout, encoder)
    ordered: list = [None] * len(layout.inputs)
    for key, value in (inputs or {}).items():
        k = _encoding.definition_index(encoder, key, False)
        if ordered[k] is not None:
            raise d._error(f"inputs gives the input '{layout.inputs[k][0]}' twice")
        ordered[k] = value
    given = caps.get("collections")
    if isinstance(given, Mapping):
        per: list = [None] * len(layout.collections)
        for key, value in given.items():
            per[_encoding.definition_index(encoder, key, True)] = value
        given = per
    collections = d._collection_capacities({} if given is None else {"collections": given}, layout, encoder)
    return d._spec_inputs(d._torch(), layout, ordered, rows, device, keep), collections


def _states(states: Any, idx: Any, table: Any, suite: Any) -> Any:
    rows = states[idx]
    if table.numeric_words:
        return d._torch().cat((rows[:, :table.words],
                               rows[:, suite.words:suite.words + table.numeric_words]), dim=1)
    return rows[:, :table.words]


def encode(encoder: Any, states: Any, task_ids: Any, *, derived: Any, goals: Any, actions: Any,
           subgoals: Any, history: Any, framework: Any, threads: Any, pool: Any, capacities: Any,
           drop_noops: bool = False, witness_pruning: bool = False, inputs: Any = None,
           previous: Any = None, previous_derived: Any = None) -> Any:
    from mymyr import rl
    from mymyr.encoding._flat import split_successors
    from mymyr.encoding._suite import SuiteBatch
    from mymyr.rl.torch._observation import _action_rows
    from mymyr.rl.torch._ops import _stream

    torch = d._torch()
    if pool is not None or framework not in (None, "torch", "pytorch"):
        raise d._error("device suites need torch output and no host thread pool")
    for part_encoder in encoder.encoders:
        if part_encoder.options["horizon_mode"] is not None:
            raise d._error(f"device suites encode single states; {type(part_encoder).__name__} takes host rows, or a "
                           "domain's device rows with suite_encoder.encoders[d]")
    for name, wanted in (("drop_noops", drop_noops), ("witness_pruning", witness_pruning)):
        if wanted and actions is not True:
            raise d._error(f"{name} needs actions=True")
    if capacities is not None and isinstance(actions, Mapping) and actions:
        raise d._error("device suite capacity calls do not accept given per-domain expansions; use actions=True")
    if task_ids is None:
        raise d._error("a suite needs task_ids, one per row")
    keep: list = []
    states = d._words(torch, d._cuda_tensor(torch, states, "states", keep), "states")
    ids = d._cuda_tensor(torch, task_ids, "task_ids", keep)
    n, device = states.shape[0], states.device
    if ids.dtype != torch.int32 or ids.shape != (n,) or ids.device != device:
        raise d._error("suite task_ids must be int32 [N] on the states' device")
    if previous is not None:
        previous = d._words(torch, d._cuda_tensor(torch, previous, "previous", keep), "previous")
        if previous.shape != states.shape or previous.device != device:
            raise d._error("'previous' must have the shape of 'states', on their device")
    suite = encoder.suite
    if n and not len(suite):
        raise d._error("a nonempty batch needs instances in its suite")
    catalog, local_ids = _catalog(encoder, device)
    valid = (ids >= 0) & (ids < len(suite))
    safe = torch.where(valid, ids, 0).to(torch.int64)
    domain = catalog[safe] if len(suite) else torch.empty(n, dtype=torch.int64, device=device)
    local = torch.where(valid, local_ids[safe], -1) if len(suite) else ids
    one_hot = (domain[:, None] == torch.arange(suite.num_domains, device=device)).to(torch.int64)
    within = one_hot.cumsum(0)
    counts = one_hot.sum(0)
    index = (within - 1).gather(1, domain[:, None]).reshape(-1) if suite.num_domains else domain
    starts = counts.cumsum(0) - counts
    order = torch.empty(n, dtype=torch.int64, device=device)
    row = torch.arange(n, device=device)
    order.scatter_(0, starts[domain] + index, row)
    given = actions if isinstance(actions, Mapping) else {}
    if set(given) - set(range(suite.num_domains)):
        raise d._error("actions name a domain outside the suite")
    if capacities is None:
        if capturing_on(device):
            raise d._error("device suite encoding under CUDA graph capture needs capacities")
        # Only a multi-domain batch's counts cross the device boundary; the permutation and row data stay resident.
        if suite.num_domains == 1:
            sizes = [n]
        else:
            host_wait("encode without capacities", "the rows of each domain", counts)
            sizes = counts.cpu().tolist()
    else:
        missing = {k for k in range(suite.num_domains) if capacities.get(k) is None}
        if missing:
            raise d._error(f"capacities has no entry for domain {min(missing)}; device capacity calls need every domain")
        sizes = None
    batches, rows, expansions = {}, {}, {}
    offset = 0
    for k, (table, part_encoder) in enumerate(zip(suite.tables, encoder.encoders, strict=True)):
        if sizes is not None:
            count = sizes[k]
            if not count:
                continue
            idx = order[offset:offset + count]
            offset += count
            live = None
            caps = None
        else:
            given_caps, successors = split_successors(capacities[k])
            if successors is not None and actions is not True:
                raise d._error("capacities['successors'] bounds the expansion of actions=True")
            caps = d._capacities(given_caps, d.layout_of(part_encoder))
            if caps[0] < n:
                raise d._error("each domain's graph capacity must cover all input rows")
            live = counts[k:k + 1].clone()
            idx = order[(starts[k] + row).clamp(max=n - 1)] if n else order
        rows[k] = idx if live is None else torch.where(row < live, idx, -1)
        part = _states(states, idx, table, suite)
        part_ids = local[idx].contiguous()
        if live is not None:
            mask = row < live
            part = torch.where(mask[:, None], part, 0)
            part_ids = torch.where(mask, part_ids, 0)
        before = None if previous is None else _states(previous, idx, table, suite)
        if before is not None and live is not None:
            before = torch.where(mask[:, None], before, 0)
        exp = given.get(k)
        if exp is None and actions is True:
            if live is None:
                from mymyr._core import _cuda

                _cuda._check_async_expansion(table._action_table, part.shape[0], device.index, _stream(device),
                                             witness_pruning)
                exp = listed(table, rl.expand(table._action_table, action_states(part_encoder, part, part_ids),
                                              part_ids, framework="torch", stream=_stream(device),
                                              drop_noops=drop_noops, witness_pruning=witness_pruning))
            else:
                exp = bounded_actions(part_encoder, part, part_ids, actions_bound(part_encoder, given_caps),
                                      successors=successors, live=live, drop_noops=drop_noops,
                                      witness_pruning=witness_pruning)
        if exp is not None:
            expansions[k] = exp
        per_row = [_input(v, idx, n, keep) for v in (derived, goals, subgoals, history, previous_derived)]
        taken = _inputs(part_encoder, inputs, idx, n, keep, live)
        if live is None:
            kwargs = dict(derived=per_row[0], goals=per_row[1], actions=exp, subgoals=per_row[2], history=per_row[3],
                          inputs=taken, framework=framework, previous=before, previous_derived=per_row[4])
            batches[k] = part_encoder.encode(part, part_ids, threads=threads,
                                             **{name: value for name, value in kwargs.items() if value is not None})
        else:
            d._need_previous(part_encoder, before is not None, per_row[4] is not None)
            checked = d._Rows(torch, part, part_ids, *per_row[:4], before, per_row[4])
            if exp is not None:
                from mymyr.encoding._device_horizon import bind_actions
                bind_actions(part_encoder, checked, exp)
            # the definition's inputs of the domain's rows: the live rows' inputs at the front, like their states
            spec_inputs, collections = _definition(part_encoder, taken, given_caps, n, device, keep)
            arrays = d._encode_rows(part_encoder, checked, caps, keep, graph_count=live, inputs=spec_inputs,
                                    collections=collections)
            batches[k] = d.DeviceFlatBatch(part_encoder, arrays, exact=False)
            batches[k]._device_graphs = live
        if actions is True:
            batches[k]._action_rows = _action_rows(exp, device, drop_noops)
    d._retain(torch, [encoder, *keep, *expansions.values()], device)
    return SuiteBatch(batches, domain.to(torch.int32), index.to(torch.int32), rows, ids, expansions)
