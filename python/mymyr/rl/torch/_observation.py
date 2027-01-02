"""The encoded observations of a BatchedEnv: its rows through FlatRelationEncoders (a SimpleEncoder is one), on the
environments' device."""

import weakref
from collections.abc import Mapping, Sequence
from typing import Any, NamedTuple, Optional

import numpy as np
import torch
from torch import Tensor

from mymyr import rl
from mymyr._core import _rl
from mymyr._core._encoding import FlatRelationEncoder
from mymyr._waits import as_tensor, first_upload, host_wait, to_device
from mymyr.encoding import _device
from mymyr.encoding._actions import _ACTION_ROLE
from mymyr.encoding._flat import check_action_rows, listed
from mymyr.encoding._metadata import _node_items
from mymyr.rl._actions import ActionRows

__all__ = ["ActionRows", "SuiteObservation"]


class _Reached(NamedTuple):
    """The rows of an expansion (:class:`ActionRows`) with the states they lead to."""

    parent: Any
    schema: Any
    binding: Any
    offsets: Any
    succ_hash: Any
    noop: Any
    index: Any
    status: Any
    succ: Any


def _tensor(value: Any, device: torch.device) -> Tensor:
    """An expansion array as a torch tensor on ``device`` (a uint64 host array as its int64 bit pattern)."""
    if not isinstance(value, Tensor):
        array = np.asarray(value)
        if array.dtype == np.uint64:
            array = array.view(np.int64)
        value = as_tensor(np.ascontiguousarray(array))
    return to_device("an observation without capacities", "an expansion", value, device)


def _action_rows(x: Any, device: torch.device, drop: bool, rows: Optional[int] = None, status: int = 0) -> ActionRows:
    """The rows of an expansion (host or device) or of ``bounded_actions``; ``rows`` pads (or cuts) the row arrays of
    an exact expansion to that many rows, zero past its own."""

    def take(name: str) -> Optional[Tensor]:
        array = getattr(x, name)
        if array is None:
            return None
        array = _tensor(array, device)
        if rows is None:
            return array
        out = array.new_zeros((rows, *array.shape[1:]))
        n = min(rows, array.shape[0])
        out[:n] = array[:n]
        return out

    given = getattr(x, "status", None)
    if given is None:
        given = torch.full((1,), status, dtype=torch.int32, device=device)
    return ActionRows(*(take(name) for name in ("parent", "schema", "binding")), _tensor(x.offsets, device),
                      *(take(name) for name in ("succ_hash", "noop")), take("index") if drop else None, given)


class SuiteObservation(NamedTuple):
    """The encoding of the N rows of environments over a TaskSuite of several domains: one batch per domain, since
    each domain has a relation catalog of its own.

    - ``batches[d]``: the batch of domain ``d``'s rows, in row order (graph k is the k-th row of domain d); its
      ``task_ids`` are the domain's instance numbers (``suite.local_ids``). On a device every batch has the graph
      capacity N: ``device_graphs`` counts the domain's rows (``num_graphs`` reads it), the per-graph arrays are zero
      past them. On the CPU a batch has the domain's rows exactly (possibly none).
    - ``domain``: int32 [N], the domain of each row.
    - ``index``: int32 [N], the graph of each row in its domain's batch: row i is graph ``index[i]`` of
      ``batches[domain[i]]``.
    """

    batches: tuple
    domain: Tensor
    index: Tensor

    @property
    def nbytes_by_array(self) -> dict[str, int]:
        """Payload bytes of domain batches and row mappings, including capacity and device counters; never waits.
        Names are ``batches.<domain>.<array>``, ``domain`` and ``index``. Aliases are counted by name."""
        out = {f"batches.{d}.{name}": size for d, batch in enumerate(self.batches)
               for name, size in batch.nbytes_by_array.items()}
        out.update(domain=int(self.domain.nbytes), index=int(self.index.nbytes))
        return out

    @property
    def nbytes(self) -> int:
        """The sum of ``nbytes_by_array``; excludes allocator overhead, inputs, schema and scratch."""
        return sum(self.nbytes_by_array.values())


def _encoders(observation: Any) -> list:
    """The encoders of ``observation``: one encoder, a sequence of encoders (one per domain) or an object with an
    ``encoders`` sequence (a suite encoder)."""
    if hasattr(observation, "encoders"):
        observation = observation.encoders
    if isinstance(observation, (list, tuple)):
        return list(observation)
    return [observation]


def _capacities(value: Any, domains: int, rows: int) -> tuple[Optional[list[dict]], list[Optional[int]]]:
    """Per encoder the capacities dict with ``graphs`` (default: the rows), or None (exact encodings), and the
    ``successors`` capacity of its action expansion (None: the default)."""
    if value is None:
        return None, [None] * domains
    if isinstance(value, Mapping):
        value = [value] * domains
    elif not isinstance(value, Sequence) or isinstance(value, str) or len(value) != domains:
        raise ValueError(f"mymyr: obs_capacities must be a dict or a sequence of {domains} dicts (one per domain)")
    from mymyr.encoding._device_actions import successors_capacity

    caps, successors = [], []
    for item in value:
        if not isinstance(item, Mapping):
            raise ValueError("mymyr: obs_capacities must be a dict or a sequence of dicts, one per domain")
        item = dict(item)
        successors.append(successors_capacity(item.pop("successors", None)))
        caps.append({"graphs": rows, **item})
        if caps[-1]["graphs"] < rows:
            raise ValueError(f"mymyr: obs_capacities['graphs'] must be at least the number of environments ({rows})")
    return caps, successors


class Observer:
    """Encodes rows of a BatchedEnv (states, task ids and goal masks of its layout) with the environment's encoders.

    Over a table (or a suite of one domain) the rows are one batch. Over a suite of several domains a device groups the
    rows by domain with torch operations into buffers of its own (fixed addresses, so the grouping captures into CUDA
    graphs) and encodes each domain's rows as the live rows of a device ring: the batch has the graph capacity N and a
    device count of graphs, and nothing waits for the device. On the CPU the rows are grouped on the host.
    """

    def __init__(self, env: Any, observation: Any, capacities: Any, actions: bool, drop_noops: bool = False) -> None:
        table = env.core.table
        n = env.num_envs
        self.device = env.device
        self.suite = table if isinstance(table, _rl.TaskSuite) and table.num_domains > 1 else None
        tables = list(self.suite.tables) if self.suite is not None else [_table_of(table)]
        encoders = _encoders(observation)
        if len(encoders) != len(tables):
            raise ValueError(f"mymyr: observation needs {len(tables)} encoders, one per domain of the environments' "
                             f"{'suite' if self.suite is not None else 'table'}, got {len(encoders)}")
        for d, (encoder, t) in enumerate(zip(encoders, tables, strict=True)):
            if not isinstance(encoder, FlatRelationEncoder):
                raise TypeError(f"mymyr: observation must be a FlatRelationEncoder or a SimpleEncoder (or one per "
                                f"domain), not {type(encoder).__name__}")
            if encoder.table_fingerprint != t.fingerprint:
                where = f"domain {d} of the suite" if self.suite is not None else "the environments' table"
                raise ValueError(f"mymyr: observation: encoder {d} encodes another table than {where} (encode the "
                                 "table the environments run on)")
        self.encoders = encoders
        self.tables = tables
        # what the exact expansions run on: the environments' own table, whose device context they share
        self.sources = tables if self.suite is not None else [_source_of(table)]
        self.capacities, self.successors = _capacities(capacities, len(encoders), n)
        # the size words of each batch of an observation (exact encodings have none)
        self.size_widths = () if self.capacities is None else tuple(_device.size_width(e) for e in encoders)
        self.actions = bool(actions)
        self.drop_noops = bool(drop_noops)
        self.witness = False  # witness pruning of the action rows
        if self.actions:
            order = env._expansion_order()  # the rows are the environment's actions
            if not order["canonical_order"]:
                raise ValueError("mymyr: obs_actions lists the actions in canonical order, which is not the index order "
                                 "of environments with canonical_order=False: leave canonical_order=True, or take "
                                 "labels (actions='label')")
            self.witness = order["witness_pruning"]
        if self.drop_noops and not self.actions:
            raise ValueError("mymyr: obs_drop_noops needs obs_actions=True")
        if not self.actions and any(s is not None for s in self.successors):
            raise ValueError("mymyr: obs_capacities['successors'] bounds the expansion of obs_actions=True")
        # probabilistic: the actions are listed without the states they lead to, which chance decides
        self.chance = [bool(t.probabilistic) for t in tables]
        if self.actions:
            for e, t in zip(encoders, tables, strict=True):
                check_action_rows(e, t, self.drop_noops)
            self.sources = [rl.as_table(source)._action_table if chance else source
                            for source, chance in zip(self.sources, self.chance, strict=True)]
        self.goals = [e.reads_goals for e in encoders]
        # the observations list targets (and so carry action_visited with visited tables)
        self.has_targets = self.actions and not any(self.chance) and all(e.has_targets for e in encoders)
        self._implicit = [bool(e.schema.implicit_entities) for e in encoders]
        if self.actions:
            for e in encoders:
                if not e.reads_actions:
                    raise ValueError("mymyr: obs_actions needs an encoder that reads the actions (include_actions=True)")
        # the most encoded actions of each batch, which bound its expansion rows
        from mymyr.encoding._device_actions import actions_bound

        self._action_bounds = [actions_bound(e, c) for e, c in zip(encoders, self.capacities, strict=True)
                               ] if self.actions and self.capacities is not None else []
        # the encoders with relation definitions encode through mymyr::encode_flat_v2 with the providers' arrays (on a
        # device, and on the CPU under torch.compile), at fixed shapes: what a traced call needs is made here
        self.custom = [bool(e.custom) for e in encoders]
        # the inputs of each domain's encoder: its rows are encoded with these of the providers' arrays
        from mymyr.rl._inputs import declared_inputs

        self._declared = [declared_inputs(e) for e in encoders]
        self._reads_previous = [bool(e.reads_previous) for e in encoders]
        self._reads_after = [_device.layout_of(e).reads_after if e.custom else False for e in encoders]
        # warm() encodes the rows of the environment with its providers
        self._env = weakref.ref(env) if self.actions or any(self.custom) else None
        if any(self.custom) and self.capacities is not None:
            from mymyr.encoding import _call
            from mymyr.rl.torch import _ops

            self._calls = [_call.template(e) if c else None for e, c in zip(encoders, self.custom, strict=True)]
            self._call_templates = [_device.DeviceFlatBatch._call_template(e) if c else None
                                    for e, c in zip(encoders, self.custom, strict=True)]
            self._call_capacities = [
                list(_call.capacities_of(e, {k: v for k, v in caps.items() if k not in ("graphs", "successors")}))
                if c else None for e, c, caps in zip(encoders, self.custom, self.capacities, strict=True)]
            self._call_handles = [_ops._register_owned(e) if c else None
                                  for e, c in zip(encoders, self.custom, strict=True)]
        if self.device.type == "cuda":
            for k, e in enumerate(encoders):
                layout = _device.layout_of(e)  # refuses schemas the device does not encode
                if self.capacities is not None:
                    _device._capacities(self.capacities[k], layout)
            if self.capacities is not None and self.suite is None:
                from mymyr.rl.torch import _ops

                # what a traced encoding needs, made eagerly: torch.compile traces the op and the batch only
                self.handles = [_ops._register_owned(e) for e in encoders]
                self._templates = [_device.DeviceFlatBatch._template(e) for e in encoders]
                # graphs, entities, args, targets, history and numeric: the op's capacity arguments, in its order
                self._op_capacities = [_device._capacities(c, _device.layout_of(e))
                                       for c, e in zip(self.capacities, encoders, strict=True)]
                if self.actions:
                    from mymyr._core import _cuda
                    from mymyr.encoding._device_actions import table_of

                    # the expansion of a traced observation runs on the encoder's own table (one device context for
                    # every call and replay), which needs asynchronous expansion
                    for e in encoders:
                        _cuda._check_async_expansion(table_of(e)._action_table, n, self.device.index,
                                                     _ops._stream(self.device), self.witness)
            if self.suite is not None and self.capacities is not None:
                self._suite_buffers(env)
        if self.suite is not None:
            domain_of = np.asarray(self.suite.domain_of, np.int32)
            local = np.asarray(self.suite.local_ids, np.int32)
            self._domain_of = first_upload(domain_of, self.device)
            self._local_ids = first_upload(local, self.device)
            self._domains = torch.arange(len(encoders), dtype=torch.int64, device=self.device)

    def warm(self, rows: int) -> None:
        """Acquires the device contexts of the encoders on torch's current stream (a capture stream, before the
        capture: a context is uploaded outside any capture)."""
        if self.device.type != "cuda":
            return
        from mymyr.rl.torch._ops import _stream

        stream = _stream(self.device)
        for e in self.encoders:
            _device._device_encoder(e, self.device.index).scratch_bytes(stream, rows, False)
        env = None if self._env is None else self._env()
        if self.capacities is not None and env is not None:
            # prepares the calls of the providers' shapes and the expansions (outside the capture)
            inputs = None if env._inputs is None else env._inputs.arrays(False)
            self.encode(env.states, env.task_ids, (env.goal_pos, env.goal_neg) if env.goals else None, inputs)

    # ------------------------------------------------------------------------------------------ the device rings

    def _suite_buffers(self, env: Any) -> None:
        from mymyr.rl.torch._ops import _stream

        n, d = env.num_envs, self.device
        native = _device._native()
        for e, custom in zip(self.encoders, self.custom, strict=True):
            if not custom:  # a definition's domain encodes its live rows through its call
                native.check_stream_schema(e)
        self._stream = _stream(d)
        self._natives = [_device._device_encoder(e, d.index) for e in self.encoders]
        for native_d in self._natives:
            native_d.scratch_bytes(self._stream, n, False)  # acquires the device context outside any capture
        self._rows_states = torch.zeros((n, env.row_words), dtype=torch.int64, device=d)
        self._rows_ids = torch.zeros(n, dtype=torch.int32, device=d)
        self._rows_goals = None
        if env.goals:
            self._rows_goals = (torch.zeros((n, env.words), dtype=torch.int64, device=d),
                                torch.zeros((n, env.words), dtype=torch.int64, device=d))
        self._rows_previous = torch.zeros_like(self._rows_states) if any(self._reads_previous) else None
        self._status = torch.zeros((len(self.encoders), 3), dtype=torch.int64, device=d)
        self._ring = [
            None if self.custom[k] else _device._Rows(torch, self._rows_states, self._rows_ids, None,
                                                      self._rows_goals if self.goals[k] else None,
                                                      previous=self._rows_previous if self._reads_previous[k] else None)
            for k in range(len(self.encoders))
        ]

    # ------------------------------------------------------------------------------------------ encoding

    def encode(self, states: Tensor, task_ids: Tensor, goals: Optional[tuple],
               inputs: Optional[dict] = None) -> tuple[Any, Any]:
        """The encoding of the rows and the expansion rows of its action entities (:class:`ActionRows`; None without
        ``obs_actions``): a batch over a table, a :class:`SuiteObservation` (and a tuple of rows, one per domain) over
        a suite of several domains. ``inputs``: the providers' arrays, ``{input name: arrays}`` with a row per
        environment row (None or empty: the encoders' definitions have no inputs, and no encoder compares the goals
        with a previous state)."""
        if self.suite is None:
            batch, rows = self._encode(0, states, task_ids, goals, inputs)
            return batch, self._listed(0, rows)
        if self.device.type == "cuda" and self.capacities is not None:
            batch, rows = self._encode_suite_device(states, task_ids, goals, inputs)
        else:
            batch, rows = self._encode_suite_split(states, task_ids, goals, inputs)
        return batch, None if rows is None else tuple(self._listed(k, r) for k, r in enumerate(rows))

    def _listed(self, k: int, rows: Any) -> Any:
        """Domain k's action rows as the observation holds them: without successor digests for probabilistic tasks,
        whose actions a traced op digests with their first outcomes."""
        if rows is None or not self.chance[k]:
            return rows
        return rows._replace(succ_hash=None, noop=None)

    def _expand(self, k: int, states: Tensor, task_ids: Tensor, caps: Optional[dict], live: Any = None) -> Any:
        """The expansion of the rows that the observation's action entities stand for: digests and the environment's
        action index of every row, the no-op rows dropped with ``obs_drop_noops``."""
        known = not self.chance[k]
        options = dict(hashes=known, noops=known, drop_noops=self.drop_noops, witness_pruning=self.witness)
        if self.device.type != "cuda":
            return rl.expand(self.sources[k], states, task_ids, **options)
        if caps is None:
            from mymyr.rl.torch._ops import _stream

            return rl.expand(self.sources[k], states, task_ids, framework="torch", stream=_stream(states), **options)
        from mymyr.encoding._device_actions import bounded_actions

        return bounded_actions(self.encoders[k], states, task_ids, self._action_bounds[k],
                               successors=self.successors[k], live=live, **options)

    def _encode(self, k: int, states: Tensor, task_ids: Tensor, goals: Optional[tuple],
                inputs: Optional[dict] = None) -> tuple[Any, Any]:
        encoder = self.encoders[k]
        goals = goals if self.goals[k] else None
        caps = None if self.capacities is None else self.capacities[k]
        if self.custom[k] and caps is not None and (self.device.type == "cuda" or torch.compiler.is_compiling()):
            return self._encode_call(k, states, task_ids, goals, inputs)
        from mymyr.rl._inputs import PREVIOUS, encode_inputs

        if self.device.type == "cuda" and torch.compiler.is_compiling():
            return self._encode_op(k, states, task_ids, goals, caps, None if not inputs else inputs.get(PREVIOUS))
        extra = encode_inputs(encoder, inputs)
        actions = self._expand(k, states, task_ids, caps) if self.actions else None
        given = actions  # what the encoder takes of them
        if self.chance[k] and actions is not None:
            given = listed(self.suite.tables[k] if self.suite is not None else encoder.table, actions)
        if self.device.type == "cuda" and not self.custom[k]:
            rows = None if actions is None else _action_rows(actions, self.device, self.drop_noops)
            arrays = _device.encode_arrays(encoder, states, task_ids, None, goals,
                                           None if caps is None else _device._capacities(caps, _device.layout_of(encoder)),
                                           actions=given, **extra)
            return _device.DeviceFlatBatch(encoder, arrays, exact=caps is None), rows
        batch = encoder.encode(states, task_ids, goals=goals, actions=given, capacities=caps, **extra)
        if actions is None:
            return batch, None
        if caps is None:
            return batch, _action_rows(actions, self.device, self.drop_noops)
        # the bounds of a device's bounded expansion, so that both report the same overflow
        from mymyr.encoding._device_actions import action_capacity, bound_status, overflowed

        bound = self._action_bounds[k]
        status = bound_status(encoder, actions, bound, self.successors[k], self.drop_noops)
        if status:
            batch = overflowed(batch)
        rows = _action_rows(actions, self.device, self.drop_noops, action_capacity(encoder, bound), status)
        return batch, rows

    def _encode_call(self, k: int, states: Tensor, task_ids: Tensor, goals: Optional[tuple],
                     inputs: Optional[dict], live: Optional[Tensor] = None) -> tuple[Any, Any]:
        """The encoding of a definition's rows through ``mymyr::encode_flat_v2``: the rows, their goals, the bounded
        expansion of their actions (``obs_actions``) and the providers' arrays ``inputs`` ({input name:
        arrays}) as the call's operands, placed without a native call (so that it traces), ``live`` the live rows."""
        from mymyr.encoding import _call
        from mymyr.rl._inputs import PREVIOUS

        from . import _ops

        rows, actions = None, None
        if self.actions and live is not None:  # the domain rows of a suite: the expansion of the live rows
            actions = self._expand(k, states, task_ids, self.capacities[k], live=live)
            rows = _action_rows(actions, self.device, self.drop_noops)
        elif self.actions:
            out = _ops.bounded_actions(self._call_handles[k], states, task_ids, self._action_bounds[k],
                                       self.successors[k], self.drop_noops, self.witness)
            labels, binding, offsets, succ_hash, noop, status, succ = out
            index = labels[2] if self.drop_noops else None
            rows = ActionRows(labels[0], labels[1], binding, offsets, succ_hash, noop, index, status)
            actions = _Reached(*rows, succ) if self._reads_after[k] else rows
        inputs = dict(inputs or {})
        previous = inputs.pop(PREVIOUS, None) if self._reads_previous[k] else None
        operands = _call.operands(None, states, task_ids, goals=goals, actions=actions, inputs=inputs, live=live,
                                  of=self._calls[k], previous=previous)
        outs = _ops.encode_flat_v2(self._call_handles[k], operands, self._call_capacities[k])
        return _device.DeviceFlatBatch._of_call(self._call_templates[k], outs, self._call_capacities[k][0], live), rows

    def _encode_op(self, k: int, states: Tensor, task_ids: Tensor, goals: Optional[tuple], caps: Optional[dict],
                   previous: Optional[Tensor]) -> tuple[Any, Any]:
        from . import _ops

        if caps is None:
            raise ValueError("mymyr: observations under torch.compile need obs_capacities (static shapes)")
        gp, gn = (None, None) if goals is None else goals
        rows, given = None, {}
        if self.actions:
            out = _ops.bounded_actions(self.handles[k], states, task_ids, self._action_bounds[k],
                                       self.successors[k], self.drop_noops, self.witness)
            labels, binding, offsets, succ_hash, noop, status, _ = out
            parent, schema = labels[0], labels[1]
            index = labels[2] if self.drop_noops else None
            rows = ActionRows(parent, schema, binding, offsets, succ_hash, noop, index, status)
            given = dict(action_schema=schema, action_binding=binding, action_offsets=offsets, action_parent=parent,
                         action_index=index, action_status=status)
        outs = _ops.encode_flat(
            self.handles[k], states, task_ids, None, gp, gn, None, None, None, None, None, None, None, None, None,
            None, None, None, *self._op_capacities[k], **given, previous=previous,
        )  # fmt: skip
        return _device.DeviceFlatBatch._of(self._templates[k], outs, self._op_capacities[k][1]), rows

    def _suite_ids(self, task_ids: Tensor) -> tuple[Tensor, Tensor]:
        ids = task_ids.to(torch.int64)
        valid = (ids >= 0) & (ids < self._domain_of.numel())
        safe = torch.where(valid, ids, 0)
        domain = self._domain_of[safe].to(torch.int64)
        # Invalid rows reach the encoder with an invalid local id, so its validation reports them.
        local = torch.where(valid, self._local_ids[safe], -1)
        return domain, local

    def _group(self, domain: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Each row's index among its domain's rows, its position in the grouped rows (domain by
        domain, in row order within one) and the rows of each domain [D] (int64 tensors on the device)."""
        one_hot = (domain.unsqueeze(1) == self._domains).to(torch.int64)  # no host check of the values
        within = one_hot.cumsum(0)
        counts = within[-1] if within.shape[0] else one_hot.sum(0)
        index = (within - 1).gather(1, domain.unsqueeze(1)).squeeze(1)
        starts = counts.cumsum(0) - counts
        return index, starts[domain] + index, counts

    def _domain_inputs(self, k: int, inputs: dict) -> dict:
        """The arrays of the inputs that domain k's encoder reads."""
        return {name: value for name, value in inputs.items() if name in self._declared[k]}

    def _encode_suite_device(self, states: Tensor, task_ids: Tensor, goals: Optional[tuple],
                             inputs: Optional[dict] = None) -> tuple[SuiteObservation, Any]:
        if torch.compiler.is_compiling():
            raise ValueError("mymyr: the observations of a suite of several domains are not traced by torch.compile: "
                             "capture the steps with BatchedEnv.capture or torch.cuda.graph")
        from mymyr.rl._inputs import PREVIOUS

        domain, local = self._suite_ids(task_ids)
        index, position, counts = self._group(domain)
        self._rows_states.index_copy_(0, position, states)
        self._rows_ids.index_copy_(0, position, local)
        if self._rows_goals is not None and goals is not None:
            self._rows_goals[0].index_copy_(0, position, goals[0])
            self._rows_goals[1].index_copy_(0, position, goals[1])
        if self._rows_previous is not None:
            self._rows_previous.index_copy_(0, position, inputs[PREVIOUS])
        starts = counts.cumsum(0) - counts
        self._status.copy_(torch.stack((starts, counts, torch.zeros_like(counts)), dim=1))
        n = states.shape[0]
        from mymyr.rl.torch._ops import _stream

        stream = _stream(self.device)
        batches, rows = [], []
        for k, encoder in enumerate(self.encoders):
            caps = _device._capacities(self.capacities[k], _device.layout_of(encoder))
            if self.custom[k]:
                # the domain's rows (grouped at the front, their inputs gathered alike) as the live rows of its call
                from mymyr.rl._inputs import take_rows

                live = counts[k:k + 1].clone()
                row = torch.arange(n, device=self.device)
                idx = (starts[k] + row).clamp(max=n - 1)
                mask = row < live
                states_k = torch.where(mask[:, None], self._rows_states[idx, :self.tables[k].words], 0)
                ids_k = torch.where(mask, self._rows_ids[idx], 0)
                goals_k = None if goals is None or not self.goals[k] else tuple(g[idx] for g in self._rows_goals)
                order = torch.empty_like(position).index_copy_(0, position, torch.arange(n, device=self.device))
                part = None if not inputs else take_rows(self._domain_inputs(k, inputs), order[idx])
                if self._reads_previous[k]:
                    part[PREVIOUS] = part[PREVIOUS][:, :self.tables[k].words].contiguous()
                batch, rows_k = self._encode_call(k, states_k, ids_k, goals_k, part, live=live)
                batches.append(batch)
                rows.append(rows_k)
                continue
            if self.actions or not n:  # a ring holds at least one row
                from mymyr.encoding._device_horizon import bind_actions

                live = counts[k:k + 1].clone()
                row = torch.arange(n, device=self.device)
                idx = (starts[k] + row).clamp(max=n - 1)
                mask = row < live
                table = self.tables[k]
                states_k = torch.where(mask[:, None], self._rows_states[idx, :table.words], 0)
                ids_k = torch.where(mask, self._rows_ids[idx], 0)
                goals_k = None if goals is None or not self.goals[k] else tuple(g[idx] for g in self._rows_goals)
                before = (torch.where(mask[:, None], self._rows_previous[idx, :table.words], 0)
                          if self._reads_previous[k] else None)
                checked, actions = _device._Rows(torch, states_k, ids_k, None, goals_k, previous=before), None
                if self.actions:
                    actions = self._expand(k, states_k, ids_k, self.capacities[k], live=live)
                    rows.append(_action_rows(actions, self.device, self.drop_noops))
                    bind_actions(encoder, checked, actions)
                arrays = _device._encode_rows(encoder, checked, caps, [actions], graph_count=live)
                batch = _device.DeviceFlatBatch(encoder, arrays, exact=False)
                batch._device_graphs = live
                batches.append(batch)
                continue
            batch, scratch = _device._flush_rows(torch, self._natives[k], stream, self._ring[k], self._status[k], encoder,
                                                 n, caps, self.device, False, zero_unused=True)
            batch._keepalive = (scratch,)
            batches.append(batch)
        observation = SuiteObservation(tuple(batches), domain.to(torch.int32), index.to(torch.int32))
        return observation, tuple(rows) if self.actions else None

    def _encode_suite_split(self, states: Tensor, task_ids: Tensor, goals: Optional[tuple],
                            inputs: Optional[dict] = None) -> tuple[SuiteObservation, Any]:
        """Groups the rows on the host (a CPU environment, or exact encodings on a device, which wait anyway)."""
        host_wait("an observation without capacities", "the rows of each domain", task_ids)
        domain, local = self._suite_ids(task_ids)
        one_hot = (domain.unsqueeze(1) == self._domains).to(torch.int64)  # no host check of the values
        index = (one_hot.cumsum(0) - 1).gather(1, domain.unsqueeze(1)).squeeze(1)
        host_domain = domain.cpu()
        batches, rows = [], []
        for k in range(len(self.encoders)):
            taken = torch.nonzero(host_domain == k).reshape(-1).to(states.device)
            g = None if goals is None else (goals[0][taken], goals[1][taken])
            part = None
            if inputs:
                from mymyr.rl._inputs import take_rows

                part = take_rows(self._domain_inputs(k, inputs), taken)
            batch, actions = self._encode(k, states[taken], local[taken].contiguous(), g, part)
            batches.append(batch)
            if actions is not None:
                # N + 1 offsets, as a device's domain batches have them: the total past the domain's graphs
                tail = actions.offsets[-1:].expand(states.shape[0] - taken.shape[0])
                actions = actions._replace(offsets=torch.cat((actions.offsets, tail)))
            rows.append(actions)
        observation = SuiteObservation(tuple(batches), domain.to(torch.int32), index.to(torch.int32))
        return observation, tuple(rows) if self.actions else None

    def size_words(self, encoding: Any) -> list[Tensor]:
        """The size words of each batch of an encoding with capacities (int64, as ``DeviceFlatBatch.device_sizes`` has
        them, on the CPU too); never waits."""
        return [_device.size_words(b) for b in (encoding.batches if self.suite is not None else (encoding,))]

    # ------------------------------------------------------------------------------------------ visited targets

    def action_visited(self, encoding: Any, actions: Any, visited: Tensor, count: Tensor) -> Any:
        """Whether the successor of each action target of ``encoding`` is in its environment's visited table: bool
        [targets] aligned with the batch's ``target_entity`` (False for a target that is not an action entity, for
        the tail of a capacity batch and for an observation whose expansion overflowed); a tuple of these, one per
        domain batch, over a suite of several domains. One ``mymyr::target_visited`` per domain batch, without a host
        synchronization."""
        if self.suite is None:
            return _targets_visited(encoding, actions, visited, count, None, self._implicit[0])
        n = visited.shape[0]
        rows = torch.arange(n, dtype=torch.int32, device=visited.device)
        out = []
        for d, (batch, part) in enumerate(zip(encoding.batches, actions, strict=True)):
            # graph g of domain d's batch is the row r of domain d with index[r] = g; slot n takes the other rows
            slot = torch.where(encoding.domain == d, encoding.index.to(torch.int64), n)
            env_rows = torch.full((n + 1,), -1, dtype=torch.int32, device=visited.device).scatter_(0, slot, rows)
            out.append(_targets_visited(batch, part, visited, count, env_rows[:n], self._implicit[d]))
        return tuple(out)

    def close(self) -> None:
        from mymyr.rl.torch import _ops

        for h in getattr(self, "handles", ()):
            _ops.unregister(h)
        self.handles = []


def _target_arrays(batch: Any, device: torch.device) -> tuple[Tensor, Tensor, Tensor, Tensor, Optional[Tensor]]:
    """target_entity, entity_role, entity_ref and entity_offsets of a batch as torch tensors on ``device``, and its live
    targets (int64 [1]: a capacity batch's count, on the device for a device batch; None: all of them)."""
    if isinstance(batch, _device.DeviceFlatBatch):
        arrays = [getattr(batch, name) for name in ("target_entity", "entity_role", "entity_ref", "entity_offsets")]
        sizes = batch.device_sizes
        return (*arrays, None if sizes is None else sizes[3:4])
    columns = batch.as_dict("torch")
    arrays = [to_device("action_visited", "a batch", columns[name], device)
              for name in ("target_entity", "entity_role", "entity_ref", "entity_offsets")]
    sizes = batch.sizes
    live = None if sizes is None else torch.full((1,), int(sizes["targets"]), dtype=torch.int64, device=device)
    return (*arrays, live)


def _targets_visited(batch: Any, rows: ActionRows, visited: Tensor, count: Tensor, env_rows: Optional[Tensor],
                     implicit: bool) -> Tensor:
    """Observer.action_visited of one batch and its expansion rows; ``env_rows`` maps the batch's graphs to the
    environment rows (None: graph g is row g); ``implicit``: the batch has implicit entity arrays (no action
    entities)."""
    from mymyr.rl.torch import _ops

    if implicit:
        return torch.zeros(0, dtype=torch.bool, device=visited.device)
    target, role, ref, entity_offsets, live = _target_arrays(batch, visited.device)
    for own in _node_items(batch)[1]:  # the actions of a definition are nodes of its own roles
        role = torch.where(role == own, _ACTION_ROLE, role)
    if env_rows is not None:
        env_rows = env_rows[:entity_offsets.shape[0] - 1]  # the batch's graphs
    args =(target, role, ref, entity_offsets, live, rows.offsets, rows.index, rows.succ_hash, rows.status, visited,
            count, env_rows)
    return _ops.target_visited(*args)


def _source_of(table: Any) -> Any:
    """The Task or TaskTable of environments over one domain."""
    return table.tables[0] if isinstance(table, _rl.TaskSuite) else table


def _table_of(table: Any) -> Any:
    return rl.as_table(_source_of(table))
