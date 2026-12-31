"""The maps between an encoded batch's action targets, its action entities, the actions an environment takes and the
rows of the expansion the batch was encoded with, computed in the batch's array framework."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from mymyr._core._encoding import FlatBatch
from mymyr._waits import as_tensor, host_wait, on_device, to_numpy
from mymyr.encoding._metadata import (
    _arange,
    _array,
    _at_least,
    _by_domain,
    _end,
    _graphs,
    _lists,
    _namespace,
    _node_items,
    _of_suite,
    _options,
    _owner,
    _placement,
    _search,
    _target_offsets,
    _where_it_is,
    _wide,
)
from mymyr.encoding._suite import SuiteBatch
from mymyr.rl._ops import host_array, is_fake, require_memory, unwrapped

if TYPE_CHECKING:
    from mymyr._typing import DeviceActionRows, SupportsDLPack
    from mymyr.encoding import DeviceFlatBatch
    from mymyr.encoding.jax import JaxFlatBatch
    from mymyr.rl import ActionRows, Expansion
    from mymyr.rl.torch import SuiteObservation

__all__ = ["action_entities", "action_entities_of", "action_indices", "action_of_target", "action_rows",
           "target_of_action"]

_ACTION_ROLE = 4
_NONE = -1
_LAST = 0x7FFFFFFF  # the largest successor index


def _error(message: str) -> ValueError:
    return ValueError(f"mymyr: encoding: {message}")


# ------------------------------------------------------------------------------------------------ the batch


def _need_actions(batch: Any) -> None:
    """Refuses a batch whose schema cannot have action entities."""
    if _node_items(batch)[1]:
        return
    options = _options(batch)
    if not options["include_actions"] or options["horizon_mode"] is not None:
        raise _error("the batch has no action entities: its schema has no action relations")
    if "action" not in options["nodes"]:
        raise _error("the batch has no action entities: its schema's nodes do not list 'action'")


def _need_targets(batch: Any) -> None:
    """Refuses a batch whose schema cannot have action targets."""
    _need_actions(batch)
    if "action" not in _options(batch)["targets"] and not _lists(batch, _node_items(batch)[1]):
        raise _error("the batch has no action targets: its schema's targets do not list 'action' "
                     "(action_entities lists its action entities)")


def _is_action(batch: Any, role: Any) -> Any:
    """Whether entities of the roles ``role`` are actions: those of a preset, or nodes of a definition's actions."""
    found = role == _ACTION_ROLE
    for own in _node_items(batch)[1]:
        if own != _ACTION_ROLE:
            found = found | (role == own)
    return found


def _full(reference: Any, shape: Any, value: int) -> Any:
    """int64 ``value`` everywhere (int32 in JAX without 64-bit types), on the device of ``reference``."""
    xp = _namespace(reference)
    dtype = xp.int64 if xp is np or xp.__name__ == "torch" else xp.result_type(int)
    return xp.full(tuple(shape), value, dtype=dtype, **_placement(reference))


def _host_integers(values: Any, name: str) -> np.ndarray:
    """An array in host memory of any framework, or a sequence, as integers in NumPy."""
    require_memory(values, name)
    if hasattr(values, "__dlpack_device__") and values.__dlpack_device__()[0] == 2:
        raise _error(f"{name} is on a CUDA device, the batch in host memory")
    values = host_array(values, name)
    if not np.issubdtype(values.dtype, np.integer) and values.size:
        raise _error(f"{name} must be integers, not {values.dtype}")
    return values.astype(np.int64, copy=False)


def _given(reference: Any, values: Any, name: str) -> Any:
    """The integers ``values`` of a caller as int64 in the framework and on the device of ``reference``."""
    xp = _namespace(reference)
    if xp is np:
        return _host_integers(values, name)
    if xp.__name__ == "torch":
        if not isinstance(values, xp.Tensor):
            if reference.device.type == "cpu":
                return as_tensor(_host_integers(values, name))
            if not hasattr(values, "__dlpack_device__") or values.__dlpack_device__()[0] != 2:
                raise _error(f"{name} must be a tensor on {reference.device}, like the batch, not host values "
                             f"({type(values).__name__})")
            values = xp.from_dlpack(values)
        elif not xp.compiler.is_compiling() and not is_fake(reference):  # (the calls trace)
            require_memory(unwrapped(values), name)  # (and torch.func transforms them)
            if is_fake(values):  # without elements
                values = xp.empty(tuple(values.shape), dtype=values.dtype, device=values.device)
        if values.device != reference.device:
            raise _error(f"{name} is on {values.device}, the batch on {reference.device}")
        integral = not (values.is_floating_point() or values.is_complex() or values.dtype == xp.bool)
    else:
        import jax

        if not hasattr(values, "__array_namespace__") or isinstance(values, np.ndarray):
            # beyond the range that 32-bit JAX integers hold there is no entity, target or action
            values = xp.asarray(np.clip(_host_integers(values, name), -_LAST, _LAST).astype(np.int32))
        elif on_device(values) and not values.committed and not (
                isinstance(reference, jax.core.Tracer) or on_device(reference)):
            # JAX takes an array of its default device to that of the batch
            host_wait("a host operation", f"'{name}' in device memory", values)
            values = jax.device_put(values, reference.device)
        integral = xp.issubdtype(values.dtype, xp.integer)
    if not integral and 0 not in values.shape:
        raise _error(f"{name} must be integers, not {values.dtype}")
    return _wide(values)


def _by_row(reference: Any, values: Any, name: str, rows: int | None, what: str = "") -> Any:
    """``values`` as int64 ``[rows]`` or ``[rows, K]`` (``rows`` None: any count)."""
    values = _given(reference, values, name)
    if values.ndim not in (1, 2) or rows is not None and values.shape[0] != rows:
        count = "N" if rows is None else rows
        raise _error(f"{name} must be [{count}] or [{count}, K]{what}, not {list(values.shape)}")
    return values


def _along(per_row: Any, values: Any) -> Any:
    """``per_row`` ``[N]`` next to ``values`` ``[N]`` or ``[N, K]``."""
    return per_row if values.ndim == 1 else per_row[:, None]


def _indices(batch: Any, entities: Any, known: Any) -> Any:
    """The successor index of the entities where ``known`` and an action entity of the batch, else -1."""
    role, ref = _array(batch, "entity_role"), _array(batch, "entity_ref")
    xp = _namespace(role)
    if role.shape[0] == 0:
        return _full(role, entities.shape, _NONE)
    at = xp.where(known, entities, 0)
    return _wide(xp.where(known & _is_action(batch, role[at]), ref[at], _NONE))


def _inside(batch: Any, entities: Any) -> Any:
    """Whether ids are entities of the batch (its live ones)."""
    return (entities >= 0) & (entities < _end(batch, _array(batch, "entity_offsets")))


def _targets(batch: Any) -> tuple[Any, Any]:
    """The entity of every target slot and whether the slot is one of the batch's targets."""
    offsets, entities = _target_offsets(batch), _array(batch, "target_entity")
    return entities, _arange(offsets, entities.shape[0]) < _end(batch, offsets)


# ------------------------------------------------------------------------------------------------ the search


def _bisect(owner: Any, value: Any, wanted_owner: Any, wanted: Any) -> Any:
    """The first position whose pair (owner, value) is not below the wanted one, in ascending pairs of JAX arrays: a
    search by two keys, for want of 64-bit integers. The steps are a loop of a fixed count: written out they are one
    expression that XLA fuses into its users, and the CPU's compile time grows exponentially with its depth."""
    import jax

    from mymyr.rl.jax._varying import varying

    xp, size = jax.numpy, owner.shape[0]

    def halve(_: Any, bounds: tuple[Any, Any]) -> tuple[Any, Any]:
        low, high = bounds
        middle = (low + high) // 2
        at = xp.clip(middle, 0, size - 1)
        below = (low < high) & ((owner[at] < wanted_owner) | (owner[at] == wanted_owner) & (value[at] < wanted))
        return xp.where(below, middle + 1, low), xp.where(below, high, middle)

    first = xp.zeros_like(wanted)
    bounds = varying((first, first + size), owner, value, wanted_owner, wanted)
    return jax.lax.fori_loop(0, size.bit_length(), halve, bounds)[0]


def _find(used: Any, owner: Any, value: Any, valid: Any, wanted_owner: Any, wanted: Any, *, ascending: bool) -> Any:
    """The position of each wanted pair (owner, value) among the ``used`` rows (distinct pairs of values in [0,
    ``_LAST``]), -1 without one. ``ascending``: the used rows come first and ascend, so nothing is sorted."""
    xp = _namespace(owner)
    size = owner.shape[0]
    if size == 0:
        return _full(owner, wanted.shape, _NONE)
    order = None
    valid = valid & (wanted >= 0) & (wanted <= _LAST) & (wanted_owner >= 0)
    if xp is np or xp.__name__ == "torch":
        keys = xp.where(used, (_wide(owner) << 32) | _wide(value), xp.iinfo(xp.int64).max)
        if not ascending:
            order = xp.argsort(keys)
            keys = keys[order]
        key = xp.where(valid, (wanted_owner << 32) | wanted, _NONE)
        at = xp.clip(_search(keys, key), 0, size - 1)
        hit = valid & (keys[at] == key)
    else:
        owner = xp.where(used, owner, xp.iinfo(owner.dtype).max)
        if not ascending:
            order = xp.lexsort((value, owner))
            owner, value = owner[order], value[order]
        at = xp.clip(_bisect(owner, value, wanted_owner, wanted), 0, size - 1)
        hit = valid & (owner[at] == wanted_owner) & (value[at] == wanted)
    return _wide(xp.where(hit, at if order is None else order[at], _NONE))


# ------------------------------------------------------------------------------------------------ suites


def _over_suite(function: Any, batch: Any, values: Any, name: str) -> Any:
    """``function`` of every domain's batch over the rows of the call: ``values`` ``[N]`` or ``[N, K]`` and the result
    are by row, while a domain's batch takes and gives them by graph."""
    parts = batch.batches.items() if isinstance(batch, SuiteBatch) else enumerate(batch.batches)
    rows, what, out = batch.domain.shape[0], ", one row per row of the suite's batch", None
    for domain, part in parts:
        offsets = _target_offsets(part)
        xp = _namespace(offsets)
        values = _by_row(offsets, values, name, rows, what)
        mine = _given(offsets, batch.domain, "domain") == domain
        graphs, columns = offsets.shape[0] - 1, tuple(values.shape[1:])
        # the rows of the other domains share a slot past the graphs
        at = xp.where(mine, _given(offsets, batch.index, "index"), graphs)
        by_graph = _full(offsets, (graphs + 1, *columns), _NONE)
        if xp is np:
            by_graph[at] = values
        elif xp.__name__ == "torch":
            by_graph = by_graph.index_put((at,), values)
        else:
            by_graph = by_graph.at[at].set(values)
        found = xp.concatenate((function(part, by_graph[:graphs]), _full(offsets, (1, *columns), _NONE)))[at]
        out = found if out is None else xp.where(_along(mine, values), found, out)
    return _by_row(batch.domain, values, name, rows, what) if out is None else out  # None: a batch without rows


def _of_one_batch(batch: Any, what: str) -> None:
    if _of_suite(batch):
        raise _error(f"{what} are of one batch: take the batch of a domain, batches[d]")


# ------------------------------------------------------------------------------------------------ the host's checks


def _concrete(*arrays: Any) -> list[np.ndarray] | None:
    """The arrays in NumPy, or None inside a trace or a transform (of JAX, torch.func or torch.compile), where they have
    no values to check."""
    xp = _namespace(arrays[0])
    if xp.__name__ == "torch":
        if xp.compiler.is_compiling() or any(is_fake(a) or unwrapped(a) is not a for a in arrays):
            return None
    elif xp is not np:
        import jax

        if any(isinstance(array, jax.core.Tracer) for array in arrays):
            return None
    return [to_numpy("a host operation", "the ids of a host batch, which it checks", array) for array in arrays]


def _check_entities(batch: Any, entities: Any, indices: Any) -> None:
    """Raises for the ids that are no action entities of the batch (-1 is no entity)."""
    arrays = _concrete(entities, indices)
    if arrays is None:
        return
    ids, found = arrays
    wrong = np.flatnonzero((found < 0) & (ids != _NONE))
    if not wrong.size:
        return
    bad, end = int(ids.reshape(-1)[wrong[0]]), int(_array(batch, "entity_offsets")[-1])
    if not 0 <= bad < end:
        raise _error(f"entity {bad} is outside the batch's {end} entities")
    role = batch.schema.entity_role_names[int(_array(batch, "entity_role")[bad])]
    raise _error(f"entity {bad} is not an action entity (its role is {role})")


def _check_rows(entities: Any, graphs: Any, indices: Any, rows: Any, indexed: bool) -> None:
    """Raises for an action entity whose action the expansion does not list."""
    arrays = _concrete(entities, graphs, indices, rows)
    if arrays is None:
        return
    missing = np.flatnonzero((arrays[2] >= 0) & (arrays[3] < 0))
    if not missing.size:
        return
    entity, graph, index = (int(array.reshape(-1)[missing[0]]) for array in arrays[:3])
    if indexed:
        raise _error(f"the expansion has no row for action entity {entity} (graph {graph}, canonical index {index})")
    raise _error(f"the expansion has no row for action entity {entity} (graph {graph}, row {index} of its state's rows"
                 "; an entity of an expansion that dropped no-op rows needs that expansion's index)")


# ------------------------------------------------------------------------------------------------ targets and actions


@_where_it_is
def action_indices(batch: FlatBatch | DeviceFlatBatch | JaxFlatBatch | SuiteBatch | SuiteObservation,
                   entities: SupportsDLPack | None = None) -> Any:
    """The action of each target slot, int64 ``[targets]``: the position of the slot's action among the successors of
    its own state in canonical order, which is what an environment takes (``step``, ``CpuEnvPool.send``); -1 for the
    targets that are not actions and past the live targets of a capacity batch.

    The targets of a graph are in the order of the action relations (by name, then by the tuples), the successors in
    the order of the table's schemas: a target's place in its graph is not its action, and only this map (or
    ``action_of_target``) gives the action to take. The index counts the full canonical order also for a batch whose
    expansion dropped no-op successors.

    ``entities`` (batch-global entity ids, any shape) asks for the actions of these entities instead, in their shape:
    -1 where an id is -1 or no action entity of the batch. A host ``FlatBatch`` raises ``ValueError`` for an id other
    than -1 that is outside the batch or not an action entity.

    The result and ``entities`` are in the batch's framework (NumPy, torch, JAX) and on its device. Nothing is read on
    the host for a ``DeviceFlatBatch`` or a ``JaxFlatBatch``: the call works in CUDA graph capture, ``torch.compile``
    and ``jax.jit``. A ``SuiteBatch`` gives a dict of results by domain, a ``SuiteObservation`` a tuple.
    ``ValueError`` when the schema has no action targets (with ``entities``: no action relations).
    """
    if _of_suite(batch):
        if entities is not None:
            _of_one_batch(batch, "entities")
        return _by_domain(action_indices, batch)
    if entities is None:
        _need_targets(batch)
        return _indices(batch, *_targets(batch))
    _need_actions(batch)
    entities = _given(_array(batch, "entity_offsets"), entities, "entities")
    out = _indices(batch, entities, _inside(batch, entities))
    if isinstance(batch, FlatBatch):
        _check_entities(batch, entities, out)
    return out


@_where_it_is
def action_of_target(batch: FlatBatch | DeviceFlatBatch | JaxFlatBatch | SuiteBatch | SuiteObservation,
                     slots: SupportsDLPack) -> Any:
    """The action of a target of each graph, int64: ``slots`` ``[G]`` or ``[G, K]`` count the targets within their own
    graph (slot ``s`` of graph ``g`` is ``target_offsets[g] + s``, as a categorical sample over each graph's targets
    gives it), and the result has their shape. -1 for a slot of -1, one outside its graph's targets, a target that is
    not an action, and the graphs past the live ones.

    The values are the actions of ``action_indices``: ``env.step(encoding.action_of_target(batch, slots))``. ``G`` is
    the length of ``target_offsets`` less one (the row capacity of a batch with ``device_graphs``). Over a
    ``SuiteBatch`` or ``SuiteObservation`` the rows are those of the call (or the environments), whatever their
    domain. The arguments and the result are in the batch's framework and on its device, and nothing is read on the
    host, as in ``action_indices``.
    """
    if _of_suite(batch):
        return _over_suite(action_of_target, batch, slots, "slots")
    _need_targets(batch)
    offsets, entities = _target_offsets(batch), _array(batch, "target_entity")
    slots = _by_row(offsets, slots, "slots", offsets.shape[0] - 1, ", one row per graph")
    if entities.shape[0] == 0:
        return _full(offsets, slots.shape, _NONE)
    xp = _namespace(offsets)
    live = _arange(offsets, offsets.shape[0] - 1) < _graphs(batch, offsets)
    count = xp.where(live, offsets[1:] - offsets[:-1], 0)
    known = (slots >= 0) & (slots < _along(count, slots))
    at = xp.where(known, _along(offsets[:-1], slots) + slots, 0)
    return _indices(batch, entities[at], known)


@_where_it_is
def target_of_action(batch: FlatBatch | DeviceFlatBatch | JaxFlatBatch | SuiteBatch | SuiteObservation,
                     actions: SupportsDLPack) -> Any:
    """The target of an action of each graph, int64: the inverse of ``action_of_target``. ``actions`` ``[G]`` or
    ``[G, K]`` are positions in the canonical successor order of each graph's state (what an environment took, a
    step of a plan), and the result has their shape: the slot of the action among the targets of its graph, or -1 where
    it has none (-1, a position past the state's successors, an action the expansion dropped or merged into another
    schema's row, a graph past the live ones).

    ``target_offsets[g] + slot`` is the target's place in the batch, for a cross-entropy over each graph's targets. One
    action per graph (``[G]``) takes a pass over the targets without a sort; ``[G, K]`` sorts them once. The rows of a
    suite's batch, the framework and the device are as in ``action_of_target``, and nothing is read on the host.
    """
    if _of_suite(batch):
        return _over_suite(target_of_action, batch, actions, "actions")
    _need_targets(batch)
    offsets = _target_offsets(batch)
    graphs = offsets.shape[0] - 1
    actions = _by_row(offsets, actions, "actions", graphs, ", one row per graph")
    entities, live = _targets(batch)
    if entities.shape[0] == 0 or graphs == 0:
        return _full(offsets, actions.shape, _NONE)
    xp = _namespace(offsets)
    indices = _indices(batch, entities, live)
    slots, rows = _arange(offsets, entities.shape[0]), _arange(offsets, graphs)
    owner, used = _at_least(0, _owner(batch, offsets, slots)), rows < _graphs(batch, offsets)
    if actions.ndim == 2:
        found = _find(indices >= 0, owner, indices, used[:, None], _wide(rows)[:, None], actions, ascending=False)
        return xp.where(found >= 0, found - offsets[:-1][:, None], _NONE)
    # at most one target of a graph is the action: the sum of its (slot + 1) over the graph's targets, less 1
    hit = (indices >= 0) & (indices == actions[owner])
    total = _wide(xp.cumsum(xp.where(hit, slots - offsets[owner] + 1, 0), 0))
    total = xp.concatenate((_full(offsets, (1,), 0), total))
    return total[xp.where(used, offsets[1:], 0)] - total[xp.where(used, offsets[:-1], 0)] - 1


# ------------------------------------------------------------------------------------------------ entities and rows


@_where_it_is
def action_entities(batch: FlatBatch | DeviceFlatBatch | JaxFlatBatch | SuiteBatch | SuiteObservation) -> Any:
    """The batch-global ids of the action entities of ``batch``, int64, in entity order (graph after graph), in its
    framework and on its device.

    A batch has action entities when its schema has action relations with action nodes and the call was given
    ``actions``; the result is empty for any other batch. With ``targets=("action",)`` they are the batch's targets, in
    the same order.

    The length depends on the data: on CUDA the call waits for the device to size the result, and it cannot run in a
    CUDA graph capture or under ``jax.jit``. The maps of target slots (``action_indices``, ``action_of_target``,
    ``target_of_action``) have fixed shapes and do not wait. A ``SuiteBatch`` gives a dict by domain, a
    ``SuiteObservation`` a tuple.
    """
    if _of_suite(batch):
        return _by_domain(action_entities, batch)
    offsets = _array(batch, "entity_offsets")
    if batch.implicit_entities:
        return _full(offsets, (0,), 0)
    role = _array(batch, "entity_role")
    host_wait("action_entities", "the number of action entities", offsets)
    ids = _arange(offsets, role.shape[0])
    return _wide(ids[_is_action(batch, role) & (ids < _end(batch, offsets))])


@_where_it_is
def action_entities_of(batch: FlatBatch | DeviceFlatBatch | JaxFlatBatch, indices: SupportsDLPack,
                       graphs: SupportsDLPack | None = None) -> Any:
    """The action entity of each canonical successor index: the inverse of ``action_indices(batch, entities)``.

    ``indices`` are positions in the canonical successor order of a graph's state (the actions an environment takes, a
    plan step, a set of equivalent actions), ``[N]`` or ``[N, K]``; row ``i`` belongs to graph ``i``, or to graph
    ``graphs[i]`` when ``graphs`` (``[N]``) is given. The result is int64 of the shape of ``indices``: the batch-global
    id of the action entity whose ``entity_ref`` is the index in that graph, or -1 where the graph has none (an index
    out of range or negative, an action whose no-op successor the expansion dropped, a graph without expansion rows).

    The arguments and the result are in the batch's framework and on its device; the entities are sorted once and
    nothing is read on the host, so a policy can call it inside a captured or compiled step. For the action targets of
    a batch, ``target_of_action`` finds their slots without a sort. ``ValueError`` when the schema has no action
    relations, and for the batches of a suite (take a domain's).
    """
    _of_one_batch(batch, "the indices of action_entities_of")
    _need_actions(batch)
    offsets, role, ref = (_array(batch, name) for name in ("entity_offsets", "entity_role", "entity_ref"))
    indices = _by_row(offsets, indices, "indices", None)
    rows = indices.shape[0]
    owner = _wide(_arange(offsets, rows)) if graphs is None else _given(offsets, graphs, "graphs")
    if tuple(owner.shape) != (rows,):
        raise _error(f"graphs must be [{rows}], one graph per row of the indices, not {list(owner.shape)}")
    entities = _arange(offsets, role.shape[0])
    used = _is_action(batch, role) & (entities < _end(batch, offsets))
    return _find(used, _owner(batch, offsets, entities), ref, _along(owner < _graphs(batch, offsets), indices),
                 _along(owner, indices), indices, ascending=False)


def _suite_expansions(batch: Any, actions: Any) -> Any:
    """The expansion of every domain's batch, None for a domain that was encoded without actions."""
    encoded = getattr(batch, "expansions", None)
    if actions is None:
        actions = encoded
    if not actions and len(batch.batches):
        raise _error("the suite's batch keeps no expansions: pass those its domains were encoded with")
    if encoded is None:  # an environment's observation: every domain has its rows
        if len(actions) != len(batch.batches):
            raise _error(f"{len(actions)} expansions are given for the {len(batch.batches)} domains of the observation")
        return actions
    for domain in batch.batches:
        if domain in encoded and domain not in actions:
            raise _error(f"actions has no expansion for domain {domain}, whose batch was encoded with one")
    return {domain: actions.get(domain) for domain in batch.batches}


def _rows_of_domain(batch: Any, actions: Any) -> Any:
    if actions is not None:
        return action_rows(batch, actions)
    _need_targets(batch)
    entities = _array(batch, "target_entity")
    return _full(entities, entities.shape, _NONE)


@_where_it_is
def action_rows(batch: FlatBatch | DeviceFlatBatch | JaxFlatBatch | SuiteBatch | SuiteObservation,
                actions: Expansion | ActionRows | DeviceActionRows | None = None,
                entities: SupportsDLPack | None = None) -> Any:
    """The row of ``actions`` of each target slot, int64 ``[targets]``: ``actions`` is the expansion the batch was
    encoded with (None: ``batch.action_rows``, which ``encode(actions=True)`` leaves on the batch), so
    ``actions.schema[row]`` and ``actions.binding[row]`` are the label of the slot's action, ``actions.succ_hash[row]``
    its successor's hash and ``actions.succ[row]`` the successor, where the expansion has them. -1 for the targets that
    are not actions and past the live targets.

    ``entities`` (batch-global entity ids, any shape) asks for the rows of these entities instead, in their shape, with
    the rules of ``action_indices(batch, entities)``.

    The row of an entity of graph ``g`` is ``actions.offsets[g] + entity_ref``; for an expansion with an ``index``
    (``rl.expand(..., drop_noops=True)``) it is the row of graph ``g`` whose ``index`` is the entity's ``entity_ref``,
    found by a binary search over the rows, which are sorted by state and index. An expansion lists an action once per
    schema that produces it, and an entity stands for its first row. -1 where the expansion lacks the action; a host
    ``FlatBatch`` raises ``ValueError`` instead.

    The expansion's arrays, ``entities`` and the result are in the batch's framework and on its device, and nothing is
    read on the host for a ``DeviceFlatBatch`` or a ``JaxFlatBatch``. A ``SuiteBatch`` gives a dict by domain
    (``actions`` a mapping from the domains, default its ``expansions``; -1 for the targets of a domain encoded without
    an expansion), a ``SuiteObservation`` a tuple (``actions`` a tuple by domain). ``ValueError`` for an expansion with
    fewer states than the batch has graphs.
    """
    if _of_suite(batch):
        if entities is not None:
            _of_one_batch(batch, "entities")
        return _by_domain(_rows_of_domain, batch, _suite_expansions(batch, actions))
    if actions is None:
        actions = getattr(batch, "action_rows", None)
        if actions is None:
            raise _error("the batch keeps no expansion rows (encode(actions=True) keeps them): pass the expansion it "
                         "was encoded with")
    offsets = _array(batch, "entity_offsets")
    starts = _given(offsets, actions.offsets, "actions.offsets")
    if starts.shape[0] < offsets.shape[0]:
        raise _error(f"the expansion has {starts.shape[0] - 1} states, the batch {offsets.shape[0] - 1} graphs")
    if entities is None:
        _need_targets(batch)
        chosen, known = _targets(batch)
    else:
        _need_actions(batch)
        chosen = _given(offsets, entities, "entities")
        known = _inside(batch, chosen)
    xp = _namespace(offsets)
    indices = _indices(batch, chosen, known)
    listed = indices >= 0
    graph = xp.where(listed, _owner(batch, offsets, xp.where(known, chosen, 0)), 0)
    index = getattr(actions, "index", None)
    if starts.shape[0] == 1:  # no states
        rows = indices
    elif index is None:
        rows = starts[graph] + indices
        rows = xp.where(listed & (rows < starts[graph + 1]), rows, _NONE)
    else:
        index = _given(offsets, index, "actions.index")
        places = _arange(starts, index.shape[0])
        rows = _find(places < starts[-1], _search(starts, places, "right") - 1, index, listed, _wide(graph), indices,
                     ascending=True)
    if isinstance(batch, FlatBatch):
        if entities is not None:
            _check_entities(batch, chosen, indices)
        _check_rows(chosen, graph, indices, rows, index is not None)
    return rows
