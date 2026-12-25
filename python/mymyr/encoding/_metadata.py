"""Per-graph and per-entity metadata computed in the batch's array framework."""

from __future__ import annotations

import functools
from collections.abc import Callable
from typing import Any, NamedTuple, TypeVar, cast

import numpy as np

from mymyr._waits import host_wait
from mymyr.encoding._device import target_roles
from mymyr.encoding._suite import SuiteBatch

__all__ = ["TupleColumns", "entity_counts", "tuple_counts", "entity_graph", "entity_roles", "object_mask",
           "object_entities", "target_graph", "target_tuples", "tuple_columns", "tuple_graph", "tuple_relation"]

_Function = TypeVar("_Function", bound=Callable[..., Any])


class TupleColumns(NamedTuple):
    """The argument slots of a batch's tuples as columns, one entry per entry of ``relation_args``: slot ``i`` puts the
    entity ``relation_args[i]`` at ``position[i]`` of the tuple ``tuple[i]`` of the relation ``relation[i]`` where
    ``live[i]``; past the live slots of a capacity batch the other three are 0. See :func:`tuple_columns`."""

    tuple: Any  # int64 [args]: the tuple's id in the batch (its place among all tuples, in the order of the layout)
    position: Any  # int64 [args]: the argument position within the tuple
    relation: Any  # int64 [args]: the tuple's relation id
    live: Any  # bool [args]: whether the slot is one of the batch's


def _namespace(array: Any) -> Any:
    if type(array).__module__.split(".")[0] == "torch":
        import torch
        return torch
    if hasattr(array, "__array_namespace__"):
        return array.__array_namespace__()
    return np


def _array(batch: Any, name: str) -> Any:
    array = getattr(batch, name)
    if _namespace(array) is np and not isinstance(array, np.ndarray):
        return np.from_dlpack(array)
    return array


def _placement(reference: Any) -> dict[str, Any]:
    """The arguments that put a new array on the device of ``reference``: none in JAX, which puts it on its default
    device (see :func:`_where_it_is`) or, inside a trace, wherever the trace runs."""
    if _namespace(reference).__name__ not in ("numpy", "torch"):
        return {}
    device = getattr(reference, "device", None)
    return {} if device is None else {"device": device}


def _arange(reference: Any, size: int) -> Any:
    return _namespace(reference).arange(size, dtype=reference.dtype, **_placement(reference))


def _at_least(least: int, value: Any) -> Any:
    return max(value, least) if isinstance(value, int) else _namespace(value).where(value > least, value, least)


def _wide(array: Any) -> Any:
    """The integers of ``array`` as int64 (int32 in JAX without 64-bit types)."""
    xp = _namespace(array)
    return _cast(array, xp.int64 if xp is np or xp.__name__ == "torch" else xp.result_type(int))


def _options(batch: Any) -> Any:
    """The options of the batch's schema; a device batch keeps them as a dict, which torch.compile traces."""
    options = getattr(batch, "_options", None)
    return batch.schema.options if options is None else options


def _node_items(batch: Any) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """The entity roles of the goal literals and of the actions among the nodes of the batch's definition (none for a
    preset); a device batch keeps them in its layout, which torch.compile traces."""
    goals, actions = getattr(batch, "_layout", batch.schema)._node_items
    return tuple(goals), tuple(actions)


def _lists(batch: Any, roles: tuple[int, ...]) -> bool:
    """Whether the targets of the batch's schema can be nodes of one of these entity roles."""
    listed = getattr(getattr(batch, "_layout", None), "target_roles", None)
    listed = target_roles(batch.schema) if listed is None else listed
    return any(role in listed for role in roles)


def _search(boundaries: Any, values: Any, side: str = "left") -> Any:
    """``searchsorted`` of values of any memory layout: torch warns about those that are not contiguous, which a
    transposed argument and what is computed from it are."""
    xp = _namespace(boundaries)
    return xp.searchsorted(boundaries, values.contiguous() if xp.__name__ == "torch" else values, side=side)


def _of_suite(batch: Any) -> bool:
    """Whether ``batch`` is the batches of a suite's domains: a SuiteBatch or an environment's SuiteObservation."""
    return isinstance(batch, SuiteBatch) or isinstance(batch, tuple) and hasattr(batch, "batches")


def _jax_device(batch: Any) -> Any:
    """The device of a batch of JAX arrays that is not JAX's default device; None for every other batch, inside a trace
    and for arrays on several devices."""
    while _of_suite(batch):
        parts = tuple(batch.batches.values()) if isinstance(batch, SuiteBatch) else batch.batches
        if not parts:
            return None
        batch = parts[0]
    array = getattr(batch, "entity_offsets", None)
    if _namespace(array).__name__ in ("numpy", "torch"):
        return None
    import jax

    device = getattr(array, "device", None)
    if not isinstance(device, jax.Device) or device == (jax.config.jax_default_device or jax.local_devices()[0]):
        return None
    return device


def _where_it_is(function: _Function) -> _Function:
    """``function(batch, ...)``, which runs on the device of a batch of JAX arrays. JAX makes the arrays that depend on
    no other (ranges, constants, the arguments from NumPy) on its default device: for a batch in host memory that may be
    a GPU, from which they would have to come back."""

    @functools.wraps(function)
    def call(batch: Any, *arguments: Any, **options: Any) -> Any:
        device = _jax_device(batch)
        if device is None:
            return function(batch, *arguments, **options)
        import jax

        with jax.default_device(device):
            return function(batch, *arguments, **options)

    return cast(_Function, call)


def _by_domain(function: Callable[..., Any], batch: Any, *columns: Any) -> Any:
    """``function`` of every domain's batch (and its entry of each of ``columns``): a dict by domain for a SuiteBatch,
    a tuple for a SuiteObservation."""
    if isinstance(batch, SuiteBatch):
        return {domain: function(part, *(column[domain] for column in columns)) for domain, part in batch.items()}
    return tuple(function(part, *(column[domain] for column in columns)) for domain, part in enumerate(batch.batches))


def _cast(array: Any, dtype: Any) -> Any:
    return array.to(dtype=dtype) if _namespace(array).__name__ == "torch" else array.astype(dtype)


def _graphs(batch: Any, offsets: Any) -> Any:
    live = getattr(batch, "device_graphs", None)
    return offsets.shape[0] - 1 if live is None else live.reshape(())


def _end(batch: Any, offsets: Any) -> Any:
    graphs = _graphs(batch, offsets)
    return offsets[graphs] if isinstance(graphs, int) else _namespace(offsets).take(offsets, graphs)


def _owner(batch: Any, offsets: Any, ids: Any) -> Any:
    """The graph whose range of the per-graph ``offsets`` holds each of ``ids``; the last live graph past the ranges
    (-1 without one)."""
    xp = _namespace(offsets)
    live = _graphs(batch, offsets)
    # Repeated end offsets make empty graphs and unused graph capacity skip correctly in the search.
    boundaries = xp.where(_arange(offsets, offsets.shape[0]) <= live, offsets, _end(batch, offsets))
    found = _search(boundaries, ids, "right") - 1
    return xp.where(found < live, found, live - 1)


def _entities(batch: Any, offsets: Any) -> Any:
    if not batch.implicit_entities:
        extent = batch.entity_role.shape[0]
    elif getattr(batch, "_entity_capacity", None) is not None:
        extent = batch._entity_capacity
    elif hasattr(batch, "_entity_capacity"):
        raise ValueError("mymyr: encoding: implicit per-entity metadata needs entity_capacity when wrapping arrays")
    else:
        # A host batch retains its offsets on the host even when it exports to another framework.
        extent = int(batch.as_dict("numpy")["entity_offsets"][-1])
    return _arange(offsets, extent)


def _tuples(batch: Any, offsets: Any) -> Any:
    """The tuple indices 0, 1, ...: up to the last tuple of a host batch. Of a device or JAX batch up to a bound that
    the shapes give without a wait: a tuple per argument, and one per graph for each relation without arguments."""
    if hasattr(batch, "device_graphs"):
        layout = getattr(batch, "_layout", None)  # torch.compile traces no property of a schema
        nullary = (sum(1 for arity in batch.schema.relation_arities if arity == 0) if layout is None else
                   layout.argumentless_relations)
        return _arange(offsets, batch.relation_args.shape[0] + nullary * batch.num_objects.shape[0])
    return _arange(offsets, int(batch.as_dict("numpy")["relation_offsets"][-1]))


def _cells(batch: Any) -> tuple[Any, Any, Any, Any]:
    """Per tuple index whether a tuple has it, the segment of its cell and its place among the cell's tuples (both 0 for
    an index without a tuple), and the live graphs of the batch."""
    if "relations" not in _options(batch)["outputs"]:
        raise ValueError("mymyr: encoding: the batch stores no relation arrays (outputs=('simple',))")
    offsets = _array(batch, "relation_offsets")
    xp = _namespace(offsets)
    ids = _tuples(batch, offsets)
    live = _graphs(batch, _array(batch, "entity_offsets"))
    # the offsets past the live graphs are 0; closed at the last live one they skip in the search
    last = live * batch.num_relations
    end = offsets[last] if isinstance(last, int) else xp.take(offsets, last)
    closed = xp.where(_arange(offsets, offsets.shape[0]) <= last, offsets, end)
    used = ids < end
    cell = xp.where(used, _cast(_search(closed, ids, "right"), offsets.dtype) - 1, 0)
    return used, cell, xp.where(used, ids - offsets[cell], 0), live


@_where_it_is
def entity_counts(batch: Any) -> Any:
    """Entities per graph, index dtype ``[G]``; zero past the live graphs of a capacity batch.

    Results use the batch's NumPy, torch or JAX framework. A SuiteBatch gives a dict of results by domain, a
    SuiteObservation a tuple.
    This function performs no device-to-host reads and supports JAX JIT and CUDA graph capture.
    """
    if _of_suite(batch):
        return _by_domain(entity_counts, batch)
    offsets = _array(batch, "entity_offsets")
    counts = offsets[1:] - offsets[:-1]
    xp = _namespace(offsets)
    return xp.where(_arange(offsets, counts.shape[0]) < _graphs(batch, offsets), counts, 0)


@_where_it_is
def tuple_counts(batch: Any) -> Any:
    """Tuples per graph, index dtype ``[G]``, in either layout, also with ``emit_counts=False``.

    Counts the tuples stored in the graph arrays; shared static blocks are separate. Zero past live graphs.
    Supports JAX JIT and CUDA graph capture without device-to-host reads. A SuiteBatch gives a dict by domain (a
    SuiteObservation a tuple).
    """
    if _of_suite(batch):
        return _by_domain(tuple_counts, batch)
    offsets = _array(batch, "entity_offsets")
    xp = _namespace(offsets)
    graphs = _arange(offsets, offsets.shape[0] - 1)
    live = _graphs(batch, offsets)
    if hasattr(batch, "relation_counts"):
        counts = _array(batch, "relation_counts").sum(axis=1, dtype=offsets.dtype)
    elif hasattr(batch, "relation_offsets"):
        relations = _arange(offsets, batch.num_relations)
        cells = (graphs[:, None] + live * relations[None, :] if _options(batch)["layout"] == "relation"
                 else graphs[:, None] * batch.num_relations + relations[None, :])
        tuples = _array(batch, "relation_offsets")
        counts = (tuples[1:] - tuples[:-1])[cells].sum(axis=1, dtype=offsets.dtype)
    else:
        # Simple graphs have one node per entity and one per tuple.
        nodes = _array(batch, "node_offsets")
        counts = nodes[1:] - nodes[:-1] - entity_counts(batch)
    return xp.where(graphs < live, counts, 0)


@_where_it_is
def entity_graph(batch: Any) -> Any:
    """The graph of each entity, index dtype ``[E]``, suitable for pooling.

    E includes entity capacity where retained by the batch. Unused entries map to the last live graph, G - 1
    (or -1 with no live graphs). Supports JAX JIT and CUDA graph capture without device-to-host reads.
    A SuiteBatch gives a dict by domain (a SuiteObservation a tuple), with graph ids local to each domain's batch.
    """
    if _of_suite(batch):
        return _by_domain(entity_graph, batch)
    offsets = _array(batch, "entity_offsets")
    return _cast(_owner(batch, offsets, _entities(batch, offsets)), offsets.dtype)


@_where_it_is
def entity_roles(batch: Any) -> Any:
    """Roles of the entities, uint8 ``[E]``, including implicit object (0) and auxiliary (8) roles.

    Unused entity capacity has role 0. Supports JAX JIT and CUDA graph capture without device-to-host reads.
    A SuiteBatch gives a dict by domain (a SuiteObservation a tuple). Role names are in
    ``batch.schema.entity_role_names``.
    """
    if _of_suite(batch):
        return _by_domain(entity_roles, batch)
    offsets = _array(batch, "entity_offsets")
    xp = _namespace(offsets)
    ids = _entities(batch, offsets)
    if batch.implicit_entities:
        if offsets.shape[0] == 1:
            roles = ids * 0
        else:
            graphs = entity_graph(batch)
            roles = xp.where(ids - offsets[graphs] < _array(batch, "num_objects")[graphs], 0, 8)
    else:
        roles = _array(batch, "entity_role")
    return _cast(xp.where(ids < _end(batch, offsets), roles, 0), xp.uint8)


@_where_it_is
def object_mask(batch: Any) -> Any:
    """Whether each entity is an object, bool ``[E]``; False past the live entities.

    Supports JAX JIT and CUDA graph capture without device-to-host reads. A SuiteBatch gives a dict by domain (a
    SuiteObservation a tuple).
    """
    if _of_suite(batch):
        return _by_domain(object_mask, batch)
    offsets = _array(batch, "entity_offsets")
    return (entity_roles(batch) == 0) & (_entities(batch, offsets) < _end(batch, offsets))


@_where_it_is
def object_entities(batch: Any) -> Any:
    """Batch-global object entity ids, index dtype ``[sum(num_objects)]``, graph after graph.

    The result has a data-dependent length: it cannot run under JAX JIT or CUDA graph capture. On CUDA, selecting
    the objects synchronizes to allocate the result. Use ``object_mask`` for a fixed-shape alternative.
    A SuiteBatch gives a dict by domain (a SuiteObservation a tuple), with entity ids local to each domain's batch.
    """
    if _of_suite(batch):
        return _by_domain(object_entities, batch)
    offsets = _array(batch, "entity_offsets")
    host_wait("object_entities", "the number of objects", offsets)
    return _entities(batch, offsets)[object_mask(batch)]


@_where_it_is
def target_graph(batch: Any) -> Any:
    """The graph of each target slot, int64 ``[targets]``: what a softmax or a sum over each graph's targets groups by.

    A capacity batch has an entry for every slot of its target capacity: the slots past the live targets
    (``target_offsets`` of the last live graph) map to the last live graph, or to 0 with none, so that every entry is a
    graph; mask their values (``action_indices`` is -1 there). Reads nothing on the host: supports JAX JIT,
    torch.compile and CUDA graph capture. A SuiteBatch gives a dict by domain (a SuiteObservation a tuple), with graph
    ids local to each domain's batch. ValueError for a batch whose schema lists no ``targets``.
    """
    if _of_suite(batch):
        return _by_domain(target_graph, batch)
    offsets = _target_offsets(batch)
    slots = _arange(offsets, _array(batch, "target_entity").shape[0])
    return _wide(_at_least(0, _owner(batch, offsets, slots)))


def _target_offsets(batch: Any) -> Any:
    if not hasattr(batch, "target_offsets"):
        raise ValueError("mymyr: encoding: the batch has no targets (its schema lists none: targets=())")
    return _array(batch, "target_offsets")


@_where_it_is
def tuple_columns(batch: Any) -> TupleColumns:
    """The argument slots of the batch's tuples as columns, a :class:`TupleColumns` ``(tuple, position, relation,
    live)`` with one entry per entry of ``relation_args``: the edges between tuples and entities of a message-passing
    network, in either layout.

    ``tuple`` numbers the tuples of the batch as ``relation_offsets`` counts them (the tuples of cell ``c`` are
    ``[relation_offsets[c], relation_offsets[c + 1])``; a tuple without arguments has an id and no slot), so ids are
    below ``relation_offsets`` of the last cell: at most the argument capacity plus one tuple per graph and relation
    without arguments. Arrays are int64 and bool (int32 for int64 in JAX without 64-bit types); the slots past the live
    arguments of a capacity batch have ``live`` False and 0 elsewhere. Shared static blocks (``statics="shared"``) are
    separate arrays and have no slots here.

    Reads nothing on the host: supports JAX JIT, torch.compile and CUDA graph capture. A SuiteBatch gives a dict by
    domain (a SuiteObservation a tuple). ValueError for a batch without relation arrays (a Simple-only schema).
    """
    if _of_suite(batch):
        return _by_domain(tuple_columns, batch)
    if not hasattr(batch, "relation_args"):
        raise ValueError("mymyr: encoding: the batch has no relation arrays (its schema's outputs are 'simple' only)")
    bounds, tuples = _array(batch, "relation_arg_offsets"), _array(batch, "relation_offsets")
    xp = _namespace(bounds)
    slots = _arange(bounds, _array(batch, "relation_args").shape[0])
    relations, cells = batch.num_relations, bounds.shape[0] - 1
    if cells == 0:
        return TupleColumns(*(_wide(slots * 0) for _ in range(3)), slots < 0)
    graphs = _graphs(batch, _array(batch, "entity_offsets"))
    used = graphs * relations  # the cells of the live graphs come first
    end = bounds[used] if isinstance(used, int) else xp.take(bounds, used)
    live = slots < end
    ascending = xp.where(_arange(bounds, cells + 1) <= used, bounds, end)
    # The last cell that starts at or before a slot: cells without arguments repeat their neighbour's offset.
    cell = xp.where(live, _search(ascending, slots, "right") - 1, 0)
    offset = xp.where(live, slots - bounds[cell], 0)
    width, count = bounds[cell + 1] - bounds[cell], tuples[cell + 1] - tuples[cell]
    arity = xp.where(live, width // _at_least(1, count), 1)
    relation = cell // _at_least(1, graphs) if _options(batch)["layout"] == "relation" else cell % relations
    return TupleColumns(_wide(xp.where(live, tuples[cell] + offset // arity, 0)), _wide(offset % arity),
                        _wide(relation), live)


@_where_it_is
def tuple_relation(batch: Any) -> Any:
    """The relation id of each tuple, index dtype ``[T]``, in the order of the batch's tuples.

    T is the number of tuples of a host batch. For a device or JAX batch it is the extent of ``relation_args`` plus that
    of ``num_objects`` times the relations without arguments, which no batch of those shapes exceeds; an index without a
    tuple has relation 0. Shared static blocks are separate. Supports JAX JIT and CUDA graph capture without
    device-to-host reads. A SuiteBatch gives a dict by domain (a SuiteObservation a tuple).
    """
    if _of_suite(batch):
        return _by_domain(tuple_relation, batch)
    used, cell, _, live = _cells(batch)
    if _options(batch)["layout"] == "relation":
        relation = cell // _at_least(1, live)
    else:
        relation = cell % max(batch.num_relations, 1)
    return _cast(_namespace(cell).where(used, relation, 0), cell.dtype)


@_where_it_is
def tuple_graph(batch: Any) -> Any:
    """The graph of each tuple, index dtype ``[T]``, suitable for pooling; T as in ``tuple_relation``.

    An index without a tuple maps to the last live graph (or -1 with no live graphs). Supports JAX JIT and CUDA graph
    capture without device-to-host reads. A SuiteBatch gives a dict by domain (a SuiteObservation a tuple), with graph
    ids local to each domain's batch.
    """
    if _of_suite(batch):
        return _by_domain(tuple_graph, batch)
    used, cell, _, live = _cells(batch)
    if _options(batch)["layout"] == "relation":
        graph = cell % _at_least(1, live)
    else:
        graph = cell // max(batch.num_relations, 1)
    return _cast(_namespace(cell).where(used, graph, live - 1), cell.dtype)


@_where_it_is
def target_tuples(batch: Any) -> Any:
    """The tuple of each target, index dtype ``[targets]``: the goal, subgoal, action or history tuple that the target
    entity stands for, which is the one whose first argument it is. A goal literal that is in several relations, a goal
    and a satisfied goal, has one target and a tuple in each: the first of them, in the relation with the lowest id. -1
    past the live targets.

    Raises ``ValueError`` for a schema without targets, and for horizon batches, whose state nodes are in many tuples and
    whose goal nodes are in a tuple per state (``goal_of_target`` gives the literals of goal targets). Supports
    JAX JIT and CUDA graph capture without device-to-host reads. A SuiteBatch gives a dict by domain (a SuiteObservation
    a tuple), with tuple indices local to each domain's batch.
    """
    if _of_suite(batch):
        return _by_domain(target_tuples, batch)
    if _options(batch)["horizon_mode"] is not None:
        raise ValueError("mymyr: encoding: the targets of a horizon batch are its states and goals, which are no "
                         "single tuples")
    layout = getattr(batch, "_layout", None)
    roles = target_roles(batch.schema) if layout is None else layout.target_roles
    if not hasattr(batch, "target_entity"):
        raise ValueError("mymyr: encoding: the batch has no targets (its schema lists none: targets=())")
    used, cell, place, _ = _cells(batch)
    targets, args = _array(batch, "target_entity"), _array(batch, "relation_args")
    xp = _namespace(targets)
    index = _arange(targets, targets.shape[0])
    entity_role = _array(batch, "entity_role")
    entities = entity_role.shape[0]
    if 0 in (args.shape[0], targets.shape[0], entities):  # no target is live, and nothing can be gathered
        return index * 0 - 1
    offsets, arg_offsets = _array(batch, "relation_offsets"), _array(batch, "relation_arg_offsets")
    after = xp.where(used, cell + 1, 0)  # a batch without graphs has no second offset
    arity = (arg_offsets[after] - arg_offsets[cell]) // xp.where(used, offsets[after] - offsets[cell], 1)
    used = used & (arity > 0)
    first = args[xp.where(used, arg_offsets[cell] + place * arity, 0)]
    first = xp.where(used, first, 0)
    role = entity_role[first]
    leads = role == roles[0]
    for other in roles[1:]:
        leads = leads | (role == other)
    # the least tuple that each entity leads; one more entry takes the tuples that no target leads
    slot = xp.where(used & leads, first, entities)
    none = slot.shape[0]
    tuples = _arange(targets, none)
    owner = _arange(targets, entities + 1) * 0 + none
    if xp is np:
        np.minimum.at(owner, slot, tuples)
    elif xp.__name__ == "torch":
        owner = owner.scatter_reduce(0, _wide(slot), tuples, "amin")
    else:
        owner = owner.at[slot].min(tuples)
    target_offsets = _array(batch, "target_offsets")
    live = index < _end(batch, target_offsets)
    found = owner[xp.where(live, targets, 0)]
    return _cast(xp.where(live & (found < none), found, -1), targets.dtype)
