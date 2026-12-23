"""What the calls of ``mymyr.encoding.wl`` on the arrays of a framework share (``_wl_torch``, ``_wl_jax``): the rules,
one for each schema, set of ignored names and kind of neighbours, the checked options of a call, and the errors that it
raises."""

import threading
from typing import Any, NamedTuple

from mymyr._core import _encoding_wl as _core

__all__ = ["HIERARCHY", "TOO_LARGE", "Call", "Handles", "Rule", "checked", "cut", "entities_of", "may_be_too_large", "rule_of",
           "too_large"]

HIERARCHY = "encoding.wl.hierarchy"  # the call that its waits for a device are announced as (mymyr._waits)
TOO_LARGE = 1  # the status bit of a graph above the limit of the entities, and of a batch above its capacities
_NO_GRAPH = 2**64 - 1  # the second word of a status that names no graph


class Rule:
    """How the graphs of the batches of a schema are read: the names to ignore and the kind of neighbours. It is there
    for good, as its handles and the copies of it in the memory of devices are."""

    __slots__ = ("__weakref__", "native", "layout", "arrays", "at")

    def __init__(self, layout: Any, ignore: tuple, neighbors: Any):
        self.native = _core.Rule(layout.schema, ignore, neighbors)
        self.layout = layout
        self.arrays = tuple(self.native.arrays)  # (name, dtype) of the arrays that a call takes
        self.at = {name: i for i, (name, _) in enumerate(self.arrays)}

    def extents(self, arrays: Any, entities: Any) -> tuple:
        """The graphs, entities and tuples of the results for the arrays of a batch."""
        graphs = arrays[self.at["num_objects"]].shape[0]
        if self.layout.emits_relations:
            return (graphs, entities,
                    arrays[self.at["relation_args"]].shape[0] + graphs * self.layout.argumentless_relations)
        return graphs, entities, arrays[self.at["node_label"]].shape[0] - entities


_lock = threading.Lock()
_rules: dict[tuple, Rule] = {}


def rule_of(layout: Any, ignore: Any, neighbors: Any) -> Rule:
    """The rule of a layout (``_device.layout_of``), the same one for the same names in any order."""
    key = (layout, ignore, neighbors)
    try:
        rule = _rules.get(key)
    except TypeError:  # a name that is no string
        rule = None
    if rule is not None:
        return rule
    rule = Rule(layout, ignore, neighbors)  # raises for names and neighbours that are none
    same = (layout, tuple(sorted(set(ignore))), neighbors)
    with _lock:
        rule = _rules.setdefault(same, rule)
        _rules[key] = rule
        return rule


class Handles:
    """The handle of each rule in the registry of a framework, which it enters at its first use."""

    def __init__(self, register: Any):
        self._register = register
        self._of: dict[Rule, int] = {}
        self._lock = threading.Lock()

    def __call__(self, rule: Rule) -> int:
        handle = self._of.get(rule)
        if handle is None:
            with self._lock:
                handle = self._of.get(rule)
                if handle is None:
                    handle = self._of[rule] = self._register(rule)
        return handle


class Call(NamedTuple):
    """The checked options of a call. ``max_entities`` 0: the default of the level. ``rounds``: of ``stable`` the most
    rounds of a step."""

    stable: bool
    k: int
    oblivious: bool
    rounds: int
    max_entities: int

    def request(self, tuples: bool) -> tuple:
        """The options as the native calls take them."""
        return self.stable, self.k, self.oblivious, self.rounds, self.max_entities, tuples


def checked(layout: Any, stable: bool, k: Any, variant: Any, ignore: Any, neighbors: Any, rounds: Any,
            max_rounds: Any, max_entities: Any, threads: Any) -> tuple[Rule, Call]:
    """The rule and the options of a call on a batch of the layout, or the error that a host batch gives for them."""
    rule = rule_of(layout, ignore, neighbors)
    _, k, oblivious, rounds, max_entities, _ = rule.native.request(
        stable, k=k, variant=variant, rounds=rounds, max_rounds=max_rounds, max_entities=max_entities, threads=threads)
    return rule, Call(stable, k, oblivious, rounds, max_entities)


def entities_of(batch: Any, layout: Any) -> Any:
    """The extent of the entities of the results for a batch of a framework's arrays."""
    if layout.entity_arrays:
        return batch._arrays["entity_role"].shape[0]
    if batch._entity_capacity is None:
        raise ValueError("mymyr: wl: the batch does not say how many entities it has: give "
                         "DeviceFlatBatch.from_arrays the entity_capacity= of the call that encoded it")
    return batch._entity_capacity


def cut(name: str, array: Any, extents: Any) -> Any:
    """The first entries of an array of a batch, as many as ``extents`` (``_Layout.live``) has for its name."""
    extent = extents.get(name)
    return array if extent is None else array[:, :extent] if name == "edge_index" else array[:extent]


def may_be_too_large(call: Call, entities: Any) -> bool:
    """Whether a graph of a batch with so many entities can be above the limit of the call."""
    return call.k > 1 and entities > _core.entity_limit(call.k, call.k, call.max_entities)


def too_large(call: Call, word: int) -> ValueError:
    """The error of the host for the graph and its entities that the second word of a status names, or that for a batch
    with more entities than its extent."""
    word &= _NO_GRAPH
    if word == _NO_GRAPH:
        return ValueError("mymyr: wl: the batch has more entities than the entity_capacity= that it was made with")
    graph, count = word >> 32, word & 0xFFFFFFFF
    level, limit = call.k, _core.entity_limit(call.k, call.k, call.max_entities)
    if call.stable and call.k == 3:  # level 2 comes before it, and refuses the graphs above its own limit
        below = _core.entity_limit(2, call.k, call.max_entities)
        level, limit = (2, below) if count > below else (level, limit)
    return ValueError(f"mymyr: wl: graph {graph} has {count} entities, k={level} takes graphs of up to {limit}: "
                      "take a smaller k, leave relations out with ignore=, or raise max_entities=")
