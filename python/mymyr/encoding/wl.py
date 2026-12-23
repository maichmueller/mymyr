"""The Weisfeiler-Leman hierarchy of encoded batches: which graphs, entities and tuples of an encoding can be told
apart, after how many rounds of colour refinement, and at which level.

``hierarchy`` answers it for a set of states: a table with a step per round of level 1 and one for each variant of the
levels above it, and with labels (a value per state, say) how many classes of a step hold several labels::

    from mymyr.encoding import wl

    h = wl.hierarchy(encoder.encode(states), distance)
    print(h)
    h.needed                    # the first step that decides every label: its k, variant and round
    h.pairs()                   # two states with one colour and two labels, for every such colour

``refine`` gives the colours after 0, 1, ... rounds, ``stable`` those that no further round refines, and ``conflicts``
compares any colours with labels. A colour is a 64-bit hash that depends on the graph alone, so colours of different
batches of a schema are comparable. Level 1 is the refinement that bounds message passing over the relations; the levels
2 and 3 colour pairs and triples of entities, each in an oblivious and a finer folklore variant.

A graph is what the batch holds: entities with their roles and fields, and the tuples of the relations with their
values. The calls take the batches of every encoder: in host memory (``FlatBatch``), as torch tensors
(``DeviceFlatBatch``) and as JAX arrays (``JaxFlatBatch``), on the CPU or a CUDA device. The colours are computed where
the batch is, the same ones everywhere; ``refine`` and ``stable`` give them as arrays of its framework, ``hierarchy``
counts classes on the host. The batch of a suite (``SuiteBatch``, or the observation of an environment over one) gives a
dict of results by domain. docs/wl.md explains the levels and how to read the table.
"""

from __future__ import annotations

import itertools
import operator
from collections.abc import Iterable, Iterator, Mapping, Sequence
from contextlib import AbstractContextManager, contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, NamedTuple, TypeAlias

import numpy as np

from mymyr._core import _encoding_wl as _core
from mymyr._core._encoding_wl import HASH_VERSION
from mymyr._waits import read_scope
from mymyr.encoding._suite import SuiteBatch
from mymyr.encoding._wl_call import HIERARCHY
from mymyr.encoding._wl_source import (
    ArraySource,
    HostSource,
    calls_of,
    host_batch,
    place_of,
    read_arrays,
    refuse_traced,
    source_of,
)
from mymyr.rl._ops import host_array

if TYPE_CHECKING:
    from mymyr.rl import ThreadPool

__all__ = [
    "HASH_VERSION",
    "Hierarchy",
    "Neighbors",
    "Refinement",
    "Stable",
    "Step",
    "Variant",
    "conflicts",
    "hierarchy",
    "refine",
    "stable",
]

Variant: TypeAlias = Literal["folklore", "oblivious"]
Neighbors: TypeAlias = Literal["multiset", "set"]

# same_graph compares one pair of each of the first mixed classes
_PAIRS = 1000
_CONFLICTS = "encoding.wl.conflicts"  # the call that its waits for a device are announced as (mymyr._waits)
# the largest limits of max_entities by level (most_entities of mymyr/encoding/wl.hpp)
_MOST_ENTITIES = {2: 65_535, 3: 1_625}
_CARRY = np.uint64(0xD6E8FEB86659FD93)


class Refinement(NamedTuple):
    """The colours of a batch after 0, 1, ..., rounds rounds, a row each: ``graph`` ``[rounds + 1, G]``, ``entity``
    ``[rounds + 1, E]`` and ``tuple`` ``[rounds + 1, T]`` (None with ``tuples=False``), the batch's own tuples in its
    order. At the levels 2 and 3 the colour of an entity is that of the pair or triple of it alone. 0 is no colour.
    uint64 in NumPy, int64 with the same bits in torch, and in JAX uint32 with a last axis of 2 for the halves of a
    colour, the low one first. ``status`` is an int64 (in JAX uint32) scalar, 0 for a batch in host memory, which has
    colours for every graph or raises. A call on tensors or JAX arrays that does not wait for the device puts there what
    it cannot raise: the bits 1, 2 and 4 of a batch that overflowed or is invalid, which has no colours, 1 also for one
    with more entities than the ``entity_capacity`` it was made with, and for graphs above ``max_entities``, which have
    none."""

    graph: Any
    entity: Any
    tuple: Any
    status: Any


class Stable(NamedTuple):
    """The stable colours of a batch: ``graph`` ``[G]``, equal iff no number of rounds tells the graphs apart, and
    ``entity`` ``[E]`` and ``tuple`` ``[T]`` (None with ``tuples=False``), which hold the colour of their graph: equal
    iff no number of rounds tells the two apart in their graphs. ``round`` int32 ``[G]`` is the number of rounds of the
    level and variant that gave a graph more classes: at level 1 the first round with the final ones; at the levels 2
    and 3, whose refinement starts from the stable colours of the step before, 0 also for a graph whose entities all
    differ there; -1 for a graph that ``max_rounds`` cut off, or that has no colours. ``status`` has the bit 8 if a
    graph was cut off, and for tensors and JAX arrays the bits of ``Refinement``. 0 is no colour. The dtypes are those
    of ``Refinement``."""

    graph: Any
    entity: Any
    tuple: Any
    round: Any
    status: Any


@dataclass(frozen=True)
class Step:
    """The classes of a hierarchy's items after ``round`` rounds of level 1 (``variant`` None), or by the stable colours
    of a ``variant`` of level ``k`` above it (``round`` None). With labels, ``mixed`` classes hold items of several
    labels, ``undecided`` items are in them, and ``conflicts`` pairs of items have one colour and two labels; None
    without labels."""

    k: int
    variant: Variant | None
    round: int | None
    classes: int
    mixed: int | None
    undecided: int | None
    conflicts: int | None


def _bad(message: str) -> ValueError:
    return ValueError(f"mymyr: wl: {message}")


def _bad_type(message: str) -> TypeError:
    return TypeError(f"mymyr: wl: {message}")


# ------------------------------------------------------------------------------------------------ batches


def _domains(batch: Any) -> dict[int, Any] | None:
    """The batches of a suite's batch or observation by domain, None for the batch of one schema."""
    if isinstance(batch, SuiteBatch):
        return dict(batch.items())
    if isinstance(batch, tuple) and hasattr(batch, "batches"):  # mymyr.rl's SuiteObservation
        return dict(enumerate(batch.batches))
    return None


def _parts(batch: Any) -> Iterable[Any]:
    """The batches of one schema in a batch: those of a suite's domains, or the batch itself."""
    domains = _domains(batch)
    return [batch] if domains is None else domains.values()


def _names(ignore: Any) -> Any:
    """The names to ignore, which are read for every batch and level, also those of an iterator."""
    return tuple(ignore) if isinstance(ignore, Iterable) and not isinstance(ignore, (str, bytes)) else ignore


def _present(**options: Any) -> None:
    """Refuses None for the options of a call that do not take it. What else they are is checked where the batch is."""
    for name, value in options.items():
        if value is None:
            raise _bad_type(f"{name} must not be None")


def _flag(value: Any, name: str) -> bool:
    if not isinstance(value, (bool, np.bool_)):
        raise _bad_type(f"{name} must be a bool, not {type(value).__name__}")
    return bool(value)


# ------------------------------------------------------------------------------------------------ colours


def refine(batch: Any, rounds: int, k: int = 1, *, variant: Variant = "folklore", ignore: Iterable[str] = (),
           neighbors: Neighbors = "multiset", tuples: bool = True, max_entities: int | None = None, threads: int = 1,
           pool: ThreadPool | None = None) -> Any:
    """The colours of a batch after 0, 1, ..., ``rounds`` rounds of level ``k`` (1, 2 or 3), the same number of rounds
    for every graph: a ``Refinement``, or a dict of them by domain for the batch of a suite.

    Round 0 has the labels, the role of an entity with the values of its fields. In a round of level 1 every tuple reads
    the colours of its entities by position, and every entity takes in the colours of the tuples it is in, each with its
    position. The levels 2 and 3 colour the pairs and triples of a graph's entities, which also take in the pairs or
    triples that differ from them in one place. Row ``L`` bounds a network of ``L`` layers that starts from the roles
    and fields. One that has tuples in its input, unary facts as features of an entity for example, is bounded by row
    ``L + 1``.

    - ``variant``: how a pair or triple takes in the others. ``"folklore"``: for every entity together the ones with it
      in one place; a round takes time cubic (k=2) or quartic (k=3) in the entities of a graph. ``"oblivious"``: for
      every place on its own the ones that differ there, which tells less apart in time quadratic or cubic. Level 1 has
      the same colours in both.
    - ``ignore``: what takes no part, as if the batch did not have it: names of relations, of lanes, ``"goals"`` for the
      relations of the goal itself, or names of value arrays (``"numeric_values"``, ``"history_dt"``,
      ``"<collection>_<field>"``). ``"relation:"``, ``"lane:"`` or ``"value:"`` in front settles a name with two
      meanings. The relations that a definition declares are in the lane ``"custom"`` alone, those for goals too: name
      them one by one.
    - ``neighbors="set"``: tuples of one colour that hold an entity in one position count once, as for a network that
      takes the maximum of its messages. At the levels 2 and 3 so do equal ones of the pairs or triples that one takes
      in. The colour of a graph counts its entities, pairs or triples either way.
    - ``tuples=False`` leaves the colours of the tuples out. Tuples that the batch stores once per instance
      (``statics="shared"``) take part, but have no entry.
    - ``max_entities``: the most entities of a graph at level ``k``, 2 or 3 (None: 512 for k=2, 64 for k=3; at most
      65,535 and 1,625). A larger graph raises ``ValueError``; in a batch of tensors or JAX arrays with capacities it
      has no colours and sets the bit 1 of ``status``.
    - ``threads`` (0: one per hardware thread) or a ``mymyr.rl.ThreadPool`` compute the graphs in parallel in host
      memory; a pool takes no tensors and no JAX arrays.

    The colours of a batch of tensors or JAX arrays are computed where these are, on torch's current stream or XLA's,
    also in a CUDA graph capture, under ``torch.compile``, and in ``jax.jit``, ``lax.scan`` and ``jax.vmap``. A CUDA
    call waits for the device when it is the first one of a schema and its options there, and at the levels 2 and 3 for
    a batch without capacities that may hold a graph above ``max_entities``, to raise for it (not in a capture or a
    compiled function, where ``status`` says it).
    """
    _present(rounds=rounds, k=k, variant=variant, ignore=ignore, neighbors=neighbors, threads=threads)
    parts, ignore, tuples = _domains(batch), _names(ignore), _flag(tuples, "tuples")
    if parts is not None:
        return {domain: refine(part, rounds, k, variant=variant, ignore=ignore, neighbors=neighbors, tuples=tuples,
                               max_entities=max_entities, threads=threads, pool=pool) for domain, part in parts.items()}
    calls = calls_of(batch, pool)
    if calls is not None:
        return Refinement(*calls.refine(batch, rounds, k, variant, ignore, neighbors, tuples, max_entities, threads))
    return Refinement(*_core.refine(host_batch(batch), rounds, k, variant=variant, ignore=ignore, neighbors=neighbors,
                                    tuples=tuples, max_entities=max_entities, threads=threads, pool=pool))


def stable(batch: Any, k: int = 1, *, variant: Variant = "folklore", ignore: Iterable[str] = (),
           neighbors: Neighbors = "multiset", tuples: bool = True, max_rounds: int | None = None,
           max_entities: int | None = None, threads: int = 1, pool: ThreadPool | None = None) -> Any:
    """The colours of level ``k`` (1, 2 or 3) that no further round refines: a ``Stable``, or a dict of them by domain
    for the batch of a suite.

    They depend on the graph alone, not on the rounds that other graphs of the batch need. The refinement goes through
    the steps level 1, 2 oblivious, 2 folklore, 3 oblivious and 3 folklore up to the one asked for, each at least as
    fine as the one before. A graph whose entities all differ at a step is known up to the names of its entities (over
    sets also up to how often it has a tuple): the later steps cost nothing for it, and ``max_entities`` does not count
    it. With k=3, graphs that level 2 has to refine may have 512 entities, or ``max_entities`` if that is more.

    ``max_rounds``: the most rounds of each of these steps. A step whose classes are final after ``s`` rounds needs ``s
    + 1`` of them; a graph that needs more in one of them has the colours 0 and the round -1, and the ``status`` its bit
    8. The other arguments are those of ``refine``, and so is where the call runs and when it waits for a device.
    """
    _present(k=k, variant=variant, ignore=ignore, neighbors=neighbors, threads=threads)
    parts, ignore, tuples = _domains(batch), _names(ignore), _flag(tuples, "tuples")
    if parts is not None:
        return {domain: stable(part, k, variant=variant, ignore=ignore, neighbors=neighbors, tuples=tuples,
                               max_rounds=max_rounds, max_entities=max_entities, threads=threads, pool=pool)
                for domain, part in parts.items()}
    calls = calls_of(batch, pool)
    if calls is not None:
        return Stable(*calls.stable(batch, k, variant, ignore, neighbors, tuples, max_rounds, max_entities, threads))
    out = _core.stable(host_batch(batch), k, variant=variant, ignore=ignore, neighbors=neighbors, tuples=tuples,
                       max_rounds=max_rounds, max_entities=max_entities, threads=threads, pool=pool)
    return Stable(*out[:5])


# ------------------------------------------------------------------------------------------------ classes


def _dense(keys: np.ndarray) -> np.ndarray:
    """The entries numbered by first appearance, int32."""
    if keys.dtype == object:
        numbers: dict[Any, int] = {}
        return np.array([numbers.setdefault("nan" if x != x else (x,), len(numbers)) for x in keys], np.int32)
    _, first, codes = np.unique(keys, return_index=True, return_inverse=True)
    rank = np.empty(len(first), np.int32)
    rank[np.argsort(first)] = np.arange(len(first), dtype=np.int32)
    return rank[codes.reshape(-1)]


def _labels(labels: Any, call: str) -> np.ndarray:
    """The labels of a call as ids. Those of an array have its dtype; those of any other sequence are compared as they
    are, since one dtype for all of them would make 1 and "1" equal, or two large integers beside a float."""
    values = host_array(labels, "labels", call=call)
    if values.ndim != 1:
        raise _bad(f"labels must have one value per item, got an array of shape {values.shape}")
    if not hasattr(labels, "dtype") and values.dtype.kind not in "biu":
        values = np.empty(len(values), object)
        values[:] = [label.item() if hasattr(label, "item") else label for label in labels]
    return _dense(values)


def _colors(colors: Any) -> np.ndarray:
    """Colours or class numbers as ids. The dtypes of colours are uint64, int64 in torch and the halves of JAX."""
    is_torch = type(colors).__module__.split(".")[0] == "torch"
    values = host_array(colors, "colors", call=_CONFLICTS)
    if (not hasattr(colors, "dtype") and values.dtype.kind in "fO" and values.size and
            all(isinstance(color, (int, np.integer)) for color in colors)):
        # NumPy has no integer dtype for a list of small and of large integers
        numbers = [int(color) for color in colors]
        if min(numbers) < 0 or max(numbers) >= 2**64:
            raise _bad(f"colors must be class numbers or 64-bit colours, got integers from {min(numbers)} to "
                       f"{max(numbers)}")
        values = np.array(numbers, np.uint64)
    held = values.dtype == np.uint64 or (is_torch and values.dtype == np.int64)
    if values.dtype == np.uint32 and values.ndim == 2 and values.shape[1] == 2:
        values, held = values[:, 0].astype(np.uint64) | values[:, 1].astype(np.uint64) << np.uint64(32), True
    if values.dtype.kind not in "iu" and values.size:
        raise _bad_type(f"colors must be an array of colours or class numbers, not of {values.dtype}")
    if values.ndim != 1:
        raise _bad(f"colors must have one colour per item, got an array of shape {values.shape}")
    if held and (values == 0).any():
        raise _bad(f"item {int(np.flatnonzero(values == 0)[0])} has the colour 0, which stands for no colour")
    return _dense(values)


def _pairs(ids: np.ndarray, labels: np.ndarray) -> np.ndarray:
    count = int(ids.max(initial=-1)) + 1
    head = np.full(count, len(ids))
    np.minimum.at(head, ids, np.arange(len(ids)))
    other = np.full(count, len(ids))
    at = np.flatnonzero(labels != labels[head[ids]])
    np.minimum.at(other, ids[at], at)
    keep = other < len(ids)
    return np.stack([head[keep], other[keep]], 1).astype(np.int64)


def conflicts(colors: Any, labels: Any) -> np.ndarray:
    """The labels that colours do not decide, int64 ``[P, 2]``: for every colour with several labels its first item and
    the first item of another label, in the order of the first items.

    ``colors``: a colour per item, as ``refine`` and ``stable`` give them in any framework, or class numbers
    (``Hierarchy.classes``) in any other integer dtype. ``labels``: numbers or strings, compared for equality; NaN
    equals NaN. An item with the colour 0, which stands for no colour, raises ``ValueError``. Arrays on a CUDA device
    are copied to the host, so that the call cannot be part of a CUDA graph capture or a compiled function
    (``ValueError``)."""
    refuse_traced("conflicts", colors, labels)
    for given, name in ((colors, "colours"), (labels, "labels")):
        if isinstance(given, Mapping):
            raise _bad_type(f"conflicts takes the {name} of one domain, not a dict by domain: call it for each of them")
    with read_scope(_CONFLICTS, "the colours and labels", colors, labels):
        ids, values = _colors(colors), _labels(labels, _CONFLICTS)
    if len(ids) != len(values):
        raise _bad(f"{len(ids)} colours and {len(values)} labels")
    return _pairs(ids, values)


def _step(k: int, variant: Variant | None, round: int | None, ids: np.ndarray, labels: np.ndarray | None) -> Step:
    count = int(ids.max(initial=-1)) + 1
    if labels is None:
        return Step(k, variant, round, count, None, None, None)
    # the classes by label: a class with several of them is mixed, and its pairs of one label are no conflicts
    size = np.bincount(ids, minlength=count)
    width = int(labels.max(initial=-1)) + 1
    cell, each = np.unique(ids.astype(np.int64) * width + labels, return_counts=True)
    of = cell // max(width, 1)
    mixed = np.bincount(of, minlength=count) > 1
    alike = np.zeros(count, np.int64)
    np.add.at(alike, of, each * each)
    pairs = int((size * size - alike).sum()) // 2
    return Step(k, variant, round, count, int(mixed.sum()), int(size[mixed].sum()), pairs)


def _name(k: int, variant: str | None) -> str:
    return f"k={k}" if k == 1 or variant is None else f"k={k} {variant}"


def _meaning(step: Step, over_sets: bool) -> list[str]:
    """What the first step that decides every label says about the labels, as lines of the table."""
    if step.k == 1:
        if step.round == 0:
            return ["the entities with their roles and fields are enough, without a message"]
        layers = f"{step.round} layer{'' if step.round == 1 else 's'}"
        return [f"message passing{' that takes maxima' if over_sets else ''} can tell them apart with {layers}"]
    if (step.k, step.variant) == (2, "oblivious"):
        missed = "what k=1 misses: two facts about one pair of entities, or a fact that holds an entity twice"
        if over_sets:
            return [f"{missed},", "or a pair without a fact, or how many facts there are"]
        return [missed, "(if no fact has more than two places, relations for these cases make k=1 enough)"]
    if step.k == 2:
        return ["what k=2 oblivious misses: how two entities are connected over a third, as in a cycle"]
    if step.variant == "oblivious":
        facts = "facts about three entities" if over_sets else "two facts about the same three entities"
        return [f"what k=2 folklore misses: {facts}"]
    return ["what k=3 oblivious misses: how three entities are connected over a fourth"]


class Hierarchy:
    """The classes of a set of graphs, entities or tuples, step by step (``hierarchy``). ``str()`` is a table with a row
    per step. Immutable.

    - ``of``: what the items are, as the call said it: ``"graph"``, ``"target"`` or the name of a relation.
    - ``steps``: a ``Step`` for every round of level 1 up to the one after which no class changes, then one for the
      stable colours of each variant of the levels above it. Each step is at least as fine as the one before.
    - ``needed``: the first ``Step`` that decides every label, None if no step does, or without labels.
    - ``same_graph``: int8 ``[P]``, for each row of ``pairs()`` whether the two items are one up to the names of the
      entities, without what ``ignore`` left out: 1 they are, so nothing computed from the graphs tells them apart, 0
      they are not, -1 it was not found out (the search is bounded, and only the first 1,000 pairs are compared). None
      without labels.
    """

    def __init__(self, of: str, steps: Sequence[Step], ids: Sequence[np.ndarray], labels: np.ndarray | None,
                 same_graph: np.ndarray | None, *, ignores: bool = False, over_sets: bool = False) -> None:
        """`ignores`, `over_sets`: whether the call had names to ignore and neighbors="set", for the table."""
        self.of = of
        self.steps = tuple(steps)
        self.same_graph = same_graph
        self._ids = tuple(ids)
        self._labels = labels
        self._ignores, self._over_sets = ignores, over_sets
        for array in (*self._ids, labels, same_graph):
            if array is not None:
                array.flags.writeable = False

    @property
    def needed(self) -> Step | None:
        return next((step for step in self.steps if step.mixed == 0), None)

    def _at(self, k: int | None, round: int | None, variant: str | None) -> int:
        if variant is not None:
            _variant(variant)
        if k is None and round is None and variant is None:
            return len(self.steps) - 1
        if k is None and round is None:
            raise _bad(f"variant={variant!r} needs the level k")
        k = 1 if k is None else _int(k, "k")
        found = [i for i, step in enumerate(self.steps) if step.k == k and (k == 1 or variant in (None, step.variant))]
        if not found:
            last = self.steps[-1]
            raise _bad(f"the hierarchy has no step {_name(k, variant)}, its last one is {_name(last.k, last.variant)}")
        if round is None:
            return found[-1]
        if k != 1:
            raise _bad(f"the level k={k} has its stable classes alone, no round {round!r}")
        round = _int(round, "round")
        if round < 0:
            raise _bad(f"round must be at least 0, got {round}")
        return found[min(round, len(found) - 1)]

    def classes(self, k: int | None = None, round: int | None = None, variant: Variant | None = None) -> np.ndarray:
        """The class of every item, int32 ``[N]``, numbered by first appearance: of the last step, of the last step of
        level ``k`` or of its ``variant``, or after ``round`` rounds of level 1. After the last round of the table no
        class changes, so a later one gives the same classes."""
        return self._ids[self._at(k, round, variant)]

    def pairs(self, k: int | None = None, round: int | None = None, variant: Variant | None = None) -> np.ndarray:
        """``conflicts(classes(k, round, variant), labels)``: for every class with several labels its first item and the
        first one of another label."""
        if self._labels is None:
            raise _bad("pairs() needs the labels of the items: hierarchy(batches, labels)")
        return _pairs(self.classes(k, round, variant), self._labels)

    def __repr__(self) -> str:
        step = self.needed
        needed = None if step is None else _name(step.k, step.variant) + ("" if step.k > 1 else f" round={step.round}")
        labels = "" if self._labels is None else f", needed={needed}"
        return f"Hierarchy({len(self._ids[0])} {self._items()}, {len(self.steps)} steps{labels})"

    def _items(self) -> str:
        relation = self.of.removeprefix("relation:")
        return {"graph": "graphs", "target": "targets"}.get(self.of, f"tuples of {relation!r}")

    def __str__(self) -> str:
        labels, last = self._labels, self._at(1, None, None)
        names = ["k", "variant", "round ", "classes"] + ([] if labels is None else ["mixed", "undecided", "conflicts"])
        rows = [names]
        for i, step in enumerate(self.steps):
            round = "stable" if step.round is None else f"{step.round}{'*' if i == last else ' '}"
            counts = [step.classes] + ([] if labels is None else [step.mixed, step.undecided, step.conflicts])
            rows.append([str(step.k), step.variant or "-", round, *map(str, counts)])
        widths = [max(map(len, column)) for column in zip(*rows, strict=True)]
        title = f"WL hierarchy of {len(self._ids[0])} {self._items()}"
        if labels is not None:
            title += f", {int(labels.max(initial=-1)) + 1} labels"
        lines = [title, *("  " + "  ".join(x.rjust(w) for x, w in zip(row, widths, strict=True)) for row in rows),
                 "  * no later round changes a class"]
        if labels is None:
            return "\n".join(lines)
        if self.needed is None:
            lines.append("  no level here decides every label")
        else:
            step = self.needed
            rounds = "" if step.round is None else f" after {step.round} round{'' if step.round == 1 else 's'}"
            lines.append(f"  every label is decided at {_name(step.k, step.variant)}{rounds}")
            lines += [f"  {line}" for line in _meaning(step, self._over_sets)]
        if self.same_graph is not None and len(self.same_graph):
            lines += ["  one pair of each mixed class:", *self._pairs_by_kind(self.same_graph)]
        return "\n".join(lines)

    def _pairs_by_kind(self, same_graph: np.ndarray) -> list[str]:
        """How many pairs are what, a line for each case that there is."""
        item = self.of if self.of in ("graph", "target") else "tuple"
        without = " without what ignore leaves out" if self._ignores else ""
        # what goes beyond the last step, whose pairs these are
        finer = "the folklore variant or a higher k" if self.steps[-1].variant == "oblivious" else "a higher k"
        if self._over_sets:
            finer = f"neighbors='multiset'{',' if ' or ' in finer else ' or'} {finer}"
        compared = same_graph[:_PAIRS]
        cases = [(np.count_nonzero(compared == 1), f"one {item} up to names{without}, which no k tells apart"),
                 (np.count_nonzero(compared == 0), f"two {item}s{without}, which {finer} tells apart"),
                 (np.count_nonzero(compared == -1), "the bounded search did not find out"),
                 (len(same_graph) - len(compared), f"not compared: only the first {_PAIRS} pairs are")]
        return [f"{count:6}  {what}" for count, what in cases if count]


# ------------------------------------------------------------------------------------------------ hierarchies


def _mix(x: np.ndarray) -> np.ndarray:
    """The mix of the colours (mymyr/encoding/wl.hpp)."""
    x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return x ^ (x >> np.uint64(31))


class _Items(NamedTuple):
    """The items of a batch: the graph of each and, for entities and tuples, its index in the batch."""

    graph: np.ndarray
    node: np.ndarray | None


class _Of(NamedTuple):
    """What the items of a hierarchy are."""

    kind: str  # "graph", "entity" or "tuple"
    relation: int

    @staticmethod
    def parse(of: str, source: HostSource | ArraySource) -> _Of:
        if not isinstance(of, str):
            raise _bad_type(f"of must be a string, not {type(of).__name__}")
        if of == "graph":
            return _Of("graph", -1)
        if of == "target":
            if not source.has("target_entity"):
                raise _bad("of='target' needs the targets of the encoding, and the batch has none: encode with "
                           "target_sources=, or declare relations with a target per tuple")
            return _Of("entity", -1)
        schema = source.schema
        name = of.removeprefix("relation:")
        if name not in schema.relation_names:
            raise _bad(f"of names {of!r}, which is neither 'graph' nor 'target' nor a relation of the schema")
        relation = schema.relation_names.index(name)
        if schema.options["statics"] == "shared" and schema.relation_lanes[relation] == "static":
            raise _bad(f"of={of!r} is a static relation, whose tuples the batch stores once per instance "
                       "(statics='shared'): encode with statics='repeat'")
        return _Of("tuple", relation)

    def items(self, source: HostSource | ArraySource) -> _Items:
        graphs, schema = source.graphs, source.schema
        if self.kind == "graph":
            return _Items(np.arange(graphs), None)
        if self.kind == "entity":
            arrays = source.arrays(("entity_offsets", "target_offsets", "target_entity"))
            node = np.asarray(arrays["target_entity"][: arrays["target_offsets"][graphs]], np.int64)
            return _Items(np.searchsorted(arrays["entity_offsets"][: graphs + 1], node, side="right") - 1, node)
        if "relations" in schema.options["outputs"]:
            relations = len(schema.relation_names)
            offsets = source.arrays(("relation_offsets",))["relation_offsets"]
            counts = np.diff(np.asarray(offsets[: graphs * relations + 1], np.int64))
            cell = np.repeat(np.arange(graphs * relations), counts)
            by_relation = schema.options["layout"] == "relation"
            relation, graph = (cell // graphs, cell % graphs) if by_relation else (cell % relations, cell // relations)
        else:  # the Simple graph alone: the tuples of a graph are its nodes behind those of its entities
            arrays = source.arrays(("node_offsets", "entity_offsets", "node_label"))
            nodes = np.asarray(arrays["node_offsets"][: graphs + 1], np.int64)
            graph = np.repeat(np.arange(graphs), np.diff(nodes))
            place = np.arange(len(graph)) - nodes[graph]
            is_tuple = place >= np.diff(np.asarray(arrays["entity_offsets"][: graphs + 1], np.int64))[graph]
            roles = len(schema.entity_role_names)
            relation, graph = arrays["node_label"][: len(graph)][is_tuple] - roles, graph[is_tuple]
        node = np.flatnonzero(relation == self.relation)
        return _Items(graph[node], node)


def _colors_of(items: _Items, graph: np.ndarray, own: np.ndarray | None, raw: bool) -> np.ndarray:
    """The colours of the items, given those of the graphs and their own as entities or tuples (None for graphs): a
    stable one holds that of the graph, the one of a round (`raw`) is joined with it."""
    if own is None:
        return graph[items.graph]
    return _mix(graph[items.graph] * _CARRY + own) if raw else own


def _is_one(batches: Any) -> bool:
    """Whether it stands for one batch (or none, which is refused where it is read), of a schema or a suite."""
    return _domains(batches) is not None or not isinstance(batches, Iterable)


@contextmanager
def _naming(batch: int | None) -> Iterator[None]:
    """Errors about one of several batches name it: its number, None for one batch alone."""
    try:
        yield
    except (TypeError, ValueError) as error:
        if batch is None or not str(error).startswith("mymyr: "):
            raise
        said = str(error).removeprefix("mymyr: ").removeprefix("wl: ")
        raise type(error)(f"mymyr: wl: batch {batch}: {said}") from None


class _Batches:
    """The batches of a call, for a pass over level 1 and one per step above it: what the first pass finds holds for the
    later ones."""

    def __init__(self, batches: Any, of: str, pool: Any, begun: Iterator[Any] | None = None) -> None:
        """`begun`: a pass over the batches that has not given any, for the first one."""
        self.single = _is_one(batches)
        self.batches = [batches] if self.single else batches
        # those of a list are there for good, any other iterable can give other ones
        self.held: list[HostSource | ArraySource] | None = (
            [] if self.single or isinstance(batches, (list, tuple)) else None)
        self.begun = begun
        self.name, self.pool = of, pool
        self.of: _Of | None = None
        self.schema = 0
        self.items: list[_Items] = []
        self.contents: list[tuple[int, int]] = []

    def __iter__(self) -> Iterator[tuple[int, HostSource | ArraySource, _Items]]:
        if self.of is not None and self.held is not None:
            for i, source in enumerate(self.held):
                yield i, source, self.items[i]
            return
        first = self.of is None
        count = 0
        batches, self.begun = self.begun or self.batches, None
        for i, batch in enumerate(batches):
            with self.within(i):
                source = source_of(batch, self.pool)
                self._take(i, source, first)
            count = i + 1
            yield i, source, self.items[i]
        if first and count == 0:
            raise _bad("there is no batch")
        if count != len(self.items):
            raise self._changed()

    def _take(self, i: int, source: HostSource | ArraySource, first: bool) -> None:
        schema = source.schema
        if self.of is None:
            self.of, self.schema = _Of.parse(self.name, source), schema.schema_fingerprint
        if schema.schema_fingerprint != self.schema:
            raise _bad("the schema is not that of the first batch: the colours of a hierarchy are of one encoding")
        # of an iterable that a later pass can find changed, a checksum of the arrays
        content = source.graphs, 0 if self.held is not None else source.checksum()
        if first:
            self.items.append(self.of.items(source))
            self.contents.append(content)
            if self.held is not None:
                self.held.append(source)
        elif i >= len(self.items) or content != self.contents[i]:
            raise self._changed()

    @staticmethod
    def _changed() -> ValueError:
        return _bad("the batches are not those of the first pass over them: they are read once per level and variant, "
                    "so the iterable must give the same batches each time")

    def within(self, i: int) -> AbstractContextManager[None]:
        """The calls for a batch, whose errors name it by its number in the iterable that the caller gave."""
        number = self.batches.numbers[i] if isinstance(self.batches, _DomainOf) else i
        return _naming(None if self.single else number)


class _DomainOf:
    """The batches of one domain in an iterable of suites' batches."""

    def __init__(self, suites: Iterable[Any], domain: int) -> None:
        self.suites, self.domain = suites, domain
        self.numbers: list[int] = []  # those of the suites that have the domain, as far as the last pass came

    def __iter__(self) -> Iterator[Any]:
        self.numbers.clear()
        for i, suite in enumerate(self.suites):
            parts = _domains(suite)
            if parts is None:
                raise _bad_type(f"the batches are of suites, but one is a {type(suite).__name__}")
            if self.domain in parts:
                self.numbers.append(i)
                yield parts[self.domain]


def _by_domain(batches: Any, first: Any, begun: Iterator[Any] | None) -> dict[int, Any] | None:
    """The batches of each domain for the batch of a suite or an iterable of them, else None. `first` and `begun`: the
    first batch of a pass over the iterable, and the rest of it."""
    parts = _domains(batches)
    if parts is not None or first is None or begun is None or _domains(first) is None:
        return parts
    domains = {domain for suite in itertools.chain([first], begun) for domain in _domains(suite) or ()}
    return {domain: _DomainOf(batches, domain) for domain in sorted(domains)}


def _int(value: Any, name: str) -> int:
    try:
        return operator.index(value)
    except TypeError:
        raise _bad_type(f"{name} must be an int, not {type(value).__name__}") from None


def _level(k: Any) -> int:
    k = 2 if k is None else _int(k, "k")
    if k not in (1, 2, 3):
        raise _bad(f"k must be 1, 2 or 3, got {k}")
    return k


def _max_entities(value: Any, k: int) -> int | None:
    """The limit of the levels up to `k`, checked before any of them runs: the steps may end below the first that uses
    it."""
    if value is None:
        return None
    value, most = _int(value, "max_entities"), _MOST_ENTITIES.get(k)
    if value < 1 or (most is not None and value > most):
        limits = ">= 1" if most is None else f"in [1, {most}]"
        raise _bad(f"max_entities must be None or an int {limits}, got {value}")
    return value


def _variant(variant: Any) -> str:
    if variant not in ("folklore", "oblivious"):
        raise _bad(f"variant must be 'folklore' or 'oblivious', got {variant!r}")
    return variant


def hierarchy(batches: Any, labels: Any = None, *, k: int | None = None, variant: Variant = "folklore",
              of: str = "graph", ignore: Iterable[str] = (), neighbors: Neighbors = "multiset",
              max_entities: int | None = None, threads: int = 1, pool: ThreadPool | None = None) -> Any:
    """The classes of a set of items by the rounds of level 1 and then by the stable colours of the levels above it, the
    oblivious variant of each and then the folklore one: a ``Hierarchy``, or a dict of them by domain for the batches of
    a suite.

    - ``batches``: one batch, or an iterable of batches of one schema, of any frameworks and on any devices. An iterator
      is turned into a list; anything else is iterated once for level 1, once per step above it with classes to split
      and once more for ``same_graph``, so that a sequence that encodes its batches when it is iterated needs the memory
      of one. An iterable of the batches of suites is iterated once to find the domains and then that often for each of
      them: a list is faster where the batches fit in memory.
    - ``labels``: one per item, batch after batch, compared for equality (NaN equals NaN): numbers or strings. For the
      batches of a suite a dict by domain: ``{d: labels[batch.rows[d]] for d in batch}`` with a label per row of a
      ``SuiteBatch``. With labels no level or variant follows the one that decides them all; the rounds of level 1 are
      all there, so that the last step may be a later one than ``needed``.
    - ``k``: the highest level, 1 to 3 (None: 2). ``variant="oblivious"`` leaves out the folklore step of that level.
    - ``of``: what the items are. ``"graph"``: the graphs. ``"target"``: the entities of ``batch.target_entity``. The
      name of a relation (``"relation:<name>"`` for one called graph or target): its tuples, graph after graph. An
      entity or a tuple counts together with its graph.
    - ``max_entities``: the most entities of a graph at level ``k``, 2 or 3 (None: 512 and 64). Only graphs that share
      their class and whose entities do not all differ at the step before count. With k=3, level 2 takes graphs of up
      to 512 entities, or of ``max_entities`` if that is more.

    ``ignore``, ``neighbors``, ``threads`` and ``pool`` are those of ``refine``. The colours are computed where a batch
    is and copied to the host, which counts the classes: the call waits for a device and cannot be part of a CUDA graph
    capture or a compiled function (``ValueError``). A batch that overflowed its capacities or is invalid raises
    ``ValueError``.
    """
    refuse_traced("hierarchy")
    _present(variant=variant, ignore=ignore, neighbors=neighbors, threads=threads)
    k = _level(k)
    options = {"k": k, "variant": _variant(variant), "ignore": _names(ignore), "neighbors": neighbors,
               "max_entities": _max_entities(max_entities, k), "threads": threads, "pool": pool}
    if isinstance(batches, Iterator):
        batches = list(batches)
    single = _is_one(batches)
    if not single and not isinstance(batches, (list, tuple)):
        # the iterable makes its batches in code of its own, whose waits are not those of this call: what this one reads
        # is announced as it is read
        return _hierarchies(batches, labels, of, pool, options)
    given = [*labels.values()] if isinstance(labels, Mapping) else [labels]
    for i, batch in enumerate([batches] if single else batches):
        with _naming(None if single else i):
            for part in _parts(batch):
                given += [*read_arrays("hierarchy", part), place_of(part)]
    with read_scope(HIERARCHY, "the colours of the items", *given):
        return _hierarchies(batches, labels, of, pool, options)


def _hierarchies(batches: Any, labels: Any, of: str, pool: Any, options: dict[str, Any]) -> Any:
    """The hierarchy of the batches of a schema, or those of the domains of the batches of a suite."""
    # the pass that finds out what the batches are is the first one over those of one schema
    begun = None if _is_one(batches) else iter(batches)
    first = None if begun is None else next(begun, None)
    domains = _by_domain(batches, first, begun)
    if domains is None:
        begun = None if first is None else itertools.chain([first], begun)
        return _hierarchy(_Batches(batches, of, pool, begun), labels, **options)
    if labels is not None and not isinstance(labels, Mapping):
        each = "batch" if isinstance(batches if first is None else first, SuiteBatch) else "range(len(batch.batches))"
        raise _bad_type(f"the labels of a suite's batches are a dict by domain, not {type(labels).__name__}: with a "
                        f"label per row of the batch, {{d: labels[batch.domain == d] for d in {each}}}")
    if labels is not None and set(labels) != set(domains):
        raise _bad(f"the labels are of the domains {sorted(labels)}, the batches of {sorted(domains)}")
    return {domain: _hierarchy(_Batches(part, of, pool), None if labels is None else labels[domain], **options)
            for domain, part in domains.items()}


def _hierarchy(batches: _Batches, labels: Any, *, k: int, variant: str, ignore: Iterable[str], neighbors: str,
               max_entities: int | None, threads: int, pool: ThreadPool | None) -> Hierarchy:
    call: dict[str, Any] = {"ignore": ignore, "neighbors": neighbors, "threads": threads, "pool": pool}
    values = None if labels is None else _labels(labels, HIERARCHY)
    rounds = _first_level(batches, call)
    kind = batches.of.kind
    count = len(rounds[0])
    if values is not None and len(values) != count:
        raise _bad(f"{len(values)} labels for {count} items")
    ids = [_dense(colors) for colors in rounds]
    del rounds
    # over a set the number of classes can stay for a round and grow again: only the last one is final
    final = int(ids[-1].max(initial=-1))
    ids = ids[:next(i for i, x in enumerate(ids) if int(x.max(initial=-1)) == final) + 1]
    steps = [_step(1, None, i, x, values) for i, x in enumerate(ids)]
    above = [(level, each) for level in range(2, k + 1) for each in ("oblivious", "folklore")]
    # the items of graphs whose entities all differ: these are known up to names, so their classes are final
    settled = np.zeros(count, bool)
    for level, each in above[:len(above) - (variant == "oblivious")]:
        if steps[-1].mixed == 0:
            break
        limit = None if max_entities is None else _core.entity_limit(level, k, max_entities)
        # a class of one item stays one; of the others every graph is refined, so that their colours compare
        now = ids[-1].astype(np.int64)
        shared = (np.bincount(now, minlength=1)[now] > 1) & ~settled
        colors = np.zeros(count, np.uint64)
        start = 0
        for i, source, items in batches if shared.any() else ():
            part = slice(start, start + len(items.graph))
            start = part.stop
            asked = np.zeros(source.graphs, np.uint8)
            asked[items.graph[shared[part]]] = 1
            if asked.any():
                with batches.within(i):
                    out = source.stable(level, kind, items.node, variant=each, max_entities=limit, graphs=asked, **call)
                colors[part] = np.where(shared[part], _colors_of(items, out.graph, out.own, False), 0)
                settled[part] |= out.settled[items.graph] != 0
        finer = _dense(colors)
        ids.append(_dense(now * (int(finer.max(initial=-1)) + 1) + finer))
        steps.append(_step(level, each, None, ids[-1], values))
    same = None if values is None else _same_graph(batches, _pairs(ids[-1], values), ignore, threads, pool)
    return Hierarchy(batches.name, steps, ids, values, same, ignores=bool(ignore), over_sets=neighbors == "set")


def _first_level(batches: _Batches, call: dict[str, Any]) -> list[np.ndarray]:
    """The colours of all items after 0, 1, ... rounds of level 1, up to the round after which each graph has its stable
    colours: those of a graph are the stable ones from the round on after its classes are final."""
    parts: list[list[np.ndarray]] = []
    for i, source, items in batches:
        kind = batches.of.kind
        with batches.within(i):
            last = source.stable(1, kind, items.node, **call)
            rounds = int(last.round.max(initial=-1)) + 1
            rows = source.refine(rounds, kind, items.node, **call)
        stable_colors = _colors_of(items, last.graph, last.own, False)
        if (stable_colors == 0).any():
            raise _bad(f"ignore leaves out {int((stable_colors == 0).sum())} of the {len(items.graph)} items that "
                       f"of={batches.name!r} asks for")
        after = last.round[items.graph]
        parts.append([np.where(r > after, stable_colors,
                               _colors_of(items, rows.graph[r], None if rows.own is None else rows.own[r], True))
                      for r in range(rounds + 1)])
    return [np.concatenate([part[min(r, len(part) - 1)] for part in parts]) for r in range(max(map(len, parts)))]


def _same_graph(batches: _Batches, pairs: np.ndarray, ignore: Iterable[str], threads: int,
                pool: ThreadPool | None) -> np.ndarray:
    """int8 per pair of items: 1 one up to the names of the entities, 0 two, -1 not found out."""
    out = np.full(len(pairs), -1, np.int8)
    asked = pairs[:_PAIRS].reshape(-1)
    if len(asked):
        held = _core.Pairs(len(asked) // 2)
        start = 0
        for i, source, items in batches:
            slots = np.flatnonzero((asked >= start) & (asked < start + len(items.graph)))
            at = asked[slots] - start
            start += len(items.graph)
            if len(slots):
                graph = items.graph[at].astype(np.int64)
                node = np.zeros(len(at), np.int64) if items.node is None else items.node[at].astype(np.int64)
                with batches.within(i):
                    source.structures(held, slots.astype(np.int64), graph, node, batches.of.kind, ignore)
        out[:len(asked) // 2] = held.same_graph(threads, pool)
    return out
