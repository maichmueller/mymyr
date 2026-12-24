"""The literals behind the goal nodes and targets of a batch: literal keys, the ``entity_ref`` of a goal or subgoal
node, their literals, and the way from a chosen target to a goal of its own. Computed in the framework of the arrays
given."""

from __future__ import annotations

import functools
import threading
import weakref
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, NamedTuple, TypeVar, cast

import numpy as np

from mymyr._core._encoding import _literal_masks, _literal_slot_counts, _literal_texts
from mymyr._tables import device_tables
from mymyr._waits import as_tensor
from mymyr.encoding._actions import _along, _by_row, _full, _given, _over_suite, _targets
from mymyr.encoding._literals import GoalMasks, LiteralKind, _is_jax, _literal_arrays, literal_slots
from mymyr.encoding._literals import _ints as _host_ints
from mymyr.encoding._literals import _task_ids as _host_task_ids
from mymyr.encoding._metadata import (
    _arange,
    _array,
    _by_domain,
    _cast,
    _graphs,
    _lists,
    _namespace,
    _node_items,
    _of_suite,
    _options,
    _target_offsets,
    _where_it_is,
    _wide,
)
from mymyr.encoding._suite import SuiteBatch, SuiteEncoder
from mymyr.rl._ops import host_array, is_fake, require_memory, unwrapped

if TYPE_CHECKING:
    from mymyr._core._encoding import FlatBatch
    from mymyr._typing import SupportsDLPack
    from mymyr.encoding import DeviceFlatBatch
    from mymyr.encoding.jax import JaxFlatBatch
    from mymyr.rl.torch import SuiteObservation

__all__ = ["goal_masks_of", "goal_of_target", "literal_keys", "literal_text", "target_mask"]

_INVALID = 4  # the status of invalid input, as in the device_sizes of a batch
_LEVELS = 4  # the goal and the subgoal levels that a key can name
_Function = TypeVar("_Function", bound=Callable[..., Any])

# The codes of the target groups (schema.target_group_names). A part names its own group and those of its own parts.
_SATISFIED = ("satisfied", "added_satisfied", "kept_satisfied")
_UNSATISFIED = ("unsatisfied", "added_unsatisfied", "kept_unsatisfied")
_PARTS = ("satisfied", "unsatisfied", "added_satisfied", "added_unsatisfied", "kept_satisfied", "kept_unsatisfied")
_CODES = {
    "goal": 0, "subgoal": 1, "action": 2, "history": 3, "state": 4,
    **{f"goal_{part}": 5 + k for k, part in enumerate(_PARTS)},
    **{f"subgoal_{part}": 11 + k for k, part in enumerate(_PARTS)},
}  # fmt: skip


def _error(message: str) -> ValueError:
    return ValueError(f"mymyr: encoding: {message}")


def _codes(name: str) -> frozenset[int]:
    """The codes of the target groups that hold targets of ``name``."""
    kind, _, part = name.partition("_")
    if kind not in ("goal", "subgoal"):
        return frozenset((_CODES[name],) if name in _CODES else ())
    if part == "plain":
        return frozenset((_CODES[kind],))
    if not part:
        return frozenset((_CODES[kind], *(_CODES[f"{kind}_{p}"] for p in _PARTS)))
    finer = _SATISFIED if part == "satisfied" else _UNSATISFIED if part == "unsatisfied" else (part,)
    return frozenset(_CODES[f"{kind}_{p}"] for p in finer if f"{kind}_{p}" in _CODES)


# ----------------------------------------------------------------------------------------------- the targets of a batch


def _own_groups(batch: Any) -> dict[str, frozenset[int]]:
    """The target groups of the batch's definition, by name (none for a preset)."""
    return {name: frozenset((code,)) for name, code in batch.schema._definition_targets}


@_where_it_is
def target_mask(batch: FlatBatch | DeviceFlatBatch | JaxFlatBatch | SuiteBatch | SuiteObservation, *names: str) -> Any:
    """Whether each target slot is one of the targets ``names``, bool ``[targets]``; False past the live targets of a
    capacity batch.

    ``names`` are names of ``targets``: ``"goal"`` (``"subgoal"``) is every goal (subgoal), in whichever groups the
    batch has them, ``"goal_unsatisfied"`` the goals that do not hold, ``"action"`` the actions; also ``"state"`` for
    the state nodes of a horizon, and the target groups of a relation definition. ValueError for a name that the batch
    does not list: a part of goals that are one undivided group, or targets that its schema does not have.

    Reads nothing on the host: supports JAX JIT, torch.compile (of a DeviceFlatBatch) and CUDA graph capture. A
    SuiteBatch gives a dict by domain, a SuiteObservation a tuple.
    """
    for name in names:
        if not isinstance(name, str):
            raise TypeError(f"mymyr: encoding: target_mask: the names are strings, each an argument of its own, not "
                            f"{type(name).__name__}: for a tuple of names write target_mask(batch, *names)")
    if _of_suite(batch):
        return _by_domain(lambda part: target_mask(part, *names), batch)
    _target_offsets(batch)
    if not names:
        raise _error("target_mask: name at least one kind of target, for example target_mask(batch, 'goal')")
    options = _options(batch)
    # the group of each target listed; the options name divided goals by their parts, so "goal" is one undivided group
    listed = {name: _CODES[name.removesuffix("_plain")]
              for name in (options["targets"] if options["horizon_mode"] is None else ("state",))}
    held = frozenset(listed.values())
    codes: set[int] = set()
    for name in names:
        kind, found = name.partition("_")[0], _codes(name) & held
        if not found:
            if kind in ("goal", "subgoal") and name in _CODES and _CODES[kind] in held:
                raise _error(f"target_mask: {name!r} is a part of the {kind}s, and the {kind}s of this batch are one "
                             f"undivided group: name {kind!r}, or encode with targets that divide them")
            own = _own_groups(batch)
            if name not in own:  # the goals that the definition lists in the groups of their parts
                parts = [codes for group, codes in own.items() if _CODES.get(group, -1) in _codes(name)]
                own = {name: frozenset().union(*parts), **own} if parts else own
            if name not in own:
                raise _error(f"target_mask: the batch has no targets {name!r}: its targets are "
                             f"{', '.join(map(repr, {**listed, **own}))}")
            found = own[name]
        codes |= found
    group = _array(batch, "target_group")
    _, live = _targets(batch)
    chosen = live & False
    for code in sorted(codes):
        chosen = chosen | (group == code)
    return chosen & live


def _need_keys(batch: Any) -> None:
    """Refuses a batch whose goal targets do not carry literal keys."""
    if _lists(batch, _node_items(batch)[0]):
        return
    options = _options(batch)
    if not any(name.startswith(("goal", "subgoal")) for name in options["targets"]):
        raise _error("goal_of_target: the batch has no goal targets: its schema's targets are "
                     f"{', '.join(map(repr, options['targets'])) or 'none'} (encode with targets=('goal',))")
    if options["goal_node_in"] == "plain":
        raise _error("goal_of_target: with goal_node_in='plain' the entity_ref of a goal target is the position of its "
                     "tuple in the plain relation, not a literal key: encode with goal_node_in='every'")


@_where_it_is
def goal_of_target(batch: FlatBatch | DeviceFlatBatch | JaxFlatBatch | SuiteBatch | SuiteObservation,
                   slots: SupportsDLPack) -> Any:
    """The literal key of a goal or subgoal target of each graph, int64: ``slots`` ``[G]`` or ``[G, K]`` count the
    targets within their own graph, as for ``action_of_target`` (a categorical sample over each graph's targets), and
    the result has their shape. -1 for a slot of -1, one outside its graph's targets, a target that is no goal or
    subgoal, and the graphs past the live ones.

    A key names a literal of the graph's instance in every state (``literal_keys``): ``goal_masks_of`` makes it a goal
    of its own, ``literal_text`` writes it. It is no position in ``Task.encoding_goal``. A key of -2 or less is a goal
    literal of fixed truth, which has no slot. ValueError for a schema with ``goal_node_in="plain"``, whose goal
    targets have no keys.

    ``G`` is the length of ``target_offsets`` less one (the row capacity of a batch with ``device_graphs``). Over a
    ``SuiteBatch`` or ``SuiteObservation`` the rows are those of the call (or the environments), whatever their
    domain. The arguments and the result are in the batch's framework and on its device, and nothing is read on the
    host: supports JAX JIT, torch.compile (of a DeviceFlatBatch) and CUDA graph capture.
    """
    if _of_suite(batch):
        parts = batch.batches.values() if isinstance(batch, SuiteBatch) else batch.batches
        for part in parts:
            _need_keys(part)
        return _over_suite(goal_of_target, batch, slots, "slots")
    _need_keys(batch)
    offsets, entities = _target_offsets(batch), _array(batch, "target_entity")
    slots = _by_row(offsets, slots, "slots", offsets.shape[0] - 1, ", one row per graph")
    if entities.shape[0] == 0 or slots.shape[0] == 0:
        return _full(offsets, slots.shape, -1)
    xp = _namespace(offsets)
    live = _arange(offsets, offsets.shape[0] - 1) < _graphs(batch, offsets)
    count = xp.where(live, offsets[1:] - offsets[:-1], 0)
    known = (slots >= 0) & (slots < _along(count, slots))
    at = xp.where(known, _along(offsets[:-1], slots) + slots, 0)
    ref = _array(batch, "entity_ref")[entities[at]]
    if own := _node_items(batch)[0]:  # a definition: by the roles of its goal nodes, in any group
        role = _array(batch, "entity_role")[entities[at]]
        goal = role == own[0]
        for code in own[1:]:
            goal = goal | (role == code)
    else:  # the goals, the subgoals and their parts
        group = _array(batch, "target_group")[at]
        goal = (group < 2) | ((group >= _CODES["goal_satisfied"]) & (group <= _CODES["subgoal_kept_unsatisfied"]))
    return _wide(xp.where(known & goal, ref, -1))


# ------------------------------------------------------------------------------------------------ the slots of a source


class _Slots(NamedTuple):
    """The atom slots of a source: the words of its masks, the slots of each instance, and the most of any."""

    words: int
    derived_words: int
    counts: np.ndarray  # int32 [instances, 2]: fluent, derived
    most: tuple[int, int]


_slots: weakref.WeakKeyDictionary[Any, _Slots] = weakref.WeakKeyDictionary()
_lock = threading.Lock()


def _suite_of(source: Any) -> Any:
    """The TaskSuite of a suite or suite encoder, or None for the source of one domain."""
    from mymyr.rl import TaskSuite

    if isinstance(source, SuiteEncoder):
        return source.suite
    return source if isinstance(source, TaskSuite) else None


def _slots_of(source: Any) -> _Slots:
    try:
        with _lock:
            found = _slots.get(source)
    except TypeError:  # an object without weak references is no source: _literal_slot_counts says so
        found = None
    if found is None:
        from mymyr.rl import as_table

        suite = _suite_of(source)
        counts = [_literal_slot_counts(part) for part in ([source] if suite is None else suite.tables)]
        tables = [as_table(getattr(source, "table", source))] if suite is None else suite.tables
        if suite is not None:
            local = np.asarray(suite.local_ids)
            counts = [np.stack([counts[d][k] for d, k in zip(suite.domain_of, local, strict=True)])
                      if len(local) else np.zeros((0, 2), np.int32)]
        most = counts[0].max(axis=0, initial=0)
        found = _Slots(max(t.words for t in tables), max(t.derived_words for t in tables), counts[0],
                       (int(most[0]), int(most[1])))
        with _lock:
            found = _slots.setdefault(source, found)
    return found


def _is_torch(array: Any) -> bool:
    return type(array).__module__.split(".")[0] == "torch"


def _where_jax_arrays_are(function: _Function) -> _Function:
    """``function`` as a call that runs on the device of the JAX arrays among its arguments, if it has any."""

    @functools.wraps(function)
    def call(*arguments: Any, **options: Any) -> Any:
        if not any(_is_jax(x) for x in (*arguments, *options.values())):
            return function(*arguments, **options)
        from mymyr.rl.jax._expand import where_its_arrays_are

        return where_its_arrays_are(function)(*arguments, **options)

    return cast(_Function, call)


def _need_memory(tensor: Any, name: str, beside: Any = None) -> None:
    """Refuses a tensor without memory. Torch operations alone read one on a device, which torch.compile traces and
    torch.func transforms, and a trace of fake tensors has them ``beside`` it, too."""
    import torch

    if not tensor.is_cuda:
        require_memory(tensor, name)
    elif not torch.compiler.is_compiling() and not is_fake(beside):
        require_memory(unwrapped(tensor), name)


# ------------------------------------------------------------------------------------------------ keys to goals


@_where_jax_arrays_are
def goal_masks_of(source: Any, keys: SupportsDLPack, task_ids: SupportsDLPack | None = None, *,
                  fluent_only: bool = False) -> GoalMasks:
    """The goals that literal keys name, one literal per row: ``GoalMasks`` for ``encode(goals=...)``, so that a goal
    that one policy chooses is the goal of another (``goal_masks_of(source, goal_of_target(batch, slots))``).

    An environment takes them as ``reset(goal_pos=goals.pos, goal_neg=goals.neg)``. Its goals have no literals of
    derived predicates, whose bits are in ``derived_pos`` and ``derived_neg``: make them with ``fluent_only=True``,
    which refuses the key of a derived literal and gives no derived masks. Without it such a row's ``pos`` and ``neg``
    are empty, the goal that every state satisfies.

    ``source`` is an encoder, a ``mymyr.rl.TaskTable``, a Task, or a SuiteEncoder or ``mymyr.rl.TaskSuite``. ``keys``
    ``[N]`` integers: a key of -1 gives an empty goal, which every state satisfies; the level of a key does not matter,
    the literal is the row's whole goal. A key of -2 or less is refused, because no action changes the truth of its
    literal. ``task_ids`` ``[N]`` (global ones of a suite) checks each key against the slots of its row's instance;
    without it a key is checked against the largest instance, and an encoder refuses what an instance does not have.

    NumPy keys give uint64 words, torch keys int64 words, both ValueError for a key that is refused. CUDA torch
    keys give int64 words, JAX arrays uint32 halves, and both a ``status`` scalar that is 4 if a key is refused, whose
    row then has an empty goal. The shapes are fixed and nothing is read on the host: supports JAX JIT and CUDA
    graph capture (the first call with ``task_ids`` on a device uploads a table; make it before the capture). In
    ``torch.compile`` use ``mymyr.rl.torch.goal_masks_of``.
    """
    info = _slots_of(source)
    if not _is_jax(keys) and not _is_torch(keys):
        keys = _host_ints(keys, "keys", 1).astype(np.int64)
    elif _is_torch(keys):
        _need_memory(keys, "keys")
        if not keys.is_cuda and is_fake(keys):  # without elements
            keys = as_tensor(host_array(keys, "keys"))
    xp = _namespace(keys)
    if keys.ndim != 1:
        raise _error(f"goal_masks_of: keys must be [N], not {list(keys.shape)}")
    if xp is not np and (keys.is_floating_point() if xp.__name__ == "torch" else
                         not xp.issubdtype(keys.dtype, xp.integer)):
        raise _error(f"goal_masks_of: keys must be integers, not {keys.dtype}")
    keys = _wide(keys)
    host = xp is np or xp.__name__ == "torch" and not keys.is_cuda
    derived = (keys >> 1) & 1 == 1
    slot = keys >> 4
    limit, known = _limits(source, info, keys, task_ids, derived, host)
    valid = (keys >= 0) & known & (slot < limit)
    if fluent_only:
        valid = valid & ~derived
    if host:
        _check_keys(np.asarray(keys), np.asarray(valid), np.asarray(limit), task_ids, fluent_only)
    masks = _bits(xp, keys, valid & ~derived, info.words), _bits(xp, keys, valid & derived, info.derived_words)
    negative = (keys & 1 == 1)[:, None]
    pos, neg, derived_pos, derived_neg = (
        xp.where(negative == sign, bits, xp.zeros_like(bits)) for bits in masks for sign in (False, True))
    status = None
    if not host:
        bad = (~valid & (keys != -1)).any()
        status = xp.where(bad, _INVALID, 0)
        status = status.to(xp.int64) if xp.__name__ == "torch" else status.astype(xp.uint32)
    given = info.derived_words > 0 and not fluent_only
    return GoalMasks(pos, neg, derived_pos if given else None, derived_neg if given else None, keys != keys, status)


def _limits(source: Any, info: _Slots, keys: Any, task_ids: Any, derived: Any, host: bool) -> tuple[Any, Any]:
    """The number of slots that each key's slot must be below, and whether the row's task id is one of the source's."""
    xp = _namespace(keys)
    if task_ids is None:
        return xp.where(derived, info.most[1], info.most[0]), True
    ids = _given(keys, task_ids, "task_ids")
    if tuple(ids.shape) != tuple(keys.shape):
        raise _error(f"goal_masks_of: task_ids must be [{keys.shape[0]}], one per key, not {list(ids.shape)}")
    instances = info.counts.shape[0]
    known = (ids >= 0) & (ids < instances)
    if host and not bool(known.all()):
        bad = np.asarray(ids)[~np.asarray(known)][0]
        raise _error(f"goal_masks_of: task id {int(bad)} is not in [0, {instances})")
    if xp is np:
        counts = info.counts
    elif xp.__name__ == "torch":
        (counts,) = device_tables(source, "goal_masks_of", lambda: (np.array(info.counts, np.int64),), keys)
    else:
        counts = xp.asarray(info.counts)
    if instances == 0:
        return xp.zeros_like(keys), known
    row = counts[xp.where(known, ids, 0)]
    return xp.where(derived, row[:, 1], row[:, 0]), known


def _bits(xp: Any, keys: Any, where: Any, words: int) -> Any:
    """``[N, words]`` 64-bit words (uint32 halves in JAX) with the bit of each key's slot set ``where``."""
    slot = keys >> 4
    if xp is np or xp.__name__ == "torch":
        width, one = 6, _cast(slot, xp.uint64 if xp is np else xp.int64) * 0 + 1
    else:
        width, words, one = 5, 2 * words, xp.ones(slot.shape, xp.uint32)
    bit = one << _cast(slot & ((1 << width) - 1), one.dtype)
    at = _arange(slot, words)[None, :] == (slot >> width)[:, None]
    return xp.where(at & where[:, None], bit[:, None], xp.zeros_like(bit)[:, None])


def _check_keys(keys: np.ndarray, valid: np.ndarray, limit: np.ndarray, task_ids: Any, fluent_only: bool) -> None:
    wrong = np.flatnonzero(~valid & (keys != -1))
    if not wrong.size:
        return
    row, key = int(wrong[0]), int(keys[wrong[0]])
    if key < 0:
        raise _error(f"goal_masks_of: the key {key} of row {row} is a goal literal of fixed truth: no action changes "
                     "it, and it has no slot that a goal mask could hold")
    if fluent_only and key >> 1 & 1:
        raise _error(f"goal_masks_of: the key {key} of row {row} is a literal of a derived predicate, which goals of "
                     "fluent literals alone (fluent_only=True), such as an environment's, cannot hold")
    kind = "derived" if key >> 1 & 1 else "fluent"
    whose = "the source's largest instance" if task_ids is None else f"task {int(np.asarray(task_ids)[row])}"
    raise _error(f"goal_masks_of: the key {key} of row {row} names no literal: its slot {key >> 4} is not one of the "
                 f"{int(limit[row])} {kind} slots of {whose}")


# ------------------------------------------------------------------------------------------------ literals to keys


@_where_jax_arrays_are
def literal_keys(source: Any, predicates: SupportsDLPack, objects: SupportsDLPack,
                 positive: bool | SupportsDLPack = True, level: int | SupportsDLPack = 0,
                 task_ids: SupportsDLPack | None = None) -> Any:
    """The keys of N literals given as arrays, int32 ``[N]``: the number that names each in every state of its
    instance, which is the ``entity_ref`` of its goal node.

    ``predicates`` ``[N]``, ``objects`` ``[N, k]`` and ``task_ids`` ``[N]`` are as in ``literal_slots``; ``positive`` is
    the sign of every literal or of each (bool ``[N]``), ``level`` its goal level or theirs: 0 for the goal, 1 to 3 for
    the subgoal levels. The key is ``16 * slot + 4 * level + 2 * derived + negative``. -1 for a literal without a slot
    (``LiteralKind``: static, or an atom that no state has), whose truth no action changes; the goal nodes of a batch
    number those by their place in the goal instead (-2 or less). ``source`` is as in ``literal_slots``, or a
    SuiteEncoder (a ``mymyr.rl.TaskSuite`` for arrays in host memory) with the predicate ids of each row's domain and
    global ``task_ids``.

    NumPy and torch arrays in host memory give an array of their framework, and ValueError for an invalid literal. CUDA
    torch and JAX arrays need an encoder and give ``(keys, status)``: ``status`` is a scalar, 4 if a literal is invalid,
    whose key is then -1. Nothing is read on the host: supports JAX JIT and CUDA graph capture after a first call on
    the capture stream. In ``torch.compile`` use ``mymyr.rl.torch.literal_keys``.
    """
    if _suite_of(source) is not None:
        return _suite_keys(source, predicates, objects, positive, level, task_ids)
    if _is_jax(predicates) or getattr(predicates, "is_cuda", False):
        kinds, slots, status = literal_slots(source, predicates, objects, task_ids)
        return key_of_slots(kinds, slots, positive, level, status)
    like = predicates
    predicates, objects = _literal_arrays(predicates, objects)
    ids = _host_task_ids(task_ids)
    kinds, slots = literal_slots(source, predicates, objects, ids)
    _raise_invalid(source, kinds, predicates, objects, ids)
    return _exported(key_of_slots(kinds, slots, positive, level, None)[0], like)


def _exported(keys: np.ndarray, like: Any) -> Any:
    """``keys`` in the framework of the host array ``like``."""
    if not _is_torch(like):
        return keys
    return as_tensor(keys)


def _raise_invalid(source: Any, kinds: np.ndarray, predicates: np.ndarray, objects: np.ndarray, ids: Any) -> None:
    """ValueError for the first literal of kind INVALID: the mask of each literal alone names it with the reason."""
    if (kinds == int(LiteralKind.INVALID)).any():
        count = len(kinds)
        _literal_masks(source, predicates, objects, np.ones(count, np.uint8), np.arange(count, dtype=np.int32), count,
                       ids, None, 1, "decide", False)


def _signs(reference: Any, positive: Any, count: int) -> Any:
    """The signs ``positive`` ``[N]`` of literals as bools in the framework and on the device of ``reference``."""
    xp = _namespace(reference)
    if xp.__name__ == "torch":
        if isinstance(positive, xp.Tensor):
            _need_memory(positive, "positive", reference)
        elif reference.device.type == "cpu":
            positive = as_tensor(host_array(positive, "positive"))
        else:
            raise _error(f"positive must be a bool or a tensor on {reference.device}, like the literals, not host "
                         f"values ({type(positive).__name__})")
        if positive.device != reference.device:
            raise _error(f"positive is on {positive.device}, the literals on {reference.device}")
    elif xp is np or not _is_jax(positive):
        positive = xp.asarray(host_array(positive, "positive"))
    if tuple(positive.shape) != (count,):
        raise _error(f"positive must be a bool or [{count}], one per literal, not {list(positive.shape)}")
    return positive != 0


def key_of_slots(kinds: Any, slots: Any, positive: Any, level: Any, status: Any) -> tuple[Any, Any]:
    """The keys of literals that ``literal_slots`` resolved, and the status with 4 for a level outside [0, 3]."""
    xp = _namespace(slots)
    count = slots.shape[0]
    slot = _wide(slots)
    if isinstance(positive, (bool, np.bool_)):
        negative = 0 if positive else 1
    else:
        negative = _wide(xp.where(_signs(slots, positive, count), 0, 1))
    outside = None
    if isinstance(level, (int, np.integer)) and not isinstance(level, bool):
        if not 0 <= level < _LEVELS:
            raise _error(f"level must be 0 for the goal or 1 to 3 for a subgoal level, not {int(level)}")
        level = int(level)
    else:
        level = _given(slots, level, "level")
        if tuple(level.shape) != (count,):
            raise _error(f"level must be an int or [{count}], one per literal, not {list(level.shape)}")
        outside = (level < 0) | (level >= _LEVELS)
        if status is None and bool(outside.any()):
            raise _error(f"level must be 0 for the goal or 1 to 3 for a subgoal level, not "
                         f"{int(level[outside][0])}")
    has = (kinds == int(LiteralKind.FLUENT)) | (kinds == int(LiteralKind.DERIVED))
    if outside is not None:
        has = has & ~outside
        if status is not None:
            status = status | _cast(xp.where(outside.any(), _INVALID, 0), status.dtype)
    derived = _wide(xp.where(kinds == int(LiteralKind.DERIVED), 2, 0))
    return _cast(xp.where(has, slot * 16 + level * 4 + derived + negative, -1), xp.int32), status


def _suite_keys(source: Any, predicates: Any, objects: Any, positive: Any, level: Any, task_ids: Any) -> Any:
    """``literal_keys`` of rows of several domains: every domain resolves all rows, and a row takes the answer of its
    own, so that the shapes do not depend on the rows."""
    suite = _suite_of(source)
    device = _is_jax(predicates) or getattr(predicates, "is_cuda", False)
    if task_ids is None:
        raise _error("literal_keys: task_ids are required for a suite")
    if not isinstance(source, SuiteEncoder) and device:
        raise TypeError("mymyr: encoding: literals on a device need an encoder: pass the SuiteEncoder")
    if not device:
        like = predicates
        predicates, objects = _literal_arrays(predicates, objects)
        ids = _host_task_ids(task_ids)
        if ids.shape != predicates.shape:
            raise _error(f"task_ids has shape {ids.shape}, expected {predicates.shape}")
        if ids.size and not (0 <= ids.min() and ids.max() < len(suite)):
            raise _error(f"task_ids must be in [0, {len(suite)})")
        domain, local = (np.asarray(a, np.int32) for a in (suite.domain_of, suite.local_ids))
        kinds, slots = np.empty(len(ids), np.uint8), np.empty(len(ids), np.int32)
        for d, table in enumerate(suite.tables):
            at = np.flatnonzero(domain[ids] == d)
            part = [np.ascontiguousarray(a) for a in (predicates[at], objects[at], local[ids[at]])]
            kinds[at], slots[at] = literal_slots(table, *part)
            _raise_invalid(table, kinds[at], *part)
        return _exported(key_of_slots(kinds, slots, positive, level, None)[0], like)
    xp = _namespace(predicates)
    if xp.__name__ == "torch":
        from mymyr.encoding._suite_device import _catalog

        domain, local = _catalog(source, predicates.device)
    else:
        domain, local = (xp.asarray(np.asarray(a, np.int32)) for a in (suite.domain_of, suite.local_ids))
    ids = _given(predicates, task_ids, "task_ids")
    if tuple(ids.shape) != tuple(predicates.shape):
        raise _error(f"task_ids has shape {list(ids.shape)}, expected {list(predicates.shape)}")
    known = (ids >= 0) & (ids < len(suite))
    ids = xp.where(known, ids, 0)
    mine, local = xp.where(known, domain[ids], -1), local[ids]
    kinds = _full(predicates, predicates.shape, int(LiteralKind.INVALID))
    slots = _full(predicates, predicates.shape, -1)
    for d, encoder in enumerate(source.encoders):
        kind, slot, _ = literal_slots(encoder, predicates, objects, _cast(local, xp.int32))
        kinds, slots = xp.where(mine == d, _wide(kind), kinds), xp.where(mine == d, _wide(slot), slots)
    status = xp.where((kinds == int(LiteralKind.INVALID)).any(), _INVALID, 0)
    status = _cast(status, xp.int64 if xp.__name__ == "torch" else xp.uint32)
    return key_of_slots(kinds, slots, positive, level, status)


# ------------------------------------------------------------------------------------------------ keys to text


def literal_text(source: Any, keys: SupportsDLPack, task: int = 0) -> list[str]:
    """The literals that ``keys`` ``[N]`` name in instance ``task`` (a global one of a suite), written as
    ``Task.literal`` reads them: ``"(at ball2 roomb)"``, ``"(not (at-robby rooma))"``. The level of a key does not show.
    An empty string for a key of -1, no goal.

    ``source`` is an encoder, a ``mymyr.rl.TaskTable``, a Task, or a SuiteEncoder or ``mymyr.rl.TaskSuite``. Runs on the
    host: keys on a device are read, which waits. ValueError for a key that names no literal of the instance, and for
    one of -2 or less, a goal literal of fixed truth: its name is in ``encoder.entity_names(batch, graph)``.
    """
    keys = _host_ints(np.atleast_1d(host_array(keys, "keys", call="literal_text")), "keys", 1)
    fixed = keys[keys < -1]
    if fixed.size:
        raise _error(f"literal_text: the key {int(fixed[0])} is a goal literal of fixed truth, which has no slot: "
                     "encoder.entity_names(batch, graph) names its node")
    if keys.size and int(keys.max()) > np.iinfo(np.int32).max:
        raise _error(f"literal_text: {int(keys.max())} is no literal key")
    suite, task = _suite_of(source), int(task)
    if suite is not None:
        if not 0 <= task < len(suite):
            raise _error(f"literal_text: task {task} is not in [0, {len(suite)})")
        source, task = suite.tables[suite.domain_of[task]], int(suite.local_ids[task])
    return _literal_texts(source, np.ascontiguousarray(keys, np.int32), task)
