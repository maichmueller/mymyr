"""What ``jax.shard_map`` asks of the arrays of a program.

JAX's type check (``check_vma``) wants the carry of a loop, and the operands of an FFI call, to say over which axes of
the mesh they differ from device to device. A constant differs over none, and an array made from the rows of a device
over that axis, so a loop whose carry begins with constants must cast them first. Outside ``shard_map``, and with
``check_vma=False``, nothing varies and the casts change nothing.

XLA's compiler crashes when an array without elements (the goal columns of an environment without goals, say) enters or
leaves a ``shard_map`` or a loop of a program with FFI calls, so the calls of this package make such arrays anew: the
traced program computes them from nothing instead of passing them on. That takes one program around the whole
``shard_map``: without ``jax.jit`` around it JAX compiles the operations of the mapped function one at a time, and the
arrays cross the boundary of each. The calls refuse to run there."""

import dataclasses
import functools
from collections.abc import Callable, Iterator, Mapping
from typing import Any, TypeVar
from typing import cast as typed

import jax
import jax.numpy as jnp
from jax.extend.core import get_opaque_trace_state

__all__ = ["axes_of", "cast", "in_trace", "refuse_uncompiled_shard_map", "renewed", "renews_empty_arrays",
           "renews_empty_results", "varying"]

_Function = TypeVar("_Function", bound=Callable[..., Any])

with jax.core.eval_context():  # (this module may be imported inside a trace)
    _NO_TRACE = get_opaque_trace_state()


def _leaves(tree: Any) -> Iterator[Any]:
    """The leaves of ``tree``. A dict of the caller's (``inputs=``) may mix handles and names as keys, which
    ``jax.tree_util`` cannot flatten: dicts, lists and tuples are walked here."""
    if isinstance(tree, Mapping) or type(tree) in (tuple, list):
        for x in tree.values() if isinstance(tree, Mapping) else tree:
            yield from _leaves(x)
    else:
        yield from jax.tree_util.tree_leaves(tree)


def in_trace() -> bool:
    """Whether this code runs as part of a trace (``jit``, ``vmap``, ``grad``, ``shard_map``, the body of a loop). Makes
    no array: a call outside a trace must not move anything to a device to find out."""
    return get_opaque_trace_state() != _NO_TRACE


def refuse_uncompiled_shard_map(call: str) -> None:
    """In a trace: ValueError in a ``shard_map`` without ``jax.jit`` around it, which runs its operations one at a time,
    also from the bodies of loops inside it. Only with Shardy: XLA's older partitioner compiles arrays without elements
    there."""
    if not getattr(jax.config, "jax_use_shardy_partitioner", True):
        return
    # a constant is a tracer of the innermost trace; the traces around it end with the shard_map that runs operations
    # itself, unless a jit between the two compiles what is inside it as one program
    trace = getattr(jnp.zeros((), jnp.uint8), "_trace", None)
    while trace is not None:
        if type(trace).__name__ == "ShardMapTrace":
            raise ValueError(f"mymyr: {call}: put jax.jit around the jax.shard_map (jax.jit(jax.shard_map(f, ...))) "
                             "and leave jax.disable_jit off: XLA's compiler crashes on arrays without elements where "
                             "shard_map runs one operation at a time")
        frame = getattr(trace, "frame", None)
        if frame is not None and getattr(frame.debug_info, "traced_for", None) == "jit":
            return
        trace = getattr(trace, "parent_trace", None)


def axes_of(*trees: Any) -> frozenset:
    """The axes that any array of the pytrees ``trees`` varies over."""
    axes: frozenset = frozenset()
    if not in_trace():  # (only an array of a trace varies over an axis; a call outside one has nothing to walk)
        return axes
    for x in _leaves(trees):
        if isinstance(x, jax.core.Tracer):
            axes |= jax.typeof(x).mat.varying
    return axes


def cast(x: Any, axes: frozenset) -> Any:
    """The array ``x`` as one that varies over the ``axes`` too (the values are those of ``x``)."""
    missing = axes - jax.typeof(x).mat.varying
    return jax.lax.pcast(x, tuple(sorted(missing, key=str)), to="varying") if missing else x


def varying(tree: Any, *others: Any) -> Any:
    """``tree`` with every array varying over all axes that an array of ``tree`` or of ``others`` varies over: the
    carry of a loop that reads ``others``."""
    axes = axes_of(tree, *others)
    return jax.tree_util.tree_map(lambda x: cast(x, axes), tree) if axes else tree


def renewed(tree: Any, axes: frozenset = frozenset()) -> Any:
    """``tree`` with every array without elements made anew, as one that varies over ``axes``. Dicts keep their keys
    and order."""
    if isinstance(tree, Mapping) and not dataclasses.is_dataclass(tree):  # (mctx's pytrees are mappings too)
        return {key: renewed(x, axes) for key, x in tree.items()}
    if type(tree) in (tuple, list):
        return type(tree)(renewed(x, axes) for x in tree)

    def anew(x):
        if isinstance(x, jax.Array) and not x.size:
            return cast(jnp.zeros(x.shape, x.dtype), axes)
        return x
    return jax.tree_util.tree_map(anew, tree)


def renews_empty_results(function: _Function) -> _Function:
    """``function``, which in a trace gives its arrays without elements as new ones: for a function of JAX operations
    that may hand an array of its arguments on."""

    @functools.wraps(function)
    def call(*arguments: Any, **options: Any) -> Any:
        result = function(*arguments, **options)
        if not in_trace():
            return result
        return renewed(result, axes_of(arguments, options, result))

    return typed(_Function, call)


def renews_empty_arrays(function: _Function) -> _Function:
    """``function``, a call with FFI calls, which in a trace takes and gives its arrays without elements as new ones; in
    a ``shard_map`` without ``jax.jit`` around it it raises ValueError."""
    name = function.__qualname__.removesuffix(".__call__")

    @functools.wraps(function)
    def call(*arguments: Any, **options: Any) -> Any:
        if not in_trace():
            return function(*arguments, **options)
        refuse_uncompiled_shard_map(name)
        axes = axes_of(arguments, options)
        arguments, options = renewed((arguments, options), axes)
        result = function(*arguments, **options)
        return renewed(result, axes | axes_of(result))

    return typed(_Function, call)
