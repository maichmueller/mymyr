"""What ``jax.shard_map`` asks of the arrays of a program.

JAX's type check (``check_vma``) wants the carry of a loop, and the operands of an FFI call, to say over which axes of
the mesh they differ from device to device. A constant differs over none, and an array made from the rows of a device
over that axis, so a loop whose carry begins with constants must cast them first. Outside ``shard_map``, and with
``check_vma=False``, nothing varies and the casts change nothing.

XLA's compiler crashes when an array without elements (the goal columns of an environment without goals, say) enters or
leaves a ``shard_map`` or a loop of a program with FFI calls, so the calls of this package make such arrays anew: the
traced program computes them from nothing instead of passing them on."""

import functools
from collections.abc import Callable, Iterator, Mapping
from typing import Any, TypeVar
from typing import cast as typed

import jax
import jax.numpy as jnp

__all__ = ["axes_of", "cast", "in_trace", "renewed", "renews_empty_arrays", "varying"]

_Function = TypeVar("_Function", bound=Callable[..., Any])


def _leaves(tree: Any) -> Iterator[Any]:
    """The leaves of ``tree``. A dict of the caller's (``inputs=``) may mix handles and names as keys, which
    ``jax.tree_util`` cannot flatten: dicts, lists and tuples are walked here."""
    if isinstance(tree, Mapping) or type(tree) in (tuple, list):
        for x in tree.values() if isinstance(tree, Mapping) else tree:
            yield from _leaves(x)
    else:
        yield from jax.tree_util.tree_leaves(tree)


def in_trace(*trees: Any) -> bool:
    """Whether a call with the pytrees ``trees`` is part of a trace."""
    # (a trace over none of the arrays: a constant made now is its tracer)
    return (any(isinstance(x, jax.core.Tracer) for x in _leaves(trees))
            or isinstance(jnp.zeros((), jnp.uint8), jax.core.Tracer))


def axes_of(*trees: Any) -> frozenset:
    """The axes that any array of the pytrees ``trees`` varies over."""
    axes: frozenset = frozenset()
    for x in _leaves(trees):
        if isinstance(x, jax.core.Tracer):  # (only an array of a trace varies over an axis)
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
    if isinstance(tree, Mapping):
        return {key: renewed(x, axes) for key, x in tree.items()}
    if type(tree) in (tuple, list):
        return type(tree)(renewed(x, axes) for x in tree)

    def anew(x):
        if isinstance(x, jax.Array) and not x.size:
            return cast(jnp.zeros(x.shape, x.dtype), axes)
        return x
    return jax.tree_util.tree_map(anew, tree)


def renews_empty_arrays(function: _Function) -> _Function:
    """``function``, which in a trace takes and gives its arrays without elements as new ones."""

    @functools.wraps(function)
    def call(*arguments: Any, **options: Any) -> Any:
        if not in_trace(arguments, options):
            return function(*arguments, **options)
        axes = axes_of(arguments, options)
        arguments, options = renewed((arguments, options), axes)
        result = function(*arguments, **options)
        return renewed(result, axes | axes_of(result))

    return typed(_Function, call)
