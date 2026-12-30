"""Structural types named by the stubs of mymyr._core (python/src/typing.hpp), and the Python classes they name
(imported for type checkers only: stubgen resolves mymyr._typing without the packages that define them). Only type
checkers use them."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Protocol

if TYPE_CHECKING:
    from mymyr.search import StateBatch
    from mymyr._core._rl_ops import TensorViewMarker
    # stubgen reads a name that starts with "typing.Collection" as typing.Collection
    from mymyr.encoding import NodeSetView as BatchNodeSetView
    from mymyr.encoding import DeviceFlatBatch as DeviceFlatBatch
    from mymyr.encoding import DeviceFlatStream as DeviceFlatStream
    from mymyr.encoding import Explanation as Explanation
    from mymyr.encoding import GoalMasks as GoalMasks
    from mymyr.encoding import GraphDescription as GraphDescription
    from mymyr.encoding import LayerMasks as LayerMasks
    from mymyr.encoding import RelationView as RelationView
    from mymyr.rl import ActionRows as ActionRows
    from mymyr.rl import DeviceGoalTemplates as DeviceGoalTemplates
    from mymyr.rl import EnvSnapshot as EnvSnapshot
    from mymyr.rl import HostInputs as HostInputs
    from mymyr.rl import InstanceSampler as InstanceSampler
    from mymyr.rl import PathStep as PathStep
    from mymyr.rl import Starts as Starts

__all__ = ["Evaluator", "SupportsCudaStream", "SupportsDLPack", "SupportsHorizonView", "DeviceActionRows",
           "TensorView"]


class SupportsDLPack(Protocol):
    """An array that exports itself through DLPack: NumPy, torch and JAX arrays, mymyr.DLArray.

    State words are such arrays: [N, W] 64-bit or [N, 2W] 32-bit integers (one state: [W] or [2W])."""

    def __dlpack__(self) -> Any: ...


TensorView = tuple["TensorViewMarker", int, int, int, int, tuple[int, ...], tuple[int, ...]]
"""A tensor's memory as mymyr.rl's torch wrappers pass it to the native helpers (no DLPack export): the marker
``mymyr._core._rl_ops.TENSOR_VIEW``, the data pointer, the DLPack dtype code and bits, the CUDA device (-1: host
memory), the shape and the strides in elements."""


class SupportsCudaStream(Protocol):
    """A CUDA stream object: its ``cuda_stream`` is the cudaStream_t (torch.cuda.Stream)."""

    @property
    def cuda_stream(self) -> int: ...


class Evaluator(Protocol):
    """An evaluator written in Python: a heuristic of mymyr.search.astar, gbfs, beam, ehc and anytime_astar
    (``heuristic=``) or the scores of a scored layer ordering (``layer_order=`` of iw, siw, iw_pass, brfs and the IW
    family).

    evaluate(state) returns the value of one state. evaluate_batch(batch) returns one value per row of a
    :class:`mymyr.search.StateBatch` (the states as packed rows; ``batch.encoded`` their encoding when the object has an
    ``encoder``): a NumPy array, a CPU tensor or a sequence of numbers. An object may have either method or both; the
    searches call evaluate_batch where they evaluate several states at once. Heuristic values are >= 0 with
    ``math.inf`` for a dead end; scores are any numbers but NaN, lower first. Optional attributes: ``encoder``, a
    mymyr.encoding encoder (FlatRelationEncoder, SimpleEncoder, ...) over the search's task or a table holding it;
    ``encode_options``, a dict of keywords for its encode call; and the method preferred_actions() -> iterable of
    actions, the preferred operators of the state of the last evaluate call (the lazy searches' preferred list). A
    plain callable state -> float is accepted as well."""

    def evaluate_batch(self, batch: StateBatch) -> Any: ...


class SupportsHorizonView(Protocol):
    """The input of FlatHorizonEncoder.encode: ``mymyr.encoding.HorizonView`` or any object with these attributes (the
    edge arrays and ``task_ids`` may be None where the schema does not read them)."""

    @property
    def nodes(self) -> Any: ...
    @property
    def node_offsets(self) -> Any: ...
    @property
    def edge_offsets(self) -> Any: ...
    @property
    def edge_src(self) -> Any: ...
    @property
    def edge_dst(self) -> Any: ...
    @property
    def edge_schema(self) -> Any: ...
    @property
    def edge_binding(self) -> Any: ...
    @property
    def task_ids(self) -> Any: ...


class DeviceActionRows(Protocol):
    """Expansion labels on one CUDA device. Offsets delimit the canonical rows of each parent state. An ``index``
    attribute (int32, read when present and not None) gives each row's position in its state's full canonical order,
    for rows that dropped no-op successors; a ``status`` attribute (one int32 or int64 word) the expansion's flags."""

    @property
    def schema(self) -> SupportsDLPack: ...
    @property
    def binding(self) -> SupportsDLPack: ...
    @property
    def offsets(self) -> SupportsDLPack: ...
    @property
    def parent(self) -> SupportsDLPack | None: ...
