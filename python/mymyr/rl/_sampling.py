"""Pure, counter-based instance sampling in NumPy, PyTorch and JAX."""

import sys
from typing import Any, Optional

import numpy as np
from numpy.typing import ArrayLike

from mymyr._core import _rl
from mymyr._tables import device_tables
from mymyr._waits import to_device
from mymyr.rl._ops import host_array

__all__ = ["InstanceSampler"]


class InstanceSampler:
    """A distribution over ``num_instances`` instances: uniform, or by ``weights`` (finite, not negative, not all zero).

    ``thresholds`` is all it consists of: uint32 [I], the cumulative distribution over 2^32. Instance ``i`` has the
    share ``(thresholds[i] - thresholds[i - 1]) / 2**32``; one with weight 0, or below about 2^-32 of the largest
    weight, is never drawn. The table is computed with integers only, so every device and both float types give the same
    one.

    ``sample(seed, env_ids, reset_counts)`` returns int32 ids in the arrays' framework and on their device. A draw
    depends only on the 64-bit seed, the environment id and its uint32 reset counter, not on batch order or the
    action RNG. The environments (``mymyr.rl.torch.BatchedEnv``, ``mymyr.rl.jax.Env``, ``CpuEnvPool``) draw the same ids
    natively, inside their reset and step. Dynamic curricula override the next instance ids in an environment's reset or
    step.
    """

    def __init__(self, num_instances: int, weights: Optional[ArrayLike] = None) -> None:
        self._num_instances = int(num_instances)
        if self.num_instances < 1 or self.num_instances > 0x7FFFFFFF:
            raise ValueError("mymyr: instance sampling needs between 1 and 2**31 - 1 instances")
        self._uniform = weights is None  # drawn without the table, which is then computed when it is asked for
        self._thresholds: Optional[np.ndarray] = None
        if weights is not None:
            self._thresholds = _rl._instance_thresholds(
                self.num_instances, np.ascontiguousarray(host_array(weights, "weights", np.float64)))

    @property
    def num_instances(self) -> int:
        """The number of instances it draws from (ids 0 .. num_instances - 1)."""
        return self._num_instances

    @property
    def thresholds(self) -> Any:
        """The cumulative distribution over 2^32: a read-only uint32 array [num_instances]."""
        if self._thresholds is None:
            self._thresholds = _rl._instance_thresholds(self.num_instances)
        return self._thresholds

    def sample(self, seed: Any, env_ids: Any, reset_counts: Any) -> Any:
        """Draw ids for the broadcast environment ids and reset counters; ``seed`` is an integer or [..., 2]
        uint32 halves (low, high). The counters are caller-owned: increment only the environments being reset.
        Pure array operations, including under ``torch.compile``, ``jax.jit``, ``vmap`` and ``scan``. On CUDA tensors
        nothing waits, except the first weighted draw on a device, which uploads the table: it stays there while the
        sampler lives. Draw once before a CUDA graph capture, and keep the sampler until the last replay. Host
        arrays given with CUDA ``env_ids`` are copied, which waits, too."""
        bits = _bits(seed, env_ids, reset_counts)
        framework = _framework(env_ids)
        if self._uniform:
            if framework == "jax":
                from .jax.rng import mulhilo32

                return mulhilo32(bits, self.num_instances)[0].astype("int32")
            result = ((bits * self.num_instances) >> 32) & 0xFFFFFFFF
            return result.to(dtype=_torch().int32) if framework == "torch" else result.astype("int32")
        table = self.thresholds
        if framework == "torch":
            table, = device_tables(self, "InstanceSampler.sample", lambda: (table.astype(np.int64),), env_ids)
        return _pick(table, bits)


def _torch() -> Any:
    import torch

    return torch


def _bits(seed: Any, env_ids: Any, reset_counts: Any) -> Any:
    """The 32-bit hash of the seed, the env ids and the reset counters behind a draw: uint32 (JAX), int64 (torch) or
    uint64 (NumPy)."""
    framework = _framework(env_ids)
    halves = None
    if isinstance(seed, (int, np.integer)):
        value = int(seed) & 0xFFFFFFFFFFFFFFFF
        halves = value & 0xFFFFFFFF, value >> 32
        seed = list(halves)
    if framework == "torch":
        torch = _torch()

        def tensor(x: Any, name: str) -> Any:
            return to_device("InstanceSampler.sample", name, x, env_ids.device, torch.int64)

        # integers enter the operations below as they are: a tensor of them would be copied from the host
        seed = None if halves is not None else tensor(seed, "the seed")
        streams = env_ids.to(torch.int64)
        counters = int(reset_counts) if isinstance(reset_counts, (int, np.integer)) else tensor(
            reset_counts, "reset_counts")
    elif framework == "jax":
        import jax.numpy as jnp

        seed = jnp.asarray(seed, jnp.uint32)
        streams = jnp.asarray(env_ids, jnp.uint32)
        counters = jnp.asarray(reset_counts, jnp.uint32)
    else:
        seed = host_array(seed, "seed", np.uint64)
        streams = host_array(env_ids, "env_ids", np.uint64)
        counters = host_array(reset_counts, "reset_counts", np.uint64)
    low, high = halves if seed is None else (seed[..., 0], seed[..., 1])
    value = _mix(low ^ _mix(high ^ 0x53414D50))
    purpose = np.uint32(0x9E3779B9) if framework == "jax" else 0x9E3779B9
    return _mix(value ^ _mix(streams) ^ _mix(counters ^ purpose))


def _pick(thresholds: Any, bits: Any) -> Any:
    """The instances that the hashes ``bits`` draw from the table ``thresholds`` [I] (in the framework of ``bits``;
    torch: as int64): int32, in [0, I) whatever the table holds."""
    framework = _framework(bits)
    inner = thresholds[:-1]  # none of the I - 1 inner thresholds is above the bits: the last instance
    if framework == "torch":
        return _torch().searchsorted(inner, bits.clamp(max=0xFFFFFFFE).contiguous(), right=True, out_int32=True)
    if framework == "jax":
        import jax.numpy as jnp

        # the default method, a loop of a known length: XLA fuses an unrolled search into its users
        bits = jnp.minimum(bits, np.uint32(0xFFFFFFFE))
        return jnp.searchsorted(jnp.asarray(inner), bits, side="right").astype("int32")
    return np.searchsorted(inner, np.minimum(bits, 0xFFFFFFFE).astype(np.uint32), side="right").astype("int32")


def _mix(value: Any) -> Any:
    if _framework(value) == "jax":
        mask, first, second = np.uint32(0xFFFFFFFF), np.uint32(0x85EBCA6B), np.uint32(0xC2B2AE35)
    else:
        mask, first, second = 0xFFFFFFFF, 0x85EBCA6B, 0xC2B2AE35
    value = value & mask
    value = ((value ^ (value >> 16)) * first) & mask
    value = ((value ^ (value >> 13)) * second) & mask
    return (value ^ (value >> 16)) & mask


def _framework(value: Any) -> str:
    torch = sys.modules.get("torch")
    if torch is not None and isinstance(value, torch.Tensor):
        return "torch"
    jax = sys.modules.get("jax")
    if jax is not None and isinstance(value, (jax.Array, jax.core.Tracer)):
        return "jax"
    return "numpy"


def _env_range(num_envs: Any, first_env: Any) -> tuple[int, int]:
    """``num_envs`` and ``first_env`` as ints, checked: the env ids ``first_env .. first_env + num_envs - 1`` are the
    32-bit RNG streams of the environments' successor and instance draws, so they must lie in [0, 2**32)."""
    import operator

    try:
        n, first = operator.index(num_envs), operator.index(first_env)
    except TypeError:
        raise TypeError("mymyr: num_envs and first_env must be ints") from None
    if n < 0 or n > 0x7FFFFFFF:
        raise ValueError(f"mymyr: num_envs must be in [0, 2**31 - 1], not {n}")
    if first < 0 or first + n > 2**32:
        raise ValueError(
            f"mymyr: first_env must be in [0, 2**32 - num_envs] (the env ids are 32-bit RNG streams), not {first}"
        )
    return n, first


def _num_instances(table: Any) -> int:
    """The instances of a TaskSuite, a TaskTable, or a Task / TaskHandle (one)."""
    from mymyr._core import _rl

    return len(table) if isinstance(table, (_rl.TaskTable, _rl.TaskSuite)) else 1


def _instance_sampler(value: Any, num_instances: int, default_uniform: bool = True) -> Optional[InstanceSampler]:
    if isinstance(value, str):
        if value not in ("auto", "uniform"):
            raise ValueError("mymyr: sampler must be 'auto', 'uniform', an InstanceSampler or None")
        value = InstanceSampler(num_instances) if value == "uniform" or default_uniform else None
    if value is not None:
        if not isinstance(value, InstanceSampler):
            raise TypeError("mymyr: sampler must be 'auto', 'uniform', an InstanceSampler or None")
        if value.num_instances != num_instances:
            raise ValueError("mymyr: sampler instance count does not match the environment's table or suite")
    return None if num_instances == 1 else value
