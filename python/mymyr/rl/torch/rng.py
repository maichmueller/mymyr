"""The counter-based RNG of the environments: Philox-4x32-10, the same on the host and the device.

A draw is a pure function of (seed, env id, draw counter, purpose): the successor of environment ``first_env + i`` at
its draw counter ``d`` is ``successor_indices(seed, first_env + i, d, count)``. No state is shared between
environments, so trajectories do not depend on the batch an environment runs in, the thread count, or the device's
launch configuration. The purpose separates what is drawn (``PURPOSE_SUCCESSOR``: the random policy's successors,
``PURPOSE_HER``: hindsight relabels, ``PURPOSE_POLICY``: :func:`mymyr.rl.segment_sample`, ``PURPOSE_OUTCOME``: the
outcomes of the actions of probabilistic tasks), so equal counters of two purposes give unrelated bits. mymyr keeps the
purposes whose low byte is 0 to 5 (2: lifted goal templates, 4: tree search); draws of your own take 6 to 255.

:func:`block` computes the draws' random words with torch operations, on the device of its arguments and without
waiting for it. :func:`philox` and :func:`successor_indices` compute on the host (tests, replays); the environments
draw on their own device.
"""

import operator
from typing import Union

import numpy as np
import torch

from mymyr._core import _rl_torch
from mymyr.rl._ops import host_array

__all__ = ["PURPOSE_HER", "PURPOSE_OUTCOME", "PURPOSE_POLICY", "PURPOSE_SUCCESSOR", "block", "philox", "successor_indices"]

PURPOSE_SUCCESSOR = 0  # rl::rng::k_successor
PURPOSE_HER = 1  # rl::rng::k_her
PURPOSE_POLICY = 3  # rl::rng::k_policy
PURPOSE_OUTCOME = 5  # rl::rng::k_outcome

_WORD = 0xFFFFFFFF
_INTEGERS = (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8, torch.uint16, torch.uint32, torch.uint64)

ArrayLike = Union[torch.Tensor, np.ndarray, int]


def _host(a: np.ndarray, dtype: np.dtype, n: int) -> np.ndarray:
    if a.ndim == 0:
        a = np.full(n, a)
    return np.ascontiguousarray(a.astype(dtype, copy=False))


def philox(counters: ArrayLike, seed: int) -> torch.Tensor:
    """Philox-4x32-10 blocks: counters [n, 4] uint32 under the key (seed low, seed high) -> [n, 4] (as int64 values
    in [0, 2^32)), equal to cuRAND's ``curand_Philox4x32_10``."""
    c = host_array(counters, "counters", call="philox")
    c = np.ascontiguousarray(c.astype(np.uint32)).reshape(-1, 4)
    return torch.from_numpy(np.asarray(_rl_torch.philox(c, int(seed))).astype(np.int64))


def _signed(seed: int) -> int:
    """The int64 with the 64 bits of ``seed``, as a tensor holds a seed."""
    return ((operator.index(seed) + (1 << 63)) & ((1 << 64) - 1)) - (1 << 63)


def block(seed: Union[int, torch.Tensor], env: torch.Tensor, draw: torch.Tensor, purpose: int
          ) -> tuple[torch.Tensor, ...]:
    """The Philox blocks of (seed; draw, env, purpose) (``rl::rng::block``) for integer tensors ``env`` and ``draw`` of
    any shapes that broadcast: four int64 tensors of 32-bit words in the broadcast shape, on their device and equal to
    :func:`philox` of the counters (draw low, draw high, env, purpose). ``seed`` is an int or a 0-d int64 tensor on the
    same device (``BatchedEnv.seed``), which a CUDA graph and a compiled function read on every run, while they keep an
    int as a constant. It waits for nothing, traces under ``torch.compile`` and captures into CUDA graphs."""
    for name, x in (("env", env), ("draw", draw)):
        if x.dtype not in _INTEGERS:
            raise ValueError(f"mymyr: block: '{name}' must be an integer tensor, not {x.dtype}")
    if not isinstance(seed, torch.Tensor):
        seed = torch.full((), _signed(seed), dtype=torch.int64, device=env.device)
    elif seed.dtype != torch.int64 or seed.ndim or seed.device != env.device:
        raise ValueError(f"mymyr: block: 'seed' must be an int or an int64 tensor [] on {env.device}, not {seed.dtype} "
                         f"{list(seed.shape)} on {seed.device}")
    env, draw = torch.broadcast_tensors(env.to(torch.int64), draw.to(torch.int64))
    lanes = (2, *(1,) * env.ndim)

    def pair(first: int, second: int) -> torch.Tensor:
        words = torch.full(lanes, first, dtype=torch.int64, device=env.device)
        words[1] = second
        return words

    factors = pair(0xD2511F53, 0xCD9E8D57)
    rounds = torch.arange(10, device=env.device).reshape(10, *(1,) * len(lanes))
    keys = (torch.stack((seed, seed >> 32)) & _WORD).reshape(lanes) + rounds * pair(0x9E3779B9, 0xBB67AE85)
    # the words that a round multiplies, and the words it passes on: rows (c0, c2) and (c1, c3), low 32 bits
    high, low = torch.stack((draw, env)), torch.stack((draw >> 32, torch.full_like(env, purpose)))
    for key in keys.unbind():
        product = ((high & _WORD) * factors).flip(0)
        high, low = (product >> 32) ^ low ^ key, product
    words = torch.cat((high, low)) & _WORD
    return words[0], words[2], words[1], words[3]


def successor_indices(seed: int, envs: ArrayLike, draws: ArrayLike, counts: ArrayLike) -> torch.Tensor:
    """The random policy's choice for env ids ``envs``, draw counters ``draws`` and successor counts ``counts``
    (broadcast from scalars): a uniform index in [0, count), -1 where count is 0. Returns int64 [n] on the CPU."""
    arrays = [host_array(x, name, call="successor_indices")
              for x, name in ((envs, "envs"), (draws, "draws"), (counts, "counts"))]
    n = max(a.size for a in arrays)
    e = _host(arrays[0], np.int64, n)
    d = _host(arrays[1], np.int64, n)
    c = _host(arrays[2], np.int32, n)
    return torch.from_numpy(np.asarray(_rl_torch.successor_indices(int(seed), e, d, c)))
