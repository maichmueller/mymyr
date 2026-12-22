"""The counter-based RNG of the environments: Philox-4x32-10, the same on the host and the device.

A draw is a pure function of (seed, env id, draw counter, purpose): the successor of environment ``first_env + i`` at
its draw counter ``d`` is ``successor_indices(seed, first_env + i, d, count)``. No state is shared between
environments, so trajectories do not depend on the batch an environment runs in, the thread count, or the device's
launch configuration. The purpose separates what is drawn (``PURPOSE_SUCCESSOR``: the random policy's successors,
``PURPOSE_HER``: hindsight relabels, ``PURPOSE_POLICY``: :func:`mymyr.rl.segment_sample`), so equal counters of two
purposes give unrelated bits.

:func:`block` computes the draws' random words with torch operations, on the device of its arguments and without
waiting for it. :func:`philox` and :func:`successor_indices` compute on the host (tests, replays); the environments
draw on their own device.
"""

from typing import Union

import numpy as np
import torch

from mymyr._core import _rl_torch

__all__ = ["PURPOSE_HER", "PURPOSE_POLICY", "PURPOSE_SUCCESSOR", "block", "philox", "successor_indices"]

PURPOSE_SUCCESSOR = 0  # rl::rng::k_successor
PURPOSE_HER = 1  # rl::rng::k_her
PURPOSE_POLICY = 3  # rl::rng::k_policy

_WORD = 0xFFFFFFFF

ArrayLike = Union[torch.Tensor, np.ndarray, int]


def _numpy(x: ArrayLike) -> np.ndarray:
    return x.detach().cpu().numpy() if isinstance(x, torch.Tensor) else np.asarray(x)


def _host(a: np.ndarray, dtype: np.dtype, n: int) -> np.ndarray:
    if a.ndim == 0:
        a = np.full(n, a)
    return np.ascontiguousarray(a.astype(dtype, copy=False))


def philox(counters: ArrayLike, seed: int) -> torch.Tensor:
    """Philox-4x32-10 blocks: counters [n, 4] uint32 under the key (seed low, seed high) -> [n, 4] (as int64 values
    in [0, 2^32)), equal to cuRAND's ``curand_Philox4x32_10``."""
    c = counters.detach().cpu().numpy() if isinstance(counters, torch.Tensor) else np.asarray(counters)
    c = np.ascontiguousarray(c.astype(np.uint32)).reshape(-1, 4)
    return torch.from_numpy(np.asarray(_rl_torch.philox(c, int(seed))).astype(np.int64))


def block(seed: int, env: torch.Tensor, draw: torch.Tensor, purpose: int) -> tuple[torch.Tensor, ...]:
    """The Philox blocks of (seed; draw, env, purpose) (``rl::rng::block``) for integer tensors ``env`` and ``draw``
    [n]: four int64 tensors [n] of 32-bit words, on their device and equal to :func:`philox` of the counters (draw low,
    draw high, env, purpose). It waits for nothing, traces under ``torch.compile`` and captures into CUDA graphs."""
    env, draw = env.to(torch.int64), draw.to(torch.int64)
    keys = [seed & _WORD, (seed >> 32) & _WORD]
    factors = torch.full((2, 1), 0xD2511F53, device=env.device)
    factors[1] = 0xCD9E8D57
    # the words that a round multiplies, and the words it passes on: rows (c0, c2) and (c1, c3), low 32 bits
    high, low = torch.stack((draw, env)), torch.stack((draw >> 32, torch.full_like(env, purpose)))
    for _ in range(10):
        product = ((high & _WORD) * factors).flip(0)
        high = (product >> 32) ^ low
        high[0].bitwise_xor_(keys[0])
        high[1].bitwise_xor_(keys[1])
        low = product
        keys = [(keys[0] + 0x9E3779B9) & _WORD, (keys[1] + 0xBB67AE85) & _WORD]
    words = torch.cat((high, low)) & _WORD
    return words[0], words[2], words[1], words[3]


def successor_indices(seed: int, envs: ArrayLike, draws: ArrayLike, counts: ArrayLike) -> torch.Tensor:
    """The random policy's choice for env ids ``envs``, draw counters ``draws`` and successor counts ``counts``
    (broadcast from scalars): a uniform index in [0, count), -1 where count is 0. Returns int64 [n] on the CPU."""
    arrays = [_numpy(x) for x in (envs, draws, counts)]
    n = max(a.size for a in arrays)
    e = _host(arrays[0], np.int64, n)
    d = _host(arrays[1], np.int64, n)
    c = _host(arrays[2], np.int32, n)
    return torch.from_numpy(np.asarray(_rl_torch.successor_indices(int(seed), e, d, c)))
