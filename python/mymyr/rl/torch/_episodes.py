"""The statistics of finished episodes in tensors, where the episodes are."""

from typing import Any, Union

import torch

from mymyr._waits import to_device

from .._episodes import ENDS, LARGEST, UNITS, EpisodeTotals, columns, instances, outside
from .._ops import is_fake, unwrapped

__all__ = ["EpisodeStats"]


def _units(x: torch.Tensor) -> torch.Tensor:
    x = torch.nan_to_num(x.to(torch.float32).to(torch.float64), nan=0.0).clamp(-LARGEST, LARGEST)
    return torch.round(x * UNITS).to(torch.int64)


class EpisodeStats:
    """Statistics of the finished episodes per instance, on the device of the environments, which no call waits for::

        env = BatchedEnv(table, 4096, device="cuda", max_steps=200)
        stats = EpisodeStats(env.num_instances, device=env.device)
        for _ in range(100):
            stats.update(env.rollout(128, policy))                # or of every step
        episodes = stats.totals().episodes                        # int64 [num_instances, 3], on the device
        success = episodes[:, 0] / episodes.sum(1).clamp(min=1)   # the success rate per instance

    ``table`` is the int64 tensor ``[num_instances, 3, 4]`` of ``mymyr.rl.EpisodeStats``, updated in place: the same
    rows give the same table as on every other backend, in any order. Sums over processes
    (``torch.distributed.all_reduce``) are exact, too.

    ``status`` is an int32 tensor [1]. Bit 0 says that an update had an episode of an instance outside the table, which
    was not counted. It stays set until ``reset()``. Eager updates on the CPU raise ValueError instead.

    ``device``: None is torch's default device."""

    @torch.inference_mode(False)  # what is made here is written in place, inside inference mode and outside it
    def __init__(self, num_instances: int, *, device: Union[str, torch.device, None] = None) -> None:
        self.table = torch.zeros((instances(num_instances), ENDS, 4), dtype=torch.int64, device=device)
        self.status = torch.zeros(1, dtype=torch.int32, device=device)

    @property
    def num_instances(self) -> int:
        """The instances of the table."""
        return self.table.shape[0]

    def update(self, result: Any) -> None:
        """Adds the episodes that ended in ``result`` (``outcome != 0``): a :class:`StepResult`, a :class:`Rollout` with
        all its steps, or a mapping of the columns ``outcome``, ``final_task_ids``, ``final_steps``, ``final_return``
        and, where the environment has costs, ``final_cost``, tensors of one shape, whatever it is. TorchRL's keys::

            after = td["next"]  # of a rollout of PlanningEnv or a batch of a collector
            stats.update({"outcome": after["outcome"], "final_task_ids": after["task_id"],
                          "final_steps": after["steps"], "final_return": after["episode_return"]})

        On the device of the table the call waits for nothing. It traces under ``torch.compile`` and may be part of a
        CUDA graph."""
        device = self.table.device
        outcome, ids, steps, returns, costs = (
            None if x is None else x.reshape(-1)
            for x in columns(result, lambda name, x: to_device("EpisodeStats.update", name, x, device).detach()))
        end, ids = outcome.to(torch.int64) - 1, ids.to(torch.int64)
        counted = (ids >= 0) & (ids < self.num_instances) & (end >= 0) & (end < ENDS)
        lost = ((outcome != 0) & ~counted).any()
        if device.type == "cpu" and not torch.compiler.is_compiling() and not is_fake(lost) and unwrapped(lost) is lost:
            if lost:
                raise outside(self.num_instances)
        else:
            self.status.bitwise_or_(lost.to(torch.int32))
        rows = torch.stack([torch.ones_like(ids), steps.to(torch.int64), _units(returns),
                            torch.zeros_like(ids) if costs is None else _units(costs)], -1)
        # a row without an ended episode adds zeros to the first entry: no shape depends on the values
        at = torch.where(counted, ids * ENDS + end, 0)
        self.table.view(-1, 4).index_add_(0, at, rows * counted[:, None])

    def totals(self) -> EpisodeTotals:
        """The sums so far: new tensors on the device, int64 and float64."""
        episodes, steps, returns, costs = self.table.unbind(-1)
        return EpisodeTotals(episodes.clone(), steps.clone(), returns.to(torch.float64) / UNITS,
                             costs.to(torch.float64) / UNITS)

    def reset(self) -> None:
        """Starts again without episodes, in the same tensors."""
        self.table.zero_()
        self.status.zero_()
