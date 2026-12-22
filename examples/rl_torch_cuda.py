"""Run a batched PyTorch planning environment on CUDA."""

from pathlib import Path

import mymyr
import torch
from mymyr.rl.torch import BatchedEnv

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "tests/data/pddl/blocks"
task = mymyr.Task.from_pddl(DATA / "domain.pddl", DATA / "probBLOCKS-8-0.pddl", atoms="dense")
env = BatchedEnv(task, 4, device=torch.device("cuda", 0), max_steps=4, seed=0)
step = env.step(final=True)
print(env.states.shape, step.reward.shape)


def last_action(env, obs):
    """The last applicable action, with the number of actions as an extra output."""
    return obs.count.to(torch.int64) - 1, {"count": obs.count.clone()}


rollout = env.capture(8, last_action).replay()  # eight steps and the policy in one CUDA graph
print(rollout.reward.shape, rollout.extras["count"].shape)
