"""Functions of batches of state rows on the host (NumPy, torch on the CPU): goals, goal counts, statuses and the
instances' arrays."""

import re

import numpy as np
import pytest

from mymyr import rl
from row_tasks import GOALS, parts_task

UNDECIDED = [name for name, goal in GOALS.items() if goal.undecided]


# ------------------------------------------------------------------------------------------------ goals as masks
@pytest.mark.parametrize("name", UNDECIDED)
def test_goal_masks_refuse_a_goal_that_they_do_not_decide(name):
    why = re.escape(GOALS[name].undecided)
    task = parts_task(name)
    table = rl.TaskTable([parts_task("literals"), task])
    with pytest.raises(ValueError, match=f"the goal has {why}; a mask test cannot decide it"):
        task.goal_masks()
    for source, instance in ((task, 0), (table, 1), (rl.TaskSuite([table]), 1)):
        message = f"the goal of instance {instance} has {why}; a mask test cannot decide it"
        with pytest.raises(ValueError, match=message):
            rl.goal_masks(source)
        with pytest.raises(ValueError, match=message):
            rl.goal_masks(source, np.zeros(2, np.int32))
        if source is not task:
            with pytest.raises(ValueError, match=message):
                source.goal_masks()


@pytest.mark.parametrize("name", UNDECIDED)
def test_environments_with_goals_of_their_own_refuse_such_an_instance(name):
    table = rl.TaskTable([parts_task("literals"), parts_task(name)])
    message = f"cannot express the goal of instance 1 \\(it has {re.escape(GOALS[name].undecided)}\\)"
    with pytest.raises(ValueError, match=message):
        rl.CpuEnvPool(table, num_envs=2, goals=True).reset()
    pytest.importorskip("torch")
    from mymyr.rl.torch import BatchedEnv

    with pytest.raises(ValueError, match=message):
        BatchedEnv(table, 2, goals=True).reset()


def test_an_episode_ends_where_the_whole_goal_holds():
    """The goal (and (on a) (>= (level a) 2) ...) needs a to be switched on twice; its atoms hold after the first."""
    torch = pytest.importorskip("torch")
    from mymyr.rl.torch import BatchedEnv

    task = parts_task("numeric")
    env = BatchedEnv(task, 1, actions="label", autoreset=False)
    env.reset()
    ended = []
    for schema, thing in (("switch-off", 2), ("switch-on", 1), ("switch-on", 0), ("switch-off", 0), ("switch-on", 0)):
        label = (torch.tensor([task.schemas.index(schema)], dtype=torch.int32), torch.tensor([[thing, -1]], dtype=torch.int32))
        ended.append(bool(env.step(label).terminated))
    assert ended == [False, False, False, False, True]
