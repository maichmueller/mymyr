"""The torch and TorchRL environments of probabilistic tasks on the CPU: the draws of a CpuEnvPool, which
test_probabilistic_env.py compares with the task."""

import numpy as np
import pytest

from probabilistic_steps import load

torch = pytest.importorskip("torch")
mymyr = pytest.importorskip("mymyr")
from mymyr import rl  # noqa: E402
from mymyr.rl import torch as rt  # noqa: E402

N, LIMIT, STEPS = 8, 6, 20
FIELDS = ["states", "drawn", "reward", "terminated", "truncated", "schema", "binding", "count", "final_states", "cost"]


def env_of(table, **options):
    return rt.BatchedEnv(table, N, device="cpu", seed=3, max_steps=LIMIT, costs=True, **options)


def reference(table):
    pool = rl.CpuEnvPool(table, N, seed=3, max_steps=LIMIT, costs=True)
    pool.reset()
    return [pool.step() for _ in range(STEPS)]


def same(step, batch, k=None):
    for name in FIELDS:
        got = getattr(step, name)
        got = (got if k is None else got[k]).numpy()
        want = np.asarray(getattr(batch, name))
        if name in ("states", "final_states"):
            got = got.astype(np.uint64)
        if name == "final_states" and got.shape[0] == 0:
            continue
        np.testing.assert_array_equal(got, want, err_msg=name)


@pytest.mark.parametrize("name", ["tires", "courier"])
def test_steps_and_rollouts(name):
    table = rl.TaskTable([load(name)])
    batches = reference(table)
    env = env_of(table)
    assert env.probabilistic
    env.reset()
    for batch in batches:
        same(env.step(None, final=True), batch)
    env = env_of(table)
    env.reset()
    rollout = env.rollout(STEPS, final=True)
    for k, batch in enumerate(batches):
        same(rollout, batch, k)


def test_deterministic_tasks_report_none():
    env = env_of(rl.TaskTable([load("tires").determinized()]))
    env.reset()
    assert not env.probabilistic and env.step(None).drawn is None and env.rollout(3).drawn is None


@pytest.mark.needs_gil
def test_compiled_step():
    table = rl.TaskTable([load("tires")])
    batches = reference(table)
    env = env_of(table)
    env.reset()
    step = torch.compile(lambda: env.step(None, final=True), backend="eager", fullgraph=True)
    for batch in batches[:4]:
        same(step(), batch)


def test_step_path():
    table = rl.TaskTable([load("tires")])
    batches = reference(table)
    walked = env_of(table, actions="label")
    walked.reset()
    schema = torch.from_numpy(np.stack([np.array(b.schema) for b in batches[:3]], axis=1))
    binding = torch.from_numpy(np.stack([np.array(b.binding) for b in batches[:3]], axis=1))
    path = walked.step_path(schema=schema, binding=binding, index=None, length=torch.full((N,), 3))
    # a path stops where its episode ends, and these batches go on with the next one
    going = ~np.any([np.asarray(b.terminated) | np.asarray(b.truncated) for b in batches[:2]], axis=0)
    assert going.any()
    np.testing.assert_array_equal(path.drawn.numpy()[going], np.asarray(batches[2].drawn)[going])
    np.testing.assert_array_equal(walked.states.numpy().astype(np.uint64)[going],
                                  np.asarray(batches[2].states)[going])
    env = env_of(table)
    env.reset()
    assert (env.step_path(schema=None, binding=None, index=torch.zeros((N, 1), dtype=torch.int64), length=torch.ones(N)
                          .to(torch.int64)).drawn >= 0).all()
    with pytest.raises(ValueError, match="mymyr: .*probabilistic"):
        env.step_path(schema=None, binding=None, index=torch.zeros((N, 2), dtype=torch.int64), length=torch.full((N,), 2))


def test_saved_states():
    env = env_of(rl.TaskTable([load("tires")]))
    env.reset()
    env.step(None)
    saved = env.state_dict()
    first = [env.step(None).drawn.clone() for _ in range(5)]
    env.load_state_dict(saved)
    for drawn in first:
        assert torch.equal(env.step(None).drawn, drawn)


@pytest.mark.needs_gil
def test_planning_env():
    pytest.importorskip("torchrl")
    from torchrl.envs.utils import check_env_specs

    table = rl.TaskTable([load("tires")])
    batches = reference(table)
    env = rt.PlanningEnv(table, N, device="cpu", seed=3, max_steps=LIMIT, costs=True)
    td = env.reset()
    assert (td["drawn"] == -1).all()
    going = np.ones(N, bool)  # the rows whose first episode goes on: this environment resets none on its own
    for batch in batches[:3]:
        td["action"] = env.batched.random_actions()
        td = env.step(td)["next"]
        np.testing.assert_array_equal(td["drawn"].numpy()[going], np.asarray(batch.drawn)[going])
        going &= ~td["done"].numpy()[:, 0]
    saved = env.state_dict()
    assert torch.equal(env.observe()["drawn"], td["drawn"])
    env.reset()
    env.load_state_dict(saved)
    assert torch.equal(env.observe()["drawn"], td["drawn"])
    check_env_specs(env)


def test_refusals():
    table = rl.TaskTable([load("tires")])
    env = env_of(table)
    env.reset()
    with pytest.raises(ValueError, match="mymyr: .*probabilistic"):
        rt.RandomWalks(table, 2, 1, 1, device="cpu")
    with pytest.raises(ValueError, match="mymyr: .*probabilistic"):
        rt.evaluate(table, None, max_steps=3, device="cpu")


def test_the_gpu_environments_refuse():
    cuda = pytest.importorskip("mymyr.cuda", exc_type=ImportError)
    if not cuda.available() or cuda.device_count() == 0:
        pytest.skip("no CUDA device")
    table = rl.TaskTable([load("tires")])
    with pytest.raises(ValueError, match=r"mymyr: .*probabilistic.*determinized\(\)"):
        rt.BatchedEnv(table, 2, device="cuda")
    assert rt.BatchedEnv(rl.TaskTable([load("tires").determinized()]), 2, device="cuda").num_envs == 2
