"""One process per device (docs/rl.md, "Several GPUs"): two processes that each hold their rows of one batch run the
torch training loop, and give what one process with all rows gives: with gloo on the CPU, and with NCCL on a GPU each
(``CUDA_VISIBLE_DEVICES=0,1``)."""

import concurrent.futures
import importlib.util
import pathlib

import pytest

import mymyr
from python_children import run_code

pytestmark = [
    pytest.mark.skipif(not hasattr(mymyr, "Domain"), reason="built without the loki front end"),
    pytest.mark.skipif(importlib.util.find_spec("torch") is None, reason="torch is not installed"),
]

BLOCKS = pathlib.Path(__file__).resolve().parents[1] / "data/pddl/blocks"

# python -c LOOP rank world port result data device: rank 0 saves what the processes hold together
LOOP = """
import datetime, sys
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from mymyr import rl
from mymyr.rl.torch import BatchedEnv, EpisodeStats, RandomWalks, evaluate

rank, R, port = (int(x) for x in sys.argv[1:4])
result, data, cuda = sys.argv[4], sys.argv[5], sys.argv[6] == "cuda"
device = torch.device("cuda", rank) if cuda else torch.device("cpu")
torch.set_default_device(device)
if cuda:
    torch.cuda.set_device(device)
torch.set_num_threads(1)
limit = datetime.timedelta(seconds=60)
store = dist.TCPStore("127.0.0.1", port, is_master=False, timeout=limit)
dist.init_process_group("nccl" if cuda else "gloo", store=dist.PrefixStore(f"world{R}", store), rank=rank, world_size=R, timeout=limit)

N, K, ACTIONS = 24, 6, 64
a, b = rank * N // R, (rank + 1) * N // R
table = rl.TaskTable.from_pddl(data + "/domain.pddl", [data + "/probBLOCKS-8-0.pddl", data + "/smedium.pddl"])
env = BatchedEnv(table, b - a, first_env=a, seed=0, max_steps=5, device=device)
torch.manual_seed(0)
net = torch.nn.Linear(64 * env.words, ACTIONS).double()
start = torch.nn.Linear(64 * env.words, ACTIONS)  # a network that no update changes
model = DistributedDataParallel(net)
optimizer = torch.optim.SGD(model.parameters(), lr=0.05)
stats = EpisodeStats(env.num_instances, device=device)


def scores(network, states, count):
    bits = (states[:, :, None] >> torch.arange(64)) & 1
    x = network(bits.flatten(1).to(network.weight.dtype))
    return x.masked_fill(torch.arange(ACTIONS) >= count[:, None], -1e9)


def policy(env, obs):
    offsets = torch.arange(env.num_envs + 1) * ACTIONS
    logits = scores(net, obs.states, obs.count).float()
    return rl.segment_sample(logits.flatten(), offsets, seed=env.seed, env_ids=env.env_ids, draws=env.draws)


relabeled = []
for update in range(4):
    out = env.rollout(K, policy, final=True)
    env.check_errors()
    stats.update(out)
    total = stats.table.clone()
    dist.all_reduce(total)
    episodes = total[:, :, 0].double()
    env.set_instance_weights(1.1 - (episodes[:, 0] + 1) / (episodes.sum(1) + 2))
    goals = rl.her_relabel(out.final_states, out.terminated | out.truncated, strategy="future", k=2,
                           env_ids=env.env_ids, seed=update)
    relabeled.append(goals[0])
    seen = out.observed()
    logp = model(((seen.states[:, :, None] >> torch.arange(64)) & 1).flatten(1).double())
    logp = logp.masked_fill(torch.arange(ACTIONS) >= seen.count[:, None], -1e9).log_softmax(1)
    taken = logp.gather(1, out.action.flatten().clamp(min=0)[:, None])[:, 0]
    loss = -(taken * out.reward.flatten().double()).mean() + 1e-3 * logp.clamp(min=-20).mean()
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

walks = RandomWalks(table, b - a, 4, 4, seed=3, device=device, first_row=a, total_rows=N)
walks(3, 2, atoms=2)
walked = walks(3, 2, atoms=2)


def greedy(env, obs):
    return scores(start, obs.states, obs.count).argmax(1)


part = evaluate(table, greedy, max_steps=12, episodes=5, device=device, part=(rank, R))


def gathered(x, dim=0):
    parts = [None] * R
    dist.all_gather_object(parts, x.cpu())
    return torch.cat(parts, dim)


mine = dict(states=gathered(env.states), task_ids=gathered(env.task_ids), draws=gathered(env.draws),
            reset_counts=gathered(env.reset_counts), env_ids=gathered(env.env_ids),
            walk_states=gathered(walked.states), walk_goals=gathered(walked.goal_pos),
            relabeled=gathered(torch.stack(relabeled), 2))
parts = [None] * R
dist.all_gather_object(parts, part.without_table())
merged = rl.Evaluation.merge(parts, table=table)
merged.validate()
if rank == 0:
    for name in ("outcome", "cost", "steps", "returns"):
        mine[name] = torch.from_numpy(getattr(merged, name).copy())
    torch.save(dict(rows=mine, table=total.cpu(), weight=net.weight.detach().cpu()), result)
dist.destroy_process_group()
"""


@pytest.mark.needs_gil
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_two_processes_train_on_one_batch_as_one_process_does(tmp_path, device):
    torch = pytest.importorskip("torch")
    if not torch.distributed.is_available() or not torch.distributed.is_gloo_available():
        pytest.skip("torch without gloo")
    if device == "cuda" and not (torch.distributed.is_nccl_available() and torch.cuda.device_count() >= 2):
        pytest.skip("NCCL needs two visible GPUs")
    store = torch.distributed.TCPStore("127.0.0.1", 0, is_master=True, wait_for_workers=False)  # a free port

    def run(world):
        result = tmp_path / f"world{world}.pt"
        with concurrent.futures.ThreadPoolExecutor(world) as threads:
            children = [threads.submit(run_code, LOOP, str(rank), str(world), str(store.port), str(result), str(BLOCKS),
                                       device, timeout=120, capture_output=True, check=False) for rank in range(world)]
            for child in children:
                done = child.result()
                assert done.returncode == 0, done.stderr
        return torch.load(result)

    one, two = run(1), run(2)
    assert one["rows"].keys() == two["rows"].keys()
    for name, value in one["rows"].items():
        assert torch.equal(value.nan_to_num(), two["rows"][name].nan_to_num()), name
    assert torch.equal(one["table"], two["table"]) and int(one["table"][:, :, 0].sum()) > 0
    assert one["rows"]["env_ids"].tolist() == list(range(24)) and one["rows"]["outcome"].shape == (2, 5)
    torch.testing.assert_close(one["weight"], two["weight"], atol=1e-10, rtol=0)  # sums in another order
