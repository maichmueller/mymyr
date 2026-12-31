"""Train a relational policy for blocks world with everything on the GPU, and test it on larger problems.

    python examples/rl_training_cuda.py [--updates 100] [--envs 1024] [--device 0]
    torchrun --nproc-per-node=2 examples/rl_training_cuda.py --envs 2048      # one process per GPU

The problems come from random walks: a walk's end is the goal, and the walks get longer as the policy solves more of
them. Walks, episodes, encodings, forward passes and updates stay on the device, and the walks and the rollouts are one
CUDA graph each. The network scores the actions of a state as entities of its graph, so it is independent of the number
of blocks: it learns on 4 to 6 blocks and is tested on 7 to 10.
"""

import argparse
import os
import random
import time
from pathlib import Path

import mymyr
import numpy as np
import torch
import torch.distributed as dist
from mymyr import encoding, rl
from mymyr.rl.torch import BatchedEnv, EpisodeStats, RandomWalks, evaluate
from torch import nn
from torch.nn.parallel import DistributedDataParallel

DOMAIN = mymyr.Domain.from_file(str(Path(__file__).resolve().parents[1] / "tests/data/pddl/blocks/domain.pddl"))
STEPS, LONGEST = 16, 64  # steps per rollout, moves of the longest walk


def problem(blocks, seed):
    """Random towers to be rebuilt as other random towers."""
    rng = random.Random(seed)
    names = [f"b{i}" for i in range(blocks)]

    def towers():
        order = rng.sample(names, blocks)
        return [("ontable", order[0])] + [("ontable", b) if rng.random() < 0.3 else ("on", b, below)
                                          for below, b in zip(order, order[1:])]

    start = towers()
    covered = {atom[2] for atom in start if atom[0] == "on"}
    init = start + [("clear", b) for b in names if b not in covered] + [("handempty",)]
    return mymyr.Task.from_problem(DOMAIN, objects=names, init=init, goal=[a for a in towers() if a[0] == "on"],
                                   name=f"blocks-{blocks}-{seed}", atoms="dense")


class Layer(nn.Module):
    """Every tuple combines its relation and the entities at its positions; every entity sums its tuples' answers."""

    def __init__(self, relations, width, positions=4):
        super().__init__()
        self.relation = nn.Embedding(relations, width)
        self.read = nn.Parameter(torch.randn(positions, width))
        self.write = nn.Parameter(torch.randn(positions, width))
        self.combine = nn.Sequential(nn.Linear(width, width), nn.ReLU(), nn.Linear(width, width))
        self.norm = nn.LayerNorm(width)

    def forward(self, entities, args, columns, tuples):
        used = columns.live[:, None]
        given = entities.index_select(0, args) * self.read.index_select(0, columns.position)
        given = given + self.relation(columns.relation)
        read = torch.where(used, given, 0)
        messages = self.combine(read.new_zeros(tuples, read.shape[1]).index_add(0, columns.tuple, read))
        answer = messages.index_select(0, columns.tuple) * self.write.index_select(0, columns.position)
        answer = torch.where(used, answer, 0)
        return entities + self.norm(torch.zeros_like(entities).index_add(0, args, answer))


class Policy(nn.Module):
    """A score per action target and a value per state."""

    def __init__(self, encoder, width=64, layers=4):
        super().__init__()
        self.width = width
        self.layers = nn.ModuleList(Layer(encoder.schema.num_relations, width) for _ in range(layers))
        self.score = nn.Sequential(nn.Linear(width, width), nn.ReLU(), nn.Linear(width, 1))
        self.value = nn.Sequential(nn.Linear(width, width), nn.ReLU(), nn.Linear(width, 1))

    def forward(self, batch):
        args, columns = batch.relation_args.long(), encoding.tuple_columns(batch)
        graphs, slots = batch.num_objects.shape[0], len(batch.entity_role)
        x = torch.zeros(slots, self.width, device=args.device)
        for layer in self.layers:
            x = layer(x, args, columns, len(args) + graphs * batch.num_relations)
        actions = encoding.action_indices(batch)
        scores = self.score(x[batch.target_entity.long().clamp(0, slots - 1)]).squeeze(1)
        scores = torch.where(actions >= 0, scores, -torch.inf)
        first = batch.entity_offsets.long()
        owner = torch.searchsorted(first, torch.arange(slots, device=x.device), right=True) - 1
        pooled = torch.zeros(graphs + 1, self.width, device=x.device).index_add(0, owner.clamp(0, graphs), x)[:graphs]
        size = (first[1:] - first[:-1]).clamp(min=1)[:, None]
        return scores, self.value(pooled / size).squeeze(1)


def capacities(encoder, table, graphs, device, margin=2):
    """Room for batches of ``graphs`` states: what states of random episodes take, and a margin.
    ``encoder.capacity_bounds`` can never be exceeded, but the network would compute on many times the entries."""
    env = BatchedEnv(table, 1024, device=device, max_steps=32)
    env.rollout(32)
    batch = encoder.encode(env.states, env.task_ids, actions=True)
    sizes = dict(entities=len(batch.entity_role), args=len(batch.relation_args), targets=len(batch.target_entity))
    return dict(graphs=graphs, **{name: int(margin * graphs / 1024 * size) + 256 for name, size in sizes.items()})


def parse():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--updates", type=int, default=100)
    parser.add_argument("--envs", type=int, default=1024, help="environments of all processes together")
    parser.add_argument("--device", type=int, default=int(os.environ.get("LOCAL_RANK", 0)))
    parser.add_argument("--minibatch", type=int, default=2048, help="states of all processes per gradient step")
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def main():
    args = parse()
    torch.cuda.set_device(args.device)
    device = torch.device("cuda", args.device)
    if dist.is_torchelastic_launched():
        dist.init_process_group("nccl")
    rank, R = (dist.get_rank(), dist.get_world_size()) if dist.is_initialized() else (0, 1)
    N, minibatch, B = args.envs // R, args.minibatch // R, 4  # of this process; problems in the bank per environment

    table = rl.TaskTable([problem(4 + i % 3, i) for i in range(48)])
    tests = rl.TaskTable([problem(7 + i % 4, 1000 + i) for i in range(64)])
    encoder, test_encoder = (encoding.FlatRelationEncoder(t, targets=("action",)) for t in (table, tests))
    assert encoder.schema_fingerprint == test_encoder.schema_fingerprint  # one network reads both
    env = BatchedEnv(table, N, first_env=rank * N, seed=args.seed, device=device, goals=True, starts=B * N, max_steps=32,
                     observation=encoder, obs_actions=True, obs_capacities=capacities(encoder, table, N, device))
    # the problems: row r walks in instance r % 48, and all the `on` atoms of its last state are the goal
    rows = np.arange(rank * B * N, (rank + 1) * B * N)
    walks = RandomWalks(table, B * N, max_prefix=16, max_length=LONGEST, seed=args.seed, device=device,
                        first_row=rank * B * N, total_rows=R * B * N)
    length = torch.ones(B * N, dtype=torch.int32, device=device)  # written between the replays
    problems = walks.capture(prefix=16, length=length, new=False,
                             among=rl.predicate_atoms(table, ["on"], rows % len(table)))

    torch.manual_seed(args.seed)
    net = Policy(encoder).to(device)
    model = DistributedDataParallel(net) if R > 1 else net
    optimizer = torch.optim.Adam(net.parameters(), lr=5e-4, fused=True)
    torch.manual_seed(args.seed + rank)

    def act(env, obs):
        scores, value = net(obs.encoding)
        offsets = obs.encoding.target_offsets
        target = rl.segment_sample(scores, offsets, seed=env.seed, env_ids=env.env_ids, draws=env.draws)
        logp = rl.segment_take(rl.segment_log_softmax(scores, offsets), offsets, target)
        return encoding.action_of_target(obs.encoding, target), {"logp": logp, "value": value}

    def greedy(env, obs):
        scores, _ = net(obs.encoding)
        return encoding.action_of_target(obs.encoding, rl.segment_argmax(scores, obs.encoding.target_offsets))

    def coverage(policy):
        """The solved part of the test problems, which the processes share."""
        part = evaluate(tests, policy, max_steps=80, device=device, observation=test_encoder, obs_actions=True,
                        obs_capacities=capacities(test_encoder, tests, len(tests), device, margin=4), part=(rank, R))
        solved = torch.tensor([(part.outcome == rl.Outcome.GOAL).sum(), len(tests)], device=device)
        if R > 1:
            dist.all_reduce(solved[:1])
        return float(solved[0] / solved[1])

    before = coverage(None), coverage(greedy)
    env.set_starts(problems.replay())
    env.reset()
    rollout = env.capture(STEPS, act, record_obs=False, bootstrap=lambda env, obs: net(obs.encoding)[1])
    sizes = capacities(encoder, table, minibatch, device)
    overflow = torch.zeros((), dtype=torch.bool, device=device)
    stats, longest, reports, steps = EpisodeStats(len(table), device=device), 2, 0, 0
    torch.cuda.synchronize(device)
    begin = time.perf_counter()
    for update in range(1, args.updates + 1):
        length.random_(1, longest + 1)
        env.set_starts(problems.replay())
        out = rollout.replay()
        stats.update(out)
        overflow |= (out.obs_sizes[:, 5] != 0).any()
        # nothing follows a truncated episode: the policy did not reach its goal
        last = torch.where(out.truncated, 0, out.bootstrap)
        advantage, target = rl.gae(out.reward, out.extras["value"], out.terminated, out.truncated, last, gamma=0.95,
                                   lam=0.95)
        advantage, target = advantage.flatten(), target.flatten()
        advantage = (advantage - advantage.mean()) / (advantage.std() + 1e-6)
        for rows in torch.randperm(STEPS * N, device=device).split(minibatch):
            seen = out.observed(rows)
            batch = encoder.encode(seen.states, seen.task_ids, goals=(seen.goal_pos, seen.goal_neg), actions=True,
                                   capacities=sizes)
            overflow |= batch.device_sizes[5] != 0
            scores, value = model(batch)
            chosen = encoding.target_of_action(batch, out.action.flatten()[rows])
            logp = rl.segment_take(rl.segment_log_softmax(scores, batch.target_offsets), batch.target_offsets, chosen)
            ratio = (logp - out.extras["logp"].flatten()[rows]).exp()
            gain = torch.minimum(ratio * advantage[rows], ratio.clamp(0.8, 1.2) * advantage[rows])
            entropy = rl.segment_entropy(scores, batch.target_offsets)
            loss = 0.5 * (value - target[rows]).square().mean() - gain.mean() - 0.01 * entropy.mean()
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)  # some runs collapse without it
            optimizer.step()
        steps += STEPS * N * R
        if update % 10 == 0 or update == args.updates:  # the only reads of the device
            counts = stats.table.clone()
            if R > 1:
                dist.all_reduce(counts)
            episodes = counts[:, :, 0].sum(0)
            solved = float(episodes[rl.Outcome.GOAL - 1] / episodes.sum())
            if rank == 0:
                print(f"update {update:4}: walks of up to {longest:2} moves, {solved:.0%} of the episodes solved, "
                      f"{steps / (time.perf_counter() - begin) / 1e3:.0f} thousand steps/s with training")
            if solved > 0.8:
                longest = min(LONGEST, 2 * longest)
            stats.reset()
    env.check_errors()
    walks.check_errors()
    assert not overflow, "a batch did not fit its capacities"
    after = coverage(greedy)
    if rank == 0:
        print(f"solved test problems with 7 to 10 blocks: random policy {before[0]:.0%}, untrained {before[1]:.0%}, "
              f"trained {after:.0%}")
    if R > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
