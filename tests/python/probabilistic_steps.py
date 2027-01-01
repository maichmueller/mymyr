"""What a step of a probabilistic task does, computed from the task alone, for the tests of the environments: the draws
by Philox written out here, the outcomes' thresholds from exact fractions and the successors by the determinization
(whose states test_probabilistic.py compares with the PDDL)."""

import functools
import math

import numpy as np
import pytest

from conftest import ROOT

mymyr = pytest.importorskip("mymyr")
from mymyr import rl  # noqa: E402

if not hasattr(mymyr, "Domain"):
    pytest.skip("built without the PDDL front end", allow_module_level=True)

DATA = ROOT / "tests/data/probabilistic"
NAMES = ["tires", "arms", "courier", "relay", "pump"]
SUCCESSOR, OUTCOME = 0, 5  # the purposes of the two draws of a step
MASK = 0xFFFFFFFF


def bits64(seed, env, draw, purpose):
    """64 bits of Philox-4x32-10 at the counter (draw, env, purpose) under the key seed."""
    c = [draw & MASK, draw >> 32 & MASK, env & MASK, purpose]
    k0, k1 = seed & MASK, seed >> 32 & MASK
    for _ in range(10):
        a, b = 0xD2511F53 * c[0], 0xCD9E8D57 * c[2]
        c = [(b >> 32) ^ c[1] ^ k0, b & MASK, (a >> 32) ^ c[3] ^ k1, a & MASK]
        k0, k1 = (k0 + 0x9E3779B9) & MASK, (k1 + 0xBB67AE85) & MASK
    return c[0] | c[1] << 32


@functools.cache
def load(name):
    return mymyr.Task.from_pddl(DATA / f"{name}.pddl", DATA / f"{name}-p1.pddl")


def actions_of(task, state):
    """The applicable actions in the order of the successor indices."""
    return task.applicable_actions(state)


def drawn_outcome(task, schema, seed, env, draw):
    """The index of the outcome of action `schema` that draw `draw` of environment `env` takes."""
    x = bits64(seed, env, draw, OUTCOME)
    mass, k = 0, 0
    outcomes = task.outcomes(schema)
    for outcome in outcomes[:-1]:
        mass += outcome.probability
        if math.floor(mass * 2**64) > x:
            break
        k += 1
    return k


def successor(task, state, action, outcome):
    """The state that outcome `outcome` of the applicable `action` leads to, and that outcome's action in the
    determinization."""
    det = task.determinized()
    schema = task.outcomes(action.schema)[outcome].schema
    seen = task.translate(state, det)
    chosen = next(a for a in det.applicable_actions(seen) if a.schema == schema and a.binding == action.binding)
    return det.translate(det.apply(seen, chosen), task), chosen


# The cases that the CpuEnvPool (against the task) and the torch and JAX environments (against the pool) step alike:
# successor indices, out of range ones among them; labels, inapplicable ones among them; goals of the environments' own;
# no autoreset; witness pruning.
CASES = ["given", "label", "goals", "no_autoreset", "witness"]
ENVS, SEED, LIMIT, STEPS = 8, 3, 6, 24
# (pump's goal is numeric, which goal masks cannot express)
CASE_RUNS = [(name, case) for name in ("arms", "courier", "pump") for case in CASES if (name, case) != ("pump", "goals")]


def options_of(case):
    """The keywords of the environments of a case, the same for CpuEnvPool, BatchedEnv and the JAX Env."""
    extra = {"label": {"actions": "label"}, "goals": {"goals": True}, "no_autoreset": {"autoreset": False},
             "witness": {"witness_pruning": True}}.get(case, {})
    return {"max_steps": LIMIT, "costs": True, **extra}


def goal_masks(table):
    """A goal per environment: one atom that the instance's start does not hold and a random walk reaches."""
    pool = rl.CpuEnvPool(table, ENVS, seed=1, max_steps=20)
    words = table.words
    start = np.array(pool.reset().states)[0, :words]
    seen = np.zeros(words, np.uint64)
    for _ in range(40):
        seen |= np.bitwise_or.reduce(np.array(pool.step().final_states)[:, :words], axis=0)
    slots = [64 * w + b for w in range(words) for b in range(64) if (int(seen[w]) & ~int(start[w])) >> b & 1]
    positive = np.zeros((ENVS, words), np.uint64)
    for env in range(ENVS):
        slot = slots[env % len(slots)]
        positive[env, slot // 64] = np.uint64(1) << np.uint64(slot % 64)
    return positive, np.zeros_like(positive)


def given_actions(case, task, states, count, random):
    """The actions of a case's step in the states [ENVS, row words]: None (the random policy), indices or labels."""
    if case == "given":
        return np.array([random.integers(-1, c + 2) for c in count], np.int64)
    if case != "label":
        return None
    decoded = task.decode(np.asarray(states))
    schema = np.full(ENVS, -1, np.int32)
    binding = np.full((ENVS, max(1, task_label_width(task))), -1, np.int32)
    for env, state in enumerate(decoded):
        own = actions_of(task, state)
        if not own:
            continue
        action = own[random.integers(len(own))]
        schema[env] = action.schema
        binding[env, : len(action.binding)] = action.binding
        if random.random() < 0.15:  # a label of no action: an outcome's schema, or none of the table's
            schema[env] = random.choice([task.num_schemas, -3, 10**6])
    return schema, binding


def task_label_width(task):
    return rl.CpuEnvPool(rl.TaskTable([task]), 1).label_width


@functools.cache
def trajectory(name, case):
    """(goal masks of the reset or None, [(states before, draw counters, actions, the pool's batch, the goal masks the
    step was taken under or None)]) of a CpuEnvPool. An autoreset gives a row its instance's goal again."""
    task = load(name)
    table = rl.TaskTable([task])
    goals = goal_masks(table) if case == "goals" else None
    pool = rl.CpuEnvPool(table, ENVS, seed=SEED, **options_of(case))
    batch = pool.reset(goal_pos=goals[0], goal_neg=goals[1]) if goals else pool.reset()
    random = np.random.default_rng(7)
    steps = []
    for _ in range(STEPS):
        states, draws = np.array(batch.states), pool.state_dict()["draws"].copy()
        actions = given_actions(case, task, states, np.array(batch.count), random)
        under = np.array(batch.goal_pos) if goals else None
        batch = pool.step() if actions is None else pool.step(actions=actions)
        steps.append((states, draws, actions, batch, under))
    return goals, steps
