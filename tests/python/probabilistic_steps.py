"""What a step of a probabilistic task does, computed from the task alone, for the tests of the environments: the draws
by Philox written out here, the outcomes' thresholds from exact fractions and the successors by the determinization
(whose states test_probabilistic.py compares with the PDDL)."""

import functools
import math

import pytest

from conftest import ROOT

mymyr = pytest.importorskip("mymyr")
if not hasattr(mymyr, "Domain"):
    pytest.skip("built without the PDDL front end", allow_module_level=True)

DATA = ROOT / "tests/data/probabilistic"
NAMES = ["tires", "arms", "courier", "relay"]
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
