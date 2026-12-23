"""Action costs in the environments: an action whose cost has no value is no successor.

The CUDA cases run only when a GPU is made visible explicitly (conftest.py hides GPUs by default)."""

import functools

import numpy as np
import pytest

import mymyr
from mymyr import rl
from test_rl_episodes import BACKENDS, open_env

pytestmark = pytest.mark.skipif(not hasattr(mymyr, "Domain"), reason="built without the loki front end")

EFFECTS = {"static": "(increase (total-cost) (toll ?a ?b))",
           "conditional": "(when (wet ?b) (increase (total-cost) (toll ?a ?b)))"}


@functools.cache
def toll_table(effect):
    """Two instances of 5 and 8 places with a road between any two, and tolls for the next two places only."""
    domain = mymyr.Domain.from_string(f"""(define (domain tolls)
      (:requirements :strips :typing :conditional-effects :action-costs) (:types place)
      (:predicates (at ?p - place) (road ?a ?b - place) (wet ?p - place))
      (:functions (toll ?a ?b - place) - number (total-cost) - number)
      (:action go :parameters (?a ?b - place) :precondition (and (at ?a) (road ?a ?b))
        :effect (and (at ?b) (not (at ?a)) {EFFECTS[effect]})))""")

    def task(n):
        roads = " ".join(f"(road l{a} l{b}) (wet l{b})" for a in range(n) for b in range(n) if a != b)
        tolls = " ".join(f"(= (toll l{a} l{(a + d) % n}) {a * d % 4})" for a in range(n) for d in (1, 2))
        return mymyr.Task(domain.instantiate_string(
            f"(define (problem p) (:domain tolls) (:objects {' '.join(f'l{i}' for i in range(n + 1))} - place)"
            f" (:init (at l0) (= (total-cost) 0) {roads} {tolls}) (:goal (at l{n}))"
            " (:metric minimize (total-cost)))"), atoms="dense")

    return rl.TaskTable([task(5), task(8)])


@pytest.mark.parametrize("effect", list(EFFECTS))
@pytest.mark.parametrize("backend", BACKENDS)
def test_an_action_without_a_cost_is_no_successor(backend, effect):
    table = toll_table(effect)
    if backend == "label-cuda" and effect == "conditional":
        pytest.skip("label mode on a device takes no conditional effects")
    env = open_env(backend, table, 16, max_steps=9)
    if backend.startswith("torch-cuda-auto"):
        assert env.env.core.fast == (effect == "static")
    now = env.reset()
    assert (now["count"] == 2).all()
    rng = np.random.default_rng(2)
    for t in range(30):
        action = rng.integers(0, 3, 16)
        now = env.step(action)
        assert (now["count"] == 2).all(), t
        np.testing.assert_array_equal(now["invalid"], action == 2)
