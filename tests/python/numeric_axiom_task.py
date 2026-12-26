"""A numeric task with a derived atom whose axiom reads no numeric value (the device evaluates it), over three
instances, one without a slot of ``g``."""

import functools

import pytest

import mymyr
from mymyr import rl

DOMAIN = (
    "(define (domain mixax) (:requirements :strips :typing :numeric-fluents :derived-predicates :existential-preconditions) (:types a b)"
    " (:predicates (p ?x - a) (q) (r ?x - a)) (:functions (f ?x - a) (g ?y - b) (h))"
    " (:derived (r ?x - a) (and (p ?x) (q)))"
    " (:action inc-f :parameters (?x - a) :precondition (p ?x) :effect (and (q) (increase (f ?x) 1)))"
    " (:action inc-g :parameters (?y - b) :precondition (exists (?x - a) (r ?x)) :effect (and (not (q)) (increase (g ?y) 2)))"
    " (:action inc-h :parameters () :precondition (q) :effect (and (not (q)) (increase (h) 0.5))))"
)
PROBLEMS = (
    "(define (problem both) (:domain mixax) (:objects a2 a1 - a b1 b2 - b)"
    " (:init (p a1) (p a2) (= (f a1) 1) (= (f a2) 3) (= (g b1) 0) (= (g b2) 7) (= (h) 0)) (:goal (and (q))))",
    "(define (problem without-g) (:domain mixax) (:objects a1 - a)"
    " (:init (p a1) (= (f a1) 0) (= (h) 1)) (:goal (and (q))))",
)


@functools.cache
def table():
    if not hasattr(mymyr, "Domain"):
        pytest.skip("built without the PDDL front end")
    domain = mymyr.Domain.from_string(DOMAIN)
    return rl.TaskTable([mymyr.Task(domain.instantiate_string(p)) for p in PROBLEMS])


def rows(steps=4):
    """Rows [N, W + NN] of walks of both instances, interleaved, and their instance ids."""
    import numpy as np
    from conftest import walk

    t = table()
    walks = [walk(task, steps=steps, walks=2, seed=i) for i, task in enumerate(t.tasks)]
    states, ids = [], []
    for k in range(max(len(w) for w in walks)):
        for i, w in enumerate(walks):
            if k < len(w):
                states.append(w[k])
                ids.append(i)
    out = np.zeros((len(states), t.words + t.numeric_words), np.uint64)
    for i, state in enumerate(states):
        out[i, : state.num_words] = state.words
        out[i, t.words : t.words + len(state.numeric_words)] = state.numeric_words
    return out, np.asarray(ids, np.int32)
