"""A numeric task with conditional effects and action costs, whose instances differ in their number of objects and so in
their number of numeric values."""

import functools

import pytest

import mymyr
from mymyr import rl

DOMAIN = (
    "(define (domain levels) (:requirements :strips :numeric-fluents :conditional-effects :action-costs"
    " :negative-preconditions) (:predicates (done ?o)) (:functions (x ?o) (total-cost))"
    " (:action advance :parameters (?o) :precondition (and (< (x ?o) 2))"
    " :effect (and (increase (x ?o) 1) (increase (total-cost) (* (+ (x ?o) 1) 0.125))"
    " (when (not (done ?o)) (done ?o)))))"
)


def task(objects, **options):
    """The instance over ``objects`` objects (``options``: mymyr.Task's)."""
    if not hasattr(mymyr, "Domain"):
        pytest.skip("built without the PDDL front end")
    names = [f"o{i}" for i in range(objects)]
    problem = (
        f"(define (problem p) (:domain levels) (:objects {' '.join(names)})"
        f" (:init (= (total-cost) 0) {' '.join(f'(= (x {o}) 0)' for o in names)})"
        f" (:goal (and {' '.join(f'(done {o})' for o in names)})) (:metric minimize (total-cost)))"
    )
    return mymyr.Task(mymyr.Domain.from_string(DOMAIN).instantiate_string(problem), **options)


@functools.cache
def table(sizes=(2, 5, 3), storage="auto"):
    return rl.TaskTable([task(n, numeric_storage=storage) for n in sizes])
