"""Numeric tasks with conditional effects and action costs, whose instances differ in their number of objects and so in
their number of numeric values: the levels, whose goals are atoms, and the gauges, whose goals are numeric and whose
walks can end without an applicable action."""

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


GAUGES = (
    "(define (domain gauges) (:requirements :strips :numeric-fluents :conditional-effects :action-costs)"
    " (:predicates (high ?o)) (:functions (x ?o) (total-cost))"
    " (:action turn :parameters (?o) :precondition (< (x ?o) 3)"
    " :effect (and (increase (x ?o) 1) (increase (total-cost) (+ (x ?o) 0.25))"
    " (when (>= (x ?o) 1) (high ?o))))"
    " (:action jump :parameters (?o) :precondition (and (high ?o) (< (x ?o) 2))"
    " :effect (and (increase (x ?o) 2) (increase (total-cost) 1))))"
)


def gauge(values):
    """The instance of one gauge per entry of ``values``, at those values: the goal wants the first at 2 and the second
    at 1 at least, and no action applies once all are at 3 or more."""
    if not hasattr(mymyr, "Domain"):
        pytest.skip("built without the PDDL front end")
    names = [f"o{i}" for i in range(len(values))]
    problem = (
        f"(define (problem p) (:domain gauges) (:objects {' '.join(names)})"
        f" (:init (= (total-cost) 0) {' '.join(f'(= (x {o}) {v})' for o, v in zip(names, values))})"
        f" (:goal (and (= (x o0) 2) (>= (x o1) 1))) (:metric minimize (total-cost)))"
    )
    return mymyr.Task(mymyr.Domain.from_string(GAUGES).instantiate_string(problem))


@functools.cache
def gauges():
    """One instance starts without an applicable action, one a step from its goal, one a step or two from a state
    without an applicable action and no way to its goal, the others further from both."""
    return rl.TaskTable([gauge(values) for values in ((3, 3), (1, 1), (3, 1), (0, 0), (0, 0, 0))])
