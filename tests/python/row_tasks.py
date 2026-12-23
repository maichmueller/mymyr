"""Tasks and rows of the tests of row functions (goals, goal counts, instance arrays): a small domain whose goals mix
fluent and derived literals, numeric constraints, atoms that no reachable state has and statically false parts, with the
goal count of every goal by definition."""

import functools
from typing import NamedTuple

import numpy as np
import pytest

# Things are switched on and off; switching on raises a level. (never ?x) is a fluent that no reachable state has,
# (fixed ?x) is static, (limit ?x) a static function, and (ready ?x) and (dead ?x) are derived.
DOMAIN = """(define (domain parts)
 (:requirements :strips :typing :negative-preconditions :derived-predicates :numeric-fluents)
 (:types thing)
 (:predicates (on ?x - thing) (fixed ?x - thing) (never ?x - thing) (ready ?x - thing) (dead ?x - thing))
 (:functions (level ?x - thing) (limit ?x - thing))
 (:derived (ready ?x - thing) (and (on ?x) (fixed ?x)))
 (:derived (dead ?x - thing) (never ?x))
 (:action switch-on :parameters (?x - thing) :precondition (not (on ?x)) :effect (and (on ?x) (increase (level ?x) 1)))
 (:action switch-off :parameters (?x - thing) :precondition (on ?x) :effect (not (on ?x)))
 (:action spread :parameters (?x ?y - thing) :precondition (never ?x) :effect (never ?y)))"""


class Goal(NamedTuple):
    text: str
    count: object  # (on, level) -> the number of open parts; on and level are dicts by object name
    undecided: str = ""  # why masks do not decide it


GOALS = {
    "literals": Goal("(and (on a) (on b) (not (on c)) (on a))",
                     lambda on, level: (not on["a"]) + (not on["b"]) + on["c"]),
    "static": Goal("(and (fixed a) (> (limit a) (limit b)) (not (never b)) (on b))", lambda on, level: not on["b"]),
    "derived": Goal("(and (ready a) (not (ready c)) (on b))",
                    lambda on, level: (not on["a"]) + on["c"] + (not on["b"]), "derived literals"),
    "numeric": Goal("(and (on a) (>= (level a) 2) (<= (level c) (level b)))",
                    lambda on, level: (not on["a"]) + (level["a"] < 2) + (level["c"] > level["b"]),
                    "numeric constraints"),
    "false": Goal("(and (fixed b) (on a) (not (on c)))", lambda on, level: 1 + (not on["a"]) + on["c"],
                  "a statically false part"),
    "false function": Goal("(and (< (limit a) (limit b)) (on a))", lambda on, level: 1 + (not on["a"]),
                           "a statically false part"),
    "unreachable": Goal("(and (never a) (on b))", lambda on, level: 1 + (not on["b"]),
                        "a positive literal over an atom that no reachable state has"),
}


@functools.cache
def _domain():
    import mymyr

    if not hasattr(mymyr, "Domain"):
        pytest.skip("built without the PDDL front end")
    return mymyr.Domain.from_string(DOMAIN)


def parts_task(name, extra=0, *, atoms="reachable", **options):
    """The task of the goal ``GOALS[name]`` with ``extra`` more things that no goal names (wider rows). It has the slots
    of the reachable atoms alone; "auto" gives such small tasks a slot per atom, (never a) included."""
    import mymyr

    more = " ".join(f"x{i}" for i in range(extra))
    levels = " ".join(f"(= (level x{i}) 0) (= (limit x{i}) 0)" for i in range(extra))
    return mymyr.Task(_domain().instantiate_string(
        f"(define (problem p) (:domain parts) (:objects a b c {more} - thing)"
        " (:init (on c) (fixed a) (fixed c) (= (level a) 0) (= (level b) 0) (= (level c) 0)"
        f" (= (limit a) 2) (= (limit b) 1) (= (limit c) 0) {levels}) (:goal {GOALS[name].text}))"),
        atoms=atoms, **options)


def open_parts(name, state):
    """The goal count of a State of ``parts_task(name)``, by definition."""
    atoms = {str(a) for a in state.atoms()}
    values = dict(zip(state.task.numeric_names, state.numeric_values()))
    return int(GOALS[name].count({x: f"(on {x})" in atoms for x in "abc"}, {x: values[f"(level {x})"] for x in "abc"}))
