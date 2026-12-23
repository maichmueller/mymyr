"""Tasks and rows of the tests of row functions (goals, goal counts, instance arrays): a small domain whose goals mix
fluent and derived literals, numeric constraints, atoms that no reachable state has and statically false parts, with the
goal count of every goal by definition, and a batch of rows over a table of all of them."""

import functools
from typing import NamedTuple

import numpy as np
import pytest

from conftest import walk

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
    values = dict(zip(state.task.numeric_names, map(float, state.numeric_values())))
    return int(GOALS[name].count({x: f"(on {x})" in atoms for x in "abc"}, {x: values[f"(level {x})"] for x in "abc"}))


class Rows(NamedTuple):
    """A batch of rows of the table of every goal: the states, their words and task ids, and the number of open goal
    parts by definition."""
    table: object
    states: list
    words: np.ndarray  # uint64 [N, W + NN]
    ids: np.ndarray
    open: np.ndarray


@functools.cache
def rows_of_every_goal(steps=40):
    """States of walks in every task of GOALS, in a random order. The instances differ in width: the k-th has k more
    things than the first, so most rows are padded."""
    from mymyr import rl

    names = list(GOALS)
    tasks = [parts_task(name, extra=12 * k) for k, name in enumerate(names)]
    states, ids = [], []
    for g, task in enumerate(tasks):
        found = walk(task, steps=steps, seed=g, walks=2)
        states += found
        ids += [g] * len(found)
    order = np.random.default_rng(0).permutation(len(states))
    states, ids = [states[i] for i in order], np.asarray(ids, np.int32)[order]
    table = rl.TaskTable(tasks)
    assert table.words > tasks[0].words  # padded rows
    words = np.zeros((len(states), table.words + table.numeric_words), np.uint64)
    for row, s in zip(words, states):
        row[:len(s.words)] = s.words
        row[table.words:table.words + len(s.numeric_words)] = s.numeric_words
    open_ = np.array([open_parts(names[g], s) for g, s in zip(ids, states)], np.int32)
    return Rows(table, states, words, ids, open_)


class MarkedRows(NamedTuple):
    """The rows of :func:`rows_of_every_goal` with invalid rows between them: ids outside the table and slots that the
    instances do not have."""
    table: object
    words: np.ndarray  # uint64 [N, W + NN]
    ids: np.ndarray  # int64, some past int32
    status: np.ndarray  # uint8
    open: np.ndarray  # -1 for an invalid row


@functools.cache
def marked_rows():
    c = rows_of_every_goal()
    words, ids, status = c.words.copy(), c.ids.astype(np.int64), np.zeros(len(c.ids), np.uint8)
    outside = [-1, len(c.table), -7, 2**32, -(2**32), 2**40 + 1]
    for i in range(0, len(ids), 3):
        ids[i], status[i] = outside[i // 3 % len(outside)], 1
    for i in range(1, len(ids), 5):
        slots = c.table.tasks[c.ids[i]].num_atoms
        if slots % 64:
            words[i, slots // 64] |= np.uint64(1) << np.uint64(slots % 64 + i % (64 - slots % 64))
            status[i] |= 0 if status[i] else 2  # nothing is read of a row without an instance
    assert set(status) == {0, 1, 2}
    return MarkedRows(c.table, words, ids, status, np.where(status == 0, c.open, -1).astype(np.int32))


def random_masks(rng, table, ids, rows, width):
    """Goal masks [rows, width] over the fluent slots of the rows' instances, a few atoms each."""
    slots = [table.tasks[g].num_atoms for g in ids]
    limit = np.array(slots if rows > 1 else [min(slots)])
    bits = rng.random((2, rows, 64 * width)) < (0.02 if rows > 1 else 0.5)  # one row: the few slots of all instances
    bits &= np.arange(64 * width) < limit[:, None]
    return np.packbits(bits, axis=-1, bitorder="little").reshape(2, rows, 8 * width).view(np.uint64)


def open_literals(words, pos, neg):
    """The literals of masks that rows of atom words leave open, by definition; every array [N, W] or [1, W]."""
    width = max(words.shape[1], pos.shape[1])
    words, pos, neg = (np.pad(x, ((0, 0), (0, width - x.shape[1]))) for x in (words, pos, neg))
    return np.bitwise_count((pos & ~words) | (neg & words)).sum(axis=1).astype(np.int32)


@functools.cache
def rows_of_host_axioms():
    """Rows of a table whose second goal is over an axiom with a numeric constraint, which the device's axiom kernels do
    not evaluate: (table, words, ids, the number of open parts by definition)."""
    import mymyr
    from mymyr import rl

    if not hasattr(mymyr, "Domain"):
        pytest.skip("built without the PDDL front end")
    text = DOMAIN.replace("(dead ?x - thing))", "(dead ?x - thing) (many ?x - thing))", 1).replace(
        " (:action switch-on", " (:derived (many ?x - thing) (and (on ?x) (>= (level ?x) 2)))\n (:action switch-on", 1)
    domain = mymyr.Domain.from_string(text)
    goals = ("(on a)", "(and (many a) (on b))")
    tasks = [mymyr.Task(domain.instantiate_string(
        "(define (problem p) (:domain parts) (:objects a b c - thing) (:init (on c) (fixed a) (= (level a) 0)"
        " (= (level b) 0) (= (level c) 0) (= (limit a) 0) (= (limit b) 0) (= (limit c) 0))"
        f" (:goal {goal}))"), atoms="reachable") for goal in goals]
    table, words, ids, open_ = rl.TaskTable(tasks), [], [], []
    for g, task in enumerate(tasks):
        for s in walk(task, steps=60, seed=g, walks=2):
            atoms = {str(a) for a in s.atoms()}
            level = dict(zip(task.numeric_names, map(float, s.numeric_values())))["(level a)"]
            on = {x: f"(on {x})" in atoms for x in "ab"}
            words.append(task.encode([s])[0])
            ids.append(g)
            open_.append((not on["a"]) if g == 0 else (not (on["a"] and level >= 2)) + (not on["b"]))
    return table, np.stack(words).astype(np.uint64), np.array(ids, np.int32), np.array(open_, np.int32)


def in_framework(array, framework):
    """A NumPy array of rows, masks or ids as an array of ``framework`` on the CPU, uint64 words in its encoding."""
    array = np.asarray(array)
    if framework == "torch":
        torch = pytest.importorskip("torch")
        return torch.from_numpy((array.view(np.int64) if array.dtype == np.uint64 else array).copy())
    if framework == "jax":
        jax = pytest.importorskip("jax")
        halves = np.ascontiguousarray(array).view(np.uint32) if array.dtype == np.uint64 else array
        return jax.device_put(halves, jax.devices("cpu")[0])
    return array
