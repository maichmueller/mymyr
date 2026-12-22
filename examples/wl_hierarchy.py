"""What an encoding of one's own shows of the states: the Weisfeiler-Leman hierarchy of a definition over all states of
a blocks task, with the goal distances as labels, before and after the relation that it misses is added."""

from pathlib import Path

import numpy as np

import mymyr
from mymyr import datasets, encoding, rl
from mymyr.encoding import wl

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "tests/data/ipc/blocksworld-ipc/train"
task = mymyr.Task.from_pddl(DATA / "domain.pddl", DATA / "p13.pddl")

# every state of the task with its distance to the goal
space = datasets.state_space(task, remove_if_unsolvable=False).arrays()
distance = np.asarray(space["unit_goal_distances"])
states = np.asarray(space["state_words"]).reshape(len(distance), -1)
goal_words = np.repeat(np.asarray(rl.goal_masks(rl.as_table(task))[0]), len(states), axis=0)


def encode(*more):
    """An encoder and the batch of all states: what lies on what now, in the goal and in both, and the facts of the
    unary predicates `more`."""
    spec = encoding.EncodingSpec()
    goal = spec.input.state_words("goal")
    on, want = spec.state.facts("on", arity=2), goal.facts("on", arity=2)
    for name, each in (("on", on), ("goal_on", want), ("done_on", on & want)):
        spec.relation(name, each=each, slots=each.objects)
    for name in more:
        facts = spec.state.facts(name, arity=1)
        spec.relation(name, each=facts, slots=facts.objects)
    encoder = encoding.FlatRelationEncoder(task, spec=spec)
    return encoder, encoder.encode(states, inputs={goal: goal_words})


encoder, batch = encode()
short = wl.hierarchy(batch, distance)
print(short)

# two states of one class with two distances: the block in the gripper is in no relation
x, y = short.pairs()[0].tolist()
print(f"\nstates {x} and {y} look alike, at the distances {distance[x]} and {distance[y]}:")
for state in (x, y):
    print(" ", {name: tuples for name, tuples in encoder.describe(batch, state).relations.items() if tuples})
assert short.needed is None and (short.same_graph == 1).all()

_, batch = encode("holding")
whole = wl.hierarchy(batch, distance)
print(f"\n{whole}")
# the first step that decides every label: two layers of message passing are enough
assert (whole.needed.k, whole.needed.round) == (1, 2)

# the classes that the added relation splits; it merges none
split, merged = wl.conflicts(short.classes(), whole.classes()), wl.conflicts(whole.classes(), short.classes())
print(f"\n`holding` splits {len(split)} of {short.steps[-1].classes} classes")
assert len(split) == 37 and len(merged) == 0
