"""Relations over nodes of several kinds: the facts of a state, the literals of its goal and its applicable actions each
have an entity of their own, a relation joins the node of a goal literal with that of the fact that satisfies it, and
the open goals and the actions are what a policy can choose from."""

from pathlib import Path

import numpy as np

import mymyr
from mymyr import encoding

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "tests/data/pddl/blocks"
task = mymyr.Task.from_pddl(DATA / "domain.pddl", DATA / "probBLOCKS-8-0.pddl")

spec = encoding.EncodingSpec()
predicates, actions = spec.each_domain_predicate(static=False), spec.each_normalized_action_family()
satisfied, open_ = spec.goal.split(spec.state)

# the node sets: one entity per item, the goal literals with one of two roles
fact = spec.entities("fact", spec.state.facts(predicates))
goal = spec.entities("goal", {"satisfied": satisfied, "open": open_})
move = spec.entities("move", spec.actions.of(actions))

# a fact, a goal literal and an action with their objects: at(fact, x, y), [+]at(goal, x, y), stack!(move, x, y)
now, applicable = spec.state.facts(predicates), spec.actions.of(actions)
spec.relation(predicates.name, now, fact[now] + now.objects)
spec.relation(actions.name + "!", applicable, move[applicable] + applicable.objects)
wanted = spec.goal.facts(predicates, 1)
spec.relation("[+]" + predicates.name, wanted, goal[wanted] + wanted.objects)

# two nodes in one relation: the fact that satisfies a goal literal, and the literal
reached = wanted & now
spec.relation("reaches_" + predicates.name, reached, fact[reached] + goal[reached])

# what changed: the facts that the previous state did not have, by their nodes
new = now - spec.previous.facts(predicates)
spec.relation("new_" + predicates.name, new, fact[new])

spec.targets("open", goal[open_])
spec.targets("move", move)

encoder = encoding.FlatRelationEncoder(task, spec=spec)
first = task.initial_state
states = [first, first.successors()[0][1]]
words = np.asarray(task.encode(states))  # uint64 [2, W]
batch = encoder.encode(words, previous=words[[0, 0]], actions=True)
print(encoder.describe(batch, 0))

assert batch.relation("new_on").counts().tolist() == [0, 0]
assert batch.relation("new_holding").counts().tolist() == [0, 1]  # the first action picks a block up
goals, moves = batch.nodes("goal"), batch.nodes("move")
assert np.diff(goals.offsets).tolist() == [7, 7]
assert np.diff(moves.offsets).tolist() == [len(state.successors()) for state in states]

# the first target of each graph is an open goal, the last one an action: what they stand for
last = np.diff(batch.target_offsets) - 1
keys = encoding.goal_of_target(batch, np.zeros(2, np.int64))
print("open goals:", encoding.literal_text(encoder, keys))
chosen = encoding.action_of_target(batch, last)
for state, index in zip(states, chosen, strict=True):
    print("action:", state.successors()[index][0])

# the definition is a record: json writes it, and it binds to any domain
record = spec.to_dict()
assert encoding.EncodingSpec.from_dict(record).fingerprint == spec.fingerprint
gripper = mymyr.Task.from_text(ROOT / "tests/data/tasks/gripper__prob05.txt")
print(encoding.FlatRelationEncoder(gripper, spec=encoding.EncodingSpec.from_dict(record)).relation_names)
