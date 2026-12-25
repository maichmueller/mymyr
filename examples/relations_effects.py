"""What the actions of a state change and where they lead: a definition with the effects of the applicable actions, a
search tree below the state, and rows that join both, an action with the edge of the tree that takes it. A policy then
chooses among the actions with the tree in view."""

from pathlib import Path

import numpy as np

import mymyr
from mymyr import encoding, rl

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "tests/data/pddl/gripper"
task = mymyr.Task.from_pddl(DATA / "domain.pddl", DATA / "p02.pddl")

spec = encoding.EncodingSpec()
p, a = spec.each_domain_predicate(static=False), spec.each_normalized_action_family()
tree, actions, now = spec.input.tree(), spec.actions, spec.state.facts(p)
goal, move = spec.entities("goal", spec.goal), spec.entities("move", actions.of(a))
state, step = spec.entities("state", tree.nodes), spec.entities("step", tree.edges)

# an action with its objects, what it adds and deletes, and the goals that it reaches and undoes
does = actions.of(a)
spec.relation(a.name, does, move[does] + does.objects)
then = actions.after.facts(p)
for sign, change in (("[+]", then - now), ("[-]", now - then)):
    spec.relation(sign + p.name, change, move[change] + change.objects)
wanted = spec.goal.facts(p, 1)
gain = wanted.false_in(spec.state).true_in(actions.after)
loss = wanted.true_in(spec.state).false_in(actions.after)
spec.relation("reaches_" + p.name, gain, move[gain] + goal[gain])
spec.relation("undoes_" + p.name, loss, move[loss] + goal[loss])
spec.relation(p.name + "[g]", wanted, goal[wanted] + wanted.objects)

# the tree: an edge between the states of its ends, and the goals that hold in each state
spec.relation("leads", tree.edges, state[tree.src] + step[tree.edges] + state[tree.dst])
met = wanted.true_in(tree.state)
spec.relation("met_" + p.name, met, state[met] + goal[met])

# rows of the caller: the edge that takes an action, both of them by reference
takes = spec.input.rows("takes")
spec.relation("takes", takes, move[takes.ref("action", actions)] + step[takes.ref("edge", tree.edges)])
spec.targets("move", move)
encoder = encoding.FlatRelationEncoder(task, spec=spec)

# the tree of a state, without merged states: the edges of the root are its successors in the order of the actions
table = rl.as_table(task)
root = np.asarray(task.encode([task.initial_state]))
horizon = encoding.horizon(task, root, depth=2, merge=False)
expansion = rl.expand(table, root)
edges = np.flatnonzero(np.asarray(horizon.edge_src) == 0).astype(np.int32)
assert np.array_equal(np.asarray(horizon.edge_schema)[edges], expansion.schema)
assert np.array_equal(np.asarray(horizon.edge_binding)[edges], expansion.binding)
rows = {
    "offsets": np.array([0, len(edges)], np.int32),
    "action": np.arange(len(edges), dtype=np.int32),
    "edge": edges,
}
batch = encoder.encode(inputs={"tree": horizon, "takes": rows}, actions=expansion)

described = encoder.describe(batch, 0)
for name in ("pick", "[+]carry", "takes", "leads"):
    print(name, described.relations.get(name, ())[:3])
assert batch.relation("takes").counts().tolist() == [int(expansion.total)]
assert len(batch.target_entity) == int(expansion.total)

# a state in which a ball is carried to its room: dropping it is the action that reaches a goal
near = task.initial_state
for name in ("pick ball1", "move rooma roomb"):
    near = next(state for action, state in near.successors() if name in str(action))
view = encoding.horizon(task, np.asarray(task.encode([near])), depth=1)
none = np.zeros(0, np.int32)
no_rows = {"offsets": np.zeros(2, np.int32), "action": none, "edge": none}
batch = encoder.encode(inputs={"tree": view, "takes": no_rows}, actions=True)
reaching = batch.relation("reaches_at").decode()[0][:, 0]  # the nodes of the actions
labels = batch.action_rows
for row in encoding.action_rows(batch, entities=reaching):
    print("reaches a goal:", table.schema_names[labels.schema[row]], labels.binding[row])
assert len(reaching) == 1
