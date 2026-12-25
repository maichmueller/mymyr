"""A search tree as rows: nodes with states and edges with actions, whose tuples name the nodes of both ends of an edge.

The same definition takes a tree of `encoding.horizon` or arrays of the caller, here those of a small beam."""

from pathlib import Path

import numpy as np

import mymyr
from mymyr import encoding, rl

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "tests/data/pddl/gripper"
task = mymyr.Task.from_pddl(DATA / "domain.pddl", DATA / "p02.pddl")

spec = encoding.EncodingSpec()
tree = spec.input.tree()  # tree.nodes with `state`, tree.edges with `src`, `dst` and `actions`
p, a = spec.each_domain_predicate(static=False), spec.each_normalized_action_family()
state, step = spec.entities("state", tree.nodes), spec.entities("step", tree.edges)
goal = spec.entities("goal", spec.goal)
# an edge: its two states around its own node, which its action and its changes are about
spec.relation("leads", tree.edges, state[tree.src] + step[tree.edges] + state[tree.dst])
does = tree.actions.of(a)
spec.relation(a.name, does, step[does] + does.objects)
before, after = tree.state[tree.src].facts(p), tree.state[tree.dst].facts(p)
for sign, change in (("[+]", after - before), ("[-]", before - after)):
    spec.relation(sign + p.name, change, step[change] + change.objects)
# the facts of the root, and the goals that hold in each state
root = spec.state.facts(p)
spec.relation(p.name, root, state[tree.nodes[0]] + root.objects)
wanted = spec.goal.facts(p, 1)
met = wanted.true_in(tree.state)
spec.relation("goal_" + p.name, wanted, goal[wanted] + wanted.objects)
spec.relation("met_" + p.name, met, state[met] + goal[met])
spec.targets("state", state[tree.nodes[1:]])  # what a model chooses from: every state but the root
encoder = encoding.FlatRelationEncoder(task, spec=spec)

# the horizon of a state
table = rl.as_table(task)
start = np.asarray(task.encode([task.initial_state]))
horizon = encoding.horizon(task, start, depth=2)
batch = encoder.encode(inputs={"tree": horizon})
assert batch.relation("leads").counts().tolist() == [len(horizon.edge_src)]

# a beam of the caller: two states of each level are expanded, and the arrays have no padding
nodes, edges, level = [start[0]], [], [0]
for _ in range(3):
    expansion = rl.expand(table, np.stack([nodes[n] for n in level]))
    children = []
    for k, source in enumerate(level):
        for row in range(expansion.offsets[k], expansion.offsets[k + 1]):
            edges.append((source, len(nodes), expansion.schema[row], expansion.binding[row]))
            children.append(len(nodes))
            nodes.append(np.asarray(expansion.succ[row]))
    level = children[:2]
beam = {
    "nodes": {"offsets": np.array([0, len(nodes)], np.int32), "state": np.stack(nodes)},
    "edges": {
        "offsets": np.array([0, len(edges)], np.int32),
        "src": np.array([e[0] for e in edges], np.int32),
        "dst": np.array([e[1] for e in edges], np.int32),
        "actions": {"schema": np.array([e[2] for e in edges], np.int32), "binding": np.stack([e[3] for e in edges])},
    },
}
batch = encoder.encode(inputs={"tree": beam})
described = encoder.describe(batch, 0)
print("nodes", len(nodes), "edges", len(edges), "targets", len(batch.target_entity))
for name in ("leads", "pick", "[+]carry", "met_at"):
    print(name, described.relations.get(name, ())[:3])
assert len(batch.target_entity) == len(nodes) - 1
