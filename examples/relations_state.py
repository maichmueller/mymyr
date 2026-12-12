"""Relations made from states: the facts of a predicate, and what changed against a previous state given as an input,
for one predicate and for every fluent predicate of the domain at once."""

from pathlib import Path

import numpy as np

import mymyr
from mymyr import encoding

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "tests/data/pddl/blocks"
task = mymyr.Task.from_pddl(DATA / "domain.pddl", DATA / "probBLOCKS-8-0.pddl")

# the definition: the blocks that are clear, the `on` facts added since the previous state and those it kept
spec = encoding.EncodingSpec()
previous = spec.input.state_words("previous")
on, before = spec.state.facts("on", arity=2), previous.facts("on", arity=2)
added, kept = on - before, on & before
spec.relation("added_on", each=added, slots=added.objects)
spec.relation("kept_on", each=kept, slots=kept.objects)
clear = spec.state.facts("clear", arity=1)
spec.relation("clear_now", each=clear, slots=clear.objects)
encoder = encoding.FlatRelationEncoder(task, spec=spec)
print(encoder.explain().relation("added_on"))

# two steps of a walk (one block picked up, then put on another): each row's previous state is the one before it


def on_facts(state):
    return sum(atom.predicate.name == "on" for atom in state.atoms())


first = task.initial_state
second = first.successors()[0][1]
third = max((s for _, s in second.successors()), key=on_facts)
words = np.asarray(task.encode([first, second, third]))  # uint64 [3, W]
batch = encoder.encode(words[1:], inputs={previous: words[:-1]})

for name in ("added_on", "kept_on", "clear_now"):
    tuples = batch.relation(name).decode()  # per graph: [tuples, arity] batch-global entity ids
    print(name, [t.tolist() for t in tuples])
# every `on` fact of a state is either added or kept
counts = batch.relation("added_on").counts() + batch.relation("kept_on").counts()
assert counts.tolist() == [on_facts(second), on_facts(third)]

# every fluent predicate at once: a family declares the relations of all of them, one per predicate of the domain the
# definition binds to (added_clear, added_handempty, ...), each the relation its own declaration would give
changes = encoding.EncodingSpec()
seen = changes.input.state_words("previous")
fluent = changes.each_domain_predicate(static=False, derived=False)
now, then = changes.state.facts(fluent), seen.facts(fluent)
changes.relation("added_" + fluent.name, each=now - then, slots=(now - then).objects)
changes.relation("removed_" + fluent.name, each=then - now, slots=then.objects)
every = encoding.FlatRelationEncoder(task, spec=changes)
print(every.relation_names)
moved = every.encode(words[1:], inputs={seen: words[:-1]})
assert moved.relation("added_on").counts().tolist() == batch.relation("added_on").counts().tolist()
# picking a block up removes handempty, putting it down adds it back
assert moved.relation("removed_handempty").counts().tolist() == [1, 0]
assert moved.relation("added_handempty").counts().tolist() == [0, 1]
