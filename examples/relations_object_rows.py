"""Relations over rows of objects that the caller supplies per state: candidate pairs from a policy or a planner."""

from pathlib import Path

import numpy as np

import mymyr
from mymyr import encoding

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "tests/data/pddl/blocks"
task = mymyr.Task.from_pddl(DATA / "domain.pddl", DATA / "probBLOCKS-8-0.pddl")

spec = encoding.EncodingSpec()
candidates = spec.input.object_rows("candidates", arity=2)
spec.relation("proposed", each=candidates, slots=candidates.objects)
# slots concatenate: each row's objects twice, a relation of arity 4
spec.relation("proposed_twice", each=candidates, slots=(candidates.objects, candidates.objects))
encoder = encoding.FlatRelationEncoder(task, spec=spec)

words = np.asarray(task.encode([task.initial_state, task.initial_state]))
# up to K = 3 rows per state: the first count[g] rows of graph g are read, the rest is padding
count = np.array([2, 0], np.int32)
objects = np.array([[[0, 1], [2, 3], [-1, -1]], [[-1, -1], [-1, -1], [-1, -1]]], np.int32)
batch = encoder.encode(words, inputs={candidates: (count, objects)})

proposed = batch.relation("proposed").decode()
print("proposed", [t.tolist() for t in proposed])
assert batch.relation("proposed").counts().tolist() == [2, 0]  # an empty list gives no tuple
twice = batch.relation("proposed_twice").decode()[0]
assert twice.tolist() == [[0, 1, 0, 1], [2, 3, 2, 3]]  # graph 0 starts at entity 0

# capacity bounds: the most a batch of these input shapes can hold, for preallocated or captured calls
bounds = encoder.capacity_bounds(task, 2, input_shapes={"candidates": 3})
print("bounds", bounds)
