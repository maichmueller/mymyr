"""A temporal sequence: the newest steps of a trace become entities with fields, linked by relations between steps."""

from pathlib import Path

import numpy as np

import mymyr
from mymyr import encoding

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "tests/data/pddl/blocks"
task = mymyr.Task.from_pddl(DATA / "domain.pddl", DATA / "probBLOCKS-8-0.pddl")

spec = encoding.EncodingSpec()
trace = spec.input.sequence("trace", keep_last=3)  # the newest three items of each row's trace are kept
step = spec.entities("step", each=trace, ref=trace.source_index,
                     fields={"dt": trace.field("dt"), "act": trace.field("act")})
spec.relation("step_item", each=trace, slots=step[trace.item])
pair = trace.pairs(0, 1)  # each step and the next one; pairs(0, 2) would skip one
spec.relation("next_step", each=pair, slots=(step[pair.left], step[pair.right]))
encoder = encoding.FlatRelationEncoder(task, spec=spec)

words = np.asarray(task.encode([task.initial_state]))
# a ring of four slots per row: the oldest item at slot head[g], logical item p at (head[g] + p) mod 4
count, head = np.array([4], np.int32), np.array([2], np.int32)
dt = np.array([[30, 40, 10, 20]], np.int32)  # logical order 10, 20, 30, 40
act = np.array([[3, 4, 1, 2]], np.int32)
batch = encoder.encode(words, inputs={trace: encoding.SequenceRing(count, head, dt=dt, act=act)})

steps = batch.collection("step").decode()[0]  # the kept items, oldest first
print("steps", {k: v.tolist() for k, v in steps.items()})
assert steps["dt"].tolist() == [20, 30, 40]
assert batch.relation("next_step").counts().tolist() == [2]

# the same definition as a record: it round-trips through JSON and pickles, and its fingerprint names it
record = spec.to_dict()
assert encoding.EncodingSpec.from_dict(record).fingerprint == spec.fingerprint
