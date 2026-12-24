"""What each step did to the goal: observations that split the goal literals into the newly satisfied, the newly
unsatisfied and the ones that are still satisfied or not, with a node and a target for each of the first two. The
environments keep the previous states that this needs, across resets and autoresets."""

from pathlib import Path

import numpy as np

from mymyr import encoding, rl

DATA = Path(__file__).resolve().parents[1] / "tests/data/pddl/blocks"
N, STEPS = 32, 60
table = rl.TaskTable.from_pddl(DATA / "domain.pddl", [DATA / "smedium.pddl", DATA / "probBLOCKS-8-0.pddl"])
encoder = encoding.FlatRelationEncoder(
    table, goal_derivations=("added_satisfied", "added_unsatisfied", "kept_satisfied", "kept_unsatisfied"),
    targets=("goal_added_satisfied", "goal_added_unsatisfied"), include_actions=False)
assert encoder.reads_previous

pool = rl.CpuEnvPool(table, N, seed=0, max_steps=20)
inputs = rl.HostInputs(None, encoders=[encoder], num_envs=N, words=table.words, label_width=pool.label_width,
                       autoreset=True)
batch = pool.reset()
inputs.reset(batch)
reached = np.zeros(2, np.int64)
for _ in range(STEPS):
    batch = pool.step()  # a random action in every environment
    final = inputs.step(batch)  # the inputs of the reached states, before the autoreset
    # after an autoreset the previous state is the state itself, so nothing is new
    states, previous = np.asarray(batch.states), inputs.arrays()["previous"]
    done = np.asarray(batch.terminated) | np.asarray(batch.truncated)
    assert (previous[done] == states[done]).all()
    observed = encoder.encode(np.asarray(batch.final_states), np.asarray(batch.final_task_ids),
                              **rl.encode_inputs(encoder, final))
    masks = [encoding.target_mask(observed, name) for name in ("goal_added_satisfied", "goal_added_unsatisfied")]
    reached += [int(mask.sum()) for mask in masks]
print(f"{N * STEPS} random steps satisfied {reached[0]} goal literals and undid {reached[1]}")
assert reached.min() > 0

# torch's BatchedEnv(observation=encoder), JAX's Env(observation=encoder) and the graph observations of the Gymnasium
# environments encode with the previous states by themselves and hold them as inputs["previous"]
