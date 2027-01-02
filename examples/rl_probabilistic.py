"""Learn to drive on a road of spare tires, where every drive may flatten one, and compare with the optimal policy.

The task has probabilistic effects (PPDDL): the policy chooses an action and chance chooses its outcome. This NumPy
example learns action values by tabular Q-learning in the environments, evaluates the greedy policy with
`rl.evaluate`, and compares its coverage with the exact optimal probability of reaching the goal, which
`datasets.action_values` computes by policy iteration. The table is over whole states, so it does not generalize; a
learned model takes the observations of an encoder in its place.
"""

from pathlib import Path

import numpy as np

import mymyr
from mymyr import datasets, rl

DATA = Path(__file__).resolve().parents[1] / "tests/data/probabilistic"
ENVS, STEPS, LIMIT, GAMMA, EXPLORE, EPISODES = 64, 600, 30, 0.99, 0.2, 2000


def main():
    task = mymyr.Task.from_pddl(DATA / "tires.pddl", DATA / "tires-p1.pddl")
    pool = rl.CpuEnvPool(task, ENVS, seed=0, max_steps=LIMIT)
    batch = pool.reset()
    values = {}  # state words -> one value per action, in the order of the action indices
    visits = {}
    rng = np.random.default_rng(0)

    def of(state, count):
        return values.setdefault(state.tobytes(), np.zeros(int(count)))

    for _ in range(STEPS):
        states, counts = np.array(batch.states), np.array(batch.count)
        actions = np.array([rng.integers(c) if rng.random() < EXPLORE else
                            rng.choice(np.flatnonzero(of(s, c) == of(s, c).max())) for s, c in
                            zip(states, np.maximum(counts, 1))])
        batch = pool.step(actions=actions)
        for i in np.flatnonzero(counts):
            # the state that chance reached, before the environment started a new episode
            reached, done = batch.final_states[i], batch.terminated[i]
            following = 0.0 if done else GAMMA * values.get(reached.tobytes(), np.zeros(1)).max(initial=0.0)
            key = (states[i].tobytes(), int(actions[i]))
            visits[key] = visits.get(key, 0) + 1
            q = of(states[i], counts[i])
            q[actions[i]] += visits[key] ** -0.6 * (batch.reward[i] + following - q[actions[i]])

    def greedy(pool, obs):
        return np.array([np.argmax(values.get(s.tobytes(), np.zeros(1))) for s in obs.states], np.int64)

    learned = rl.evaluate(task, greedy, episodes=EPISODES, max_steps=LIMIT, seed=1)
    random = rl.evaluate(task, None, episodes=EPISODES, max_steps=LIMIT, seed=1)
    learned.validate()  # every solved run replays with the outcomes that it drew

    space = datasets.state_space(task.determinized(), remove_if_unsolvable=False)
    actions = len(task.applicable_actions(task.initial_state))
    optimal = datasets.action_values(space, gamma=1.0).action[:actions].max()  # state 0 is the initial state
    print(f"probability of reaching the goal with the optimal policy: {optimal:.3f}")
    print(f"learned policy {learned.coverage:.3f}, random policy {random.coverage:.3f} over {EPISODES} runs each")
    assert learned.coverage > random.coverage + 0.2 and learned.coverage > optimal - 0.05


if __name__ == "__main__":
    main()
