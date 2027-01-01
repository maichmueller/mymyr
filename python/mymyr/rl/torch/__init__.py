"""PyTorch environments and ops over mymyr task tables and suites.

Three layers, all on the CPU or a CUDA device with the same results bit for bit, over a ``mymyr.rl.TaskTable`` (many
instances of one domain; each env has its instance, ``task_ids``), a ``mymyr.rl.TaskSuite`` (instances of several
domains; global task ids, so one batch mixes domains and an autoreset may change an env's domain) or a Task (its table
of one):

- :class:`PlanningEnv`: a TorchRL ``EnvBase`` of N environments (needs ``torchrl`` and ``tensordict``)::

      env = mymyr.rl.torch.PlanningEnv(table, 4096, task_ids=ids, device="cuda", max_steps=200, goal_reward=1.0,
                                       max_actions=64)
      td = env.rollout(100, break_when_any_done=False)   # state, task_id, count, action_mask, action, reward, ...

- :class:`BatchedEnv`: the same environments without TorchRL: state tensors on the device plus ``reset(mask,
  task_ids=...)``, ``step(action, next_task_ids=...)`` (``action=None``: the random policy of the counter-based RNG)
  and ``refresh()``. The device step makes no host round trip. ``snapshot()`` copies the state of the environments and
  ``restore(snapshot, index=..., mask=...)`` continues them from any of its rows (:class:`EnvSnapshot`);
  ``state_dict()`` and ``load_state_dict()`` save them, for any device. ``step_path(schema, binding, index, length)``
  plays a path of actions per environment, the ones a lookahead chose, and sums up its steps (:class:`PathStep`).

- :class:`BatchSearch`: the searches of :class:`mymyr.rl.BatchSearch` (beam search, GBFS and weighted A*, many at
  once, with one call of a model per step) with torch tensors. On a CUDA device a step waits for nothing, and
  ``BatchSearch.capture(fn, steps)`` runs steps as one CUDA graph (:class:`CapturedBatchSearch`); its ops are
  ``batch_search_advance / batch_search_supply / batch_search_paths`` (:mod:`mymyr.rl.torch._search_ops`).

- :class:`IwLookahead`: the lookaheads of :class:`mymyr.rl.IwLookahead` (the IW(1) trees of many states at once) with
  torch tensors. On a CUDA device a call waits for nothing and, with ``steps=``, captures into CUDA graphs
  (``IwLookahead.capture``, :class:`CapturedIwLookahead`); its starts are ``batch_search_start``.

- :class:`TreeSearch`: the tree searches of :class:`mymyr.rl.TreeSearch` (Gumbel MuZero from many states at once)
  with torch tensors. On a CUDA device a step and the result wait for nothing, and ``TreeSearch.capture(fn)`` runs the
  steps as one CUDA graph (:class:`CapturedTreeSearch`); its ops are ``tree_search_supply / tree_search_result``
  beside the ones of :class:`BatchSearch`.

- :func:`evaluate`: a policy on every instance of a table or suite, each pair (instance, episode) once, in the
  environments of a BatchedEnv (:func:`mymyr.rl.evaluate`).

- torch custom ops (``torch.library``; :mod:`mymyr.rl.torch._ops`): ``reset / refresh / step / restore /
  random_actions`` on an environment handle, and ``expand`` (padded [N, K]) / ``expand_flat`` (CSR;
  ``capacity=None``: the row count is an unbacked symbolic size under ``torch.compile``; ``derived=True``
  includes the derived words of the successors) on a table or suite handle
  (:func:`register`); ``literal_slots`` / ``literal_masks`` / ``literal_keys`` resolve CUDA literals on an encoder
  handle, ``goal_masks_of`` makes the goals that literal keys name, and
  ``encode_flat_v2`` encodes rows through an encoder's call signature (CPU and CUDA tensors);
  ``applicable_schemas`` / ``applicable_objects`` / ``is_applicable`` (:mod:`mymyr.rl.torch._masks`) are the action
  masks of mymyr.rl on a table handle, with a status scalar in place of errors on a device;
  ``is_goal`` / ``num_unsatisfied_goals`` / ``row_status`` / ``numeric_values`` / ``instance_rows``
  (:mod:`mymyr.rl.torch._rows`) are its functions of rows, ``outcomes`` (:mod:`mymyr.rl.torch._outcomes`) the actions
  and probabilities of the rows of an expansion of a determinized task (:func:`mymyr.rl.outcomes`), and ``action_costs`` there the costs of actions
  (:func:`mymyr.rl.action_costs`).
  These Python entry points call their implementations directly in eager mode, keeping torch's compiler modules
  unloaded. Compilation and fake or meta tensors use the registered ``torch.ops.mymyr`` ops.
  All have fake implementations: they trace under ``torch.compile`` without graph breaks
  (``fullgraph=True`` works for loops of ``step``; the TorchRL env's own Python and TensorDict code is not meant to be
  compiled).

CUDA graphs: on a device's fast path the ops synchronize nothing and allocate nothing, so steps capture into CUDA
graphs and replay byte for byte like the eager calls: :class:`CapturedRollout` (``BatchedEnv.capture(K, policy)``: K
steps and the policy ``policy(env, obs)`` in one graph, one launch per replay, with the :class:`Rollout` that
``BatchedEnv.rollout(K, policy)`` gives on every device), ``torch.cuda.graph`` around BatchedEnv calls, or
``torch.compile(mode="reduce-overhead")`` of a function that steps a BatchedEnv (its tensors are marked static).
PlanningEnv replays a captured graph of its step (the env step and the observation) at every TorchRL step.

Semantics of a step (the same as CpuEnvPool's): the action indexes the current state's
successors in canonical order; the environment moves there (an index outside [0, count) does not move and is
flagged ``invalid``; a state without successors is stuck: no move, terminated). reward = step_reward (+ goal_reward if
the reached state is a goal, + dead_end_reward if it is a non-goal state without successors); terminated = goal or
dead end (``dead_end="no_successors"``, terminal unless ``dead_end_terminal=False``; ``"none"``: no dead ends);
truncated = not terminated and max_steps is set and the episode reached max_steps steps (of its instance: one limit,
or one per instance). Every step also reports the record of the episode it was taken in, before the autoreset:
``outcome`` (:class:`mymyr.rl.Outcome`, nonzero in the one step that ends the episode), ``final_task_ids``,
``final_steps`` and ``final_return``, and with ``costs=True`` ``cost``, the cost of its action under the task's
objective, and ``final_cost``. :class:`EpisodeStats` sums these records up per instance, on the environments' device.
With autoreset (BatchedEnv's default) a finished environment restarts from the
initial state of a sampled instance (or of ``next_task_ids[i]``) within the step (``final=True`` returns the reached
states); PlanningEnv leaves resets to TorchRL. With ``goals=True`` each
env carries goal masks (``goal_pos`` / ``goal_neg``) and the goal test is the mask test (relabelled or multi-goal
envs).

Random draws (:mod:`mymyr.rl.torch.rng`): Philox-4x32-10 counters (seed, env id, draw counter), so an environment's
trajectory does not depend on the batch, the thread count, the device or the launch configuration. A policy draws from
its scores with ``mymyr.rl.segment_sample``, by the same counters under a purpose of their own and with the
environments' own key ``BatchedEnv.seed``; the other policy helpers of :mod:`mymyr.rl` (``segment_log_softmax``,
``segment_take``, ``segment_entropy``, ``segment_argmax``, ``segment_pad``, ``gae``, ...) take tensors on any device
too, without waiting for it.
Instance sampling has independent reset counters: ``sampler="auto"`` samples uniformly unless constructor task ids
pin the assignment; ``sampler=None`` disables it, ``"uniform"`` always samples, and ``rl.InstanceSampler`` accepts
weights. PlanningEnv reset TensorDicts use ``next_task_id`` for explicit curricula, separate from observation ids.

The fast device path (no host synchronization at all) needs device-complete schemas in every instance and axioms the
device evaluates (bodies of at most 16 parameters without numeric constraints: derived atoms are closed on the device in
every step), and for numeric tables a numeric value in every instance and states of at most 64 words
(``fast_unsupported(table)`` says why not); other tables, and suites of several domains with a numeric domain, take the
general path (a device expansion per step, which synchronizes on the successor count). Over a suite the device groups
each step's rows by domain and runs every domain on its table's path, on a stream of its own (captured graphs included).
Label mode (``actions="label"``) runs on the fast path only, without host synchronization: ``fast_unsupported(table,
actions="label")`` says why a table cannot (axioms, conditional effects of classical tables, schemas of more than 16
parameters).
"""

from mymyr._core._rl_torch import Env, fast_unsupported
from mymyr.rl._paths import PathStep

from . import rng
from ._batched import ActionRows, BatchedEnv, Observation, StepResult, SuiteObservation
from ._episodes import EpisodeStats
from ._evaluate import evaluate
from ._graph import CapturedRollout, Rollout
from ._masks import applicable_objects, applicable_schemas, is_applicable
from ._outcomes import outcomes
from ._ops import (
    encode_flat_v2,
    expand,
    expand_flat,
    goal_masks_of,
    lookup,
    literal_keys,
    literal_masks,
    literal_slots,
    match_first,
    her_relabel_lifted,
    random_actions,
    refresh,
    refresh_sync,
    register,
    reset,
    restore,
    set_instance_weights,
    step,
    step_sync,
    unregister,
)
from ._lookahead import CapturedIwLookahead, IwLookahead, IwTrees
from ._search import BatchSearch, CapturedBatchSearch
from ._tree import CapturedTreeSearch, TreeSearch
from ._search_ops import (
    batch_search_advance,
    batch_search_advance_sync,
    batch_search_paths,
    batch_search_start,
    batch_search_supply,
    tree_search_result,
    tree_search_supply,
)
from ._state import EnvSnapshot
from ._walks import CapturedWalks, RandomWalks

__all__ = [
    "applicable_objects",
    "applicable_schemas",
    "is_applicable",
    "outcomes",
    "goal_masks_of",
    "literal_keys",
    "literal_masks",
    "literal_slots",
    "match_first",
    "her_relabel_lifted",
    "ActionRows",
    "BatchSearch",
    "BatchedEnv",
    "CapturedBatchSearch",
    "CapturedIwLookahead",
    "CapturedTreeSearch",
    "IwLookahead",
    "TreeSearch",
    "IwTrees",
    "batch_search_advance",
    "batch_search_advance_sync",
    "batch_search_paths",
    "batch_search_start",
    "batch_search_supply",
    "tree_search_result",
    "tree_search_supply",
    "CapturedRollout",
    "CapturedWalks",
    "Env",
    "EnvSnapshot",
    "EpisodeStats",
    "Observation",
    "PathStep",
    "PlanningEnv",
    "RandomWalks",
    "Rollout",
    "StepResult",
    "SuiteObservation",
    "encode_flat_v2",
    "evaluate",
    "expand",
    "expand_flat",
    "fast_unsupported",
    "lookup",
    "random_actions",
    "refresh",
    "refresh_sync",
    "register",
    "reset",
    "restore",
    "rng",
    "set_instance_weights",
    "step",
    "step_sync",
    "unregister",
]


def __getattr__(name: str):
    if name == "PlanningEnv":  # imports torchrl on first use
        from ._planning import PlanningEnv

        return PlanningEnv
    raise AttributeError(f"module 'mymyr.rl.torch' has no attribute {name!r}")
