"""JAX planning environments over mymyr tasks. Needs JAX (jaxlib's XLA FFI headers at build time).

- :class:`Env`: N environments over a :class:`~mymyr.rl.TaskTable`, a :class:`~mymyr.rl.TaskSuite` (several domains,
  global task ids) or a Task (its table of one) as pure functions over a pytree state (:class:`EnvState`): ``reset(key, task_ids)`` (or ``reset(key, N)``: N sampled instances),
  ``step(key, state, action, next_task_ids=None)`` with SAME_STEP autoreset (into ``next_task_ids`` where given) and
  ``info["final_states"]`` and the ended episode's record (``info["outcome"]``, a :class:`mymyr.rl.Outcome`,
  ``final_task_ids``, ``final_steps``, ``final_return``, with ``costs=True`` ``final_cost``), ``reset_where``, ``refresh``, ``expand`` (padded) and
  ``expand_flat``. They are XLA FFI calls (CPU: ``rl::HostEnv``, CUDA: ``cuda::DeviceEnv`` on
  XLA's stream), so they run inside ``jax.jit``, ``jax.vmap`` and ``lax.scan``; JAX keys seed the counter-based RNG
  (:func:`key_seed`), and a jitted rollout equals the native environments for the same seeds::

      env = mymyr.rl.jax.Env(table, max_steps=100, goal_reward=1.0)      # rl.TaskTable([t0, t1, ...])
      state, obs = env.reset(key, task_ids)                                # int32 [16384]: each env's instance

      def body(state, _):
          state, obs, reward, terminated, truncated, info = env.step(key, state)   # the random policy
          return state, reward

      state, rewards = jax.lax.scan(body, state, None, length=200)

  ``rollout(key, state, steps, policy)`` is that scan with a policy, its outputs stacked in a :class:`Rollout`.
  ``step_path(state, schema, binding, index, length)`` plays a path of actions per environment, the ones a lookahead
  chose, and sums up its steps (:class:`PathStep`).
  ``restore(state, source, index=...)`` continues environments from rows of another state (branches of one state,
  environments that go back), ``state_dict`` and ``load_state_dict`` save a state and load it on another device.
  ``Env(starts=B)`` begins episodes from the entries of a bank of B start states with goals, a pytree
  (:class:`StartBank`) that ``make_starts`` fills from a :class:`mymyr.rl.Starts` and that the calls take as
  ``starts=``.
- :class:`RandomWalks`: generated problems for such a bank by random walks (:class:`mymyr.rl.RandomWalks`), under
  ``jit`` and ``scan``.
- :class:`BatchSearch`: B beam, greedy best-first or A* searches with a learned function for their values, as functions
  over a pytree of the searches (:class:`SearchState`): ``init``, ``step``, ``run``, ``result``
  (:class:`mymyr.rl.BatchSearch`).
- :class:`TreeSearch`: B Monte Carlo tree searches (Gumbel MuZero) with a function for their policy and values,
  over the same kind of state (:class:`mymyr.rl.TreeSearch`).
- :class:`IwLookahead`: the IW(1) trees of many states at once (:class:`mymyr.rl.IwLookahead`), a function of JAX
  arrays; its :class:`IwTrees` are a pytree with ``paths`` and ``tree()``, the input of a horizon encoder.
- :func:`evaluate`: a policy on every instance of a table or suite, each pair (instance, episode) once
  (:func:`mymyr.rl.evaluate`); :class:`Evaluator` is built once and evaluates a policy with the parameters of each call,
  as during training.
- :class:`EpisodeStats`: the sums of the finished episodes per instance, a pytree that ``info`` updates in the carry
  of a ``scan``.
- mctx (:func:`mctx_recurrent_fn`, :func:`mctx_root`): batched MCTS over successor slots (action = successor index
  in canonical order, invalid slots masked) with a user value function.
- flashbax (:func:`transition_item`, :func:`transition_spec`): the pytree of one transition (state words, labels,
  rewards, masks) that flashbax buffers store from the environment's outputs without conversion. mymyr ships no
  replay buffer.
- :mod:`mymyr.rl.jax.rng`: the counter-based Philox in jnp; :func:`novelty_update` (width-1 novelty rewards) and
  :func:`prefix_masks` (factored action masks from the binding table) as jitted jnp functions equal to the native
  ``mymyr.rl`` versions.
- The functions of rows of :mod:`mymyr.rl` (``is_goal``, ``num_unsatisfied_goals``, ``row_status``, ``initial_states``,
  ``numeric_values``, ...) take JAX arrays, under ``jit``, ``vmap`` and ``scan`` too.
- :func:`applicable_schemas`, :func:`applicable_objects`, :func:`is_applicable`: the action masks of :mod:`mymyr.rl`
  without an expansion, as ``(mask, status)``, under ``jit``, ``vmap`` and ``scan``: what a policy of an environment
  with ``actions="label"`` chooses its labels with.
- :func:`match_first`, :func:`her_relabel_lifted`: lifted matching and lifted hindsight relabelling with the templates
  of :func:`mymyr.rl.lifted_goal_templates`, under ``jit``, ``vmap`` and ``scan``; :mod:`mymyr.rl` calls them for JAX
  arrays.
- :func:`mymyr.rl.outcomes` and :func:`mymyr.rl.outcome_mean` take JAX arrays too: the actions, probabilities and
  expected values of an expansion over a determinized probabilistic task, under ``jit`` and ``scan``.
- The policy helpers of :mod:`mymyr.rl` (``segment_log_softmax``, ``segment_sample``, ``segment_take``,
  ``segment_pad``, ``gae``, ...) take JAX arrays, under ``jit``, ``vmap`` and ``scan`` too; ``segment_sample`` takes an
  environment's key, ``state.env_ids`` and ``state.draws``.

Numeric tasks use the general device environment path.
"""

from .._actions import ActionRows
from .._paths import PathStep
from ._env import Env, EnvState, Observation, SuiteObservation, as_words, key_seed
from ._episodes import EpisodeStats
from ._evaluate import Evaluator, evaluate
from ._expand import FlatExpansion, PaddedExpansion, expand, expand_flat, expand_unsupported
from ._ffi import register, registered
from ._inputs import InputState, RingState
from ._lifted import her_relabel_lifted, match_first
from ._masks import applicable_objects, applicable_schemas, is_applicable
from ._flashbax import transition_example, transition_item, transition_spec
from ._mctx import goal_count_value, mctx_recurrent_fn, mctx_root
from ._ops import HerBatch, her_relabel, novelty_update, prefix_masks, schema_masks, visited_mask
from ._rollout import Rollout
from ._lookahead import IwLookahead, IwTrees
from ._search import BatchSearch, SearchState
from ._starts import StartBank
from ._tree import TreeSearch
from ._walks import RandomWalks
from . import rng

__all__ = [
    "ActionRows",
    "BatchSearch",
    "IwLookahead",
    "TreeSearch",
    "IwTrees",
    "Env",
    "EnvState",
    "EpisodeStats",
    "Evaluator",
    "FlatExpansion",
    "HerBatch",
    "InputState",
    "Observation",
    "PaddedExpansion",
    "PathStep",
    "RandomWalks",
    "RingState",
    "Rollout",
    "SearchState",
    "StartBank",
    "SuiteObservation",
    "applicable_objects",
    "applicable_schemas",
    "as_words",
    "evaluate",
    "expand",
    "expand_flat",
    "expand_unsupported",
    "goal_count_value",
    "her_relabel",
    "her_relabel_lifted",
    "is_applicable",
    "key_seed",
    "match_first",
    "mctx_recurrent_fn",
    "mctx_root",
    "novelty_update",
    "prefix_masks",
    "register",
    "registered",
    "rng",
    "schema_masks",
    "transition_example",
    "transition_item",
    "transition_spec",
    "visited_mask",
]
