"""The functional JAX planning environment."""

from typing import Any, NamedTuple, Optional, Union

import jax
import jax.numpy as jnp
import numpy as np

from mymyr._core import _rl, _rl_jax
from mymyr._waits import host_wait, read_scope
from mymyr.rl._actions import ActionRows
from mymyr.rl._ops import host_array
from mymyr.rl._sampling import _env_range, _instance_sampler, _num_instances

from . import _ffi
from ._expand import FlatExpansion, PaddedExpansion, expand, expand_flat

__all__ = ["Env", "EnvState", "Observation", "SuiteObservation", "key_seed"]


class EnvState(NamedTuple):
    """The state of N environments (a pytree of arrays; row arrays lead with the environment dimension).

    Fields:
        states: the state words as uint32 halves (a u64 row of ``row_words`` words is ``2 * row_words`` uint32, low
            word first).
        task_id: each environment's instance (int32; 0 over a table of one).
        steps: the steps of the current episode.
        draws: the counter-based RNG's draw counters (uint32 [N, 2]: low, high).
        env_id: each environment's RNG stream.
        count: the successors of the current state.
        counts, views: the device fast path's cache of the current state (uint32 [N, C] and [N, 2V]; [N, 0] on the
            CPU and on the general path): opaque, kept current by reset, step and refresh.
        goal_pos, goal_neg: the per-env goal masks (uint32 [N, 2 words] with goals=True, else [N, 0]).
        reset_counts, sampling_seed: the instance sampler's per-environment counters ([N] uint32) and keys
            ([N, 2] uint32).
        at_goal: whether the current state is a goal ([N] bool; by the goal masks with goals=True, else the
            instance's goal). Reset, step and refresh keep it, and a step leaves those environments where they are
            (absorbing).
        visited: uint32 [N, 2H], low/high halves of the per-episode hash table ([N, 0] when disabled).
        visited_count: int32 [N], stored hashes per row; H denotes overflow.
        visited_status: int32 [N], sticky bit 0 once a row's table overflowed ([N, 0] when disabled).
        inputs: the state of the input providers attached with ``obs_inputs`` (an ``InputState``: the current
            states' staged words and step counters, the previous observations' words, the recorders' rings, heads,
            counts and clocks; ``()`` without providers).

    Every array leads with the environment rows, so a state can be split and joined by rows (``x[idx]``,
    ``jnp.concatenate``).

    Writing ``states`` or the goal masks needs :meth:`Env.refresh`."""

    states: Any
    task_id: Any
    steps: Any
    draws: Any
    env_id: Any
    count: Any
    counts: Any
    views: Any
    goal_pos: Any
    goal_neg: Any
    reset_counts: Any
    sampling_seed: Any
    at_goal: Any
    visited: Any
    visited_count: Any
    visited_status: Any
    inputs: Any = ()


class Observation(NamedTuple):
    """What a policy sees: the state words (uint32 [N, 2 row_words]), the successor count [N] (the action mask of
    successor slots is ``arange(K) < count``), the instance [N], the per-env goal masks ([N, 2 words], or [N, 0]
    without goals=True) and whether the state is a goal already (bool [N]: a reset into a solved state, or a goal mask
    that holds; the next step absorbs it). With an ``observation`` encoder, ``encoding`` is the encoding of the rows (a
    ``mymyr.encoding.jax.JaxFlatBatch``); None without one. With ``obs_actions``, ``actions`` holds the expansion rows
    of the encoding's action entities (:class:`ActionRows`) and, with visited tables and an encoder that lists targets,
    ``action_visited`` says for each target whether its successor was visited in the environment's episode (bool
    [targets], aligned with ``encoding.target_entity``; False for a target that is not an action); None otherwise, and
    a tuple by domain over a suite of several domains. ``inputs`` holds the arrays of the input providers
    (``obs_inputs``) the rows are encoded with, ``{input name: arrays}`` (None without providers)."""

    state: Any
    count: Any
    task_id: Any
    goal_pos: Any
    goal_neg: Any
    at_goal: Any
    encoding: Any = None
    actions: Any = None
    action_visited: Any = None
    inputs: Any = None


class SuiteObservation(NamedTuple):
    """The encoding of the N rows of environments over a TaskSuite of several domains: one batch per domain, since
    each domain has a relation catalog of its own (a pytree).

    - ``batches[d]``: the ``JaxFlatBatch`` of domain ``d``'s rows, in row order (graph k is the k-th row of domain d);
      its ``task_ids`` are the domain's instance numbers (``suite.local_ids``). With capacities every batch has an entry
      for each of the N rows in its per-graph arrays, zero past the domain's rows, whose number is its
      ``device_graphs``; an exact batch has the domain's rows only.
    - ``domain``: int32 [N], the domain of each row.
    - ``index``: int32 [N], the graph of each row in its domain's batch: row i is graph ``index[i]`` of
      ``batches[domain[i]]``.
    """

    batches: tuple
    domain: Any
    index: Any

    @property
    def nbytes_by_array(self) -> dict[str, int]:
        """Payload bytes of domain batches and row mappings, including capacity and device counters; never waits.
        Names are ``batches.<domain>.<array>``, ``domain`` and ``index``. Aliases are counted by name."""
        out = {f"batches.{d}.{name}": size for d, batch in enumerate(self.batches)
               for name, size in batch.nbytes_by_array.items()}
        out.update(domain=int(self.domain.nbytes), index=int(self.index.nbytes))
        return out

    @property
    def nbytes(self) -> int:
        """The sum of ``nbytes_by_array``; excludes allocator overhead, inputs, schema and scratch."""
        return sum(self.nbytes_by_array.values())


def key_seed(key: Any) -> Any:
    """The Philox seed of a JAX key as uint32 [..., 2] (low, high): the key's first two data words (high, low), so
    ``jax.random.key(s)`` and ``jax.random.PRNGKey(s)`` give seed s (as ``rl::HostEnv``'s EnvConfig::seed). An int is
    taken as the seed itself."""
    if isinstance(key, (int, np.integer)):
        s = int(key) & 0xFFFFFFFFFFFFFFFF
        return jnp.asarray([s & 0xFFFFFFFF, s >> 32], dtype=jnp.uint32)
    key = jnp.asarray(key) if not isinstance(key, jax.Array) else key
    if jnp.issubdtype(key.dtype, jax.dtypes.prng_key):
        data = jax.random.key_data(key)
    elif key.ndim == 0 and jnp.issubdtype(key.dtype, jnp.integer):
        # an integer seed (a traced int under jit): the seed itself
        lo = key.astype(jnp.uint32)
        # the high word of a narrow seed is its sign, as in the 64 bits of a negative int
        hi = (key >> 32).astype(jnp.uint32) if key.dtype.itemsize == 8 else jnp.where(key < 0, jnp.uint32(0xFFFFFFFF),
                                                                                     jnp.uint32(0))
        return jnp.stack([lo, hi])
    else:
        data = key  # raw key data (uint32 [..., 2])
    if data.ndim == 0 or data.shape[-1] < 2:
        raise TypeError("mymyr: key must be a JAX key, raw key data [..., 2] or an integer seed")
    data = data.astype(jnp.uint32)
    return jnp.stack([data[..., 1], data[..., 0]], axis=-1)


def _jax_device(device: Any, numeric: bool) -> jax.Device:
    if device is None:
        if numeric:
            return jax.devices("cpu")[0]
        return jax.devices()[0]
    if isinstance(device, jax.Device):
        return device
    if isinstance(device, int):
        return jax.devices("gpu")[device]
    if isinstance(device, str):
        kind, _, index = device.partition(":")
        kind = {"cuda": "gpu"}.get(kind, kind)
        return jax.devices(kind)[int(index) if index else 0]
    raise TypeError(f"mymyr: device must be None, a jax.Device, 'cpu', 'cuda[:i]' or a CUDA index, not {device!r}")


def _numeric(table: Any) -> bool:
    numeric_words = getattr(table, "numeric_words", 0)
    return bool(numeric_words)


def _actions(action: Any) -> Any:
    """Successor indices as int32 [N]: integer actions only (TypeError otherwise), and those outside the int32 range
    become -1, which the step flags invalid like any other index outside [0, count)."""
    if not isinstance(action, jax.Array):  # traced actions are jax.Arrays too
        action = np.asarray(action)
    if not jnp.issubdtype(action.dtype, jnp.integer):
        raise TypeError(f"mymyr: actions must be integer successor indices, not {action.dtype}")
    if action.dtype == jnp.int32:
        return jnp.asarray(action)
    if isinstance(action, np.ndarray):
        outside = (action < 0) | (action > np.iinfo(np.int32).max)
        return jnp.asarray(np.where(outside, -1, action.astype(np.int64)).astype(np.int32))
    outside = (action < 0) | (action > jnp.iinfo(jnp.int32).max)
    return jnp.where(outside, jnp.int32(-1), action.astype(jnp.int32))


class Env:
    """N planning environments over a TaskSuite or a TaskTable (or a Task: its table of one) as pure JAX functions
    (gymnax / Jumanji style)::

        env = mymyr.rl.jax.Env(table, max_steps=200, goal_reward=1.0)
        state, obs = env.reset(key, task_ids)                                             # int32 [N] instances
        state, obs, reward, terminated, truncated, info = env.step(key, state)            # the random policy
        state, obs, reward, terminated, truncated, info = env.step(key, state, action)    # int32 [N] successor slots
        state, obs, *_ = env.step(key, state, action, next_task_ids=ids)                  # curriculum at autoreset

    ``reset`` / ``step`` / ``refresh`` / ``reset_where`` / ``expand`` are pure functions of their arguments (the
    environment's native side is configuration only), so they run under ``jax.jit``, ``jax.vmap`` and ``lax.scan``.
    They are XLA FFI calls (mymyr._core._rl_jax): on a CUDA device the step runs ``cuda::DeviceEnv`` on XLA's stream
    (the fast path: no host synchronization), on the CPU ``rl::HostEnv``; both give the same results bit for bit.

    A step follows the host environments' (CpuEnvPool's) semantics: the action indexes the current state's successors in
    canonical order (outside [0, count): no move, ``info["invalid"]``), the reward is step_reward (+ goal_reward
    at a goal, + dead_end_reward at a dead end), terminated = goal or dead end (``dead_end_terminal``), truncated = not
    terminated and the episode reached max_steps. With ``autoreset`` (SAME_STEP) a finished environment restarts within
    the step from the initial state of ``next_task_ids[i]`` where given, else of its next sampled instance, else (with
    ``sampler=None``) of its own instance, and ``info["final_state"]`` holds the state it reached (for bootstrapping
    truncated episodes); ``autoreset=False`` leaves resets to :meth:`reset_where`. ``sampler`` (``"auto"`` and
    ``"uniform"``: uniform, an ``rl.InstanceSampler``: weighted, None: no sampling) draws the instances of resets
    without task ids and of autoresets: the draw of the state's ``sampling_seed``, ``env_id`` and ``reset_counts``
    (``InstanceSampler.sample``, the draws of a torch BatchedEnv and a CpuEnvPool with that seed), inside the native
    step; every reset and autoreset advances the environment's counter.
    With ``goals=True`` each environment carries goal masks (the goal test is then the mask test; reset sets its
    instance's goal unless goals are given).

    Randomness: ``action=None`` is the random policy, a uniform successor from Philox-4x32-10 of (seed, env id, draw
    counter) with seed = :func:`key_seed` (key): an environment's trajectory depends on the key, its
    ``env_id`` and its draw counter only, not on the batch, the device or ``vmap``. Passing the same key to every step
    reproduces ``rl::HostEnv`` / ``cuda::DeviceEnv`` with that seed; per-step keys are fine too.

    ``device``: None (JAX's default device; the CPU for numeric tables), a ``jax.Device``, ``"cpu"``, ``"cuda[:i]"`` or
    a CUDA index; the arrays of a jitted rollout must live there. Numeric tables use the general expansion path on a CUDA device. ``path`` chooses the device path ('auto': the fast path where the table allows it; 'general': the
    device expansion, which synchronizes on the successor count every step). ``labels=False`` skips the binding labels
    and ``final_state=False`` the final states (both are written every step otherwise).

    ``track_visited=H`` enables per-episode visited hashes (H a power of two in [2, 2^20]); True chooses
    the next power of two at least 2 * (max_steps + 1), requiring bounded max_steps. The state carries ``visited``,
    ``visited_count`` and sticky ``visited_status``; ``info["revisited"]`` tests the reached state before insertion
    and autoreset. Reset clears histories and inserts initial states; refresh preserves them. Overflow sets status
    bit 0 and saturates a row's count to H; subsequent lookups can miss visits. Equal 64-bit hashes share an entry,
    including zero and the reserved key 0x9E3779B97F4A7C15. On a CUDA device the tables are kept by the device
    kernels and hold the same words as the CPU's. Status is per row, so vmap batches tracked calls like untracked ones. Successor hashes for
    :func:`mymyr.rl.jax.visited_mask` come from ``expand_flat(..., hashes=True).succ_hash`` (or ``expand``).

    Encoded observations: ``observation`` is a ``mymyr.encoding.FlatRelationEncoder`` of the environments' table (over
    a suite of several domains: one encoder per domain, in the suite's order; an observation is then a
    :class:`SuiteObservation`, one batch per domain and each row's index in its batch). Every
    observation (of reset, reset_where and step) then carries the encoding of its rows (``Observation.encoding``,
    through ``mymyr.encoding.jax.encode``: the device encoder on CUDA, the host encoder on the CPU, with equal arrays),
    and a step with ``final_state=True`` the encoding of the reached states before the autoreset, with the instances
    and goal masks they were reached in (``info["final_obs"]``; the observation's encoding without autoreset). The goal
    relations hold the per-env goal masks with ``goals=True``. ``obs_capacities`` (``dict(entities=, args=)``, plus
    ``targets=`` if it has targets and ``graphs=``, by default the number of environments) gives the arrays static
    shapes, which ``jax.jit`` and ``lax.scan`` need; the true sizes are in ``encoding.device_sizes``, and a batch that
    does not fit is all zero with its overflow flag set; over a suite one dict serves every domain, or a sequence gives
    one per domain. Without capacities the encodings are exact (eager calls only). An encoder whose batches JAX does
    not hold raises ValueError when the environment is made: one with the Simple graph (a ``SimpleEncoder`` or
    ``outputs`` with ``'simple'``), with ``statics='shared'``, of a table with numeric functions, with
    ``index_dtype='int64'`` unless ``jax_enable_x64`` is on, or, where mymyr has the CUDA backend and whatever the
    environments' device, one that reads derived atoms whose axioms the device cannot evaluate: the environments pass
    no derived words.

    ``obs_actions=True`` adds the action relations of the observed states, for an encoder with ``include_actions``, and
    their expansion comes along as ``Observation.actions`` (:class:`ActionRows`: labels, successor hashes and no-op
    flags, without a second expansion): exactly the actions ``step`` takes, also with ``witness_pruning``
    (``canonical_order=False``, whose indices are in another order, is refused).
    ``mymyr.encoding.action_of_target(obs.encoding, slots)`` gives the action of a target that a policy chose. With
    ``track_visited`` and an encoder that lists targets, ``Observation.action_visited`` marks the targets whose
    successor is in the environment's visited table, the table after the step and its autoreset.
    ``obs_drop_noops=True`` leaves out the actions whose successor equals the state (unless every successor of the state
    is one): their action entities are absent, the others keep their successor index as ``entity_ref``. With capacities
    the kept action rows are bounded by the most actions of the batch (``entities`` action entities, or for actions
    without nodes as many as ``args`` has arguments for) times the largest number of schemas that share an action
    relation, and ``obs_capacities['successors']`` the successors before the drop (default: the same rows; with
    ``obs_drop_noops`` set it to the most successors the observed states have); more of either is an overflow, reported
    by the batch's flags and ``Observation.actions.status``. On a CUDA device such an observation waits for nothing,
    except over a table for which :func:`mymyr.rl.jax.expand_unsupported` gives a reason. ``info["final_obs"]`` holds
    the actions of the reached states as well.
    """

    def __init__(
        self,
        table: Any,
        *,
        device: Any = None,
        goals: bool = False,
        sampler: Any = "auto",
        max_steps: int | None = None,
        step_reward: float = 0.0,
        goal_reward: float = 1.0,
        dead_end: str = "no_successors",
        dead_end_reward: float = 0.0,
        dead_end_terminal: bool = True,
        autoreset: bool = True,
        canonical_order: bool = True,
        witness_pruning: bool = False,
        path: str = "auto",
        labels: bool = True,
        final_state: bool = True,
        ctx: Any = None,
        observation: Any = None,
        obs_capacities: Optional[dict] = None,
        obs_actions: bool = False,
        obs_drop_noops: bool = False,
        track_visited: bool | int = False,
        obs_inputs: Any = None,
    ) -> None:
        numeric = _numeric(table)
        self.sampler = _instance_sampler(sampler, _num_instances(table))
        self.device: jax.Device = _jax_device(device, numeric)
        on_gpu = self.device.platform in ("gpu", "cuda")
        index = getattr(self.device, "local_hardware_id", None)
        if index is None:
            index = self.device.id
        self.native = _rl_jax.Env(
            table,
            device=index if on_gpu else None,
            ctx=ctx,
            max_steps=max_steps,
            step_reward=step_reward,
            goal_reward=goal_reward,
            dead_end=dead_end,
            dead_end_reward=dead_end_reward,
            dead_end_terminal=dead_end_terminal,
            autoreset=autoreset,
            canonical_order=canonical_order,
            witness_pruning=witness_pruning,
            path=path,
            track_visited=track_visited,
            sampler=self.sampler,
        )
        _ffi.register()
        self.table = table
        self.visited_capacity: int = self.native.visited_capacity
        self.handle: int = self.native.handle
        self.num_instances: int = self.native.num_instances
        self.autoreset = bool(autoreset)
        self.words: int = self.native.words
        self.row_words: int = self.native.row_words
        self.label_width: int = self.native.label_width
        self.derived_words: int = self.native.derived_words
        self.cache_schemas: int = self.native.cache_schemas
        self.cache_view_words: int = self.native.cache_view_words
        self.initial_counts: list[int] = list(self.native.initial_counts)
        self.goals = bool(goals)
        self.labels = labels
        self.final_state = final_state
        rw2 = 2 * self.row_words
        self._initial_states = np.asarray(self.native.initial_states(), dtype=np.uint32).reshape(self.num_instances, rw2)
        self.obs_actions = bool(obs_actions)
        self.obs_drop_noops = bool(obs_drop_noops)
        (self.observation_encoders, self._tables, self.obs_capacities, self._obs_successors,
         self._obs_goals) = _observation(table, observation, obs_capacities, self.obs_actions, self.obs_drop_noops,
                                         bool(canonical_order), self.goals)
        if self.observation_encoders is not None and len(self.observation_encoders) > 1:
            self._domain_of = np.asarray(table.domain_of, np.int32)
            self._local_ids = np.asarray(table.local_ids, np.int32)
        from mymyr.rl._inputs import attach, domain_inputs, needs_labels

        from ._inputs import JaxInputs, external_keys

        attachments = attach(obs_inputs, self.observation_encoders, device=str(self.device), words_dtype="uint32")
        self._inputs = (JaxInputs(attachments, self.words, self.label_width, self.native.autoreset and final_state)
                        if attachments else None)
        # the attached inputs that each domain's definition declares (its rows are encoded with these)
        self._domain_inputs = (domain_inputs(attachments, self.observation_encoders)
                               if self.observation_encoders is not None else ())
        # the definitions and inputs that a call's external arrays name
        self._external_keys = external_keys(obs_inputs, self.observation_encoders)
        # a recorder of actions needs the step's bindings
        self._labels = labels or needs_labels(attachments)

    @property
    def input_attachments(self) -> tuple:
        """The input providers attached with ``obs_inputs`` (``mymyr.rl.Attachment`` records, by input name)."""
        return () if self._inputs is None else self._inputs.attachments

    @property
    def input_bytes_per_env(self) -> int:
        """The bytes the attached input providers keep per environment (``mymyr.rl.bytes_per_env``; 0 without)."""
        return 0 if self._inputs is None else self._inputs.nbytes_per_env

    def __repr__(self) -> str:
        return f"mymyr.rl.jax.Env({self.native!r}, device={self.device})"

    @property
    def fast(self) -> bool:
        """Whether a device environment takes the fast path (the per-environment cache)."""
        return self.native.fast

    @property
    def initial_states(self) -> np.ndarray:
        """The instances' initial states as uint32 [I, 2 row_words]."""
        return self._initial_states

    def _dev(self):
        return jax.default_device(self.device)

    def _reading(self, call: str, *given: Any) -> read_scope:
        """The scope of ``call``, which waits for the arrays on a GPU that an environment on the CPU is given
        (pytrees)."""
        arrays = jax.tree_util.tree_leaves(given) if self.device.platform == "cpu" else ()
        return read_scope(call, "an environment on the CPU reads arrays of a GPU", *arrays)

    def _reads(self, call: str, *given: Any) -> None:
        """Announces the wait of :meth:`_reading`, for a call that makes no other of mymyr's over these arrays."""
        with self._reading(call, *given):
            pass

    def _goal_cols(self) -> int:
        return 2 * self.words if self.goals else 0

    def _ids(self, task_ids: Any, n: Optional[int] = None) -> Any:
        if task_ids is None:
            if self.num_instances > 1 and n != 0:
                raise ValueError(
                    f"mymyr: a batch over a table of {self.num_instances} instances needs task ids"
                )
            return jnp.zeros((n,), jnp.int32)
        return self._checked(task_ids, "task_ids")

    def _checked(self, ids: Any, name: str, mask: Any = None) -> Any:
        """``ids`` as int32. Host values (ints, sequences, NumPy arrays) are checked here: ValueError for an id outside
        the table's (suite's) instances in a row the call uses (``mask``: the masked rows, when it is concrete). JAX
        arrays are checked by the native environment: on the CPU in the call, on a device by :meth:`check_errors` and
        the general path's next step or refresh (which synchronize)."""
        if not isinstance(ids, jax.Array):
            ids = host_array(ids, name, np.int64)
            flat = ids.reshape(-1)
            bad = (flat < 0) | (flat >= self.num_instances)
            if isinstance(mask, jax.core.Tracer):
                bad[:] = False  # a traced mask: the native environment checks the rows it uses
            elif mask is not None and bad.any():
                host_wait("Env.reset_where", "the mask, to find the rows of invalid task_ids", mask)
                bad &= np.broadcast_to(np.asarray(mask, np.bool_).reshape(-1), bad.shape)
            if bad.any():
                r = int(np.flatnonzero(bad)[0])
                multi = isinstance(self.table, _rl.TaskSuite) and self.table.num_domains > 1
                raise ValueError(
                    f"mymyr: {name}: task id {int(flat[r])} of row {r} is outside the "
                    f"{'suite' if multi else 'table'}'s {self.num_instances} instances"
                )
        return jnp.asarray(ids).astype(jnp.int32)

    def observation(self, state: EnvState, *, inputs: Optional[Any] = None) -> Observation:
        """The observation of ``state`` (with its encoding, given an observation encoder, and its providers' arrays).
        ``inputs``: the arrays of external inputs ({input handle or name: arrays})."""
        arrays = self._input_arrays(state.inputs, inputs)
        encoding, actions = self._encode(state.states, state.task_id, state.goal_pos, state.goal_neg, arrays)
        visited = None
        if actions is not None and self.visited_capacity and all(
                e.options["targets"] for e in self.observation_encoders):
            visited = self._action_visited(encoding, actions, state)
        return Observation(state.states, state.count, state.task_id, state.goal_pos, state.goal_neg, state.at_goal,
                           encoding, actions, visited, arrays)

    def _input_arrays(self, provided: Any, inputs: Optional[Any], final: Any = None) -> Optional[dict]:
        if self._inputs is None:
            if inputs:
                raise ValueError("mymyr: inputs= are the arrays of external inputs attached with obs_inputs")
            return None
        from ._inputs import external_inputs

        with self._dev():
            external = external_inputs(self._inputs.attachments, *self._external_keys, inputs)
            return self._inputs.arrays(provided, external, final)

    def encode(self, states: Any, task_ids: Any, goal_pos: Any = None, goal_neg: Any = None,
               inputs: Optional[dict] = None) -> Any:
        """The encoding of rows (uint32 [N, 2 row_words]) of the instances ``task_ids`` with the observation encoders,
        the goal relations from the goal masks with goals=True, the action relations of the rows' successors with
        ``obs_actions``, the definition's inputs from ``inputs`` ({input name: arrays}): a ``JaxFlatBatch`` over a
        table, a :class:`SuiteObservation` over a suite of several domains; None without an encoder."""
        return self._encode(states, task_ids, goal_pos, goal_neg, inputs)[0]

    def _encode(self, states: Any, task_ids: Any, goal_pos: Any, goal_neg: Any,
                inputs: Optional[dict]) -> tuple[Any, Any]:
        """The encoding of rows and, with ``obs_actions``, the expansion rows of its action entities."""
        encoders = self.observation_encoders
        if encoders is None:
            return None, None
        from mymyr.encoding import jax as encoding_jax

        with self._reading("Env.encode", states, task_ids, goal_pos, goal_neg, inputs), self._dev():
            if len(encoders) == 1:
                extra = {}
                if inputs:
                    from mymyr.rl._inputs import encoder_inputs

                    extra["inputs"] = encoder_inputs(encoders[0], inputs)
                caps = self._obs_caps(0, states.shape[0])
                given, rows = self._obs_expansion(encoding_jax, 0, states, task_ids, caps)
                return encoding_jax.encode(encoders[0], states, task_ids, actions=given, capacities=caps,
                                           goals=self._obs_goal_pair(0, goal_pos, goal_neg), **extra), rows
            return self._encode_suite(encoding_jax, states, task_ids, goal_pos, goal_neg, inputs)

    def _obs_expansion(self, encoding_jax: Any, d: int, states: Any, task_ids: Any, caps: Optional[dict],
                       live: Any = None) -> tuple[Any, Any]:
        """The expansion of domain d's rows for its encoding, and as the observation holds it; None without
        ``obs_actions``."""
        if not self.obs_actions:
            return None, None
        return encoding_jax.observed_actions(
            self.observation_encoders[d], self._tables[d], states, task_ids, caps, self._obs_successors[d], live=live,
            hashes=True, noops=True, drop_noops=self.obs_drop_noops, witness_pruning=self.native.witness_pruning,
            device=self.device)

    def _action_visited(self, encoding: Any, actions: Any, state: EnvState) -> Any:
        """Whether the successor of each action target of ``encoding`` is in its environment's visited table; a tuple by
        domain over a suite of several domains."""
        with self._dev():
            if len(self.observation_encoders) == 1:
                return _targets_visited(encoding, actions, state, None)
            n = state.visited.shape[0]
            out = []
            for d, (batch, rows) in enumerate(zip(encoding.batches, actions, strict=True)):
                slot = jnp.where(encoding.domain == d, encoding.index, n)  # the rows of other domains share a slot
                owner = jnp.full((n + 1,), -1, jnp.int32).at[slot].set(jnp.arange(n, dtype=jnp.int32))
                out.append(_targets_visited(batch, rows, state, owner))
            return tuple(out)

    def _obs_goal_pair(self, d: int, goal_pos: Any, goal_neg: Any) -> Optional[tuple]:
        return (goal_pos, goal_neg) if self.goals and self._obs_goals[d] else None

    def _obs_caps(self, d: int, rows: int) -> Optional[dict]:
        caps = self.obs_capacities
        return None if caps is None else {"graphs": rows, **caps[d]}

    def _encode_suite(self, encoding_jax: Any, states: Any, task_ids: Any, goal_pos: Any, goal_neg: Any,
                      inputs: Optional[dict] = None) -> tuple[Any, Any]:
        """One batch per domain: the rows of each domain moved to the front of rows of their own (in row order),
        encoded as the live rows of a batch of N; the providers' arrays ``inputs`` move with their rows, to the domain
        encoders with relation definitions. With ``obs_actions`` also the expansion rows of each batch."""
        from mymyr.rl._inputs import encoder_inputs

        def given(d: int, take: Any) -> dict:
            encoder = self.observation_encoders[d]
            if not inputs or not encoder.custom:
                return {}
            own = {name: inputs[name] for name in self._domain_inputs[d] if name in inputs}
            return {"inputs": encoder_inputs(encoder, jax.tree_util.tree_map(take, own))}

        D = len(self.observation_encoders)
        n = states.shape[0]
        ids = jnp.asarray(task_ids).astype(jnp.int32)
        domain = jnp.asarray(self._domain_of)[ids]
        local = jnp.asarray(self._local_ids)[ids]
        within = jnp.cumsum(jax.nn.one_hot(domain, D, dtype=jnp.int32), axis=0)
        index = jnp.take_along_axis(within, domain[:, None], axis=1)[:, 0] - 1
        batches, actions = [], []
        if self.obs_capacities is None:  # exact batches: the rows of each domain, grouped on the host
            host_wait("an observation without obs_capacities", "the rows of each domain", domain)
            host = np.asarray(domain)
            for d in range(D):
                rows = jnp.asarray(np.flatnonzero(host == d))
                goals = self._obs_goal_pair(d, None if goal_pos is None else goal_pos[rows],
                                            None if goal_neg is None else goal_neg[rows])
                own, listed = self._obs_expansion(encoding_jax, d, states[rows], local[rows], None)
                batches.append(encoding_jax.encode(self.observation_encoders[d], states[rows], local[rows], goals=goals,
                                                   actions=own, **given(d, lambda x, rows=rows: x[rows])))
                if listed is not None:  # N + 1 offsets, as with capacities: the total past the domain's graphs
                    tail = jnp.broadcast_to(listed.offsets[-1:], (n - rows.shape[0],))
                    listed = listed._replace(offsets=jnp.concatenate((listed.offsets, tail)))
                actions.append(listed)
            return (SuiteObservation(tuple(batches), domain, index.astype(jnp.int32)),
                    tuple(actions) if self.obs_actions else None)
        counts = within[-1] if n else jnp.zeros((D,), jnp.int32)

        def front(x: Any, at: Any) -> Any:
            return jnp.zeros((n + 1, *x.shape[1:]), x.dtype).at[at].set(x)[:n]

        for d in range(D):
            at = jnp.where(domain == d, index, n)  # the rows of other domains go to a dropped row
            goals = self._obs_goal_pair(d, goal_pos, goal_neg)
            if goals is not None:
                goals = (front(goals[0], at), front(goals[1], at))
            own_states, own_ids, caps = front(states, at), front(local, at), self._obs_caps(d, n)
            own, listed = self._obs_expansion(encoding_jax, d, own_states, own_ids, caps, counts[d])
            actions.append(listed)
            batches.append(encoding_jax.encode(self.observation_encoders[d], own_states, own_ids, goals=goals,
                                               actions=own, capacities=caps, live=counts[d],
                                               **given(d, lambda x, at=at: front(x, at))))
        return (SuiteObservation(tuple(batches), domain, index.astype(jnp.int32)),
                tuple(actions) if self.obs_actions else None)

    # ---------------------------------------------------------------------------------------------- env functions

    def reset(
        self,
        key: Any = None,
        task_ids: Union[int, Any] = 1,
        *,
        first_env: int = 0,
        goal_pos: Optional[Any] = None,
        goal_neg: Optional[Any] = None,
        inputs: Optional[Any] = None,
    ) -> tuple[EnvState, Observation]:
        """Environments at initial states, with env ids ``first_env + i`` and zero action draw counters. ``task_ids``:
        int32 [N] explicit instances, or an int N (sample N instances with ``key``; None means seed 0). ``sampler=None``
        disables sampling and an int N then starts instance 0. ``goal_pos`` / ``goal_neg`` [N, 2 words] (goals=True)
        set the goals (default: the instances'). The key and counters are retained in the functional state. The
        input providers start every environment (``previous`` = its state, empty rings); ``inputs`` gives the arrays of
        external inputs for the observation."""
        self._reads("Env.reset", key, task_ids, goal_pos, goal_neg)
        if isinstance(task_ids, (int, np.integer)):
            n, first_env = _env_range(task_ids, first_env)
            with self._dev():
                env_id = jnp.arange(first_env, first_env + n, dtype=jnp.uint32)
                seed = jnp.broadcast_to(key_seed(0 if key is None else key), (n, 2))
                ids = jnp.zeros((n,), jnp.int32) if self.sampler is None else self.sampler.sample(
                    seed, env_id, jnp.zeros(n, jnp.uint32)
                )
        else:
            with self._dev():
                ids = self._ids(task_ids)
        n, first_env = _env_range(ids.shape[0], first_env)
        with self._dev():
            ids = jnp.asarray(ids)
            states, steps, count, counts, views, gpos, gneg, at_goal, visited, visited_count, visited_status = _ffi.env_init(
                self.handle, ids, 2 * self.row_words, self.cache_schemas, 2 * self.cache_view_words, self._goal_cols(),
                self.visited_capacity,
            )
            draws = jnp.zeros((n, 2), jnp.uint32)
            env_id = jnp.arange(first_env, first_env + n, dtype=jnp.uint32)
            sampling_seed = jnp.broadcast_to(key_seed(0 if key is None else key), (n, 2))
            reset_counts = jnp.ones(n, jnp.uint32)
        if goal_pos is not None or goal_neg is not None:
            if not self.goals or goal_pos is None or goal_neg is None:
                raise ValueError("mymyr: per-env goals need goals=True and both goal_pos and goal_neg")
            with self._dev():
                gpos = jnp.asarray(goal_pos, jnp.uint32).reshape(gpos.shape)
                gneg = jnp.asarray(goal_neg, jnp.uint32).reshape(gneg.shape)
        state = EnvState(
            states, ids, steps, draws, env_id, count, counts, views, gpos, gneg, reset_counts, sampling_seed, at_goal,
            visited, visited_count, visited_status,
        )
        if not isinstance(states, jax.core.Tracer):
            # committed to the environment's device: jitted steps of this state run there, whatever the default device
            state = jax.device_put(state, self.device)
        if goal_pos is not None:
            with self._dev():
                states, steps, count, counts, views, gpos, gneg, at_goal, visited, visited_count, visited_status = _ffi.env_reset(
                    self.handle, state.states, state.task_id, state.steps, state.count, state.counts, state.views,
                    state.goal_pos, state.goal_neg, state.at_goal, state.visited, state.visited_count,
                    state.visited_status, jnp.ones(n, jnp.bool_), True,
                )
            state = state._replace(
                states=states, steps=steps, count=count, counts=counts, views=views, goal_pos=gpos, goal_neg=gneg,
                at_goal=at_goal, visited=visited, visited_count=visited_count, visited_status=visited_status,
            )
        if self._inputs is not None:
            with self._dev():
                state = state._replace(inputs=self._inputs.init(state.states, state.steps, state.task_id))
        return state, self.observation(state, inputs=inputs)

    def reset_where(
        self,
        state: EnvState,
        mask: Any,
        task_ids: Optional[Any] = None,
        *,
        key: Any = None,
        goal_pos: Optional[Any] = None,
        goal_neg: Optional[Any] = None,
        inputs: Optional[Any] = None,
    ) -> tuple[EnvState, Observation]:
        """Resets the environments with ``mask[i]`` (bool [N]) to sampled instances (steps 0; action draw counters
        and env ids kept). ``task_ids`` [N] overrides sampling; sampler=None keeps the instances. ``key`` reseeds only
        reset rows, restarting their sampling counters. Otherwise the retained sampling keys are used, independent
        of action keys. ``goal_pos`` / ``goal_neg`` [N, 2 words] set their goals (default: their instances'). The input
        providers of the reset rows start over; ``inputs`` gives the arrays of external inputs."""
        self._reads("Env.reset_where", state, mask, task_ids, key, goal_pos, goal_neg)
        with self._dev():
            m = jnp.asarray(mask, jnp.bool_)
            sampling_seed = (state.sampling_seed if key is None
                             else jnp.broadcast_to(key_seed(key), state.sampling_seed.shape))
            reset_counts = state.reset_counts if key is None else jnp.where(m, jnp.uint32(0), state.reset_counts)
            if task_ids is None and self.sampler is not None:
                task_ids = self.sampler.sample(sampling_seed, state.env_id, reset_counts)
            ids = (state.task_id if task_ids is None
                   else jnp.where(m, self._checked(task_ids, "task_ids", mask), state.task_id))
            keep = goal_pos is not None or goal_neg is not None
            gpos, gneg = state.goal_pos, state.goal_neg
            if keep:
                if not self.goals or goal_pos is None or goal_neg is None:
                    raise ValueError("mymyr: per-env goals need goals=True and both goal_pos and goal_neg")
                gpos = jnp.where(m[:, None], jnp.asarray(goal_pos, jnp.uint32), gpos)
                gneg = jnp.where(m[:, None], jnp.asarray(goal_neg, jnp.uint32), gneg)
            states, steps, count, counts, views, gpos, gneg, at_goal, visited, visited_count, visited_status = _ffi.env_reset(
                self.handle, state.states, ids, state.steps, state.count, state.counts, state.views, gpos, gneg,
                state.at_goal, state.visited, state.visited_count, state.visited_status, m, keep,
            )  # fmt: skip
            s = state._replace(
                states=states, task_id=ids, steps=steps, count=count, counts=counts, views=views, goal_pos=gpos,
                goal_neg=gneg, at_goal=at_goal, visited=visited, visited_count=visited_count,
                visited_status=visited_status, reset_counts=reset_counts + m.astype(jnp.uint32),
                sampling_seed=jnp.where(m[:, None], sampling_seed, state.sampling_seed),
            )
        if self._inputs is not None:
            with self._dev():
                s = s._replace(inputs=self._inputs.clear(state.inputs, m, states, steps, ids))
        return s, self.observation(s, inputs=inputs)

    def clear_visited(self, state: EnvState, mask: Any = None) -> EnvState:
        """Clears selected histories and inserts their current states, retaining the sticky overflow status.

        ``mask`` is bool [N] (None selects every row). Use after writing state words when those rows should start
        fresh histories; :meth:`refresh` recomputes observations without changing visit tables.
        """
        if not self.visited_capacity:
            return state
        self._reads("Env.clear_visited", state, mask)
        with self._dev():
            m = jnp.ones(state.task_id.shape, jnp.bool_) if mask is None else jnp.asarray(mask, jnp.bool_)
            *_, visited, visited_count, visited_status = _ffi.env_reset(
                self.handle, state.states, state.task_id, state.steps, state.count, state.counts, state.views,
                state.goal_pos, state.goal_neg, state.at_goal, state.visited, state.visited_count, state.visited_status,
                m, True, clear_visited=True,
            )
        return state._replace(visited=visited, visited_count=visited_count, visited_status=visited_status)

    def refresh(self, state: EnvState) -> EnvState:
        """Recomputes the successor counts, the device cache and ``at_goal`` of states, task ids or goal masks the
        caller wrote into ``state``. Goal masks stay in the current instance's slot layout; bits outside its fluent
        slots raise an FFI error on the CPU or set a device error reported by :meth:`check_errors`. The input providers
        of rows whose task id changed start over."""
        self._reads("Env.refresh", state)
        with self._dev():
            count, counts, views, at_goal = _ffi.env_refresh(
                self.handle, state.states, state.task_id, state.counts, state.views, state.goal_pos, state.goal_neg
            )
        s = state._replace(count=count, counts=counts, views=views, at_goal=at_goal)
        if self._inputs is not None:
            with self._dev():
                s = s._replace(inputs=self._inputs.refresh(state.inputs, state.states, state.steps, state.task_id))
        return s

    def step(
        self, key: Any, state: EnvState, action: Optional[Any] = None, *, next_task_ids: Optional[Any] = None,
        inputs: Optional[Any] = None,
    ) -> tuple[EnvState, Observation, Any, Any, Any, dict[str, Any]]:
        """One step of every environment: ``(state, obs, reward, terminated, truncated, info)``.

        ``action``: int32 [N] indices into the canonical successor order (None: the random policy of ``key``).
        ``next_task_ids``: int32 [N], overrides sampled autoreset instances (None: sample, or keep with sampler=None).
        ``info``: ``final_state`` (the reached state before the autoreset; with final_state=True), ``goal`` (the
        reached state is a goal), ``invalid`` (the action was outside [0, count)), ``schema`` [N] and ``binding``
        [N, L] (the action's label, objects of the env's instance before the autoreset; -1 for no move; binding with
        labels=True). ``revisited`` bool [N] says whether the reached state was in the episode history before
        this step (before autoreset; false for absorbing rows or disabled tracking).

        Input providers (``obs_inputs``): the step's executed transitions (``schema`` >= 0) are appended to the rings
        and the pre-step states become the previous observations; ``info["final_inputs"]`` (final_state=True) holds
        the arrays of the final observation, which include the transition; then the autoreset rows start over, so the
        observation after an autoreset has empty rings and previous = its state. The step's own FFI call updates them
        (its pre-step columns are the states staged by the step, reset or refresh before). ``inputs`` gives the arrays
        of external inputs for both observations."""
        self._reads("Env.step", key, state, action, next_task_ids)
        n = state.states.shape[:-1]
        with self._dev():
            seed = jnp.broadcast_to(key_seed(key), (*n, 2))
            act = jnp.zeros((0,), jnp.int32) if action is None else _actions(action)
            nxt = (
                jnp.zeros((0,), jnp.int32) if next_task_ids is None else self._checked(next_task_ids, "next_task_ids")
            )
            outs = _ffi.env_step(
                self.handle,
                state.states,
                state.task_id,
                state.steps,
                state.draws,
                state.count,
                state.counts,
                state.views,
                state.goal_pos,
                state.goal_neg,
                state.at_goal,
                state.visited,
                state.visited_count,
                state.visited_status,
                state.reset_counts,
                state.env_id,
                seed,
                state.sampling_seed,
                act,
                nxt,
                self.label_width if self._labels else None,
                self.final_state,
                *(() if self._inputs is None else (
                    self._inputs.operands(state.inputs), self._inputs.capacities, self._inputs.results(n))),
            )
        (states, task_id, steps, draws, count, counts, views, gpos, gneg, at_goal, visited, visited_count, visited_status,
         reset_counts, reward, terminated, truncated, goal, invalid, schema, binding, final, revisited) = outs[:23]  # fmt: skip
        s = state._replace(
            states=states, task_id=task_id, steps=steps, draws=draws, count=count, counts=counts, views=views,
            goal_pos=gpos, goal_neg=gneg, reset_counts=reset_counts, at_goal=at_goal,
            visited=visited, visited_count=visited_count, visited_status=visited_status,
        )
        info: dict[str, Any] = {"goal": goal, "invalid": invalid, "schema": schema, "revisited": revisited}
        if self.labels:
            info["binding"] = binding
        if self.final_state:
            info["final_state"] = final
        if not self.native.autoreset:
            info["no_autoreset"] = ()
        final_inputs = None
        if self._inputs is not None:
            provided, final_views = self._inputs.unpack(state.inputs, outs[23:])
            if final_views is not None:
                final_inputs = self._input_arrays(provided, inputs, final_views)
            s = s._replace(inputs=provided)
        obs = self.observation(s, inputs=inputs)
        if self.final_state and self._inputs is not None:
            info["final_inputs"] = final_inputs if self.native.autoreset else obs.inputs
        if self.final_state and self.observation_encoders is not None:
            # the reached states in the instances and goals before the step (the observation without autoreset)
            info["final_obs"] = (self.encode(final, state.task_id, state.goal_pos, state.goal_neg, final_inputs)
                                 if self.native.autoreset else obs.encoding)
        return s, obs, reward, terminated, truncated, info

    def random_actions(self, key: Any, state: EnvState, max_actions: Optional[int] = None) -> Any:
        """The random policy's next choices without stepping (int32 [N]): the successor slots ``step(key, state)``
        would take (Philox of (key_seed(key), env_id, draws), in jnp), limited to the first
        ``max_actions`` successors (None: no limit); 0 where there is no successor. ``step(key, state,
        random_actions(key, state))`` equals ``step(key, state)`` when no count exceeds max_actions."""
        from . import rng

        self._reads("Env.random_actions", key, state)
        n = state.count.shape
        with self._dev():
            seed = jnp.broadcast_to(key_seed(key), (*n, 2))
            count = state.count.astype(jnp.int32)
            if max_actions is not None:
                if int(max_actions) < 1:
                    raise ValueError("mymyr: max_actions must be None or positive")
                count = jnp.minimum(count, jnp.int32(max_actions))
            lo, hi = rng.bits64(seed, state.env_id, state.draws, rng.PURPOSE_SUCCESSOR)
            pick = rng.below(lo, hi, jnp.maximum(count, 1).astype(jnp.uint32)).astype(jnp.int32)
            return jnp.where(count > 0, pick, 0)

    # ---------------------------------------------------------------------------------------------- expansions

    def expand(self, states: Any, k: int, task_ids: Optional[Any] = None, derived: bool = False, *,
               hashes: bool = False, noops: bool = False, drop_noops: bool = False,
               capacity: Optional[int] = None) -> PaddedExpansion:
        """The padded expansion [N, K] of uint32 state rows [N, 2 row_words] of instances ``task_ids`` [N] (None: a
        table of one) in the environments' successor order (count > K overflows, ``status`` bit 0).

        ``capacity`` bounds the successors of the whole batch: with one the call is :func:`mymyr.rl.jax.expand`, which
        waits for nothing on a CUDA device. Without one it reads the number of successors back. ``derived=True`` adds
        the successors' derived words (``table.derived_words`` words, as uint32 pairs), the result's ``derived`` field.
        ``hashes``, ``noops`` and ``drop_noops`` add ``succ_hash`` (uint32 pairs), ``noop`` and ``canonical`` (each kept
        successor's position in its parent's full order) as :func:`mymyr.rl.expand` does; ``generated`` counts the
        successors before dropping."""
        with self._reading("Env.expand", states, task_ids), self._dev():
            ids = self._ids(task_ids, states.shape[0])
            if capacity is not None:
                return expand(self.table, states, k, ids, capacity=capacity, derived=derived, hashes=hashes,
                              noops=noops, drop_noops=drop_noops, device=self.device, **self._order())
            dw = self.derived_words if derived else None
            out = _ffi.expand(self.handle, states, ids, int(k), self.label_width, dw,
                              hashes=hashes, noops=noops, drop_noops=drop_noops)
            status = jnp.any(out[5] > int(k)).astype(jnp.int32).reshape(1)
            if hashes or noops or drop_noops:
                return PaddedExpansion(*out[:6], out[6] if derived else None, out[7] if hashes else None,
                                       out[8] if noops or drop_noops else None, out[9] if drop_noops else None,
                                       jnp.sum(out[10]), status)
            return PaddedExpansion(*out, generated=jnp.sum(out[5]), status=status)

    def expand_flat(
        self, states: Any, capacity: int, task_ids: Optional[Any] = None, derived: bool = False, *,
        hashes: bool = False, noops: bool = False, drop_noops: bool = False
    ) -> FlatExpansion:
        """:func:`mymyr.rl.jax.expand_flat` of states [N, 2 row_words] of instances ``task_ids`` into ``capacity``
        rows, in the environments' successor order: the rows of a state are its actions. On a CUDA device it waits only
        where :func:`mymyr.rl.jax.expand_unsupported` gives a reason."""
        with self._reading("Env.expand_flat", states, task_ids), self._dev():
            return expand_flat(self.table, states, self._ids(task_ids, states.shape[0]), capacity=capacity,
                               derived=derived, hashes=hashes, noops=noops, drop_noops=drop_noops, device=self.device,
                               **self._order())

    def _order(self) -> dict[str, bool]:
        return {"canonical_order": self.native.canonical_order, "witness_pruning": self.native.witness_pruning}

    def set_launch(self, launch: str) -> None:
        """'widest' or 'per_bucket': how the device calls launch over a table's row-width buckets."""
        self.native.set_launch(launch)

    def check_errors(self) -> None:
        """Waits for this environment's device work and raises if a fast-path step met a stale cache (states written
        without :meth:`refresh`), task ids outside the table or goal masks outside their instance's fluent slots."""
        self.native.check_errors()


def _targets_visited(batch: Any, rows: ActionRows, state: EnvState, owner: Any) -> Any:
    """Whether the successor of each target of a batch (bool [targets]; False for a target that is not an action) is in
    the visited table of its environment: graph g is environment ``owner[g]`` (None: g)."""
    from mymyr.encoding import action_rows

    from ._ops import visited_mask

    if batch.implicit_entities:  # no action entities
        return jnp.zeros((0,), jnp.bool_)
    targets = batch.target_entity.shape[0]
    if "action" not in batch.schema.options["targets"] or not rows.parent.shape[0]:
        return jnp.zeros((targets,), jnp.bool_)
    row = action_rows(batch, rows)
    at = jnp.maximum(row, 0)
    graph = rows.parent[at]
    env = jnp.where(row >= 0, graph if owner is None else owner[graph], -1)
    return visited_mask(state.visited, state.visited_count, rows.succ_hash[at], env)


def _observation(table: Any, observation: Any, capacities: Any, actions: bool, drop_noops: bool, canonical: bool,
                 goals: bool) -> tuple[Any, Any, Any, Any, Any]:
    """The checked observation encoders (one per domain), the tables they encode, their capacities, the ``successors``
    capacity of their expansions and whether their schemas have goal relations. ``goals``: whether the environments
    carry goal masks. An encoder that no observation could be encoded with raises ValueError here, not at the first
    reset."""
    if observation is None:
        if capacities is not None or actions or drop_noops:
            raise ValueError("mymyr: obs_capacities, obs_actions and obs_drop_noops need an observation encoder")
        return None, None, None, None, None
    from collections.abc import Mapping, Sequence

    from mymyr import rl
    from mymyr._core._encoding import FlatRelationEncoder
    from mymyr.encoding import _device
    from mymyr.encoding import jax as encoding_jax

    suite = isinstance(table, _rl.TaskSuite) and table.num_domains > 1
    tables = list(table.tables) if suite else [table.tables[0] if isinstance(table, _rl.TaskSuite) else rl.as_table(table)]
    if hasattr(observation, "encoders"):
        observation = observation.encoders
    encoders = list(observation) if isinstance(observation, (list, tuple)) else [observation]
    if len(encoders) != len(tables):
        raise ValueError(f"mymyr: observation needs {len(tables)} encoders, one per domain of the environments' "
                         f"{'suite' if suite else 'table'}, got {len(encoders)}")
    for d, (encoder, t) in enumerate(zip(encoders, tables, strict=True)):
        if not isinstance(encoder, FlatRelationEncoder):
            raise TypeError(f"mymyr: observation must be a FlatRelationEncoder (or one per domain), not "
                            f"{type(encoder).__name__}")
        if encoder.table_fingerprint != t.fingerprint:
            where = f"domain {d} of the suite" if suite else "the environments' table"
            raise ValueError(f"mymyr: observation: encoder {d} encodes another table than {where} (encode the table "
                             "the environments run on)")
    if actions and not canonical:
        raise ValueError("mymyr: obs_actions lists the actions in canonical order, which is not the index order of "
                         "environments with canonical_order=False: leave canonical_order=True")
    if drop_noops and not actions:
        raise ValueError("mymyr: obs_drop_noops needs obs_actions=True")
    if actions and not all(e.options["include_actions"] for e in encoders):
        raise ValueError("mymyr: obs_actions needs an encoder with action relations (include_actions=True)")
    caps, successors = None, [None] * len(encoders)
    if capacities is not None:
        if isinstance(capacities, Mapping):
            caps = [dict(capacities) for _ in encoders]
        elif isinstance(capacities, Sequence) and not isinstance(capacities, str) and len(capacities) == len(encoders) \
                and all(isinstance(c, Mapping) for c in capacities):
            caps = [dict(c) for c in capacities]
        else:
            raise ValueError(f"mymyr: obs_capacities must be a dict or a sequence of {len(encoders)} dicts (one per "
                             "domain)")
        from mymyr.encoding._device_actions import successors_capacity

        successors = [successors_capacity(c.pop("successors", None)) for c in caps]
        if not actions and any(s is not None for s in successors):
            raise ValueError("mymyr: obs_capacities['successors'] bounds the expansion of obs_actions=True")
    goal_lanes = [any(lane in _device._GOAL_LANES for lane in e.relation_lanes) for e in encoders]
    for d, encoder in enumerate(encoders):
        try:
            encoding_jax._check_observation(encoder, goals and goal_lanes[d])
        except ValueError as error:
            which = f"encoder {d}: " if suite else ""
            raise ValueError(f"mymyr: observation: {which}{str(error).removeprefix('mymyr: encoding: ')}") from None
    return encoders, tables, caps, successors, goal_lanes


def as_words(x: Union[np.ndarray, Any]) -> np.ndarray:
    """uint32 halves [..., 2W] as NumPy uint64 [..., W] (host copy)."""
    a = np.ascontiguousarray(host_array(x, "x", call="rl.jax.as_words"), dtype=np.uint32)
    return a.view(np.uint64)
