"""The programs of test_rl_jax_shards.py, which runs them in child processes with four CPU devices: each case computes
a function once in ``jax.shard_map`` over a mesh of those devices (JAX's default partitioner and type check) and once
under ``jax.jit`` on one device, and asserts that the results are bit-equal. ``MYMYR_TEST_SHARDS`` is the number of
devices of the mesh, all that JAX shows by default (GPUs, where the environment shows some).

    XLA_FLAGS=--xla_force_host_platform_device_count=4 python tests/python/jax_shard_cases.py CASE...
"""

import importlib.util
import os
import pathlib
import sys

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec as P

import mymyr
from mymyr import encoding, rl
import mymyr.rl.jax as rj

ROOT = pathlib.Path(__file__).resolve().parents[2]
BLOCKS = ROOT / "tests/data/pddl/blocks"
SHARDS, N = int(os.environ.get("MYMYR_TEST_SHARDS", "4")), 16
CASES = {}


def case(function):
    CASES[function.__name__] = function
    return function


def table_of_blocks():
    return rl.TaskTable.from_pddl(BLOCKS / "domain.pddl", [BLOCKS / "probBLOCKS-8-0.pddl", BLOCKS / "smedium.pddl"])


def without_order(tree):
    """``tree`` without the launch order of the states in it, the last two columns of a device's cache over a table of
    several instances: positions in the batch, which a step on other rows checks and does not use."""
    def of(x):
        return x._replace(counts=np.asarray(x.counts)[:, :-2]) if isinstance(x, rj.EnvState) else x

    return jax.tree_util.tree_map(of, tree, is_leaf=lambda x: isinstance(x, rj.EnvState))


def assert_equal(got, want, what=""):
    if SHARDS > 1:
        got, want = without_order(got), without_order(want)
    got_leaves, got_tree = jax.tree_util.tree_flatten(got)
    want_leaves, want_tree = jax.tree_util.tree_flatten(want)
    assert got_tree == want_tree, (what, got_tree, want_tree)
    for k, (a, b) in enumerate(zip(got_leaves, want_leaves)):
        a, b = np.asarray(a), np.asarray(b)
        assert a.shape == b.shape and a.dtype == b.dtype and a.tobytes() == b.tobytes(), (what, k, a, b)


def shard_of(tree, k, size, axis=0):
    """Entries ``k * size`` to ``(k + 1) * size`` of the axis of every array (NumPy arrays; scalars as they are)."""
    def part(x):
        x = np.asarray(x)
        return x if x.ndim <= axis else x.take(range(k * size, (k + 1) * size), axis)

    return jax.tree_util.tree_map(part, tree)


def mesh():
    assert len(jax.devices()) == SHARDS, jax.devices()
    return jax.make_mesh((SHARDS,), ("rows",))


def spread(tree, m, spec=P("rows")):
    # (from host memory: where an IOMMU translates, copies between two GPUs give other bytes, docs/rl.md)
    tree = jax.tree_util.tree_map(np.asarray, tree)
    return jax.device_put(tree, jax.tree_util.tree_map(lambda x: NamedSharding(m, spec), tree))


def on_shards(function, rows, shared=(), out=P("rows")):
    """``function(*rows, *shared)`` in shard_map, the arrays of ``rows`` split by their first axis."""
    m = mesh()
    wrapped = jax.shard_map(function, mesh=m, in_specs=(P("rows"),) * len(rows) + (P(),) * len(shared),
                            out_specs=out)
    return jax.jit(wrapped)(*(spread(x, m) for x in rows), *(spread(x, m, P()) for x in shared))


def by_rows(want, rows):
    """The out_specs of results with an axis of ``rows`` rows, the first or (the arrays of a scan) the second."""
    def spec(x):
        if x.ndim and x.shape[0] == rows:
            return P("rows")
        return P(None, "rows") if x.ndim > 1 and x.shape[1] == rows else P()

    return jax.tree_util.tree_map(spec, want)


def same(function, rows, shared=(), what=""):
    want = jax.jit(function)(*rows, *shared)
    batch = jax.tree_util.tree_leaves(rows)[0].shape[0]
    assert_equal(on_shards(function, rows, shared, by_rows(want, batch)), want, what or function.__name__)
    return want


def anew(tree):
    """``tree`` with its arrays without elements made anew."""
    return jax.tree_util.tree_map(lambda x: x if x.size else jnp.zeros_like(x), tree)


def actions_of(state):
    return (state.env_ids.astype(jnp.int32) + state.steps) % 3


# ------------------------------------------------------------------------------------------------ environments


@case
def env_steps():
    env = rj.Env(table_of_blocks(), max_steps=5)
    state, _ = env.reset(0, N)
    mask = jnp.arange(N) % 3 == 0

    same(lambda s: env.step(1, s)[:5], (state,), what="step")
    same(lambda s: env.step(1, s, actions_of(s))[:5], (state,), what="step with actions")
    moved = same(lambda s: env.step(1, s)[0], (state,), what="state")
    same(lambda s, m: env.reset_where(s, m)[0], (moved, mask), what="reset_where")
    same(lambda s: env.refresh(s), (moved,), what="refresh")
    same(lambda s, m: env.clear_visited(s, m), (moved, mask), what="clear_visited")
    same(lambda s: env.observation(s), (moved,), what="observation")
    same(lambda s: env.random_actions(2, s), (moved,), what="random_actions")
    # XLA's compiler crashes where an input of shard_map without elements reaches a result or a scan of the caller as it
    # is: such a program makes the empty columns anew first, as docs/rl.md says
    def kept(s):
        s = anew(s)
        return env.observation(s), s

    same(kept, (moved,), what="a method beside the state it was given")
    same(lambda s: jax.lax.scan(lambda c, _: (env.step(1, c)[0], c.reset_counts), anew(s), None, length=3), (moved,),
         what="steps in a scan of the caller")


@case
def env_reset():
    env = rj.Env(table_of_blocks(), max_steps=5)
    want, _ = env.reset(3, N)

    def part(key):
        first = jax.lax.axis_index("rows") * (N // SHARDS)
        return env.reset(key, N // SHARDS, first_env=first)[0]

    m = mesh()
    got = jax.jit(jax.shard_map(part, mesh=m, in_specs=P(), out_specs=P("rows")))(spread(jax.random.key_data(jax.random.key(3)), m, P()))
    assert_equal(got, want, "reset with the shard's first_env")
    # without first_env every shard holds the first N / SHARDS environments
    plain = jax.jit(jax.shard_map(lambda key: env.reset(key, N // SHARDS)[0], mesh=m, in_specs=P(),
                                  out_specs=P("rows")))(spread(jax.random.key_data(jax.random.key(3)), m, P()))
    assert np.asarray(plain.env_ids).tolist() == list(range(N // SHARDS)) * SHARDS
    assert_equal(env.reset(3, N, first_env=jnp.asarray(7))[0], env.reset(3, N, first_env=7)[0], "a traced first_env")
    for wrong in (jnp.asarray(1.5), jnp.asarray([1, 2])):
        try:
            env.reset(3, N, first_env=wrong)
        except TypeError as refused:
            assert str(refused).startswith("mymyr: "), refused
        else:
            raise AssertionError(f"first_env={wrong} was taken")


@case
def env_rollout():
    env = rj.Env(table_of_blocks(), max_steps=5)
    state, _ = env.reset(0, N)
    same(lambda s: env.rollout(0, s, 24, final=True), (state,), what="rollout")

    def valued(s):
        def policy(obs, key):
            return jnp.where(obs.count > 0, 1 % jnp.maximum(obs.count, 1), 0), {"v": obs.count}

        return env.rollout(0, s, 6, policy, record_obs=False, bootstrap=lambda obs: obs.count.astype(jnp.float32))

    same(valued, (state,), what="rollout with a policy and a bootstrap")


@case
def env_visited_costs_goals():
    table = table_of_blocks()
    env = rj.Env(table, goals=True, max_steps=5, track_visited=True, costs=True, sampler=rl.InstanceSampler(2))
    state, _ = env.reset(0, N)
    weights = jnp.asarray([1.0, 3.0])
    thresholds = env.instance_thresholds(weights)

    def run(s, t):
        s, obs, reward, terminated, truncated, info = env.step(1, s, instance_thresholds=t)
        s2, _, reward2, _, _, info2 = env.step(2, s, instance_thresholds=t)
        return s2, reward, reward2, info["cost"], info2["revisited"]

    same(run, (state,), (thresholds,))
    pos, neg = rl.goal_masks(table, state.task_ids, framework="jax")
    same(lambda s, p, n: env.reset_where(s, s.env_ids % 2 == 0, s.task_ids, goal_pos=p, goal_neg=n)[0],
         (state, pos, neg), what="reset_where with goals")


@case
def env_numeric():
    task = mymyr.Task.from_text(str(ROOT / "tests/data/numeric_tasks/cs-delivery.txt"))
    env = rj.Env(task, max_steps=5, costs=True)
    state, _ = env.reset(0, N)

    def run(s):
        s, obs, reward, terminated, truncated, info = env.step(1, s)
        return s, obs, reward, info["cost"], rl.numeric_values(task, obs.states)

    same(run, (state,))


@case
def env_paths_and_expansions():
    env = rj.Env(table_of_blocks(), max_steps=8)
    state, _ = env.reset(0, N)
    index = jnp.stack([(jnp.arange(N) + k) % 3 for k in range(3)], 1).astype(jnp.int32)
    length = (jnp.arange(N) % 4).astype(jnp.int32)
    same(lambda s, i, n: env.step_path(s, None, None, i, n, gamma=0.9), (state, index, length), what="step_path")
    moved = same(lambda s: env.step(1, s)[0], (state,), what="state")
    same(lambda s, o, m: env.restore(s, o, mask=m), (moved, state, jnp.arange(N) % 2 == 0), what="restore")

    obs = env.observation(moved)

    def padded(s, i):
        x = env.expand(s, 16, i)
        return x.succ, x.schema, x.binding, x.goal, x.mask, x.count

    same(padded, (obs.states, obs.task_ids), what="expand")

    def flat(s, i):
        x = env.expand_flat(s, 16 * s.shape[0], i)
        return x.succ, x.schema, x.binding, x.offsets

    # every shard's flat expansion is that of its rows
    got = on_shards(flat, (obs.states, obs.task_ids))
    rows = N // SHARDS
    for k in range(SHARDS):
        part = flat(obs.states[k * rows:(k + 1) * rows], obs.task_ids[k * rows:(k + 1) * rows])
        mine = [np.asarray(x).reshape(SHARDS, -1, *x.shape[1:])[k] for x in got]
        assert_equal(mine, [np.asarray(x) for x in part], "expand_flat")


@case
def env_probabilistic():
    data = ROOT / "tests/data/probabilistic"
    table = rl.TaskTable([mymyr.Task.from_pddl(data / "tires.pddl", data / "tires-p1.pddl")])
    env = rj.Env(table, max_steps=5)
    state, _ = env.reset(0, N)
    same(lambda s: env.step(1, s)[:5], (state,), what="step of a probabilistic task")
    same(lambda s: env.step(1, s, actions_of(s))[5]["drawn"], (state,), what="outcomes drawn")
    same(lambda s: env.rollout(0, s, 24), (state,), what="rollout of a probabilistic task")


@case
def env_labels():
    table = table_of_blocks()
    env = rj.Env(table, max_steps=5, actions="label")
    state, obs = env.reset(0, N)

    def policy(obs, key):
        x = env.expand(obs.states, 16, obs.task_ids)
        schema, binding = x.schema[:, 0], x.binding[:, 0]
        applicable, _ = rj.applicable_schemas(table, obs.states, obs.task_ids)
        objects, _ = rj.applicable_objects(table, obs.states, schema, None, 0, obs.task_ids)
        ok, _ = rj.is_applicable(table, obs.states, schema, binding, obs.task_ids)
        return (schema, binding), {"ok": ok, "schemas": applicable, "objects": objects}

    def run(s):
        state, out = env.rollout(0, s, 5, policy)
        return state, out.reward, out.extras

    same(run, (state,), what="rollout with labels")


@case
def handed_on():
    """Calls that hand arrays of their arguments on, empty ones too: their results may leave a shard_map as they are."""
    table = table_of_blocks()
    env = rj.Env(table, max_steps=5)
    state, _ = env.reset(0, N)
    obs = env.observation(state)
    assert not obs.goal_pos.size, "the case needs empty columns"

    def columns(s):
        saved = env.state_dict(s)
        del saved["layout"]
        return saved

    same(columns, (state,), what="state_dict")

    # each shard's K * rows observations are in step order
    steps, rows = 3, N // SHARDS
    out = env.rollout(0, state, steps)[1]
    m = mesh()
    specs = by_rows(out, N)
    placed = jax.tree_util.tree_map(lambda x, p: jax.device_put(np.asarray(x), NamedSharding(m, p)), out, specs)
    got = jax.jit(jax.shard_map(lambda o: o.observed(), mesh=m, in_specs=(specs,), out_specs=P("rows")))(placed)
    got = jax.tree_util.tree_map(
        lambda x: np.asarray(x).reshape(SHARDS, steps, rows, *x.shape[1:]).swapaxes(0, 1).reshape(x.shape), got)
    assert_equal(got, jax.tree_util.tree_map(np.asarray, out.observed()), "observed")

    stepped = env.step(0, state)[1:]

    def item(o, rest):
        return rj.transition_item(o, None, (None, *rest), goal_pos=o.goal_pos, goal_neg=o.goal_neg)

    same(item, (obs, stepped), what="transition_item")

    if importlib.util.find_spec("mctx") is None:
        return
    tree_env = rj.Env(table, autoreset=False)
    start, _ = tree_env.reset(0, N)
    value = rj.goal_count_value(table)

    def root(s):
        out, invalid = rj.mctx_root(tree_env, s, value, num_actions=8)
        return out.embedding, out.prior_logits, out.value, invalid

    same(root, (start,), what="mctx_root")
    recurrent = rj.mctx_recurrent_fn(tree_env, value, num_actions=8)

    def simulate(s):
        out, reached = recurrent(None, None, jnp.zeros(s.task_ids.shape[0], jnp.int32), s)
        return reached, out.reward, out.discount

    same(simulate, (start,), what="mctx recurrent_fn")


@case
def without_jit():
    """In a shard_map without jax.jit around it, and under jax.disable_jit, a call that XLA cannot compile there
    raises."""
    table = table_of_blocks()
    env = rj.Env(table, max_steps=5)
    state, _ = env.reset(0, N)
    obs = env.observation(state)
    search = rj.BatchSearch(table, "gbfs", searches=8 // SHARDS, max_states=100)
    look = rj.IwLookahead(table, searches=N // SHARDS, max_nodes=40)
    walker = rj.RandomWalks(table, max_prefix=4, max_length=4)
    tree = rj.TreeSearch(table, searches=8 // SHARDS, simulations=4)
    ids = jnp.arange(8, dtype=jnp.int32) % 2
    calls = (
        ("Env.step", lambda s: env.step(1, s)[0], state),
        ("Env.step", lambda s: jax.lax.scan(lambda c, _: (env.step(1, c)[0], None), s, None, length=3)[0], state),
        ("Env.refresh", lambda s: env.refresh(s), state),
        ("Env.rollout", lambda s: env.rollout(0, s, 3)[0], state),
        ("Env.load_state_dict", lambda s: env.load_state_dict(env.state_dict(s)), state),
        ("BatchSearch.init", lambda i: search.result(search.run(search.init(i), value, max_steps=3)).status, ids),
        ("TreeSearch.init", lambda i: tree.result(tree.run(tree.init(i), network, max_steps=5)).status, ids),
        ("IwLookahead", lambda o: look(o.states, o.task_ids).count, obs),
        ("RandomWalks", lambda i: walker(3, i, prefix=3, length=2).states, ids),
        ("mymyr_expand_flat", lambda o: rj.expand_flat(table, o.states, o.task_ids, capacity=64).succ, obs),
    )
    m = mesh()

    def refused(name, run, x):
        try:
            run(spread(x, m))
        except ValueError as error:
            assert str(error).startswith(f"mymyr: {name}: put jax.jit around the jax.shard_map"), error
        else:
            raise AssertionError(f"{name} ran")

    for name, function, x in calls:
        wrapped = jax.shard_map(function, mesh=m, in_specs=P("rows"), out_specs=P("rows"))
        refused(name, wrapped, x)
        with jax.disable_jit():
            refused(name, jax.jit(wrapped), x)

    # a jit inside the shard_map compiles the call as one program
    inner = jax.jit(lambda s: env.step(1, s)[0])
    got = jax.shard_map(inner, mesh=m, in_specs=P("rows"), out_specs=P("rows"))(spread(state, m))
    assert_equal(got, env.step(1, state)[0], "a jit inside the shard_map")

    # XLA's older partitioner compiles those operations: nothing is refused there
    jax.config.update("jax_use_shardy_partitioner", False)
    try:
        for name, function, x in calls[:4]:
            want = jax.jit(function)(x)
            got = jax.shard_map(function, mesh=m, in_specs=P("rows"), out_specs=by_rows(want, N))(spread(x, m))
            assert_equal(got, want, name)
    finally:
        jax.config.update("jax_use_shardy_partitioner", True)

    # the functions of rows are jitted themselves
    wrapped = jax.shard_map(lambda o: rl.is_goal(table, o.states, o.task_ids), mesh=m, in_specs=P("rows"),
                            out_specs=P("rows"))
    assert_equal(wrapped(spread(obs, m)), rl.is_goal(table, obs.states, obs.task_ids), "is_goal")


@case
def own_policy():
    """A state that is equal on all devices under a policy, or a value, that is not: marked as docs/rl.md says."""
    table = table_of_blocks()
    env = rj.Env(table, max_steps=5)
    rows = N // SHARDS
    state, _ = env.reset(0, rows)
    search = rj.BatchSearch(table, "beam", width=4, searches=8, max_states=300)
    searches = search.init(jnp.arange(8, dtype=jnp.int32) % 2)

    def marked(tree):
        return jax.tree_util.tree_map(lambda x: jax.lax.pcast(x, "rows", to="varying"), tree)

    def rolled(s, shift):
        return env.rollout(0, s, 4, lambda obs, key: (obs.count * 0 + shift) % 3)[0]

    def searched(s, shift):
        def valued(batch):
            return value(batch) * (1 - 2 * (shift % 2))

        return search.result(search.run(s, valued, max_steps=6)).expanded

    m = mesh()
    for function, x in ((rolled, state), (searched, searches)):
        got = jax.jit(jax.shard_map(lambda s: function(marked(s), jax.lax.axis_index("rows")), mesh=m, in_specs=P(),
                                    out_specs=P("rows")))(spread(x, m, P()))
        for k in range(SHARDS):
            want = function(x, k)
            size = jax.tree_util.tree_leaves(want)[0].shape[0]
            assert_equal(shard_of(got, k, size), shard_of(want, 0, size), function.__name__)


# ------------------------------------------------------------------------------------------------ starts and walks


@case
def bank_and_walks():
    table = table_of_blocks()
    env = rj.Env(table, goals=True, starts=8, max_steps=6)
    walks = rj.RandomWalks(table, max_prefix=4, max_length=4)
    starts = walks(3, 8, prefix=3, length=2, atoms=2)
    bank = env.make_starts(starts)
    state, _ = env.reset(0, N, starts=bank)
    want = jax.jit(lambda s, b: env.rollout(0, s, 12, starts=b)[0])(state, bank)
    got = on_shards(lambda s, b: env.rollout(0, s, 12, starts=b)[0], (state,), (bank,))
    assert_equal(got, want, "rollout from a bank")

    # a bank made in shard_map from the rows that all devices walked
    def make(part):
        return env.make_starts(jax.tree_util.tree_map(lambda x: jax.lax.all_gather(x, "rows", tiled=True), part))

    got = on_shards(make, (starts,))
    for k in range(SHARDS):
        assert_equal(shard_of(got, k, 8), shard_of(bank, 0, 8), "make_starts")


@case
def walks():
    table = table_of_blocks()
    walker = rj.RandomWalks(table, max_prefix=4, max_length=4)
    ids = jnp.arange(8, dtype=jnp.int32) % 2
    rows = 8 // SHARDS
    got = on_shards(lambda i: walker(3, i, prefix=3, length=2, atoms=2), (ids,))
    # without first_row the walks of a call depend on the row in the call: each shard's are those of a batch of its own
    for k in range(SHARDS):
        part = walker(3, ids[k * rows:(k + 1) * rows], prefix=3, length=2, atoms=2)
        assert_equal(shard_of(got, k, rows), shard_of(part, 0, rows), "walks")

    def keyed(i):
        return walker(jax.random.fold_in(jax.random.key(3), jax.lax.axis_index("rows")), i, prefix=3, length=2)

    # with it the shards together walk what one call over all rows walks
    def placed(i):
        first = jax.lax.axis_index("rows") * rows
        return walker(3, i, prefix=3, length=2, atoms=2, call=1, first_row=first, total_rows=8)

    want = walker(3, ids, prefix=3, length=2, atoms=2, call=1)
    assert_equal(on_shards(placed, (ids,), out=by_rows(want, 8)), want, "walks of the parts of a batch")
    assert_equal(on_shards(lambda i: placed(rows), (ids,), out=by_rows(want, 8)), want, "walks by their number")

    states = np.asarray(on_shards(keyed, (ids,)).states).reshape(SHARDS, rows, -1)
    assert SHARDS == 1 or any(not np.array_equal(states[0], states[k]) for k in range(1, SHARDS))


# ------------------------------------------------------------------------------------------------ encoders


def encoded_rollout(encoder, table, capacities, **options):
    env = rj.Env(table, max_steps=6, observation=encoder, obs_capacities=capacities, **options)
    state, _ = env.reset(0, N)

    def run(s):
        state, out = env.rollout(0, s, 6)
        return state, out.obs, out.reward

    # a shard's capacities are those of its rows: the batch arrays of the shards are those of runs of their rows
    m = mesh()
    time = P(None, "rows")
    got = on_shards(lambda s: env.step(1, s)[1].encoding, (state,))
    rows = N // SHARDS
    for k in range(SHARDS):
        part = env.step(1, jax.tree_util.tree_map(lambda x: x[k * rows:(k + 1) * rows], state))[1].encoding
        assert_equal(jax.tree_util.tree_map(lambda x, p: np.asarray(x).reshape(SHARDS, -1, *p.shape[1:])[k] if p.ndim
                                            else x, got, part), jax.tree_util.tree_map(np.asarray, part), "encoding")
    moved = on_shards(lambda s: env.rollout(0, s, 6, record_obs=False)[0], (state,))
    assert_equal(moved, jax.jit(lambda s: env.rollout(0, s, 6, record_obs=False)[0])(state), "encoded rollout")
    return env, state


@case
def encoder_relations():
    table = table_of_blocks()
    encoder = encoding.FlatRelationEncoder(table)
    env, state = encoded_rollout(encoder, table, dict(entities=1 << 11, args=1 << 13))
    weights = jnp.zeros((encoder.schema.num_relations, 64)) + 0.01

    def run(s, w):
        def policy(obs, key):
            logits = jnp.log1p(obs.encoding.relation_counts) @ w
            logits = jnp.where(jnp.arange(64) < obs.count[:, None], logits, -1e9)
            offsets = jnp.arange(logits.shape[0] + 1) * 64
            return rl.segment_sample(logits.reshape(-1), offsets, seed=jnp.zeros(2, jnp.uint32), env_ids=s.env_ids,
                                     draws=obs.count), {}

        return env.rollout(0, s, 8, policy)[0]

    same(run, (state,), (weights,), what="rollout with an encoder and segment_sample")


@case
def encoder_actions():
    table = table_of_blocks()
    encoder = encoding.FlatRelationEncoder(table)
    encoded_rollout(encoder, table, dict(entities=1 << 11, args=1 << 13), obs_actions=True)


@case
def encoder_graphs():
    table = table_of_blocks()
    encoder = encoding.SimpleEncoder(table.tasks[0])
    encoded_rollout(encoder, table.tasks[0], dict(entities=1 << 11, args=1 << 13))


@case
def encoder_call():
    table = table_of_blocks()
    encoder = encoding.FlatRelationEncoder(table)
    env = rj.Env(table, max_steps=6, observation=encoder, obs_capacities=dict(entities=1 << 9, args=1 << 11))
    state, _ = env.reset(0, N)
    obs = env.observation(state)
    got = on_shards(lambda s, i: env.encode(s, i), (obs.states, obs.task_ids))
    rows = N // SHARDS
    for k in range(SHARDS):
        part = env.encode(obs.states[k * rows:(k + 1) * rows], obs.task_ids[k * rows:(k + 1) * rows])
        assert_equal(jax.tree_util.tree_map(lambda x, p: np.asarray(x).reshape(SHARDS, -1, *p.shape[1:])[k] if p.ndim
                                            else x, got, part), jax.tree_util.tree_map(np.asarray, part), "Env.encode")


@case
def wl():
    from mymyr.encoding import jax as encoding_jax
    from mymyr.encoding import wl as refinement

    table = table_of_blocks()
    encoder = encoding.FlatRelationEncoder(table)
    env = rj.Env(table, max_steps=6)
    state, _ = env.reset(0, N)
    obs = env.observation(state)
    capacities = dict(entities=1 << 9, args=1 << 11)

    def colors(states, ids):
        batch = encoding_jax.encode(encoder, states, ids, capacities=dict(capacities, graphs=states.shape[0]))
        return refinement.stable(batch, 2).graph

    rows = N // SHARDS
    got = on_shards(colors, (obs.states, obs.task_ids))
    for k in range(SHARDS):
        part = colors(obs.states[k * rows:(k + 1) * rows], obs.task_ids[k * rows:(k + 1) * rows])
        assert_equal(np.asarray(got).reshape(SHARDS, -1, *part.shape[1:])[k], np.asarray(part), "wl")


# ------------------------------------------------------------------------------------------------ rows


@case
def rows():
    table = table_of_blocks()
    env = rj.Env(table, max_steps=6)
    state, _ = env.reset(0, N)
    state = env.rollout(0, state, 3)[0]
    obs = env.observation(state)
    args = (obs.states, obs.task_ids)
    same(lambda s, i: (rl.is_goal(table, s, i), rl.num_unsatisfied_goals(table, s, i), rl.row_status(table, s, i)),
         args, what="goals")
    pos, neg = rl.goal_masks(table, obs.task_ids, framework="jax")
    same(lambda s, i, p, n: rl.num_unsatisfied_goals(table, s, i, goals=(p, n)), (*args, pos, neg),
         what="goals of rows")
    for kind in ("add", "max", "ff", "goal_count", "blind"):
        heuristic = rl.RowHeuristic(table, kind)
        same(lambda s, i: heuristic(s, i), args, what=kind)
    expansion = env.expand(obs.states, 16, obs.task_ids)
    same(lambda s, i, a, b: rl.action_costs(table, s, a[:, 0], b[:, 0], i),
         (*args, expansion.schema, expansion.binding), what="action_costs")
    same(lambda s, i: rj.applicable_schemas(table, s, i)[0], args, what="applicable_schemas")


@case
def relabelling():
    table = table_of_blocks()
    env = rj.Env(table, goals=True, max_steps=6)
    state, _ = env.reset(0, N)

    time = P(None, "rows")

    def relabel(s):
        final, out = env.rollout(0, s, 8)
        previous = out.states
        batch = rj.her_relabel(previous, out.outcome != 0, jax.random.key(1), strategy="final", k=1)
        novelty, seen = rj.novelty_update(jnp.zeros_like(previous[0]), previous[0])
        return batch, novelty, seen

    want = jax.jit(relabel)(state)
    rows = N // SHARDS
    specs = (jax.tree_util.tree_map(lambda x: time, want[0]), P("rows"), P("rows"))
    got = on_shards(relabel, (state,), out=specs)
    # relabelled goals are drawn for the rows of the call
    for k in range(SHARDS):
        part = relabel(jax.tree_util.tree_map(lambda x: x[k * rows:(k + 1) * rows], state))
        assert_equal(shard_of(got[0], k, rows, axis=1), shard_of(part[0], 0, rows, axis=1), "her_relabel")
        assert_equal(shard_of(got[1], k, rows), shard_of(part[1], 0, rows), "novelty_update")

    obs = env.observation(env.rollout(0, state, 3)[0])
    expansion = env.expand(obs.states, 16, obs.task_ids)

    def masks(s, i):
        x = env.expand(s, 16, i)
        return rj.schema_masks(x, s.shape[0], 4), rj.prefix_masks(x, x.schema[:, 0], x.binding[:, :1], 0, 16)

    same(masks, (obs.states, obs.task_ids), what="masks")


@case
def lifted():
    table = table_of_blocks()
    env = rj.Env(table, goals=True, max_steps=6)
    state, _ = env.reset(0, N)
    obs = env.observation(env.rollout(0, state, 3)[0])
    templates = rl.lifted_goal_templates(table)

    def match(s, i):
        found = rl.match_first(s, i, templates, capacity=4)
        return found.found, found.binding, found.count, found.template

    same(match, (obs.states, obs.task_ids), what="match_first")

    def relabel(s):
        final, out = env.rollout(0, s, 8)
        previous = jnp.concatenate([s.states[None], out.states[:-1]])
        batch = rl.her_relabel_lifted(out.states, out.outcome != 0, out.task_ids, templates, prev_states=previous,
                                      max_segments=8 * s.env_ids.shape[0])
        return {name: x for name, x in batch._asdict().items() if x is not None and x.ndim}

    # the arrays of each shard are those of a call on its rows: steps by environments, or one entry per segment
    rows = N // SHARDS
    first = jax.tree_util.tree_map(np.asarray, relabel(jax.tree_util.tree_map(lambda x: x[:rows], state)))
    specs = {name: P(None, "rows") if x.ndim > 1 and x.shape[1] == rows else P("rows") for name, x in first.items()}
    got = on_shards(relabel, (state,), out=specs)
    assert_equal({name: np.asarray(x)[tuple(slice(0, size) for size in first[name].shape)]
                  for name, x in got.items()}, first, "her_relabel_lifted")


# ------------------------------------------------------------------------------------------------ searches


def value(batch):
    return jnp.bitwise_count(batch.states).sum(1).astype(jnp.float32)


def searched(kind, **options):
    table = table_of_blocks()
    ids = jnp.arange(8, dtype=jnp.int32) % 2
    whole = rj.BatchSearch(table, kind, searches=8, max_states=300, **options)
    want = whole.result(jax.jit(lambda s: whole.run(s, value, max_steps=30))(whole.init(ids)))
    part = rj.BatchSearch(table, kind, searches=8 // SHARDS, max_states=300, **options)

    def run(i):
        result = part.result(part.run(part.init(i), value, max_steps=30))
        paths = result.paths(16)
        return result.status, result.expanded, result.cost, paths.schema, paths.binding, paths.length

    got = on_shards(run, (ids,))
    paths = want.paths(16)
    assert_equal(got, (want.status, want.expanded, want.cost, paths.schema, paths.binding, paths.length), kind)


@case
def search_best_first():
    searched("gbfs", width=2)


@case
def search_astar():
    searched("astar")


@case
def search_beam():
    searched("beam", width=4)


@case
def lookahead():
    table = table_of_blocks()
    env = rj.Env(table, max_steps=6)
    state, _ = env.reset(0, N)
    obs = env.observation(state)
    whole = rj.IwLookahead(table, searches=N, max_nodes=40)
    part = rj.IwLookahead(table, searches=N // SHARDS, max_nodes=40)

    def run(look):
        def call(s, i):
            trees = look(s, i)
            return trees.parent, trees.schema, trees.binding, trees.count, trees.status

        return call

    want = jax.jit(run(whole))(obs.states, obs.task_ids)
    assert_equal(on_shards(run(part), (obs.states, obs.task_ids)), want, "IwLookahead")


def network(batch):
    """A logit per successor row and a value per state, from the state and the row."""
    logits = (jnp.arange(batch.actions.schema.shape[0]) - batch.actions.offsets[batch.actions.parent]) % 5
    return logits.astype(jnp.float32) / 4, (batch.states.sum(1, dtype=jnp.uint32) % 64).astype(jnp.float32) / 64


@case
def tree_search():
    table = table_of_blocks()
    ids = jnp.arange(8, dtype=jnp.int32) % 2
    env_ids = jnp.arange(8, dtype=jnp.uint32) * 3 + 1
    draws = jnp.arange(8, dtype=jnp.uint32) + 2
    options = dict(simulations=12, max_edges=256, successors=256, result_rows=128)
    whole = rj.TreeSearch(table, searches=8, **options)
    part = rj.TreeSearch(table, searches=8 // SHARDS, **options)
    fields = ("action", "schema", "binding", "value", "raw_value", "simulations", "status", "goal_node", "truncated")

    def run(search, max_steps):
        def call(i, e, d):
            state = search.init(i, seed=jax.random.key(4), env_ids=e, draws=d)
            result = search.result(search.run(state, network, max_steps=max_steps))
            paths = result.paths(4)
            own = tuple(getattr(result, name) for name in fields) + (paths.schema, paths.length)
            return own, (result.offsets, result.policy, result.visits, result.q)

        return call

    rows = (ids, env_ids, draws)
    for max_steps in (13, None):  # a scan and a while loop
        searches, edges = jax.jit(run(whole, max_steps))(*rows)
        got_searches, got_edges = on_shards(run(part, max_steps), rows)
        assert_equal(got_searches, searches, "TreeSearch")
        offsets, *per_edge = (np.asarray(x) for x in edges)
        local, *found = (np.asarray(x).reshape(SHARDS, -1) for x in got_edges)
        each = 8 // SHARDS
        for k in range(SHARDS):
            begin, end = offsets[k * each], offsets[(k + 1) * each]
            assert_equal(local[k], offsets[k * each:(k + 1) * each + 1] - begin, "offsets")
            for want, got in zip(per_edge, found):
                assert_equal(got[k][:end - begin], want[begin:end], "the rows of TreeSearch")
                assert not got[k][end - begin:].any()


# ------------------------------------------------------------------------------------------------ statistics


@case
def episode_stats():
    table = table_of_blocks()
    env = rj.Env(table, max_steps=3, step_reward=-0.1, goal_reward=1.0)
    state, _ = env.reset(0, N)

    def statistics(s):
        _, out = env.rollout(0, s, 12, record_obs=False)
        return rj.EpisodeStats(env.num_instances).update(out)

    want = jax.jit(statistics)(state)

    def part(s):
        return statistics(s).sum("rows")

    m = mesh()
    got = jax.jit(jax.shard_map(part, mesh=m, in_specs=P("rows"), out_specs=P()))(spread(state, m))
    assert_equal((got.table, got.status), (want.table, want.status), "sum")

    def carried(s):
        stats = rj.EpisodeStats(env.num_instances)
        stats = jax.tree_util.tree_map(lambda x: jax.lax.pcast(x, "rows", to="varying"), stats)

        def step(carry, _):
            s, stats = carry
            s, out = env.rollout(0, s, 4, record_obs=False)
            return (s, stats.update(out)), None

        (_, stats), _ = jax.lax.scan(step, (s, stats), None, length=3)
        return stats.sum("rows")

    got = jax.jit(jax.shard_map(carried, mesh=m, in_specs=P("rows"), out_specs=P()))(spread(state, m))
    assert_equal((got.table, got.status), (want.table, want.status), "sum of a carried table")


@case
def episode_stats_carries():
    # tables whose words carry into each other and negative sums: the sum is that of the int64 numbers
    m = mesh()
    rng = np.random.default_rng(0)
    words = rng.integers(0, 2**32, (SHARDS, 2, 3, 4, 2), dtype=np.uint32)
    words[..., 0, 0, 0] = 0xFFFFFFFF
    words[:, 1] = 0xFFFFFFFF  # -1 on every device
    status = np.arange(SHARDS, dtype=np.int32)[::-1, None] % 2  # (the last device's status is 0)

    def part(table, status):
        stats = rj.EpisodeStats(2)
        stats = jax.tree_util.tree_map(lambda x: jax.lax.pcast(x, "rows", to="varying"), stats)
        stats.table, stats.status = stats.table + table[0], stats.status + status[0]
        total = stats.sum("rows")
        return total.table, total.status

    table, status_sum = jax.jit(jax.shard_map(part, mesh=m, in_specs=(P("rows"), P("rows")), out_specs=P()))(
        spread(words, m), spread(status, m))
    want = words.view(np.int64)[..., 0].sum(0)
    assert np.array_equal(np.asarray(table).view(np.int64)[..., 0], want)
    assert np.asarray(status_sum).tolist() == [int(status.max())]


@case
def devices():
    table = table_of_blocks()
    local = jax.local_devices(backend="cpu")
    assert len(local) == 4, local
    with jax.default_device(local[2]):
        env = rj.Env(table, max_steps=5)
    assert env.device == local[2], env.device
    assert rj.Env(table, device="cpu:3").device == local[3]
    with jax.default_device(local[2]):
        state, _ = env.reset(0, N)
        assert state.states.devices() == {local[2]}
        assert env.step(1, state)[0].states.devices() == {local[2]}


# ------------------------------------------------------------------------------------------------ several processes


def training(env, mesh, updates=3):
    """A training loop over the rows of all devices: ``run(params, state) -> (params, state, table of the episodes)``,
    where ``state`` holds the global batch, split over the mesh."""

    def update(params, state):
        def policy(obs, key):
            return jnp.where(obs.count > 0, (obs.states[:, 0] % 5).astype(jnp.int32) % jnp.maximum(obs.count, 1), 0), {}

        state, out = env.rollout(0, state, 8, policy)

        def loss(w):
            error = (w * out.count.astype(jnp.float32) - out.reward) ** 2
            return jax.lax.pmean(error.mean(), "rows")

        grads = jax.grad(loss)(params)
        table = rj.EpisodeStats(env.num_instances).update(out).sum("rows").table
        return params - 0.01 * grads, state, table

    step = jax.jit(jax.shard_map(update, mesh=mesh, in_specs=(P(), P("rows")), out_specs=(P(), P("rows"), P())))

    def run(params, state):
        total = 0
        for _ in range(updates):
            params, state, table = step(params, state)
            total = total + np.asarray(table).view(np.int64)[..., 0]
        return params, state, total

    return run


def distributed(process, port):
    """Two processes of two devices each, against one device with the whole batch."""
    jax.distributed.initialize(coordinator_address=f"127.0.0.1:{port}", num_processes=2, process_id=process,
                               initialization_timeout=60)
    assert jax.process_count() == 2 and len(jax.devices()) == SHARDS and len(jax.local_devices()) == 2
    env = rj.Env(table_of_blocks(), max_steps=5, step_reward=-0.1)
    assert env.device in jax.local_devices()
    mesh = jax.make_mesh((SHARDS,), ("rows",))
    rows = N // 2
    state, _ = env.reset(0, rows, first_env=process * rows)
    whole = jax.tree_util.tree_map(
        lambda x: jax.make_array_from_process_local_data(NamedSharding(mesh, P("rows")), np.asarray(x)), state)
    params, whole, table = training(env, mesh)(np.zeros((), np.float32), whole)

    # one device with all rows, in this process
    alone = jax.sharding.Mesh(np.asarray(jax.local_devices()[:1]), ("rows",))
    state, _ = env.reset(0, N)
    want_params, want_state, want_table = training(env, alone)(np.zeros((), np.float32), state)
    assert_equal(np.asarray(table), np.asarray(want_table), "statistics")
    assert np.asarray(table)[..., 0].sum() > 0, "no episode ended"
    assert abs(float(want_params)) > 1e-4, want_params
    assert np.allclose(np.asarray(params.addressable_data(0)), np.asarray(want_params), rtol=1e-6, atol=0)
    for got, want in zip(jax.tree_util.tree_leaves(whole), jax.tree_util.tree_leaves(want_state)):
        assert got.shape == want.shape
        for shard in got.addressable_shards:
            assert_equal(np.asarray(shard.data), np.asarray(want)[shard.index], "state")
    jax.distributed.shutdown()


@case
def one_process_training():
    env = rj.Env(table_of_blocks(), max_steps=5, step_reward=-0.1)
    state, _ = env.reset(0, N)
    m = mesh()
    params, final, table = training(env, m)(spread(jnp.zeros((), jnp.float32), m, P()), spread(state, m))
    alone = jax.sharding.Mesh(np.asarray(jax.devices()[:1]), ("rows",))
    want_params, want_final, want_table = training(env, alone)(jnp.zeros((), jnp.float32), state)
    assert_equal((final, table), (want_final, want_table), "training")
    assert np.asarray(table)[..., 0].sum() > 0, "no episode ended"
    assert abs(float(want_params)) > 1e-4, want_params
    assert np.allclose(np.asarray(params), np.asarray(want_params), rtol=1e-6, atol=0)


def gpu_compile():
    """Compiles, without running, loops for two GPUs that XLA only pretends to have: rollouts without and with an
    encoder, and searches."""
    jax.config.update("jax_mock_gpu_topology", "1x2x1")
    assert len(jax.devices()) == 2, jax.devices()
    table = table_of_blocks()
    mesh = jax.make_mesh((2,), ("rows",))
    rows = NamedSharding(mesh, P("rows"))

    def compiled(function, shapes, call):
        wrapped = jax.jit(jax.shard_map(function, mesh=mesh, in_specs=P("rows"), out_specs=P("rows")))
        shapes = jax.tree_util.tree_map(lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype, sharding=rows), shapes)
        text = wrapped.lower(shapes).compile().as_text()
        assert call in text, (call, text)

    encoder = encoding.FlatRelationEncoder(table)
    for options in ({}, dict(observation=encoder, obs_capacities=dict(entities=1 << 11, args=1 << 13))):
        env = rj.Env(table, device="cuda", max_steps=5, **options)

        def stepped(s):
            state, out = env.rollout(0, s, 8)
            return state, () if out.obs is None else out.obs.device_sizes

        compiled(stepped, jax.eval_shape(lambda: env.reset(0, N)[0]), "mymyr_env_step")

    search = rj.BatchSearch(table, "gbfs", device="cuda", searches=4, max_states=100)

    def searched(ids):
        return search.result(search.run(search.init(ids), value, max_steps=4)).status

    compiled(searched, jax.ShapeDtypeStruct((8,), jnp.int32), "mymyr_search_advance")


if __name__ == "__main__":
    if sys.argv[1] == "gpu_compile":
        gpu_compile()
        print("passed gpu_compile", flush=True)
    elif sys.argv[1] == "distributed":
        distributed(int(sys.argv[2]), int(sys.argv[3]))
        print("passed distributed", flush=True)
    else:
        for name in sys.argv[1:]:
            CASES[name]()
            print("passed", name, flush=True)
