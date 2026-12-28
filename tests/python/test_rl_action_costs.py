"""The costs of actions (rl.action_costs, rl.expand(..., costs=True)): the costs of the transitions in the state spaces
of the instances and the step costs of the environments, for every framework and device."""

import functools

import numpy as np
import pytest

import mymyr
from mymyr import rl
from conftest import cuda_graph
from test_rl_costs import LAKES, ON_HOST, TABLES, edges, lake_task, toll_table

pytestmark = pytest.mark.skipif(not hasattr(mymyr, "Domain"), reason="built without the loki front end")

BACKENDS = ["numpy", "torch-cpu", "torch-cuda", "jax-cpu", "jax-cuda"]


def as_given(backend, x):
    """The NumPy array ``x`` in the framework and on the device of ``backend``, 64-bit words as the framework takes
    them."""
    if backend == "numpy":
        return x
    framework, device = backend.split("-")
    if framework == "torch":
        torch = pytest.importorskip("torch")
        if device == "cuda" and not torch.cuda.is_available():
            pytest.skip("no CUDA device")
        x = x.view(np.int64) if x.dtype == np.uint64 else x
        return torch.as_tensor(np.array(x), device=device)
    jax = pytest.importorskip("jax")
    if device == "cuda" and not any(d.platform == "gpu" for d in jax.devices()):
        pytest.skip("no CUDA device in JAX (set JAX_PLATFORMS to include cuda)")
    x = np.ascontiguousarray(x).view(np.uint32) if x.dtype == np.uint64 else x
    return jax.device_put(np.array(x), jax.devices("gpu" if device == "cuda" else "cpu")[0])


def host(x):
    if hasattr(x, "detach"):
        x = x.detach().cpu().numpy()
    return np.asarray(x)


@functools.cache
def batches(name):
    """Batches of (states, task ids) of a table of TABLES: the initial states and states a few actions away."""
    table = TABLES[name]()
    ids = np.arange(len(table), dtype=np.int32)
    states = rl.initial_states(table, ids)
    out = []
    for _ in range(3):
        out.append((states, ids))
        x = rl.expand(table, states, ids)
        keep = np.linspace(0, len(x.parent) - 1, 24).astype(np.int64)  # of every instance
        ids, states = ids[x.parent[keep]], x.succ[keep]
    return out


def transition_costs(name, states, ids, x):
    """The cost of the transition of each row of the expansion ``x`` in the state space of its instance."""
    spaces = edges(name)
    offsets, parent = host(x.offsets), host(x.parent)
    return np.float32([spaces.cost(ids[p], states[p], j - offsets[p]) for j, p in enumerate(parent)])


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("name", list(TABLES))
def test_expansions_have_the_costs_of_their_transitions(name, backend):
    table = TABLES[name]()
    for states, ids in batches(name):
        given, task_ids = as_given(backend, states), as_given(backend, ids)
        x = rl.expand(table, given, task_ids, costs=True, k=8)
        plain = rl.expand(table, given, task_ids, k=8)
        assert plain.cost is None and plain.padded.cost is None
        for field in ("succ", "parent", "schema", "binding", "offsets"):  # nothing else changes
            np.testing.assert_array_equal(host(getattr(x, field)), host(getattr(plain, field)), err_msg=field)
        want = transition_costs(name, states, ids, x)
        cost = host(x.cost)
        assert cost.dtype == np.float32 and np.isfinite(cost).all()
        np.testing.assert_array_equal(cost, want)
        padded, mask = host(x.padded.cost), host(x.padded.mask)
        assert padded.dtype == np.float32 and padded.shape == mask.shape
        np.testing.assert_array_equal(padded[mask], want)
        assert (padded[~mask] == 0).all()
        np.testing.assert_array_equal(host(x.pad(5).cost)[host(x.pad(5).mask)], host(x.cost)[host(
            x.pad(5).index)[host(x.pad(5).mask)]])
        flat = rl.action_costs(table, given, x.schema, x.binding, task_ids, parent=x.parent)
        assert type(flat) is type(given) or backend == "numpy"
        np.testing.assert_array_equal(host(flat), want)
        rows = rl.action_costs(table, given, x.padded.schema, x.padded.binding, task_ids)
        np.testing.assert_array_equal(host(rows), padded)


@pytest.mark.parametrize("backend", ["pool", "torch-cpu", "torch-cuda", "jax-cpu", "jax-cuda"])
@pytest.mark.parametrize("name", list(TABLES))
def test_the_costs_are_the_environments_step_costs(name, backend):
    """Each environment takes an action whose cost the expansion of its state gave."""
    table = TABLES[name]()
    n, options = 16, dict(seed=3, max_steps=6, costs=True)
    state = None
    if backend == "pool":
        env = rl.CpuEnvPool(table, n, **options)
        current = env.reset()
    elif backend.startswith("torch"):
        as_given(backend, np.zeros(1))  # skips
        rt = pytest.importorskip("mymyr.rl.torch")
        env = rt.BatchedEnv(table, n, device=backend.split("-")[1], **options)
    else:
        as_given(backend, np.zeros(1))
        from mymyr.rl.jax import Env

        env = Env(table, device=backend.split("-")[1], **{k: v for k, v in options.items() if k != "seed"})
        key = 3
        state, _ = env.reset(key, n)
    for t in range(8):
        if backend == "pool":
            order = np.argsort(current.env_ids)
            states, ids = current.states[order], current.task_ids[order]
        elif backend.startswith("torch"):
            states, ids = env.states.clone(), env.task_ids.clone()
        else:
            states, ids = state.states, state.task_ids
        x = rl.expand(table, states, ids, costs=True)
        offsets, cost = host(x.offsets), host(x.cost)
        count = offsets[1:] - offsets[:-1]
        action = (np.arange(n) + t) % np.maximum(count, 1)
        want = np.where(count > 0, cost[np.minimum(offsets[:-1] + action, len(cost) - 1)], 0)
        if backend == "pool":
            current = env.step(np.arange(n), np.ascontiguousarray(action.astype(np.int64)))
            got = host(current.cost)[np.argsort(current.env_ids)]
        elif backend.startswith("torch"):
            got = host(env.step(env.states.new_tensor(action)).cost)
        else:
            state, *_, info = env.step(key, state, as_given(backend, action.astype(np.int32)))
            got = host(info["cost"])
        np.testing.assert_array_equal(got, want.astype(np.float32), err_msg=f"step {t}")


@pytest.mark.parametrize("name", ["sum", "conditional", "fluent", "metric"])
def test_a_task_with_lazy_atom_slots_has_costs(name):
    """The costs of its actions are those of the same task with dense slots."""
    dense, lazy = (lake_task(5, [1, 3], name, *LAKES[name], atoms=atoms) for atoms in ("dense", "lazy"))
    a, b = dense.initial_state, lazy.initial_state
    for _ in range(4):
        x, y = rl.expand(dense, [a], costs=True), rl.expand(lazy, [b], costs=True)
        assert [str(x.action(j)) for j in range(len(x.cost))] == [str(y.action(j)) for j in range(len(y.cost))]
        np.testing.assert_array_equal(x.cost, y.cost)
        a, b = dense.successors(a)[-1][1], lazy.successors(b)[-1][1]


def test_unit_tasks_cost_one_per_action():
    table = TABLES["unit"]()
    x = rl.expand(table, rl.initial_states(table, np.arange(len(table), dtype=np.int32)),
                  np.arange(len(table), dtype=np.int32), costs=True)
    assert len(x.cost) and (x.cost == 1).all()


@pytest.mark.parametrize("backend", BACKENDS)
def test_dropped_noops_keep_costs_beside_their_actions(backend):
    """Flying to the place where one is changes nothing and costs something all the same."""
    domain = mymyr.Domain.from_string("""(define (domain hops)
      (:requirements :strips :typing :action-costs)
      (:types place)
      (:predicates (at ?p - place))
      (:functions (far ?a ?b - place) - number (total-cost) - number)
      (:action fly :parameters (?a ?b - place) :precondition (at ?a)
        :effect (and (at ?b) (not (at ?a)) (increase (total-cost) (far ?a ?b)))))""")
    far = " ".join(f"(= (far l{a} l{b}) {1 + 3 * a + b})" for a in range(3) for b in range(3))
    task = mymyr.Task(domain.instantiate_string(
        "(define (problem p) (:domain hops) (:objects l0 l1 l2 - place)"
        f" (:init (at l1) (= (total-cost) 0) {far}) (:goal (at l2)) (:metric minimize (total-cost)))"), atoms="dense")
    states = as_given(backend, np.asarray(task.encode([task.initial_state])))
    full = rl.expand(task, states, costs=True)
    x = rl.expand(task, states, costs=True, drop_noops=True)
    assert len(host(x.cost)) == len(host(full.cost)) - 1
    np.testing.assert_array_equal(host(x.cost), host(full.cost)[host(x.index)])
    assert sorted(host(full.cost).tolist()) == [4, 5, 6]


@pytest.mark.parametrize("effect", ["static", "conditional"])
def test_actions_without_a_cost_are_no_rows(effect):
    table = toll_table(effect)
    ids = np.arange(2, dtype=np.int32)
    x = rl.expand(table, rl.initial_states(table, ids), ids, costs=True)
    assert np.array_equal(x.counts, [2, 2]) and np.isfinite(x.cost).all()


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("name", ["suite", "fluent"])
def test_padding_and_actions_an_instance_does_not_have(name, backend):
    table = TABLES[name]()
    states, ids = batches(name)[0]
    x = rl.expand(table, states, ids, costs=True)
    schema, binding, parent = (np.array(a[:8]) for a in (x.schema, x.binding, x.parent))
    want = np.array(x.cost[:8])
    padding = {1: ("schema", -1), 2: ("parent", -1)}
    wrong = {3: ("schema", 99), 4: ("parent", len(states)), 5: ("binding", 99), 6: ("binding", -1)}
    arrays = dict(schema=schema, binding=binding, parent=parent)

    def call():
        given = {k: as_given(backend, v) for k, v in arrays.items()}
        return rl.action_costs(table, as_given(backend, states), given["schema"], given["binding"],
                               as_given(backend, ids), parent=given["parent"])

    for i, (field, value) in padding.items():
        arrays[field][i] = value
        want[i] = 0
    np.testing.assert_array_equal(host(call()), want)
    for i, (field, value) in wrong.items():
        arrays[field][i] = value
        want[i] = np.nan
    if cuda(backend):
        np.testing.assert_array_equal(host(call()), want)
        return
    with pytest.raises(ValueError, match="mymyr: action costs: action 3"):
        call()
    if backend == "jax-cpu":  # a compiled function marks them instead
        import jax

        given = {k: as_given(backend, v) for k, v in arrays.items()}
        out = jax.jit(lambda s, a, b, i, p: rl.action_costs(table, s, a, b, i, parent=p))(
            as_given(backend, states), given["schema"], given["binding"], as_given(backend, ids), given["parent"])
        np.testing.assert_array_equal(np.asarray(out), want)


def test_arguments_are_checked():
    table = TABLES["suite"]()
    states, ids = batches("suite")[0]
    x = rl.expand(table, states, ids)
    with pytest.raises(ValueError, match="needs task ids"):
        rl.action_costs(table, states, x.schema, x.binding, parent=x.parent)
    with pytest.raises(ValueError, match="'binding'"):
        rl.action_costs(table, states, x.schema, x.binding[1:], ids, parent=x.parent)
    with pytest.raises(ValueError, match="one row per state"):
        rl.action_costs(table, states, x.schema, x.binding, ids)
    with pytest.raises(TypeError, match="integers"):
        rl.action_costs(table, states, x.schema.astype(np.float32), x.binding, ids, parent=x.parent)
    empty = rl.action_costs(table, states, x.schema[:0], x.binding[:0], ids, parent=x.parent[:0])
    assert empty.shape == (0,) and empty.dtype == np.float32


@pytest.mark.parametrize("backend", BACKENDS)
def test_objectives_without_step_costs_are_refused_with_costs_only(backend):
    task = lake_task(5, [1], "max", "(increase (level) 1)", "", "(:metric maximize (level))")
    states = as_given(backend, np.asarray(task.encode([task.initial_state])))
    x = rl.expand(task, states)
    with pytest.raises(ValueError, match=r"\(:metric maximize \(level\)\)"):
        rl.expand(task, states, costs=True)
    with pytest.raises(ValueError, match=r"\(:metric maximize \(level\)\)"):
        rl.action_costs(task, states, x.schema, x.binding, parent=x.parent)


# the schemas of the lake domains (go: 0, dry: 1) whose costs depend on the state
STATE_DEPENDENT = {"static": (), "conditional": (0,), "fluent": (0,), "metric": (0, 1)}


def elsewhere(name):
    """The actions of the expansion of a batch, each asked for in another state of its instance, where some are not
    applicable: (states, ids, schema, binding, parent) and the costs that the calls give."""
    table = TABLES[name]()
    states, ids = batches(name)[1]
    x = rl.expand(table, states, ids, costs=True)
    other = np.arange(len(states))  # per state the next one of its instance
    for i in np.unique(ids):
        at = np.flatnonzero(ids == i)
        other[at] = np.roll(at, -1)
    parent = other[x.parent].astype(np.int32)
    applicable = rl.is_applicable(table, states[parent], x.schema, x.binding, ids[parent])
    cost_in = {(int(p), int(s), tuple(b.tolist())): c for p, s, b, c in zip(x.parent, x.schema, x.binding, x.cost)}
    dependent = np.isin(x.schema, STATE_DEPENDENT[name])
    want = np.float32([cost_in[int(p), int(s), tuple(b.tolist())] if ok else np.nan if depends else own
                       for p, s, b, ok, depends, own in
                       zip(parent, x.schema, x.binding, applicable, dependent, x.cost)])
    assert applicable.any() and not applicable.all()
    assert set(x.schema[dependent & ~applicable].tolist()) == set(STATE_DEPENDENT[name])
    return (states, ids, np.array(x.schema), np.array(x.binding), parent), want


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("name", list(STATE_DEPENDENT))
def test_actions_that_are_not_applicable_raise_nothing(name, backend):
    """Where the cost depends on the action alone they have it, and where it depends on the state NaN."""
    table = TABLES[name]()
    arrays, want = elsewhere(name)

    def call(states, ids, schema, binding, parent):
        return rl.action_costs(table, states, schema, binding, ids, parent=parent)

    given = [as_given(backend, a) for a in arrays]
    np.testing.assert_array_equal(host(call(*given)), want)
    if backend.startswith("jax"):
        import jax

        np.testing.assert_array_equal(np.asarray(jax.jit(call)(*given)), want)


@pytest.mark.parametrize("backend", BACKENDS)
def test_an_overflow_while_dropping_noops_has_no_costs(backend):
    """Its rows are unspecified, some of them actions that are not applicable in their states: every cost is NaN, and
    a capacity that holds the rows gives the costs."""
    domain = mymyr.Domain.from_string("""(define (domain hops)
      (:requirements :strips :typing :action-costs :conditional-effects)
      (:types place)
      (:predicates (at ?p - place) (wet ?p - place) (road ?a ?b - place))
      (:functions (far ?a ?b - place) - number (total-cost) - number)
      (:action fly :parameters (?a ?b - place) :precondition (and (at ?a) (road ?a ?b))
        :effect (and (at ?b) (not (at ?a)) (when (wet ?b) (increase (total-cost) 2))
                     (increase (total-cost) (far ?a ?b))))
      (:action soak :parameters (?a - place) :precondition (at ?a)
        :effect (and (wet ?a) (increase (total-cost) 1))))""")
    far = " ".join(f"(= (far l{a} l{b}) {1 + 3 * a + b}) (road l{a} l{b})" for a in range(6) for b in range(6))
    task = mymyr.Task(domain.instantiate_string(
        f"(define (problem p) (:domain hops) (:objects {' '.join(f'l{i}' for i in range(6))} - place)"
        f" (:init (at l1) (wet l1) (= (total-cost) 0) {far}) (:goal (at l2)) (:metric minimize (total-cost)))"),
        atoms="dense")
    rows = np.asarray(task.encode([task.initial_state]))
    for _ in range(2):
        rows = np.concatenate([rows, rl.expand(task, rows).succ])
    states = as_given(backend, rows[:40])
    full = rl.expand(task, states, costs=True, noops=True)
    generated = len(host(full.cost))
    assert host(full.noop).any()
    pools = (None,) if cuda(backend) else (None, rl.ThreadPool(4))
    for pool in pools:
        for capacity in range(generated - 1, -1, -1 if backend == "numpy" else -7):
            x = rl.expand(task, states, costs=True, drop_noops=True, capacity=capacity, pool=pool, k=64)
            assert x.overflow
            assert len(host(x.cost)) == capacity and np.isnan(host(x.cost)).all()
            assert np.isnan(host(x.padded.cost)[host(x.padded.mask)]).all()
        x = rl.expand(task, states, costs=True, drop_noops=True, capacity=generated, pool=pool)
        assert not x.overflow
        of_full = host(full.offsets)[host(x.parent)] + host(x.index)  # each kept row's place before the drop
        np.testing.assert_array_equal(host(x.cost), host(full.cost)[of_full])


@pytest.mark.parametrize("name", ["suite", "static", "conditional", "fluent", "metric"])
def test_the_members_of_a_pool_share_the_costs(name):
    table = TABLES[name]()
    states, ids = batches(name)[1]
    states, ids = np.tile(states, (64, 1)), np.tile(ids, 64)  # enough actions to be split
    one = rl.expand(table, states, ids, costs=True)
    assert len(one.cost) > 4096
    for options in (dict(pool=rl.ThreadPool(4)), dict(threads=3)):
        x = rl.expand(table, states, ids, costs=True, **options)
        np.testing.assert_array_equal(x.cost.view(np.uint32), one.cost.view(np.uint32))


@pytest.mark.parametrize("name", ["static", "conditional"])
def test_the_members_of_a_pool_share_the_costs_of_a_lazy_task(name):
    task = lake_task(5, [1, 3], name, *LAKES[name], atoms="lazy")
    states = [task.initial_state, *(s for _, s in task.successors(task.initial_state))] * 500
    one = rl.expand(task, states, costs=True)
    x = rl.expand(task, states, costs=True, pool=rl.ThreadPool(4))
    assert len(one.cost) > 4096
    np.testing.assert_array_equal(x.cost, one.cost)


@pytest.mark.parametrize("x64", [False, True])
def test_jax_actions_beyond_int32_stay_outside_their_instance(x64):
    """They are not the actions that their low 32 bits name."""
    jax = pytest.importorskip("jax")
    table = TABLES["static"]()
    states, ids = batches("static")[0]
    x = rl.expand(table, states, ids, costs=True)
    actions = dict(schema=x.schema, binding=x.binding, parent=x.parent)
    given, task_ids = as_given("jax-cpu", states), as_given("jax-cpu", ids)
    want = np.array(x.cost)
    want[0] = np.nan
    for name, dtype, add in [(n, d, a) for n in actions for d, a in ((np.int64, 2**32), (np.uint64, 2**32))] + [
            ("schema", np.uint32, 2**32 - 1)]:
        wide = {k: np.array(v) for k, v in actions.items()}
        wide[name] = wide[name].astype(dtype)
        wide[name].flat[0] = add if dtype == np.uint32 else wide[name].flat[0] + dtype(add)
        with jax.enable_x64(x64):
            arrays = {k: jax.numpy.asarray(v) if x64 else v for k, v in wide.items()}
            if x64:  # arrays of JAX, traced
                out = jax.jit(lambda s, i, a: rl.action_costs(table, s, a["schema"], a["binding"], i,
                                                              parent=a["parent"]))(given, task_ids, arrays)
            else:  # NumPy arrays in a compiled function, which JAX has not narrowed
                out = jax.jit(lambda s, i: rl.action_costs(table, s, arrays["schema"], arrays["binding"], i,
                                                           parent=arrays["parent"]))(given, task_ids)
            np.testing.assert_array_equal(np.asarray(out), want, err_msg=f"{name} {dtype.__name__}")


def test_the_first_costs_on_a_device_are_uploaded_in_any_mode():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("no CUDA device")
    table = rl.TaskTable(TABLES["static"]().tasks)  # (nothing of it is on the device yet)
    states, ids = batches("static")[1]
    x = rl.expand(table, states, ids, costs=True)
    given = [as_given("torch-cuda", a) for a in (states, x.schema, x.binding, ids, x.parent)]
    before = cuda_module().sync_count()
    with cuda_module().sync_debug_mode("error"):
        out = rl.action_costs(table, *given[:4], parent=given[4])
    assert cuda_module().sync_count() > before
    np.testing.assert_array_equal(host(out), x.cost)


# ------------------------------------------------------------------------------------------------ traces and graphs


def cuda(backend):
    return backend.endswith("-cuda")


def cuda_module():
    import mymyr.cuda

    return mymyr.cuda


def torch_batch(name, device):
    torch = pytest.importorskip("torch")
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("no CUDA device")
    states, ids = batches(name)[1]
    return torch, as_given(f"torch-{device}", states), as_given(f"torch-{device}", ids)


@pytest.mark.needs_gil  # torch.compile
@pytest.mark.torch_compile
@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("name", ["suite", "fluent"])
def test_costs_under_torch_compile(name, device):
    torch, states, ids = torch_batch(name, device)
    rt = pytest.importorskip("mymyr.rl.torch")
    from mymyr.rl.torch import _rows as ops

    table = TABLES[name]()
    handle = rt.register(table)
    x = rl.expand(table, states, ids, costs=True, k=8)

    def costs(states, schema, binding, ids, parent):
        flat = ops.action_costs(handle, states, schema, binding, ids, parent)
        return flat, rl.action_costs(table, states, schema, binding, ids, parent=parent)

    torch._dynamo.reset()
    compiled = torch.compile(costs, fullgraph=True, backend="aot_eager")
    for out in compiled(states, x.schema, x.binding, ids, x.parent):
        assert torch.equal(out, x.cost)
    padded = torch.compile(lambda s, a, b, i: rl.action_costs(table, s, a, b, i), fullgraph=True, backend="aot_eager")
    assert torch.equal(padded(states, x.padded.schema, x.padded.binding, ids), x.padded.cost)


@pytest.mark.needs_gil  # torch.func.vmap
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_costs_under_torch_vmap(device):
    torch, states, ids = torch_batch("suite", device)
    table = TABLES["suite"]()
    x = rl.expand(table, states, ids, costs=True, k=8)
    schema, binding = x.padded.schema, x.padded.binding
    mapped = torch.func.vmap(lambda a, b: rl.action_costs(table, states, a, b, ids), in_dims=(1, 1), out_dims=1)
    assert torch.equal(mapped(schema, binding), x.padded.cost)


@pytest.mark.parametrize("name", ["suite", "static", "fluent"])
def test_costs_in_a_cuda_graph(name):
    """A graph of the call reads the arrays at each replay."""
    torch, states, ids = torch_batch(name, "cuda")
    table = TABLES[name]()
    x = rl.expand(table, states, ids, costs=True)
    states, ids = states.clone(), ids.clone()
    schema, binding, parent = x.schema.clone(), x.binding.clone(), x.parent.clone()
    want = x.cost.clone()
    stream = torch.cuda.Stream()
    graph = torch.cuda.CUDAGraph()
    if name in ON_HOST:
        with pytest.raises(ValueError, match="mymyr: action costs: costs that depend on the state"):
            with cuda_graph(graph, stream=stream):
                states.add_(0)  # (a graph without work warns)
                rl.action_costs(table, states, schema, binding, ids, parent=parent)
        return
    with cuda_module().sync_debug_mode("error"):
        with cuda_graph(graph, stream=stream):
            out = rl.action_costs(table, states, schema, binding, ids, parent=parent)
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(out, want)
        parent[::2] = -1
        graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(out, torch.where(parent < 0, 0.0, want))


def test_an_expansion_and_its_costs_are_one_cuda_graph():
    torch, states, ids = torch_batch("static", "cuda")
    rt = pytest.importorskip("mymyr.rl.torch")
    table = TABLES["static"]()
    handle = rt.register(table)
    capacity = 512
    states = states.clone()
    stream = torch.cuda.Stream()
    graph = torch.cuda.CUDAGraph()

    def call():
        parent, schema, binding = rt.expand_flat(handle, states, ids, capacity)[1:4]
        return parent, rl.action_costs(table, states, schema, binding, ids, parent=parent)

    with torch.cuda.stream(stream):
        for _ in range(2):  # warm-up: the expansion's workspace and the first upload
            call()
    stream.synchronize()
    with cuda_module().sync_debug_mode("error"):
        with cuda_graph(graph, stream=stream):
            parent, out = call()
        states.copy_(states[torch.arange(len(states), device="cuda") // 3 * 3])  # (rows of the same instances)
        graph.replay()
    torch.cuda.synchronize()
    want = rl.expand(table, states, ids, costs=True).cost
    used = parent >= 0
    assert torch.equal(out[used], want) and not out[~used].any()


@pytest.mark.parametrize("name", ["suite", "mixed", "fluent"])
def test_costs_wait_only_for_the_host(name):
    """A table whose costs the device evaluates waits for nothing after its upload."""
    torch, states, ids = torch_batch(name, "cuda")
    table = TABLES[name]()
    x = rl.expand(table, states, ids, costs=True)
    with cuda_module().sync_debug_mode("error"):
        if name in ON_HOST:
            with pytest.raises(RuntimeError, match="depend on the state"):
                rl.action_costs(table, states, x.schema, x.binding, ids, parent=x.parent)
            return
        out = rl.action_costs(table, states, x.schema, x.binding, ids, parent=x.parent)
    assert torch.equal(out, x.cost)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("name", ["suite", "static", "fluent", "metric"])
def test_costs_under_jax_jit_vmap_and_scan(name, device):
    backend = f"jax-{device}"
    states, ids = batches(name)[1]
    given, task_ids = as_given(backend, states), as_given(backend, ids)
    import jax
    import jax.numpy as jnp
    from mymyr.rl import jax as rj

    table = TABLES[name]()
    capacity = 512

    def costs(states, ids):
        flat = rj.expand_flat(table, states, ids, capacity=capacity, device=device)
        return rl.action_costs(table, states, flat.schema, flat.binding, ids, parent=flat.parent), flat.parent

    cost, parent = jax.jit(costs)(given, task_ids)
    used = np.asarray(parent) >= 0
    x = rl.expand(table, given, task_ids, costs=True)
    np.testing.assert_array_equal(np.asarray(cost)[used], np.asarray(x.cost))
    assert not np.asarray(cost)[~used].any()
    padded = rj.expand(table, given, 8, task_ids, capacity=capacity, device=device)
    rows = jax.jit(lambda s, a, b, i: rl.action_costs(table, s, a, b, i))(given, padded.schema, padded.binding, task_ids)
    mapped = jax.vmap(lambda a, b: rl.action_costs(table, given, a, b, task_ids), in_axes=1, out_axes=1)(
        padded.schema, padded.binding)
    np.testing.assert_array_equal(np.asarray(mapped), np.asarray(rows))
    np.testing.assert_array_equal(np.asarray(rows)[np.asarray(padded.mask)], np.asarray(x.cost))

    def body(carry, column):
        schema, binding = column
        return carry + rl.action_costs(table, given, schema, binding, task_ids), None

    total, _ = jax.lax.scan(body, jnp.zeros(len(states), jnp.float32),
                            (padded.schema.T, jnp.swapaxes(padded.binding, 0, 1)))
    np.testing.assert_allclose(np.asarray(total), np.asarray(rows).sum(1), rtol=1e-6)
