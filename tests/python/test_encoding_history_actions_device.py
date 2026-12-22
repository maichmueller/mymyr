"""History steps that carry an action (``history_actions``) and the order of the steps (``history_order``) on the device:
the device batch and the torch op equal the host encoder for literal and action steps, steps of actions alone, rows of
different step counts and the newest steps; invalid actions are invalid input; the device stream holds history steps
(literal and action ones) that rows are appended with, flushed, captured and replayed under a CUDA graph; device
collation concatenates the history of its batches; and the steps of the actions an environment takes are built on the
device.

The tests run only when a GPU is made visible explicitly (conftest.py hides GPUs by default), e.g.

    env CUDA_VISIBLE_DEVICES=0 .venv-rl/bin/python -m pytest tests/python/test_encoding_history_actions_device.py
"""

import random

import numpy as np
import pytest

import mymyr
from mymyr import encoding, rl
from conftest import ROOT, cuda_graph, no_host_waits, text_task
from test_encoding_history_actions import BLOCKS, LIGHTS, LIGHTS_PROBLEM, walked_histories
from encoding_options import UNDIVIDED

torch = pytest.importorskip("torch")

PDDL = ROOT / "tests/data/pddl"
OPTION_SETS = {
    "actions": {"history_actions": True},
    "actions_targets_order": {"history_actions": True, "history_order": True, "targets": ("goal", "history"),
                              **UNDIVIDED},
    "actions_divided_goals": {"history_actions": True, "history_order": True, "targets": ("goal", "history")},
    "order_of_literal_steps": {"history_order": True, "targets": ("history",)},
    "newest_relation_major_int64": {"history_actions": True, "history_order": True, "history_max_steps": 2,
                                    "layout": "relation", "index_dtype": "int64", "targets": ("history",)},
    "arity0_virtual": {"history_actions": True, "history_order": True, "nullary": "arity0",
                       "predicate_virtual_nodes": True, "targets": ("history",)},
}


def gpu():
    if not torch.cuda.is_available():
        pytest.skip("no visible CUDA device (set CUDA_VISIBLE_DEVICES)")
    try:
        import mymyr.cuda as mc
    except ImportError:
        pytest.skip("mymyr was built without the CUDA backend")
    if not mc.available():
        pytest.skip("mymyr sees no CUDA device")
    return torch.device("cuda", 0)


def on(dev, x):
    """A NumPy array (or None) as a tensor on ``dev`` (u64 words as int64)."""
    if x is None:
        return None
    x = np.ascontiguousarray(x)
    return torch.from_numpy(x.view(np.int64) if x.dtype == np.uint64 else x).to(dev)


def on_all(dev, arrays):
    return None if arrays is None else tuple(on(dev, x) for x in arrays)


class Case:
    """Rows of the walks of one task or a table of tasks, each with the steps that led to it (walked_histories)."""

    def __init__(self, source, tasks, seed=7, rows=9, steps=5):
        rng = random.Random(seed)
        self.source, self.table = source, rl.as_table(source)
        words, ids, self.steps = [], [], []
        for index, task in enumerate(tasks):
            states, history = walked_histories(task, rng, rows, steps)
            raw = np.asarray(task.encode(states))
            padded = np.zeros((len(states), self.table.words), np.uint64)
            padded[:, : raw.shape[1]] = raw
            words.append(padded)
            ids += [index] * len(states)
            self.steps += history
        self.rows = np.ascontiguousarray(np.concatenate(words))
        self.ids = np.asarray(ids, np.int32) if len(tasks) > 1 else None

    @property
    def n(self):
        return len(self.rows)

    def history(self, encoder, rows=slice(None), literals=True):
        """The history argument of the rows (a slice): with the steps' actions iff the encoder has history_actions;
        without literals: the steps' actions alone (no masks)."""
        actions = encoder.options["history_actions"]
        steps = [[(dt, lits if literals else [], action) if actions else (dt, lits) for dt, lits, action in row]
                 for row in self.steps[rows]]
        ids = None if self.ids is None else self.ids[rows]
        history = encoding.history_masks(encoder, steps, ids)
        if actions and len(history) < 8:  # no row has a step: no triple to name the form
            history = (*history[:4], *(history[4:] or (None, None)), np.full(history[2].shape, -1, np.int32),
                       np.full((*history[2].shape, self.table.label_width), -1, np.int32))
        if not literals:
            history = (None, None, history[2], history[3], None, None, *history[6:])
        return history

    def ids_of(self, rows=slice(None)):
        return None if self.ids is None else self.ids[rows]


@pytest.fixture(scope="module")
def cases():
    out = {"blocks": Case(text_task(BLOCKS), [text_task(BLOCKS)])}
    phil = text_task("philosophers__p03-phil4")
    out["philosophers"] = Case(phil, [phil], seed=3)
    if hasattr(mymyr, "Domain"):
        blocks = [mymyr.Task.from_pddl(PDDL / "blocks/domain.pddl", PDDL / f"blocks/{p}.pddl", atoms="dense")
                  for p in ("probBLOCKS-8-0", "smedium")]
        out["blocks_table"] = Case(rl.TaskTable(blocks), blocks, seed=11)
        lights = mymyr.Task(mymyr.Domain.from_string(LIGHTS).instantiate_string(LIGHTS_PROBLEM))
        out["lights"] = Case(lights, [lights], seed=5, steps=4)
    return out


def encoder_of(case, options):
    return encoding.FlatRelationEncoder(case.source, history=True, **options)


def same_batch(host, device):
    """The arrays and scalars of two batches: the same names, dtypes and bytes."""
    h, d = host.as_dict(), device.as_dict("numpy")
    assert h.keys() == d.keys()
    for key in h:
        a, b = np.asarray(h[key]), np.asarray(d[key])
        assert a.dtype == b.dtype and a.shape == b.shape, key
        assert np.array_equal(a, b), key
    assert host.num_graphs == device.num_graphs


def exact_capacities(batch, factor=1):
    sizes = {"graphs": batch.num_graphs, "entities": int(batch.entity_offsets[-1]),
             "args": int(batch.relation_arg_offsets[-1]), "targets": 0, "history": int(batch.history_offsets[-1])}
    if hasattr(batch, "target_offsets"):
        sizes["targets"] = int(batch.target_offsets[-1])
    return {k: v * factor for k, v in sizes.items()}


def host_encode(encoder, case, rows=slice(None), **kwargs):
    return encoder.encode(case.rows[rows], case.ids_of(rows), **kwargs)


def device_encode(encoder, case, dev, rows=slice(None), history=None, **kwargs):
    return encoder.encode(on(dev, case.rows[rows]), on(dev, case.ids_of(rows)), history=on_all(dev, history), **kwargs)


# ------------------------------------------------------------------------------------------------ the device batch
@pytest.mark.parametrize("options", list(OPTION_SETS))
@pytest.mark.parametrize("name", ["blocks", "philosophers", "blocks_table", "lights"])
def test_the_device_batch_equals_the_host_batch(cases, name, options):
    dev = gpu()
    if name not in cases:
        pytest.skip("built without the PDDL front end")
    case = cases[name]
    encoder = encoder_of(case, OPTION_SETS[options])
    forms = [True, False] if encoder.options["history_actions"] else [True]
    for literals in forms:
        history = case.history(encoder, literals=literals)
        host = host_encode(encoder, case, history=history)
        assert int(host.history_offsets[-1]) > 0
        same_batch(host, device_encode(encoder, case, dev, history=history))
        caps = exact_capacities(host, 2)
        same_batch(host_encode(encoder, case, history=history, capacities=caps),
                   device_encode(encoder, case, dev, history=history, capacities=caps))
        # a single row, and the empty batch
        same_batch(host_encode(encoder, case, slice(1, 2), history=case.history(encoder, slice(1, 2), literals)),
                   device_encode(encoder, case, dev, slice(1, 2), history=case.history(encoder, slice(1, 2), literals)))
        same_batch(host_encode(encoder, case, slice(0, 0), history=case.history(encoder, slice(0, 0), literals)),
                   device_encode(encoder, case, dev, slice(0, 0), history=case.history(encoder, slice(0, 0), literals)))


def test_the_order_relation_on_the_device_follows_the_steps(cases):
    dev = gpu()
    case = cases["blocks"]
    encoder = encoder_of(case, {"history_order": True})
    batch = device_encode(encoder, case, dev, history=case.history(encoder))
    relation = encoder.relation_names.index("_hist_next_")
    counts = batch.relation_counts.cpu().numpy()[:, relation]
    assert counts.tolist() == [max(0, len(row) - 1) for row in case.steps]


def test_invalid_actions_are_invalid_input_on_the_device(cases):
    dev = gpu()
    case = cases["blocks"]
    encoder = encoder_of(case, OPTION_SETS["actions"])
    history = case.history(encoder)
    caps = exact_capacities(host_encode(encoder, case, history=history), 2)
    row = next(r for r, steps in enumerate(case.steps) if any(a is not None for _, _, a in steps))
    step = next(k for k, (_, _, a) in enumerate(case.steps[row]) if a is not None)
    table = case.table
    padding = next((r for r, steps in enumerate(case.steps) if len(steps) < history[2].shape[1]), None)

    def changed(schema=None, binding=None):
        s, b = history[6].copy(), history[7].copy()
        if schema is not None:
            s[schema[0]] = schema[1]
        if binding is not None:
            b[binding[0]] = binding[1]
        return (*history[:6], s, b)

    faults = {
        "schema": changed(schema=((row, step), len(table.schema_names))),
        "object": changed(binding=((row, step, 0), 10_000)),
        "arity": changed(binding=((row, step, 0), -1)),
    }
    if padding is not None:
        faults["padding"] = changed(schema=((padding, history[2].shape[1] - 1), 0),
                                    binding=((padding, history[2].shape[1] - 1), 0))
    for name, bad in faults.items():
        with pytest.raises(ValueError):
            host_encode(encoder, case, history=bad)
        with pytest.raises(ValueError, match="^mymyr: encoding: a row is invalid"):
            device_encode(encoder, case, dev, history=bad)
        sizes = device_encode(encoder, case, dev, history=bad, capacities=caps).sizes
        assert sizes["overflow"] and sizes["invalid_input"] and not sizes["capacity_overflow"], name
    assert not device_encode(encoder, case, dev, history=history, capacities=caps).sizes["overflow"]
    # what is checked before any launch
    narrow = (*history[:7], history[7][:, :, :1])
    with pytest.raises(ValueError, match="below the table's largest action arity"):
        device_encode(encoder, case, dev, history=narrow)
    plain = encoder_of(case, {})
    with pytest.raises(ValueError, match="history actions are given, but the schema has no history actions"):
        device_encode(plain, case, dev, history=history)


@pytest.mark.needs_gil
def test_the_op_takes_the_actions_of_the_history_steps(cases):
    dev = gpu()
    import mymyr.rl.torch as rt

    case = cases["blocks"]
    encoder = encoder_of(case, OPTION_SETS["actions_targets_order"])
    handle = rt.register(encoder)
    try:
        for literals in (True, False):
            history = case.history(encoder, literals=literals)
            caps = exact_capacities(host_encode(encoder, case, history=history), 2)
            h = on_all(dev, history)
            out = torch.ops.mymyr.encode_flat(
                handle, on(dev, case.rows), None, None, None, None, None, None, None, None, None, None,
                h[0], h[1], h[2], h[3], h[4], h[5], caps["graphs"], caps["entities"], caps["args"], caps["targets"],
                caps["history"], history_action_schema=h[6], history_action_binding=h[7])
            same_batch(host_encode(encoder, case, history=history, capacities=caps),
                       encoding.DeviceFlatBatch.from_arrays(encoder, out))
        with pytest.raises(ValueError, match="need their schema and their binding"):
            torch.ops.mymyr.encode_flat(
                handle, on(dev, case.rows), None, None, None, None, None, None, None, None, None, None,
                h[0], h[1], h[2], h[3], h[4], h[5], caps["graphs"], caps["entities"], caps["args"], caps["targets"],
                caps["history"], history_action_schema=h[6])
    finally:
        rt.unregister(handle)


# ------------------------------------------------------------------------------------------------ the device stream
RING_FORMS = {
    "literals": ({}, {}),
    "literals_and_actions": (OPTION_SETS["actions_targets_order"], {}),
    "actions_alone": (OPTION_SETS["actions_targets_order"], {"history_literals": False}),
    "newest_relation_major": (OPTION_SETS["newest_relation_major_int64"], {}),
}


@pytest.mark.parametrize("form", list(RING_FORMS))
@pytest.mark.parametrize("name", ["blocks", "blocks_table", "lights"])
def test_the_device_stream_holds_history_steps(cases, name, form):
    dev = gpu()
    if name not in cases:
        pytest.skip("built without the PDDL front end")
    case = cases[name]
    options, ring_options = RING_FORMS[form]
    encoder = encoder_of(case, options)
    literals = ring_options.get("history_literals", True)
    steps = max(len(row) for row in case.steps)
    n = case.n
    pieces = [slice(0, 3), slice(3, 4), slice(4, n)]
    host = host_encode(encoder, case, history=case.history(encoder, literals=literals))
    caps = {**exact_capacities(host, 2), "graphs": n + 5}
    ring = encoder.device_stream(n + 5, history=steps + 1, **ring_options)
    for _ in range(2):
        for piece in pieces:  # each piece as wide as its own longest history
            ring.append(on(dev, case.rows[piece]), on(dev, case.ids_of(piece)),
                        history=on_all(dev, case.history(encoder, piece, literals)))
        same_batch(host, ring.flush(capacities=caps))
    # rows without history have no steps; literal steps go into a ring of actions as well
    bare = [[] for _ in range(n)]
    ring.append(on(dev, case.rows), on(dev, case.ids_of()))
    empty = encoding.history_masks(encoder, bare, case.ids)
    same_batch(host_encode(encoder, case, history=empty), ring.flush(capacities=caps))
    small = encoder.device_stream(n, history=1, **ring_options)
    with pytest.raises(ValueError, match=f"the appended rows have {steps} history steps, the device ring holds at "
                                         "most 1"):
        small.append(on(dev, case.rows), on(dev, case.ids_of()),
                     history=on_all(dev, case.history(encoder, literals=literals)))


@pytest.mark.parametrize("form", list(RING_FORMS))
def test_every_flush_of_a_device_stream_with_history_reports_a_dropped_append_until_clear(cases, form):
    """An append that does not fit is dropped: every flush until clear() is a capacity overflow (status 1, all-zero
    arrays), as in a ring without history steps."""
    dev = gpu()
    case = cases["blocks"]
    options, ring_options = RING_FORMS[form]
    encoder = encoder_of(case, options)
    literals = ring_options.get("history_literals", True)
    n, steps = case.n, max(len(row) for row in case.steps)
    host = host_encode(encoder, case, history=case.history(encoder, literals=literals))
    caps = {**exact_capacities(host, 2), "graphs": n}
    ring = encoder.device_stream(n, history=steps, **ring_options)
    rows, ids = on(dev, case.rows), on(dev, case.ids_of())
    ring.append(rows, ids, history=on_all(dev, case.history(encoder, literals=literals)))
    one = slice(0, 1)
    ring.append(rows[one], None if ids is None else ids[one],
                history=on_all(dev, case.history(encoder, one, literals)))
    assert int(ring.device_overflow.item()) == 1 and len(ring) == n
    for _ in range(2):
        dropped = ring.flush(capacities=caps)
        assert int(dropped.device_sizes[5].item()) == 1
        assert dropped.sizes["capacity_overflow"] and not dropped.sizes["invalid_input"]
        assert not torch.count_nonzero(dropped.entity_offsets).item()
    ring.clear()
    assert int(ring.device_overflow.item()) == 0
    ring.append(rows, ids, history=on_all(dev, case.history(encoder, literals=literals)))
    same_batch(host, ring.flush(capacities=caps))


def test_the_device_stream_refuses_what_its_columns_cannot_hold(cases):
    dev = gpu()
    case = cases["blocks"]
    encoder = encoder_of(case, OPTION_SETS["actions"])
    history = on_all(dev, case.history(encoder))
    rows = on(dev, case.rows)
    with pytest.raises(ValueError, match="the device ring holds no history steps: construct it with history="):
        encoder.device_stream(case.n).append(rows, history=history)
    with pytest.raises(ValueError, match="history steps need a schema with history"):
        encoding.FlatRelationEncoder(case.source).device_stream(4, history=2)
    with pytest.raises(ValueError, match="without literals need the schema's history_actions"):
        encoder_of(case, {}).device_stream(4, history=2, history_literals=False)
    actions_alone = encoder.device_stream(case.n, history=8, history_literals=False)
    with pytest.raises(ValueError, match="holds no literal masks for its history steps"):
        actions_alone.append(rows, history=history)
    with pytest.raises(ValueError, match="a device stream carries no subgoal layers"):
        encoding.FlatRelationEncoder(case.source, max_goal_level=1, history=True).device_stream(4)


def push_actions(history, schema, binding, restart):
    """The recipe for the action just taken: appends each row's action (``schema`` int32 [N], -1 for none, and
    ``binding`` int32 [N, >= B], as a BatchedEnv step gives them) to the history arrays of the rows (dt, count, action
    schema and binding of H steps per row), in place, without a host wait: a full row drops its oldest step, the dt of
    the older steps goes down by one and the new step's is 0. A row that ``restart`` marks starts with no steps."""
    _, _, dt, count, _, _, steps_schema, steps_binding = history
    steps = steps_schema.shape[1]
    full = count == steps
    for t in (dt, steps_schema, steps_binding):
        t.copy_(torch.where(full.view(-1, *[1] * (t.ndim - 1)), t.roll(-1, 1), t))
    at = torch.where(full, steps - 1, count).long()
    row = torch.arange(count.shape[0], device=count.device)
    dt.sub_(1)
    dt.scatter_(1, at[:, None], 0)
    steps_schema[row, at] = schema
    steps_binding[row, at] = binding[:, : steps_binding.shape[2]]
    count.copy_(torch.clamp(count + 1, max=steps))
    count.masked_fill_(restart, 0)
    steps_schema.masked_fill_(restart[:, None], -1)
    steps_binding.masked_fill_(restart[:, None, None], -1)


@pytest.mark.jax_on_cpu
def test_the_steps_of_the_actions_an_environment_takes_are_built_and_streamed_on_the_device():
    """The recipe's steps equal the actions the environment took (the last H of each episode), encode as the host
    encodes them, and a captured graph that appends them to a device stream and flushes it replays them."""
    dev = gpu()
    import mymyr.rl.torch as rt

    task = text_task(BLOCKS)
    table = rl.as_table(task)
    encoder = encoding.FlatRelationEncoder(task, history=True, history_actions=True, history_order=True,
                                           targets=("history",))
    n, steps = 8, 3
    env = rt.BatchedEnv(table, n, device=dev, seed=3, max_steps=5)
    width = table.label_width
    history = (None, None, torch.zeros((n, steps), dtype=torch.int32, device=dev),
               torch.zeros(n, dtype=torch.int32, device=dev), None, None,
               torch.full((n, steps), -1, dtype=torch.int32, device=dev),
               torch.full((n, steps, width), -1, dtype=torch.int32, device=dev))
    taken = [[] for _ in range(n)]
    for _ in range(12):
        step = env.step()
        restart = step.terminated | step.truncated
        push_actions(history, step.schema, step.binding, restart)
        schema, binding, ended = step.schema.cpu().numpy(), step.binding.cpu().numpy(), restart.cpu().numpy()
        for r in range(n):
            taken[r] = [] if ended[r] else (taken[r] + [(int(schema[r]), binding[r, :width].tolist())])[-steps:]
        host_history = tuple(None if x is None else x.cpu().numpy() for x in history)
        count = host_history[3]
        for r in range(n):
            assert count[r] == len(taken[r])
            assert [(int(host_history[6][r, k]), host_history[7][r, k].tolist()) for k in range(count[r])] == taken[r]
            assert (host_history[6][r, count[r]:] == -1).all() and (host_history[7][r, count[r]:] == -1).all()
            assert host_history[2][r, :count[r]].tolist() == list(range(1 - count[r], 1))
        states, ids = step.states[:, : table.words].contiguous(), step.task_ids
        host = encoder.encode(states.cpu().numpy().view(np.uint64), ids.cpu().numpy(), history=host_history)
        same_batch(host, encoder.encode(states, ids, history=history))
    # the same under capture: the graph appends the rows with their steps to a device stream and flushes it
    caps = {"graphs": n, "entities": 4096, "args": 8192, "targets": 1024, "history": n * steps}
    stream = torch.cuda.Stream()
    rows = torch.zeros((n, table.words), dtype=torch.int64, device=dev)
    ids = torch.zeros(n, dtype=torch.int32, device=dev)
    torch.cuda.synchronize()
    with torch.cuda.stream(stream):
        ring = encoder.device_stream(n, history=steps, history_literals=False)
        ring.append(rows, ids, history=history)
        ring.flush(capacities=caps)
        stream.synchronize()
        graph = torch.cuda.CUDAGraph()
        with cuda_graph(graph, stream=stream), no_host_waits():
            ring.append(rows, ids, history=history)
            batch = ring.flush(capacities=caps)
    for _ in range(3):
        with no_host_waits():
            step = env.step()
            push_actions(history, step.schema, step.binding, step.terminated | step.truncated)
            rows.copy_(step.states[:, : table.words])
            ids.copy_(step.task_ids)
        torch.cuda.synchronize()
        with torch.cuda.stream(stream), no_host_waits():
            graph.replay()
        torch.cuda.synchronize()
        host_history = tuple(None if x is None else x.cpu().numpy() for x in history)
        same_batch(encoder.encode(rows.cpu().numpy().view(np.uint64), ids.cpu().numpy(), history=host_history), batch)
    env.close()


@pytest.mark.jax_on_cpu
@pytest.mark.parametrize("form", ["literals_and_actions", "actions_alone"])
def test_a_captured_device_stream_replays_appended_history(cases, form):
    dev = gpu()
    case = cases["blocks"]
    options, ring_options = RING_FORMS[form]
    encoder = encoder_of(case, options)
    literals = ring_options.get("history_literals", True)
    steps = max(len(row) for row in case.steps)
    n = case.n
    host = host_encode(encoder, case, history=case.history(encoder, literals=literals))
    caps = {**exact_capacities(host, 2), "graphs": n}
    first, second = slice(0, 4), slice(4, n)
    inputs = [(on(dev, case.rows[p]), case.history(encoder, p, literals)) for p in (first, second)]
    # static buffers as wide as the ring's steps, which the graph reads at every replay
    buffers = []
    for rows, history in inputs:
        padded = []
        for k, x in enumerate(history):
            if x is None or k == 3:
                padded.append(x)
                continue
            fill = -1 if k >= 6 else 0
            wide = np.full((x.shape[0], steps, *x.shape[2:]), fill, x.dtype)
            wide[:, : x.shape[1]] = x
            padded.append(wide)
        buffers.append((rows, on_all(dev, padded)))
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        stream.wait_stream(torch.cuda.current_stream(dev))
        ring = encoder.device_stream(n, history=steps, **ring_options)
        for rows, history in buffers:
            ring.append(rows, history=history)
        ring.flush(capacities=caps)
        stream.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            for rows, history in buffers:
                ring.append(rows, history=history)
            batch = ring.flush(capacities=caps)
        for _ in range(3):
            graph.replay()
            stream.synchronize()
            same_batch(host, batch)
        # new values in the same buffers: the rows' counts cut to one step
        for _, history in buffers:
            history[3].clamp_(max=1)
            for k in (6, 7):
                if history[k] is not None:
                    history[k][:, 1:] = -1
        graph.replay()
        stream.synchronize()
    cut = [[step for step in row[:1]] for row in case.steps]
    want = encoding.history_masks(encoder, [[(dt, lits if literals else [], a) for dt, lits, a in row] for row in cut])
    if not literals:
        want = (None, None, want[2], want[3], None, None, *want[6:])
    same_batch(host_encode(encoder, case, history=want), batch)


# ------------------------------------------------------------------------------------------------ device collation
@pytest.mark.parametrize("options", ["actions_targets_order", "order_of_literal_steps", "newest_relation_major_int64"])
def test_device_collation_concatenates_the_history_of_its_batches(cases, options):
    dev = gpu()
    case = cases.get("blocks_table", cases["blocks"])
    encoder = encoder_of(case, OPTION_SETS[options])
    n = case.n
    history = case.history(encoder)
    host = host_encode(encoder, case, history=history)
    pieces = [slice(0, 3), slice(3, 3), slice(3, 7), slice(7, n)]
    batches = [device_encode(encoder, case, dev, p, history=case.history(encoder, p)) for p in pieces]
    same_batch(host, encoding.collate(batches))
    collator = encoding.DeviceCollator(batches)
    same_batch(host, collator.encode())
    caps = exact_capacities(host)
    same_batch(host_encode(encoder, case, history=history, capacities=caps), collator.encode(capacities=caps))
    ample = {**exact_capacities(host, 2), "graphs": n + 4}
    with no_host_waits():
        tails = collator.encode(capacities=ample)
    same_batch(host_encode(encoder, case, history=history, capacities=ample), tails)
    sizes = tails.sizes
    assert not torch.count_nonzero(tails._arrays["history_entity"][sizes["history"]:]).item()
    assert not torch.count_nonzero(tails._arrays["history_offsets"][n + 1:]).item()
    short = collator.encode(capacities={**caps, "history": caps["history"] - 1})
    assert short.sizes["capacity_overflow"]
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        stream.wait_stream(torch.cuda.current_stream(dev))
        captured = encoding.DeviceCollator(batches)
        captured.encode(capacities=caps)
        stream.synchronize()
        graph = torch.cuda.CUDAGraph()
        with cuda_graph(graph, stream=stream), no_host_waits():
            batch = captured.encode(capacities=caps)
        with no_host_waits():
            graph.replay()
        stream.synchronize()
    same_batch(host, batch)
