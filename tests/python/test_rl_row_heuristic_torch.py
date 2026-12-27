"""rl.RowHeuristic on torch tensors on the CPU: eager calls equal the host's bit for bit, and the call traces under
torch.compile, maps under torch.func.vmap and runs on fake tensors, where an invalid row is a marked row."""

import numpy as np
import pytest

from mymyr import rl
from heuristic_rows import heuristic_rows, wanted
from perfect_rows import perfect_rows
from row_tasks import in_framework

torch = pytest.importorskip("torch")

KINDS = ["max", "ff", "set_additive", "h2", "lmcut"]


def same(got, want):
    got, want = torch.as_tensor(got).contiguous(), torch.as_tensor(want).contiguous()
    return got.dtype == want.dtype and got.shape == want.shape and got.numpy().tobytes() == want.numpy().tobytes()


def rows():
    c = heuristic_rows()
    return c, in_framework(c.words, "torch"), in_framework(c.ids, "torch")


@pytest.mark.parametrize("kind", KINDS)
def test_eager_calls_equal_the_host(kind):
    c, words, ids = rows()
    h = rl.RowHeuristic(c.suite, kind)
    value, status = h(words, ids)
    assert isinstance(value, torch.Tensor) and value.dtype == torch.float32 and status.dtype == torch.uint8
    assert same(value, wanted(c, kind)) and not status.any()


@pytest.mark.needs_gil
@pytest.mark.torch_compile
def test_a_compiled_call_marks_an_invalid_row():
    c, words, ids = rows()
    h = rl.RowHeuristic(c.suite, "ff")
    want = wanted(c, "ff")
    run = torch.compile(lambda w, i: h(w, i), fullgraph=True)
    assert same(run(words, ids)[0], want)
    pos, neg = rl.goal_masks(c.suite, ids)
    given = torch.compile(lambda w, i, p, n: h(w, i, goals=(p, n)), fullgraph=True)
    assert same(given(words, ids, pos, neg)[0], want)
    # a torch.compile'd call is the host's: an id outside the table is an error as in eager calls
    bad = ids.clone()
    bad[3] = len(c.suite)
    with pytest.raises(Exception, match="RowHeuristic"):
        run(words, bad)


@pytest.mark.needs_gil
def test_vmap_maps_the_rows():
    c, words, ids = rows()
    h = rl.RowHeuristic(c.suite, "set_additive")
    n = len(ids) // 4 * 4
    w, i = words[:n].reshape(4, -1, words.shape[1]), ids[:n].reshape(4, -1)
    value, status = torch.func.vmap(lambda a, b: h(a, b))(w, i)
    assert same(value.reshape(-1), wanted(c, "set_additive")[:n]) and value.shape == i.shape and status.shape == i.shape
    pos, neg = rl.goal_masks(c.suite, ids)
    masks = torch.func.vmap(lambda a, b, p, q: h(a, b, goals=(p, q)))(
        w, i, pos[:n].reshape(4, -1, pos.shape[1]), neg[:n].reshape(4, -1, neg.shape[1]))
    assert same(masks[0], value)
    one = torch.func.vmap(lambda a, b: h(a, b, goals=(pos[:1], neg[:1])))(w, i)[0]
    assert one.shape == i.shape


@pytest.mark.needs_gil
def test_fake_tensors_have_the_shape_of_the_values():
    from torch._subclasses.fake_tensor import FakeTensorMode

    c, words, ids = rows()
    h = rl.RowHeuristic(c.suite, "add")
    with FakeTensorMode(allow_non_fake_inputs=True) as mode:
        value, status = h(mode.from_tensor(words), mode.from_tensor(ids))
    assert value.shape == (len(ids),) and value.dtype == torch.float32 and status.dtype == torch.uint8
    with pytest.raises(ValueError, match="RowHeuristic: a batch over 4 instances needs task ids"):
        with FakeTensorMode(allow_non_fake_inputs=True) as mode:
            h(mode.from_tensor(words))


@pytest.mark.needs_gil
@pytest.mark.torch_compile
def test_handles_are_released_with_the_heuristic():
    import gc

    from mymyr.rl.torch import _ops

    c, words, ids = rows()
    h = rl.RowHeuristic(c.suite, "max")
    torch.compile(lambda w, i: h(w, i))(words, ids)
    handles = list(h._registrations.values())
    assert handles and all(_ops.lookup(x) is h._native for x in handles)
    del h
    gc.collect()
    for x in handles:
        with pytest.raises(ValueError, match="no object registered"):
            _ops.lookup(x)


@pytest.mark.needs_gil
@pytest.mark.torch_compile
def test_perfect_eager_compiled_and_mapped_calls():
    c = perfect_rows()
    words, ids = in_framework(c.words, "torch"), in_framework(c.ids, "torch")
    want = torch.from_numpy(c.auto.copy())
    h = rl.RowHeuristic.perfect(c.suite, c.spaces)
    value, status = h(words, ids)
    assert same(value, want) and status.dtype == torch.uint8 and not status.any()
    run = torch.compile(lambda w, i: h(w, i), fullgraph=True)
    assert same(run(words, ids)[0], want)
    n = len(ids) // 4 * 4
    w, i = words[:n].reshape(4, -1, words.shape[1]), ids[:n].reshape(4, -1)
    mapped = torch.func.vmap(lambda a, b: h(a, b))(w, i)
    assert same(mapped[0].reshape(-1), want[:n]) and mapped[1].shape == i.shape
    masks = rl.goal_masks(c.suite, ids)
    with pytest.raises(ValueError, match="takes no goal masks"):
        h(words, ids, goals=masks)
    with pytest.raises(Exception, match="takes no goal masks"):
        torch.compile(lambda a, b, p, q: h(a, b, goals=(p, q)), fullgraph=True)(words, ids, *masks)
