"""The memory budget (max_bytes, Status.OUT_OF_MEMORY): every search that takes a budget stops with its own status when
the bytes it holds (stats.memory_bytes) reach max_bytes; brfs takes it on the flat, chunked and compact stores and
refuses it on the concurrent one; a budget above what a search needs changes nothing."""

import pytest

from mymyr import search
from mymyr.search import Status

from conftest import text_task


@pytest.fixture(scope="module")
def blocks8():
    return text_task("blocks__probBLOCKS-8-0")


def test_out_of_memory_is_its_own_status():
    assert str(Status.OUT_OF_MEMORY) == "out_of_memory"
    others = {Status.OUT_OF_TIME, Status.OUT_OF_STATES, Status.EXHAUSTED, Status.UNSOLVABLE, Status.CANCELLED}
    assert Status.OUT_OF_MEMORY not in others
    assert len({s.value for s in others | {Status.OUT_OF_MEMORY}}) == len(others) + 1


SEARCHES = {
    "iw": lambda t, **kw: search.iw(t, max_width=2, **kw),
    "iw1": lambda t, **kw: search.iw(t, max_width=1, **kw),
    "iw_pass": lambda t, **kw: search.iw_pass(t, 2, **kw),
    "siw": lambda t, **kw: search.siw(t, **kw),
    "liw": lambda t, **kw: search.liw(t, landmarks="approximate", **kw),
    "abstracted_iw": lambda t, **kw: search.abstracted_iw(t, **kw),
    "projective_iw": lambda t, **kw: search.projective_iw(t, **kw),
    "rollout_iw": lambda t, **kw: search.rollout_iw(t, **kw),
    "astar": lambda t, **kw: search.astar(t, **kw),
    "astar_lazy": lambda t, **kw: search.astar(t, lazy=True, **kw),
    "gbfs": lambda t, **kw: search.gbfs(t, **kw),
    "beam": lambda t, **kw: search.beam(t, **kw),
    "ehc": lambda t, **kw: search.ehc(t, **kw),
    "anytime_astar": lambda t, **kw: search.anytime_astar(t, **kw),
    "astar_iw": lambda t, **kw: search.astar_iw(t, **kw),
    "portfolio": lambda t, **kw: search.atomic_goal_portfolio(t, num_rollout_workers=2, threads=2, **kw),
    "brfs_flat": lambda t, **kw: search.brfs(t, store="flat", **kw),
    "brfs_chunked": lambda t, **kw: search.brfs(t, store="chunked", **kw),
    "brfs_compact": lambda t, **kw: search.brfs(t, store="compact", **kw),
    "brfs_beam": lambda t, **kw: search.brfs(t, threads=2, layer_order="goal_count", beam_width=8, **kw),
}


@pytest.mark.parametrize("name", sorted(SEARCHES))
def test_a_one_byte_budget_stops_every_search(blocks8, name):
    r = SEARCHES[name](blocks8, max_bytes=1)
    assert r.status == Status.OUT_OF_MEMORY, r.message


def test_parallel_rollouts_stop_on_the_budget(blocks8):
    r = search.find_rollouts_parallel(blocks8, [1, 2, 3], threads=2, max_bytes=1)
    assert [x.status for x in r] == [Status.OUT_OF_MEMORY] * 3


@pytest.mark.parametrize("name", ["iw", "liw", "astar", "brfs_flat", "brfs_chunked"])
def test_half_the_bytes_stops_the_search_with_that_much_held(blocks8, name):
    kw = {"stop_at_goal": False, "max_expanded": 20000} if name.startswith("brfs") else {}
    free = SEARCHES[name](blocks8, **kw)
    assert free.status in (Status.SOLVED, Status.EXHAUSTED, Status.OUT_OF_STATES)
    budget = free.stats.memory_bytes // 2
    r = SEARCHES[name](blocks8, max_bytes=budget, **kw)
    assert r.status == Status.OUT_OF_MEMORY
    assert r.stats.memory_bytes >= budget
    assert r.stats.expanded < free.stats.expanded


def test_an_ample_budget_changes_nothing(blocks8):
    a = search.iw(blocks8, max_width=2)
    b = search.iw(blocks8, max_width=2, max_bytes=1 << 40)
    assert (a.status, a.plan, a.stats.expanded, a.stats.memory_bytes) == (b.status, b.plan, b.stats.expanded, b.stats.memory_bytes)


def test_budget_arguments_are_checked_and_concurrent_brfs_refuses_one(blocks8):
    for store in ("auto", "concurrent"):
        with pytest.raises(ValueError, match="max_bytes"):
            search.brfs(blocks8, threads=2, store=store, max_bytes=1 << 40)
    with pytest.raises((ValueError, OverflowError, TypeError)):
        search.iw(blocks8, max_bytes=-1)
