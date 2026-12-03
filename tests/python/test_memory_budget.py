"""The memory budget (max_bytes, Status.OUT_OF_MEMORY): every search that takes a budget stops with its own status when
the bytes it holds (stats.memory_bytes) reach max_bytes; brfs takes it on the flat, chunked and compact stores and
refuses it on the concurrent one; a budget above what a search needs changes nothing. The bytes held include the
candidates a relaxed beam's members buffer, the dense size a recorded tree's export needs, and the most a best-first
expansion has buffered."""

import pytest

from mymyr import search
from mymyr.search import Status

import mymyr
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


def fan(tmp_path, n, spend=False):
    """n objects; touch(x, y) needs free and adds trip(x, y): n * n successors of the start state, the goal
    trip(n - 1, n - 1) the last of them. With spend, touch deletes free and the goal is trip(0, 0) and trip(1, 1): every
    successor is a dead end."""
    text = f"O {n}\nP 2\nF 0 free\nF 2 trip\nSI 0\nFI 1\n0\n"
    text += "G 2\n1 1 0 0\n1 1 1 1\n" if spend else f"G 1\n1 1 {n - 1} {n - 1}\n"
    text += "A 1\ntouch 2\nL 1\n0 1\nE 1\n0\nL 0\n" + ("F 2\n1 1 0 1\n0 0\n" if spend else "F 1\n1 1 0 1\n")
    path = tmp_path / f"fan-{n}-{int(spend)}.txt"
    path.write_text(text)
    return mymyr.Task.from_text(path)


RELAXED_BEAM = dict(layer_order="goal_count", beam_width=1, beam_novelty="relaxed_survivors_only", threads=2)


@pytest.mark.parametrize("name", ["iw_pass", "abstracted_iw", "brfs"])
def test_beam_members_count_the_candidates_they_buffer(tmp_path, name):
    run = {
        "iw_pass": lambda t, **kw: search.iw_pass(t, 1, **kw),
        "abstracted_iw": lambda t, **kw: search.abstracted_iw(t, **kw),
        "brfs": lambda t, **kw: search.brfs(t, store="chunked", **kw),
    }[name]
    # 16,384 candidates of 257 words each; what the search holds besides them stays below the budget
    task = fan(tmp_path, 128)
    assert run(task, **RELAXED_BEAM).status == Status.SOLVED
    r = run(task, max_bytes=4 << 20, **RELAXED_BEAM)
    assert r.status == Status.OUT_OF_MEMORY
    assert r.stats.memory_bytes >= 4 << 20


@pytest.mark.parametrize("level", ["nodes", "transitions"])
def test_a_recorded_tree_holds_the_bytes_its_export_needs(tmp_path, level):
    # 200,704 dense slots, the start state holds the last one and is the goal: stored in a few words, exported as 3,136
    text = "O 448\nP 1\nF 2 cell\nSI 0\nFI 1\n0 447 447\nG 1\n0 1 447 447\nA 1\nset 2\nL 0\nE 1\n0\nL 0\nF 1\n0 1 0 1\n"
    path = tmp_path / "wide-goal.txt"
    path.write_text(text)
    task = mymyr.Task.from_text(path, atoms="dense")
    free = search.iw_pass(task, 0, tree=level)
    assert free.status == Status.SOLVED
    assert free.stats.memory_bytes >= 3136 * 8
    assert search.iw_pass(task, 0, tree=level, max_bytes=4096).status == Status.OUT_OF_MEMORY
    assert search.iw_pass(task, 0, max_bytes=4096).status == Status.SOLVED


@pytest.mark.parametrize("name", ["gbfs", "astar"])
def test_best_first_holds_the_largest_expansion_it_buffered(tmp_path, name):
    run = getattr(search, name)
    task = fan(tmp_path, 64, spend=True)
    free = run(task, heuristic="blind")
    assert free.stats.expanded == 4097
    r = run(task, heuristic="blind", max_bytes=free.stats.memory_bytes + 1)
    assert (r.status, r.stats.expanded, r.stats.memory_bytes) == (free.status, free.stats.expanded, free.stats.memory_bytes)
