"""mymyr.search.Observer: event counts, errors, threads, and the control of brfs (max_seconds, cancel)."""

import gc
from pathlib import Path
import threading

import pytest

import mymyr
from mymyr import search
from mymyr.search import Observer, Status

from conftest import ThreadMeeting, text_task


@pytest.fixture(scope="module")
def task():
    return text_task("blocks__probBLOCKS-8-0")


@pytest.fixture(scope="module")
def small():
    return text_task("depot__p02")


class Counter(Observer):
    def __init__(self):
        self.started = self.expanded = self.generated = self.new = 0
        self.passes = []
        self.solutions = []
        self.ended = None
        self.threads = set()

    def on_start(self, state):
        self.started += 1

    def on_expand(self, id, state):
        self.expanded += 1
        self.threads.add(threading.get_ident())

    def on_generate(self, parent, action, child, state, is_new):
        self.generated += 1
        self.new += bool(is_new)

    def on_pass(self, arity, stats):
        self.passes.append((arity, stats.expanded, stats.generated, stats.states))

    def on_solution(self, plan, cost):
        self.solutions.append((plan, cost))

    def on_end(self, status, stats):
        self.ended = (status, stats.expanded, stats.generated)


def totals(r):
    return r.stats.expanded, r.stats.generated


RUNS = {
    "iw": lambda t, o: search.iw(t, max_width=2, observer=o),
    "siw": lambda t, o: search.siw(t, max_width=2, observer=o),
    "brfs": lambda t, o: search.brfs(t, observer=o),
    "brfs_exhaustive": lambda t, o: search.brfs(t, stop_at_goal=False, observer=o),
    "brfs_chunked": lambda t, o: search.brfs(t, store="chunked", observer=o),
    "brfs_compact": lambda t, o: search.brfs(t, store="compact", stop_at_goal=False, observer=o),
    "brfs_concurrent": lambda t, o: search.brfs(t, store="concurrent", observer=o),
    "astar": lambda t, o: search.astar(t, heuristic="max", observer=o),
    "astar_lazy": lambda t, o: search.astar(t, heuristic="max", lazy=True, observer=o),
    "gbfs": lambda t, o: search.gbfs(t, heuristic="ff", observer=o),
    "gbfs_lazy": lambda t, o: search.gbfs(t, heuristic="ff", lazy=True, observer=o),
}


@pytest.mark.parametrize("name", sorted(RUNS))
def test_event_counts_equal_the_statistics(small, name):
    task = small
    o = Counter()
    r = RUNS[name](task, o)
    expanded, generated = totals(r)
    assert (o.expanded, o.generated) == (expanded, generated)
    assert o.started == 1 and o.ended == (r.status, expanded, generated)
    assert o.expanded > 0
    if r.status == Status.SOLVED:
        assert len(o.solutions) == 1 and o.solutions[0][0] == r.plan
    else:
        assert o.solutions == []
    plain = RUNS[name](task, None)
    assert (plain.status, totals(plain), plain.plan) == (r.status, (expanded, generated), r.plan)


@pytest.mark.parametrize("store", ["flat", "chunked", "compact", "concurrent"])
def test_brfs_layers_and_new_states(small, store):
    o = Counter()
    r = search.brfs(small, store=store, stop_at_goal=False, observer=o)
    assert r.status == Status.SOLVED and r.exhausted
    assert len(o.passes) == r.layers and [p[0] for p in o.passes] == list(range(r.layers))
    assert sum(p[1] for p in o.passes) == r.stats.expanded and sum(p[2] for p in o.passes) == r.stats.generated
    assert sum(p[3] for p in o.passes) == r.stats.states - 1 == o.new


class Worker(Observer):
    def __init__(self, root):
        self.root = root
        self.expanded = self.generated = self.new = 0
        self.threads = set()
        self.children = set()

    def on_expand(self, id, state):
        self.expanded += 1
        self.threads.add(threading.get_ident())
        # a layer of several states has a chunk for another thread while this one waits (the first has one state)
        if self.root.meeting and self.root.passes and self.root.passes[-1][3] > 1:
            self.root.meeting.arrive()

    def on_generate(self, parent, action, child, state, is_new):
        self.generated += 1
        self.new += bool(is_new)
        self.children.add(child)


class Root(Counter):
    def __init__(self, meeting=None):
        super().__init__()
        self.workers = []
        self.meeting = meeting

    def make_worker(self, k):
        w = Worker(self)
        self.workers.append(w)
        return w


@pytest.mark.parametrize("threads", [2, 4])
def test_brfs_threads_send_hot_events_to_worker_observers(task, threads):
    o = Root(ThreadMeeting(2))
    r = search.brfs(task, threads=threads, stop_at_goal=False, observer=o)
    assert r.threads_used == threads and len(o.workers) == threads
    assert sum(w.expanded for w in o.workers) == r.stats.expanded
    assert sum(w.generated for w in o.workers) == r.stats.generated
    assert sum(w.new for w in o.workers) == r.stats.states - 1
    assert all(w.children == {None} for w in o.workers if w.generated)  # ids are assigned when a layer ends
    # called from the worker threads: each worker on its own one, two of them met in a layer
    assert all(len(w.threads) == 1 for w in o.workers if w.expanded) and len(o.meeting.threads) >= 2
    assert len(set().union(*(w.threads for w in o.workers))) == sum(1 for w in o.workers if w.expanded)
    assert o.expanded == 0 and o.started == 1 and o.ended[0] == Status.SOLVED  # lifecycle on the root
    assert len(o.passes) == r.layers and sum(p[1] for p in o.passes) == r.stats.expanded


def test_brfs_threads_without_make_worker_run_on_one_thread(task):
    o = Counter()
    r = search.brfs(task, threads=4, observer=o)
    assert r.threads_used == 1 and o.threads == {threading.get_ident()}
    assert (o.expanded, o.generated) == (r.stats.expanded, r.stats.generated)
    assert r.status == Status.SOLVED and o.solutions[0][0] == r.plan
    assert "not parallel-safe" in r.message and "calling thread" in r.message
    assert search.brfs(task, threads=1, observer=Counter()).message == ""
    beam = search.brfs(task, threads=4, layer_order="goal_count", beam_width=8, observer=Counter())
    assert beam.threads_used == 1 and "calling thread" in beam.message


def test_worker_callbacks_keep_thread_locals_and_saved_values():
    class Saved(Observer):
        def __init__(self):
            self.local = threading.local()
            self.starts = 0
            self.generated = 0
            self.saved = []

        def on_expand(self, id, state):
            self.parent = state

        def on_generate(self, parent, action, child, state, is_new):
            if not hasattr(self.local, "started"):
                self.local.started = True
                self.starts += 1
            self.generated += 1
            if len(self.saved) < 8:
                self.saved.append((self.parent, action, state, tuple(state.words), str(action)))
                if len(self.saved) == 1:
                    gc.collect()

    class Factory(Observer):
        def __init__(self):
            self.workers = []

        def make_worker(self, k):
            w = Saved()
            self.workers.append(w)
            return w

    def collect():
        task = text_task("blocks__probBLOCKS-8-0")
        root = Factory()
        result = search.find_rollouts_parallel(task, list(range(8)), threads=4, max_width=1,
                                               max_states=500, observer=root)
        assert result.threads_used == 4
        assert sum(w.generated for w in root.workers) == sum(r.stats.generated for r in result)
        return root.workers

    workers = collect()
    gc.collect()
    for worker in workers:
        assert worker.generated > 1 and worker.starts == 1
        for parent, action, state, words, name in worker.saved:
            assert tuple(state.words) == words and str(action) == name
            assert state.task.apply(parent, action) == state


def test_worker_callbacks_run_at_once_and_keep_their_thread_state():
    # Every worker thread waits in its first callback until all of them are inside one: a lock held across callbacks
    # breaks the barrier. A thread-local count equal to the thread's events shows that each worker thread keeps one
    # Python thread state across all its callbacks.
    threads = 4
    barrier = threading.Barrier(threads, timeout=60)
    local = threading.local()
    events = {}  # thread ident -> callbacks on that thread
    lock = threading.Lock()
    kept = []

    class Count(Observer):
        def __init__(self):
            self.generated = 0
            self.workers = []

        def on_generate(self, parent, action, child, state, is_new):
            self.generated += 1
            ident = threading.get_ident()
            with lock:
                first = ident not in events
                events[ident] = events.get(ident, 0) + 1
                count = events[ident]
            if first:
                barrier.wait()
            local.events = getattr(local, "events", 0) + 1
            kept.append(local.events == count)

        def make_worker(self, k):
            w = Count()
            self.workers.append(w)
            return w

    task = mymyr.Task.from_text(str(Path(__file__).parents[1] / "data/tasks_iw/ipc__childsnack-ipc__p05-medium.txt"))
    root = Count()
    result = search.find_rollouts_parallel(task, list(range(8)), threads=threads, max_width=1, max_states=5000,
                                           observer=root)
    assert result.threads_used == threads and len(events) == threads
    assert sum(w.generated for w in root.workers) == sum(r.stats.generated for r in result) == sum(events.values())
    assert len(kept) == sum(events.values()) and all(kept)



def test_brfs_threads_return_a_shortest_plan(task):
    one = search.brfs(task)
    for threads in (2, 4):
        r = search.brfs(task, threads=threads)
        assert r.status == Status.SOLVED and len(r.plan) == len(one.plan)
        s = task.initial_state
        for a in r.plan:
            s = task.apply(s, a)
        assert task.is_goal(s)


class Boom(Observer):
    """Raises at the at-th expansion it sees."""

    def __init__(self, at=100):
        self.at = at
        self.seen = 0

    def on_expand(self, id, state):
        self.seen += 1
        if self.seen == self.at:
            raise KeyError("boom")


@pytest.mark.parametrize("name", ["iw", "brfs", "brfs_compact", "brfs_concurrent", "astar", "gbfs"])
def test_an_exception_in_an_event_is_reraised(task, name):
    with pytest.raises(KeyError, match="boom"):
        RUNS[name](task, Boom(at=5))


def test_an_exception_in_a_worker_observer_is_reraised(task):
    class Root(Observer):
        def make_worker(self, k):
            return Boom(at=1000)

    with pytest.raises(KeyError, match="boom"):
        search.brfs(task, threads=3, observer=Root())


def test_unoverridden_events_are_not_called(task):
    class OnlyEnd(Observer):
        def __init__(self):
            self.ends = 0

        def on_end(self, status, stats):
            self.ends += 1

    o = OnlyEnd()
    r = search.astar(task, heuristic="max", observer=o)
    assert o.ends == 1 and r.status == Status.SOLVED
    # the defaults are marked so that the searches skip them; a subclass's override is not
    assert getattr(Observer.on_expand, "_mymyr_default_event", False)
    assert not hasattr(OnlyEnd.on_end, "_mymyr_default_event")
    # an observer that overrides nothing is not installed: the same search
    a, b = search.astar(task, heuristic="max", observer=Observer()), search.astar(task, heuristic="max")
    assert (a.status, a.plan, a.stats.expanded, a.stats.generated) == (b.status, b.plan, b.stats.expanded,
                                                                      b.stats.generated)


def test_duck_typed_observers_still_work(small):
    class Plain:
        def __init__(self):
            self.n = 0

        def on_expand(self, id, state):
            self.n += 1

    o = Plain()
    r = search.brfs(small, observer=o)
    assert o.n == r.stats.expanded


def test_on_progress_stops_the_search(task):
    class Stop(Observer):
        def on_progress(self, stats):
            return stats.expanded < 500

    for run in (lambda o: search.brfs(task, observer=o, progress_interval=100),
                lambda o: search.astar(task, heuristic="max", observer=o, progress_interval=100),
                lambda o: search.iw(task, max_width=2, observer=o, progress_interval=100)):
        r = run(Stop())
        assert r.status == Status.CANCELLED
        assert totals(r)[0] <= 600


def test_brfs_budgets_and_cancel(task):
    assert search.brfs(task, max_seconds=0).status == Status.OUT_OF_TIME
    assert search.brfs(task, threads=3, max_seconds=0).status == Status.OUT_OF_TIME
    r = search.brfs(task, max_seconds=0.02)
    assert r.status == Status.OUT_OF_TIME and not r.exhausted and not r.solved
    token = search.CancelToken()
    token.request()
    for kw in ({}, {"store": "compact"}, {"threads": 2}):
        r = search.brfs(task, cancel=token, **kw)
        assert r.status == Status.CANCELLED and not r.exhausted
    assert search.brfs(task, max_states=1000).status == Status.OUT_OF_STATES
    assert search.brfs(task).status == Status.SOLVED
    r = search.brfs(text_task("depot__p02"), stop_at_goal=False)
    assert r.status == Status.SOLVED and r.exhausted


def test_cancel_from_another_thread(task):
    token = search.CancelToken()

    class Cancel(Observer):
        def on_expand(self, id, state):
            if id == 1000:  # the request is made before the search goes on, so it is seen however busy the machine
                requester = threading.Thread(target=token.request)
                requester.start()
                requester.join()

    r = search.brfs(task, cancel=token, observer=Cancel())
    assert r.status == Status.CANCELLED
    assert isinstance(mymyr.search.Observer(), Observer)
