"""Relation-definition workloads of the A/B harness (``encoding_ab.py``): the inputs and the setup of the worked
definition and of its operators alone, on the host (``python``) and on the device (``python-device``, modes exact,
capacity and replay).

Workload fields:

- ``definition``: ``worked`` (snapshot difference and intersection of ``on`` with a previous state, ``clear``, object
  rows read by two relations, a sequence window whose retained items are entities with two fields, their items and
  successive pairs), ``preset-and-worked`` (the same beside the relations of the default preset), one operator
  alone: ``facts`` (the snapshot operators), ``object-rows`` or ``sequence``, or an event log: ``events`` (the
  relations of ``event_relations`` over a sequence of signed literal masks and actions, a step collection with a
  field ``dt``: per sign one relation per domain predicate, (step, objects...), and one per action family, (step,
  binding...)) or ``events-targets`` (the same with a per-tuple target first in each tuple), or ``nodes`` (nodes of
  every fluent fact, goal literal and applicable action, their relations, and one over the node of a goal literal and
  that of the fact that satisfies it; the open goals and the actions are targets, and the call takes the expansion of
  the rows), or ``links`` (rows with a state each that name the row before them and an action of the call: the states
  of a window with the node of the action chosen in each, the facts that a row adds to the one before it, and the facts
  and goals that every applicable action gives);
- ``window``: H, the sequence items per row (the newest ``KEEP`` are retained); ``candidates``: K, the object rows
  per row.

The inputs are those of ``encoding_ab.make_inputs`` (rows of shuffled instances) and the definition's: ``previous``
(another walk state of the row's instance), ``cand_count`` / ``cand_objects`` (counts cycling over 0..K, empty and
full lists included) and the ring ``trace_count`` / ``trace_head`` / ``trace_dt`` / ``trace_act`` (counts cycling
over 0..H, heads random). The domain is Blocks (the definition reads ``on`` and ``clear``). The event definitions read
any domain: their ring ``log_count`` / ``log_head`` / ``log_dt`` (counts cycling over 0..H, heads random) carries per
item the masks ``log_pos`` / ``log_neg`` and the action ``log_schema`` / ``log_binding`` of ``encoding_ab.make_inputs``'s
history (literals of other walk states of the row's instance, actions from the rows' expansions).
"""

import importlib.util
from pathlib import Path

KEEP = 8
DEFINITIONS = ("worked", "preset-and-worked", "facts", "object-rows", "sequence", "events", "events-targets", "nodes",
               "links")


def _harness():
    spec = importlib.util.spec_from_file_location("encoding_ab_harness", Path(__file__).with_name("encoding_ab.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def definition(name):
    """The EncodingSpec of a workload's ``definition`` and its input handles by name."""
    from mymyr.encoding import EncodingSpec

    if name not in DEFINITIONS:
        raise ValueError(f"unknown definition {name!r} (one of {', '.join(DEFINITIONS)})")
    spec = EncodingSpec.preset(goal_derivations=()) if name == "preset-and-worked" else EncodingSpec()
    inputs = {}
    worked = name in ("worked", "preset-and-worked")
    if worked or name == "facts":
        previous = inputs["previous"] = spec.input.state_words("previous")
        on, before = spec.state.facts("on", arity=2), previous.facts("on", arity=2)
        added, kept = on - before, on & before
        spec.relation("added_on", each=added, slots=added.objects)
        spec.relation("kept_on", each=kept, slots=kept.objects)
        clear = spec.state.facts("clear", arity=1)
        spec.relation("clear_now", each=clear, slots=clear.objects)
    if worked or name == "object-rows":
        candidates = inputs["candidates"] = spec.input.rows("candidates")
        spec.relation("proposed", each=candidates, slots=candidates.objects("objects", 2))
        pair = candidates.objects("objects", 2)
        spec.relation("proposed_twice", each=candidates, slots=(pair, pair))
    if name in ("events", "events-targets"):
        from mymyr.encoding import EventNames, event_relations

        log = inputs["log"] = spec.input.rows("log", keep_last=KEEP)
        observed, taken = log.signed_masks("observed"), log.bindings("taken")
        step = spec.entities("step", log, fields={"dt": log.field("dt")})
        names = EventNames(literal=lambda p, sign: ("+" if sign > 0 else "-") + p.name + "/" + p.arity,
                           action=lambda a: "do:" + a.name + "/" + a.arity, group="event")
        event_relations(spec, step, observed, taken, names=names, targets=name == "events-targets")
    if name == "nodes":
        p, a, state = spec.each_domain_predicate(static=False), spec.each_normalized_action_family(), spec.state
        met, unmet = spec.goal.split(state)
        fact, move = spec.entities("fact", state.facts(p)), spec.entities("move", spec.actions.of(a))
        goal = spec.entities("goal", {"met": met, "unmet": unmet})
        now, does = state.facts(p), spec.actions.of(a)
        spec.relation(p.name, now, fact[now] + now.objects)
        spec.relation(a.name + "!", does, move[does] + does.objects)
        for sign, mark in ((1, "[+]"), (-1, "[-]")):
            want = spec.goal.facts(p, sign)
            both = want & now
            spec.relation(mark + p.name, want, goal[want] + want.objects)
            spec.relation(mark + p.name + "@", both, fact[both] + goal[both])
        spec.targets("unmet", goal[unmet])
        spec.targets("move", move)
    if name == "links":
        p, a, now = spec.each_domain_predicate(static=False), spec.each_normalized_action_family(), spec.state
        inputs["visits"] = spec.input.rows("visits")
        visits, actions = inputs["visits"], spec.actions
        state, act = visits.states("state"), visits.ref("act", actions, optional=True)
        before = visits.ref("before", visits, optional=True)
        visit, move = spec.entities("visit", visits), spec.entities("move", actions.of(a))
        goal = spec.entities("goal", spec.goal)
        spec.relation("follows", visits, visit[before] + visit[visits])
        spec.relation("chose", visits, visit[visits] + move[act])
        new = state.facts(p) - state[before].facts(p)
        spec.relation("new_" + p.name, new, visit[new] + new.objects)
        adds = actions.after.facts(p) - now.facts(p)
        spec.relation("adds_" + p.name, adds, move[adds] + adds.objects)
        gain = spec.goal.facts(p, 1).false_in(now).true_in(actions.after)
        spec.relation("reaches_" + p.name, gain, move[gain] + goal[gain])
    if worked or name == "sequence":
        trace = inputs["trace"] = spec.input.rows("trace", keep_last=KEEP)
        step = spec.entities("step", trace,
                             fields={"dt": trace.field("dt"), "act": trace.field("act")})
        spec.relation("step_item", each=trace, slots=step[trace.item])
        pair = trace.pairs(0, 1)
        spec.relation("next_step", each=pair, slots=(step[pair.left], step[pair.right]))
    return spec, inputs


def make_inputs(workload, context):
    """The rows of ``encoding_ab.make_inputs`` and the arrays of every input of the worked definition."""
    import numpy as np

    arrays = _harness().make_inputs(dict(workload, history=0, goals=False), context)
    rows, ids = arrays["rows"], arrays["task_ids"]
    n, H, K = len(rows), int(workload.get("window", 4)), int(workload.get("candidates", 4))
    rng = np.random.default_rng(workload.get("seed", 1) + 101)
    objects = np.array([len(task.objects) for task in context.tasks()], np.int64)[ids]
    previous = np.zeros_like(rows)
    for instance in np.unique(ids):
        rows_of = np.flatnonzero(ids == instance)
        previous[rows_of] = rows[np.roll(rows_of, 1)]
    count = (np.arange(n) % (K + 1)).astype(np.int32)
    cand = (rng.integers(0, 1 << 30, size=(n, K, 2)) % objects[:, None, None]).astype(np.int32)
    cand[np.arange(K)[None, :] >= count[:, None]] = -1
    trace_count = (np.arange(n) % (H + 1)).astype(np.int32)
    arrays.update(previous=previous, cand_count=count, cand_objects=cand, trace_count=trace_count,
                  trace_head=(rng.integers(0, max(H, 1), size=n) if H else np.zeros(n)).astype(np.int32),
                  trace_dt=rng.integers(-64, 64, size=(n, H)).astype(np.int32),
                  trace_act=rng.integers(0, 1000, size=(n, H)).astype(np.int32))
    if workload.get("definition") == "links":
        head, first = arrays["trace_head"], rng.integers(0, 100, size=n).astype(np.int32)
        serial = first[:, None] + (np.arange(H) - head[:, None]) % max(H, 1)  # of the row in each slot
        states = np.stack([np.zeros_like(rows)] * H, 1) if H else np.zeros((n, 0, rows.shape[1]), rows.dtype)
        for instance in np.unique(ids):
            rows_of = np.flatnonzero(ids == instance)
            states[rows_of] = rows[rng.choice(rows_of, (len(rows_of), H))]
        arrays.update(visit_first=first, visit_state=states, visit_before=(serial - 1).astype(np.int32),
                      visit_act=rng.integers(-1, 1, size=(n, H)).astype(np.int32))
    if str(workload.get("definition", "")).startswith("events"):
        log = _harness().make_inputs(dict(workload, history=H, goals=False, options={"history_actions": True}), context)
        arrays.update(log_count=(np.arange(n) % (H + 1)).astype(np.int32),
                      log_head=(rng.integers(0, max(H, 1), size=n) if H else np.zeros(n)).astype(np.int32),
                      log_dt=rng.integers(-64, 64, size=(n, H)).astype(np.int32),
                      log_pos=log["history_pos"], log_neg=log["history_neg"],
                      log_schema=log["history_schema"], log_binding=log["history_binding"])
    return arrays


def RelationCall(workload, context):  # noqa: N802 (a setup is called like a class)
    """The timed call of a relation-definition workload: ``encoding_ab.LegacyCall`` with the definition's encoder,
    ``inputs=`` and ``actions=`` (host arrays or device tensors), capacities sized from an exact host call."""
    from mymyr import encoding, rl

    harness = _harness()

    class Call(harness.LegacyCall):
        def __init__(self):
            self.workload = workload
            arrays = context.inputs
            spec, handles = definition(workload["definition"])
            self.encoder = encoding.FlatRelationEncoder(context.table(), spec=spec, **workload.get("options", {}))
            self.device = workload["backend"] == "python-device"
            self.mode = workload.get("mode", "exact")
            self.threads = int(workload.get("threads", 1))
            put = self._put if self.device else (lambda a: a)
            self.rows, self.task_ids = put(arrays["rows"]), put(arrays["task_ids"])

            def inputs(put):
                out = {}
                if "previous" in handles:
                    out["previous"] = put(arrays["previous"])
                if "candidates" in handles:
                    out["candidates"] = (put(arrays["cand_count"]), put(arrays["cand_objects"]))
                if "trace" in handles:
                    out["trace"] = encoding.RowRing(put(arrays["trace_count"]), put(arrays["trace_head"]),
                                                    dt=put(arrays["trace_dt"]), act=put(arrays["trace_act"]))
                if "visits" in handles:
                    out["visits"] = encoding.RowRing(
                        put(arrays["trace_count"]), put(arrays["trace_head"]), put(arrays["visit_first"]),
                        state=put(arrays["visit_state"]), before=put(arrays["visit_before"]),
                        act=put(arrays["visit_act"]))
                if "log" in handles:
                    out["log"] = {"count": put(arrays["log_count"]), "head": put(arrays["log_head"]),
                                  "dt": put(arrays["log_dt"]),
                                  "observed": {"pos": put(arrays["log_pos"]), "neg": put(arrays["log_neg"])},
                                  "taken": {"schema": put(arrays["log_schema"]), "binding": put(arrays["log_binding"])}}
                return out

            self.kwargs = {"inputs": inputs(put)} if handles else {}
            more = {}
            if self.encoder.reads_actions:
                more["actions"] = rl.expand(context.table(), arrays["rows"], arrays["task_ids"])
                self.kwargs["actions"] = more["actions"] if not self.device else rl.expand(
                    context.table(), self.rows, self.task_ids, framework="torch")
            if not self.device:
                self.kwargs["threads"] = self.threads
            self.capacities = None
            if self.mode in ("capacity", "replay"):
                exact = self.encoder.encode(arrays["rows"], arrays["task_ids"], inputs=inputs(lambda a: a), **more)
                caps = self._capacities(exact, len(arrays["rows"]))
                sets = [c["name"] for c in self.encoder.signature["collections"]]
                if sets:
                    caps["collections"] = {name: max(len(exact.nodes(name).entity), 1) for name in sets}
                self.capacities = caps
            self.graph = self.out = None
            if self.mode == "replay":
                self._capture()

    return Call()
