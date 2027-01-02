"""The task writers (Task.to_text, Task.to_pddl, mymyr.write_pddl): every vendored task reads back as the same task.

A task read back from its PDDL is usually identical (equal ``to_text()``). Where normalization numbers things
differently the second time (a goal written back as a formula compiles into other derived helper predicates; a text
task's parameter types become PDDL types), the two tasks must have the same objects, predicates, functions, actions
and initial state, and agree on seeded random walks: the applicable actions, the atoms, the numeric values and the goal
test of every state, and the walk's cost under the metric.
"""

import pathlib

import pytest

import mymyr
from mymyr import search

if not hasattr(mymyr, "Domain"):
    pytest.skip("built without the loki front end", allow_module_level=True)

DATA = pathlib.Path(__file__).resolve().parents[2] / "tests/data"


def _pddl_pairs():
    """(domain, problem) of every vendored PDDL problem: a directory's problems with its one domain file, else with the
    domain file named after the problem."""
    out = []
    for d in sorted({p.parent for p in DATA.rglob("*.pddl")}):
        files = sorted(d.glob("*.pddl"))
        domains = [f for f in files if "domain" in f.name.lower()]
        for p in (f for f in files if f not in domains):
            named = [dm for dm in domains if p.stem in dm.stem or dm.stem.replace("domain", "").strip("-_") == p.stem]
            if len(domains) == 1:
                out.append((domains[0], p))
            elif len(named) == 1:
                out.append((named[0], p))
            elif p.name == "conditional_problem.pddl":
                out.append((d / "conditional_domain.pddl", p))
            elif p.name == "test_problem.pddl" and (d / "domain.pddl").exists():
                out.append((d / "domain.pddl", p))
    return out


PDDL_PAIRS = _pddl_pairs()
TEXT_TASKS = sorted(p for p in DATA.rglob("*.txt") if p.parent.name in ("tasks", "tasks_iw", "numeric_tasks"))


def _id(path):
    return str(path.relative_to(DATA))


def _read_pddl(domain_text, problem_text):
    return mymyr.Task(mymyr.Domain.from_string(domain_text).instantiate_string(problem_text))


def _written(text, prefix="helper"):
    """The atom or predicate text with the domain's helpers named as the PDDL writer spells them (@domain-<k> ->
    helper-domain-<k>, unless that names a declared predicate); a task read back from PDDL declares them so."""
    return text.replace("(@domain-", f"({prefix}-domain-")


def _signature(t):
    f = t.formalism
    s = t.initial_state
    return {
        "objects": sorted(t.objects),
        "predicates": sorted((_written(f"({p.name})"), p.arity) for p in f.predicates if p.helper != "problem"),
        "functions": sorted((x.name, x.arity) for x in f.functions),
        "actions": sorted({x.name for x in f.schemas}),
        "atoms": sorted(_written(str(a)) for a in s.atoms()),
        "numeric": sorted(zip(t.numeric_names, [round(v, 9) for v in s.numeric_values()])),
        "goal": s.is_goal(),
    }


def _walk(t, seed, steps=150):
    """A seeded random walk: per state its applicable actions, atoms, numeric values and goal test; then the cost of
    the walk's actions under the task's metric."""
    out, plan = [], []
    s = t.initial_state
    x = seed
    for _ in range(steps):
        acts = sorted(t.applicable_actions(s), key=str)
        out.append(([str(a) for a in acts], sorted(str(a) for a in s.atoms()),
                    sorted(zip(t.numeric_names, [round(v, 9) for v in s.numeric_values()])), s.is_goal()))
        if not acts:
            break
        x = (x * 6364136223846793005 + 1442695040888963407) % (1 << 64)
        a = acts[(x >> 33) % len(acts)]
        plan.append(a)
        s = t.apply(s, a)
    v = search.validate_plan(t, plan)
    return out, round(v.cost, 9)


def assert_same_task(a, b):
    # a task read from a text that names no constants has none marked, its PDDL declares those the domain mentions
    a_text, b_text = (t.formalism.to_text(encoding_goal=True, constants=False) for t in (a, b))
    if a_text == b_text:
        return
    assert _signature(a) == _signature(b)
    for seed in (1, 2, 3):
        assert _written_walk(_walk(a, seed)) == _walk(b, seed), seed


def _written_walk(walk, prefix="helper", keep=lambda atom: True):
    steps, cost = walk
    return [(acts, sorted(_written(x, prefix) for x in atoms if keep(x)), values, goal)
            for acts, atoms, values, goal in steps], cost


@pytest.mark.parametrize("pair", PDDL_PAIRS, ids=lambda p: _id(p[1]))
def test_pddl_reads_back_as_the_same_task(pair):
    a = mymyr.Task.from_pddl(*pair)
    domain, problem = a.to_pddl()
    assert_same_task(a, _read_pddl(domain, problem))


@pytest.mark.parametrize("path", TEXT_TASKS, ids=_id)
def test_text_reads_back_identically_and_as_pddl(path, tmp_path):
    a = mymyr.Task.from_text(path)
    (tmp_path / "task.txt").write_text(a.to_text())
    assert mymyr.Task.from_text(tmp_path / "task.txt").to_text() == a.to_text()
    assert_same_task(a, _read_pddl(*a.to_pddl()))


def _domains():
    by = {}
    for d, p in PDDL_PAIRS:
        by.setdefault(d, []).append(p)
    return sorted((d, ps) for d, ps in by.items() if len(ps) > 1)


@pytest.mark.parametrize("group", _domains(), ids=lambda g: _id(g[0]))
def test_one_domain_serves_every_problem(group):
    domain, problems = group
    tasks = [mymyr.Task.from_pddl(domain, p) for p in problems]
    text, problem_texts = mymyr.write_pddl(tasks)
    assert len(problem_texts) == len(tasks)
    d = mymyr.Domain.from_string(text)
    for a, pt in zip(tasks, problem_texts):
        assert_same_task(a, mymyr.Task(d.instantiate_string(pt)))


def test_a_start_state_is_written_as_the_initial_state(blocks):
    s = blocks.initial_state
    for _ in range(5):
        s = blocks.apply(s, sorted(blocks.applicable_actions(s), key=str)[-1])
    b = _read_pddl(*blocks.to_pddl(start=s))
    assert sorted(map(str, b.initial_state.atoms())) == sorted(map(str, s.atoms()))
    assert b.to_pddl()[1] == blocks.to_pddl(start=s)[1]


def test_numeric_start_state():
    d = DATA / "pddl/counters"
    t = mymyr.Task.from_pddl(d / "domain.pddl", d / "p01.pddl")
    s = t.apply(t.initial_state, sorted(t.applicable_actions(t.initial_state), key=str)[0])
    b = _read_pddl(*t.to_pddl(start=s))
    assert dict(zip(b.numeric_names, b.initial_state.numeric_values())) == dict(
        zip(t.numeric_names, s.numeric_values()))


HELPERS = """(define (domain h) (:requirements :adl :derived-predicates)
 (:predicates (p ?x) (q ?x) {declared})
 (:action act :parameters (?x) :precondition (forall (?y) (or (p ?y) (q ?y))) :effect (p ?x)))"""
HELPERS_PROBLEM = "(define (problem h1) (:domain h) (:objects a b) (:init (q a)) (:goal (or (p a) (p b))))"


@pytest.mark.parametrize("declared", ["", "(helper-domain-0)", "(helper-domain-0) (helper_-domain-0 ?x)"])
def test_helpers_are_written_under_fresh_pddl_names(declared):
    a = _read_pddl(HELPERS.format(declared=declared), HELPERS_PROBLEM)
    assert [(p.name, p.helper) for p in a.formalism.predicates if p.helper] == [("@domain-0", "domain"), ("@problem-0", "problem")]
    domain, problem = a.to_pddl()
    written = "helper" + "_" * declared.count("helper") + "-domain-0"
    assert f"(:derived ({written})" in domain and "@" not in domain + problem
    b = _read_pddl(domain, problem)
    names = {p.name: p.helper for p in b.formalism.predicates}
    assert names[written] is None  # declared by the written domain
    assert [n for n, h in names.items() if h] == ["@problem-0"]  # the goal, written as a formula, compiles again
    declared_only = lambda atom: "@problem-" not in atom  # noqa: E731
    for seed in (1, 2):
        assert _written_walk(_walk(a, seed), written[: -len("-domain-0")], declared_only) == \
               _written_walk(_walk(b, seed), keep=declared_only)


def test_write_pddl_needs_tasks_of_one_domain(blocks):
    d = DATA / "pddl/counters"
    other = mymyr.Task.from_pddl(d / "domain.pddl", d / "p01.pddl")
    with pytest.raises(ValueError):
        mymyr.write_pddl([blocks, other])
    with pytest.raises(ValueError):
        mymyr.write_pddl([])


@pytest.mark.parametrize("choice", ["", "(probabilistic 1/2 (w u))"])
@pytest.mark.parametrize("collapse", [True, False])
def test_a_disjunct_that_adds_a_parameter_leaves_the_effect_as_it_was(choice, collapse):
    """Only one disjunct of the precondition has a variable, so the action splits into copies of unequal arity; their
    effects list the same literals, but not always in one order."""
    domain = f"""(define (domain split) (:requirements :adl :probabilistic-effects)
 (:types t s - object) (:constants k - t u - s)
 (:predicates (r ?x - t ?y - object) (z) (st ?x - object) (w ?x - s))
 (:action go :parameters ()
   :precondition (or (= k u) (exists (?v - s) (not (st ?v))))
   :effect (and (forall (?y - t) (and (not (r ?y k)) (z))) {choice})))"""
    problem = "(define (problem p) (:domain split) (:objects a b - t c - s) (:init (z) (r a k)) (:goal (z)))"
    task = mymyr.Task(mymyr.Domain.from_string(domain).instantiate_string(problem, collapse_unused_parameters=collapse))
    assert task.schemas == ["go", "go"]
    written, problems = mymyr.write_pddl([task])
    assert written.count("(:action go") == 1
    again = mymyr.Task(
        mymyr.Domain.from_string(written).instantiate_string(problems[0], collapse_unused_parameters=collapse))
    assert again.schemas == task.schemas and again.is_probabilistic == task.is_probabilistic
    if task.is_probabilistic:
        assert [again.outcomes(a) for a in range(2)] == [task.outcomes(a) for a in range(2)]
    else:
        assert again.to_text() == task.to_text()


@pytest.mark.parametrize("collapse", [True, False])
def test_a_task_read_from_text_writes_a_disjunct_that_adds_a_parameter(tmp_path, collapse):
    """The text keeps which parameters a disjunct added, so the copies of the action write as one."""
    domain = """(define (domain split) (:requirements :adl)
 (:types t s - object) (:constants k - t u - s)
 (:predicates (r ?x - t ?y - object) (z) (st ?x - object))
 (:action go :parameters ()
   :precondition (or (= k u) (exists (?v - s) (not (st u))))
   :effect (forall (?y - t) (and (not (r ?y k)) (z)))))"""
    problem = "(define (problem p) (:domain split) (:objects a b - t c - s) (:init (z)) (:goal (z)))"
    task = mymyr.Task(mymyr.Domain.from_string(domain).instantiate_string(problem, collapse_unused_parameters=collapse))
    path = tmp_path / "task.txt"
    path.write_text(task.to_text())
    read = mymyr.Task.from_text(str(path))
    assert read.to_text() == task.to_text()
    written, _ = mymyr.write_pddl([read])
    assert written.count("(:action go") == 1


SPLIT_TEXT = """O 2
P 3
F 1 p
F 1 q
F 0 z
SI 0
FI 2
0 0
2
G 1
1 1 0
A 2
go 1 0
L 1
0 1 0
E 1
{extra}
L 0
F 1
1 1 {term}
go 1 0
L 1
2 1
E 1
{extra}
L 0
F 1
1 1 {term}
"""


def test_an_effect_may_not_use_a_parameter_that_a_disjunct_added(tmp_path):
    path = tmp_path / "split.txt"
    path.write_text(SPLIT_TEXT.format(extra=1, term=1))  # its own forall variable: fine
    written, _ = mymyr.write_pddl([mymyr.Task.from_text(str(path))])
    assert written.count("(:action go") == 1
    path.write_text(SPLIT_TEXT.format(extra=0, term=0))  # the added parameter
    with pytest.raises(RuntimeError, match="uses a parameter that a disjunct of its precondition added"):
        mymyr.Task.from_text(str(path))


@pytest.mark.parametrize(
    "actions",
    [
        "(:action a0 :parameters (?x0 - t) :precondition (and (not (q k)) (or (exists (?e0 - t) (and (w ?e0 k))) "
        "(and (st k)) (and (st ?x0) (w ?x0 ?x0)))) "
        ":effect (and (not (p k)) (forall (?y - t) (and (r k k) (z) (p ?y)))))",
        "(:action a0 :parameters (?x0 - t ?x1 - t) :precondition (and (p ?x1) "
        "(or (exists (?e0 - t) (st ?e0)) (w ?x0 ?x1))) :effect (and (q ?x1) (p k)))",
        "(:action a0 :parameters (?x0 - t ?x1 - t) :precondition (or (exists (?e0 - t ?e1 - t) (and (q ?x1) (z))) "
        "(and (p ?x0) (st ?x1))) :effect (forall (?y - t) (when (r ?y ?x1) (q ?y))))",
    ],
)
def test_a_task_from_text_with_collapsed_parameters_writes_a_domain_that_reads_back(tmp_path, actions):
    domain = ("(define (domain d) (:requirements :adl) (:types t) (:constants k - t) "
              "(:predicates (p ?a0 - t) (q ?a0 - t) (r ?a0 - t ?a1 - t) (z) (st ?a0 - t) (w ?a0 - t ?a1 - t)) "
              + actions + ")")
    problem = "(define (problem p) (:domain d) (:objects a b - t) (:init (z) (p a) (st b) (w a b)) (:goal (q a)))"
    task = mymyr.Task(mymyr.Domain.from_string(domain).instantiate_string(problem, collapse_unused_parameters=True))
    path = tmp_path / "task.txt"
    path.write_text(task.to_text())
    written, problems = mymyr.write_pddl([mymyr.Task.from_text(str(path))])
    assert written.count("(:action a0") == 1
    again = mymyr.Task(
        mymyr.Domain.from_string(written).instantiate_string(problems[0], collapse_unused_parameters=True))
    assert again.schemas == task.schemas
    assert len(again.successor_states(again.initial_state)) == len(task.successor_states(task.initial_state))


@pytest.mark.parametrize(
    "precondition, effect",
    [
        ("(or (a) (b))", "(and (c) (assign (f) 5) (increase (f) 2))"),
        ("(or (z) (exists (?e - t) (q ?e)))", "(forall (?y - t) (and (increase (g ?y) 1) (increase (g k) 2)))"),
    ],
)
def test_copies_of_an_action_with_numeric_effects_are_written_once(tmp_path, precondition, effect):
    domain = f"""(define (domain d) (:requirements :adl :numeric-fluents) (:types t) (:constants k - t)
 (:predicates (a) (b) (c) (z) (q ?x - t)) (:functions (f) - number (g ?x - t) - number)
 (:action go :parameters () :precondition {precondition} :effect {effect}))"""
    problem = """(define (problem p) (:domain d) (:objects o - t)
 (:init (a) (b) (z) (q o) (= (f) 1) (= (g k) 0) (= (g o) 0))
 (:goal (z)))"""
    task = mymyr.Task(mymyr.Domain.from_string(domain).instantiate_string(problem))
    path = tmp_path / "task.txt"
    path.write_text(task.to_text())
    for x in (task, mymyr.Task.from_text(str(path))):
        written, _ = mymyr.write_pddl([x])
        assert written.count("(:action go") == 1


@pytest.mark.parametrize(
    "effect, old, new",
    [
        ("(increase (h) (f k))", "increase 1 1 s 0 -1", "increase 1 1 s 0 0"),
        ("(when (> (f k) 0) (done))", "> 1 s 0 -1 1 c 0", "> 1 s 0 0 1 c 0"),
        ("(increase (total-cost) (f k))", "NA increase 1 s 0 -1", "NA increase 1 s 0 0"),
        ("(increase (f k) 1)", "increase 1 -1 1 c 1", "increase 1 0 1 c 1"),
    ],
    ids=["value", "condition", "total-cost", "target"],
)
def test_no_numeric_part_of_an_effect_may_use_a_parameter_that_a_disjunct_added(tmp_path, effect, old, new):
    domain = f"""(define (domain d) (:requirements :adl :numeric-fluents :action-costs) (:constants k)
 (:predicates (p ?a) (z) (done)) (:functions (f ?a) - number (h) - number (total-cost) - number)
 (:action go :parameters () :precondition (or (and (z) (z)) (exists (?e) (p ?e))) :effect {effect}))"""
    problem = """(define (problem p) (:domain d) (:objects a)
 (:init (p a) (= (f k) 1) (= (f a) 1) (= (h) 0) (= (total-cost) 0)) (:goal (z)))"""
    text = mymyr.Task(mymyr.Domain.from_string(domain).instantiate_string(problem)).to_text()
    path = tmp_path / "task.txt"
    path.write_text(text)
    assert mymyr.write_pddl([mymyr.Task.from_text(str(path))])[0].count("(:action go") == 1
    copy = text.index("\ngo 1 0")  # the copy with the added parameter; the value of the other one is the constant
    assert old in text[copy:]
    path.write_text(text[:copy] + text[copy:].replace(old, new, 1))
    with pytest.raises(RuntimeError, match="uses a parameter that a disjunct of its precondition added"):
        mymyr.Task.from_text(str(path))


def test_the_outcomes_of_a_probabilistic_action_share_its_numeric_effects_on_fluents():
    domain = """(define (domain d) (:requirements :adl :numeric-fluents :action-costs :probabilistic-effects)
 (:types t) (:constants k - t) (:predicates (p ?a - t) (q ?a - t) (z))
 (:functions (f ?a - t) - number (total-cost) - number)
 (:action go :parameters (?x - t) :precondition (p ?x)
  :effect (and (increase (f ?x) 2) (when (q ?x) (decrease (f k) 1)) (increase (total-cost) 1)
               (probabilistic 1/3 (and (q ?x) (increase (total-cost) 2)) 1/4 (z)))))"""
    problem = """(define (problem e) (:domain d) (:objects a - t)
 (:init (p a) (= (f a) 1) (= (f k) 1) (= (total-cost) 0)) (:goal (z)))"""
    task = mymyr.Task(mymyr.Domain.from_string(domain).instantiate_string(problem))
    written, problems = mymyr.write_pddl([task])
    # the numeric effects on fluents are written around the choice, the cost stays in the outcomes
    assert written.count("(probabilistic") == 1
    assert written.index("(increase (f ") < written.index("(probabilistic")
    assert written.index("(when (q ") < written.index("(probabilistic")
    again = mymyr.Task(mymyr.Domain.from_string(written).instantiate_string(problems[0]))
    assert again.to_text() == task.to_text()
