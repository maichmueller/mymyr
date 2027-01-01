"""Probabilistic effects (PPDDL): the outcomes of actions, their probabilities, the determinization, and the refusal of
everything that plans or enumerates. Applicability, successors and probabilities are compared with an evaluation of the
PDDL that shares nothing with mymyr (probabilistic_reference.py)."""

import pickle
from fractions import Fraction

import pytest

from conftest import ROOT
from probabilistic_reference import Reference

mymyr = pytest.importorskip("mymyr")
if not hasattr(mymyr, "Domain"):
    pytest.skip("built without the PDDL front end", allow_module_level=True)

DATA = ROOT / "tests/data/probabilistic"
NAMES = ["tires", "arms", "courier", "relay"]


def load(name, **options):
    return mymyr.Task.from_pddl(DATA / f"{name}.pddl", DATA / f"{name}-p1.pddl", **options)


def pddl(effect, pre="(p ?x)", requirements="", functions="", init="(p a)", reward_metric="", extra=""):
    domain = f"""(define (domain d)
  (:requirements :typing :probabilistic-effects{requirements})
  (:types t)
  (:predicates (p ?x - t) (q ?x - t) (r ?x - t))
  {functions}
  (:action go :parameters (?x - t) :precondition {pre}
    :effect {effect}){extra})"""
    problem = f"(define (problem e) (:domain d) (:objects a b - t) (:init {init}) (:goal (q a)){reward_metric})"
    return domain, problem


def build(domain, problem, collapse_unused_parameters=True, **options):
    parsed = mymyr.Domain.from_string(domain, **options)
    return mymyr.Task(parsed.instantiate_string(problem, collapse_unused_parameters=collapse_unused_parameters))


def atoms(state):
    return frozenset(tuple(str(a)[1:-1].split()) for a in state.atoms())


@pytest.mark.parametrize("collapse", [True, False])
@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("written", [False, True], ids=["", "written"])
def test_against_the_reference(written, name, collapse, tmp_path):
    """`written`: mymyr reads the task back from what write_pddl writes of it; the reference reads the original."""
    task = load(name, collapse_unused_parameters=collapse)
    if written:
        domain, problems = mymyr.write_pddl([task])
        task = build(domain, problems[0], collapse_unused_parameters=collapse)
    det = task.determinized()
    reference = Reference(DATA / f"{name}.pddl", DATA / f"{name}-p1.pddl")
    action = det.determinization.action.tolist()
    exact = det.determinization.exact

    assert task.is_probabilistic and not det.is_probabilistic
    assert det.num_schemas == len(action) > task.num_schemas == len(task.schemas)
    assert det.schemas[: task.num_schemas] == task.schemas
    for a in range(task.num_schemas):
        outcomes = task.outcomes(a)
        assert sum(o.probability for o in outcomes) == 1
        assert [o.index for o in outcomes] == list(range(len(outcomes)))
        assert [o.schema for o in outcomes if o.index == 0] == [a]
        assert all(action[o.schema] == a and exact[o.schema] == o.probability for o in outcomes)

    seen = {reference.initial: det.initial_state}
    queue = [reference.initial]
    while queue:
        expected_state = queue.pop()
        state = seen[expected_state]
        assert atoms(state) == expected_state
        own = task.applicable_actions(det.translate(state, task))
        theirs = det.applicable_actions(state)
        labels = [(a.schema, a.binding) for a in own]
        assert labels == [(a.schema, a.binding) for a in theirs if a.schema < task.num_schemas]
        # the r-th binding of every outcome is that of the action
        for s in range(det.num_schemas):
            assert [a.binding for a in theirs if a.schema == s] == [b for k, b in labels if k == action[s]]
        named = [(a.name, tuple(a.objects)) for a in own]
        expected = reference.applicable(expected_state)
        assert set(named) == set(expected)
        if len(set(task.schemas)) == task.num_schemas:  # no action is split in two by a disjunction
            assert named == expected

        successors = det.successors(state)
        costs = mymyr.rl.expand(det, [state], costs=True).cost.tolist()
        assert len(successors) == len(costs) == len(theirs)
        found = {}
        for (label, after), cost in zip(successors, costs):
            distribution = found.setdefault((action[label.schema], label.binding), {})
            key = (atoms(after), cost if name == "courier" else 0)
            distribution[key] = distribution.get(key, 0) + exact[label.schema]
            if atoms(after) not in seen:
                seen[atoms(after)] = after
                queue.append(atoms(after))
        for a in own:
            distribution = reference.successors(expected_state, a.name, tuple(a.objects))
            assert found[(a.schema, a.binding)] == distribution
    assert len(seen) > 5


def test_outcomes_in_the_order_of_the_text():
    task = load("tires")
    assert task.schemas == ["drive", "load", "change"]
    assert task.determinized().schemas == ["drive", "load", "change", "drive@1", "change@1"]
    assert task.outcomes("drive") == (mymyr.Outcome(0, Fraction(2, 5), 0),
                                      mymyr.Outcome(1, Fraction(3, 5), 3))
    assert task.outcomes("load") == (mymyr.Outcome(0, Fraction(1), 1),)
    det = task.determinized()
    assert det.determinization.action.tolist() == [0, 1, 2, 0, 2]
    assert det.determinization.probability.tolist() == [0.4, 1.0, 0.5, 0.6, 0.5]
    assert task.determinization is None and load("tires").determinization is None
    assert task.determinized() is det


def test_the_requirements_name_what_the_domain_needs():
    task = load("tires")  # declares :probabilistic-effects alone
    names = [r.lstrip(":") for r in task.formalism.requirements]
    assert names.count("probabilistic-effects") == 1 and "non-deterministic" not in names
    determinized = mymyr.write_pddl([task.determinized()])[0].split("\n")[1]
    assert "probabilistic-effects" not in determinized and "non-deterministic" not in determinized


def test_independent_choices_and_equal_outcomes():
    half = "(probabilistic 0.5 (q ?x))"
    # two equal choices stay two choices: nothing 1/4, q 3/4
    task = build(*pddl(f"(and {half} {half})"))
    assert [o.probability for o in task.outcomes("go")] == [Fraction(3, 4), Fraction(1, 4)]
    # equal outcomes are one, one of probability zero is none
    task = build(*pddl("(probabilistic 1/4 (q ?x) 0 (r ?x) 0.25 (q ?x))"))
    assert [o.probability for o in task.outcomes("go")] == [Fraction(1, 2), Fraction(1, 2)]
    # a choice of one certain outcome is no choice: an ordinary task
    task = build(*pddl("(probabilistic 1.0 (q ?x))"))
    assert not task.is_probabilistic and task.schemas == ["go"]
    # decimals and fractions are exact
    task = build(*pddl("(probabilistic 0.1 (q ?x) 2e-1 (r ?x) 7/10 (p ?x))"))
    assert [o.probability for o in task.outcomes("go")] == [Fraction(1, 10), Fraction(1, 5), Fraction(7, 10)]


def test_equal_increases_of_an_outcome_add_up():
    task = build(*pddl("(probabilistic 0.5 (and (q ?x) (increase (total-cost) 1) (increase (total-cost) 1)))",
                       functions="(:functions (total-cost) - number)", requirements=" :action-costs",
                       init="(p a) (= (total-cost) 0)", reward_metric=" (:metric minimize (total-cost))"))
    det = task.determinized()
    assert mymyr.rl.expand(det, [det.initial_state], costs=True).cost.tolist() == [2.0, 0.0]


def test_a_parameter_that_one_outcome_uses_stays_in_all():
    domain, problem = pddl("(probabilistic 0.5 (q ?x))", pre="(and)")
    task = build(domain, problem)
    det = task.determinized()
    assert [a.arity for a in det.applicable_actions(det.initial_state)] == [1, 1, 1, 1]
    assert [str(a) for a in task.applicable_actions(task.initial_state)] == ["(go a)", "(go b)"]


def test_rewards_are_refused_or_ignored():
    domain, problem = pddl("(probabilistic 0.5 (and (q ?x) (increase (reward) 4)))", requirements=" :rewards",
                           functions="(:functions (reward))", init="(p a) (= (reward) 0)",
                           reward_metric=" (:goal-reward 100) (:metric maximize (reward))")
    with pytest.raises(mymyr.PddlError, match="rewards"):
        build(domain, problem)
    task = build(domain, problem, rewards="ignore")
    assert [o.probability for o in task.outcomes("go")] == [Fraction(1, 2)] * 2
    assert pickle.loads(pickle.dumps(task)).outcomes("go") == task.outcomes("go")
    with pytest.raises(ValueError, match="'refuse' or 'ignore'"):
        mymyr.Domain.from_string(domain, rewards="keep")


REFUSED = {
    "forall": ("(forall (?y - t) (probabilistic 0.5 (q ?y)))", {"requirements": " :conditional-effects"}, "inside forall has exponentially many outcomes"),
    "negative": ("(probabilistic -0.5 (q ?x))", {}, "probabilit"),
    "above_one": ("(probabilistic 0.75 (q ?x) 0.5 (r ?x))", {}, "more than 1"),
    "expression": ("(probabilistic (/ 1 2) (q ?x))", {}, "probabilit"),
    "oneof": ("(oneof (q ?x) (r ?x))", {"requirements": " :non-deterministic"}, "probabilistic"),
    "initial_state": ("(q ?x)", {"init": "(p a) (probabilistic 0.5 (q a))"}, "bank of starts"),
    "numeric": ("(probabilistic 0.5 (increase (f) 1))",
                {"functions": "(:functions (f) - number)", "requirements": " :numeric-fluents",
                 "init": "(p a) (= (f) 0)"}, "only total-cost may differ"),
    "fluent_cost": ("(and (increase (f) 1) (probabilistic 0.5 (increase (total-cost) (f))))",
                    {"functions": "(:functions (f) (total-cost) - number)", "requirements": " :numeric-fluents :action-costs",
                     "init": "(p a) (= (f) 0) (= (total-cost) 0)"}, "depends on the fluent 'f'"),
}


@pytest.mark.parametrize("name", list(REFUSED))
def test_refused_effects(name):
    effect, options, message = REFUSED[name]
    with pytest.raises(mymyr.PddlError, match=message):
        build(*pddl(effect, **options))


def test_at_most_256_outcomes():
    def independent(n):
        predicates = " ".join(f"(s{i})" for i in range(n))
        choices = " ".join(f"(probabilistic 0.5 (s{i}))" for i in range(n))
        return (f"(define (domain d) (:requirements :probabilistic-effects) (:predicates {predicates}) "
                f"(:action go :parameters () :effect (and {choices})))",
                "(define (problem e) (:domain d) (:init) (:goal (s0)))")

    assert len(build(*independent(8)).outcomes("go")) == 256
    with pytest.raises(mymyr.PddlError, match="512 outcomes; at most 256"):
        build(*independent(9))


def test_everything_that_plans_refuses(tmp_path):
    task = load("tires")
    det = task.determinized()
    state = task.initial_state
    action = task.applicable_actions(state)[0]
    calls = [
        lambda: task.successors(state),
        lambda: state.successor_states(),
        lambda: task.apply(state, action),
        lambda: action.apply(state),
        lambda: task.device_arrays(),
        lambda: mymyr.search.brfs(task),
        lambda: mymyr.search.iw(task, max_width=1),
        lambda: mymyr.search.siw(task),
        lambda: mymyr.search.ehc(task),
        lambda: mymyr.search.iw_pass(task, 1),
        lambda: mymyr.search.liw(task),
        lambda: mymyr.search.astar(task),
        lambda: mymyr.search.astar(task, heuristic="ff"),
        lambda: mymyr.search.gbfs(task),
        lambda: mymyr.search.beam(task, beam_width=2),
        lambda: mymyr.search.astar_iw(task),
        lambda: mymyr.search.rollout_iw(task),
        lambda: mymyr.search.anytime_astar(task),
        lambda: mymyr.search.atomic_goal_portfolio(task),
        lambda: mymyr.search.abstracted_iw(task),
        lambda: mymyr.search.projective_iw(task),
        lambda: mymyr.search.find_rollouts_parallel(task, [0, 1]),
        lambda: mymyr.search.validate_plan(task, ""),
        lambda: mymyr.search.format_plan(task, []),
        lambda: mymyr.search.parse_plan(task, "(load b)"),
        lambda: mymyr.search.approximate_fact_landmarks(task),
        lambda: mymyr.search.lifted_fact_landmarks(task),
        lambda: mymyr.search.validate_plan(task, []),
        lambda: mymyr.search.Heuristic(task, "ff"),
        lambda: mymyr.datasets.state_space(task),
        lambda: mymyr.datasets.state_spaces([task]),
        lambda: mymyr.datasets.generate(task),
        lambda: task.goal_masks(),
        lambda: mymyr.rl.expand(task, [state]),
        lambda: mymyr.rl.TaskTable([task]),
    ]
    for call in calls:
        with pytest.raises(ValueError, match=r"mymyr: .*probabilistic.*determinized\(\)"):
            call()
    # the determinization is an ordinary task
    assert mymyr.search.brfs(det).solved
    with pytest.raises(ValueError, match="not probabilistic"):
        det.determinized()
    with pytest.raises(ValueError, match="not probabilistic"):
        det.outcomes("drive")


def test_round_trips(tmp_path):
    for name in NAMES:
        task = load(name)
        det = task.determinized()
        for t in (task, det):
            # pickle
            copy = pickle.loads(pickle.dumps(t))
            assert copy.to_text() == t.to_text() and copy.is_probabilistic == t.is_probabilistic
            # the text format
            path = tmp_path / "task.txt"
            path.write_text(t.to_text())
            read = mymyr.Task.from_text(path)
            assert read.to_text() == t.to_text() and read.schemas == t.schemas
            # PDDL
            domain, problems = mymyr.write_pddl([t])
            again = build(domain, problems[0])
            assert again.is_probabilistic == t.is_probabilistic
            # (the parts of an action with a disjunctive precondition may be listed in another order)
            assert sorted(again.schemas) == sorted(s.replace("@", "--o") for s in t.schemas)
            if t is task:
                for a in t.schemas:
                    assert [o.probability for o in again.outcomes(a)] == [o.probability for o in t.outcomes(a)]


def test_the_gpu_backend_refuses():
    cuda = pytest.importorskip("mymyr.cuda", exc_type=ImportError)
    if not cuda.available() or cuda.device_count() == 0:
        pytest.skip("no CUDA device")
    task = load("tires")
    calls = [
        lambda: cuda.brfs(task),
        lambda: cuda.astar(task),
        lambda: cuda.gbfs(task),
        lambda: cuda.ehc(task),
        lambda: cuda.anytime_astar(task),
        lambda: cuda.state_space(task),
        lambda: cuda.generate_state_space(task),
        lambda: cuda.multi_iw(task, [task.initial_state]),
        lambda: cuda.liw(task, [task.initial_state], landmarks=None),
        lambda: cuda.batched_iw1(task, [task.initial_state]),
        lambda: cuda.rollouts(task, [0, 1]),
        lambda: cuda.DeviceTask(task),
        lambda: mymyr.rl.TaskTable([task]),
    ]
    for call in calls:
        with pytest.raises(ValueError, match=r"mymyr: .*probabilistic.*determinized\(\)"):
            call()
    assert cuda.brfs(task.determinized()).solved


def test_an_undefined_cost_in_one_outcome():
    def problem(effect):
        return pddl(effect, functions="(:functions (total-cost) - number (w ?x - t) - number)",
                    requirements=" :action-costs :conditional-effects",
                    init="(p a) (p b) (= (w a) 2) (= (total-cost) 0)",
                    reward_metric=" (:metric minimize (total-cost))")

    # applicability does not depend on the outcome: without a value of (w b) the action is not applicable to b at all
    task = build(*problem("(probabilistic 0.5 (and (q ?x) (increase (total-cost) (w ?x))))"))
    assert [str(a) for a in task.applicable_actions(task.initial_state)] == ["(go a)"]
    # a value that only the successor state shows to be needed cannot be shared by the outcomes
    with pytest.raises(ValueError, match="mymyr: action go: the outcomes have different total-cost effects"):
        build(*problem("(and (r ?x) (probabilistic 0.5 (when (r ?x) (increase (total-cost) (w ?x)))))"))


@pytest.mark.parametrize("functions", [
    "(reward) (c ?x - t) - number",
    "(reward) - number (c ?x - t) - number",
    "(c ?x - t) - number (reward) - number",
    "(c ?x - t) - number (reward) - number (e) - number",
    "(c ?x - t) (reward) - number",
    "(reward) - number",
])
def test_ignored_rewards_among_typed_functions(functions):
    domain, problem = pddl("(probabilistic 0.5 (and (q ?x) (decrease (reward) 1)))", requirements=" :rewards :fluents",
                           functions=f"(:functions {functions})")
    assert [o.probability for o in build(domain, problem, rewards="ignore").outcomes("go")] == [Fraction(1, 2)] * 2


@pytest.mark.parametrize("opening", ["(:action go ", "(:action\n   go ", "( :action  go\n"])
def test_an_error_names_the_line_of_its_action(opening):
    domain = f"""(define (domain d) (:requirements :probabilistic-effects :conditional-effects :typing)
  (:types t)
  (:predicates (p ?x - t))
  (:action go-far :parameters (?x - t) :precondition (p ?x)
    :effect (probabilistic 0.5 (p ?x)))
  {opening} :parameters () :precondition (and)
    :effect (forall (?y - t) (probabilistic 0.5 (p ?y)))))"""
    with pytest.raises(mymyr.PddlError) as error:
        mymyr.Domain.from_string(domain)
    assert error.value.action == "go" and error.value.line == 6


def test_a_spaced_choice_keeps_the_error_of_the_text():
    domain, _ = pddl("( probabilistic 0.5 (q ?x))", extra="\n  (:action o :parameters () oops :effect (and))")
    with pytest.raises(mymyr.PddlError, match="syntax error") as error:
        mymyr.Domain.from_string(domain)
    assert "non-deterministic" not in str(error.value)
    domain, _ = pddl("(when (probabilistic 0.5 (q ?x)) (r ?x))", requirements=" :conditional-effects")
    with pytest.raises(mymyr.PddlError, match="syntax error"):
        mymyr.Domain.from_string(domain)


def test_outcomes_that_change_nothing():
    # an empty forall changes nothing, like (and): no second outcome
    task = build(*pddl("(probabilistic 0.3 (forall (?y - t) (and)))", requirements=" :conditional-effects"))
    assert not task.is_probabilistic
    # the missing mass joins an outcome of the choice that already changes nothing
    task = build(*pddl("(probabilistic 1/2 (probabilistic 0.5 (q ?x)) 1/4 (r ?x))"))
    assert [o.probability for o in task.outcomes("go")] == [Fraction(1, 4), Fraction(1, 2), Fraction(1, 4)]
    det = task.determinized()
    successors = [atoms(s) for s in det.successor_states(det.initial_state)]
    assert successors[1] == atoms(det.initial_state)


def test_constants_in_a_domain_with_choices():
    domain = """(define (domain d) (:requirements :typing :probabilistic-effects) (:types t) (:constants k - t)
  (:predicates (p ?x - t) (q ?x - t))
  (:action go :parameters (?x - t) :precondition (p k) :effect (probabilistic 0.5 (q k) 0.25 (q ?x))))"""
    task = build(domain, "(define (problem e) (:domain d) (:objects a - t) (:init (p k)) (:goal (q a)))")
    det = task.determinized()
    before = atoms(det.initial_state)
    added = {(a.objects[0].__str__(), tuple(sorted(atoms(s) - before))) for a, s in det.successors(det.initial_state)}
    assert added == {(x, new) for x in ("a", "k") for new in [(), (("q", "k"),), (("q", x),)]}
    assert [o.probability for o in task.outcomes("go")] == [Fraction(1, 2), Fraction(1, 4), Fraction(1, 4)]


def test_the_parts_of_a_split_action():
    domain = """(define (domain d) (:requirements :adl :probabilistic-effects) (:predicates (p) (r) (q))
  (:action grasp :parameters () :precondition (or (p) (r)) :effect (probabilistic 0.5 (q))))"""
    task = build(domain, "(define (problem e) (:domain d) (:init (p)) (:goal (q)))")
    assert task.schemas == ["grasp", "grasp"]
    first, second = task.outcomes(0), task.outcomes(1)
    assert task.outcomes("grasp") == first and first != second
    assert [o.probability for o in first] == [o.probability for o in second]


def test_written_names_of_a_determinization_are_distinct():
    actions = " ".join(f"(:action {n} :parameters () :precondition (p) :effect (probabilistic 0.5 (q)))"
                       for n in ("a", "a--o1", "a-"))
    domain = f"(define (domain d) (:requirements :probabilistic-effects) (:predicates (p) (q)) {actions})"
    det = build(domain, "(define (problem e) (:domain d) (:init (p)) (:goal (q)))").determinized()
    written, problems = mymyr.write_pddl([det])
    again = build(written, problems[0])
    assert len(set(again.schemas)) == again.num_schemas == det.num_schemas == 6


def test_the_text_format_refuses_outcomes_with_other_preconditions(tmp_path):
    lines = load("tires").to_text().split("\n")
    # negate the first precondition literal ("<predicate> <positive> <terms>") of one outcome
    i = lines.index("drive@1 2") + 2
    assert lines[i - 1] == "L 8"
    predicate, positive, *terms = lines[i].split()
    lines[i] = " ".join([predicate, "0" if positive == "1" else "1", *terms])
    path = tmp_path / "task.txt"
    path.write_text("\n".join(lines))
    with pytest.raises(ValueError, match="differ in their parameters or precondition"):
        mymyr.Task.from_text(path)


def costs_of(effect, pre="(p ?x)"):
    return build(*pddl(effect, pre=pre, requirements=" :action-costs :fluents :conditional-effects",
                       functions="(:functions (total-cost) (h) (w ?x - t))", init="(p a) (= (h) 3) (= (w a) 2) (= (total-cost) 0)",
                       reward_metric=" (:metric minimize (total-cost))"))


def test_costs_that_read_fluents_outside_a_choice():
    # the same total-cost effects in every outcome: a fluent amount is accepted
    task = costs_of("(and (increase (total-cost) (h)) (probabilistic 0.5 (q ?x)))")
    det = task.determinized()
    assert mymyr.rl.expand(det, [det.initial_state], costs=True).cost.tolist() == [3.0, 3.0]
    # amounts of static functions may differ
    det = costs_of("(probabilistic 0.5 (increase (total-cost) (w ?x)))").determinized()
    assert mymyr.rl.expand(det, [det.initial_state], costs=True).cost.tolist() == [2.0, 0.0]
    # a fluent amount and a choice that changes total-cost
    with pytest.raises(ValueError, match="reads a fluent"):
        costs_of("(and (increase (h) 1) (increase (total-cost) (h)) (probabilistic 0.5 (increase (total-cost) 2)))")
