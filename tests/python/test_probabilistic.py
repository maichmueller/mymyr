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


def build(domain, problem, **options):
    return mymyr.Task(mymyr.Domain.from_string(domain, **options).instantiate_string(problem))


def atoms(state):
    return frozenset(tuple(str(a)[1:-1].split()) for a in state.atoms())


@pytest.mark.parametrize("collapse", [True, False])
@pytest.mark.parametrize("name", NAMES)
def test_against_the_reference(name, collapse):
    task = load(name, collapse_unused_parameters=collapse)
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
    "too_many": ("(and " + " ".join(f"(probabilistic 1/{k} (q ?x) 1/{k} (r ?x))" for k in (3, 5)) + ")", {}, None),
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


@pytest.mark.parametrize("name", [n for n in REFUSED if n != "too_many"])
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
