"""PPDDL files as published: a domain with probabilistic effects is read without the requirements it uses and does not
declare, with actions that have no :parameters, with its sections out of order, with (total-cost) undeclared and with
its last parenthesis missing, and gives the task of the same domain written strictly. A domain without probabilistic
effects is read as strictly as ever."""

import pytest

mymyr = pytest.importorskip("mymyr")
if not hasattr(mymyr, "Domain"):
    pytest.skip("built without the PDDL front end", allow_module_level=True)

REQUIREMENTS = ":typing :negative-preconditions :equality :disjunctive-preconditions :conditional-effects :action-costs"
SECTIONS = {
    "types": "(:types t)",
    "constants": "(:constants k - t)",
    "predicates": "(:predicates (p ?x - t) (q ?x - t))",
    "functions": "(:functions (total-cost) - number)",
}
ACTIONS = """
  (:action go :parameters (?x ?y - t)
    :precondition (and (p ?x) (not (q ?x)) (not (= ?x ?y)) (or (p ?y) (q ?y)))
    :effect (and (increase (total-cost) 1) (probabilistic 1/2 (q ?x) 1/4 (when (p ?y) (q ?y)))))
  (:action stop :parameters () :precondition (p k) :effect (probabilistic 0.5 (q k)))"""
PROBLEM = "(define (problem e) (:domain d) (:objects a b - t) (:init (p a) (p b) (= (total-cost) 0)) (:goal (q a)))"


def domain(requirements=REQUIREMENTS, order=("types", "constants", "predicates", "functions"), actions=ACTIONS,
           close=")"):
    text = f"(define (domain d)\n  (:requirements {requirements} :probabilistic-effects)\n"
    return text + "".join(f"  {SECTIONS[s]}\n" for s in order) + actions + close


def task(text, problem=PROBLEM, **options):
    return mymyr.Task(mymyr.Domain.from_string(text, **options).instantiate_string(problem))


def same(lax, strict):
    assert lax.to_text() == strict.to_text() and lax.fingerprint == strict.fingerprint
    assert lax.schemas == strict.schemas and lax.is_probabilistic
    assert [lax.outcomes(a) for a in lax.schemas] == [strict.outcomes(a) for a in strict.schemas]


def requirements(t):
    return {r.lstrip(":") for r in t.formalism.requirements}


IRREGULAR = {
    "no_requirements_declared": domain(requirements=""),
    "no_negative_preconditions": domain(requirements=REQUIREMENTS.replace(":negative-preconditions", "")),
    "no_equality": domain(requirements=REQUIREMENTS.replace(":equality", "")),
    "no_disjunctive_preconditions": domain(requirements=REQUIREMENTS.replace(":disjunctive-preconditions", "")),
    "no_conditional_effects": domain(requirements=REQUIREMENTS.replace(":conditional-effects", "")),
    "no_action_costs": domain(requirements=REQUIREMENTS.replace(":action-costs", "")),
    "no_typing": domain(requirements=REQUIREMENTS.replace(":typing", "")),
    "no_parameters": domain(actions=ACTIONS.replace(":parameters () ", "")),
    "predicates_before_constants": domain(order=("types", "predicates", "constants", "functions")),
    "functions_first": domain(order=("functions", "types", "constants", "predicates")),
    "reversed": domain(order=("functions", "predicates", "constants", "types")),
    "total_cost_undeclared": domain(order=("types", "constants", "predicates")),
    "parenthesis_missing": domain(close=""),
}
IRREGULAR["several"] = domain(requirements=":strips", order=("functions", "predicates", "constants", "types"),
                              actions=ACTIONS.replace(":parameters () ", ""), close="")


@pytest.fixture(scope="module")
def strict():
    return task(domain())


@pytest.mark.parametrize("name", IRREGULAR)
def test_an_irregular_domain_gives_the_task_of_the_strict_one(name, strict):
    lax = task(IRREGULAR[name])
    same(lax, strict)
    assert requirements(lax) <= requirements(strict)


def test_what_the_pass_adds_is_not_in_the_task(strict):
    lax = task(domain(requirements=""))
    flags = {"negative-preconditions", "equality", "typing", "disjunctive-preconditions", "conditional-effects",
             "action-costs", "non-deterministic"}
    assert flags - {"non-deterministic"} <= requirements(strict) and not flags & requirements(lax)


def test_a_problem_gets_the_requirements_it_uses():
    plain = """(define (domain d) (:requirements :typing %s)
  (:types t) (:predicates (p ?x - t) (q ?x - t))
  (:action go :parameters (?x - t) :precondition (p ?x) :effect (probabilistic 0.5 (q ?x))))"""
    problem = "(define (problem e) (:domain d) (:objects a b - t) (:init (p a)) (:goal (and (q a) (not (p b)) (or (p a) (q b)))))"
    declared = "(define (problem e) (:domain d) (:requirements :negative-preconditions :disjunctive-preconditions) " \
               + problem.split("(:domain d) ")[1]
    lax = task(plain % "", problem)
    assert not requirements(lax) & {"negative-preconditions", "disjunctive-preconditions"}
    same(lax, task(plain % "", declared))
    same(lax, task(plain % ":negative-preconditions :disjunctive-preconditions", problem))
    with pytest.raises(mymyr.PddlError, match=":equality is used but not declared"):  # the domain's to declare
        task(plain % "", problem.replace("(q b)", "(= a b)"))


def test_problem_rewards_are_still_ignored_on_request():
    problem = PROBLEM[:-1] + " (:goal-reward 5) (:metric maximize (reward)))"
    with pytest.raises(mymyr.PddlError, match="rewards"):
        task(domain(requirements=""), problem)
    same(task(domain(requirements=""), problem, rewards="ignore"), task(domain(), PROBLEM))


@pytest.mark.parametrize("name", ["no_negative_preconditions", "no_equality", "no_typing", "no_action_costs",
                                  "no_parameters", "predicates_before_constants", "functions_first",
                                  "total_cost_undeclared", "parenthesis_missing", "several"])
def test_a_domain_without_choices_is_read_as_strictly_as_before(name):
    strict_text = IRREGULAR[name].replace(":probabilistic-effects", "")
    text = strict_text.replace("(probabilistic 1/2 (q ?x) 1/4 (when (p ?y) (q ?y)))", "(when (p ?y) (q ?y))")\
        .replace("(probabilistic 0.5 (q k))", "(q k)")
    assert "probabilistic" not in text
    with pytest.raises(mymyr.PddlError) as error:
        mymyr.Domain.from_string(text)
    message = str(error.value)
    assert any(word in message for word in ("not declared", "syntax error", "undefined function")), message


def test_errors_keep_the_lines_of_the_file_after_the_sections_moved():
    # :constants (line 3) and :types (line 5) are read before :predicates (line 2), but the lines are the file's
    text = """(define (domain d) (:requirements :probabilistic-effects)
  (:predicates (p ?x - t))
  (:constants k - nosuch)
  (:action a :parameters (?x - t) :precondition (p ?x) :effect (probabilistic 0.5 (p ?x)))
  (:types t))"""
    with pytest.raises(mymyr.PddlError, match="undefined type 'nosuch'") as error:
        mymyr.Domain.from_string(text)
    assert error.value.line == 3
    text = text.replace("k - nosuch", "k - t").replace("(:types t))", "(:types t)\n  (:action b :parameters () :precondition (p k)\n"
                        "    :effect (probabilistic 0.7 (p k) 0.6 (p k))))")
    with pytest.raises(mymyr.PddlError, match="sum to more than 1") as error:
        mymyr.Domain.from_string(text)
    assert (error.value.line, error.value.action) == (7, "b")


def test_errors_keep_the_line_of_an_action_that_gets_its_parameters(tmp_path):
    path = tmp_path / "d.pddl"
    path.write_text("""(define (domain d) (:requirements :probabilistic-effects)
  (:predicates (p))

  (:action a
    :precondition (p)
    :effect (and (probabilistic 0.5 (p)) (r)))
)""")
    with pytest.raises(mymyr.PddlError) as error:
        mymyr.Domain.from_file(path)
    assert (error.value.line, error.value.action, error.value.path) == (6, "a", str(path))
    assert "undefined predicate 'r'" in str(error.value)


def test_a_choice_inside_forall_and_an_undefined_function_stay_refused():
    lax = domain(requirements="", actions="(:action f :parameters () :precondition (p k) :effect (forall (?x - t) "
                                          "(probabilistic 0.5 (q ?x))))")
    with pytest.raises(mymyr.PddlError, match="inside forall"):
        mymyr.Domain.from_string(lax)
    unknown = domain(actions="(:action f :parameters () :precondition (p k) :effect (and (increase (usage) 1) "
                             "(probabilistic 0.5 (q k))))")
    with pytest.raises(mymyr.PddlError, match="undefined function 'usage'"):
        mymyr.Domain.from_string(unknown)


def test_a_domain_that_declares_probabilistic_effects_is_completed_without_a_choice():
    text = domain().replace("(probabilistic 1/2 (q ?x) 1/4 (when (p ?y) (q ?y)))", "(q ?x)")\
        .replace("(probabilistic 0.5 (q k))", "(q k)").replace(REQUIREMENTS, "").replace(":parameters () ", "")
    assert "(probabilistic" not in text and ":probabilistic-effects" in text
    assert not task(text).is_probabilistic
