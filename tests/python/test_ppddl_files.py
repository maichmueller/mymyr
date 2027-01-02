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
    assert sorted(lax.formalism.requirements) == sorted(strict.formalism.requirements)
    assert [lax.outcomes(a) for a in lax.schemas] == [strict.outcomes(a) for a in strict.schemas]


def deterministic(text):
    """The domain written without its choices and its declaration of probabilistic effects."""
    return (text.replace(":probabilistic-effects", "").replace("(probabilistic 0.5 (q k))", "(q k)")
            .replace("(probabilistic 1/2 (q ?x) 1/4 (when (p ?y) (q ?y)))", "(q ?x)"))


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


def test_the_requirements_of_the_pass_are_the_tasks(strict):
    lax = task(domain(requirements=""))
    assert requirements(lax) == requirements(strict) >= {"negative-preconditions", "equality", "typing", "action-costs"}
    assert "non-deterministic" not in requirements(lax)


def test_goal_templates_see_the_equality_the_pass_declared():
    import numpy as np
    from mymyr import rl
    problem = PROBLEM.replace("(:goal (q a))", "(:goal (and (q a) (q b)))")
    lax, strict = (task(domain(requirements=r), problem).determinized() for r in ("", REQUIREMENTS))
    got, want = (rl.lifted_goal_templates(t, distinct="equality").arrays() for t in (lax, strict))
    assert got.keys() == want.keys() and all(np.array_equal(got[k], want[k]) for k in got)
    assert got["distinct"].any()


def test_a_problem_gets_the_requirements_it_uses():
    plain = """(define (domain d) (:requirements :typing %s)
  (:types t) (:predicates (p ?x - t) (q ?x - t))
  (:action go :parameters (?x - t) :precondition (p ?x) :effect (probabilistic 0.5 (q ?x))))"""
    problem = ("(define (problem e) (:domain d) (:objects a b - t) (:init (p a)) "
               "(:goal (and (q a) (not (p b)) (or (p a) (q b)))))")
    declared = "(define (problem e) (:domain d) (:requirements :negative-preconditions :disjunctive-preconditions) " \
               + problem.split("(:domain d) ")[1]
    lax = task(plain % "", problem)
    assert {"negative-preconditions", "disjunctive-preconditions"} <= requirements(lax)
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
    text = text.replace("k - nosuch", "k - t").replace("(:types t))",
                        "(:types t)\n  (:action b :parameters () :precondition (p k)\n"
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


def test_a_file_with_the_domain_and_then_the_problem(tmp_path):
    both = tmp_path / "both.pddl"
    both.write_text(domain(requirements="") + "\n;; the problem\n" + PROBLEM)
    same(mymyr.Task.from_pddl(both, both), task(domain()))
    same(task(domain(), both.read_text()), task(domain()))
    # an error in the problem part keeps its line of the file
    both.write_text(domain(requirements="") + "\n\n" + PROBLEM.replace("(q a)", "(nosuch a)"))
    with pytest.raises(mymyr.PddlError, match="undefined predicate 'nosuch'") as error:
        mymyr.Task.from_pddl(both, both)
    assert error.value.line == both.read_text().count("\n", 0, both.read_text().index("(define (problem")) + 1


def test_a_domain_without_choices_still_refuses_a_file_with_both(tmp_path):
    text = deterministic(domain())
    both = tmp_path / "both.pddl"
    both.write_text(text + "\n" + PROBLEM)
    for call in (lambda: mymyr.Task.from_pddl(both, both),
                 lambda: mymyr.Domain.from_string(text).instantiate_string(both.read_text())):
        with pytest.raises(mymyr.PddlError, match="this is a PDDL domain, where a problem belongs"):
            call()


def test_an_error_in_any_action_names_it_after_requirements_were_declared():
    """The text is completed while it is read: :typing is missing, and so are the three that the actions use."""
    for count in range(2, 13):
        for later in range(count):
            actions = [
                f"  (:action a{i} :parameters (?x ?y - t) :precondition (and (p ?x) (not (q ?x)) (not (= ?x ?y)) "
                f"(or (p ?y) (q ?y)))\n    :effect (probabilistic 0.5 (when (p ?y) (q ?x))))"
                for i in range(count)
            ]
            actions[later] = actions[later].replace("(q ?x))))", "(nosuch ?x))))")
            text = ("(define (domain d) (:requirements :probabilistic-effects)\n  (:types t)\n"
                    "  (:predicates (p ?x - t) (q ?x - t))\n" + "\n".join(actions) + ")")
            with pytest.raises(mymyr.PddlError, match="undefined predicate 'nosuch'") as error:
                mymyr.Domain.from_string(text)
            line = text.count("\n", 0, text.index("nosuch")) + 1
            assert (error.value.action, error.value.line) == (f"a{later}", line)


def test_a_problem_that_declares_requirements_in_a_file_with_the_domain():
    problem = PROBLEM.replace("(:domain d)", "(:domain d) (:requirements :strips :typing)")
    both = domain(requirements="") + "\n" + problem
    lax = task(both, both)
    same(lax, task(domain()))
    assert "non-deterministic" not in requirements(lax)


def test_a_missing_parenthesis_behind_a_derived_predicate_stays_a_syntax_error():
    derived = "\n  (:derived (r ?x - t) (p ?x))"
    text = domain(requirements=REQUIREMENTS + " :derived-predicates", close=derived).replace(
        "(:predicates (p ?x - t) (q ?x - t))", "(:predicates (p ?x - t) (q ?x - t) (r ?x - t))")
    with pytest.raises(mymyr.PddlError):
        mymyr.Domain.from_string(text)
    mymyr.Domain.from_string(text + ")")  # closed, it is read


def test_sections_that_share_a_line_keep_their_lines_when_moved():
    text = """(define (domain d) (:requirements :probabilistic-effects)
  (:predicates (p ?x - t)) (:constants k - nosuch)
  (:types t)
  (:action a :parameters (?x - t) :precondition (p ?x) :effect (probabilistic 0.5 (p ?x))))"""
    with pytest.raises(mymyr.PddlError, match="undefined type 'nosuch'") as error:
        mymyr.Domain.from_string(text)
    assert error.value.line == 2
    text = text.replace("k - nosuch", "k - t").replace("(p ?x - t))", "(p ?x - nosuch))")
    with pytest.raises(mymyr.PddlError, match="nosuch") as error:
        mymyr.Domain.from_string(text)
    assert error.value.line == 2
    text = text.replace("(p ?x - nosuch))", "(p ?x - t))").replace(":precondition (p ?x)", ":precondition (nosuch ?x)")
    with pytest.raises(mymyr.PddlError, match="nosuch") as error:
        mymyr.Domain.from_string(text)
    assert (error.value.line, error.value.action) == (4, "a")


def test_a_predicate_named_total_cost_is_not_the_cost():
    text = domain(order=("types", "constants", "predicates")).replace("(q ?x - t))", "(q ?x - t) (total-cost))")
    text = text.replace("(increase (total-cost) 1) ", "")
    text = text.replace(":precondition (and (p ?x)", ":precondition (and (total-cost) (p ?x)")
    t = task(text, PROBLEM.replace("(= (total-cost) 0)", "(total-cost)"))
    assert "\nA 0 total-cost" not in t.to_text()
    assert "action-costs" not in requirements(t) or "action-costs" in REQUIREMENTS


def test_an_action_that_is_not_closed_is_a_syntax_error_with_its_line():
    for tail in ("(:action (", "(:action", "(:action a (", "(:action a :parameters ("):
        text = "(define (domain d) (:requirements :probabilistic-effects)\n (:predicates (p))\n" + tail
        with pytest.raises(mymyr.PddlError) as error:
            mymyr.Domain.from_string(text)
        assert error.value.line >= 1, tail
        assert "basic_string" not in str(error.value), tail


def test_a_file_with_two_problems_is_refused():
    both = domain(requirements="") + "\n" + PROBLEM + "\n" + PROBLEM.replace("problem e", "problem f")
    with pytest.raises(mymyr.PddlError, match="more than one problem") as error:
        task(both, both)
    assert error.value.line == both.count("\n", 0, both.rindex("(define (problem")) + 1


def test_a_domain_with_constraints_given_as_a_problem_says_so():
    plain = deterministic(domain())
    with pytest.raises(mymyr.PddlError, match="this is a PDDL domain, where a problem belongs"):
        constrained = plain.replace("(:types t)", "(:types t)\n  (:constraints (and))")
        mymyr.Domain.from_string(plain).instantiate_string(constrained)


def test_a_file_with_the_problem_and_then_the_domain(tmp_path):
    both = PROBLEM + "\n" + domain()
    same(task(domain(), both), task(domain()))
    # the sections of each define are its own: a reward of the problem, and a domain that declares none
    with_reward = PROBLEM.replace("(q a))", "(q a)) (:goal-reward 5)", 1) + "\n" + domain()
    with pytest.raises(mymyr.PddlError, match="PPDDL rewards are not supported"):
        task(domain(), with_reward)
    same(task(domain(), with_reward, rewards="ignore"), task(domain()))
    start = PROBLEM.replace("(:init (p a) (p b)", "(:init (probabilistic 0.5 (p a)) (p b)") + "\n" + domain()
    with pytest.raises(mymyr.PddlError, match="probabilistic initial states are not supported"):
        task(domain(), start)


@pytest.mark.parametrize(
    "head, given",
    [("(r)", "0 given, 1 expected"), ("(r ?x ?y - t)", "2 given, 1 expected"), ("(r k)", "0 given, 1 expected")],
)
def test_the_head_of_a_derived_predicate_has_the_arguments_of_its_declaration(head, given):
    text = f"""(define (domain d) (:requirements :strips :typing :derived-predicates) (:types t) (:constants k - t)
 (:predicates (p ?x - t) (r ?x - t))
 (:derived {head} (p k))
 (:action go :parameters (?x - t) :precondition (p ?x) :effect (not (p ?x))))"""
    with pytest.raises(mymyr.PddlError, match=f"derived predicate 'r' \\({given}\\)") as error:
        mymyr.Domain.from_string(text)
    assert error.value.line == 3


@pytest.mark.parametrize(
    "body, variable",
    [
        ("(s ?v ?x)", "?x"),  # the declaration of the predicate calls its argument ?x
        ("(and (p ?v) (not (p ?z)))", "?z"),
        ("(and (exists (?z - t) (p ?z)) (p ?z))", "?z"),  # behind the quantifier that declares it
        ("(exists (?z - t) (s ?v ?z))", None),
        ("(forall (?z - t) (or (s ?v ?z) (exists (?w - t) (s ?z ?w))))", None),
    ],
)
def test_the_rule_of_a_derived_predicate_declares_its_variables(body, variable):
    text = f"""(define (domain d) (:requirements :strips :typing :derived-predicates :adl) (:types t)
 (:predicates (p ?x - t) (s ?x ?y - t) (r ?x - t))
 (:derived (r ?v - t)
  {body})
 (:action go :parameters (?x - t) :precondition (r ?x) :effect (not (p ?x))))"""
    if variable is None:
        mymyr.Domain.from_string(text)
        return
    with pytest.raises(mymyr.PddlError, match=f"undefined variable '\\{variable}' .*'r'") as error:
        mymyr.Domain.from_string(text)
    assert error.value.line == 4
