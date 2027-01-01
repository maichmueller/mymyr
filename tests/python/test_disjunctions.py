"""Conditions with several disjunctions, and numeric effects under disjunctive or existential conditions: what holds
and what is added is compared with an evaluation of the formulas that shares nothing with mymyr."""

import itertools
import random

import pytest

mymyr = pytest.importorskip("mymyr")
if not hasattr(mymyr, "Domain"):
    pytest.skip("built without the PDDL front end", allow_module_level=True)

OBJECTS = ["u", "v"]  # u and v: constants of the domain
NULLARY = [("a",), ("b",), ("c",), ("e",)]
ATOMS = NULLARY + [("p", o) for o in OBJECTS] + [("s", o) for o in OBJECTS]


def text(f):
    return f if isinstance(f, str) else "(" + " ".join(map(text, f)) + ")"


def holds(f, atoms, env):
    head = f[0]
    if head == "and":
        return all(holds(g, atoms, env) for g in f[1:])
    if head == "or":
        return any(holds(g, atoms, env) for g in f[1:])
    if head == "not":
        return not holds(f[1], atoms, env)
    if head == "imply":
        return not holds(f[1], atoms, env) or holds(f[2], atoms, env)
    if head in ("exists", "forall"):
        values = (holds(f[2], atoms, env | {f[1][0]: o}) for o in OBJECTS)
        return any(values) if head == "exists" else all(values)
    return (head, *(env.get(x, x) for x in f[1:])) in atoms


def random_condition(rng, variables, depth):
    kind = rng.random()
    if depth == 0 or kind < 0.25:
        term = rng.choice(variables + OBJECTS)
        atom = rng.choice([["a"], ["b"], ["c"], ["e"], ["p", term], ["s", term]])
        return ["not", atom] if rng.random() < 0.3 else atom
    if kind < 0.7:
        head = "and" if kind < 0.5 else "or"
        return [head, *(random_condition(rng, variables, depth - 1) for _ in range(rng.randint(2, 3)))]
    if kind < 0.75:
        return ["not", random_condition(rng, variables, depth - 1)]
    if kind < 0.8:
        return ["imply", random_condition(rng, variables, depth - 1), random_condition(rng, variables, depth - 1)]
    v = f"?v{len(variables)}"
    return [rng.choice(["exists", "forall"]), [v], random_condition(rng, [*variables, v], depth - 1)]


def build(domain_body, init, goal="(g)", problem_rules=""):
    domain = f"""(define (domain d) (:requirements :adl :derived-predicates :action-costs :numeric-fluents)
  (:constants {" ".join(OBJECTS)})
  (:predicates (a) (b) (c) (e) (g) (w) (d) (p ?x) (s ?x))
  (:functions (f) (total-cost))
  {domain_body})"""
    extra = ""
    if problem_rules:
        extra, problem_rules = "(:predicates (h))", problem_rules
    problem = f"""(define (problem q) (:domain d) {extra}
  (:init {" ".join(text(list(x)) for x in init)} (= (f) 0) (= (total-cost) 0))
  (:goal {goal}) (:metric minimize (total-cost)) {problem_rules})"""
    return mymyr.Task(mymyr.Domain.from_string(domain).instantiate_string(problem))


def check_everywhere(condition, states):
    """The condition as a precondition, an effect condition, a rule body, a goal, and inside a goal and a rule of the
    problem."""
    c = text(condition)
    domain = f"""(:derived (d) {c})
  (:action pre :parameters () :precondition {c} :effect (w))
  (:action eff :parameters () :precondition (and) :effect (when {c} (g)))
  (:action rule :parameters () :precondition (d) :effect (w))"""
    for atoms in states:
        expected = holds(condition, atoms, {})
        task = build(domain, atoms)
        after = {a.name: s for a, s in task.successors(task.initial_state)}
        assert ("pre" in after) == expected, (c, atoms)
        assert ("rule" in after) == expected, (c, atoms)
        assert task.is_goal(after["eff"]) == expected, (c, atoms)
        for goal, rules in [(c, ""), (f"(or {c} (g))", ""), ("(h)", f"(:derived (h) {c})")]:
            task = build(domain, atoms, goal, rules)
            assert task.is_goal(task.initial_state) == expected, (goal, rules, atoms)


def subsets(atoms):
    return [set(chosen) for n in range(len(atoms) + 1) for chosen in itertools.combinations(atoms, n)]


A, B, C, E = ["a"], ["b"], ["c"], ["e"]
TWO = ["and", ["or", A, B], ["or", C, E]]


@pytest.mark.parametrize("condition", [
    TWO,
    ["and", ["or", C, E], ["or", A, B]],
    ["and", ["or", A, B], C, ["or", C, E], ["or", ["not", A], E]],
    ["not", ["or", ["and", A, B], ["and", C, E]]],
    ["and", ["imply", A, B], ["or", C, E]],
    ["or", ["and", TWO, A], ["and", ["not", ["and", A, B]], ["not", ["and", C, E]]]],
], ids=["two", "swapped", "three", "negated", "imply", "nested"])
def test_conjunctions_of_disjunctions(condition):
    check_everywhere(condition, subsets(NULLARY))


@pytest.mark.parametrize("quantifier", ["exists", "forall"])
def test_disjunctions_under_quantifiers(quantifier):
    body = ["and", ["or", A, ["p", "?x"]], ["or", C, ["s", "?x"]]]
    states = subsets([("a",), ("c",), ("p", "u"), ("s", "u"), ("p", "v"), ("s", "v")])
    check_everywhere([quantifier, ["?x"], body], states)
    check_everywhere(["not", [quantifier, ["?x"], body]], states)


def test_random_conditions():
    rng = random.Random(5)
    for _ in range(60):
        condition = random_condition(rng, [], 3)
        check_everywhere(condition, [{x for x in ATOMS if rng.random() < 0.5} for _ in range(4)])


@pytest.mark.parametrize("probabilistic", [False, True])
@pytest.mark.parametrize("condition", [
    ["or", A, B],
    ["exists", ["?x"], ["p", "?x"]],
    ["and", ["or", A, B], ["or", C, E]],
    ["not", ["forall", ["?x"], ["not", ["p", "?x"]]]],
    ["or", A, [">", ["f"], "0"]],
], ids=["or", "exists", "two", "not-forall", "numeric"])
def test_a_conditional_increase_counts_once(condition, probabilistic):
    effect = f"(when {text(condition)} (and (w) (increase (total-cost) 2) (increase (f) 5)))"
    if probabilistic:  # (f) may not differ between outcomes, so it is changed outside the choice
        effect = (f"(and (when {text(condition)} (increase (f) 5)) "
                  f"(probabilistic 0.5 (when {text(condition)} (and (w) (increase (total-cost) 2)))))")
    for atoms in subsets([("a",), ("b",), ("c",), ("p", "u"), ("p", "v")]):
        expected = False if condition[-1] == [">", ["f"], "0"] and ("a",) not in atoms else None
        expected = holds(condition, atoms, {}) if expected is None else expected
        task = build(f"(:action go :parameters () :precondition (and) :effect {effect})", atoms)
        if probabilistic:
            task = task.determinized()
        costs = mymyr.rl.expand(task, [task.initial_state], costs=True).cost.tolist()
        assert costs[0] == (2 if expected else 0), atoms
        successor = task.successor_states(task.initial_state)[0]
        assert [float(v) for v in successor.numeric_values()] == [5 if expected else 0], atoms
