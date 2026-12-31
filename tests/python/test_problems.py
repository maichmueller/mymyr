"""Problems from values (mymyr.Task.from_problem, Task.variant).

The reference is the front end reading problem files: every vendored problem is taken apart by the reader of this file
and built again, and random problems are compared with problem text written here. The writer under test is not used to
make any expected value.
"""

import json
import pickle
import random
import re
import sys
import threading

import pytest

import mymyr
from mymyr import rl, search
from python_children import run_code
from test_task_writers import PDDL_PAIRS

if not hasattr(mymyr, "Domain"):
    pytest.skip("built without the loki front end", allow_module_level=True)


# ---- a reader of problem files, for the expected values -----------------------------------------------------------


def parse(text):
    """The nested lists of the words of PDDL text (comments removed, lower-case)."""
    text = "\n".join(line.split(";", 1)[0] for line in text.lower().splitlines())
    stack = [[]]
    for token in text.replace("(", " ( ").replace(")", " ) ").split():
        if token == "(":
            stack.append([])
        elif token == ")":
            done = stack.pop()
            stack[-1].append(done)
        else:
            stack[-1].append(token)
    assert len(stack) == 1
    return stack[0][0]


def formula(node):
    return node if isinstance(node, str) else "(" + " ".join(formula(x) for x in node) + ")"


def typed_objects(words):
    out, waiting, i = {}, [], 0
    while i < len(words):
        if words[i] == "-":
            types = words[i + 1]
            for name in waiting:
                out[name] = types if isinstance(types, str) else types[1:]
            waiting, i = [], i + 2
            continue
        waiting.append(words[i])
        out[words[i]] = None
        i += 1
    return out


def parts(path):
    """The arguments of from_problem that say what the problem file says, and the file's goal as a list of literals if
    it is a conjunction of them."""
    out = {"objects": {}, "init": [], "values": {}}
    literals = None
    for section in parse(path.read_text())[1:]:
        head = section[0]
        if head == "problem":
            out["name"] = section[1]
        elif head == ":objects":
            out["objects"] = typed_objects(section[1:])
        elif head == ":init":
            for element in section[1:]:
                if element[0] == "=" and (isinstance(element[1], list) or _number(element[2])):
                    term = element[1] if isinstance(element[1], list) else [element[1]]
                    out["values"][formula(term)] = float(element[2])
                else:
                    out["init"].append(formula(element))
        elif head == ":goal":
            out["goal"] = formula(section[1])
            goal = section[1]
            conjuncts = goal[1:] if goal and goal[0] == "and" else [goal]
            if all(_literal(c) for c in conjuncts):
                literals = [formula(c) for c in conjuncts]
        elif head == ":metric":
            out["metric"] = " ".join(formula(x) for x in section[1:])
    return out, literals


def _number(word):
    try:
        float(word)
        return True
    except (TypeError, ValueError):
        return False


def _literal(node):
    if node and node[0] == "not":
        node = node[1]
    return bool(node) and all(isinstance(x, str) for x in node) and node[0] not in ("=", "<", ">", "<=", ">=")


def assert_equal_tasks(a, b):
    assert a.to_text() == b.to_text()
    assert a.fingerprint == b.fingerprint
    assert a.encoding_fingerprint == b.encoding_fingerprint


@pytest.mark.parametrize("pair", PDDL_PAIRS, ids=lambda p: f"{p[1].parent.name}/{p[1].name}")
def test_vendored_problems_taken_apart_and_built_again(pair):
    domain = mymyr.Domain.from_file(pair[0])
    expected = mymyr.Task.from_pddl(domain, pair[1])
    given, literals = parts(pair[1])
    built = mymyr.Task.from_problem(domain, **given)
    assert built.fingerprint == expected.fingerprint
    assert built.encoding_fingerprint == expected.encoding_fingerprint
    if literals is not None:
        again = mymyr.Task.from_problem(domain, **{**given, "goal": literals})
        assert again.fingerprint == expected.fingerprint
    # the variant that changes nothing is the task
    same = expected.variant()
    assert same.fingerprint == expected.fingerprint
    assert same.encoding_fingerprint == expected.encoding_fingerprint


# ---- a typed domain with most of what a problem can say -----------------------------------------------------------

DOMAIN = """
(define (domain depot)
  (:requirements :adl :derived-predicates :numeric-fluents :action-costs)
  (:types place thing - object room yard - place box crate - thing)
  (:constants hall - room)
  (:predicates (at ?t - thing ?p - place) (road ?a ?b - place) (open ?p - place) (marked ?x - (either box yard))
               (stored ?t - thing))
  (:functions (weight ?t - thing) (fuel) (total-cost))
  (:derived (stored ?t - thing) (exists (?r - room) (at ?t ?r)))
  (:action move
    :parameters (?t - thing ?a ?b - place)
    :precondition (and (at ?t ?a) (road ?a ?b) (not (= ?a ?b)) (>= (fuel) (weight ?t)))
    :effect (and (not (at ?t ?a)) (at ?t ?b) (decrease (fuel) (weight ?t)) (increase (total-cost) 1)))
  (:action mark
    :parameters (?x - (either box yard))
    :precondition (not (marked ?x))
    :effect (and (marked ?x) (increase (total-cost) 2))))
"""


@pytest.fixture(scope="module")
def domain():
    return mymyr.Domain.from_string(DOMAIN)


def random_problem(seed):
    """The problem as PDDL written here, and as arguments of from_problem."""
    rng = random.Random(seed)
    rooms = [f"r{i}" for i in range(rng.randint(1, 3))]
    yards = [f"y{i}" for i in range(rng.randint(1, 3))]
    boxes = [f"b{i}" for i in range(rng.randint(1, 3))]
    either = [f"e{i}" for i in range(rng.randint(0, 2))]
    objects = {**{r: "room" for r in rooms}, **{y: "yard" for y in yards}, **{b: "box" for b in boxes},
               **{e: ["box", "crate"] for e in either}}  # fmt: skip
    names = list(objects)
    rng.shuffle(names)
    objects = {n: objects[n] for n in names}
    places, things = rooms + yards + ["hall"], boxes + either
    at = {t: rng.choice(places) for t in things}
    atoms = [("at", t, p) for t, p in at.items()]
    atoms += [("road", a, b) for a in places for b in places if a != b and rng.random() < 0.7]
    atoms += [("open", p) for p in places if rng.random() < 0.3]
    atoms += [("marked", x) for x in boxes + yards if rng.random() < 0.2]
    rng.shuffle(atoms)
    values = {f"(weight {t})": rng.choice([1, 2.5, 0.1, 1e-7, 123456.789]) for t in things}
    values["(fuel)"] = rng.choice([0, 10, 1000.125])
    values["(total-cost)"] = 0
    goal = [("at", t, rng.choice(places)) for t in rng.sample(things, rng.randint(1, len(things)))]
    negated = [("marked", rng.choice(boxes + yards))] if rng.random() < 0.5 else []
    literals = ["(" + " ".join(a) + ")" for a in goal] + ["(not (" + " ".join(a) + "))" for a in negated]
    formulas = [
        "(and " + " ".join(literals) + ")",
        f"(forall (?b - box) (or (stored ?b) (marked ?b) (at ?b {yards[0]})))",
        f"(exists (?b - thing) (and (at ?b {rooms[0]}) (> (weight ?b) 0.5)))",
        f"(imply (open hall) (stored {boxes[0]}))",
    ]
    goal_formula = rng.choice(formulas)

    def typed(t):
        return t if isinstance(t, str) else "(either " + " ".join(t) + ")"

    text = (
        "(define (problem random) (:domain depot)\n"
        "  (:requirements :negative-preconditions)\n"
        "  (:objects " + " ".join(f"{n} - {typed(t)}" for n, t in objects.items()) + ")\n"
        "  (:init " + " ".join("(" + " ".join(a) + ")" for a in atoms)
        + " ".join(f"(= {k} {v:.20f})" for k, v in values.items()) + ")\n"
        f"  (:goal {goal_formula}) (:metric minimize (total-cost)))"
    )  # fmt: skip
    given = dict(objects=objects, init=atoms, values=values, goal=goal_formula, metric="minimize (total-cost)",
                 name="random")  # fmt: skip
    if goal_formula == formulas[0]:
        given["goal"] = literals
    return text, given


@pytest.mark.parametrize("seed", range(30))
def test_random_problems_against_written_text(domain, seed):
    text, given = random_problem(seed)
    expected = mymyr.Task(domain.instantiate_string(text))
    built = mymyr.Task.from_problem(domain, **given)
    assert_equal_tasks(built, expected)
    assert built.initial_state.numeric_values() == expected.initial_state.numeric_values()
    assert_equal_tasks(expected.variant(), expected)


def base():
    """A small problem of DOMAIN, as arguments of from_problem."""
    return dict(
        objects={"y": "yard", "b": "box", "c": "crate"},
        init=["(at b y)", "(at c hall)", "(road y hall)", "(road hall y)"],
        values={"(weight b)": 1, "(weight c)": 2, "(fuel)": 9, "(total-cost)": 0},
        goal=["(at b hall)", "(at c y)"],
        metric="minimize (total-cost)",
        name="small",
    )


def test_the_forms_of_atoms_values_and_objects(domain):
    a = mymyr.Task.from_problem(domain, **base())
    hall = next(o for o in a.formalism.objects if o.name == "hall")
    atoms = [a.atom(x) for x in base()["init"]]
    b = mymyr.Task.from_problem(
        domain,
        objects={"y": "yard", "b": ["box"], "c": "crate"},
        init=[atoms[0], ("at", "c", hall), ("road", ["y", "hall"]), atoms[3]],
        values={("weight", "b"): 1.0, ("weight", "c"): 2, "(fuel)": 9, ("total-cost",): 0},
        goal=(a.literal("(at b hall)"), ("at", "c", "y")),
        metric=base()["metric"],
        name="small",
    )
    assert_equal_tasks(a, b)
    assert str(a) == "Task(depot/small, 4 objects, 2 schemas, dense slots)"
    assert search.astar(a, heuristic="blind").status == search.Status.SOLVED


def test_names_are_read_without_regard_to_case(domain):
    given = base()
    upper = mymyr.Task.from_problem(
        domain,
        objects={"Y": "Yard", "B": "BOX", "c": "crate"},
        init=["(AT b Y)", ("At", "C", "HALL"), "(road y hall)", "(road Hall y)"],
        values={"(Weight B)": 1, "(weight c)": 2, "(FUEL)": 9, "(total-cost)": 0},
        goal=["(at B hall)", "(AT C y)"],
        metric="MINIMIZE (Total-Cost)",
        name="Small",
    )
    assert_equal_tasks(upper, mymyr.Task.from_problem(domain, **given))


def test_objects_without_types_and_no_typing():
    domain = mymyr.Domain.from_string(
        "(define (domain ring) (:predicates (next ?a ?b) (at ?a))"
        " (:action go :parameters (?a ?b) :precondition (and (at ?a) (next ?a ?b)) :effect (and (at ?b) (not (at ?a)))))"
    )
    init = ["(at n0)", "(next n0 n1)", "(next n1 n2)", "(next n2 n0)"]
    expected = mymyr.Task(domain.instantiate_string(
        f"(define (problem problem) (:domain ring) (:objects n0 n1 n2) (:init {' '.join(init)}) (:goal (and (at n2))))"
    ))  # fmt: skip
    for objects in (["n0", "n1", "n2"], {"n0": None, "n1": "object", "n2": []}):
        assert_equal_tasks(mymyr.Task.from_problem(domain, objects=objects, init=init, goal=["(at n2)"]), expected)
    nothing = mymyr.Task.from_problem(domain, goal=[])
    assert nothing.formalism.objects == () or len(nothing.formalism.objects) == 0
    assert nothing.initial_state.is_goal()
    from_path = mymyr.Task.from_problem(mymyr.Domain.from_string(
        "(define (domain d) (:predicates (p)) (:action a :parameters () :precondition (p) :effect (not (p))))"
    ), init=["(p)"], goal=["(not (p))"], atoms="dense", collapse_unused_parameters=False)  # fmt: skip
    assert from_path.options["atoms"] == "dense" and not from_path.initial_state.is_goal()


def test_equality_in_goals():
    domain = mymyr.Domain.from_string(
        "(define (domain eq) (:requirements :strips :equality :negative-preconditions) (:predicates (p ?x))"
        " (:action a :parameters (?x ?y) :precondition (and (p ?x) (not (= ?x ?y))) :effect (p ?y)))"
    )
    expected = mymyr.Task(domain.instantiate_string(
        "(define (problem problem) (:domain eq) (:requirements :negative-preconditions) (:objects m n) (:init (p m))"
        " (:goal (and (p n) (= m m) (not (= m n)))))"
    ))  # fmt: skip
    for goal in (["(p n)", "(= m m)", "(not (= m n))"], "(and (p n) (= m m) (not (= m n)))"):
        assert_equal_tasks(mymyr.Task.from_problem(domain, objects=["m", "n"], init=["(p m)"], goal=goal), expected)
    plain = mymyr.Domain.from_string("(define (domain plain) (:predicates (p ?x)))")
    with pytest.raises(ValueError, match=r"^mymyr: goal\[0\] '\(= m m\)': the domain does not require :equality"):
        mymyr.Task.from_problem(plain, objects=["m"], goal=["(= m m)"])


# ---- errors --------------------------------------------------------------------------------------------------------


def _with(key, *entries):
    given = base()
    given[key] = [*given[key], *entries] if isinstance(given[key], list) else {**given[key], **dict(entries)}
    return given


ERRORS = [
    (_with("init", "(at zz y)"), "init[4] '(at zz y)': there is no object 'zz'"),
    (_with("init", "(on b y)"), "init[4] '(on b y)': there is no predicate 'on'"),
    (_with("init", "(box b)"), "init[4] '(box b)': 'box' is a type, not a predicate"),
    (_with("init", "(at b)"), "init[4] '(at b)': 'at' takes 2 arguments, got 1"),
    (_with("init", "(at y b)"), "init[4] '(at y b)': object 'y' is of type 'yard', argument 0 of 'at' takes 'thing'"),
    (_with("init", "(marked c)"), "object 'c' is of type 'crate', argument 0 of 'marked' takes 'box' or 'yard'"),
    (_with("init", "(stored b)"), "init[4] '(stored b)': 'stored' is a derived predicate"),
    (_with("init", "(not (at b y))"), "init[4] '(not (at b y))': the initial state has no negative literals"),
    (_with("init", "(= y y)"), "init[4] '(= y y)': equality is not an initial atom"),
    (_with("init", "(at ?t y)"), "there is no object '?t'"),
    (_with("init", ("open", "y) (at c y")), "there is no object 'y) (at c y'"),
    (_with("init", ("open y)(open", "y")), "there is no predicate 'open y)(open'"),
    (_with("init", ""), "init[4]: empty atom string"),
    (_with("init", "(not)"), "init[4]: empty atom string"),
    (_with("init", ()), "init[4]: empty atom"),
    (_with("init", "(at b y"), "init[4]: unbalanced parentheses in '(at b y'"),
    (_with("goal", "(at b y))"), "goal[2]: unbalanced parentheses in '(at b y))'"),
    (_with("values", ("(weight b", 1)), "values['(weight b']: unbalanced parentheses in '(weight b'"),
    (_with("values", ((), 1)), "values[()]: empty atom"),
    (_with("goal", "(at b zz)"), "goal[2] '(at b zz)': there is no object 'zz'"),
    (_with("goal", "(at b c)"), "goal[2] '(at b c)': object 'c' is of type 'crate', argument 1 of 'at' takes 'place'"),
    (_with("goal", "(not (near b y))"), "goal[2] '(not (near b y))': there is no predicate 'near'"),
    (_with("values", ("(speed)", 1)), "values['(speed)']: there is no function 'speed'"),
    (_with("values", ("(weight zz)", 1)), "values['(weight zz)']: there is no object 'zz'"),
    (_with("values", ("(weight y)", 1)), "object 'y' is of type 'yard', argument 0 of 'weight' takes 'thing'"),
    (_with("values", ("(weight)", 1)), "values['(weight)']: 'weight' takes 1 argument, got 0"),
    (_with("values", ("(weight b) ", 1)), "values['(weight b)']: the value is given twice"),
    (_with("values", ("(fuel)", float("inf"))), "values['(fuel)']: the value is not finite"),
    (_with("values", ("(fuel)", float("nan"))), "values['(fuel)']: the value is not finite"),
    (_with("objects", ("hall", "room")), "objects['hall']: it is a constant of the domain"),
    (_with("objects", ("Y", "yard")), "objects['Y']: the object is given twice"),
    (_with("objects", ("z", "shed")), "objects['z']: there is no type 'shed'"),
    (_with("objects", ("z) (:init", "yard")), "objects['z) (:init']: not a PDDL name"),
    (_with("objects", ("2z", "yard")), "objects['2z']: not a PDDL name"),
    (_with("objects", ("", "yard")), "objects['']: not a PDDL name"),
    ({**base(), "name": "x)"}, "name 'x)': not a PDDL name"),
    ({**base(), "goal": "(open y)) (:metric minimize (fuel)"}, "goal: expected one PDDL formula"),
    ({**base(), "goal": "(open y) (open hall)"}, "goal: expected one PDDL formula"),
    ({**base(), "goal": "open"}, "goal: expected one PDDL formula"),
    ({**base(), "goal": "(open y"}, "goal: expected one PDDL formula"),
    ({**base(), "metric": "minimize"}, "metric 'minimize': expected 'minimize <expression>'"),
    ({**base(), "metric": "least (fuel)"}, "metric 'least (fuel)'"),
    ({**base(), "metric": "minimize (fuel)) (:goal (and)"}, "expected 'minimize <expression>'"),
]


@pytest.mark.parametrize("given, message", ERRORS, ids=[m[:60] for _, m in ERRORS])
def test_errors_name_the_entry(domain, given, message):
    with pytest.raises(ValueError) as error:
        mymyr.Task.from_problem(domain, **given)
    assert str(error.value).startswith("mymyr: ")
    assert message in str(error.value)


def test_a_comment_cannot_hide_what_follows_the_goal(domain):
    a = mymyr.Task.from_problem(domain, **{**base(), "goal": "(and (at b hall) (at c y)) ; )) (:metric x"})
    assert_equal_tasks(a, mymyr.Task.from_problem(domain, **base()))


def test_argument_types(domain):
    for key, value, message in [
        ("objects", "y", "objects is a dict from names to types, or a list of names"),
        ("objects", {"y": 3}, "objects['y']: the type of an object is a name"),
        ("objects", {"y": ["yard", 3]}, "objects['y']: the type of an object is a name"),
        ("objects", ["y", 3], "objects[1]: a name is a str"),
        ("init", "(at b y)", "init is a list of atoms"),
        ("init", [3], "init[0]: expected an atom or literal"),
        ("init", ["(at b y)", ("at", 0, 1)], "init[1]: the objects of an atom are names or Objects (an index"),
        ("goal", [(3, "b")], "goal[0]: the predicate of an atom is a name or a Predicate"),
        ("values", [1, 2], "values is a dict"),
        ("values", {"(fuel)": "much"}, "values['(fuel)']: a value is a number"),
        ("values", {3: 1}, "values[3]: expected an atom or literal"),
        ("goal", 3, "goal is a list of atoms"),
    ]:
        with pytest.raises(TypeError, match=re.escape(message)):
            mymyr.Task.from_problem(domain, **{**base(), key: value})
    task = mymyr.Task.from_problem(domain, **base())
    for arguments, message in [
        (dict(add_objects={"d": 3}), "add_objects['d']: the type of an object is a name"),
        (dict(add_objects=[3]), "add_objects[0]: a name is a str"),
        (dict(remove_objects=["b", 3]), "remove_objects[1]: a name is a str or an Object"),
    ]:
        with pytest.raises(TypeError, match="^mymyr: " + re.escape(message)):
            task.variant(**arguments)
    with pytest.raises(TypeError):
        mymyr.Task.from_problem(domain, objects=["a"])  # no goal


def test_errors_inside_a_formula_are_the_parsers(domain):
    with pytest.raises(mymyr.PddlError, match="undefined predicate 'near'"):
        mymyr.Task.from_problem(domain, **{**base(), "goal": "(near b y)"})
    with pytest.raises(mymyr.PddlError, match="object 'c' has a type incompatible with parameter 1 of 'at'"):
        mymyr.Task.from_problem(domain, **{**base(), "goal": "(and (at b hall) (at b c))"})


@pytest.mark.parametrize(
    "key, value, message, line",
    [
        ("goal", "(or (at b y) (at zz y))", "goal: undefined object 'zz'", "(:goal (or (at b y) (at zz y)))"),
        ("goal", "(and (at b y)\n  (near b y))", "goal: undefined predicate 'near'", "(near b y)))"),
        ("metric", "minimize (speed)", "metric: undefined function", "(:metric minimize (speed))"),
    ],
)
def test_errors_of_reading_the_written_problem_say_where(domain, key, value, message, line):
    with pytest.raises(mymyr.PddlError) as error:
        mymyr.Task.from_problem(domain, **{**base(), key: value})
    assert error.value.message.startswith(message)
    assert error.value.message.endswith(f"(in '{line}' of the problem written from the values)")
    # there is no file, and the lines of the written problem are not the caller's
    assert error.value.line is None and error.value.path is None
    assert str(error.value) == error.value.message
    with pytest.raises(mymyr.PddlError, match=re.escape(message)):
        mymyr.Task.from_problem(domain, **base()).variant(**{key: value})


def test_a_wrongly_typed_goal_atom_of_a_problem_file(domain, tmp_path):
    problem = tmp_path / "p.pddl"
    problem.write_text(
        "(define (problem p) (:domain depot)\n (:objects y - yard c - crate)\n (:init (at c y))\n"
        " (:goal (and (at c hall)\n   (at c c))))\n"
    )
    with pytest.raises(mymyr.PddlError) as error:
        mymyr.Task.from_pddl(domain, problem)
    assert error.value.line == 5
    assert "object 'c' has a type incompatible with parameter 1 of 'at'" in str(error.value)


def test_a_wrongly_typed_constant_of_an_action():
    with pytest.raises(mymyr.PddlError, match=r"incompatible with parameter 0 of 'at' \(in action a\)"):
        mymyr.Domain.from_string(
            "(define (domain m) (:requirements :typing) (:types t u - object) (:constants c - u) (:predicates (at ?x - t))"
            " (:action a :parameters () :precondition (at c) :effect (not (at c))))"
        )


# ---- variants -------------------------------------------------------------------------------------------------------

PROBLEM = """(define (problem small) (:domain depot)
  (:requirements :negative-preconditions)
  (:objects y - yard b - box c - crate)
  (:init (at b y) (at c hall) (road y hall) (road hall y)
         (= (weight b) 1) (= (weight c) 2) (= (fuel) 9) (= (total-cost) 0))
  (:goal (forall (?b - box) (at ?b hall)))
  (:metric minimize (total-cost)))
"""


def problem_task(domain, tmp_path, **edits):
    """The task of PROBLEM with the edits, (old, new) texts, read from a file."""
    text = PROBLEM
    for old, new in edits.values():
        assert old in text
        text = text.replace(old, new)
    path = tmp_path / "p.pddl"
    path.write_text(text)
    return mymyr.Task.from_pddl(domain, path)


def test_variant_against_the_edited_file(domain, tmp_path):
    task = problem_task(domain, tmp_path)
    assert_equal_tasks(task.variant(), task)
    goal = "(:goal (forall (?b - box) (at ?b hall)))"
    assert_equal_tasks(
        task.variant(goal=["(at c y)", "(not (marked b))"], name="other"),
        problem_task(domain, tmp_path, goal=(goal, "(:goal (and (at c y) (not (marked b))))"),
                     name=("(problem small)", "(problem other)")),
    )  # fmt: skip
    assert_equal_tasks(
        task.variant(metric="maximize (fuel)"),
        problem_task(domain, tmp_path, metric=("minimize (total-cost)", "maximize (fuel)")),
    )
    assert_equal_tasks(
        task.variant(values={"(fuel)": 3, "(weight c)": 0.5}),
        problem_task(domain, tmp_path, fuel=("(= (fuel) 9)", "(= (fuel) 3)"),
                     weight=("(= (weight c) 2)", "(= (weight c) 0.5)")),
    )  # fmt: skip
    # a new object, its static and fluent atoms and its value
    assert_equal_tasks(
        task.variant(add_objects={"d": "box"}, init=["(at d y)", "(at b y)", "(at c hall)"], values={"(weight d)": 4}),
        problem_task(domain, tmp_path, objects=("c - crate)", "c - crate d - box)"),
                     init=("(at b y) (at c hall) (road y hall) (road hall y)",
                           "(road y hall) (road hall y) (at d y) (at b y) (at c hall)"),
                     value=("(= (fuel) 9)", "(= (fuel) 9) (= (weight d) 4)")),
    )  # fmt: skip
    # an object goes with the atoms and values that name it
    assert_equal_tasks(
        task.variant(remove_objects=["C"]),
        problem_task(domain, tmp_path, objects=(" c - crate", ""), atom=("(at c hall) ", ""),
                     value=("(= (weight c) 2) ", "")),
    )  # fmt: skip
    # the same name with another type
    assert_equal_tasks(
        task.variant(remove_objects=["c"], add_objects={"c": "box"}, init=["(at c y)"], values={"(weight c)": 2}),
        problem_task(domain, tmp_path, objects=("c - crate", "c - box"),
                     init=("(at b y) (at c hall) (road y hall) (road hall y)", "(road y hall) (road hall y) (at c y)")),
    )  # fmt: skip


def test_variant_from_a_state(domain, tmp_path):
    task = problem_task(domain, tmp_path)
    state = task.apply(task.apply(task.initial_state, "(move b y hall)"), "(mark y)")
    moved = task.variant(init=state)
    expected = problem_task(
        domain, tmp_path,
        init=("(at b y) (at c hall) (road y hall) (road hall y)", "(road y hall) (road hall y) (at b hall) (at c hall) "
              "(marked y)"),
        fuel=("(= (fuel) 9)", "(= (fuel) 8)"),
    )  # fmt: skip
    s, e = moved.initial_state, expected.initial_state
    assert sorted(map(str, s.atoms())) == sorted(map(str, e.atoms()))
    assert dict(zip(moved.numeric_names, s.numeric_values())) == dict(zip(expected.numeric_names, e.numeric_values()))
    assert sorted(map(str, moved.applicable_actions(s))) == sorted(map(str, expected.applicable_actions(e)))
    assert s.is_goal() and e.is_goal()
    given = task.variant(init=state.atoms(), values={"(fuel)": 8})
    assert_equal_tasks(given, moved)
    other = task.variant(init=state, values={"(fuel)": 100}, goal=["(at c y)"])
    assert dict(zip(other.numeric_names, other.initial_state.numeric_values()))["(fuel)"] == 100
    with pytest.raises(ValueError, match="init: the state belongs to another task"):
        task.variant(init=moved.initial_state)


def test_variant_from_a_state_without_some_objects(domain, tmp_path):
    task = problem_task(domain, tmp_path)
    # the state has atoms of b and c and a value of each
    state = task.apply(task.apply(task.initial_state, "(move b y hall)"), "(mark y)")
    goal = "(:goal (forall (?b - box) (at ?b hall)))"
    init = "(at b y) (at c hall) (road y hall) (road hall y)\n         (= (weight b) 1) (= (weight c) 2) (= (fuel) 9)"
    without_c = task.variant(init=state, remove_objects=["c"])
    expected = problem_task(
        domain, tmp_path, objects=(" c - crate", ""),
        init=(init, "(road y hall) (road hall y) (at b hall) (marked y) (= (weight b) 1) (= (fuel) 8)"),
    )  # fmt: skip
    assert_equal_tasks(without_c, expected)
    assert without_c.initial_state.numeric_values() == expected.initial_state.numeric_values()
    without_b = task.variant(init=state, remove_objects=["b"], goal=["(at c hall)"])
    expected = problem_task(
        domain, tmp_path, objects=(" b - box", ""), goal=(goal, "(:goal (and (at c hall)))"),
        init=(init, "(road y hall) (road hall y) (at c hall) (marked y) (= (weight c) 2) (= (fuel) 8)"),
    )  # fmt: skip
    assert_equal_tasks(without_b, expected)
    # a list that the caller writes is checked as it is, and so are values=
    with pytest.raises(ValueError, match=re.escape("init[1] '(at c hall)': there is no object 'c'")):
        task.variant(init=state.atoms(), remove_objects=["c"])
    with pytest.raises(ValueError, match=re.escape("values['(weight c)']: there is no object 'c'")):
        task.variant(init=state, remove_objects=["c"], values={"(weight c)": 1})


def test_variant_errors(domain, tmp_path):
    task = problem_task(domain, tmp_path)
    for arguments, message in [
        (dict(remove_objects=["zz"]), "remove_objects['zz']: there is no object 'zz'"),
        (dict(remove_objects=["hall"]), "remove_objects['hall']: it is a constant of the domain"),
        (dict(remove_objects=["y"], goal=["(at b y)"]), "goal[0] '(at b y)': there is no object 'y'"),
        (dict(add_objects={"b": "box"}), "add_objects['b']: the task has an object of that name"),
        (dict(add_objects={"d": "bag"}), "objects['d']: there is no type 'bag'"),
        (dict(init=["(at b y)", "(at b zz)"]), "init[1] '(at b zz)': there is no object 'zz'"),
        (dict(goal=["(at b hall)", "(near b)"]), "goal[1] '(near b)': there is no predicate 'near'"),
        (dict(values={"(weight zz)": 1}), "values['(weight zz)']: there is no object 'zz'"),
    ]:
        with pytest.raises(ValueError) as error:
            task.variant(**arguments)
        assert str(error.value).startswith("mymyr: ") and message in str(error.value), arguments
    with pytest.raises(TypeError, match="remove_objects is a list of names"):
        task.variant(remove_objects="c")


def test_variant_refuses_a_kept_goal_or_metric_that_names_a_removed_object(domain):
    task = mymyr.Task.from_problem(domain, **base())
    with pytest.raises(ValueError, match=r"^mymyr: remove_objects\['c'\]: the goal names it"):
        task.variant(remove_objects=["c"])
    assert len(task.variant(remove_objects=["c"], goal=["(at b hall)"]).formalism.objects) == 3
    weighed = task.variant(metric="minimize (weight c)")
    with pytest.raises(ValueError, match=r"^mymyr: remove_objects\['c'\]: the metric names it"):
        weighed.variant(remove_objects=["c"], goal=[])
    # a predicate, a type or a variable of the same name is no mention of the object
    quantified = mymyr.Task.from_problem(
        domain, objects={"box": "crate", "b": "box"}, init=["(at b hall)"], goal="(forall (?box - box) (stored ?box))"
    )
    assert len(quantified.variant(remove_objects=["box"]).formalism.objects) == 2


def test_variant_finds_a_removed_object_in_a_difference(domain):
    goal = "(>= (- (weight c) (weight b)) 0)"
    task = mymyr.Task.from_problem(domain, **{**base(), "goal": goal})
    for arguments in (dict(), dict(add_objects={"c": "box"})):
        with pytest.raises(ValueError, match=r"^mymyr: remove_objects\['c'\]: the goal names it"):
            task.variant(remove_objects=["c"], **arguments)
    task = mymyr.Task.from_problem(domain, **{**base(), "goal": [], "metric": "minimize (- (weight c) (fuel))"})
    with pytest.raises(ValueError, match=r"^mymyr: remove_objects\['c'\]: the metric names it"):
        task.variant(remove_objects=["c"])
    assert len(task.variant(remove_objects=["b"]).formalism.objects) == 3


def test_variant_keeps_the_derived_predicates_of_the_problem(domain, tmp_path):
    problem = tmp_path / "p.pddl"
    text = (
        "(define (problem d) (:domain depot) (:objects y - yard b - box c - box)\n"
        "  (:predicates (done ?x - box))\n  (:init (at b y) (at c y) (road y hall))\n"
        "  (:goal (and (done b)))\n  (:derived (done ?x - box) (stored ?x)))"
    )
    problem.write_text(text)
    task = mymyr.Task.from_pddl(domain, problem)
    assert_equal_tasks(task.variant(), task)
    edited = tmp_path / "q.pddl"
    edited.write_text(text.replace(" c - box", ""). replace(" (at c y)", ""))
    assert_equal_tasks(task.variant(remove_objects=["c"]), mymyr.Task.from_pddl(domain, edited))
    # a list of literals may name them as well as the domain's predicates
    edited.write_text(text.replace("(:goal (and (done b)))", "(:goal (and (done c) (not (done b))))"))
    expected = mymyr.Task.from_pddl(domain, edited)
    assert_equal_tasks(task.variant(goal=["(done c)", "(not (done b))"]), expected)
    assert_equal_tasks(task.variant(goal=[task.literal("(done c)")]), task.variant(goal="(and (done c))"))
    for arguments, message in [
        (dict(goal=["(done y)"]), "goal[0] '(done y)': object 'y' is of type 'yard', argument 0 of 'done' takes 'box'"),
        (dict(goal=["(done b c)"]), "goal[0] '(done b c)': 'done' takes 1 argument, got 2"),
        (dict(init=["(done b)"]), "init[0] '(done b)': 'done' is a derived predicate"),
    ]:
        with pytest.raises(ValueError, match="^mymyr: " + re.escape(message)):
            task.variant(**arguments)


def test_variant_keeps_the_task_options(domain):
    task = mymyr.Task.from_problem(domain, **base(), atoms="reachable", numeric_storage="f64",
                                   collapse_unused_parameters=False)  # fmt: skip
    other = task.variant(goal=["(at b hall)"])
    assert other.options == task.options
    unused = mymyr.Domain.from_string(
        "(define (domain u) (:predicates (p ?x)) (:action a :parameters (?x ?y) :precondition (p ?x) :effect (p ?x)))"
    )
    for collapse, parameters in ((True, 1), (False, 2)):
        task = mymyr.Task.from_problem(unused, objects=["m"], goal=[], collapse_unused_parameters=collapse)
        assert len(task.variant(add_objects=["n"]).formalism.schemas[0].parameters) == parameters


def test_variant_of_a_task_of_the_text_format(tmp_path):
    ring = mymyr.Domain.from_string(
        "(define (domain ring) (:requirements :strips) (:predicates (next ?a ?b) (at ?a))"
        " (:action go :parameters (?a ?b) :precondition (and (at ?a) (next ?a ?b)) :effect (and (at ?b) (not (at ?a)))))"
    )
    task = mymyr.Task.from_problem(ring, objects=["a", "b", "c"], init=["(at a)", "(next a b)", "(next b c)"],
                                   goal=["(at c)"])  # fmt: skip
    path = tmp_path / "t.txt"
    path.write_text(task.to_text())
    text = mymyr.Task.from_text(path)
    with pytest.raises(ValueError, match="^mymyr: the task was not read from PDDL.*give goal="):
        text.variant()
    name = dict(zip(sorted(["a", "b", "c"]), sorted(o.name for o in text.formalism.objects)))
    again = text.variant(goal=[("at", name["c"])])
    assert len(search.astar(again).plan) == 2
    assert_equal_tasks(again.variant(), again)
    longer = again.variant(add_objects=["d"], init=[("at", name["a"]), ("next", name["c"], "d")], goal=["(at d)"])
    assert len(search.astar(longer).plan) == 3


@pytest.mark.parametrize("name", ["logistics00__probLOGISTICS-6-1", "philosophers__p03-phil4",
                                  "openstacks-opt08-adl__p03"])  # fmt: skip
def test_variant_of_vendored_text_tasks(name):
    from conftest import text_task

    task = text_task(name)
    goal = [str(x) for x in task.encoding_goal if "@" not in str(x)]
    again = task.variant(goal=goal)
    assert sorted(map(str, again.initial_state.atoms())) == sorted(map(str, task.initial_state.atoms()))
    a, b = task.initial_state, again.initial_state
    assert sorted(map(str, task.applicable_actions(a))) == sorted(map(str, again.applicable_actions(b)))


# ---- pickling, threads, training ------------------------------------------------------------------------------------


def test_pickling_in_a_subprocess(domain, tmp_path):
    task = mymyr.Task.from_problem(domain, **{**base(), "goal": "(forall (?b - box) (at ?b hall))"})
    other = task.variant(add_objects={"d": "box"}, init=["(at b y)", "(at d y)"], values={"(weight d)": 1})
    path = tmp_path / "tasks.pkl"
    path.write_bytes(pickle.dumps((task, other, other.initial_state)))
    code = (
        "import pathlib, pickle, sys\n"
        "task, other, state = pickle.loads(pathlib.Path(sys.argv[1]).read_bytes())\n"
        "assert state == other.initial_state\n"
        "again = other.variant(goal=['(at d hall)'])\n"
        "print(task.fingerprint, other.fingerprint, again.fingerprint)\n"
    )
    out = run_code(code, str(path), capture_output=True).stdout.split()
    assert [int(x) for x in out] == [task.fingerprint, other.fingerprint,
                                     other.variant(goal=["(at d hall)"]).fingerprint]  # fmt: skip


# Each way to make a task, run 50 times in a child, and the memory one of them takes.
MEMORY = """
import gc, json, pickle, sys
import mymyr
from mymyr import rl
domain_path, problem_path, given, mode = sys.argv[1:]
given = json.loads(given)
domain = mymyr.Domain.from_file(domain_path)
data = pickle.dumps(mymyr.Task.from_pddl(domain, problem_path))


def with_variant(task):
    return task, task.variant()


make = {
    "shared": lambda: mymyr.Task.from_pddl(domain, problem_path),
    "unpickled": lambda: pickle.loads(data),
    "path": lambda: mymyr.Task.from_pddl(domain_path, problem_path),
    "values_shared": lambda: mymyr.Task.from_problem(domain, **given),
    "values_path": lambda: mymyr.Task.from_problem(domain_path, **given),
    "table_shared": lambda: rl.TaskTable.from_pddl(domain, [problem_path], threads=1),
    "table_path": lambda: rl.TaskTable.from_pddl(domain_path, [problem_path], threads=1),
    "shared_variants": lambda: with_variant(mymyr.Task.from_pddl(domain, problem_path)),
    "unpickled_variants": lambda: with_variant(pickle.loads(data)),
}[mode]


def resident():
    return next(int(line.split()[1]) for line in open("/proc/self/status") if line.startswith("VmRSS"))


first = make()
gc.collect()
before = resident()
tasks = [make() for _ in range(50)]
gc.collect()
print((resident() - before) / 50)
"""


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="reads /proc")
def test_tasks_hold_no_parsed_domain_of_their_own():
    # a domain that takes more memory parsed (600 KB) than a task of it (500 KB)
    pair = next(p for p in PDDL_PAIRS if p[1].parent.name.startswith("caldera-split"))
    given = json.dumps(parts(pair[1])[0])

    def kilobytes(mode):
        return float(run_code(MEMORY, str(pair[0]), str(pair[1]), given, mode, capture_output=True).stdout)

    for reference, modes in [
        ("shared", ["unpickled", "path"]),
        ("values_shared", ["values_path"]),
        ("table_shared", ["table_path"]),
        ("shared_variants", ["unpickled_variants"]),  # the domain that variant parses is one for all tasks
    ]:
        shared = kilobytes(reference)
        for mode in modes:
            assert kilobytes(mode) < 1.3 * shared, (mode, shared)


def test_variants_of_a_restored_task_from_several_threads(domain):
    task = mymyr.Task.from_problem(domain, **base())
    expected = task.variant(goal=["(at b hall)"]).fingerprint
    for _ in range(5):
        restored = pickle.loads(pickle.dumps(task))  # has no parsed domain yet
        got = [None] * 4

        def work(k):
            got[k] = restored.variant(goal=["(at b hall)"]).fingerprint

        threads = [threading.Thread(target=work, args=(k,)) for k in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert got == [expected] * 4


def test_one_domain_from_several_threads(domain):
    expected = [mymyr.Task(domain.instantiate_string(random_problem(s)[0])).fingerprint for s in range(40)]
    got = [None] * 40

    def work(start):
        for s in range(start, 40, 4):
            task = mymyr.Task.from_problem(domain, **random_problem(s)[1])
            assert task.variant().fingerprint == task.fingerprint
            got[s] = task.fingerprint

    threads = [threading.Thread(target=work, args=(k,)) for k in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert got == expected


def test_an_environment_steps_through_a_table_of_generated_tasks(domain, tmp_path):
    tasks = [mymyr.Task.from_problem(domain, **base())]
    tasks.append(tasks[0].variant(goal=["(at b hall)"]))
    tasks.append(tasks[0].variant(add_objects={"d": "box", "z": "yard"},
                                  init=["(at d z)", "(at b y)", "(road z y)", "(road y z)"],
                                  values={"(weight d)": 1}, goal=["(at d y)"]))  # fmt: skip
    table = rl.TaskTable(tasks)
    pool = rl.CpuEnvPool(table, num_envs=3, seed=0, max_steps=6)
    batch = pool.reset(task_ids=[0, 1, 2])
    assert rl.decode(table, batch.states, batch.task_ids) == [task.initial_state for task in tasks]
    for _ in range(20):
        batch = pool.step()
        states = rl.decode(table, batch.states, batch.task_ids)
        assert [str(s.task.fingerprint) for s in states] == [str(tasks[i].fingerprint) for i in batch.task_ids]
    # the tasks of a table read from files have variants too
    (tmp_path / "domain.pddl").write_text(DOMAIN)
    (tmp_path / "p.pddl").write_text(PROBLEM)
    loaded = rl.TaskTable.from_pddl(tmp_path / "domain.pddl", [tmp_path / "p.pddl"]).tasks[0]
    assert_equal_tasks(loaded.variant(), mymyr.Task.from_pddl(domain, tmp_path / "p.pddl"))
