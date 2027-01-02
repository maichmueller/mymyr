# Parsing and tasks

`Task.from_pddl(domain, problem)` parses PDDL when mymyr is built with the loki front end (enabled by default).
[`Task.from_problem`](#problems-from-values) takes the parts of a problem as Python values.
`Task.from_text(path)` reads a normalized task file. `mymyr.formalism.read_task_text(path)` exposes the normalized
formalism without compiling a search task. Option names and defaults follow the [API conventions](conventions.md).

A `Task` owns the compiled planning data. Its `initial_state`, `State` values and `Action` labels are immutable and
hashable. A state contains true fluent atoms and, for numeric tasks, numeric values. `task.state(atoms, values=...)`
creates another state value; numeric tasks require values. Derived atoms come from axioms and can be read with
`state.derived_atoms()`.

`task.formalism` gives read-only views of types, objects, predicates, functions, action schemas, axioms, initial facts
and goals. These views keep the task alive. Action schemas expose their parameters, preconditions and conditional
effects. A ground `Action` is a schema plus its full object binding; use `task.apply(state, action)` to produce its
successor.

```python
from pathlib import Path

import mymyr

data = Path("tests/data/pddl/counters")
task = mymyr.Task.from_pddl(data / "domain.pddl", data / "p01.pddl")
state = task.initial_state

print(task.formalism.schemas[0].name, task.formalism.schemas[0].parameters)
print(task.formalism.goal)
print(state.numeric_values())

action = task.applicable_actions(state, schema="inc")[0]
next_state = task.apply(state, action)
print(action, next_state.numeric_values())
```

## Semantics

The semantics of the supported PDDL fragment are as follows; the notes at the end of this section list the points where an implementation could reasonably differ.

- **Types.** A parameter, a quantified variable or a `forall` effect variable of type `(either a b)` ranges over the
  objects of `a`, of `b` and of their subtypes. An object or constant declared `(either a b)` belongs to `a`, to `b`
  and to their supertypes.
- **Conditions.** Goals, preconditions, effect conditions (also inside `forall` effects and nested conditional
  effects) and derived predicate bodies may use every condition of the ADL fragment: `and`, `or`, `not` over any
  condition, `imply`, typed `exists` and `forall` in any nesting, equality `(= ?x ?y)`, constants and numeric
  comparisons. They are compiled into conjunctions of literals and comparisons plus derived predicates, as in Fast
  Downward's translator. Negations are pushed down to literals and comparisons; a negated comparison is the
  complementary one. A universal quantifier becomes the negated literal of a derived helper predicate that holds
  when some binding satisfies the negated body. Disjunctions split an action or a derived predicate rule into one copy
  per disjunct, and a conditional effect into one effect per disjunct. An existential precondition adds its variables
  to the action's parameters, so the actions list one instance per witness. A goal part that is not a literal or a
  comparison becomes a nullary helper predicate. So does the condition of an effect inside a `forall` effect that
  quantifies universally over the effect's variable, as a helper over its free variables. The helper predicates
  (`@domain-<k>`, `@problem-<k>`, see [Helper predicates](#helper-predicates)) appear in `task.formalism` and among a
  state's derived atoms like any other derived predicate. Two consequences: a comparison with an undefined side does not falsify a universal quantifier (it is
  false negated, too), and a derived predicate that depends on itself through a universal quantifier is refused as not
  stratifiable (`ValueError`).
- **Conditional effects.** The effects whose conditions hold in the state an action is applied to fire, and every
  effect reads the values of that state. A numeric effect that fires conflicts with an earlier one of the same action
  on the same ground function: an `assign` with any other effect, an additive effect (`increase`, `decrease`) with a
  multiplicative one (`scale-up`, `scale-down`). A conflict makes the action inapplicable; effects that do not fire
  take no part in one. An effect fires once however its condition holds: an increase under `(or a b)` or under an
  `exists` is added once when both parts, or several witnesses, are true. Such a condition becomes a helper predicate.
  `total-cost` effects follow the same rules. The parser keeps one of several literally equal `when` effects of one
  `and`, so write an increase that shall count twice as one effect with the sum.
- **Numeric values.** A ground function without a value in `:init` is undefined, and so is an expression that reads
  an undefined value or divides by zero. A comparison with an undefined side is false, in preconditions, goals, axiom
  bodies and effect conditions alike. An action is inapplicable when an effect that fires has an undefined value,
  scales down by zero, or increases, decreases or scales an undefined value; `assign` gives an undefined function a
  value. `state.numeric_values()` shows undefined values as NaN. Every ground function an `assign` effect can target
  has a numeric slot from the start (so every state of a task has the same size); a task whose `assign` effects can
  target more than 65536 ground functions without an initial value is refused with `ValueError`.
- **Metrics.** With `(:metric minimize (total-cost))`, or without a metric in a domain that declares `total-cost`,
  the cost of a plan is the sum of the `total-cost` effects of its actions. With `(:metric minimize <expression>)` over
  numeric fluents, the cost of a plan is the expression's value in the state it reaches, and `total-cost` effects do
  not count. Without a metric and `total-cost`, every action costs 1. A `maximize` metric, and a metric that combines
  `total-cost` with other terms, are refused, naming the metric: best-first searches return `FAILED` with that message,
  the other searches, state spaces and heuristics with real costs raise `ValueError`. A metric that is undefined in the
  start state or in a reached state stops the search or state space with an error naming it.

```python
import mymyr
from mymyr import search

fuel = mymyr.Domain.from_string("""
(define (domain fuel) (:requirements :strips :numeric-fluents)
  (:predicates (at-goal))
  (:functions (fuel) (used))
  (:action fill :parameters () :precondition (and) :effect (and (assign (fuel) 2)))
  (:action drive :parameters () :precondition (>= (fuel) 1)
    :effect (and (at-goal) (decrease (fuel) 1) (increase (used) 1))))""")
fuel_problem = "(define (problem p) (:domain fuel) (:init (= (used) 0)) (:goal (at-goal)) (:metric {} (used)))"

fuel_task = mymyr.Task(fuel.instantiate_string(fuel_problem.format("minimize")))
assert fuel_task.numeric_names == ["(fuel)", "(used)"]  # fuel is undefined until `fill` assigns it
result = search.astar(fuel_task)
assert [str(a) for a in result.plan] == ["(fill)", "(drive)"] and result.cost == 1

refused = search.astar(mymyr.Task(fuel.instantiate_string(fuel_problem.format("maximize"))))
assert refused.status == search.Status.FAILED and "maximize" in refused.message
```

Notes:

- a variable of type `(either a b)` ranges over the objects of `a` and of `b`;
- goals with a quantifier or a disjunction over a conjunction (such as `(forall (?x - t) (imply (s ?x) (p ?x)))`),
  effect conditions with a universal quantifier over a `forall` effect's variable and conditional effects nested in a
  conditional effect with an existential condition load;
- a conditional effect that does not fire records no effect family, so it cannot make its action inapplicable;
- in a numeric constraint without parameters, a unary minus over an expression with fluents is kept;
- a division by zero is undefined also between constants, and a `scale-down` by zero makes its action inapplicable;
- `maximize` metrics and metrics that combine `total-cost` with other terms are refused rather than minimized, and an
  undefined metric value is an error;
- the transition costs of a state space are the exact sums of the actions' `total-cost` increases (no cost is computed as
  a difference of depths, which would round fractional costs), so its goal distances equal plan costs;
- heuristics use the task's action costs by default (`costs="auto"`, see the heuristics guide), whereas the unit-cost heuristics count
  every action 1.

## Helper predicates

The derived predicates that normalization introduces for the conditions it compiles (see Conditions above) are
*helpers*. Their names are a stable contract, so that code downstream can recognize and filter them:

- `@domain-<k>`: a helper of the domain, for a universal quantifier in a precondition, an effect condition or a rule
  body of the domain, or for the condition of an effect inside a `forall` effect. The domain's helpers are numbered
  `k = 0, 1, ...` in the order of their predicates in `task.formalism.predicates`; they depend on the domain alone, so
  every problem of a domain has the same domain helpers under the same names.
- `@problem-<k>`: a helper of one problem, for a goal part that is not a literal or a comparison, a quantifier inside
  it, or a rule body of the problem. Numbered from 0 per problem, after the domain's predicates: `@problem-0` of two
  problems are unrelated predicates.

A PDDL name cannot contain `@`, so no declared predicate has a helper's name and a declared predicate is never taken
for one, whatever its name. The names are deterministic: the same files give the same helpers under the same names in
every run, with any number of threads; within a kind they follow the order in which normalization meets the
conditions in the files.

`Predicate.helper` gives the kind: `None` for a declared predicate (every static and fluent one among them), `"domain"`
or `"problem"` for a helper. The text format records it (predicate kinds `C` and `P`), so tasks read with
`Task.from_text` and unpickled tasks keep it. Helpers appear under their names wherever predicates do: in
`task.formalism`, in derived atoms (`(@domain-0 a b)`), in the relation names of encodings (`[+]@domain-0[g][sat]`;
see [Encoding](encoding.md) for `include_derived="domain"` and `relation_compiled`) and in the output of `mymyr info`.
`Task.to_pddl` and `mymyr.write_pddl` spell a domain helper `helper-domain-<k>` (extending the prefix with `_` while
that names a declared predicate, function or type) and write a problem helper into the goal as the formula it stands
for; reading the files back gives a task whose former domain helpers are declared derived predicates.

```python
import mymyr

doors = mymyr.Domain.from_string("""
(define (domain doors) (:requirements :adl :derived-predicates)
  (:predicates (open ?d) (locked ?d) (axiom_0))
  (:derived (axiom_0) (exists (?d) (open ?d)))
  (:action unlock :parameters (?d) :precondition (forall (?e) (not (open ?e))) :effect (not (locked ?d)))
  (:action open :parameters (?d) :precondition (not (locked ?d)) :effect (open ?d)))""")
doors_task = mymyr.Task(doors.instantiate_string(
    "(define (problem p) (:domain doors) (:objects a b) (:init (locked a) (locked b))"
    " (:goal (and (axiom_0) (or (open a) (open b)))))"))
helpers = {p.name: p.helper for p in doors_task.formalism.predicates if p.helper is not None}
assert helpers == {"@domain-0": "domain", "@problem-0": "problem"}
assert next(p for p in doors_task.formalism.predicates if p.name == "axiom_0").helper is None  # declared
assert [str(x) for x in doors_task.encoding_goal] == ["(axiom_0)"]
```

## Unused parameters

An action parameter is *unused* when nothing but its type mentions it: it occurs in no literal of the precondition
(equality and inequality included), in no numeric constraint, in no effect (add, delete, numeric and `total-cost`
effects), and in no condition or effect of a conditional effect. Quantified conditions do not hide a use: a universal
quantifier becomes a derived predicate over the free variables of its body, so a parameter used inside one is an
argument of that predicate. Every object of the parameter's type gives the same transitions, so by default
normalization *collapses* it: the schema loses the parameter, its actions bind the other parameters only, and one
action stands for all objects of the type. A domain whose action has five unused parameters over twenty objects has
one action per binding of its other parameters where it had 20^5 = 3.2 million duplicates; searches report
`generated` over the collapsed actions.

The test applies to the normalized schemas, after the problem's static atoms have decided what they can: a
subformula over static predicates that is true or false in the problem is gone, and a disjunctive precondition is a
schema per disjunct. A parameter that only such a subformula mentions, or only some of the disjuncts, is unused in the
schemas without it: `(:action a :parameters (?x) :precondition (or (p ?x) (g)) ...)` keeps `?x` in the schema of
`(p ?x)` and collapses it in the schema of `(g)`, whose one action stands for `(a o)` with any object `o` while `(g)`
holds.

The option is `collapse_unused_parameters=True` of `Task.from_pddl`, `Domain.instantiate`,
`Domain.instantiate_string` and `rl.TaskTable.from_pddl` (C++: `frontend::InstantiateOptions::collapse_unused_parameters`;
CLI: `--keep-unused-parameters` switches it off). With `False` every parameter is bound to every object of its type,
as the PDDL is written. `Domain.formalism` is the domain as parsed, without collapsing.

- **Applicability.** A collapsed parameter needs an object of its type, as before: its *representative* is the first
  object of the type in object order (the domain's constants, then the problem's objects in declaration order), the
  same in every run and for any number of threads. When the problem has no object of the type, the schema has no
  action.
- **Written actions.** `str(action)`, `format_plan` and the plans of the CLI write an action with all its PDDL
  arguments, a collapsed parameter as its representative, so external validators accept the plans.
- **Reading plans.** `parse_plan`, `validate_plan`, `plan_rows` and the CLI accept any object of the parameter's type
  in its place: it is the same action. An object of another type is refused with `PlanError.WRONG_TYPE` (a
  `ValueError` from `parse_plan`) naming the object and the type. `task.action("(name o1 ... ok)")` reads the
  written form the same way.
- **Bindings.** `Action.binding`, `Action.objects` and `Schema.parameters` hold the bound parameters only;
  `Schema.collapsed_parameters` lists the collapsed ones as `(Parameter, representative)` pairs (the `Parameter`'s
  `position` is its place among the parameters as written), and `Schema.written_arity` counts the arguments of a
  written action. The environments, expansions, masks and labels of `mymyr.rl` bind the same parameters, so an
  action space has one action per collapsed action.
- **Encodings.** An action relation holds the bound parameters (`(action entity, o_1, ..., o_k)` over them): a
  collapsed parameter's object would be the same representative for every action and carry no information. The host,
  the device and JAX read the bindings of the same expansions, so their outputs stay identical.
- **Identity.** A task's `fingerprint` covers the setting (also when no parameter is collapsed), so datasets, state
  spaces and pickles made with one setting do not load against a task made with the other. The text format
  (`Task.to_text`, `Task.from_text`) records it, and pickles and saved datasets rebuild PDDL tasks with it.

Witness pruning (`witness_pruning=True` of the searches and environments) is a different, broader reduction: it keeps
one witness among the bindings of the parameters that the effects do not mention, also when the precondition does.
On a determinization of [probabilistic effects](#probabilistic-effects), a parameter that any outcome of an action
mentions counts for all of them, so that every outcome keeps the same bindings.

```python
import mymyr
from mymyr import search

lights = mymyr.Domain.from_string("""
(define (domain lights) (:requirements :typing)
  (:types switch room)
  (:predicates (on) (lit))
  (:action press :parameters (?s - switch ?r - room) :precondition (on) :effect (lit)))""")
lights_problem = """(define (problem p) (:domain lights) (:objects s1 s2 - switch r1 r2 r3 - room)
  (:init (on)) (:goal (lit)))"""
lit = mymyr.Task(lights.instantiate_string(lights_problem))
press = lit.formalism.schemas[0]
assert press.arity == 0 and press.written_arity == 2
assert [(p.position, rep.name) for p, rep in press.collapsed_parameters] == [(0, "s1"), (1, "r1")]
assert [str(a) for a in lit.applicable_actions(lit.initial_state)] == ["(press s1 r1)"]
assert search.parse_plan(lit, "(press s2 r3)") == lit.applicable_actions(lit.initial_state)  # the same action
lights_full = mymyr.Task(lights.instantiate_string(lights_problem, collapse_unused_parameters=False))
assert len(lights_full.applicable_actions(lights_full.initial_state)) == 6
assert lights_full.fingerprint != lit.fingerprint
```

## Problems from values

`Task.from_problem` builds a task from objects, atoms, numeric values and a goal given as Python values, without a
problem file, and `first.variant` changes some of them in an existing task. A generator of blocks problems:

```python
import random

import mymyr
from mymyr import rl, search

blocks = mymyr.Domain.from_file("tests/data/pddl/blocks/domain.pddl")


def towers(names, rng):
    """The "on" and "ontable" atoms of random towers over the blocks."""
    order = rng.sample(names, len(names))
    atoms = [("ontable", order[0])]
    for below, block in zip(order, order[1:]):
        atoms.append(("ontable", block) if rng.random() < 0.3 else ("on", block, below))
    return atoms


def blocks_problem(n, seed):
    rng = random.Random(seed)
    names = [f"b{i}" for i in range(n)]
    start = towers(names, rng)
    covered = {atom[2] for atom in start if atom[0] == "on"}
    init = start + [("clear", b) for b in names if b not in covered] + [("handempty",)]
    goal = [atom for atom in towers(names, rng) if atom[0] == "on"]
    return mymyr.Task.from_problem(blocks, objects=names, init=init, goal=goal, name=f"blocks-{n}-{seed}")


generated = [blocks_problem(4 + seed % 3, seed) for seed in range(6)]
assert all(search.astar(t, heuristic="max").solved for t in generated)
pool = rl.CpuEnvPool(rl.TaskTable(generated), num_envs=6, seed=0, max_steps=40)
pool.reset()
pool.step()

first = generated[0]
# another goal
other = first.variant(goal=["(ontable b0)", "(not (ontable b1))"])
# another initial state: here the one after a step
later = first.variant(init=first.apply(first.initial_state, first.applicable_actions(first.initial_state)[0]))
# one block more, and a goal formula of PDDL
bigger = first.variant(
    add_objects=["extra"],
    init=[*first.initial_state.atoms(), ("ontable", "extra"), ("clear", "extra")],
    goal="(exists (?x) (on extra ?x))",
)
assert len(bigger.formalism.objects) == len(first.formalism.objects) + 1
assert search.astar(bigger).cost == 2
```

The values are written as a PDDL problem that the front end reads, so the task is the one the parser makes of that
problem, with the same fingerprints, and it pickles as every task does. One `Domain` can be used from several threads.

`from_problem(domain, ...)` takes a `Domain` or the path of a domain file, the options of `from_pddl`, and:

- `objects`: a dict from names to types, or a list of names. A type is a name, a list of names (for `either`) or `None`
  (no type). The constants of the domain are objects of every problem and are not listed.
- `init`: the initial atoms, static ones included: `"(on a b)"`, `("on", "a", "b")`, `("on", ["a", "b"])` or a
  `GroundAtom`.
- `values`: the initial values of numeric fluents, e.g. `{"(fuel truck1)": 10, "(total-cost)": 0}`; a fluent without
  a value is undefined.
- `goal` (required): a list of ground literals, such as `["(on a b)", "(not (clear b))"]` (`[]` holds in every state),
  or a str with a PDDL goal formula, which may use quantifiers, disjunctions and comparisons.
- `metric`: e.g. `"minimize (total-cost)"`.
- `name`: the problem's name.

`variant` takes `add_objects`, `remove_objects`, `init`, `values`, `goal`, `metric` and `name`, and keeps what is not
given, the task's options included:

- `remove_objects` drops the initial atoms and values that name a removed object, those of a `State` given as `init`
  included. A goal or metric that names one is refused; give another one.
- `init` is a `State` of the task, with its numeric values, or a list of atoms. It replaces the fluent atoms; the static
  atoms of the task stay, and a list may add some, such as those of added objects.
- `values` replaces the values of the ground functions it names.
- Without `goal`, the goal is the `:goal` section of the problem that the task was read from. A task that was not read
  from PDDL ([the text format](#the-text-format)) has no such section and needs `goal`; its domain is the one
  `to_pddl()` writes.
- A list of literals as `goal` may also name the derived predicates that the problem of the task declares itself.

PDDL reads names without regard to case, and so do both calls. A name must be a PDDL name (a letter, then letters,
digits, `-` and `_`), so no entry can change the structure of the problem. An unknown name, a wrong number or type of
arguments, a derived predicate or negative literal in `init` and an object given twice raise a `ValueError` that names
the entry, e.g. `mymyr: init[3] '(on a zz)': there is no object 'zz'`; so does an entry that is not an atom
(`mymyr: init[3]: unbalanced parentheses in '(on a b'`), and a value of a wrong Python type raises a `TypeError`. What
only reading the problem shows, an error inside a goal formula or a metric, raises [`mymyr.PddlError`](#errors). Its
message names `goal` or `metric` and quotes the line of the written problem; it has no path or line number.

## Probabilistic effects

mymyr reads PPDDL's `(probabilistic p1 e1 p2 e2 ...)`. An action of such a domain has several **outcomes**: the choices
of its effect are multiplied out when the domain is read, one schema per outcome, all with the action's precondition.

```python
import mymyr

tires_domain = mymyr.Domain.from_string("""(define (domain tires)
  (:requirements :typing :negative-preconditions :probabilistic-effects)
  (:types place)
  (:predicates (at ?p - place) (road ?a ?b - place) (flat))
  (:action drive :parameters (?a ?b - place) :precondition (and (at ?a) (road ?a ?b) (not (flat)))
    :effect (and (not (at ?a)) (at ?b) (probabilistic 2/5 (flat)))))""")
tires = mymyr.Task(tires_domain.instantiate_string("""(define (problem p) (:domain tires) (:objects a b c - place)
  (:init (at a) (road a b) (road b c)) (:goal (at c)))"""))

assert tires.is_probabilistic and tires.schemas == ["drive"]
assert [str(o.probability) for o in tires.outcomes("drive")] == ["2/5", "3/5"]
assert [str(a) for a in tires.applicable_actions(tires.initial_state)] == ["(drive a b)"]

det = tires.determinized()
assert det.schemas == ["drive", "drive@1"]
assert det.determinization.action.tolist() == [0, 0]
assert mymyr.search.brfs(det).solved
```

- Probabilities are exact fractions; `0.9`, `9/10` and `1e-1` are read alike. Their sum is at most 1, and the missing
  mass is the probability that the choice has no effect. Outcomes with the same effects are one outcome, one of
  probability 0 is none.
- Choices may be nested, an effect may hold several of them (they are independent) and they may stand inside `when`;
  `when` and `forall` may stand inside a choice. The outcomes are in the order of the text. "Nothing" from a missing
  mass comes last, unless an outcome of the choice already changes nothing: then the mass is added to that one.
- As everywhere in mymyr, an atom that an outcome both adds and deletes stays (PPDDL leaves such an effect undefined).
- `task.schemas`, `applicable_actions`, `iter_applicable_actions` and `bindings` are about the actions.
  `task.outcomes(a)` gives the outcomes of one: index, probability (a `fractions.Fraction`) and the schema of
  `task.determinized()` that it is. The r-th applicable binding of an action is the r-th of each of its outcomes.
  A disjunctive precondition splits an action into several schemas of one name, each with its outcomes:
  `task.outcomes(name)` gives those of the first, `task.outcomes(index)` those of any of them. `task.formalism.schemas`
  lists outcomes, not actions: the first `len(task.schemas)` of them carry the actions' first outcomes.
- `task.determinized()` is the all-outcomes determinization: an ordinary task in which every outcome is an action of its
  own (outcome 0 under the action's name, outcome j under `name@j`), with the same atoms. `determinization` says, for
  each of its schemas, which action and which probability it stands for. `Task.translate` maps states between the two.
- The [environments of `mymyr.rl`](rl.md#probabilistic-tasks) step a probabilistic task: a policy chooses
  the action and each step draws its outcome.
- Everything that plans or enumerates refuses a probabilistic task with a `ValueError`: successors and `apply`, the
  searches, heuristics, landmarks, state spaces, `validate_plan` and the plan text, expansions of `mymyr.rl`, and the
  searches and state spaces on a GPU. They take `determinized()`. What they find there is **optimistic**: a plan, a
  cost, a heuristic value or a distance assumes that one may choose the outcome. Exact expected values are the
  exception: [`rl.outcomes`](rl.md#expected-values-over-outcomes) and
  [`datasets.action_values`](datasets.md#values-over-outcomes) take the determinization and weigh its outcomes.
- The text format, pickling and `write_pddl` keep the outcomes; `write_pddl` writes the determinization with `--o` for
  the `@` of the names.

Applicability does not depend on the outcome: a `total-cost` amount without a value in one outcome makes the action
inapplicable as a whole. Where that can only be told when the action is applied (an amount reads a fluent or stands
under a conditional effect), the outcomes must have the same `total-cost` effects, else the task is refused: a fluent
amount outside a choice together with a choice that changes `total-cost` is refused for this reason.

Refused: a choice inside `forall` (it has exponentially many outcomes), more than 256 outcomes of one action, a numeric
effect inside a choice other than an amount of `total-cost` that depends on no fluent, and a probabilistic initial state
(the `starts=` of the environments draw problems). `oneof` has no probabilities and is refused.

PPDDL's rewards (`(increase (reward) r)`, `(:goal-reward r)`, `(:metric maximize (reward))`, the requirements
`:rewards` and `:mdp`) are refused, because mymyr's environments set their own rewards. `rewards="ignore"` on
`Task.from_pddl`, `Domain.from_file` and `Domain.from_string` drops them.

A domain with probabilistic effects (a `probabilistic` in an effect, or `:probabilistic-effects` among its
requirements), and the problems read for it, are read as they are published:

```python
import mymyr

published = mymyr.Domain.from_string("""(define (domain tires)
  (:requirements :probabilistic-effects)
  (:predicates (at ?p - place) (road ?a ?b - place) (flat))
  (:types place)
  (:action fix :precondition (flat) :effect (not (flat)))
  (:action drive :parameters (?a ?b - place) :precondition (and (at ?a) (road ?a ?b) (not (flat)))
    :effect (and (not (at ?a)) (at ?b) (probabilistic 2/5 (flat)))))""")
written = mymyr.Task(published.instantiate_string("""(define (problem p) (:domain tires) (:objects a b - place)
  (:init (at a) (road a b)) (:goal (at b)))"""))
assert written.schemas == ["fix", "drive"] and written.is_probabilistic
assert "negative-preconditions" in [r.lstrip(":") for r in written.formalism.requirements]
```

Before loki reads such a file, mymyr

- declares the requirements that the file uses and does not declare: `:typing`, `:negative-preconditions`,
  `:equality`, `:disjunctive-preconditions`, `:existential-preconditions`, `:universal-preconditions`,
  `:conditional-effects`, `:derived-predicates`, `:action-costs` (for `total-cost`) and `:numeric-fluents`. The
  task lists them, and is in everything the task of the file with them declared. In a problem, `:equality` is the
  domain's to declare;
- gives an action without `:parameters` an empty list;
- reads the sections of the domain in the order `:requirements`, `:types`, `:constants`, `:predicates`, `:functions`,
  then the actions, wherever they stand, unless a section occurs twice;
- declares `(total-cost) - number` if the actions increase, decrease or assign `(total-cost)` and neither a
  `:functions` section nor a predicate declares that name;
- closes the domain's `(define ...)` if its last parenthesis is missing, the last section is an action with an
  `:effect`, and every section in it is closed (a problem, and a domain that ends in a `:derived`, stay syntax errors).

Errors keep the file, the line and the action of the file as written. Everything else is read as strictly as the PDDL of
any other domain, and raises a `PddlError`: a type, object, predicate or function that is not declared (other than
`total-cost`), a syntax error, an unsupported requirement, and the [refused constructs](#probabilistic-effects) above.
A domain without probabilistic effects is read as strictly as ever. A file of such a domain may also hold its problem
behind the domain, as the files of the planning competitions do: `Task.from_pddl(path, path)` and
`Domain.instantiate_string(text)` read the problem that follows the domain. Of any other domain, a text that starts
with a domain is refused as a problem.

## The text format

`task.to_text()` writes the normalized task as plain text and `Task.from_text(path)` reads it back. The text names the
predicates, functions, action schemas and the constants of the domain; the other objects become `o<i>` (`i` their
index) and the parameters `x<i>`. An action with parameters that are not its own, ones that a disjunction of its
precondition added or that normalization collapsed, writes behind its arity how many of the parameters are its own
(`go 2 1`: the second was added by a disjunct); an effect may not use the added ones.
The constants are a section of their own, `K <k> <name>...`: the first `k` objects of
the task. A text without that section does not say which objects are constants: `task.formalism.constants_recorded` is
then `False`, `Object.is_constant` is `False` for every object, and what tells constants apart (`constant_labels=True`
of the [encodings](encoding.md)) refuses the task. `NormalizedTask.to_text(constants=False)` leaves the section out.

## Errors

PDDL that mymyr cannot read raises `mymyr.PddlError`, a `ValueError`. Its message is one line that names the file, the
line, the action the error is in, and what is wrong: a syntax error, an undefined predicate, type, object or function,
a wrong number of arguments, a requirement used but not declared, or a construct mymyr does not support. Unsupported
constructs are durative actions, processes and events, preferences, trajectory constraints (`:constraints`), object
fluents, timed initial literals, non-deterministic (`oneof`) effects,
[PPDDL's rewards](#probabilistic-effects) and unknown requirement flags.
The parts are also attributes: `message`, `path` (None for PDDL given as a string), `line` and `action` (None when
unknown). A file that cannot be opened raises `FileNotFoundError` (an `OSError`).

```python
import mymyr

durative = """(define (domain d)
  (:requirements :strips :durative-actions)
  (:predicates (ready))
  (:durative-action go
    :parameters ()
    :duration (= ?duration 1)
    :condition (at start (ready))
    :effect (at end (not (ready)))))
"""
try:
    mymyr.Domain.from_string(durative)
except mymyr.PddlError as e:
    print(e)  # line 4: durative actions are not supported (:durative-action go)
    assert e.line == 4 and "durative actions" in e.message

blocks = mymyr.Domain.from_file("tests/data/pddl/blocks/domain.pddl")
try:
    blocks.instantiate_string("""(define (problem p) (:domain blocks)
  (:objects a b)
  (:init (clear a) (ontable a) (handempty))
  (:goal (on a c)))""")
except mymyr.PddlError as e:
    print(e)  # line 4: undefined object 'c'
    assert e.line == 4 and e.message == "undefined object 'c'"
```

`Domain.formalism` gives the normalized domain alone (types, constants, predicates, functions, schemas and axioms),
without instantiating a problem.

## State encodings

A state is stored as a row of 64-bit words: `task.words` atom words, one bit per fluent atom slot, and for numeric
tasks `task.numeric_words` words of numeric values after them. `task.encode(states)` returns these rows and
`task.decode(rows)` turns them back into states; `mymyr.rl` and `mymyr.datasets` exchange states in the same layout.
The rows of a table or suite hold the table's numeric words, so `rl.decode(table, rows, task_ids)` decodes them.
Derived atoms have slots too, but rows do not store them: they follow from the fluent atoms.

`Task.from_pddl`, `Task.from_text`, `Task(normalized)` and `rl.TaskTable.from_pddl` take the same keyword options,
and `task.options` returns them:

| Option | Values | Effect |
| --- | --- | --- |
| `atoms` | `'auto'` (default), `'reachable'`, `'dense'`, `'lazy'` | how atoms get their slots (below) |
| `reachability_budget` | steps, default `2**25`; `None` is unbounded | work bound of the analysis behind `'auto'` and `'reachable'` |
| `numeric_storage` | `'auto'` (default), `'i32'`, `'f64'` | the type of a numeric slot; `'auto'` is `'i32'` when every value of the task stays integral and no quantum is set, else `'f64'` |
| `numeric_quantum` | `0` (default) or `q > 0` | stored values snap to multiples of `q` |
| `numeric_tolerant` | `False` (default) | tolerant numeric semantics: values below 1e6 snap to a 1e-9 grid, comparisons use a 1e-9 tolerance |
| `matching` | `'auto'` (default), `'fixed'`, `'fc'` | how actions and axioms find their bindings: `'fixed'` binds parameters in a fixed order and checks each partial binding against the state, `'fc'` binds the most constrained parameter first and prunes the others' candidates as it goes (forward checking), `'auto'` uses forward checking for conditions with more than `fc_free_params` free parameters. It changes speed, not the applicable actions |
| `fc_free_params` | int, default `4` | the threshold of `matching='auto'` |

**Atom slots.** The *typed-dense* space of a task has one atom per predicate and object tuple whose objects can occur
at those positions: objects of the types that the effects and axioms adding the predicate allow there, plus constants
and the objects of initial atoms. The *relaxed-reachable* atoms are those that a delete relaxation of the task reaches from
the initial state, where actions keep every atom they add and ignore negative and numeric conditions. Every reachable
state holds only relaxed-reachable atoms.

- `'reachable'` gives one slot to each relaxed-reachable atom, in canonical order (by predicate, then by object
  tuple). It raises `ValueError` when the analysis needs more than `reachability_budget` steps.
- `'dense'` gives every atom of the typed-dense space a slot, at its canonical id. It needs no analysis.
- `'auto'` runs the analysis and keeps the dense layout when it is no wider in words, else the reachable one. When the
  analysis passes its budget, `'auto'` uses dense slots.
- `'lazy'` assigns a slot to an atom the first time a state or search meets it.

Under `'reachable'` and `'dense'` the slots of one predicate form a single range, ascending in the lexicographic
order of the atoms' object indices, and the ranges follow the predicate indices. Fluent and derived atoms number
their slots separately. `task.atom_metadata()` gives the ranges: predicate `p`'s fluent slots are
`pred_slot_offsets[p]` to `pred_slot_offsets[p + 1] - 1`, and its derived slots are given by
`derived_pred_slot_offsets` in the same way. Lazy slots have no such order.

Pick the mode that matches how you use the states:

- Keep `'auto'` for learning, datasets and anything else that stores or exchanges rows.
- Use `'lazy'` for searches on large tasks. Its states hold only the atoms the search met, which on large tasks can
  be a few dozen words instead of thousands. Flat and Simple encoders accept these States through a frozen twin.

The budget counts the analysis' join steps, not seconds, so whether it suffices depends only on the task. The default
takes a few seconds and about a gigabyte of memory at most. `task.info` reports the mode, the typed-dense and
reachable atom counts (`dense_fluent`, `reachable_fluent`, and their derived counterparts), `reachability_steps` and
`reachability_complete`. `task.num_atoms` is the number of fluent slots, `task.words` is `ceil(num_atoms / 64)`, and
`task.atom_mode` names the mode in use. For example, in gripper with 100 balls, 404 of the 10 816 typed-dense atoms are
reachable, so `'auto'` stores a state in 7 words instead of 170.

**Determinism.** Except under `'lazy'`, the encoding is a function of the task and its options. The same PDDL and
options give the same slots, words and rows in every run, thread count and process, and after pickling.
`task.encoding_fingerprint` hashes the encoding: the predicate name, arity and ordered object names of every fluent and derived slot, plus numeric function
and argument names and their storage. Two tasks with equal fingerprints read and write rows alike. A task pickle carries the fingerprint, and
loading it raises `ValueError` if the rebuilt task encodes states differently.

**Lazy slots.** Under `'lazy'`, the numbering depends on the order in which searches meet atoms, including their
threads and earlier searches on the same task object. `task.words` grows as slots are assigned, up to
`task.max_words`. A row from such a task means nothing outside the task object, so the library refuses raw rows for
it:

- `decode`, `task.state(words)` and `rl.expand` raise `ValueError`;
- `rl.TaskTable` refuses the task;
- `StateSpace.arrays()` leaves out `state_words`.

States, searches, datasets and pickles still work. A task pickle carries the slots assigned so far, and the loaded task
numbers its atoms as the pickled one did.

`task.frozen(atoms='auto')` returns a cached task over the same parse and options with fixed slots. It accepts
`'auto'`, `'reachable'` or `'dense'`; `'auto'` uses the source's `reachability_budget`. Calling it on a task already
constructed with that mode returns the task itself. The cache is thread-safe, and a frozen twin pickles as its source
plus the selected mode. `FlatRelationEncoder(task)` and `SimpleEncoder(task)` create the auto twin when the source
is lazy and accept its States, including while another thread searches that source. Other row APIs require fixed rows.

**Moving states between parses.** A state belongs to the task that created it. To move values between independently
parsed domains and problems, match their atom and numeric function names:

```python
import mymyr

domain = """(define (domain move) (:requirements :strips)
  (:predicates {})
  (:action go :parameters (?x ?y)
    :precondition (and (at ?x) (free ?y))
    :effect (and (at ?y) (free ?x) (not (at ?x)) (not (free ?y)))))"""
problem = "(define (problem p) (:domain move) (:objects {}) (:init (at a) (free b) (free c)) (:goal (at c)))"
source = mymyr.Task(mymyr.Domain.from_string(domain.format("(at ?x) (free ?x)"))
                    .instantiate_string(problem.format("a b c")))
# The same problem with predicates and objects declared in another order: other slots, the same names.
target = mymyr.Task(mymyr.Domain.from_string(domain.format("(free ?x) (at ?x)"))
                    .instantiate_string(problem.format("c b a")))
states = [source.initial_state]
states += [source.apply(states[0], action) for action in source.applicable_actions(states[0])]

translated = source.translate(states, target)
rows = source.translate(source.encode(states), target)
mapping = mymyr.SlotMap(source, target)
translated, lossless = mapping.translate(states, missing='drop')
assert lossless.all()
assert [{str(a) for a in s.atoms()} for s in translated] == [{str(a) for a in s.atoms()} for s in states]
```

A State returns a State owned by `target`; a list returns a list. NumPy, torch and JAX row arrays return rows in the
same framework and on the same device, with the target width and numeric storage. `missing='raise'` is the default:
a true atom or numeric value without a representation raises `ValueError` with its name and row. `'drop'` returns
`(translated, lossless)`, with a bool `[N]` mask. Numeric conversion must preserve the value; dropped numeric values
leave the target's initial value. Additional target numeric slots also retain their initial values. Missing source
predicate signatures, object names and numeric slots can be inspected in `mapping.unmatched` when the map is built.
Predicates match by name and arity; arguments match by ordered object names. Translation preserves values, without
checking that a row is reachable or that the two tasks have equivalent actions.

A source fluent that is static in the target is accepted when the target holds that fact. A source static fact that
is fluent in the target is added to every row. Derived atoms are evaluated by the target. Host translation supports
lazy sources and targets: maps extend as source slots appear, and a lazy target assigns slots only to the atoms that
translated rows hold (and to static source facts that are fluent in the target), under the task's normal thread
safety rules. A row with a bit outside the source's slots raises before any missing value is reported, under both
`missing` modes. Raw lazy rows refer to the source task's current numbering. `pool=rl.ThreadPool(...)` splits
host batches across workers; the native loop releases the GIL. A reusable map avoids rebuilding name lookups.

CUDA translation requires fixed target slots. It runs on `stream=` (or the task's context stream) and normally checks
for errors after waiting. Passing a CUDA int32 `status` array of shape `[3]` leaves the check to the caller and permits
graph capture. Its entries are the flags of all rows, then the row and source slot of the first error, the one that
host translation with `missing='raise'` reports; success is `[0, -1, -1]`. Flags are 1 for a missing value, 2 for invalid source slots or
task ids, and 4 for unrepresentable numeric values. With flag 2 the error is the first row with an invalid task id
(slot -1) or, when every task id is valid, the first row with an invalid source slot (the slot). Otherwise it is the first row with a missing or unrepresentable value: numeric slots
follow the instance's fluent slots, followed by unrepresentable static facts. Warm the map on the same context before capture,
pass both `status=` and `stream=`, and keep inputs, outputs, status and tasks alive through every replay. Each replay
resets status. Outputs are stream-ordered graph allocations: a native wrapper that retains them between replays must
instantiate with `cudaGraphInstantiateFlagAutoFreeOnLaunch` ([CUDA graph memory](https://docs.nvidia.com/cuda/cuda-driver-api/cuda_driver_api/group__CUDA__GRAPH.html));
`torch.cuda.CUDAGraph` supplies this flag. `missing='drop'` still supplies the per-row mask; with explicit status, callers must check invalid-row
flags themselves. Host rows with equal encoding fingerprints and widths are returned directly.

`source_table.translate(rows, task_ids, target_table)` maps instance i into instance i of an equally sized table.
`mymyr.SlotMap(source_table, target_table).translate(rows, task_ids=...)` reuses those per-instance maps. Rows use each
table's padded width and put numeric values after that table's atom words.

**Numeric storage.** `'auto'` stores values as `'i32'` (two per word) when the task is statically integral and no
quantum is set. A task is statically integral when its initial values, constants and static values in fluent effects
are integers and its effects neither divide nor scale down. Otherwise values are stored as `'f64'`, one double per
word. Values are computed in double precision either way. An `'i32'` task raises `OverflowError` when a value leaves
the int32 range. `task.numeric_storage`, `task.numeric_slots` and `task.numeric_names` describe the slots.
`numeric_quantum` and `numeric_tolerant` change the state space, so neither is ever applied implicitly.

**Tables.** All instances of an `rl.TaskTable` share one numeric storage. `TaskTable.from_pddl` stores every instance
as `'f64'` when any of them needs it under `'auto'`. Building a table from tasks with different storages raises
`ValueError`, and `rl.TaskTable` refuses lazy tasks. Each instance keeps its own `words`: `table.words` is the widest
instance, and `table.instance_words` lists the widths. A batch's rows are as wide as their widest instance, or as wide
as requested (`words=`). Words past a row's own instance width are zero padding: the CPU paths never read them, and
the CUDA paths reject a row whose padding is not zero. Expansion, environment steps, goal tests and decoding cost
each row its own width. `rl.numeric_values(table, states, task_ids)` decodes the numeric words of mixed rows to
float64 (float32 in JAX without `jax_enable_x64`), on the device of the rows. The CUDA expansion and environments take
tasks of up to 2048 objects; wider instances run on the host ([CUDA](cuda.md)).

**Encoding goal.** The planner works on the normalized goal, in which `forall`, `or` and `imply` have become helper
predicates (`@problem-<k>`). `task.encoding_goal` is the goal as written, expanded into signed ground literals, for
encodings of the goal. A tuple of `GroundLiteral`, positive literals first, then by predicate and objects, without
duplicates:

- conjunctions are flattened;
- `forall (?v - t) φ` is expanded over the objects of type `t` (constants included, in object order; a variable of
  type `(either a b)` ranges over the objects of either type);
- `imply ψ φ` is expanded to `φ` when `ψ` is decided by static atoms and equality alone and holds, and contributes
  nothing when `ψ` fails;
- a literal over a static predicate (equality included) is kept, whether it holds in the initial atoms or not; when it
  fails, `task.encoding_goal_unsatisfiable` is true, because no state is a goal;
- negation is pushed inward: `not or` is a conjunction of negations, `not exists` a `forall` of the negation,
  `not imply ψ φ` with a static `ψ` that holds is `not φ`, and `not not φ` is `φ`;
- a disjunction is decided by static atoms and equality where they can: `or`, `not and` (the disjunction of the
  negated parts), `exists` and `not forall` (a disjunct per binding of the variables) and `imply ψ φ` whose `ψ` they
  do not decide (`not ψ` or `φ`). When a disjunct holds, the disjunction contributes nothing; when all disjuncts but
  one fail, that one is expanded like any conjunct (its static literals kept); when all fail, the last one is
  expanded, and its failing static literals make the goal unsatisfiable. So
  `(forall (?x - t) (or (not (s ?x)) (p ?x)))` with a static `s` is expanded like
  `(forall (?x - t) (imply (s ?x) (p ?x)))`, and `(exists (?x - t) (and (s ?x) (p ?x)))` with a single object `o`
  that has `s` is `(s o)` and `(p o)`.

A conjunct that cannot be expanded (a disjunction with two or more disjuncts that static atoms and equality do not
decide, a numeric constraint) is left out, and `task.encoding_goal_complete` is false. For a task whose goal is a
conjunction of literals, the encoding goal is the goal itself and `encoding_goal_complete` is true. The planner's
goal, `task.goal_condition` and the search are unaffected. `Task.from_text` has no goal as written: the encoding goal
is the planner's goal without the literals of helpers, complete if there were none, unless the text carries it
(`NormalizedTask.to_text(encoding_goal=True)`). The bindings of the quantifiers of a goal are counted up front (the
product of the sizes of their domains): a conjunct whose quantifiers would take the goal past 2^24 bindings in total
is left out whole, and the goal is incomplete. A task built without a front end (a `TaskData` with no recorded
encoding goal) gets the text derivation described above when the `Task` is created.

The text derivation recognizes the helpers by their kind (`P` and `C` in the text, `Predicate.helper`), never by
name: a declared predicate stays in the encoding goal whatever it is called.

## Binding generators

`task.precondition(schema)` returns a `ConjunctiveCondition`; `task.goal_condition` is a `GroundCondition`.
`task.bindings(target, state)` lazily enumerates parameter bindings whose conditions hold in that state. `target` can
be a schema name/index or a `ConjunctiveCondition`. `partial=` accepts a mapping from parameter index/name to object,
or a sequence with `None` for unbound parameters; `limit=` caps the number of yielded bindings.
Bindings come in lexicographic order by object index over the free variables in the order
`condition.binding_order(task, partial=None)` lists them. That order depends only on the task, the condition and which
variables `partial` fixes, not on the state.
`task.ground_conjunctions` yields the binding and its ground static, fluent and derived literals.

See [Formula values](formulas.md) for creating atoms, literals and conditions, checking them against states, and using
ground conditions as search goals.

```python
condition = task.precondition("inc")
variable = condition.variables[0]
bindings = task.bindings(condition, state, partial={variable: "a"}, limit=4)
print([tuple(obj.name for obj in binding) for binding in bindings])

for binding, static, fluent, derived in task.ground_conjunctions(condition, state, limit=1):
    print(binding, static, fluent, derived)
```

Use `task.local()` to make a per-thread handle for repeated calls in a hot loop. The handle shares the immutable task
and keeps its own workspace. The task's values and formalism views can be pickled with their owner.
