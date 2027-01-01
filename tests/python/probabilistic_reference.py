"""An evaluation of PPDDL's probabilistic effects that shares nothing with mymyr: its own reader of the test domains
(tests/data/probabilistic), states as sets of atoms, probabilities as fractions. States hold the fluent atoms."""

import itertools
import re
from fractions import Fraction


def read(path):
    """The s-expressions of a file as nested lists."""
    tokens = re.findall(r"\(|\)|[^\s()]+", re.sub(r";[^\n]*", "", path.read_text()).lower())
    stack = [[]]
    for t in tokens:
        if t == "(":
            stack.append([])
        elif t == ")":
            done = stack.pop()
            stack[-1].append(done)
        else:
            stack[-1].append(t)
    return stack[0][0]


def typed(items):
    """["?a", "?b", "-", "t", "c"] -> [("?a", "t"), ("?b", "t"), ("c", "object")]"""
    out, names, it = [], [], iter(items)
    for x in it:
        if x == "-":
            kind = next(it)
            out += [(n, kind) for n in names]
            names = []
        else:
            names.append(x)
    return out + [(n, "object") for n in names]


def sections(define, key):
    return [s[1:] for s in define[1:] if s[0] == key]


def options(items):
    return dict(zip(items[::2], items[1::2]))


class Reference:
    def __init__(self, domain, problem):
        d, p = read(domain), read(problem)
        self.objects = [o for s in sections(d, ":constants") + sections(p, ":objects") for o in typed(s)]
        self.actions = []  # (name, parameters, precondition, effect)
        for name, *rest in sections(d, ":action"):
            o = options(rest)
            self.actions.append((name, typed(o[":parameters"]), o.get(":precondition", ["and"]), o[":effect"]))
        self.rules = [(head[0], typed(head[1:]), body) for head, body in sections(d, ":derived")]
        fluent = set()
        for *_, effect in self.actions:
            self._effect_predicates(effect, fluent)
        init = [a for s in sections(p, ":init") for a in s]
        self.values = {tuple(a[1]): Fraction(a[2]) for a in init if a[0] == "=" and isinstance(a[1], list)}
        atoms = {tuple(a) for a in init if a[0] != "="}
        self.static = frozenset(a for a in atoms if a[0] not in fluent)
        self.initial = frozenset(atoms - self.static)
        self.goal = sections(p, ":goal")[0][0]

    def _effect_predicates(self, e, out):
        head = e[0] if e else "and"
        if head == "and":
            for part in e[1:]:
                self._effect_predicates(part, out)
        elif head == "not":
            out.add(e[1][0])
        elif head in ("when", "forall"):
            self._effect_predicates(e[2], out)
        elif head == "probabilistic":
            for part in e[2::2]:
                self._effect_predicates(part, out)
        elif head != "increase":
            out.add(head)

    def bindings(self, params, env):
        choices = [[o for o, kind in self.objects if t in ("object", kind)] for _, t in params]
        for objects in itertools.product(*choices):
            yield env | dict(zip((v for v, _ in params), objects))

    def closure(self, state):
        """The atoms that hold: the state's, the static ones and the derived ones (the rules recurse positively)."""
        atoms = set(state | self.static)
        changed = True
        while changed:
            changed = False
            for name, params, body in self.rules:
                for env in self.bindings(params, {}):
                    head = (name, *(env[v] for v, _ in params))
                    if head not in atoms and self.holds(body, atoms, env):
                        atoms.add(head)
                        changed = True
        return atoms

    def holds(self, f, atoms, env):
        head = f[0] if f else "and"
        if head == "and":
            return all(self.holds(g, atoms, env) for g in f[1:])
        if head == "or":
            return any(self.holds(g, atoms, env) for g in f[1:])
        if head == "not":
            return not self.holds(f[1], atoms, env)
        if head in ("exists", "forall"):
            some = (self.holds(f[2], atoms, e) for e in self.bindings(typed(f[1]), env))
            return any(some) if head == "exists" else all(some)
        args = tuple(env.get(x, x) for x in f[1:])
        if head == "=":
            return args[0] == args[1]
        return (head, *args) in atoms

    def applicable(self, state):
        """(name, objects) of the applicable actions, in the order of the actions and then of the objects."""
        atoms = self.closure(state)
        return [(name, tuple(env[v] for v, _ in params))
                for name, params, pre, _ in self.actions
                for env in self.bindings(params, {}) if self.holds(pre, atoms, env)]

    def _outcomes(self, e, atoms, env):
        """[(probability, adds, deletes, cost)] of an effect in a state."""
        head = e[0] if e else "and"
        nothing = [(Fraction(1), frozenset(), frozenset(), 0)]
        if head == "and":
            out = nothing
            for part in e[1:]:
                out = [(p * q, a | b, d | c, x + y)
                       for p, a, d, x in out for q, b, c, y in self._outcomes(part, atoms, env)]
            return out
        if head == "probabilistic":
            out, rest = [], Fraction(1)
            for number, part in zip(e[1::2], e[2::2]):
                p = Fraction(number)
                rest -= p
                out += [(p * q, a, d, x) for q, a, d, x in self._outcomes(part, atoms, env)]
            return out + [(rest, frozenset(), frozenset(), 0)]
        if head == "when":
            return self._outcomes(e[2], atoms, env) if self.holds(e[1], atoms, env) else nothing
        if head == "forall":
            return self._outcomes(["and", *([["forall-one", b, e[2]] for b in self.bindings(typed(e[1]), env)])],
                                  atoms, env)
        if head == "forall-one":
            return self._outcomes(e[2], atoms, e[1])
        if head == "increase":
            amount = e[2]
            if isinstance(amount, list):
                value = self.values[(amount[0], *(env.get(x, x) for x in amount[1:]))]
            else:
                value = Fraction(amount)
            return [(Fraction(1), frozenset(), frozenset(), value)]
        if head == "not":
            atom = (e[1][0], *(env.get(x, x) for x in e[1][1:]))
            return [(Fraction(1), frozenset(), frozenset([atom]), 0)]
        atom = (head, *(env.get(x, x) for x in e[1:]))
        return [(Fraction(1), frozenset([atom]), frozenset(), 0)]

    def successors(self, state, name, objects):
        """{(next state, cost): probability} of an applicable action. An atom that is added and deleted stays."""
        _, params, _, effect = next(a for a in self.actions if a[0] == name)
        env = dict(zip((v for v, _ in params), objects))
        out = {}
        for p, adds, deletes, cost in self._outcomes(effect, self.closure(state), env):
            if p:
                key = (frozenset((state - deletes) | adds), cost)
                out[key] = out.get(key, 0) + p
        return out

    def is_goal(self, state):
        return self.holds(self.goal, self.closure(state), {})

    def transitions(self):
        """{state: {(name, objects): {next state: probability}}} of every state reachable by some outcomes."""
        out, queue = {}, [self.initial]
        while queue:
            state = queue.pop()
            if state in out:
                continue
            out[state] = {}
            for label in self.applicable(state):
                after = out[state][label] = {}
                for (successor, _), p in self.successors(state, *label).items():
                    after[successor] = after.get(successor, 0) + p
                queue.extend(after)
        return out

    def optimal_values(self, discount, tolerance=1e-13):
        """({state: value}, {state: {(name, objects): value}}) by value iteration: a transition into a goal state is
        worth 1, another one `discount` times the value of the state it reaches."""
        transitions = self.transitions()
        goal = {state: self.is_goal(state) for state in transitions}
        value = {state: float(goal[state]) for state in transitions}
        numbers = {state: {label: [(float(p), after) for after, p in found.items()]
                           for label, found in actions.items()} for state, actions in transitions.items()}
        while True:
            reached = {state: 1.0 if goal[state] else discount * value[state] for state in transitions}
            q = {state: {label: sum(p * reached[after] for p, after in found) for label, found in actions.items()}
                 for state, actions in numbers.items()}
            change = 0.0
            for state, actions in q.items():
                if not goal[state]:
                    best = max(actions.values(), default=0.0)
                    change = max(change, abs(best - value[state]))
                    value[state] = best
            if change <= tolerance:
                return value, q
