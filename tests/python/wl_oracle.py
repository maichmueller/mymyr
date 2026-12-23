"""The colours of mymyr.encoding.wl written from their definition, the reference of its tests.

``graphs`` reads a host batch as the graphs it stands for: entities with their labels, and tuples with their relation,
their value and their entities. ``exact_refine`` and ``exact_stable`` refine them without hashes: a dictionary numbers
what a colour is made of, so two things have one number iff refinement does not tell them apart. ``hashed_refine`` and
``hashed_stable`` evaluate the documented formulas in NumPy, one graph at a time. All four take every level (1, 2, 3),
variant and kind of neighbours and return rows over the graphs, entities and tuples of the batch, with 0 for no colour.
``exact_steps`` and ``hashed_steps`` give the stable colours of the first of ``STEPS`` at once.
"""

import itertools
from typing import NamedTuple

import numpy as np

U = np.uint64
MASK = (1 << 64) - 1
GOLDEN = 0x9E3779B97F4A7C15
CARRY = U(0xD6E8FEB86659FD93)

# the levels and variants in the order in which each refines the one before
STEPS = ((1, "folklore"), (2, "oblivious"), (2, "folklore"), (3, "oblivious"), (3, "folklore"))


def step_name(k, variant="folklore"):
    return f"{k} oblivious" if k > 1 and variant == "oblivious" else str(k)


def steps_to(k, variant="folklore"):
    """The steps up to the variant of a level."""
    return STEPS[: 2 * k - 1 - (k > 1 and variant == "oblivious")]


class Colored(NamedTuple):
    """The stable colours of a graph at a step: numbers or hashes."""

    graph: object
    nodes: object  # of the k-tuples of entities; None for a graph that a step before has settled
    entity: list
    tuple: list
    round: int  # the first round of the step with its final classes
    settled: bool  # whether all entities differ


# ------------------------------------------------------------------------------------------------ graphs


class Graph(NamedTuple):
    labels: list  # per entity: ("constant", name) or ("role", name, ((value array, bits), ...))
    tuples: list  # (relation, bits of the value or None, entities)
    entities: np.ndarray  # the entities of the batch that they are
    rows: np.ndarray  # the tuples of the batch that they are


class Graphs(NamedTuple):
    graphs: list
    num_entities: int
    num_tuples: int


def bits(values):
    """What values count by: an integer as int64, a number as float64 with one zero and one NaN."""
    values = np.asarray(values)
    if values.dtype.kind in "iu":
        return values.astype(np.int64).view(U)
    values = values.astype(np.float64) + 0.0
    values[np.isnan(values)] = np.nan
    return values.view(U)


def goal_relations(schema):
    lanes = ("goal", "goal_satisfaction", "goal_derivation")
    return {n for n, lane in zip(schema.relation_names, schema.relation_lanes, strict=True) if lane in lanes}


def graphs(batch, ignore=()):
    """The graphs of a batch that repeats its statics. ``ignore`` holds relations, lanes, "goals" (for a schema without
    subgoals) and value arrays."""
    b, schema = batch.as_dict("numpy"), batch.schema
    assert schema.options["statics"] == "repeat"
    count, relations = batch.num_graphs, batch.num_relations
    names, lanes = list(schema.relation_names), list(schema.relation_lanes)
    ignored = {n for n, lane in zip(names, lanes, strict=True) if n in ignore or lane in ignore}
    if "goals" in ignore:
        ignored |= goal_relations(schema)
    arities = np.asarray(schema.relation_arities, np.int64)
    segment = np.arange(count * relations)
    relation, graph = segment % max(relations, 1), segment // max(relations, 1)
    if schema.options["layout"] == "relation":
        relation, graph = segment // max(count, 1), segment % max(count, 1)
    sizes = np.diff(np.asarray(b["relation_offsets"], np.int64)[: count * relations + 1])
    relation, graph = np.repeat(relation, sizes), np.repeat(graph, sizes)
    first = np.concatenate([[0], np.cumsum(arities[relation])])
    args = np.asarray(b["relation_args"], np.int64)
    value = [None] * len(relation)
    if "numeric_values" in b and "numeric_values" not in ignore:
        numeric = np.flatnonzero(np.asarray([lane == "numeric" for lane in lanes], bool)[relation])
        for t, x in zip(numeric.tolist(), bits(np.asarray(b["numeric_values"])[: len(numeric)]).tolist(), strict=True):
            value[t] = x

    offsets = np.asarray(b["entity_offsets"], np.int64)[: count + 1]
    total = int(offsets[-1])
    owner = np.repeat(np.arange(count), np.diff(offsets))
    local = np.arange(total) - offsets[owner]
    is_object = local < np.asarray(b["num_objects"], np.int64)[:count][owner]
    roles = list(schema.entity_role_names)
    role = np.where(is_object, 0, roles.index("auxiliary"))  # the implicit entity arrays
    if "entity_role" in b:
        role = np.asarray(b["entity_role"], np.int64)[:total]
    # a collection has the arrays <name>_offsets, <name>_entity and one more per field
    fields = [[] for _ in range(total)]
    collections = [name for name in roles if f"{name}_entity" in b]
    for name in collections:
        entity = np.asarray(b[f"{name}_entity"], np.int64)[: int(b[f"{name}_offsets"][count])]
        for key in sorted(b):
            field = key.removeprefix(f"{name}_")
            if field == key or field in ("offsets", "entity") or key in ignore:
                continue
            if name == "history" and field != "dt":
                continue
            for e, x in zip(entity.tolist(), bits(np.asarray(b[key])[: len(entity)]).tolist(), strict=True):
                fields[e].append((key, x))
    constants = schema.constants if schema.options["constant_labels"] else []

    # an entity that stands for a tuple is there with one that touches it
    there = np.isin(role, [i for i, name in enumerate(roles) if name in ("object", "state") or
                           (name in collections and not (name == "history" and "history" in ignore))])
    kept = [t for t, r in enumerate(relation.tolist()) if names[r] not in ignored]
    for t in kept:
        there[args[first[t]: first[t + 1]]] = True
    out = []
    of_graph = [[] for _ in range(count)]
    for t in kept:
        of_graph[graph[t]].append(t)
    for g in range(count):
        entities = offsets[g] + np.flatnonzero(there[offsets[g]: offsets[g + 1]])
        number = {e: i for i, e in enumerate(entities.tolist())}
        labels = [("constant", constants[local[e]]) if is_object[e] and local[e] < len(constants) else
                  ("role", roles[role[e]], tuple(fields[e])) for e in entities.tolist()]
        tuples = [(names[relation[t]], value[t], tuple(number[e] for e in args[first[t]: first[t + 1]].tolist()))
                  for t in of_graph[g]]
        out.append(Graph(labels, tuples, entities, np.array(of_graph[g], np.int64)))
    return Graphs(out, len(np.asarray(b["entity_role"])) if "entity_role" in b else total, len(relation))


def _rows(what, count, dtype):
    return (np.zeros((count, len(what.graphs)), dtype), np.zeros((count, what.num_entities), dtype),
            np.zeros((count, what.num_tuples), dtype))


# ------------------------------------------------------------------------------------------------ exact


class Numbers(dict):
    """A number from 1 on for every content."""

    def __call__(self, *content):
        return self.setdefault(content, len(self) + 1)


def equal_entries(u):
    first = {}
    return tuple(first.setdefault(x, len(first)) for x in u)


def _places(tuples, k):
    return [[(q, tuple(a[p] for p in q)) for q in itertools.product(range(len(a)), repeat=k)] for _, _, a in tuples]


def _tuple_colors(tuples, places, color, number, k):
    return [number("tuple", k, relation, value, tuple(color[u] for _, u in at))
            for (relation, value, _), at in zip(tuples, places, strict=True)]


def _exact_step(n, tuples, places, color, number, k, variant, sets):
    """One round. Over sets a k-tuple takes in each message once, and each term of its fold."""
    collect = (lambda x: tuple(sorted(set(x)))) if sets else (lambda x: tuple(sorted(x)))
    heard = {u: [] for u in color}
    for at, x in zip(places, _tuple_colors(tuples, places, color, number, k), strict=True):
        for q, u in at:
            heard[u].append((q, x))

    def fold(u):
        if k == 1:
            return ()
        lines = [[color[u[:j] + (w,) + u[j + 1:]] for w in range(n)] for j in range(k)]
        return tuple(map(collect, lines)) if variant == "oblivious" else collect(zip(*lines, strict=True))

    return {u: number("node", k, color[u], collect(heard[u]), fold(u)) for u in color}


def _exact_graph(tuples, color, number, k):
    return number("graph", k, tuple(sorted(color.values())),
                  tuple(sorted((relation, value or 0, value is None) for relation, value, a in tuples if not a)))


def _exact_labels(labels, k, number):
    return {u: number("label", k, equal_entries(u), tuple(labels[x] for x in u))
            for u in itertools.product(range(len(labels)), repeat=k)}


def exact_refine(what, rounds, k=1, *, variant="folklore", neighbors="multiset"):
    number = Numbers()
    out = _rows(what, rounds + 1, np.int64)
    for g, (labels, tuples, entities, rows) in enumerate(what.graphs):
        color, places = _exact_labels(labels, k, number), _places(tuples, k)
        for i in range(rounds + 1):
            out[0][i, g] = _exact_graph(tuples, color, number, k)
            out[1][i, entities] = [color[(e,) * k] for e in range(len(labels))]
            out[2][i, rows] = _tuple_colors(tuples, places, color, number, k)
            if i < rounds:
                color = _exact_step(len(labels), tuples, places, color, number, k, variant, neighbors == "set")
    return out


def exact_steps_of(graph, steps, number, *, neighbors="multiset"):
    """The ``Colored`` graph at each of the first ``STEPS``."""
    labels, tuples = graph[:2]
    n = len(labels)
    out = []
    for k, variant in steps:
        below = out[-1] if out else None
        if below is not None and below.settled:
            stable = number("settled", k, variant, below.graph)
            out.append(Colored(stable, None, [number("in", stable, x) for x in below.entity],
                               [number("in", stable, x) for x in below.tuple], 0, True))
            continue
        if k == 1:
            color = _exact_labels(labels, 1, number)
        elif variant == "oblivious":
            subsets = list(itertools.combinations(range(k), k - 1))
            color = {u: number("above", k, equal_entries(u),
                               tuple(below.nodes[tuple(u[i] for i in subset)] for subset in subsets))
                     for u in itertools.product(range(n), repeat=k)}
        # else the folklore step goes on with the last colours of the oblivious one
        places, count, i = _places(tuples, k), len(set(color.values())), 0
        while True:
            color = _exact_step(n, tuples, places, color, number, k, variant, neighbors == "set")
            now = len(set(color.values()))
            if now == count:
                break
            count, i = now, i + 1
        stable = number("stable", k, variant, _exact_graph(tuples, color, number, k))
        nodes = {u: number("in", stable, x) for u, x in color.items()}
        entity = [nodes[(e,) * k] for e in range(n)]
        out.append(Colored(stable, nodes, entity, [number("in", stable, x) for x in
                                                   _tuple_colors(tuples, places, color, number, k)],
                           i, len(set(entity)) == n))
    return out


def _stable_rows(what, steps, dtype, of_graph):
    """(graph, entity, tuple, round) of a batch for each of the steps, from the ``Colored`` graphs."""
    out = [(*(x[0] for x in _rows(what, 1, dtype)), np.zeros(len(what.graphs), np.int32)) for _ in steps]
    for g, content in enumerate(what.graphs):
        for (graph, entity, tuples, round), colored in zip(out, of_graph(content), strict=True):
            graph[g], entity[content.entities] = colored.graph, colored.entity
            tuples[content.rows], round[g] = colored.tuple, colored.round
    return out


def exact_steps(what, steps=STEPS, *, neighbors="multiset"):
    number = Numbers()
    return _stable_rows(what, steps, np.int64, lambda graph: exact_steps_of(graph, steps, number, neighbors=neighbors))


def exact_stable(what, k=1, *, variant="folklore", neighbors="multiset"):
    return exact_steps(what, steps_to(k, variant), neighbors=neighbors)[-1]


def isomorphic(a, b):
    """Whether a permutation of the entities turns one graph into the other."""
    if sorted(map(repr, a.labels)) != sorted(map(repr, b.labels)) or len(a.tuples) != len(b.tuples):
        return False
    wanted = sorted(map(repr, b.tuples))
    n = range(len(a.labels))
    return any(all(a.labels[e] == b.labels[p[e]] for e in n) and
               sorted(repr((r, v, tuple(p[x] for x in args))) for r, v, args in a.tuples) == wanted
               for p in itertools.permutations(n))


# ------------------------------------------------------------------------------------------------ hashed


def mix(x):
    x = np.array(x, U, ndmin=1)
    x = (x ^ (x >> U(30))) * U(0xBF58476D1CE4E5B9)
    x = (x ^ (x >> U(27))) * U(0x94D049BB133111EB)
    return x ^ (x >> U(31))


def name(kind, text):
    """The 64-bit FNV-1a hash of the version, the kind and the text (each with its length in front), mixed."""
    data = (1).to_bytes(8, "little")
    for part in (kind, text):
        data += len(part.encode()).to_bytes(8, "little") + part.encode()
    h = 0xCBF29CE484222325
    for byte in data:
        h = (h ^ byte) * 0x100000001B3 & MASK
    return mix(h)[0]


def _sum(x, axis=None):
    return np.sum(x, axis=axis, dtype=U)


def _numbered(x):
    return mix(np.array([GOLDEN * int(i) & MASK for i in np.ravel(x)], U)).reshape(np.shape(x))


class _Level:
    """The formulas of one level over one graph: colours are arrays over the k-tuples of the entities."""

    def __init__(self, k, graph, variant="folklore", neighbors="multiset"):
        self.k, self.n, self.variant, self.sets = k, len(graph.labels), variant, neighbors == "set"
        self.places = []  # per relation and value: the tuples, their salt, and the k-tuples at their places
        self.nullary = U(0)
        groups = {}
        for i, (relation, value, args) in enumerate(graph.tuples):
            groups.setdefault((relation, value, len(args)), []).append((i, args))
        for (relation, value, arity), members in groups.items():
            salt = name("relation", relation) + (mix(U(value) ^ name("value", "numeric_values"))[0]
                                                 if value is not None else U(0))
            at = np.array([i for i, _ in members])
            if arity == 0:
                self.nullary += _sum(np.repeat(mix(mix(salt) + name("graph", "tuple")), len(at)))
            args = np.array([a for _, a in members], np.int64).reshape(len(at), arity)
            places = list(itertools.product(range(arity), repeat=k))
            nodes = np.zeros((len(at), len(places)), np.int64)
            for q in np.array(places, np.int64).reshape(len(places), k).T:
                nodes = nodes * max(self.n, 1) + args[:, q]
            index = [sum(p * 256 ** (k - 1 - j) for j, p in enumerate(q)) for q in places]
            base = {1: None, 2: 1 << 20, 3: 1 << 26}[k]
            read, send = ((1, 257) if k == 1 else (base, 2 * base))
            level = U(0) if k == 1 else name("level", str(k))
            self.places.append((at, salt + level, nodes, _numbered([i + read for i in index]),
                                _numbered([i + send for i in index])))
        self.num_tuples = len(graph.tuples)

    def tuples(self, color):
        out, flat = np.zeros(self.num_tuples, U), color.ravel()
        for at, salt, nodes, read, _ in self.places:
            out[at] = mix(salt + _sum(mix(flat[nodes] ^ read) if nodes.size else np.zeros(nodes.shape, U), 1))
        return out

    def step(self, color):
        heard = np.zeros(self.n ** self.k, U)
        tuples = self.tuples(color)
        nodes = [nodes.ravel() for _, _, nodes, _, _ in self.places]
        sent = [mix(tuples[at][:, None] + send).ravel() for at, _, _, _, send in self.places if send.size]
        nodes = [x for x in nodes if len(x)]
        if nodes:
            nodes, sent = np.concatenate(nodes), np.concatenate(sent)
            if self.sets:
                pairs = sorted(set(zip(nodes.tolist(), sent.tolist(), strict=True)))
                nodes, sent = np.array([p[0] for p in pairs]), np.array([p[1] for p in pairs], U)
            np.add.at(heard, nodes, sent)
        new = mix(color * CARRY + heard.reshape(color.shape)).reshape(color.shape)
        return new if self.k == 1 else mix(new * CARRY + self.fold(color)).reshape(color.shape)

    def _total(self, keys, terms):
        """The sum of the terms along the last axis, over sets of those with one key once."""
        if self.sets and terms.size:
            order = np.argsort(keys, axis=-1, kind="stable")
            keys, terms = np.take_along_axis(keys, order, -1), np.take_along_axis(terms, order, -1)
            terms[..., 1:][keys[..., 1:] == keys[..., :-1]] = 0
        return _sum(terms, -1)

    def fold(self, color):
        k, n = self.k, self.n
        out = np.zeros(color.shape, U)
        if self.variant == "oblivious":
            for j in range(k):
                line = np.moveaxis(color, j, -1)
                total = self._total(line, mix(line + name("graph", "node")).reshape(line.shape))
                out += np.expand_dims(mix(total ^ name("place", f"{k} {j}")).reshape(total.shape), j)
            return out

        def put(x, j):  # x at u[j:=w], over u and then w
            return np.broadcast_to(np.expand_dims(np.moveaxis(x, j, -1), j), (n,) * (k + 1))

        salted = [mix(color ^ name("fold", f"{k} {j}")).reshape(color.shape) for j in range(k)]
        if k == 2:  # (u, w) before (w, v)
            terms = put(salted[0], 1) * put(salted[1], 0)
        else:
            terms = mix(sum(put(x, j) for j, x in enumerate(salted))).reshape((n,) * (k + 1))
        ids = np.unique(color, return_inverse=True)[1].reshape(color.shape)
        vectors = np.zeros((n,) * (k + 1), np.int64)
        for j in range(k):
            vectors = vectors * (int(ids.max(initial=0)) + 1) + put(ids, j)
        return self._total(vectors, terms)

    def graph(self, color):
        nodes = _sum(mix(color + name("graph", "node"))) if color.size else U(0)
        return mix(name("graph", str(self.k)) + nodes + self.nullary)[0]

    def begin(self, inputs):
        """The colours of round 0: `inputs` are the labels of the entities or, for k = 3, of the pairs."""
        n, k = self.n, self.k
        read = _numbered([1, 2, 3])
        total = np.zeros((n,) * k, U)
        index = np.indices((n,) * k)
        for j, of in enumerate(itertools.combinations(range(k), inputs.ndim)):
            total += mix(inputs ^ read[j]).reshape(inputs.shape)[tuple(index[i] for i in of)] if n else total
        code = np.zeros((n,) * k, np.int64)
        for a, b in itertools.combinations(range(k), 2):
            code = 2 * code + (index[a] == index[b])
        equal = np.array([name("equal", f"{k} {c}") for c in range(8)], U)[code]
        return mix(equal + total).reshape(total.shape)


def _hashed_labels(labels):
    out = np.zeros(len(labels), U)
    for e, (kind, text, *fields) in enumerate(labels):
        out[e] = name(kind, text)
        if fields and fields[0]:
            values = [mix(U(x) ^ name("value", field))[0] for field, x in fields[0]]
            out[e] = mix(out[e] + _sum(np.array(values, U)))[0]
    return out


def _alone(color, k):
    """The colours of (e, .., e)."""
    return color[(np.arange(len(color)),) * k]


def hashed_refine(what, rounds, k=1, *, variant="folklore", neighbors="multiset"):
    out = _rows(what, rounds + 1, U)
    with np.errstate(over="ignore"):
        for g, graph in enumerate(what.graphs):
            level = _Level(k, graph, variant, neighbors)
            labels = _hashed_labels(graph.labels)
            color = labels if k == 1 else level.begin(labels)
            for i in range(rounds + 1):
                out[0][i, g] = level.graph(color)
                out[1][i, graph.entities] = _alone(color, k)
                out[2][i, graph.rows] = level.tuples(color)
                if i < rounds:
                    color = level.step(color)
    return out


def _held(graph_color, own):
    return mix(graph_color * CARRY + own).reshape(np.shape(own))


def _hashed_steps_of(graph, steps, neighbors):
    out = []
    for k, variant in steps:
        below = out[-1] if out else None
        if below is not None and below.settled:
            stable = mix(below.graph * CARRY + name("settled", step_name(k, variant)))[0]
            out.append(Colored(stable, None, _held(stable, below.entity), _held(stable, below.tuple), 0, True))
            continue
        level = _Level(k, graph, variant, neighbors)
        if k == 1:
            color = _hashed_labels(graph.labels)
        elif variant == "oblivious":
            color = level.begin(below.nodes)
        # else the folklore step goes on with the last colours of the oblivious one
        count, i = len(np.unique(color)), 0
        while True:
            color = level.step(color)
            now = len(np.unique(color))
            if now == count:
                break
            count, i = now, i + 1
        stable = mix(level.graph(color) * CARRY + name("stable", step_name(k, variant)))[0]
        nodes = _held(stable, color)
        entity = _alone(nodes, k)
        out.append(Colored(stable, nodes, entity, _held(stable, level.tuples(color)), i,
                           len(np.unique(entity)) == len(entity)))
    return out


def hashed_steps(what, steps=STEPS, *, neighbors="multiset"):
    with np.errstate(over="ignore"):
        return _stable_rows(what, steps, U, lambda graph: _hashed_steps_of(graph, steps, neighbors))


def hashed_stable(what, k=1, *, variant="folklore", neighbors="multiset"):
    return hashed_steps(what, steps_to(k, variant), neighbors=neighbors)[-1]


# ------------------------------------------------------------------------------------------------ partitions


def same_partition(a, b):
    """Whether two colourings of the same things give one colour to the same pairs of them, and 0 to the same ones."""
    a, b = np.ravel(a), np.ravel(b)
    if a.shape != b.shape or not np.array_equal(a == 0, b == 0):
        return False
    return len(set(zip(a.tolist(), b.tolist(), strict=True))) == len(np.unique(a)) == len(np.unique(b))


def refines(fine, coarse):
    """Whether things of one colour in `fine` have one colour in `coarse`."""
    fine, coarse = np.ravel(fine), np.ravel(coarse)
    return len(set(zip(fine.tolist(), coarse.tolist(), strict=True))) == len(np.unique(fine))
