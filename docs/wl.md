# The Weisfeiler-Leman hierarchy of an encoding

`mymyr.encoding.wl` tells what a network can see in an [encoding](encoding.md) before one is trained: which states,
actions or facts it tells apart, after how many layers, and whether a stronger kind of network would help. It colours
the graphs, entities and tuples of a batch by the Weisfeiler-Leman hierarchy, round by round up to the colours that no
further round refines, at the levels 1, 2 and 3. Every host batch has colours, those of a
[definition](encoding.md#relation-definitions) of your own as those of a preset, and nothing has to be declared for it.

```python
from pathlib import Path

import numpy as np
import mymyr
from mymyr import datasets, encoding, rl
from mymyr.encoding import wl

data = Path("tests/data/ipc/blocksworld-ipc/train")
task = mymyr.Task.from_pddl(data / "domain.pddl", data / "p13.pddl")
space = datasets.state_space(task, remove_if_unsolvable=False).arrays()
distance = np.asarray(space["unit_goal_distances"])
states = np.asarray(space["state_words"]).reshape(len(distance), -1)
goal_words = np.repeat(np.asarray(rl.goal_masks(rl.as_table(task))[0]), len(states), axis=0)


def encode(*more):
    """The facts of `on` that hold, are wanted, and both, and the facts of more predicates."""
    spec = encoding.EncodingSpec()
    goal = spec.input.state_words("goal")
    on, want = spec.state.facts("on", arity=2), goal.facts("on", arity=2)
    for name, each in (("on", on), ("goal_on", want), ("done_on", on & want)):
        spec.relation(name, each=each, slots=each.objects)
    for name in more:
        facts = spec.state.facts(name, arity=1)
        spec.relation(name, each=facts, slots=facts.objects)
    return encoding.FlatRelationEncoder(task, spec=spec).encode(states, inputs={goal: goal_words})


h = wl.hierarchy(encode(), distance)
print(h)
```

```text
WL hierarchy of 125 graphs, 13 labels
  k  round   classes  mixed  undecided  conflicts
  1      0         1      1        125       6715
  1      1        61     35         95         77
  1      2*       73     37         89         58
  2  stable       73     37         89         58
  * no later round changes a class
  no level here decides every label
  one pair of each mixed class:
    37  one graph up to names, which no k tells apart
```

The 125 states fall into 73 classes, and 37 of them, with 89 states, hold states of different goal distances. A value
network over this encoding has one value for all states of a class, so it is wrong on at least one state of each of the
37 classes, and here on at least 41 states. No kind of network does better, since the two states of every pair are the
same graph. The encoding lost something, here which block is held:

```python
x, y = h.pairs()[0]  # two states of one class with two distances
assert distance[x] != distance[y] and h.classes()[x] == h.classes()[y]

whole = wl.hierarchy(encode("holding"), distance)
assert h.needed is None and whole.needed == (1, 2)  # two layers of message passing suffice
```

`encoder.describe(batch, x)` shows the graph of a state in names. The script `examples/wl_hierarchy.py` runs this
comparison as a whole.

## What a colour sees

A colour is computed from the graph that the batch holds, and from nothing else:

- **Entities** with their role (`object`, `goal`, `action`, `state`, the name of a collection, ...) and the values of
  their fields: `history_dt` of the [history](encoding.md#history) steps and `<collection>_<field>` of the entities of
  a definition.
- **Tuples** with their relation, their entities by position, and the value of a tuple of a
  [numeric relation](encoding.md#numeric-functions). A tuple may have any number of entities, 0 too, and hold one
  twice; equal tuples count as often as they occur.

It does not see the names of the objects, `entity_ref`, task ids, `goal_complete`, the target arrays, or any order. So
the colours are those of a graph up to the names of its entities, the same in every layout and index type, with
[shared statics](encoding.md#shared-statics) or [capacities](encoding.md#capacities-and-buffer-reuse), and with the
[Simple graph](encoding.md#the-simple-graph) in place of the relation arrays.

**A constant of the domain looks like any other object**, because no array of the batch marks it. Two states that
differ in which of two constants a fact holds for can have one colour, as they give one graph up to names. If your
network gives the constants embeddings of their own, let the encoding say which object is which. A preset does with
`constant_labels=True`, which needs the [`'simple'` output](encoding.md#the-simple-graph): every constant then has a
label of its own in the colours. A definition does with a relation of its own for each constant:

```python
house = mymyr.Task(mymyr.Domain.from_string("""
    (define (domain house) (:requirements :strips) (:constants left right) (:predicates (open ?door))
      (:action switch :parameters () :precondition (open left) :effect (and (not (open left)) (open right))))
    """).instantiate_string("""
    (define (problem p) (:domain house) (:objects back) (:init (open left)) (:goal (open right)))"""))
marked = encoding.EncodingSpec()
is_open, left = marked.state.facts("open", arity=1), marked.input.object_rows("left", arity=1, optional=True)
marked.relation("open", each=is_open, slots=is_open.objects)
marked.relation("left", each=left, slots=left.objects)
marks = encoding.FlatRelationEncoder(house, spec=marked)

doors = [house.initial_state, *house.successor_states(house.initial_state)]  # left is open, right is open
the_left = (np.ones(2, np.int32), np.full((2, 1, 1), house.objects.index("left"), np.int32))
a, b = wl.stable(marks.encode(doors)).graph
assert a == b
a, b = wl.stable(marks.encode(doors, inputs={left: the_left})).graph
assert a != b
```

**Values count exactly**, as the batch stores them. Integers count as integers and floating-point numbers as the float64
of the same value, so a dtype alone changes no colour: 0.0 equals -0.0, and all NaN are equal. A value that float32
rounds, 0.1 say, is another one with `numeric_dtype="float64"` than without, and has other colours. (A batch without
relation arrays stores the numeric values as float32 whatever `numeric_dtype` says.) Two states whose times differ by
one are two graphs. Leave values out with `ignore` where your network does not read them, or reads them roughly:

```python
trace_spec = encoding.EncodingSpec()
trace = trace_spec.input.sequence("trace", keep_last=2)
trace_spec.entities("step", each=trace, ref=trace.source_index, fields={"dt": trace.field("dt")})
times = {"count": np.array([2, 2], np.int32), "dt": np.array([[-2, -1], [-7, -1]], np.int32)}
timed = encoding.FlatRelationEncoder(task, spec=trace_spec).encode(states[[0, 0]], inputs={trace: times})

a, b = wl.stable(timed).graph
assert a != b
a, b = wl.stable(timed, ignore=("step_dt",)).graph
assert a == b
```

`ignore` takes names of relations, of [lanes](encoding.md#lanes), `"goals"` for the relations of the goal itself, and of
value arrays. The colours are those of the encoding that never had them: with a relation go the entities that stand for
its tuples alone (goal, action and target entities, the auxiliary entity, virtual nodes), and with the lane `history`
its steps. Objects, the states of a horizon and the entities of a collection stay. `"relation:"`, `"lane:"` or
`"value:"` in front of a name says which one is meant when it has several meanings.

The relations that a definition declares are in the lane `custom` alone, whatever facts they hold. `"goals"` and the
other lanes reach only the relations of the preset that it extends, and raise `ValueError` where there are none: name
the relations one by one, `ignore=("goal_on", "done_on")` in the example above.

## The levels

**Level 1** gives every entity a colour, at round 0 its label. In a round every tuple reads the colours of its entities
by position, and every entity takes in the colours of its tuples, each with the position that it has there. A layer of
message passing over the relations does the same, and tells no more apart than a round does, if the network starts from
the labels too ([which call for which network](#which-call-for-which-network)).

**Level 2** colours the pairs of entities, and **level 3** the triples. A tuple reads the colours of all pairs (or
triples) of its entities, and a pair `(u, v)` also takes in the colours of `(u, w)` and `(w, v)` together, for every
entity `w` of the graph: networks over pairs of objects with composition tell no more apart than level 2. Level 2 sees
cycles and that two relations hold for the same two objects, which level 1 cannot. It does not see that two relations
hold for the same three objects; level 3 does.

The colour of a graph is that of the multiset of its entities, pairs or triples, with the tuples without entities. The
colour of an entity at the levels 2 and 3 is that of the pair or triple of it alone.

A level goes on until a round gives no more colours in the graph. These are the **stable** colours: two graphs have one
stable colour exactly if no number of rounds tells them apart. Each level is at least as fine as the one below. A graph
whose entities all have different stable colours is *settled*: it is known up to names, no higher level can add
anything, and none costs anything for it. Many planning states are settled at level 1.

Levels 2 and 3 are defined over the entities of the encoding. Work on planning also runs the two-dimensional test on
graphs that have a node for every atom or for every argument of one. It colours pairs with those nodes too, so it can
tell more apart than level 2 here, and the two need not agree.

**Equal and different.** Different colours prove that the graphs differ. Equal colours mean that the level does not
tell them apart, but for the chance that two hashes meet: about 2⁻⁶⁴ per pair of graphs, at level 2 at most about 2⁻⁵⁸.

## The calls

| Call | Result |
|---|---|
| `wl.hierarchy(batches, labels=None, k=None, of="graph")` | the classes of a set of graphs, targets or tuples, step by step |
| `wl.refine(batch, rounds, k=1)` | the colours after 0, 1, ..., `rounds` rounds |
| `wl.stable(batch, k=1)` | the stable colours |
| `wl.conflicts(colors, labels)` | the pairs of items with one colour and two labels, one per colour |

`refine` returns a `Refinement`: `graph` `[rounds + 1, G]`, `entity` `[rounds + 1, E]` and `tuple` `[rounds + 1, T]`,
row `i` the colours after `i` rounds from the labels. `stable` returns a `Stable` with `graph` `[G]`, `entity` `[E]`,
`tuple` `[T]` and, at level 1, `round` `[G]`: the first round with the final classes of each graph. The entity and tuple
colours of `stable` hold the colour of their graph, so they are equal if the graphs are equivalent and the two are
indistinguishable in them. Those of `refine` say what an entity or a tuple has seen, and compare entities of different
graphs.

The arrays have the framework of the batch: uint64 in NumPy, int64 with the same bits in torch, and in JAX uint32 with a
last axis of 2, the low half first. The colour 0 stands for no colour: an ignored tuple, the entity that went with it,
unused capacity. `tuples=False` leaves the tuples out.

Colours are comparable if they come from the same function with the same level, `neighbors` and round: across batches,
instances of the domain, processes and machines. Different rounds and levels are not comparable with each other. Names
count by their text, so a graph has one colour in every schema that has the relations of its tuples; what two encodings
tell apart is a question for [their classes](#which-call-for-which-network).

```python
batch = encode("holding")
rows = wl.refine(batch, 2)
final = wl.stable(batch)
assert rows.graph.shape == (3, 125) and final.round.max() == 2
assert len(np.unique(rows.graph[2])) == len(np.unique(final.graph)) == whole.steps[-1].classes
assert len(wl.conflicts(rows.graph[1], distance)) > 0 == len(wl.conflicts(rows.graph[2], distance))
```

## Reading the table

Every row of `print(h)` is a `Step` of `h.steps`, at least as fine as the one before: the rounds of level 1 up to the
one after which no class changes, marked `*`, then the stable colours of each higher level.

| Column | `Step` | Meaning |
|---|---|---|
| k, round | `k`, `round` | the level and the rounds, that is the layers of a network; `stable` (`round` None) for the levels above 1 |
| classes | `classes` | how many different items the step sees |
| mixed | `mixed` | the classes that hold items with different labels |
| undecided | `undecided` | all items in those classes. One value for each class can be right on some of them, never on all |
| conflicts | `conflicts` | the pairs of items with one class and two labels |

- `h.needed` is `(k, round)` of the first step with no mixed class: the kind of network and the number of layers that
  the labels need. `(1, 2)` is two layers of message passing, `(2, None)` a network over pairs, None that no step
  decides every label. A network that has [facts in its input](#which-call-for-which-network) may need one layer less.
- `h.classes(k, round)` numbers the classes of a step, by default of the last one. `h.pairs(k, round)` gives a pair of
  items for each of its mixed classes: indices into the items, a state each here.
- `h.same_graph` says for each row of `h.pairs()` why no step tells the two apart. 1: they are one graph up to names,
  so no network on this encoding can, and the encoding needs another relation. 0: they are two graphs, and a higher
  level, `k=3` or one above it, or another encoding tells them apart; after `neighbors="set"` the multisets of level 1
  may do. -1: the bounded search did not find out, or the pair is behind the first 1,000. What `ignore` leaves out is
  no part of the graphs here either: two that differ in it alone are one. The last lines of the table count the pairs.

Without labels the table has the classes alone. The rounds of level 2 are no steps, because a round of it is no layer of
the level below. `wl.refine(batch, rounds, k=2)` has them.

`batches` is one batch or an iterable of batches of one schema, encoded in parts if the states do not fit into memory at
once. An iterable that is not an iterator is read once per level and once more for `same_graph`, so it may encode each
part when it is asked for it:

```python
class Parts:
    def __init__(self, encoder, rows, size):
        self.encoder, self.rows, self.size = encoder, rows, size

    def __iter__(self):
        return (self.encoder.encode(self.rows[i:i + self.size]) for i in range(0, len(self.rows), self.size))


preset = encoding.FlatRelationEncoder(task, include_actions=False)
parts = wl.hierarchy(Parts(preset, states, 50), distance)
assert parts.steps == wl.hierarchy(preset.encode(states), distance).steps
```

A step that decides every label is no promise that a trained network does: it says what networks of its kind can
represent. A label that no step decides is out of reach for all of them.

## Which call for which network

The rows `L` are for networks that start from the labels of round 0, the role of an entity and the values of its fields,
and read the tuples in each of their `L` layers. A network whose input has tuples in it, the unary facts of an object as
its features or the facts of a pair as the features of the pair, has seen those before its first layer. Its `L` layers
are bounded by row `L + 1`, not by row `L`.

| Network | Colours that bound it |
|---|---|
| message passing over the relations, `L` layers, any readout over the entities | `refine(batch, L).graph[L]`: equal colours give equal outputs. With sums and enough width, different colours can give different ones |
| the same with a head that reads one entity, or the entities of one tuple | `refine(batch, L).entity[L]`, `.tuple[L]` |
| message passing that takes the maximum (or a set) of the messages, with a sum or maximum over the entities | the same with `neighbors="set"`, which counts equal messages once |
| layers over pairs of entities with composition | `refine(batch, L, k=2).graph[L]` |
| any of them with any number of layers | `stable(batch, k).graph` |
| message passing on the [Simple graph](encoding.md#the-simple-graph), `L` layers | `refine(batch, L // 2 + 1).graph[-1]`, as a step from an entity to another takes two layers there |

**One label per action.** Encode the actions as targets and ask with `of="target"`: every target counts together with
its graph. `of=` a relation asks for the tuples of the relation.

```python
expansion = rl.expand(rl.as_table(task), states)
policy = encoding.FlatRelationEncoder(task, target_sources=("action",))
acting = policy.encode(states, actions=expansion)
where = {row.tobytes(): i for i, row in enumerate(states)}
row = encoding.action_rows(acting, expansion)  # the expansion row of every target
after = distance[[where[successor.tobytes()] for successor in np.asarray(expansion.succ)[row]]]
good = after < np.repeat(distance, np.diff(acting.target_offsets))

actions = wl.hierarchy(acting, good, of="target")
assert actions.needed == (1, 3)

# a head that reads the entity of the action alone, and not the graph with it, needs a fourth layer
seen = wl.refine(acting, 4).entity[:, acting.target_entity]
assert len(wl.conflicts(seen[3], good)) == 1 and len(wl.conflicts(seen[4], good)) == 0
```

**Two encodings.** The colours of a state differ in two encodings as soon as a relation of only one has a tuple in it,
which does not say what the encodings tell apart. The classes of the same states do:

```python
one, two = wl.hierarchy(encode()), wl.hierarchy(encode("holding"))
assert len(wl.conflicts(one.classes(), two.classes())) == 37  # classes of the first that the second tells apart
assert len(wl.conflicts(two.classes(), one.classes())) == 0  # and none the other way
```

**Suites.** The batch of a [suite](rl.md#several-domains), or the observation of a pool of environments of several
domains, gives a dict of results by domain, and `hierarchy` takes its labels as a dict by domain. The graphs of a domain
are in the order of the rows, so labels with an entry per row, in NumPy, are `{d: labels[batch.domain == d] for d in
batch}` for a `SuiteBatch`, and the same over `range(len(observation.batches))` for a `SuiteObservation`. An iterable of
suites' batches is read once to find the domains, and then for each domain as often as above: pass a list if the batches
fit into memory.

## Limits

- The functions read batches in host memory. A device or JAX batch raises `TypeError` that says how to copy it, a view
  of a batch asks for the batch, and a batch that overflowed its capacities raises `ValueError`.
- A round takes time linear in the size of the graph at level 1, cubic in its entities at level 2 and quartic at level
  3. Levels 2 and 3 refuse graphs of more than 512 and 64 entities; `max_entities=` sets another limit. For `refine`
  every graph counts. `stable` and `hierarchy` do not count settled graphs, and `hierarchy` none that is alone in its
  class. Levels 2 and 3 also refuse a relation of more than 256 places, and `neighbors="set"`.
- `max_rounds=` bounds the rounds of `stable` at level 1. A graph whose classes are final after `s` rounds needs `s +
  1`; one that needs more has the colours 0 and the round -1.
- `threads=` or a `mymyr.rl.ThreadPool` as `pool=` compute the graphs in parallel, with the same result. The functions
  hold no state, and batches and pools may be shared between threads.

## The hash

A colour is a 64-bit hash of its content, and a function of the graph alone. `wl.HASH_VERSION` names the formulas, which
`mymyr/encoding/wl.hpp` documents in full; colours are comparable, and may be stored, as long as the version is the
same. All arithmetic is modulo 2⁶⁴, `mix` is the finaliser of splitmix64, and a name is a hash of its kind and text:

```python
def mix(x):
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9 % 2**64
    x = (x ^ (x >> 27)) * 0x94D049BB133111EB % 2**64
    return x ^ (x >> 31)


def name(kind, text):
    data = (1).to_bytes(8, "little")  # the version
    for part in (kind.encode(), text.encode()):
        data += len(part).to_bytes(8, "little") + part
    h = 0xCBF29CE484222325
    for byte in data:
        h = (h ^ byte) * 0x100000001B3 % 2**64
    return mix(h)


golden, carry = 0x9E3779B97F4A7C15, 0xD6E8FEB86659FD93
a, b = name("role", "object"), name("role", "object")  # two objects with the tuple on(a, b)
on = mix((name("relation", "on") + mix(a ^ mix(golden * 1 % 2**64)) + mix(b ^ mix(golden * 2 % 2**64))) % 2**64)
a, b = (mix((c * carry + mix((on + mix(golden * (p + 257) % 2**64)) % 2**64)) % 2**64) for p, c in enumerate((a, b)))
nodes = sum(mix((c + name("graph", "node")) % 2**64) for c in (a, b))
graph = mix((name("graph", "1") + nodes) % 2**64)

only_on = encoding.EncodingSpec()
facts = only_on.state.facts("on", arity=2)
only_on.relation("on", each=facts, slots=facts.objects)
two = mymyr.Task(mymyr.Domain.from_string((data / "domain.pddl").read_text()).instantiate_string("""
    (define (problem two) (:domain blocksworld) (:objects x y - block)
      (:init (arm-empty) (on x y) (clear x) (on-table y)) (:goal (on y x)))"""))
colors = wl.refine(encoding.FlatRelationEncoder(two, spec=only_on).encode([two.initial_state]), 1)
assert colors.entity[1].tolist() == [a, b] and colors.graph[1] == graph
```

## C++

`mymyr/encoding/wl.hpp`, linked with `mymyr::encoding`: `wl::Rule::create(schema, options)` says how the graphs of a
schema are read, `options` with `ignore` and `neighbors`, and `wl::BatchArrays::of(arrays, schema)` reads a host batch,
the `rl::ArrayBundle` of an encoder. `wl::refine(rule, batch, pool, k, rounds, limits, graph, entity, tuple)` and
`wl::stable(rule, batch, pool, k, limits, graphs, graph, entity, tuple, round)` write the colours into arrays of the
caller; a null pointer is not written. `wl::same_graph(rule, a, x, b, y, budget)` compares two graphs, or an entity or a
tuple in them, up to names. They throw `std::invalid_argument` with the messages of Python. `wl::refine_graph` and
`wl::stable_graph` are the bodies of level 1 for one graph: they allocate nothing, take their scratch and are callable
from device code.
