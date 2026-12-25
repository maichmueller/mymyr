# The Weisfeiler-Leman hierarchy of an encoding

`mymyr.encoding.wl` tells what a network can see in an [encoding](encoding.md) before one is trained: which states,
actions or facts it tells apart, after how many layers, and whether a stronger kind of network would help. It colours
the graphs, entities and tuples of a batch by the Weisfeiler-Leman hierarchy, round by round up to the colours that no
further round refines: at level 1, and at the levels 2 and 3 in an oblivious and in a folklore variant. Every batch has
colours, those of a [definition](encoding.md#relation-definitions) of your own as those of a preset, and nothing has to
be declared for it. The batches of NumPy, torch and JAX have them, [computed where the batch is](#tensors-and-devices),
on the CPU or on a GPU, with the same bits everywhere.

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
  k    variant  round   classes  mixed  undecided  conflicts
  1          -      0         1      1        125       6715
  1          -      1        61     35         95         77
  1          -      2*       73     37         89         58
  2  oblivious  stable       73     37         89         58
  2   folklore  stable       73     37         89         58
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
assert h.needed is None
assert (whole.needed.k, whole.needed.round) == (1, 2)  # two layers of message passing suffice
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
is_open, left = marked.state.facts("open", arity=1), marked.input.rows("left", optional=True)
marked.relation("open", each=is_open, slots=is_open.objects)
marked.relation("left", each=left, slots=left.objects("objects"))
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
trace = trace_spec.input.rows("trace", keep_last=2)
trace_spec.entities("step", trace, fields={"dt": trace.field("dt")})
times = {"count": np.array([2, 2], np.int32), "dt": np.array([[-2, -1], [-7, -1]], np.int32)}
timed = encoding.FlatRelationEncoder(task, spec=trace_spec).encode(states[[0, 0]], inputs={trace: times})

a, b = wl.stable(timed).graph
assert a != b
a, b = wl.stable(timed, ignore=("step_dt",)).graph
assert a == b
```

`ignore` takes names of relations, of [lanes](encoding.md#lanes), `"goals"` for the relations of the goal itself, those
of its satisfied, unsatisfied and [newly satisfied or unsatisfied](encoding.md#goals-newly-reached-and-undone) literals
included, and of value arrays. The colours are those of the encoding that never had them: with a relation go the
entities that stand for its tuples alone (goal, subgoal and action nodes, history targets, the auxiliary entity, virtual
nodes), and with the lane `history` its steps. Objects, the states of a horizon and the entities of a collection stay.
`"relation:"`, `"lane:"` or `"value:"` in front of a name says which one is meant when it has several meanings.

The relations that a definition declares are in the lane `custom` alone, whatever facts they hold. `"goals"` and the
other lanes reach only the relations of the preset that it extends, and raise `ValueError` where there are none: name
the relations one by one, `ignore=("goal_on", "done_on")` in the example above.

## The levels

**Level 1** gives every entity a colour, at round 0 its label. In a round every tuple reads the colours of its entities
by position, and every entity takes in the colours of its tuples, each with the position that it has there. A layer of
message passing over the relations does the same, and tells no more apart than a round does, if the network starts from
the labels too ([which call for which network](#which-call-for-which-network)).

**Level 2** colours the pairs of entities, and **level 3** the triples, an entity with itself included. A tuple reads
the colours of all pairs (or triples) of its entities. A pair takes in the colours of the tuples it is in, and those of
the pairs that differ from it in one place, in one of two variants:

- `variant="folklore"`, the default: for every entity `w` of the graph the colours of `(w, v)` and `(u, w)` together,
  so a pair `(u, v)` sees what connects its entities over a third one. Networks that compose the features of pairs do
  this.
- `variant="oblivious"`: the colours of all `(w, v)`, and those of all `(u, w)`, each place on its own. Networks that
  sum over the rows and the columns of the features of pairs do this. It costs less and tells less apart.

Triples do the same with their three places. Level 1 is the same in both variants.

The colour of a graph is that of the multiset of its entities, pairs or triples, with the tuples without entities. The
colour of an entity at the levels 2 and 3 is that of the pair or triple of it alone.

A refinement goes on until a round gives no more colours in the graph. These are the **stable** colours: two graphs have
one stable colour exactly if no number of rounds tells them apart. They form five steps, each at least as fine as the
one before: level 1, 2 oblivious, 2 folklore, 3 oblivious, 3 folklore. A graph whose entities all have different stable
colours is *settled*: it is known up to names, so no later step can add anything, and none costs anything for it. Many
planning states are settled at level 1.

### What each step adds

| Step | What it sees and the step before does not | The two are the same if |
|---|---|---|
| 2 oblivious | two facts about the same two entities, and a fact that holds an entity twice | no fact holds an entity twice and any two facts share at most one entity |
| 2 folklore | how two entities are connected over a third one: a cycle of six from two cycles of three | |
| 3 oblivious | two facts about the same three entities | no two facts are about the same three different entities |
| 3 folklore | how three entities are connected over a fourth one | |

Facts are the tuples of the encoding, and "about" means that the fact holds the entities, whatever else it holds. The
conditions are sufficient ones, for the default `neighbors="multiset"`; [sets](#equal-messages-once) have their own.
There are graphs that need each of the steps.

**What only 2 oblivious sees, a relation can show to level 1.** If no fact has more than two places, 2 oblivious tells
exactly as much apart as level 1 does over an encoding with a relation of its own for every combination of facts about a
pair of entities, and for facts that hold an entity twice. So if the hierarchy of such an encoding is decided at 2
oblivious, message passing is enough once the encoding has the relations for the combinations that matter. A preset has
them for its goals: a goal literal that holds is in another relation than one that does not
([Goals](encoding.md#goals)). Where one relation has all goal literals, a fact and the goal that wants it are two facts
about one pair:

```python
cars = mymyr.Task(mymyr.Domain.from_string(Path("tests/data/ipc/ferry-ipc/train/domain.pddl").read_text())
                  .instantiate_string("""
    (define (problem two-cars) (:domain ferry) (:objects c1 c2 - car l1 l2 l3 - location)
      (:init (empty-ferry) (at-ferry l1) (at c1 l1) (at c2 l1)) (:goal (and (at c1 l1) (at c2 l2))))"""))
reached = datasets.state_space(cars, remove_if_unsolvable=False).arrays()
steps_left = np.asarray(reached["unit_goal_distances"])
places = np.asarray(reached["state_words"]).reshape(len(steps_left), -1)

wanted = encoding.FlatRelationEncoder(cars, goal_derivations=("plain",), include_actions=False).encode(places)
plain = wl.hierarchy(wanted, steps_left)
assert (plain.needed.k, plain.needed.variant) == (2, "oblivious")
x, y = plain.pairs(k=1)[0]  # each car where the other one is to go, and both where they are to go
assert (steps_left[x], steps_left[y]) == (7, 0)

divided = encoding.FlatRelationEncoder(cars, include_actions=False)
assert wl.hierarchy(divided.encode(places), steps_left).needed.k == 1
```

What the later steps see takes relations for the connection itself, between the ends of a path for example, and which
ones do depends on the domain.

What is called k-WL in the literature is the folklore variant in some texts and the oblivious one in others. The results
that the oblivious 2-WL sees no more than level 1, and the oblivious 3-WL no more than the folklore 2-WL, are about
graphs with a single relation between nodes. An encoding has several relations, of any number of places, and the last
column says when they hold for it. Work on planning also runs the two-dimensional test on graphs that have a node for
every atom or for every argument of one. It colours pairs with those nodes too, so it can tell more apart than level 2
here, and the two need not agree.

### Equal messages once

A network that takes the maximum of its messages does not see how often one of them comes. `neighbors="set"` is the
refinement that bounds it, at every level: equal messages of tuples count once for an entity, pair or triple, and at the
levels 2 and 3 so do equal colours among the pairs or triples that it takes in. The colour of the graph still counts its
entities, pairs or triples, like a sum over them at the end.

A step tells no more apart than the same step with multisets does. The five steps are in the same order, and more is new
in the oblivious ones:

- 2 oblivious also sees whether an entity is without a fact to another one, and how many pairs of a graph have one. So
  it can be finer than level 1 where the condition of the table holds, and relations for combinations of facts do not
  replace it in general.
- 3 oblivious is the same as 2 folklore if no fact is about three different entities. One such fact for each three
  entities, as the table has it, is not enough for sets.
- A settled graph is known up to names and up to how often it has a tuple, which no step sees.

### Equal and different

Different colours prove that the graphs differ. Equal colours mean that the step does not tell them apart, but for the
chance that two hashes meet. It is about 2⁻⁶⁴ per pair of graphs, and with the folklore variant of level 2 at most about
2⁻⁵⁸. Large symmetric graphs raise it: if two graphs have every colour in numbers that differ by a multiple of 2ʲ, as
when 256 equal colours take the place of 256 others, it is 2ʲ times as large.

## The calls

| Call | Result |
|---|---|
| `wl.hierarchy(batches, labels=None, k=None, variant="folklore", of="graph")` | the classes of a set of graphs, targets or tuples, step by step |
| `wl.refine(batch, rounds, k=1, variant="folklore")` | the colours after 0, 1, ..., `rounds` rounds |
| `wl.stable(batch, k=1, variant="folklore")` | the stable colours |
| `wl.conflicts(colors, labels)` | the pairs of items with one colour and two labels, one per colour |

The first three take `ignore`, `neighbors`, `max_entities`, `threads` and `pool` too, `refine` and `stable` also
`tuples`, and `stable` `max_rounds`.

`refine` returns a `Refinement`: `graph` `[rounds + 1, G]`, `entity` `[rounds + 1, E]` and `tuple` `[rounds + 1, T]`,
row `i` the colours after `i` rounds from the labels, and `status`. `stable` returns a `Stable`: `graph` `[G]`, `entity`
`[E]`, `tuple` `[T]`, `round` `[G]` and `status`. The entity and tuple colours of `stable` hold the colour of their
graph, so they are equal if the graphs are equivalent and the two are indistinguishable in them. Those of `refine` say
what an entity or a tuple has seen, and compare entities of different graphs.

`round` says for each graph how many rounds gave it more classes, at the level and in the variant of the call. At level
1 that is the first round with its final ones. Above it a refinement starts from the stable colours of the step before,
so `round` is no number of layers there, and 0 for a graph that is settled before. `status` is 0, or 8 if `max_rounds`
cut a graph.

The arrays have the framework of the batch: uint64 in NumPy, int64 with the same bits in torch, and in JAX uint32 with a
last axis of 2, the low half first. The colour 0 stands for no colour: an ignored tuple, the entity that went with it,
unused capacity. `tuples=False` leaves the tuples out.

Colours are comparable if they come from the same function with the same level, variant, `neighbors` and round: across
batches, instances of the domain, processes and machines. Different rounds, variants and levels are not comparable with
each other. Names count by their text, so a graph has one colour in every schema that has the relations of its tuples;
what two encodings tell apart is a question for [their classes](#which-call-for-which-network).

```python
batch = encode("holding")
rows = wl.refine(batch, 2)
final = wl.stable(batch)
assert rows.graph.shape == (3, 125) and final.round.max() == 2 and final.status == 0
assert len(np.unique(rows.graph[2])) == len(np.unique(final.graph)) == whole.steps[-1].classes
assert len(wl.conflicts(rows.graph[1], distance)) > 0 == len(wl.conflicts(rows.graph[2], distance))
```

## Tensors and devices

The calls take the batches of every framework: a `FlatBatch` in host memory, a `DeviceFlatBatch` of torch tensors, which
an encoder gives for CUDA tensors, a device stream, a collator or an environment, and a `JaxFlatBatch` of
[`mymyr.encoding.jax`](encoding.md#encoding-inside-jax). The colours are computed where the arrays are and have the same
bits everywhere. `refine` and `stable` give them as arrays of the batch's framework on its device, int64 in torch and
uint32 halves in JAX; `hierarchy` and `conflicts` count classes on the host.

```python needs-torch
import torch

tensors = torch.tensor(states.view(np.int64))  # .to("cuda") for a batch and colours on the GPU
without_actions = encoding.FlatRelationEncoder(task, include_actions=False)
colors = wl.refine(without_actions.encode(tensors), 2)
assert colors.graph.shape == (3, 125) and colors.graph.dtype == torch.int64
same = wl.refine(without_actions.encode(states), 2)
assert np.array_equal(colors.graph.cpu().numpy().view(np.uint64), same.graph)
assert wl.hierarchy(without_actions.encode(tensors), distance).needed is not None
```

Where the calls run, with every option and the same results:

| Call | NumPy | torch, CPU | torch, CUDA | JAX, CPU | JAX, CUDA | CUDA graph capture | `torch.compile` | `jax.jit`, `lax.scan`, `jax.vmap` |
|---|---|---|---|---|---|---|---|---|
| `refine`, `k` 1, 2 and 3 in both variants, over multisets and sets | yes | yes | yes | yes | yes | yes | yes (a) | yes |
| `stable`, the same | yes | yes | yes | yes | yes | yes | yes (a) | yes |
| `hierarchy`, the same | yes | yes | yes | yes | yes | no (b) | no (b) | no (b) |
| `conflicts` | yes | yes | yes | yes | yes | no (b) | no (b) | no (b) |

- (a) Of a `DeviceFlatBatch`: what an encoder gives for CUDA tensors, and on the CPU what `DeviceFlatBatch.from_arrays`
  and `from_call` make of the results of the ops `mymyr::encode_flat` and `mymyr::encode_flat_v2`. The `FlatBatch` of an
  encoder call on the CPU is no tensor code.
- (b) How many steps, classes or pairs there are depends on the colours, and the result is on the host. Take `refine` or
  `stable` there, and make this call on their colours or on the batch outside.

And the batches that they take. Whatever an encoder makes has colours, so a "no" here is one of the encoder in JAX.
Outside of compiled functions `encoder.encode` takes JAX arrays for those rows, and gives a `FlatBatch`, or for arrays
on a CUDA device a batch of torch tensors.

| Batch | NumPy | torch | JAX |
|---|---|---|---|
| relations in both layouts and index types, with goals, targets, virtual nodes and derived atoms | yes | yes | yes |
| subgoal layers and history steps | yes | yes | yes |
| goals split by the previous state of the rows (`previous=`) | yes | yes | yes |
| exact, with capacities, and with a count of live rows | yes | yes | yes |
| a definition (`spec=`) with collections and their fields | yes | yes | yes |
| a definition with nodes of facts, goal literals and actions | yes | yes | yes |
| a definition with rows that name rows, actions and nodes, trees and the states after the actions | yes | yes | yes |
| action rows (`actions=`) | yes | yes | yes |
| horizons and transitions | yes | yes | no (a) |
| numeric functions | yes | yes | no (b) |
| the Simple graph, alone and beside the relations | yes | yes (c) | no (d) |
| shared statics | yes | yes | no (e) |
| suites | yes | yes | yes |

- (a) The encoder in JAX has no operands for the nodes and edges of a horizon or a transition.
- (b) The encoder in JAX has no array for the values.
- (c) The encoder does not make the Simple graph with numeric functions or of a horizon on a device.
- (d) The encoder in JAX has no arrays for the nodes and edges.
- (e) The encoder in JAX has no arrays for the blocks of the instances.

**Waits.** A CUDA call of `refine` or `stable` enqueues its kernels, on torch's current stream or on XLA's, and returns.
It [waits](cuda.md#host-waits) for the device in two cases:

- the first call on a device for a schema with an `ignore` and a kind of `neighbors`, which uploads the names of the
  relations, a few KB;
- an eager call at level 2 or 3 on a batch encoded without `capacities=`, to raise `ValueError` for a graph with more
  than `max_entities` entities as on the host. It does not wait if the whole batch has no more entities than that.

`hierarchy` waits for the colours of every step, and `conflicts` for the arrays it is given. The guard of the waits
reports either as one wait. An iterable that is no list or tuple makes its batches in code of its own: the guard then
reports the waits of that code, those for each batch and the one for labels on a device by themselves.

**Capacities.** A batch with [capacities](encoding.md#capacities-and-buffer-reuse) gives results of its fixed shapes,
`G` the row capacity, `E` the capacity of the entities and `T` the bound on the tuples that `encoding.tuple_relation`
has too, with the colour 0 (and the round -1) where nothing is. The number of live graphs is read on the device. Its
calls do not wait, nor do those of any batch in a capture or a compiled function, so what they cannot raise is in
`status`, an array without axes (int64 in torch, uint32 in JAX) with these bits:

| Bit | Meaning | Colours |
|---|---|---|
| 1, 2, 4 | the batch itself overflowed or is invalid, with the [bits of its own status](encoding.md#capacities-status-and-synchronization) | none |
| 1 | or the batch has more entities than the `entity_capacity=` that it was made with | none |
| 1 | or a graph has more than `max_entities` entities | that graph has none |
| 8 | `max_rounds` cut off a graph | that graph has none |

`hierarchy` raises `ValueError` for a batch that overflowed or is invalid, and otherwise reads the live graphs alone.

The colours of the entities take their extent from the entity arrays. A batch without them, one of an encoder with
[`entity_arrays="auto"`](encoding.md#layouts-and-omitted-arrays), knows it where an encoder made it. Made with
`DeviceFlatBatch.from_arrays`, `from_call` or `JaxFlatBatch` it needs the `entity_capacity=`, at least the last entry of
its `entity_offsets`.

**Capture and compile.** `refine` and `stable` can be part of a CUDA graph capture and of a function under
`torch.compile(fullgraph=True)`. The options are constants of the compiled function: torch compiles it anew for another
value of an option that is an argument of it. In a compiled function they take a `DeviceFlatBatch`, and raise an error
that says so for a `FlatBatch`. Make the first call of a schema and its options before a capture. A replay colours what
the captured batch holds then:

```python skip-if-no-cuda needs-torch
rows = tensors[:64].to("cuda", copy=True)
room = dict(graphs=64, entities=2048, args=8192)


def look():
    return wl.stable(without_actions.encode(rows, capacities=room), k=2)


stream = torch.cuda.Stream()
stream.wait_stream(torch.cuda.current_stream())
with torch.cuda.stream(stream):
    look()  # uploads the encoder and the names
graph = torch.cuda.CUDAGraph()
with torch.cuda.graph(graph, stream=stream, capture_error_mode="thread_local"):
    captured = look()
rows.copy_(tensors[61:])
torch.cuda.synchronize()
graph.replay()
torch.cuda.synchronize()
assert int(captured.status) == 0
again = wl.stable(without_actions.encode(states[61:125]), k=2)
assert np.array_equal(captured.graph.cpu().numpy().view(np.uint64), again.graph)
del graph
```

**In JAX** the two can be part of `jax.jit`, `lax.scan` and `jax.vmap`, on the CPU and on CUDA. The options are
constants of the compiled function here too, and `index_dtype="int64"` needs `jax_enable_x64`. Under `jax.vmap` the
batches are coloured one after another, with scratch for one. For a batch that `lax.scan` or `jax.vmap` stacked, map
`refine` or `stable` over it, and give `hierarchy` the list of its batches, `[jax.tree_util.tree_map(lambda x: x[i],
batch) for i in range(n)]`. On CUDA the calls take their memory from XLA and enqueue kernels alone, so XLA may trace
them into its command buffers. A batch that `jax.device_get` copied to NumPy arrays is coloured on JAX's default device.

A call outside of `jax.jit` is compiled at its first batch, once for the shapes of the arrays, the schema and the
options, and so is every step of a `hierarchy`. Batches with one set of capacities share all of that, where exact ones
of many sizes compile for each.

```python needs-jax
import jax

from mymyr.encoding import jax as encoding_jax

in_jax = encoding.FlatRelationEncoder(task, include_actions=False)
halves = jax.numpy.asarray(states[:120].view(np.uint32).reshape(4, 30, -1))  # four batches of 30 states


@jax.jit
def colored(rows):
    batch = encoding_jax.encode(in_jax, rows, capacities=dict(graphs=30, entities=1024, args=4096))
    return wl.stable(batch, k=2)


each = jax.vmap(colored)(halves)
assert each.graph.shape == (4, 30, 2) and not each.status.any()
low, high = np.moveaxis(np.asarray(each.graph, np.uint64), -1, 0)
assert np.array_equal((high << 32 | low).ravel(), wl.stable(in_jax.encode(states[:120]), k=2).graph)
```

**Memory.** A call takes scratch from the allocator of its framework. At level 1 it is a few tens of bytes for every
entity and relation of the batch, and for sets 24 bytes for every tuple argument too. Level 2 takes a few times 8 n²
bytes, and level 3 a few times 8 n³, for every graph of n entities that is computed at the same time: as many as fit
into 256 MB, or one if a single graph takes more. The sizes follow from the shapes and options of the call alone, so n
is not the size of the largest graph but `max_entities`, by default the limit of the level, or the entities of the whole
batch if those are fewer. A `max_entities` near the size of your largest graph saves most of the memory, with capacities
and without: 1,024 graphs of 16 entities take 11 MB at level 2 with `max_entities=16`, and all of the 256 MB without it.
`stable` with `k=3` goes through level 2 for graphs of up to 512 entities whatever the limit, and takes the memory of
that.

What the calls on tensors and JAX arrays know of a schema and an `ignore`, a few tens of KB in host memory and a few KB
on each device, stays until the process ends, since a compiled function or a captured graph may use it at any time.
Encoders with one definition share it, however many there are. A search over thousands of definitions can colour their
batches in host memory, where nothing stays.

**Hierarchies.** `hierarchy` takes a list with batches of several frameworks and devices, as long as their schema is
one. It copies the colours to the host, the arrays that say which entities or tuples the items are, and the arrays of
the relations only of batches with a pair for `same_graph`. For an iterable that is no list or tuple it copies every
batch once per pass, to see that the iterable gives the same ones each time. `conflicts` takes the colours of `refine`
and `stable` in the form of any framework, and labels of any other.

**Ops.** The calls on tensors run `mymyr::wl_refine` and `mymyr::wl_stable`, which have fakes for tracing, those on JAX
arrays the XLA FFI targets `mymyr_wl_refine` and `mymyr_wl_stable`. `threads=` holds for arrays in CPU memory. A `pool=`
computes batches in host memory alone.

## Reading the table

Every row of `print(h)` is a `Step` of `h.steps`, at least as fine as the one before: the rounds of level 1 up to the
one after which no class changes, marked `*`, then the stable colours of 2 oblivious and 2 folklore. `k=3` adds 3
oblivious and 3 folklore, `k=1` ends at level 1, and `variant="oblivious"` leaves out the last folklore step. With
labels no level or variant follows the one that decides them all. The rounds of level 1 are always all there, so
`h.needed` may be an earlier row than the last one, which `h.classes()` numbers.

| Column | `Step` | Meaning |
|---|---|---|
| k, variant | `k`, `variant` | the level, and above level 1 the variant (`-`, None at level 1) |
| round | `round` | the rounds of level 1, that is the layers of a network; `stable` (None) above it |
| classes | `classes` | how many different items the step sees |
| mixed | `mixed` | the classes that hold items with different labels |
| undecided | `undecided` | all items in those classes. One value for each class can be right on some of them, never on all |
| conflicts | `conflicts` | the pairs of items with one class and two labels |

- `h.needed` is the first step with no mixed class, None if no step decides every label. It says what the labels need,
  and the lines below the table say it in words:

| `h.needed` | What the labels need |
|---|---|
| `k` 1, `round` 0 | the roles and fields of the entities, without a message |
| `k` 1, `round` L | message passing with L layers, one less if the network has [facts in its input](#which-call-for-which-network) |
| `k` 2, oblivious | relations for two facts about one pair of entities, after which message passing may do, or a network over pairs |
| `k` 2, folklore | a network over pairs with composition, or relations for connections over a third entity |
| `k` 3, oblivious | relations for two facts about the same three entities, or a network over triples |
| `k` 3, folklore | a network over triples with composition |

- `h.classes(k, round, variant)` numbers the classes of a step, by default of the last one, and with a `k` alone of the
  last one of the level. `h.pairs(k, round, variant)` gives a pair of items for each of its mixed classes: indices into
  the items, a state each here.
- `h.same_graph` says for each row of `h.pairs()` why no step tells the two apart. 1: they are one graph up to names,
  so no network on this encoding can, and the encoding needs another relation. 0: they are two graphs, and a later
  step, one of `k=3` or a level above it, or another encoding tells them apart; after `neighbors="set"` multisets may
  do. -1: the bounded search did not find out, or the pair is behind the first 1,000. What `ignore` leaves out is no
  part of the graphs here either: two that differ in it alone are one. The last lines of the table count the pairs.

Without labels the table has the classes alone. The rounds of the levels above 1 are no steps, because a round of them
is no layer of the level below. `wl.refine(batch, rounds, k=2, variant="oblivious")` has them.

`batches` is one batch or an iterable of batches of one schema, encoded in parts if the states do not fit into memory at
once. An iterable that is not an iterator is read once for level 1, once per step above it with classes to split and
once more for `same_graph`, so it may encode each part when it is asked for it:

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
| layers over pairs of entities, each a sum over the rows and one over the columns of their features | `refine(batch, L, k=2, variant="oblivious").graph[L]` |
| layers over pairs of entities with composition | `refine(batch, L, k=2).graph[L]` |
| the two with maxima in place of the sums, and a sum over the pairs at the end | the same with `neighbors="set"` |
| any of them with any number of layers | `stable(batch, k, variant=...).graph` |
| message passing on the [Simple graph](encoding.md#the-simple-graph), `L` layers | `refine(batch, L // 2 + 1).graph[-1]`, as a step from an entity to another takes two layers there |

**One label per action.** Encode the actions as targets and ask with `of="target"`: every target counts together with
its graph. `of=` a relation asks for the tuples of the relation.

```python
expansion = rl.expand(rl.as_table(task), states)
policy = encoding.FlatRelationEncoder(task, targets=("action",))
acting = policy.encode(states, actions=expansion)
where = {row.tobytes(): i for i, row in enumerate(states)}
row = encoding.action_rows(acting, expansion)  # the expansion row of every target
after = distance[[where[successor.tobytes()] for successor in np.asarray(expansion.succ)[row]]]
good = after < np.repeat(distance, np.diff(acting.target_offsets))

actions = wl.hierarchy(acting, good, of="target")
assert (actions.needed.k, actions.needed.round) == (1, 3)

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
domains, in torch and in JAX, gives a dict of results by domain, and `hierarchy` takes its labels as a dict by domain.
The graphs of a domain are in the order of the rows, so labels with an entry per row, in NumPy, are `{d:
labels[batch.domain == d] for d in batch}` for a `SuiteBatch`, and the same over `range(len(observation.batches))` for a
`SuiteObservation`. An iterable of suites' batches is read once to find the domains, and then for each domain as often
as above: pass a list if the batches fit into memory.

## Limits

- The calls read a batch as the encoder made it. A view of one raises `TypeError` that asks for the batch, and so does
  anything else. A host batch that overflowed its capacities raises `ValueError`; for the arrays of torch and JAX
  `refine` and `stable` have its [status](#tensors-and-devices).
- A round takes time linear in the size of the graph at level 1. At level 2 it takes time quadratic in the entities of
  the graph for the oblivious variant and cubic for the folklore one, at level 3 cubic and quartic, and for a tuple of
  `r` places another `r²` and `r³`. A round over sets takes up to twice as long as one over multisets at level 1 and for
  2 oblivious, and two to four times as long at level 3. For 2 folklore, where every term of a fold is compared, it
  takes some five times as long for 32 entities and ten times for 256. These are the ratios of the host. On a GPU sets
  cost up to three times as much as multisets at level 1, and up to eight times at level 3.
- A GPU works on many graphs at a time, each by a group of 32 lanes or, if the graph is larger, of up to 256. So it pays
  for batches of many graphs, and at level 1 also for a single one of some thousand entities. One small graph is faster
  in host memory.
- Levels 2 and 3 refuse graphs of more than 512 and 64 entities. `max_entities=` sets another limit for the level `k` of
  the call, up to 65,535 and 1,625. For `refine` every graph counts. `stable` and `hierarchy` do not count graphs that
  are settled before the first step of the level, and `hierarchy` none that is alone in its class. With `k=3` they go
  through level 2, which takes graphs of up to 512 entities whatever the limit, or of up to `max_entities` if that is
  more. Levels 2 and 3 also refuse a relation of more than 256 places.
- A CUDA call takes batches of up to 2³¹ - 1 graphs with up to 64 value arrays, and with `neighbors="set"` of up to 2³⁰
  tuple arguments.
- `max_rounds=` bounds the rounds of `stable` at each of the steps up to the one asked for. A graph whose classes are
  final after `s` rounds of a step needs `s + 1`; one that needs more has the colours 0 and the round -1, and `status`
  is 8. The other graphs have their colours.
- `threads=` or a `mymyr.rl.ThreadPool` as `pool=` compute the graphs in parallel, with the same result. The functions
  may be called from any number of threads at once, which may share batches and pools.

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
the `rl::ArrayBundle` of an encoder. `wl::refine(rule, batch, pool, k, variant, rounds, limits, graph, entity, tuple)`
and `wl::stable(rule, batch, pool, k, variant, limits, graphs, graph, entity, tuple, round, settled)` write the colours
into arrays of the caller and return the status; a null pointer is not written. `wl::same_graph(rule, a, x, b, y,
budget)` compares two graphs, or an entity or a tuple in them, up to names. They throw `std::invalid_argument` with the
messages of Python.

`wl::refine_graph` and `wl::stable_graph` are the bodies of level 1 for one graph, and `wl::refine_tuples` and
`wl::stable_tuples` of `mymyr/encoding/wl_tuples.hpp` those of the levels above it for both variants. They allocate
nothing, take their scratch and the lanes that share the graph, and are callable from device code.
`wl::view_of<I>(schema, graphs, find)` makes the view of a batch that they read from its arrays by name, in the memory
of a device too, `Rule::view()` has the pointers and extents of what a rule holds, and `wl::arguments_of`,
`wl::slot_extent`, `wl::work_extent` and `wl::entity_limit` size the scratch. Lanes may go on from one graph to the next
as they are done.

`mymyr/cuda/wl.hpp`, linked with `mymyr::cuda`, computes a batch in device memory. `cuda::WlDeviceRule(context, rule)`
is a rule with its arrays on the device, `cuda::wl_scratch_bytes(rule, call)` says how much scratch a `cuda::WlCall`
takes, and `cuda::wl_enqueue(device_rule, call, scratch, bytes, stream)` enqueues it without a wait or an allocation:
the sequence of launches follows from the extents of the arrays alone. `mymyr/encoding/wl_launch.hpp` has that sequence,
`wl::plan_of`, and what a worker of each launch does, `wl::begin_launch`, `wl::level_one_worker` (first for the small
graphs and then, with more lanes, for the large ones) and `wl::tuple_worker`, for kernels of your own.
