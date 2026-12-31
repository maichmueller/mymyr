"""``Starts``: where episodes of environments with a bank of starts begin."""

from typing import Any, NamedTuple

__all__ = ["Starts"]


class Starts(NamedTuple):
    """B problems for a bank of starts, what ``set_starts`` of an environment made with ``starts=B`` takes: entry k is a
    start state, its instance and its goal. Arrays of the environments' framework (NumPy arrays for a ``CpuEnvPool``,
    torch tensors for a ``BatchedEnv``, JAX arrays with states and goals as uint32 halves for ``mymyr.rl.jax``, whose
    ``Env.make_starts`` takes NumPy arrays too), each with B rows.

    A goal is a pair of word masks over the instance's atom slots, the atoms that must hold and those that must not, as
    the per-env goals of ``goals=True``. An entry may be any solvable problem of its instance's slots: from a data set,
    a search, a state space or a walk from the initial state. ``set_starts`` replaces the entries where ``valid`` (and
    its mask) says so and leaves the others as they are, so a row that holds no problem (a solved start, an empty goal)
    is marked invalid and needs no special care.
    """

    states: Any  #: [B, row_words] 64-bit words: the start states
    task_ids: Any  #: int32 [B]: their instances
    goal_pos: Any  #: [B, words] 64-bit words: the atoms of each goal
    goal_neg: Any  #: [B, words] 64-bit words: the atoms that must not hold
    length: Any = None  #: int32 [B]: the moves of a plan that is known to exist (None: 0), reported with the episodes
    valid: Any = None  #: bool [B]: the rows that hold a problem (None: all)
