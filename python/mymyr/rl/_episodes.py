"""The records of episodes: how a step ends one."""

import enum

__all__ = ["Outcome"]


class Outcome(enum.IntEnum):
    """How a step ended its episode: the values of ``outcome`` in the results of every environment (uint8 [N]). With
    autoreset ``outcome != 0`` is ``terminated | truncated``; without it only the step that ends the episode reports an
    outcome, and those after it, until a reset, 0."""

    ONGOING = 0  #: it did not
    GOAL = 1  #: the reached state is a goal
    DEAD_END = 2  #: a dead end that terminates the episode (``dead_end_terminal``)
    STEP_LIMIT = 3  #: ``max_steps`` was reached, and the episode not terminated
