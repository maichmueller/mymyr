"""What Task.outcomes and Task.determinization return."""

from fractions import Fraction
from typing import NamedTuple

import numpy as np


class Outcome(NamedTuple):
    """One outcome of an action of a probabilistic task (Task.outcomes)."""

    index: int
    """Its index among the action's outcomes."""
    probability: Fraction
    """Its probability, exact."""
    schema: int
    """Its schema in Task.determinized(), by index."""


class Determinization(NamedTuple):
    """For each schema of a determinized task, what it was in the probabilistic task (Task.determinization)."""

    action: np.ndarray
    """int32 [num_schemas]: the action the schema is an outcome of, a schema index of the probabilistic task."""
    probability: np.ndarray
    """float64 [num_schemas]: the outcome's probability."""
    exact: tuple[Fraction, ...]
    """The probabilities as fractions."""


def outcomes(rows):
    return tuple(Outcome(index, Fraction(num, den), schema) for index, num, den, schema in rows)


def determinization(action, numerators, denominators):
    exact = tuple(map(Fraction, numerators, denominators))
    arrays = np.array(action, np.int32), np.array([float(p) for p in exact], np.float64)
    for array in arrays:
        array.flags.writeable = False
    return Determinization(*arrays, exact)
