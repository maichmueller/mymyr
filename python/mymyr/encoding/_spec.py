"""Relation definitions of the flat encoder (EncodingSpec) and what an encoder does with one (Explanation).

An EncodingSpec declares what an encoding's relations are made of; FlatRelationEncoder(table, spec=spec) binds it to a
table. The definition classes are native (mymyr._core._encoding); this module adds the plain records of
``encoder.explain()``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from mymyr._core._encoding import (
    Collection,
    EncodingSpec,
    EntityRef,
    Facts,
    ObjectRows,
    Pairs,
    PositionRef,
    RelationHandle,
    SequenceField,
    SequenceInput,
    Slots,
    SpecHandle,
    StateWords,
)

__all__ = [
    "Collection",
    "EncodingSpec",
    "EntityRef",
    "Explanation",
    "Facts",
    "InputRequirement",
    "ObjectRows",
    "Pairs",
    "PositionRef",
    "RelationHandle",
    "RelationPlan",
    "SequenceField",
    "SequenceInput",
    "Slots",
    "SpecHandle",
    "StateWords",
]


@dataclass(frozen=True)
class RelationPlan:
    """How an encoder extracts the tuples of one relation.

    ``source`` is the definition's view (``(state.facts(on/2) - previous.facts(on/2))``, an input name,
    ``trace.pairs(0, 1)``) or, for a relation of the built-in catalog, its lane and predicate; ``slots`` names each slot
    (``object k`` of the item, ``step[left]``, or a built-in slot role); ``op`` is the native operator that extracts
    the tuples; ``bound`` the bound on the tuples of one graph as a formula, and ``max_tuples`` its value over the
    table when the table alone decides it (None when it depends on a call's inputs).
    """

    id: int
    name: str
    lane: str
    source: str
    slots: tuple[str, ...]
    op: str
    bound: str
    max_tuples: int | None


@dataclass(frozen=True)
class InputRequirement:
    """An input of the definition and the operands that carry it (dicts of ``schema.signature``)."""

    name: str
    kind: str
    optional: bool
    arrays: tuple[dict[str, Any], ...]


@dataclass(frozen=True)
class Explanation:
    """What an encoder does with its schema over its table (``encoder.explain()``): a RelationPlan per relation in id
    order, the inputs a call supplies by name, and the instances (of ``instances``) whose graphs read derived words
    (the evaluator runs for them unless a call passes the words). ``str(explanation)`` is a readable table."""

    relations: tuple[RelationPlan, ...]
    inputs: tuple[InputRequirement, ...]
    derived_instances: int
    instances: int
    text: str

    def relation(self, name: str) -> RelationPlan:
        """The plan of the relation named ``name``. Raises KeyError for an unknown name."""
        for plan in self.relations:
            if plan.name == name:
                return plan
        raise KeyError(f"mymyr: encoding: no relation named {name!r}")

    def __str__(self) -> str:
        return self.text


def _explanation(record: dict[str, Any]) -> Explanation:
    return Explanation(
        relations=tuple(RelationPlan(**plan) for plan in record["relations"]),
        inputs=tuple(
            InputRequirement(item["name"], item["kind"], item["optional"], tuple(item["arrays"]))
            for item in record["inputs"]
        ),
        derived_instances=record["derived_instances"],
        instances=record["instances"],
        text=record["text"],
    )
