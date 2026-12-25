"""A second implementation of how `goal_derivations=`, `nodes=` and `targets=` of the flat encoders resolve: which names
a schema ends up with and which calls it refuses, with the text of the refusal.

A goal literal is in one of four classes, by its truth in the encoded state and in the previous one: now + 2 * before. A
name covers one, two or all of them. Every refusal carries `fix`: option values that make the call work, which its text
spells out."""

from __future__ import annotations

from typing import Any

PLAIN, SATISFIED, UNSATISFIED = HALVES = ("plain", "satisfied", "unsatisfied")
COMPARED = ("added_satisfied", "added_unsatisfied", "kept_satisfied", "kept_unsatisfied")
PARTS = HALVES + COMPARED
ALL = 0b1111
CLASSES = dict(zip(PARTS, (ALL, 0b1010, 0b0101, 0b0010, 0b0100, 0b1000, 0b0001)))
WORDS = dict(
    zip(PARTS[1:], ("satisfied", "unsatisfied", "newly satisfied", "newly unsatisfied", "still satisfied",
                    "still unsatisfied"))
)
DEFAULT_DERIVATIONS = (SATISFIED, UNSATISFIED)
LEVELS = ("goal", "subgoal")
KINDS = ("object", "goal", "subgoal", "action", "history", "state")
PREFIX = "mymyr: encoding: "

Names = tuple[str, ...]


class Refused(ValueError):
    """A refused call; `fix` holds the options to change."""

    def __init__(self, text: str, **fix: Any) -> None:
        advice = ", ".join(f"{name}={shown(value)}" for name, value in fix.items())
        super().__init__(PREFIX + text + (f": write {advice}" if fix else ""))
        self.fix = fix


def shown(value: Any) -> str:
    """The value as Python source, with double quotes."""
    if isinstance(value, tuple):
        return "(" + ", ".join(f'"{x}"' for x in value) + (",)" if len(value) == 1 else ")")
    return f'"{value}"' if isinstance(value, str) else repr(value)


def ordered(parts: Any) -> Names:
    """The derivations in their canonical order."""
    return tuple(part for part in PARTS if part in set(parts))


def classes_of(parts: Any) -> int:
    """The classes the derivations cover together."""
    out = 0
    for part in parts:
        out |= CLASSES[part]
    return out


def parts_of(classes: int) -> Names:
    """The fewest derivations that cover the classes, the satisfied and the unsatisfied ones for all of them."""
    out = []
    for part in PARTS[1:]:
        if not CLASSES[part] & ~classes:
            out.append(part)
            classes &= ~CLASSES[part]
    return tuple(out)


def said(classes: int) -> str:
    """The classes in the words of a message."""
    return " and ".join(WORDS[part] for part in parts_of(classes))


def outermost(derivations: Names) -> Names:
    """The derivations that are a part of no other one."""
    return tuple(
        part for part in derivations if not any(x != part and not CLASSES[part] & ~CLASSES[x] for x in derivations)
    )


def level_of(name: str) -> str | None:
    """The level of a goal or subgoal name, None for another kind."""
    head = name.partition("_")[0]
    return head if head in LEVELS else None


def with_classes(derivations: Names, classes: int) -> Names:
    """`derivations` with a relation for each of the classes."""
    return ordered({*derivations, *parts_of(classes)})


def widest(names: Names) -> Names:
    """`names` without those that share goals with a wider or an earlier one."""
    used = dict.fromkeys(LEVELS, 0)
    held = []
    for name in sorted((x for x in names if level_of(x)), key=lambda x: (-CLASSES[part_of(x)].bit_count(), "_" in x)):
        level = str(level_of(name))
        if not used[level] & CLASSES[part_of(name)]:
            held.append(name)
            used[level] |= CLASSES[part_of(name)]
    return tuple(x for x in names if level_of(x) is None or x in held)


def whole_goals(names: Names) -> Names:
    """`names` with the undivided name of every goal and subgoal name, once each."""
    return tuple(dict.fromkeys(level_of(name) or name for name in names))


def part_of(name: str) -> str:
    """The derivation a goal or subgoal name stands for: `goal` is every goal."""
    return name.partition("_")[2] or PLAIN


def known(names: Names, option: str) -> None:
    """Refuses a name that is no kind of node."""
    for name in names:
        if name not in KINDS and (level_of(name) is None or name.partition("_")[2] not in PARTS):
            raise Refused(
                f"{option}: '{name}' is no kind of node; the kinds are {', '.join(KINDS)}, and goal_ or subgoal_ "
                f"followed by {', '.join(PARTS)}"
            )


def read(names: Names, option: str, max_goal_level: int) -> tuple[dict[str, list[str | None]], Names]:
    """Per level the parts the list names (None: the bare name), and the other names."""
    parts: dict[str, list[str | None]] = {level: [] for level in LEVELS}
    others: list[str] = []
    seen: list[str] = []
    for name in names:
        level = level_of(name)
        if option == "targets" and name == "object":
            raise Refused("targets: 'object' nodes are no targets", targets=tuple(x for x in names if x != name))
        if level == "subgoal" and not max_goal_level:
            raise Refused(f"{option}: '{name}' needs subgoal levels", max_goal_level=1)
        if name in seen:
            raise Refused(f"{option}: '{name}' is listed twice", **{option: tuple(dict.fromkeys(names))})
        for other in seen:
            if level is not None and level_of(other) == level and (
                shared := CLASSES[part_of(name)] & CLASSES[part_of(other)]
            ):
                held = "has one node" if option == "nodes" else "is listed once"
                goals = "all" if shared == ALL else f"the {said(shared)}"
                raise Refused(
                    f"{option}: '{other}' and '{name}' both name {goals} {level}s, and a {level} {held}",
                    **{option: widest(tuple(dict.fromkeys(names)))},
                )
        seen.append(name)
        if level is None:
            others.append(name)
        else:
            parts[level].append(name.partition("_")[2] or None)
    return parts, tuple(others)


def resolve(
    goal_derivations: Names = DEFAULT_DERIVATIONS,
    nodes: Names | None = None,
    targets: Names = (),
    max_goal_level: int = 0,
    include_actions: bool = True,
    history: bool = False,
    goal_node_in: str = "every",
) -> dict[str, Any]:
    """The options a flat encoder reports for these arguments; raises Refused with the text of its refusal."""
    known(nodes or (), "nodes")
    known(targets, "targets")
    relations = ordered(goal_derivations)
    target_parts, target_others = read(targets, "targets", max_goal_level)
    given = nodes is not None
    if nodes is not None:
        node_parts, node_others = read(nodes, "nodes", max_goal_level)
        if not nodes:
            raise Refused("nodes: a graph needs a kind of node", nodes=("object",))
        if "object" not in nodes:
            raise Refused("nodes: every graph has object nodes", nodes=("object", *nodes))
    else:
        node_others = ("object",) + ("action",) * include_actions + ("history",) * ("history" in target_others)
        node_parts = {level: [None] if target_parts[level] else [] for level in LEVELS}
    for name in dict.fromkeys((*(node_others if given else ()), *target_others)):
        option = "nodes" if given and name in node_others else "targets"
        if name == "action" and not include_actions:
            raise Refused(f"{option}: 'action' needs the action relations", include_actions=True)
        if name == "history" and not history:
            raise Refused(f"{option}: 'history' needs history", history=True)
        if name not in node_others:
            raise Refused(f"targets: '{name}' has no nodes", nodes=(*(nodes or ()), name))

    whole = outermost(relations)
    missing_relations = ALL & ~classes_of(whole)
    used: dict[str, tuple[Names, Names]] = {}
    for level in LEVELS:
        named_nodes, named_targets = node_parts[level], target_parts[level]
        if not named_nodes and not named_targets:
            used[level] = (), ()
            continue
        if named_nodes == [None]:
            if missing_relations and (given or named_targets == [None]):
                lacks = f"relation of the {said(missing_relations)} ones" if whole else "relation"
                raise Refused(
                    f"{'nodes' if given else 'targets'}: '{level}' is every {level}, and goal_derivations has no "
                    f"{lacks}",
                    goal_derivations=with_classes(relations, missing_relations),
                )
            node_set = whole
        else:
            node_set = ordered(named_nodes)
        all_nodes = dict(nodes=(*(x for x in nodes or () if level_of(x) != level), level))
        if missing_relations:
            all_nodes["goal_derivations"] = with_classes(relations, missing_relations)
        have = classes_of(node_set)
        if named_targets == [None]:
            if not node_set:
                raise Refused(f"targets: '{level}' has no nodes", **all_nodes)
            if have != ALL:
                raise Refused(
                    f"targets: '{level}' is every {level}, and nodes names only the {said(have)} ones", **all_nodes
                )
            target_set = node_set
        else:
            target_set = ordered(named_targets)
        lacking = classes_of(target_set) & ~have
        if lacking and given:
            raise Refused(f"targets: the {said(lacking)} {level}s have no node", **all_nodes)
        if lacking:
            raise Refused(
                f"targets: the {said(lacking)} {level}s have no relation and so no node",
                goal_derivations=with_classes(relations, lacking),
            )
        held = classes_of(d for d in relations if not CLASSES[d] & ~have)
        if have & ~held:
            raise Refused(
                f"nodes: no {level} relation is about the {said(have & ~held)} {level}s alone, so their nodes would be "
                "in no tuple",
                goal_derivations=with_classes(relations, have & ~held),
            )
        used[level] = node_set, target_set
    levels = [level for level in LEVELS if used[level][0]]
    if goal_node_in == "plain" and any(
        PLAIN not in relations or used[level][0] != (PLAIN,) or used[level][1] not in ((), (PLAIN,))
        for level in levels
    ):
        call = dict(goal_derivations=relations, nodes=nodes, targets=targets)
        fix = dict(
            goal_derivations=ordered({PLAIN, *relations}),
            nodes=nodes and whole_goals(nodes),
            targets=whole_goals(targets),
        )
        raise Refused(
            "goal_node_in='plain' puts the node of a goal into the tuples of its plain relation alone, which needs "
            "undivided goals",
            **{option: value for option, value in fix.items() if value != call[option]},
        )

    def names(level: str, parts: Names, undivided: bool) -> Names:
        return tuple(level if part == PLAIN and undivided else f"{level}_{part}" for part in parts)

    def listed(others: Names, which: int) -> Names:
        goals = [
            name
            for level in LEVELS
            for name in names(
                level, used[level][which], PLAIN in relations if which == 0 else used[level][0] == (PLAIN,)
            )
        ]
        return (
            *(x for x in ("object",) if x in others),
            *goals,
            *(x for x in ("action", "history") if x in others),
        )

    return dict(
        goal_derivations=relations,
        nodes=listed(node_others, 0),
        targets=listed(target_others, 1),
        goal_node_in=goal_node_in if levels else "every",
    )


def repaired(call: dict[str, Any], limit: int = 8) -> dict[str, Any]:
    """`call` after following the advice of its refusals until none is left."""
    for _ in range(limit):
        try:
            resolve(**call)
        except Refused as error:
            assert error.fix, (call, str(error))
            call = {**call, **error.fix}
        else:
            return call
    raise AssertionError(call)
