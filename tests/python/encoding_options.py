"""Options that several tests of the encoders share."""

# goals as one undivided group, whose node stands in the tuple of the plain relation alone
UNDIVIDED = {"goal_derivations": ("plain", "satisfied"), "goal_node_in": "plain"}
# goals as one group and divided into the satisfied and the unsatisfied ones (the default), whose nodes then stand in
# every relation of their literals
GOAL_FORMS = {"undivided": UNDIVIDED, "divided": {}}
THREE_GOALS = ("plain", "satisfied", "unsatisfied")

# option sets of encoders with goal nodes: of both parts and of one, as targets and not, whole, and beside bare actions
GOAL_NODE_SETS = {
    "divided_targets": {"targets": ("goal", "action")},
    "open_goal_nodes": {"nodes": ("object", "goal_unsatisfied"), "targets": ("goal_unsatisfied",)},
    "goal_nodes_of_three_relations_virtual": {
        "goal_derivations": THREE_GOALS,
        "nodes": ("object", "goal", "action"),
        "targets": ("goal_satisfied",),
        "predicate_virtual_nodes": True,
    },
    "whole_goal_nodes_nullary_arity0": {
        "goal_derivations": THREE_GOALS,
        "nodes": ("object", "goal_plain", "action"),
        "targets": ("goal",),
        "nullary": "arity0",
    },
}
LAYERED_GOAL_NODE_SETS = {
    "divided_levels_targets": {"max_goal_level": 3, "targets": ("goal", "subgoal")},
    "divided_levels_history_virtual": {
        "max_goal_level": 2,
        "history": True,
        "targets": ("goal", "subgoal", "history"),
        "predicate_virtual_nodes": True,
    },
    "open_goal_nodes_levels_history": {
        "max_goal_level": 2,
        "history": True,
        "nodes": ("object", "goal_unsatisfied", "subgoal", "history"),
        "targets": ("goal_unsatisfied",),
        "nullary": "arity0",
    },
}
