; A walk along cells with transitions that leave the state unchanged: `stay` always does, `mark` once its cell is
; marked. A cell that is not open (a pit) has no applicable action, so a walk that falls into it is stuck.
(define (domain rollout)
  (:requirements :strips :typing)
  (:types cell)
  (:predicates (at ?c - cell) (next ?a ?b - cell) (open ?c - cell) (marked ?c - cell))
  (:action move
    :parameters (?a ?b - cell)
    :precondition (and (at ?a) (next ?a ?b) (open ?a))
    :effect (and (not (at ?a)) (at ?b)))
  (:action stay
    :parameters (?a - cell)
    :precondition (and (at ?a) (open ?a))
    :effect (at ?a))
  (:action mark
    :parameters (?a - cell)
    :precondition (and (at ?a) (open ?a))
    :effect (marked ?a)))
