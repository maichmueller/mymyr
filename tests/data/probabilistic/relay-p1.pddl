(define (problem t) (:domain relay) (:objects s m n e - node)
  (:init (source s) (link s m) (link s n) (link m e) (link n e)) (:goal (powered e)))
