(define (problem t) (:domain tires) (:objects a b c d e f - place)
  (:init (at a) (spare b) (spare d) (spare e) (road a b) (road b a) (road b c) (road a d) (road d e) (road e c) (road c f) (road e f) (road d a))
  (:goal (at f)))
