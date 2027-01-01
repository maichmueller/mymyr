(define (problem t) (:domain courier) (:objects a b c d - place u v - parcel)
  (:init (at a) (road a b) (road b c) (road c d) (road d a) (road b a) (waiting u b) (waiting v c) (= (total-cost) 0)
         (= (toll a b) 2) (= (toll b c) 3) (= (toll c d) 5) (= (toll d a) 7) (= (toll b a) 11))
  (:goal (and (delivered u) (delivered v))) (:metric minimize (total-cost)))
