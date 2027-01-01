(define (problem t) (:domain arms) (:objects x y - ball r1 r2 r3 - room)
  (:init (robot r1) (in x r1) (in y r2) (locked r3)) (:goal (and (in x r3) (in y r3))))
