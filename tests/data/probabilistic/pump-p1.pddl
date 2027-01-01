(define (problem t) (:domain pump) (:objects a b - tank p q - pipe)
  (:init (feeds p a) (feeds q a) (feeds q b) (= (total-cost) 0) (= (level a) 0) (= (level b) 1) (= (capacity a) 2)
         (= (capacity b) 3))
  (:goal (and (>= (level a) 2) (>= (level b) 3) (sealed a))) (:metric minimize (total-cost)))
