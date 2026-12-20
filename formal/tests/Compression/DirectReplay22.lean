import W22DirectReplay

/-! # The 71 application stages and their ordered reads -/

set_option autoImplicit false
set_option maxRecDepth 8192
namespace ProtogaLattice.Tests.DirectReplay22

open Akita.Automatic Akita.Automatic.Authorized Akita.Automatic.Authorized.DirectReplay
open Exec
local notation "E" => Fq2 Memory.fieldModulus 2

example (y : Fin 71 → ℕ → E) :
    (ofAnswers y).alpha 0 (20 : Fin 21) = y 0 20 ∧
    (ofAnswers y).fresh 0 (20 : Fin 21) = y 23 0 ∧
    (ofAnswers y).alpha 1 (19 : Fin 20) = y 24 19 ∧
    (ofAnswers y).fresh 1 (19 : Fin 20) = y 46 0 ∧
    (ofAnswers y).omega = y 47 0 ∧ (ofAnswers y).mu = y 48 0 ∧
    (ofAnswers y).main 21 = y 70 0 :=
  ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩

example (f : File) :
    tail f 0 (20 : Fin 21) = f.fresh (20 : Fin 41) ∧
    tail f 1 (0 : Fin 20) = f.fresh (21 : Fin 41) ∧
    tail f 1 (19 : Fin 20) = f.fresh (40 : Fin 41) := ⟨rfl, rfl, rfl⟩

example (d : Setup) (a : Seed) (o : Outputs) (f : File) (c : Fin 3) (j : Fin 4) :
    (Akita.W22.Public.header ((registry d).direct a) (output d a o) (input d a f) c).state
      (Fin.castAdd 4 j) = f.input c j :=
  Akita.W22.Public.input ((registry d).direct a) (output d a o) (input d a f) c j

example (d : Setup) (a : Seed) (o : Outputs) (f : File) (x : Draws) (h : f.main.1.val = 22)
    (ok : verify d a o f x h = true) :
    (transcript d a o f x h).Checked f.witnessValue := checked d a o f x h ok

open Akita.Fresh24.Factored Akita.Fresh24.Early.Transcript
attribute [local instance] Circuit.fact_nonSquare_v1

private def twoRounds (challenge : E) :=
  scan ![freshRow (0 : E) challenge ![1, 0, 0, 0, 0, 0, 0],
    freshRow 1 2 ![1, 0, 0, 0, 0, 0, 0]] 0

#guard (twoRounds 2).2 == -2
#guard (twoRounds 1).2 == 2
#guard (twoRounds 1).1 0 == (twoRounds 2).1 0
#guard (twoRounds 1).1 1 != (twoRounds 2).1 1
#guard check [(scalar (5 : E) ![1, 2], 3)] 5 == some 22
#guard check [(scalar (5 : E) ![1, 2], 3)] 6 == none

end ProtogaLattice.Tests.DirectReplay22
