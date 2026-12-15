import K30ChangeSubmittedRecovery

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1000000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.Change.Rom

open Exec Exec.IVC Exec.IVC.Lane Exec.IVC.AdaptiveFoldGame Protocols.IVC
open Live.Serialized
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local instance low] Classical.propDecidable

variable {b : Live.Setup} {Tape Coin : Type} (P : Pool b Tape Coin)

noncomputable def guarded : Pool b Tape Coin where
  Code := P.Code
  idle := P.idle
  run c u a s r log coin f :=
    if f.Accepted ((b.programs.app c).scheme (List.ofFn a))
        ((b.programs.app c).relation (List.ofFn a)) then P.run c u a s r log coin f else none

variable (producer : Producer b.programs Lane.Change.Ends (Body b) (Bank b Tape))
  (x : Fold.Plan P.typed) (d : Fold.Draw Coin) (a : Seed) (s : Supply) (r : Bank b Tape)
  (t : Coins (b.programs.deploy a) (Body b)) (c : Fin 4)

local notation "originalSolver" => Fold.solver b.programs producer P.typed x d a s r t c
local notation "guardedSolver" => Fold.solver b.programs producer (Pool.typed (guarded P)) x d a s r t c
local notation "S" => AdaptiveFoldGame.Application.scheme (b.programs.app c) (List.ofFn a)
local notation "R" => AdaptiveFoldGame.Application.relation (b.programs.app c) (List.ofFn a)

theorem solver_guarded (f : FoldClaim (Fold.LaneTypes b.programs c a)) :
    guardedSolver f = if f.Accepted S R then originalSolver f else none := by
  unfold Fold.solver
  split
  · rfl
  · split <;> rfl

theorem solver_guard :
    ∀ f ans, guardedSolver f = some ans → f.Accepted S R := by
  intro f ans reply
  rw [solver_guarded] at reply
  split at reply
  · assumption
  · contradiction

theorem solver_guarded_eq (f : FoldClaim (Fold.LaneTypes b.programs c a)) (ok : f.Accepted S R) :
    guardedSolver f = originalSolver f := by
  rw [solver_guarded, ite_eq_left ok]

end ProtogaLattice.Akita.K30.Change.Rom

#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.guarded
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.solver_guarded
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.solver_guard
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.solver_guarded_eq
