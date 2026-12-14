import K30IVC
import K30RawSolver

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 180000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.IVC

open Exec Exec.IVC.Lane.RecursiveFold Fresh24
open Round.Target (RelationAt challenge)
attribute [local instance] Circuit.fact_nonSquare_v1 fieldAlgebra quadratic

noncomputable section

namespace Report

variable {α : Type} (emit : Fin 3 → Option α) (valid : α → Prop) [DecidablePred valid]

def firstValid : Option α :=
  ((List.finRange 3).filterMap emit).find? fun x => decide (valid x)

theorem firstValid_iff :
    (firstValid emit valid).isSome ↔ ∃ c x, emit c = some x ∧ valid x := by
  rw [firstValid, List.find?_isSome]
  constructor
  · rintro ⟨x, mem, ok⟩
    obtain ⟨c, _, found⟩ := List.mem_filterMap.mp mem
    exact ⟨c, x, found, of_decide_eq_true ok⟩
  · rintro ⟨c, x, found, ok⟩
    exact ⟨x, List.mem_filterMap.mpr ⟨c, List.mem_finRange c, found⟩, decide_eq_true ok⟩

theorem firstValid_spec {x : α} (found : firstValid emit valid = some x) : valid x :=
  of_decide_eq_true (List.find?_some (p := fun y => decide (valid y)) found)

#audit_axioms ProtogaLattice.Akita.K30.IVC.Report.firstValid_iff
#audit_axioms ProtogaLattice.Akita.K30.IVC.Report.firstValid_spec

end Report

open ProtogaLattice.Akita.K30.IVC.Report

variable (d : Deployment) {Msg : Type} (parse : Terminal.Parsing Msg) (s : Supply)
  (p : Terminal.Prover d Msg) (t : Terminal.Coins d Msg) (solver : Solver d)

private noncomputable def emitted (c : Fin 3) : Option (Fin 3 × Unmix.Vector) :=
  match outcome d parse s p t solver c with
  | .inr (.broken b) => some (c, fun j => RqC.toRq (b j))
  | _ => none

noncomputable def kernel : Option (Fin 3 × Unmix.Vector) := by
  classical
  exact firstValid (emitted d parse s p t solver) fun v =>
    Raw.Kernel ((d.program.lane v.1).app 0) d.seed v.2

theorem kernel_iff : (kernel d parse s p t solver).isSome ↔ ∃ c, Broken d parse s p t solver c := by
  rw [kernel, firstValid_iff]
  apply exists_congr
  intro c
  unfold emitted Broken
  rcases outcome d parse s p t solver c with f | (_ | _ | b) <;> simp
  rfl

theorem kernel_valid {c : Fin 3} {v : Unmix.Vector}
    (found : kernel d parse s p t solver = some (c, v)) :
    Raw.Kernel ((d.program.lane c).app 0) d.seed v := by
  classical
  exact firstValid_spec (x := (c, v)) _ _ found

noncomputable def collision : Option Collision :=
  firstValid (fun c => Walk.collision ((program d p t).lane c) (outcome d parse s p t solver c))
    Collision.Wins

theorem collision_iff : (collision d parse s p t solver).isSome ↔ ∃ c, Hash d parse s p t solver c :=
  firstValid_iff _ _

theorem collision_valid {pair : Collision}
    (found : collision d parse s p t solver = some pair) : pair.Wins :=
  firstValid_spec _ _ found

noncomputable def requests : List Round.Target.Input :=
  (List.finRange 3).flatMap fun c =>
    Walk.requests ((program d p t).lane c) (outcome d parse s p t solver c)

def target : Prop := ∃ x ∈ requests d parse s p t solver, RelationAt 145 x (challenge x)

theorem target_iff : target d parse s p t solver ↔ ∃ c, Memory d parse s p t solver c := by
  constructor
  · rintro ⟨x, mem, wins⟩
    obtain ⟨c, _, found⟩ := List.mem_flatMap.mp mem
    exact ⟨c, x, found, wins⟩
  · rintro ⟨c, x, mem, wins⟩
    exact ⟨x, List.mem_flatMap.mpr ⟨c, List.mem_finRange c, mem⟩, wins⟩

end
end ProtogaLattice.Akita.K30.IVC

#audit_axioms ProtogaLattice.Akita.K30.IVC.kernel_iff
#audit_axioms ProtogaLattice.Akita.K30.IVC.kernel_valid
#audit_axioms ProtogaLattice.Akita.K30.IVC.collision_iff
#audit_axioms ProtogaLattice.Akita.K30.IVC.collision_valid
#audit_axioms ProtogaLattice.Akita.K30.IVC.target_iff
