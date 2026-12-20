import K30JointLoss
import K30Primitive

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 900000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.Joint

open Exec
open NightstreamFPrime.Spec.Compression.Akita.Extract (Reader)
open NightstreamFPrime.Spec.Compression.Akita
open scoped BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1 fieldAlgebra quadratic

noncomputable section

variable (d : Deployment) {Msg Tape : Type} (parse : Reader Msg) (p : Family d Msg Tape)
  (plan : Stage.Plan d Msg Tape) (s : Supply) (z : Tape) (t : Coins d Msg)

def binding : Event d Msg Tape := fun a b u =>
  ∃ c v, Stage.kernelReport d parse p plan a b u = some (c, v) ∧ Primitive.Winning d.seed v

def digest : Event d Msg Tape := fun a b u =>
  ∃ x, Stage.hashReport d parse p plan a b u = some x ∧ x.2.Wins

theorem binding_eq : Stage.kernel d parse p plan = binding d parse p plan := by
  funext a b u
  apply propext
  unfold Stage.kernel binding
  cases found : Stage.kernelReport d parse p plan a b u with
  | none => simp
  | some pair =>
    obtain ⟨c, v⟩ := pair
    exact ⟨fun _ => ⟨c, v, rfl, (Primitive.lane_iff _ _ v).mp
      (Stage.kernel_valid d parse p plan a b u found)⟩, fun _ => rfl⟩

theorem digest_eq : Stage.collision d parse p plan = digest d parse p plan := by
  funext a b u
  apply propext
  unfold Stage.collision digest
  cases found : Stage.hashReport d parse p plan a b u with
  | none => simp
  | some x => exact ⟨fun _ => ⟨x, rfl, Stage.collision_valid d parse p plan a b u found⟩,
      fun _ => rfl⟩

theorem public_loss [Finite Msg] [Fintype Tape] [Nonempty Tape]
    (bounded : ∀ a b, (p a b).QueryBound queries) :
    chance d (failure d parse p plan) ≤
      1 / 2^20 + (∑ i, advantage d parse p i) +
        (chance d (digest d parse p plan) +
        (chance d (binding d parse p plan) + (chance d (Stage.root d parse p plan) +
          chance d (gaps d parse p plan)))) := by
  rw [← digest_eq, ← binding_eq]
  exact loss d parse p plan bounded

end
end ProtogaLattice.Akita.K30.Joint

#audit_axioms ProtogaLattice.Akita.K30.Joint.binding_eq
#audit_axioms ProtogaLattice.Akita.K30.Joint.digest_eq
#audit_axioms ProtogaLattice.Akita.K30.Joint.public_loss
