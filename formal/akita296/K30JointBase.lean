import K30JointGames

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 900000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.Joint

open Exec
open NightstreamFPrime.Spec.Compression.Akita.Extract (Reader)
open NightstreamFPrime.Spec.Compression.Akita
open scoped BigOperators
open Protocols.IVC
attribute [local instance] Circuit.fact_nonSquare_v1 fieldAlgebra quadratic

noncomputable section

variable (d : Deployment)

def noTools (Msg Tape : Type) (empty : ∀ c, d.prior c = 0) : Stage.Plan d Msg Tape :=
  fun c k => Fin.elim0 (k.cast (empty c))

variable {Msg Tape : Type} (parse : Reader Msg) (p : Family d Msg Tape)

theorem no_kernel (empty : ∀ c, d.prior c = 0) (plan : Stage.Plan d Msg Tape)
    (s : Supply) (z : Tape) (t : Coins d Msg) : ¬ Stage.kernel d parse p plan s z t := by
  intro hit
  obtain ⟨c, b, broken, _⟩ := (Stage.kernel_iff d parse p plan s z t).mp hit
  unfold Stage.outcome Stage.traverse Walk.run at broken
  rw [empty c] at broken
  simp only [Pending.startSplit, Pending.advance] at broken
  split at broken
  · cases broken
  · split_ifs at broken <;> cases broken

theorem base_reduce (empty : ∀ c, d.prior c = 0) (plan : Stage.Plan d Msg Tape)
    (s : Supply) (z : Tape) (t : Coins d Msg) (bad : failure d parse p plan s z t) :
    Miss d parse s (p s z) t ∨ digest d parse p plan s z t := by
  rw [← digest_eq]
  rcases reduce d parse p plan s z t bad with
    h | h | h | ⟨c, pre, r, emitted, _⟩ | ⟨⟨c, k⟩, _⟩
  · exact .inl h
  · exact .inr h
  · exact (no_kernel d parse p empty plan s z t h).elim
  · unfold Stage.emit at emitted
    have noStep (n : ℕ) : ¬ n < d.prior c := by simp [empty c]
    split at emitted <;> simp [noStep] at emitted
  · exact Fin.elim0 (k.cast (empty c))

theorem base [Finite Msg] [Fintype Tape] [Nonempty Tape] (empty : ∀ c, d.prior c = 0)
    (bounded : ∀ s z, (p s z).QueryBound queries)
    (matrix : (∑ i, advantage d parse p i) ≤ 1 / 2^12)
    (hash : chance d (digest d parse p (noTools d Msg Tape empty)) ≤ 1 / 2^13) :
    chance d (forgery d parse p) ≤ chance d (failure d parse p (noTools d Msg Tape empty)) ∧
    chance d (failure d parse p (noTools d Msg Tape empty)) ≤ 385 / 2^20 ∧
    (385 : ℝ) / 2^20 < 1 / 2^10 ∧ Work d parse p (noTools d Msg Tape empty) := by
  let plan := noTools d Msg Tape empty
  refine ⟨false_le d parse p plan, (mono d (base_reduce d parse p empty plan)).trans ?_,
    by norm_num, work d parse p plan bounded⟩
  refine (union d _ _).trans ?_
  exact (add_le_add ((knowledge d parse p bounded).trans (add_le_add le_rfl matrix)) hash).trans
    (by norm_num)

end
end ProtogaLattice.Akita.K30.Joint

#audit_axioms ProtogaLattice.Akita.K30.Joint.no_kernel
#audit_axioms ProtogaLattice.Akita.K30.Joint.base_reduce
#audit_axioms ProtogaLattice.Akita.K30.Joint.base
