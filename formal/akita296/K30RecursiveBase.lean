import K30Recursive
import K30Profiles

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 750000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.Recursive

open Exec Protocols.IVC
open Terminal (Event Family Parsing chance)
open Fresh24.Transaction.Wire.Deployed
open scoped BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1 fieldAlgebra quadratic

noncomputable section

theorem small_prior (x : SmallCircuits) : ∀ c, (Profiles.one x).prior c = 0 :=
  fun _ => rfl

theorem small_count (x : SmallCircuits) : count (Profiles.one x) = 0 := by
  simp [count, small_prior]

theorem medium_count (y : MediumCircuits) : count (Profiles.two y) = 2 := by
  change (∑ c : Fin 3, ![1, 1, 0] c : ℕ) = 2
  decide

variable (d : Deployment)

def noTools (Msg Tape : Type) (empty : ∀ c, d.prior c = 0) : Stage.Plan d Msg Tape :=
  fun c k => Fin.elim0 (k.cast (empty c))

variable {Msg Tape : Type} (parse : Parsing Msg) (p : Family d Msg Tape)

theorem no_kernel (empty : ∀ c, d.prior c = 0) (plan : Stage.Plan d Msg Tape)
    (s : Supply) (z : Tape) (t : Terminal.Coins d Msg) : ¬ kernel d parse p plan s z t := by
  intro hit
  obtain ⟨c, b, broken, _⟩ := (IVC.kernel_iff d parse s (p s z) t
    (Stage.solver d p plan s z t)).mp hit
  have zero : (d.program.lane c).prior 0 = 0 := empty c
  unfold IVC.outcome Walk.run at broken
  rw [zero] at broken
  simp only [Pending.startSplit, Pending.advance] at broken
  split at broken
  · cases broken
  · split_ifs at broken <;> cases broken

variable [Finite Msg] [Fintype Tape]

theorem chance_eq_zero (e : Event d Msg Tape) (never : ∀ s z t, ¬ e s z t) :
    chance d e = 0 := by
  simp [chance, Bundle.Application.probability, never]

theorem base [Nonempty Tape] (empty : ∀ c, d.prior c = 0)
    (bounded : ∀ s z, (p s z).QueryBound K30.queries)
    (matrix : (∑ i, Terminal.advantage d parse p i) ≤ 1 / 2^12)
    (hash : chance d (collision d parse p (noTools d Msg Tape empty)) ≤ 1 / 2^13)
    (mem : chance d (memory d parse p (noTools d Msg Tape empty)) ≤ 1 / 2^13) :
    chance d (forgery d parse p) ≤ chance d (failure d parse p (noTools d Msg Tape empty)) ∧
    chance d (failure d parse p (noTools d Msg Tape empty)) ≤ 515 / 2^20 ∧
    (515 : ℝ) / 2^20 < 1 / 2^10 := by
  let plan := noTools d Msg Tape empty
  refine ⟨false_le d parse p plan, (loss d parse p plan bounded).trans ?_, by norm_num⟩
  have noRoot : chance d (root d parse p plan) = 0 := by
    apply chance_eq_zero
    rintro s z t ⟨c, pre, r, emitted, _⟩
    unfold Stage.emit at emitted
    have noStep (n : ℕ) : ¬ n < d.prior c := by simp [empty c]
    split at emitted <;> simp [noStep] at emitted
  have noGaps : chance d (gaps d parse p plan) = 0 := by
    apply chance_eq_zero
    rintro s z t ⟨⟨c, k⟩, _⟩
    exact Fin.elim0 (k.cast (empty c))
  rw [chance_eq_zero d _ (no_kernel d parse p empty plan), noRoot, noGaps]
  exact (add_le_add (add_le_add le_rfl matrix)
    (add_le_add hash (add_le_add mem le_rfl))).trans (by norm_num)

end
end ProtogaLattice.Akita.K30.Recursive

#audit_axioms ProtogaLattice.Akita.K30.Recursive.small_prior
#audit_axioms ProtogaLattice.Akita.K30.Recursive.small_count
#audit_axioms ProtogaLattice.Akita.K30.Recursive.medium_count
#audit_axioms ProtogaLattice.Akita.K30.Recursive.no_kernel
#audit_axioms ProtogaLattice.Akita.K30.Recursive.chance_eq_zero
#audit_axioms ProtogaLattice.Akita.K30.Recursive.base
