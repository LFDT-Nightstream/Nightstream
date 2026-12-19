import ProtogaLattice.Proofs.Compression.Transfer.OneStep.Loss

/-! # Individual challenges of the checked kind-15 transcript -/

namespace ProtogaLattice.Exec.IVC.Lane.CompressedArgument

open Compression Compression.Game Compression.Verifier Compression.Lib Compression.Algebra
attribute [local instance] Circuit.fact_nonSquare_v1
open scoped Classical

structure Observation where
  Domain : Type
  [finite : Fintype Domain]
  bad : Finset Domain
  value : Domain

attribute [instance] Observation.finite

def observe {C : Type} [Fintype C] (bad : Finset C) (x : C) : Observation := ⟨C,bad,x⟩

def Observation.hit (p : Observation) : Prop := p.value ∈ p.bad

noncomputable def Observation.risk (p : Observation) : ℝ := density p.bad

noncomputable def roundDraw {degree n : ℕ} (messages : Fin n → Chunk (degree+1)) (draws : Fin n → E)
    (round : List E → Polynomial E) (i : Fin n) : Observation :=
  observe (zeros (coeffPoly (messages i) - round ((List.ofFn draws).take i.val))) (draws i)

theorem roundDraw_risk {degree n : ℕ} (messages : Fin n → Chunk (degree+1)) (draws : Fin n → E)
    (round : List E → Polynomial E)
    (bound : ∀ point : List E, point.length < n → (round point).natDegree ≤ degree)
    (i : Fin n) :
    (roundDraw messages draws round i).risk ≤ (degree : ℝ) / Fintype.card E := by
  simp only [Observation.risk,roundDraw,observe]
  exact density_zeros_le ((Polynomial.natDegree_sub_le _ _).trans
    (max_le (coeffPoly_natDegree _) (bound _ (by simp))))

end ProtogaLattice.Exec.IVC.Lane.CompressedArgument
