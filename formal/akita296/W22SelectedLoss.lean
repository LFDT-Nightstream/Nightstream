import W22SelectedReduction

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 400000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.Automatic

open Exec
open K30 (queries retries)
open K30.Joint (Deployment)
open NightstreamFPrime.Spec.Compression.Akita.Extract (Reader Address)
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.RandomOracle (OracleComp)
open scoped BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1 K30.fieldAlgebra K30.quadratic
attribute [local instance low] Classical.propDecidable

noncomputable section

variable (R : Registry) {bytes : ℕ} {Tape : Type} (parse : Reader (Body bytes))
  (p : Family R bytes Tape) (pad : Padding R bytes)
  (P : Programs R bytes Tape) (x : Schedule R P)

variable [Fintype Tape] [Nonempty Tape]

theorem loss (budget : Budget R p) :
    chance R (failure R parse p pad P x) ≤
      1 / 2^14 + ((directAdvantage R parse p pad + foldedAdvantage R parse p pad) +
      (chance R (collision R parse p pad P x) + (chance R (binding R parse p pad P x) +
        (chance R (target R parse p pad P x) + chance R (gaps R parse p pad P x))))) := by
  rw [← direct_matrix, ← folded_matrix]
  refine (mono R (reduce R parse p pad P x)).trans ?_
  refine (union R _ _).trans (add_le_add (skipped_le R parse p pad budget) ?_)
  refine (union R _ _).trans (add_le_add (union R _ _) ?_)
  refine (union R _ _).trans (add_le_add le_rfl ?_)
  exact (union R _ _).trans (add_le_add le_rfl (union R _ _))

theorem receipt_bound (budget : Budget R p)
    (akita : directAdvantage R parse p pad + foldedAdvantage R parse p pad ≤ 1 / 2^12)
    (project : ∀ i, chance R (gap R parse p pad P x i) ≤ 1 / 2^20)
    (msis : chance R (binding R parse p pad P x) ≤ 1 / 2^13)
    (hash : chance R (collision R parse p pad P x) ≤ 1 / 2^13)
    (roots : chance R (target R parse p pad P x) ≤ 1 / 2^13) :
    chance R (forgery R parse p) ≤ chance R (failure R parse p pad P x) ∧
    chance R (failure R parse p pad P x) ≤ 893 / 2^20 ∧ (893 : ℝ) / 2^20 < 1 / 2^10 := by
  refine ⟨mono R (false_implies_failure R parse p pad P x), ?_, by norm_num⟩
  refine (loss R parse p pad P x budget).trans ?_
  refine (add_le_add (le_refl _) (add_le_add akita (add_le_add hash (add_le_add msis
    (add_le_add roots (gaps_le R parse p pad P x project)))))).trans ?_
  norm_num

end
end ProtogaLattice.Akita.Automatic

#audit_axioms ProtogaLattice.Akita.Automatic.loss
#audit_axioms ProtogaLattice.Akita.Automatic.receipt_bound
