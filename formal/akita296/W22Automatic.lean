import W22SelectedLoss
import W22SelectedResources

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

variable {bytes : ℕ} {Tape : Type} [Fintype Tape] [Nonempty Tape]
  (R : Registry) (parse : Reader (Body bytes))
  (p : Family R bytes Tape) (pad : Padding R bytes) (P : Programs R bytes Tape)

theorem reduction (x : Schedule R P)
    (budget : ∀ r s z, (p r s z).QueryBound (2^21)) :
    chance R (forgery R parse p) ≤ chance R (failure R parse p pad P x) ∧
    chance R (failure R parse p pad P x) ≤
      1 / 2^14 + ((directAdvantage R parse p pad + foldedAdvantage R parse p pad) +
      (chance R (collision R parse p pad P x) + (chance R (binding R parse p pad P x) +
        (chance R (target R parse p pad P x) + chance R (gaps R parse p pad P x))))) ∧
    Work R parse p pad P x :=
  ⟨mono R (false_implies_failure R parse p pad P x), loss R parse p pad P x budget,
    resources R parse p pad P x budget⟩

theorem ten (budget : ∀ r s z, (p r s z).QueryBound (2^21))
    (akita : directAdvantage R parse p pad + foldedAdvantage R parse p pad ≤ 1 / 2^12)
    (raw : Projectable R parse p pad P (1 / 2^20))
    (msis : ∀ x, chance R (binding R parse p pad P x) ≤ 1 / 2^13)
    (hash : ∀ x, chance R (collision R parse p pad P x) ≤ 1 / 2^13)
    (roots : ∀ x, chance R (target R parse p pad P x) ≤ 1 / 2^13) :
    ∃ x : Schedule R P,
      chance R (forgery R parse p) ≤ chance R (failure R parse p pad P x) ∧
      chance R (failure R parse p pad P x) ≤ 893 / 2^20 ∧
      (893 : ℝ) / 2^20 < 1 / 2^10 ∧ Work R parse p pad P x := by
  obtain ⟨x, each⟩ := select R parse p pad P raw
  obtain ⟨first, second, third⟩ :=
    receipt_bound R parse p pad P x budget akita each (msis x) (hash x) (roots x)
  exact ⟨x, first, second, third, resources R parse p pad P x budget⟩

end
end ProtogaLattice.Akita.Automatic

#audit_axioms ProtogaLattice.Akita.Automatic.reduction
#audit_axioms ProtogaLattice.Akita.Automatic.ten
