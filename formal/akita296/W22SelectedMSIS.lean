import W22SelectedMiss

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

def directAt (r : Seed) (s : Supply) :
    ∀ i, Arm R r bytes i → Coins R r bytes i → Option (Fresh24.W24.Located s W22.views)
  | none => fun a => (W22.Public.format (R.direct r) (R.shape r) parse).solve s
      (W22.Public.compile (R.direct r) a)
  | some _ => fun _ _ => none

def foldedAt (r : Seed) (s : Supply) :
    ∀ i, Arm R r bytes i → Coins R r bytes i → Option (K30.Mixed.Kernel s)
  | none => fun _ _ => none
  | some v => K30.Joint.solve (deploy R r v) parse s

def directReport (r : Seed) : W22.Uniform.Report (Tape × Bank R r bytes) := fun s aux =>
  let i := chosen R p r s aux.1 aux.2
  directAt R parse r s i (arm R p pad r aux.2 i s aux.1) (aux.2 i)

def foldedReport (r : Seed) : K30.Uniform.Report (Tape × Bank R r bytes) := fun s aux =>
  let i := chosen R p r s aux.1 aux.2
  foldedAt R parse r s i (arm R p pad r aux.2 i s aux.1) (aux.2 i)

def directHit : Event R bytes Tape :=
  fun r s z b => (directReport R parse p pad r s (z, b)).isSome

def foldedHit : Event R bytes Tape :=
  fun r s z b => (foldedReport R parse p pad r s (z, b)).isSome

variable [Fintype Tape]

def directAdvantage : ℝ :=
  𝔼 r, ∑ i, W22.Uniform.advantage (directReport R parse p pad r) i

def foldedAdvantage : ℝ :=
  𝔼 r, ∑ i, K30.Uniform.advantage (foldedReport R parse p pad r) i

theorem direct_matrix : chance R (directHit R parse p pad) = directAdvantage R parse p pad := by
  refine Finset.expect_congr rfl fun r _ => ?_
  rw [← W22.Uniform.shared_eq]
  refine Finset.expect_congr rfl fun s _ => ?_
  rw [← Finset.univ_product_univ, Finset.expect_product]
  refine Finset.expect_congr rfl fun _ _ => Finset.expect_congr rfl fun _ _ => ?_
  exact ite_congr rfl (fun _ => rfl) (fun _ => rfl)

theorem folded_matrix : chance R (foldedHit R parse p pad) = foldedAdvantage R parse p pad := by
  refine Finset.expect_congr rfl fun r _ => ?_
  rw [← K30.Uniform.shared_eq]
  refine Finset.expect_congr rfl fun s _ => ?_
  rw [← Finset.univ_product_univ, Finset.expect_product]
  refine Finset.expect_congr rfl fun _ _ => Finset.expect_congr rfl fun _ _ => ?_
  exact ite_congr rfl (fun _ => rfl) (fun _ => rfl)

end
end ProtogaLattice.Akita.Automatic

#audit_axioms ProtogaLattice.Akita.Automatic.direct_matrix
#audit_axioms ProtogaLattice.Akita.Automatic.folded_matrix
