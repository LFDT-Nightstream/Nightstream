import W22SelectedWork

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

def visits (r : Seed) (s : Supply) (z : Tape) (b : Bank R r bytes) : Tag → ℕ
  | none => 0
  | some v =>
    ∑ c, (K30.Joint.Stage.measured (deploy R r v) parse (arm R p pad r b (some v))
      (plan R p P r b v x) s z (b (some v)) c).2

theorem visits_le (r : Seed) (s : Supply) (z : Tape) (b : Bank R r bytes) (i : Tag) :
    visits R parse p pad P x r s z b i ≤ 189 := by
  cases i with
  | none => exact Nat.zero_le _
  | some v =>
    let d := deploy R r v
    exact (K30.Joint.Stage.calls_le d parse (arm R p pad r b (some v))
      (plan R p P r b v x) s z (b (some v))).trans (K30.Joint.Stage.limit d)

def Work : Prop :=
  retries = 2^64 ∧ ∀ r s z,
    (𝔼 b, selectedCost R p pad (fun u a j q t => calls R parse u a j q t) r s z b) ≤
      2^18 * executionLimit ∧
    (𝔼 b, selectedCost R p pad (fun u a j q t => requests R parse u a j q t) r s z b) ≤
      2^18 * requestLimit ∧
    (∀ o, ((p r s z).queries o).length ≤ 2^21 ∧ ((p r s z).observed o).length ≤ 2^21) ∧
    ∀ b, visits R parse p pad P x r s z b (chosen R p r s z b) ≤ 189

theorem resources (budget : Budget R p) : Work R parse p pad P x :=
  ⟨rfl, fun r s z => ⟨selected_executions R parse p pad r s z budget,
    selected_requests R parse p pad r s z budget,
    fun o => ⟨(budget r s z).queries_length_le o, (budget r s z).observed_length_le o⟩,
    fun b => visits_le R parse p pad P x r s z b _⟩⟩

end
end ProtogaLattice.Akita.Automatic

#audit_axioms ProtogaLattice.Akita.Automatic.visits_le
#audit_axioms ProtogaLattice.Akita.Automatic.resources
