import W24OpeningWitness
import W24ErrorTight
import W24ReportEvent

set_option autoImplicit false
set_option maxRecDepth 4096
set_option maxHeartbeats 700000

namespace ProtogaLattice.Akita.Fresh24.W24.Opening.Engine

open NightstreamFPrime.Spec.Checkpoint
open NightstreamFPrime.Spec.Compression.Akita
open W24Link (Coord Path)
open ProtogaLattice.Exec ProtogaLattice.Exec.IVC.DirectFresh.ThreeRunCreate
open scoped BigOperators

attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local instance low] Classical.propDecidable
local notation "E" => Fq2 Memory.fieldModulus 2

local instance : Algebra Zq E := inferInstanceAs (Algebra (ZMod Memory.fieldModulus) E)
local instance : Degree2 E := challengeDegreeTwo

noncomputable section

variable {Wire : Type} [Finite Wire] {s : SetupVector} {f : Format Wire} {accept : Path E Wire → Prop}
  (x : Engine f s accept) (prover : Prover Wire Coord 568) {q : ℕ}

theorem expected_runs (bounded : prover.QueryBound q) (b : ℕ) :
    (𝔼 coins : Coins Wire Coord 568 b, (x.runs prover coins : ℝ)) ≤
      226492858368 + (q + 1 : ℝ) * 226492858367 := by
  have h := runs_le x.suffix prover bounded b
  norm_num at h
  rw [← Finset.univ_product_univ, Finset.expect_product]
  refine le_of_eq_of_le ?_ h
  exact Finset.expect_congr rfl fun _ _ =>
    Fintype.expect_equiv (x.tape b) _ _ fun _ => rfl

def failure (b : ℕ) : ℝ :=
  𝔼 coins : Coins Wire Coord 568 b, if x.Failed prover coins then (1 : ℝ) else 0

def kernel (b : ℕ) : ℝ :=
  𝔼 coins : Coins Wire Coord 568 b,
    if ∃ z, x.attempt prover coins = some z ∧ Held s z then (1 : ℝ) else 0

theorem failure_le {b : ℕ} (bounded : prover.QueryBound q) (positive : 0 < b) :
    x.failure prover b ≤ (q + 1) * towerError E Replay.CodeSlot.kept64 +
      (q + 1) * 267 / b + x.kernel prover b := by
  have miss := Opening.miss_le x.suffix (by decide) prover bounded positive
  have missed :
      (𝔼 coins : Coins Wire Coord 568 b, if accept (original accept prover coins.1) ∧
        x.output prover coins = none then (1 : ℝ) else 0) ≤
      (q + 1) * towerError E Replay.CodeSlot.kept64 + (q + 1) * 267 / b := by
    rw [← Finset.univ_product_univ, Finset.expect_product]
    refine le_of_eq_of_le ?_ miss
    refine Finset.expect_congr rfl fun table _ =>
      Fintype.expect_equiv (x.tape b) _ _ fun _ => ?_
    have final : x.body.protocol.final prover table = original accept prover table := by
      rw [x.suffix.protocol]
      rfl
    rw [final]
    rfl
  refine le_trans ?_ (add_le_add_left missed _)
  unfold failure kernel Failed
  rw [← Finset.expect_add_distrib]
  refine Finset.expect_le_expect fun coins _ => ?_
  split
  · rename_i bad
    cases found : x.output prover coins with
    | none => simp [bad.1, attempt, found]
    | some out =>
      have h := (x.result prover coins out found).2
      cases out with
      | inl y => exact (bad.2 h).elim
      | inr z =>
        have held : Held s z := h
        simp [attempt, found, held]
  · split <;> split <;> norm_num

theorem failure_bound (bounded : prover.QueryBound q) (fits : q ≤ 2 ^ 21) :
    x.failure prover (2 ^ 47) ≤ 1 / 2 ^ 17 + x.kernel prover (2 ^ 47) := by
  have loss := Moments.checkpointError_le («E» := E) rfl fits (budget := 2 ^ 47) le_rfl
  refine (x.failure_le prover bounded (by positivity)).trans (add_le_add ?_ le_rfl)
  refine le_trans ?_ loss
  gcongr
  · exact le_add_of_nonneg_left (by positivity)
  · norm_num

end
end ProtogaLattice.Akita.Fresh24.W24.Opening.Engine

#audit_axioms ProtogaLattice.Akita.Fresh24.W24.Opening.Engine.expected_runs
#audit_axioms ProtogaLattice.Akita.Fresh24.W24.Opening.Engine.failure_le
#audit_axioms ProtogaLattice.Akita.Fresh24.W24.Opening.Engine.failure_bound
