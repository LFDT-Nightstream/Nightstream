import ProtogaLattice.Proofs.Folding.Lane.Refresh
import ProtogaLattice.Spec.Parameters.LaneSecurity
import tests.Meta.AxiomAudit

/-!
# DR-038: DR-020's refresh on v1's lane cube, counted

Decision record: `paper/decisions/DR-038-incremental-memory.md`, Route A's item 1, which brings
back `paper/decisions/DR-020-refresh.md`'s refresh on DR-030's lane cube with DR-027's stacked
claims. Each `def … : Prop` states one claim, and the `theorem` after it proves it from the
library.

* `V1LaneRefreshCount`: at v1's instance on `2^19` positions, with DR-038's `14` children and any
  CCS of degree at most `7`, a refresh prover is accepted with claims exact for fixed openings that
  fail `LaneRefreshValid` on at most `250/q²` of the paths (`Protocols.laneRefresh_count`).
* `V1LaneRefreshArithmetic`: the `250` units are `233` for the light front end, `14` for `θ` and
  `3` for `λ⃗`. They are within the binding route's budget of `255` (`v1_bindThreshold_le`), and
  `250/q²` is below `2^{−120}`, where `256` units would not be. It also checks DR-038's Module-SIS
  numbers for a refresh every `65` folds at `T = 128`: `(14 + 1 + 64) T = 10,112 < 2^{14}`, and a
  node's bound `8T(2^{14} − 1 + 64T) = 25,164,800` against today's `16,777,216`.

The refresh's fold, its binding extractor and its chain are not here (DR-038, "What remains").
-/

namespace ProtogaLattice.Tests.LaneRefresh

open Finset Fintype ProtogaLattice.Math ProtogaLattice.Relations ProtogaLattice.RoK
  ProtogaLattice.Protocols ProtogaLattice.Params

universe u

open Classical in
/-- The stacked refresh at v1's instance, on fixed openings: `negaCoeffRep q 64`,
`negaCtTwist E 64` and `negaRingTwist q 64`, `64` coefficient slots on `ℓ₀ = 6`, `2^19` positions,
`b = 2`, `ν = 2` rows with `t = 1`, `λ⃗ ∈ E^3`, `14` children, any extension `E` with a basis of size
`2`, any sampling set `S ⊆ E` of size `q²` and any CCS of degree at most `7`. If `LaneRefreshValid`
at the accumulator's linear equation fails for the fresh opening `w_f` and the children `w_j`,
every prover is accepted with claims exact for them on at most `250/q²` of the paths
`(α, β_lo, θ, γ, r', λ⃗)`. -/
def V1LaneRefreshCount : Prop :=
  ∀ (q : ℕ) [Fact q.Prime] (E : Type u) [Field E] [Algebra (ZMod q) E]
    (bE : Module.Basis (Fin 2) (ZMod q) E) (S : Finset E) (ℓz n' s κ : ℕ)
    (idx : (Fin 6 → Bool) ≃ Fin 64) (pos : (Fin 19 → Bool) ≃ Fin n') (lay : Layout q ℓz n' 64)
    (bits : Fin (s + 2) ↪ (Fin 3 → Bool)) (cs : FieldCCS (ZMod q) (6 + 19) ℓz s)
    (P : Finset (Fin ℓz → Bool)) (x : (Fin ℓz → Bool) → ZMod q)
    (inst : StackAccInst (NegaQ q 64) E κ (6 + 19) s 64 2 1)
    (pr : RefreshProver (NegaQ q 64) E 6 (6 + 19) 3 (s + 2) 2 14) (wf : Fin n' → NegaQ q 64)
    (w : Fin 14 → Fin n' → NegaQ q 64),
    #S = (2 ^ 64 - 59) ^ 2 → cs.degree ≤ 7 →
    ¬ LaneRefreshValid (negaCoeffRep q 64) idx bE (negaRingTwist q 64) pos lay 2 cs P x
      (inst.toLin bE (negaRingTwist q 64)) wf w →
    #{π ∈ refreshPaths S 6 (6 + 19) 3 |
        pr.LaneAccepts (negaCoeffRep q 64) (negaCtTwist E 64) idx bE (negaRingTwist q 64) bits 2
          cs P x inst π ∧
        pr.LaneExact (negaCoeffRep q 64) (negaCtTwist E 64) idx bE (negaRingTwist q 64) pos lay
          bits cs P inst wf w π} * (2 ^ 64 - 59) ^ 2 ≤
      250 * #(refreshPaths S 6 (6 + 19) 3)

open Classical in
theorem v1LaneRefreshCount : V1LaneRefreshCount.{u} := by
  intro q _ E _ _ bE S ℓz n' s κ idx pos lay bits cs P x inst pr wf w hS hdeg hv
  have hc := laneRefresh_count (negaCoeffRep q 64) (negaCtTwist E 64) idx bE (negaRingTwist q 64)
    pos lay bits (by norm_num : 0 < 14) (b := 2) (by norm_num) le_rfl S cs P x inst pr hv
  have hU : laneUnits 6 19 2 cs.degree + 14 + 3 ≤ 250 := by
    unfold laneUnits
    have : max (2 * 2) (cs.degree + 1) ≤ 8 := max_le (by norm_num) (by omega)
    nlinarith
  rw [card_refreshPaths, ← hS]
  calc _ ≤ (laneUnits 6 19 2 cs.degree + 14 + 3) * #S ^ (2 * (6 + 19) + 6 + 3 + 1) * #S :=
        Nat.mul_le_mul_right _ hc
    _ ≤ 250 * #S ^ (2 * (6 + 19) + 6 + 3 + 1) * #S :=
        Nat.mul_le_mul_right _ (Nat.mul_le_mul_right _ hU)
    _ = 250 * #S ^ (2 * (6 + 19) + 6 + 3 + 2) := by ring

/-- The refresh's numbers at v1. Its front end spends `250` units over `E`: `233` for the light
front end (`laneUnits_v1`), `14` for `θ` and `3` for `λ⃗` (`laneRefreshUnits_v1`). That is within
the binding route's budget of `255`, so `bindStepError 250 < 2^{−120}`, the threshold
`v1BindThreshold 250` is below `3/2^{121}` and `2 + τM < 365` (`v1_bindThreshold_le`). Over
`|S| = q²`, `250/q²` is below `2^{−120}` and `256/q²` is above it. At `T = 128`, an accumulator
refreshed every `65` folds reaches at most `(14 + 1 + 64) T = 10,112 < 2^{14}`, which `14` children
with digits in `{−1, 0, 1}` hold, and a node's Module-SIS bound is
`8T(2^{14} − 1 + 64T) = 25,164,800`, against today's chain bound `16,777,216`. -/
def V1LaneRefreshArithmetic : Prop :=
  let q2 : ℚ := ((2 ^ 64 - 59 : ℕ) : ℚ) ^ 2
  laneUnits 6 19 2 7 + 14 + 3 = 250 ∧ laneUnits 6 19 2 7 + 14 + 3 ≤ 255 ∧
    Params.v1.bindStepError 250 < 1 / 2 ^ 120 ∧ Params.v1BindThreshold 250 < 3 / 2 ^ 121 ∧
    2 + Params.v1BindThreshold 250 * Params.v1BindCap < 365 ∧
    250 / q2 < 1 / 2 ^ 120 ∧ 1 / 2 ^ 120 < 256 / q2 ∧
    Params.v1.T = 128 ∧ (14 + 1 + 64) * Params.v1.T = 10112 ∧ 10112 < 2 ^ 14 ∧
    8 * Params.v1.T * (2 ^ 14 - 1 + 64 * Params.v1.T) = 25164800 ∧
    Params.v1.chainMSIS = 16777216

theorem v1LaneRefreshArithmetic : V1LaneRefreshArithmetic := by
  have hb := v1_bindThreshold_le (U := 250) (by norm_num)
  refine ⟨laneRefreshUnits_v1.1, by rw [laneRefreshUnits_v1.1]; norm_num, ?_, hb.2.2.1, hb.2.2.2,
    by norm_num, by norm_num, by decide, by decide, by norm_num, by decide, by decide⟩
  linarith [hb.2.1]

/-! ## Axiom audit: the targets and every library theorem of the refresh on the lane cube -/

#audit_axioms ProtogaLattice.Tests.LaneRefresh.v1LaneRefreshCount
#audit_axioms ProtogaLattice.Tests.LaneRefresh.v1LaneRefreshArithmetic
#audit_axioms ProtogaLattice.Protocols.sum_childSlack
#audit_axioms ProtogaLattice.Protocols.laneVal_sum
#audit_axioms ProtogaLattice.Protocols.laneVal_recomb
#audit_axioms ProtogaLattice.Protocols.readCf_sum
#audit_axioms ProtogaLattice.Protocols.laneReads_recomb
#audit_axioms ProtogaLattice.Protocols.degreeOf_laneRefreshQ_le
#audit_axioms ProtogaLattice.Protocols.cubeSum_laneRefreshQ
#audit_axioms ProtogaLattice.Protocols.eval_laneRefreshQ
#audit_axioms ProtogaLattice.Protocols.cubeSum_laneRefreshQ_of_valid
#audit_axioms ProtogaLattice.Protocols.card_refreshFrontPaths
#audit_axioms ProtogaLattice.Protocols.card_refreshPaths
#audit_axioms ProtogaLattice.Protocols.laneRefreshUnits_v1
#audit_axioms ProtogaLattice.Protocols.batch_sumcheck_count
#audit_axioms ProtogaLattice.Protocols.lane_ccsAcc_count
#audit_axioms ProtogaLattice.Protocols.laneRefresh_countQ
#audit_axioms ProtogaLattice.Protocols.laneRefresh_count

end ProtogaLattice.Tests.LaneRefresh
