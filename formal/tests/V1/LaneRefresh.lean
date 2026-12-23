import ProtogaLattice.Proofs.Folding.Lane.Refresh
import ProtogaLattice.Proofs.Folding.Lane.RefreshStep
import ProtogaLattice.Spec.Parameters.LaneSecurity
import ProtogaLattice.Foundations.Norms.BasisDigits
import tests.Meta.AxiomAudit

/-!
# The refresh step on v1's lane cube: counted, complete and extractable

Decision record: `paper/decisions/DR-020-refresh.md`, on DR-030's lane cube with DR-027's stacked
claims, at radix `3` with balanced digits in `{−1, 0, 1}` (`b = 2`). Each `def … : Prop` states
one claim, and the `theorem` after it proves it from the library.

* `V1LaneRefreshCount`: at v1's instance on `2^19` positions, with `10` children and any CCS of
  degree at most `7`, a refresh prover is accepted with claims exact for fixed openings that fail
  `LaneRefreshValid` on at most `246/q²` of the paths (`Protocols.laneRefresh_count`).
* `V1LaneRefreshArithmetic`: the units at `10` and at `9` children, `246` and `245`, within the
  binding route's budget of `255`; the parent's bound `∑_{j < K} 3^j = (3^K − 1)/2`, `29,524` and
  `9,841`; the step's output bound `(K + 1) T` at `T = 128`, `1,408` and `1,280`; the bound after
  `64` more folds, `9,600` and `9,472`, each within its parent's bound; and the break's
  Module-SIS norm `8 T γ` at the step's own output bound, `1,441,792` and `1,310,720`.
* `V1LaneRefreshStepComplete`: for any number `K ≥ 1` of children, a parent witness of norm at most
  `∑_{j < K} 3^j` in `LaneAccRel` splits into `K` children of norm at most `1`, and the honest
  prover on them is accepted at every tuple with `c ∈ C^{K+1}` at output bound `(K + 1) T`
  (`Protocols.laneRefresh_step_complete`).
* `V1LaneRefreshStepTreeSS`: the step is special sound on trees with a star below every node
  (`Protocols.laneRefresh_step_tree_extract`): every break is `0` or a solution of `MSIS_{8Tγ}`,
  and if every break is `0` the fresh opening is in `CCSFreshRelLane` with bound `1` and the parent
  `∑_j 3^j w̄_j` is in `LaneAccRel` with bound `∑_{j < K} 3^j`, whatever `γ` is.
-/

namespace ProtogaLattice.Tests.LaneRefresh

open Finset Fintype ProtogaLattice.Math ProtogaLattice.Relations ProtogaLattice.RoK
  ProtogaLattice.Protocols ProtogaLattice.Params

universe u

/-! ## The front end on fixed openings -/

open Classical in
/-- The refresh front end at v1's instance, on fixed openings: `negaCoeffRep q 64`,
`negaCtTwist E 64` and `negaRingTwist q 64`, `64` coefficient slots on `ℓ₀ = 6`, `2^19` positions,
`b = 2`, `ν = 2` rows with `t = 1`, `λ⃗ ∈ E^3`, `10` children at radix `3`, any extension `E` with
a basis of size `2`, any sampling set `S ⊆ E` of size `q²` and any CCS of degree at most `7`. If
`LaneRefreshValid` at the accumulator's linear equation fails for the fresh opening `w_f` and the
children `w_j`, every prover is accepted with claims exact for them on at most `246/q²` of the
paths `(α, β_lo, θ, γ, r', λ⃗)`. -/
def V1LaneRefreshCount : Prop :=
  ∀ (q : ℕ) [Fact q.Prime] (E : Type u) [Field E] [Algebra (ZMod q) E]
    (bE : Module.Basis (Fin 2) (ZMod q) E) (S : Finset E) (ℓz n' s κ : ℕ)
    (idx : (Fin 6 → Bool) ≃ Fin 64) (pos : (Fin 19 → Bool) ≃ Fin n') (lay : Layout q ℓz n' 64)
    (bits : Fin (s + 2) ↪ (Fin 3 → Bool)) (cs : FieldCCS (ZMod q) (6 + 19) ℓz s)
    (P : Finset (Fin ℓz → Bool)) (x : (Fin ℓz → Bool) → ZMod q)
    (inst : StackAccInst (NegaQ q 64) E κ (6 + 19) s 64 2 1)
    (pr : RefreshProver (NegaQ q 64) E 6 (6 + 19) 3 (s + 2) 2 10) (wf : Fin n' → NegaQ q 64)
    (w : Fin 10 → Fin n' → NegaQ q 64),
    #S = (2 ^ 64 - 59) ^ 2 → cs.degree ≤ 7 →
    ¬ LaneRefreshValid (negaCoeffRep q 64) idx bE (negaRingTwist q 64) pos lay 3 2 cs P x
      (inst.toLin bE (negaRingTwist q 64)) wf w →
    #{π ∈ refreshPaths S 6 (6 + 19) 3 |
        pr.LaneAccepts (negaCoeffRep q 64) (negaCtTwist E 64) idx bE (negaRingTwist q 64) bits 3 2
          cs P x inst π ∧
        pr.LaneExact (negaCoeffRep q 64) (negaCtTwist E 64) idx bE (negaRingTwist q 64) pos lay
          bits cs P inst wf w π} * (2 ^ 64 - 59) ^ 2 ≤
      246 * #(refreshPaths S 6 (6 + 19) 3)

open Classical in
theorem v1LaneRefreshCount : V1LaneRefreshCount.{u} := by
  intro q _ E _ _ bE S ℓz n' s κ idx pos lay bits cs P x inst pr wf w hS hdeg hv
  have hc := laneRefresh_count (negaCoeffRep q 64) (negaCtTwist E 64) idx bE (negaRingTwist q 64)
    pos lay bits 3 (by norm_num : 0 < 10) (b := 2) (by norm_num) le_rfl S cs P x inst pr hv
  have hU : laneUnits 6 19 2 cs.degree + 10 + 3 ≤ 246 := by
    unfold laneUnits
    have : max (2 * 2) (cs.degree + 1) ≤ 8 := max_le (by norm_num) (by omega)
    nlinarith
  rw [card_refreshPaths, ← hS]
  calc _ ≤ (laneUnits 6 19 2 cs.degree + 10 + 3) * #S ^ (2 * (6 + 19) + 6 + 3 + 1) * #S :=
        Nat.mul_le_mul_right _ hc
    _ ≤ 246 * #S ^ (2 * (6 + 19) + 6 + 3 + 1) * #S :=
        Nat.mul_le_mul_right _ (Nat.mul_le_mul_right _ hU)
    _ = 246 * #S ^ (2 * (6 + 19) + 6 + 3 + 2) := by ring

/-- The refresh's numbers at v1, for `10` children and for `9`. Its front end spends `246` or `245`
units over `E`: `233` for the light front end (`laneUnits_v1`), `K` for `θ` and `3` for `λ⃗`
(`laneRefreshUnits_v1`). Both are within the binding route's budget of `255`, so
`bindStepError 246 < 2^{−120}` and the threshold `v1BindThreshold 246` is below `3/2^{121}`
(`v1_bindThreshold_le`); over `|S| = q²`, `246/q²` is below `2^{−120}`. With digits in
`{−1, 0, 1}` at radix `3`, the parent's bound is `∑_{j < K} 3^j = (3^K − 1)/2`: `29,524` and
`9,841`. At `T = 128` the step's output bound is `(K + 1) T`: `1,408` and `1,280`. After `64` more
folds of one fresh input each the bound is `(K + 1 + 64) T`: `9,600` and `9,472`, each within its
parent's bound. A break at the step's own output bound has Module-SIS norm `8 T (K + 1) T`:
`1,441,792` and `1,310,720`. -/
def V1LaneRefreshArithmetic : Prop :=
  let q2 : ℚ := ((2 ^ 64 - 59 : ℕ) : ℚ) ^ 2
  laneUnits 6 19 2 7 + 10 + 3 = 246 ∧ laneUnits 6 19 2 7 + 9 + 3 = 245 ∧
    Params.v1.bindStepError 246 < 1 / 2 ^ 120 ∧ Params.v1BindThreshold 246 < 3 / 2 ^ 121 ∧
    246 / q2 < 1 / 2 ^ 120 ∧
    ∑ j ∈ range 10, 3 ^ j = 29524 ∧ 2 * 29524 + 1 = 3 ^ 10 ∧
    ∑ j ∈ range 9, 3 ^ j = 9841 ∧ 2 * 9841 + 1 = 3 ^ 9 ∧
    Params.nega64ChallengeSet.T = 128 ∧
    (10 + 1) * 128 = 1408 ∧ (9 + 1) * 128 = 1280 ∧
    (10 + 1 + 64) * 128 = 9600 ∧ 9600 ≤ 29524 ∧ (9 + 1 + 64) * 128 = 9472 ∧ 9472 ≤ 9841 ∧
    8 * 128 * 1408 = 1441792 ∧ 8 * 128 * 1280 = 1310720

theorem v1LaneRefreshArithmetic : V1LaneRefreshArithmetic := by
  have hb := v1_bindThreshold_le (U := 246) (by norm_num)
  refine ⟨laneRefreshUnits_v1.1, laneRefreshUnits_v1.2.2, by linarith [hb.2.1], hb.2.2.1,
    by norm_num, by decide, by decide, by decide, by decide, nega64ChallengeSet_T, by decide,
    by decide, by decide, by decide, by decide, by decide, by decide, by decide⟩

/-! ## Completeness of the step -/

/-- v1's refresh step is complete for any number `K ≥ 1` of children at radix `3`. v1's instance:
the ring `F_q[X]/(X^64 + 1)` over any prime `q` with its coefficient norm, the twists
`negaCtTwist E 64` and `negaRingTwist q 64`, `64` coefficient slots, `b = 2`, `ν = 2` rows with
`t = 1`, and any extension `E` with a basis of size `2`. Take a parent witness `w` in `LaneAccRel`
with bound `∑_{j < K} 3^j = (3^K − 1)/2` and a fresh witness `w_f` in `CCSFreshRelLane` with
bound `1`. There are children `w_j` of norm at most `1` with `∑_j 3^j w_j = w` such that the honest
prover on them is accepted at every tuple with `c ∈ C^{K+1}` at output bound `(K + 1) T`, its
output witness is `∑_i c_i w_i` over the fresh witness and the children, and the output
accumulator is in `LaneAccRel` with that bound and has `e* = 0`. -/
def V1LaneRefreshStepComplete : Prop :=
  ∀ (q : ℕ) [Fact q.Prime] (E : Type u) [Field E] [Algebra (ZMod q) E]
    (bE : Module.Basis (Fin 2) (ZMod q) E) (K ℓ₁ ℓz ℓ₂ n' s κ : ℕ)
    (idx : (Fin 6 → Bool) ≃ Fin 64) (pos : (Fin ℓ₁ → Bool) ≃ Fin n') (lay : Layout q ℓz n' 64)
    (bits : Fin (s + 2) ↪ (Fin ℓ₂ → Bool)) (cs : FieldCCS (ZMod q) (6 + ℓ₁) ℓz s)
    (P : Finset (Fin ℓz → Bool)) (x : (Fin ℓz → Bool) → ZMod q)
    (Ch : ChallengeSet (negaNorm q 64)) (A : Matrix (Fin κ) (Fin n') (NegaQ q 64))
    (inst : StackAccInst (NegaQ q 64) E κ (6 + ℓ₁) s 64 2 1) (cmf : Fin κ → NegaQ q 64)
    (w wf : Fin n' → NegaQ q 64),
    0 < K →
    LaneAccRel bE (negaRingTwist q 64) pos lay (negaNorm q 64) A (cs.priv P)
      (∑ j ∈ range K, 3 ^ j) inst w →
    CCSFreshRelLane (negaCoeffRep q 64) (negaNorm q 64) A lay cs P x 1 cmf wf →
    ∃ ws : Fin K → Fin n' → NegaQ q 64, recomb 3 ws = w ∧
      (∀ j, (negaNorm q 64).vecNorm (ws j) ≤ 1) ∧
      ∀ y : LaneRefreshTuple (NegaQ q 64) E 6 (6 + ℓ₁) ℓ₂ K, (∀ i, y.2.2.2 i ∈ Ch.C) →
        let pr := laneRefreshStepHonest (negaCoeffRep q 64) (negaCtTwist E 64) idx bE
          (negaRingTwist q 64) pos lay bits 3 2 A cs P x inst cmf wf ws
        LaneRefreshStepAccepts (negaCoeffRep q 64) (negaCtTwist E 64) idx bE (negaRingTwist q 64)
            pos lay bits 3 (negaNorm q 64) A 2 ((K + 1) * Ch.T) cs P x inst cmf pr y ∧
          laneRefreshStepWit pr y =
            ∑ i, y.2.2.2 i • (Fin.cons wf ws : Fin (K + 1) → Fin n' → NegaQ q 64) i ∧
          LaneAccRel bE (negaRingTwist q 64) pos lay (negaNorm q 64) A (cs.priv P)
            ((K + 1) * Ch.T)
            (laneRefreshStepOut (negaCoeffRep q 64) (negaCtTwist E 64) idx bE (negaRingTwist q 64)
              bits inst cmf pr y) (laneRefreshStepWit pr y) ∧
          (laneRefreshStepOut (negaCoeffRep q 64) (negaCtTwist E 64) idx bE (negaRingTwist q 64)
            bits inst cmf pr y).e = 0

theorem v1LaneRefreshStepComplete : V1LaneRefreshStepComplete.{u} := by
  intro q _ E _ _ bE K ℓ₁ ℓz ℓ₂ n' s κ idx pos lay bits cs P x Ch A inst cmf w wf hK hacc hfresh
  obtain ⟨ws, hrec, hn⟩ := exists_vec_balancedDigits_basis (b := Nega.basis (ZMod q) 64)
    (Bs := 3) (Bd := 1) (s := K) (by decide) (by decide) hacc.2.1 (one_mul _).ge
  have hrec' : recomb 3 ws = w := hrec
  refine ⟨ws, hrec', hn, fun y hy => ?_⟩
  obtain ⟨h1, h2, h3, -, h5⟩ := laneRefresh_step_complete (cr := negaCoeffRep q 64)
    (ctw := negaCtTwist E 64) (idx := idx) (bE := bE) (rt := negaRingTwist q 64) (pos := pos)
    (lay := lay) (bits := bits) (d := 3) negaNorm_norm_le_iff (b := 2) (by norm_num) le_rfl hK Ch
    A cs P x inst (cmf := cmf) (wf := wf) (ws := ws) (by rw [hrec']; exact hacc) hn hfresh y hy
  have e : (K + 1) * Ch.T * (2 - 1) = (K + 1) * Ch.T := by norm_num
  rw [e] at h1 h3
  exact ⟨h1, h2, h3, h5⟩

/-! ## Special soundness on trees -/

open Classical in
/-- v1's refresh step is special sound on trees (`Protocols.laneRefresh_step_tree_extract`), for
any number `K ≥ 1` of children at radix `3` and a CCS of degree at most `7` whose rows are the
`2^{6 + ℓ₁}` lanes. The arities: `2` for each of the `6 + ℓ₁` coordinates of `α` and the `6` of
`β_lo`, `K + 1` for `θ`, `3` for `γ`, `max(2b, deg + 1) + 1 = 9` for every round, `2` for each
coordinate of `λ⃗`, then `1` for `σ`, `2` for `δ` and `α_f`, and at every node a star in `C^{K+1}`,
which has `K + 2` leaves. v1's instance is that of `V1LaneRefreshStepComplete`, with any
deterministic prover. If the step accepts at every leaf with output bound `γ` and the openings
`w̄` are extracted at a node `z₀`, the break of every input at every node is `0` or a solution of
`MSIS_{8Tγ}`, and if every break is `0`, `w̄_0` is a fresh witness in `CCSFreshRelLane` with bound
`1` and the parent `∑_j 3^j w̄_{j+1}` is in `LaneAccRel` at the input's carried point and
multipliers with bound `∑_{j < K} 3^j = (3^K − 1)/2`, whatever `γ` is. -/
def V1LaneRefreshStepTreeSS : Prop :=
  ∀ (q : ℕ) [Fact q.Prime] (E : Type u) [Field E] [Algebra (ZMod q) E]
    (bE : Module.Basis (Fin 2) (ZMod q) E) (K ℓ₁ ℓz ℓ₂ n' s κ γ : ℕ)
    (idx : (Fin 6 → Bool) ≃ Fin 64) (pos : (Fin ℓ₁ → Bool) ≃ Fin n') (lay : Layout q ℓz n' 64)
    (bits : Fin (s + 2) ↪ (Fin ℓ₂ → Bool)) (cs : FieldCCS (ZMod q) (6 + ℓ₁) ℓz s)
    (P : Finset (Fin ℓz → Bool)) (x : (Fin ℓz → Bool) → ZMod q)
    (Ch : ChallengeSet (negaNorm q 64)) (A : Matrix (Fin κ) (Fin n') (NegaQ q 64))
    (inst : StackAccInst (NegaQ q 64) E κ (6 + ℓ₁) s 64 2 1) (cmf : Fin κ → NegaQ q 64)
    (pr : LaneRefreshStepProver (NegaQ q 64) E 6 (6 + ℓ₁) ℓ₂ (s + 2) 2 n' 1 κ K)
    (Tα : ChallengeTree E (6 + ℓ₁)) (Tβ : (Fin (6 + ℓ₁) → E) → ChallengeTree E 6)
    (Sθ : (Fin (6 + ℓ₁) → E) → (Fin 6 → E) → Finset E)
    (Sγ : (Fin (6 + ℓ₁) → E) → (Fin 6 → E) → E → Finset E)
    (Tr : (Fin (6 + ℓ₁) → E) → (Fin 6 → E) → E → E → ChallengeTree E (6 + ℓ₁))
    (Tlam : RefreshFrontPath E 6 (6 + ℓ₁) → ChallengeTree E ℓ₂)
    (Sσ : RefreshPath E 6 (6 + ℓ₁) ℓ₂ → Finset (NegaQ q 64))
    (Sδ : RefreshPath E 6 (6 + ℓ₁) ℓ₂ × NegaQ q 64 → Finset (NegaQ q 64))
    (Sα : RefreshPath E 6 (6 + ℓ₁) ℓ₂ × NegaQ q 64 → NegaQ q 64 → Finset (NegaQ q 64))
    (cb ca : (RefreshPath E 6 (6 + ℓ₁) ℓ₂ × NegaQ q 64) × NegaQ q 64 × NegaQ q 64 →
      Fin (K + 1) → NegaQ q 64),
    0 < K → cs.degree ≤ 7 → (∀ i pre, 2 ≤ #(Tα i pre)) → (∀ α i pre, 2 ≤ #(Tβ α i pre)) →
    (∀ α βlo, K + 1 ≤ #(Sθ α βlo)) → (∀ α βlo θ, 3 ≤ #(Sγ α βlo θ)) →
    (∀ α βlo θ γ' i pre, 9 ≤ #(Tr α βlo θ γ' i pre)) → (∀ ρ i pre, 2 ≤ #(Tlam ρ i pre)) →
    let Γ := refreshTree Tα Tβ Sθ Sγ Tr Tlam
    (∀ π ∈ Γ, (Sσ π).Nonempty) →
    (∀ π ∈ Γ, ∀ σ ∈ Sσ π, Sδ (π, σ) ⊆ Ch.C ∧ 2 ≤ #(Sδ (π, σ))) →
    (∀ π ∈ Γ, ∀ σ ∈ Sσ π, ∀ δ ∈ Sδ (π, σ), Sα (π, σ) δ ⊆ Ch.C ∧ 2 ≤ #(Sα (π, σ) δ)) →
    (∀ z, LaneRefreshNode Γ Sσ Sδ Sα z → ∀ i, cb z i ∈ Ch.C ∧ ca z i ∈ Ch.C ∧ cb z i ≠ ca z i) →
    (∀ y, LaneRefreshLeaf Γ Sσ Sδ Sα cb ca y → LaneRefreshStepAccepts (negaCoeffRep q 64)
      (negaCtTwist E 64) idx bE (negaRingTwist q 64) pos lay bits 3 (negaNorm q 64) A 2 γ cs P x
      inst cmf pr y) →
    ∀ z₀, LaneRefreshNode Γ Sσ Sδ Sα z₀ →
      (∀ z, LaneRefreshNode Γ Sσ Sδ Sα z → ∀ i,
          starCollision pr.fold z₀ (cb z₀) (ca z₀) z (cb z) (ca z) i = 0 ∨
            IsMSISSolution (negaNorm q 64) A (8 * Ch.T * γ)
              (starCollision pr.fold z₀ (cb z₀) (ca z₀) z (cb z) (ca z) i)) ∧
        ((∀ z, LaneRefreshNode Γ Sσ Sδ Sα z → ∀ i,
            starCollision pr.fold z₀ (cb z₀) (ca z₀) z (cb z) (ca z) i = 0) →
          CCSFreshRelLane (negaCoeffRep q 64) (negaNorm q 64) A lay cs P x 1 cmf
              (starExtract pr.fold z₀ (cb z₀) (ca z₀) 0) ∧
            LaneAccRel bE (negaRingTwist q 64) pos lay (negaNorm q 64) A (cs.priv P)
              (∑ j ∈ range K, 3 ^ j) inst
              (recomb 3 fun j => starExtract pr.fold z₀ (cb z₀) (ca z₀) j.succ))

theorem v1LaneRefreshStepTreeSS : V1LaneRefreshStepTreeSS.{u} := by
  intro q _ E _ _ bE K ℓ₁ ℓz ℓ₂ n' s κ γ idx pos lay bits cs P x Ch A inst cmf pr Tα Tβ Sθ Sγ Tr
    Tlam Sσ Sδ Sα cb ca hK hdeg hα hβ hθ hγ hr hlam Γ hSσ hSδ hSα hstar hacc z₀ h₀
  have hrr : ∀ α βlo θ γ' i pre, laneDeg (6 + ℓ₁) 2 cs.degree i < #(Tr α βlo θ γ' i pre) :=
    fun α βlo θ γ' i pre => lt_of_lt_of_le (by simp only [laneDeg]; omega) (hr α βlo θ γ' i pre)
  obtain ⟨hcoll, hvalid⟩ := laneRefresh_step_tree_extract (cr := negaCoeffRep q 64)
    (ctw := negaCtTwist E 64) (idx := idx) (bE := bE) (rt := negaRingTwist q 64) (pos := pos)
    (lay := lay) (bits := bits) (d := 3) negaNorm_norm_le_iff (b := 2) (by norm_num) le_rfl hK
    (show 2 ≤ 2 ^ 1 by norm_num) Ch A cs P x inst cmf pr
    (fun i pre => by have := hα i pre; omega) (fun α i pre => by have := hβ α i pre; omega)
    hθ hγ hrr (fun ρ i pre => by have := hlam ρ i pre; omega) hSσ hSδ hSα hstar hacc h₀
  refine ⟨hcoll, fun hzero => ?_⟩
  obtain ⟨h1, h2⟩ := hvalid hzero
  have e : (2 - 1) * ∑ j ∈ range K, 3 ^ j = ∑ j ∈ range K, 3 ^ j := by norm_num
  rw [e] at h2
  exact ⟨h1, h2⟩

end ProtogaLattice.Tests.LaneRefresh
