import ProtogaLattice.Spec.Parameters.Binding
import ProtogaLattice.Implementation.Folding.Stack.Nega
import ProtogaLattice.Proofs.Folding.Lane.Bind

/-!
# Knowledge errors and extraction for the interactive v1 lane fold
-/

namespace ProtogaLattice.Params.LaneSecurity

open Finset Fintype ProtogaLattice.Math ProtogaLattice.Relations ProtogaLattice.RoK ProtogaLattice.Protocols

universe v

/-- v1's step's AFK22 knowledge error at `2^19` positions, for the rounds of
`Params.v1.laneRoundList 19`: `2` for each of the `25` coordinates of `α` and the `6` of `β_lo`,
`3` for `γ`, `max(2b, deg + 1) + 1 = 9` for each of the `25` rounds, `2` for each of the `3`
coordinates of `λ⃗`, out of `|E| = q²`; then `σ`, `δ`, `α_f` and `c` of arity `2` out of
`|C| = 5^64`. As an exact rational,
`Er = 1 − (1 − 1/q²)^{31} (1 − 2/q²) (1 − 8/q²)^{25} (1 − 1/q²)^3 (1 − 1/5^64)^4`, between
`235/2^128` and `237/2^128`, below `2^{−120}`, at most ACK21's sum `236/q² + 4/5^64`. The tree
has `2^{38} · 3 · 9^{25}` leaves, between `2^{118}` and `2^{119}`. -/
def V1LaneKnowledgeErrors : Prop :=
  let q2 : ℚ := ((2 ^ 64 - 59 : ℕ) : ℚ) ^ 2
  let κm : ℚ := 1 - (1 - 1 / q2) ^ 31 * (1 - 2 / q2) * (1 - 8 / q2) ^ 25 *
    (1 - 1 / q2) ^ 3 * (1 - 1 / 5 ^ 64) ^ 4
  Params.v1.laneRoundList 19 = List.replicate 25 (2, (2 ^ 64 - 59) ^ 2) ++
      List.replicate 6 (2, (2 ^ 64 - 59) ^ 2) ++ [(3, (2 ^ 64 - 59) ^ 2)] ++
      List.replicate 25 (9, (2 ^ 64 - 59) ^ 2) ++ List.replicate 3 (2, (2 ^ 64 - 59) ^ 2) ++
      [(2, 5 ^ 64), (2, 5 ^ 64), (2, 5 ^ 64), (2, 5 ^ 64)] ∧
    RoK.knowledgeError (Params.v1.laneRoundList 19) = κm ∧ 235 / 2 ^ 128 < κm ∧
    κm < 237 / 2 ^ 128 ∧ κm < 1 / 2 ^ 120 ∧
    ((Params.v1.laneRoundList 19).map fun r => ((r.1 : ℚ) - 1) / r.2).sum =
      (laneUnits 6 19 2 7 + 3 : ℕ) / q2 + 4 / 5 ^ 64 ∧
    laneUnits 6 19 2 7 + 3 = 236 ∧ κm ≤ 236 / q2 + 4 / 5 ^ 64 ∧
    RoK.treeSize (Params.v1.laneRoundList 19) = 2 ^ 38 * 3 * 9 ^ 25 ∧
    2 ^ 118 < 2 ^ 38 * 3 * 9 ^ 25 ∧ 2 ^ 38 * 3 * 9 ^ 25 < 2 ^ 119

theorem v1LaneKnowledgeErrors : V1LaneKnowledgeErrors := by
  have hr : Params.v1.laneRoundList 19 = List.replicate 25 (2, (2 ^ 64 - 59) ^ 2) ++
      List.replicate 6 (2, (2 ^ 64 - 59) ^ 2) ++ [(3, (2 ^ 64 - 59) ^ 2)] ++
      List.replicate 25 (9, (2 ^ 64 - 59) ^ 2) ++ List.replicate 3 (2, (2 ^ 64 - 59) ^ 2) ++
      [(2, 5 ^ 64), (2, 5 ^ 64), (2, 5 ^ 64), (2, 5 ^ 64)] := by
    decide
  have harity : ∀ r ∈ Params.v1.laneRoundList 19, 1 ≤ r.1 ∧ r.1 ≤ r.2 := by
    rw [hr]
    intro r hr'
    simp only [List.mem_append, List.mem_replicate, List.mem_cons, List.not_mem_nil,
      or_false] at hr'
    rcases hr' with (((((⟨-, rfl⟩ | ⟨-, rfl⟩) | rfl) | ⟨-, rfl⟩) | ⟨-, rfl⟩) |
      rfl | rfl | rfl | rfl) <;> norm_num
  have he : RoK.knowledgeError (Params.v1.laneRoundList 19) =
      1 - (1 - 1 / ((2 ^ 64 - 59 : ℕ) : ℚ) ^ 2) ^ 31 * (1 - 2 / ((2 ^ 64 - 59 : ℕ) : ℚ) ^ 2) *
        (1 - 8 / ((2 ^ 64 - 59 : ℕ) : ℚ) ^ 2) ^ 25 *
        (1 - 1 / ((2 ^ 64 - 59 : ℕ) : ℚ) ^ 2) ^ 3 * (1 - 1 / 5 ^ 64) ^ 4 := by
    rw [hr]
    simp only [knowledgeError, List.map_append, List.map_replicate, List.prod_append,
      List.prod_replicate, List.map_cons, List.map_nil, List.prod_cons, List.prod_nil]
    norm_num
  have hs : ((Params.v1.laneRoundList 19).map fun r => ((r.1 : ℚ) - 1) / r.2).sum =
      ((laneUnits 6 19 2 7 + 3 : ℕ) : ℚ) / ((2 ^ 64 - 59 : ℕ) : ℚ) ^ 2 + 4 / 5 ^ 64 := by
    rw [hr, laneUnits_v1.1]
    simp only [List.map_append, List.map_replicate, List.sum_append, List.sum_replicate,
      List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, nsmul_eq_mul]
    norm_num
  have hle := (knowledgeError_le_sum _ harity).2
  rw [he, hs, laneUnits_v1.1] at hle
  refine ⟨hr, he, by norm_num, by norm_num, by norm_num, hs, by rw [laneUnits_v1.1],
    hle.trans_eq (by norm_num), ?_, by norm_num, by norm_num⟩
  rw [hr]
  simp only [treeSize, List.map_append, List.map_replicate, List.prod_append, List.prod_replicate,
    List.map_cons, List.map_nil, List.prod_cons, List.prod_nil]
  norm_num

/-- The circuit shapes v1's binding claim covers on the lane cube: `2^{ℓ₁}` elements with
`ℓ₁ ≤ 19`, and a front end of at most `255` units at the degree bound `deg`, `laneUnits` and one
for each of the `ℓ₂` coordinates of `λ⃗`, so that `ε_bind < 2^{−120}`. -/
def V1LaneBindShape (ℓ₁ ℓ₂ deg : ℕ) : Prop :=
  ℓ₁ ≤ 19 ∧ laneUnits 6 ℓ₁ 2 deg + ℓ₂ ≤ 255

open Classical in
/-- v1's concrete knowledge claim for its step on the lane cube, by the binding route
(`Protocols.lane_bind_extractor`), for every circuit shape within the `255`-unit budget
(`V1LaneBindShape`). v1's instance as in `V1LaneStepTreeSS`, a front-end sampling set `S ⊆ E`
with `|S| = q_1²` and a challenge set of `5^64` elements. With `U = laneUnits 6 ℓ₁ 2 deg + ℓ₂` and
the threshold `τ = v1BindThreshold U`, for every deterministic prover with accepted fraction `ε`
and the extractor capped at `M = 121 · 2^{121}`:

1. every output is valid openings (`LaneBindValid`) or a solution of `MSIS_{6Tγ}` on the key `A`;
2. the expected number of prover calls is at most `2 + τM`;
3. if `ε ≥ τ`, the extractor succeeds with probability at least `ε − τ`, with at most `5`
   expected prover calls. -/
def V1LaneBindKnowledge : Prop :=
  ∀ (q : ℕ) [Fact q.Prime] (E : Type v) [Field E] [Algebra (ZMod q) E]
    (bE : Module.Basis (Fin 2) (ZMod q) E) (S : Finset E) (n' κ γ ℓ₁ ℓz ℓ₂ s deg : ℕ)
    (idx : (Fin 6 → Bool) ≃ Fin 64) (pos : (Fin ℓ₁ → Bool) ≃ Fin n') (lay : Layout q ℓz n' 64)
    (bits : Fin (s + 2) ↪ (Fin ℓ₂ → Bool)) (cs : FieldCCS (ZMod q) (6 + ℓ₁) ℓz s)
    (P : Finset (Fin ℓz → Bool)) (x : (Fin ℓz → Bool) → ZMod q)
    (Ch : ChallengeSet (negaNorm q 64)) (A : Matrix (Fin κ) (Fin n') (NegaQ q 64))
    (inst : StackAccInst (NegaQ q 64) E κ (6 + ℓ₁) s 64 2 1) (cm1 : Fin κ → NegaQ q 64)
    (pr : StackStepProver (NegaQ q 64) E 6 (6 + ℓ₁) ℓ₂ (s + 2) 2 n' 1),
    #S = (2 ^ 64 - 59) ^ 2 → #Ch.C = 5 ^ 64 → cs.degree ≤ deg →
    V1LaneBindShape ℓ₁ ℓ₂ deg →
    let U := laneUnits 6 ℓ₁ 2 deg + ℓ₂
    let G := stackPaths S 6 (6 + ℓ₁) ℓ₂ ×ˢ Ch.C
    let Acc := LaneStepAccepts (negaCoeffRep q 64) (negaCtTwist E 64) idx bE (negaRingTwist q 64)
      pos lay bits (negaNorm q 64) A 2 γ cs P x inst cm1 pr
    let H : (StackPath E 6 (6 + ℓ₁) ℓ₂ × NegaQ q 64) × NegaQ q 64 × NegaQ q 64 → NegaQ q 64 →
        Prop := fun τ c => Acc (τ.1, τ.2.1, τ.2.2, c)
    let Ω₁ := gameCoins (G ×ˢ Ch.C ×ˢ Ch.C) Ch.C
    let X := stepTuples G Ch.C
    let Good : ((StackPath E 6 (6 + ℓ₁) ℓ₂ × NegaQ q 64) × NegaQ q 64 × NegaQ q 64) ×
        NegaQ q 64 × (Fin #Ch.C → NegaQ q 64) → Prop := fun ω₁ =>
      LaneBindValid (negaCoeffRep q 64) bE (negaRingTwist q 64) pos lay (negaNorm q 64) A cs P x
        2 γ Ch.T inst cm1 (bindExtract pr ω₁.1.1 ω₁.1.2.1 ω₁.1.2.2 ω₁.2.1 (gameSecond H ω₁))
    let Bad : ((StackPath E 6 (6 + ℓ₁) ℓ₂ × NegaQ q 64) × NegaQ q 64 × NegaQ q 64) ×
        NegaQ q 64 × (Fin #Ch.C → NegaQ q 64) →
        (StackPath E 6 (6 + ℓ₁) ℓ₂ × NegaQ q 64) × NegaQ q 64 × NegaQ q 64 × NegaQ q 64 → Prop :=
      fun ω₁ y => Acc y ∧ bindCollision pr ω₁.1.1 ω₁.1.2.1 ω₁.1.2.2 ω₁.2.1 (gameSecond H ω₁) y ≠ 0
    let Ω := Ω₁ ×ˢ piFinset fun _ : Fin Params.v1BindCap => X
    let ε : ℚ := (#{y ∈ X | Acc y} : ℚ) / #X
    let calls : ℚ :=
      ((∑ ω ∈ Ω, extractCost (GameWins H) (gameCost H) Good Bad ω : ℕ) : ℚ) / #Ω
    (∀ ω ∈ Ω, ExtractWins (GameWins H) Good Bad ω →
      Good ω.1 ∨ ∃ i, IsMSISSolution (negaNorm q 64) A (6 * Ch.T * γ)
        (bindCollision pr ω.1.1.1 ω.1.1.2.1 ω.1.1.2.2 ω.1.2.1 (gameSecond H ω.1) (ω.2 i))) ∧
      calls ≤ 2 + Params.v1BindThreshold U * Params.v1BindCap ∧
      (Params.v1BindThreshold U ≤ ε →
        ε - Params.v1BindThreshold U ≤
            (#{ω ∈ Ω | ExtractWins (GameWins H) Good Bad ω} : ℚ) / #Ω ∧
          calls ≤ 5)

open Classical in
theorem v1LaneBindKnowledge : V1LaneBindKnowledge.{v} := by
  rintro q _ E _ _ bE S n' κ γ ℓ₁ ℓz ℓ₂ s deg idx pos lay bits cs P x Ch A inst cm1 pr hS hC hdeg
    ⟨-, hU⟩
  intro U G Acc H Ω₁ X Good Bad Ω ε calls
  have hunits : laneUnits 6 ℓ₁ 2 cs.degree ≤ laneUnits 6 ℓ₁ 2 deg := by
    unfold laneUnits
    have : max (2 * 2) (cs.degree + 1) ≤ max (2 * 2) (deg + 1) := max_le_max le_rfl (by omega)
    have := Nat.mul_le_mul_right (6 + ℓ₁) this
    omega
  set εb : ℚ := ((2 + 1 : ℕ) : ℚ) / #Ch.C + ((laneUnits 6 ℓ₁ 2 cs.degree + ℓ₂ : ℕ) : ℚ) / #S
    with hεb
  obtain ⟨hout, hany, hfrac⟩ : (∀ ω ∈ Ω, ExtractWins (GameWins H) Good Bad ω →
      Good ω.1 ∨ ∃ i, IsMSISSolution (negaNorm q 64) A (6 * Ch.T * γ)
        (bindCollision pr ω.1.1.1 ω.1.1.2.1 ω.1.1.2.2 ω.1.2.1 (gameSecond H ω.1) (ω.2 i))) ∧
      calls ≤ 2 + ε * v1BindCap ∧
      (εb < ε → (ε - 1 / #Ch.C) * (1 - (1 - (ε - εb)) ^ v1BindCap) ≤
          (#{ω ∈ Ω | ExtractWins (GameWins H) Good Bad ω} : ℚ) / #Ω ∧
        calls ≤ 2 + ε / (ε - εb)) :=
    lane_bind_extractor (negaCoeffRep q 64) (negaCtTwist E 64) idx bE (negaRingTwist q 64) pos
      lay bits negaNorm_norm_le_iff (b := 2) (by norm_num) le_rfl (by norm_num) Ch S A cs P x inst
      cm1 pr γ v1BindCap
  obtain ⟨he1, he2, -, -⟩ := v1_bindThreshold_le (U := U) hU
  have hτ : v1BindThreshold U = v1.bindStepError U + 1 / 2 ^ 121 := rfl
  have hεb0 : 0 ≤ εb := by positivity
  have hεbe : εb ≤ v1.bindStepError U := by
    have hUle : laneUnits 6 ℓ₁ 2 cs.degree + ℓ₂ ≤ U := by
      show _ ≤ laneUnits 6 ℓ₁ 2 deg + ℓ₂
      omega
    rw [hεb, v1_bindStepError, hS, hC, v1Modulus_eq]
    have h1 : ((2 + 1 : ℕ) : ℚ) / ((5 ^ 64 : ℕ) : ℚ) ≤ 23 / 5 ^ 64 := by norm_num
    have h2 : ((laneUnits 6 ℓ₁ 2 cs.degree + ℓ₂ : ℕ) : ℚ) / (((2 ^ 64 - 59) ^ 2 : ℕ) : ℚ) ≤
        (U : ℚ) / ((2 ^ 64 - 59 : ℕ) : ℚ) ^ 2 := by
      rw [Nat.cast_pow]
      exact div_le_div_of_nonneg_right (by exact_mod_cast hUle) (by positivity)
    linarith
  have hMpos : (0 : ℚ) ≤ v1BindCap := by positivity
  have hτM : (121 : ℚ) ≤ v1BindThreshold U * v1BindCap := by
    have hM : (121 : ℚ) ≤ (1 / 2 ^ 121) * v1BindCap := by norm_num [v1BindCap]
    have := mul_le_mul_of_nonneg_right (show (1 : ℚ) / 2 ^ 121 ≤ v1BindThreshold U by
      rw [hτ]; linarith [show (0 : ℚ) < 1 / 5 ^ 64 by positivity]) hMpos
    linarith
  have hlarge : v1BindThreshold U ≤ ε →
      ε - v1BindThreshold U ≤ (#{ω ∈ Ω | ExtractWins (GameWins H) Good Bad ω} : ℚ) / #Ω ∧
        calls ≤ 5 := by
    intro hε
    rw [hτ] at hε
    have hε1 : ε ≤ 1 := div_le_one_of_le₀ (by exact_mod_cast card_filter_le _ _)
      (Nat.cast_nonneg _)
    have hgt : εb < ε := by
      have : (0 : ℚ) < 1 / 2 ^ 121 := by positivity
      linarith
    obtain ⟨hsucc, hcost⟩ := hfrac hgt
    refine ⟨?_, ?_⟩
    · calc ε - v1BindThreshold U
          ≤ (ε - 1 / 5 ^ 64) * (1 - (1 - (ε - εb)) ^ v1BindCap) := by
            rw [hτ]
            exact bind_success_of he1 hεb0 hεbe hε hε1
        _ = (ε - 1 / #Ch.C) * (1 - (1 - (ε - εb)) ^ v1BindCap) := by
            rw [hC]; push_cast; ring
        _ ≤ _ := hsucc
    · calc calls ≤ 2 + ε / (ε - εb) := hcost
        _ ≤ 5 := bindCost_large (e₀ := 1 / 2 ^ 121) (by positivity) (by linarith) (by linarith)
  refine ⟨hout, ?_, hlarge⟩
  by_cases hε : v1BindThreshold U ≤ ε
  · exact (hlarge hε).2.trans (by linarith)
  · push Not at hε
    refine hany.trans ?_
    have := mul_le_mul_of_nonneg_right hε.le hMpos
    linarith

end ProtogaLattice.Params.LaneSecurity
