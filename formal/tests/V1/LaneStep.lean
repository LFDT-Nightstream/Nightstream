import ProtogaLattice.Spec.Parameters.LaneSecurity
import ProtogaLattice.Spec.Folding.Lane.Schedule
import tests.Meta.AxiomAudit
import tests.V1.Binding

/-!
# DR-030: v1's step on the lane cube, its knowledge error, its trees and its binding route

Decision record: `paper/decisions/DR-030-hybrid-encoding.md`, sections 3 and 4. v1's step is
DR-027's stacked light step with the CCS's rows on the lane cube and every claim read through `ct`
(`Spec.Folding.Lane.Step`), at steps of `2^19` positions. Each `def … : Prop` states one claim, and
the `theorem` after it proves it from the library.

* `V1LaneKnowledgeErrors`: AFK22's knowledge error for the rounds of
  `Params.v1.laneRoundList 19`, the arities of `Protocols.lane_step_tree_extract` at `2^19`
  positions: `236` units over `|E| = q²`, the front end's `233` (`Protocols.laneUnits_v1`) and `3`
  for `λ⃗`, and `4` over `|C| = 5^64`. It lies between `235/2^128` and `237/2^128`, so below
  DR-012's `2^{−120}`, about `2^{−120.12}`. The tree has `2^{38} · 3 · 9^{25}` leaves, between
  `2^{118}` and `2^{119}`.
* `V1LaneStepTreeSS`: the step is special sound on trees of those arities at v1's instance, for
  any layout and any CCS of degree at most `7` whose rows are the lane cube's points.
* `V1LaneBindArithmetic`: the binding route's fraction `3/5^64 + 236/q²`, between `2^{−121}` and
  `2^{−120}`, and its threshold `τ = 236/q² + 23/5^64 + 2^{−121}` below `3/2^{121}` with
  `2 + τM < 365` for the cap `M = 121 · 2^{121}`: `236` units are within DR-027's budget of `255`.
* `V1LaneBindKnowledge`: v1's concrete knowledge claim for the step by the binding route
  (`Protocols.lane_bind_extractor`), for every shape within the budget (`V1LaneBindShape`).
-/

namespace ProtogaLattice.Tests.LaneStep

open Finset Fintype ProtogaLattice.Math ProtogaLattice.Relations ProtogaLattice.RoK
  ProtogaLattice.Protocols ProtogaLattice.Params

universe u v

/-! ## The knowledge error -/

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

theorem v1LaneKnowledgeErrors : V1LaneKnowledgeErrors :=
  Params.LaneSecurity.v1LaneKnowledgeErrors

/-! ## Special soundness on trees -/

open Classical in
/-- v1's step on the lane cube is special sound on trees (`Protocols.lane_step_tree_extract`), for
a CCS of degree at most `7` (DR-026) whose rows are the `2^{6 + ℓ₁}` lanes, with columns
`{0,1}^{ℓz}`, `s` matrices, a layout `lay`, and its `s + 2` readings at the points
`bits : Fin (s + 2) ↪ {0,1}^{ℓ₂}`. The arities are those of `Params.v1.laneRoundList`: `2` for
each of the `6 + ℓ₁` coordinates of `α` and the `6` of `β_lo`, `3` for `γ`,
`max(2b, deg + 1) + 1 = 9` for every round, `2` for each coordinate of `λ⃗`, then `2` for `σ`,
`δ`, `α_f` and `c`. v1's instance: the ring `F_q[X]/(X^64 + 1)` over any prime `q`, the twists
`negaCtTwist E 64` and `negaRingTwist q 64`, `64` coefficient slots, `b = 2`, `ν = 2` rows with
`t = 1`, any extension `E` with a basis of size `2`, and any deterministic prover. If the step
accepts at every leaf of such a tree and the openings `w̄` are extracted at two leaves that differ
only in `c`, the break at every leaf is `0` or a solution of `MSIS_{6Tγ}`, and if every break is
`0`, `w̄_1` is a fresh witness in `CCSFreshRelLane` with bound `1` and `w̄_0` is in `LaneAccRel` at
the input's carried point and multipliers with bound `γ + T`. -/
def V1LaneStepTreeSS : Prop :=
  (Params.v1.laneRoundList 19).map Prod.fst =
      List.replicate 25 2 ++ List.replicate 6 2 ++ [3] ++ List.replicate 25 9 ++
        List.replicate 3 2 ++ [2, 2, 2, 2] ∧
  ∀ (q : ℕ) [Fact q.Prime] (E : Type u) [Field E] [Algebra (ZMod q) E]
    (bE : Module.Basis (Fin 2) (ZMod q) E) (ℓ₁ ℓz ℓ₂ n' s κ γ : ℕ)
    (idx : (Fin 6 → Bool) ≃ Fin 64) (pos : (Fin ℓ₁ → Bool) ≃ Fin n') (lay : Layout q ℓz n' 64)
    (bits : Fin (s + 2) ↪ (Fin ℓ₂ → Bool)) (cs : FieldCCS (ZMod q) (6 + ℓ₁) ℓz s)
    (P : Finset (Fin ℓz → Bool)) (x : (Fin ℓz → Bool) → ZMod q)
    (Ch : ChallengeSet (negaNorm q 64)) (A : Matrix (Fin κ) (Fin n') (NegaQ q 64))
    (inst : StackAccInst (NegaQ q 64) E κ (6 + ℓ₁) s 64 2 1) (cm1 : Fin κ → NegaQ q 64)
    (pr : StackStepProver (NegaQ q 64) E 6 (6 + ℓ₁) ℓ₂ (s + 2) 2 n' 1)
    (Tα : ChallengeTree E (6 + ℓ₁)) (Tβ : (Fin (6 + ℓ₁) → E) → ChallengeTree E 6)
    (Sγ : (Fin (6 + ℓ₁) → E) → (Fin 6 → E) → Finset E)
    (Tr : (Fin (6 + ℓ₁) → E) → (Fin 6 → E) → E → ChallengeTree E (6 + ℓ₁))
    (Tlam : MergedPath E 6 (6 + ℓ₁) → ChallengeTree E ℓ₂)
    (Sσ : StackPath E 6 (6 + ℓ₁) ℓ₂ → Finset (NegaQ q 64))
    (Sδ : StackPath E 6 (6 + ℓ₁) ℓ₂ × NegaQ q 64 → Finset (NegaQ q 64))
    (Sα : StackPath E 6 (6 + ℓ₁) ℓ₂ × NegaQ q 64 → NegaQ q 64 → Finset (NegaQ q 64))
    (Sc : StackPath E 6 (6 + ℓ₁) ℓ₂ × NegaQ q 64 → NegaQ q 64 → NegaQ q 64 →
      Finset (NegaQ q 64)),
    cs.degree ≤ 7 → (∀ i pre, 2 ≤ #(Tα i pre)) → (∀ α i pre, 2 ≤ #(Tβ α i pre)) →
    (∀ α βlo, 3 ≤ #(Sγ α βlo)) → (∀ α βlo γ' i pre, 9 ≤ #(Tr α βlo γ' i pre)) →
    (∀ ρ i pre, 2 ≤ #(Tlam ρ i pre)) →
    let Γ := stackTree Tα Tβ Sγ Tr Tlam
    (∀ π ∈ Γ, Sσ π ⊆ Ch.C ∧ 2 ≤ #(Sσ π)) →
    let Γ' := stackSTree Γ Sσ
    (∀ τ ∈ Γ', Sδ τ ⊆ Ch.C ∧ 2 ≤ #(Sδ τ)) →
    (∀ τ ∈ Γ', ∀ δ ∈ Sδ τ, Sα τ δ ⊆ Ch.C ∧ 2 ≤ #(Sα τ δ)) →
    (∀ τ ∈ Γ', ∀ δ ∈ Sδ τ, ∀ α ∈ Sα τ δ, Sc τ δ α ⊆ Ch.C ∧ 2 ≤ #(Sc τ δ α)) →
    (∀ y, StepTreeLeaf Γ' Sδ Sα Sc y → LaneStepAccepts (negaCoeffRep q 64) (negaCtTwist E 64)
      idx bE (negaRingTwist q 64) pos lay bits (negaNorm q 64) A 2 γ cs P x inst cm1 pr y) →
    ∀ τ₀ δ₀ α₀ c c', StepTreeLeaf Γ' Sδ Sα Sc (τ₀, δ₀, α₀, c) →
      StepTreeLeaf Γ' Sδ Sα Sc (τ₀, δ₀, α₀, c') → c ≠ c' →
      (∀ y, StepTreeLeaf Γ' Sδ Sα Sc y → bindCollision pr τ₀ δ₀ α₀ c c' y = 0 ∨
          IsMSISSolution (negaNorm q 64) A (6 * Ch.T * γ) (bindCollision pr τ₀ δ₀ α₀ c c' y)) ∧
        ((∀ y, StepTreeLeaf Γ' Sδ Sα Sc y → bindCollision pr τ₀ δ₀ α₀ c c' y = 0) →
          CCSFreshRelLane (negaCoeffRep q 64) (negaNorm q 64) A lay cs P x 1 cm1
              (bindExtract pr τ₀ δ₀ α₀ c c' 1) ∧
            LaneAccRel bE (negaRingTwist q 64) pos lay (negaNorm q 64) A (cs.priv P) (γ + Ch.T)
              inst (bindExtract pr τ₀ δ₀ α₀ c c' 0))

theorem v1LaneStepTreeSS : V1LaneStepTreeSS.{u} := by
  refine ⟨by decide, ?_⟩
  intro q _ E _ _ bE ℓ₁ ℓz ℓ₂ n' s κ γ idx pos lay bits cs P x Ch A inst cm1 pr Tα Tβ Sγ Tr Tlam
    Sσ Sδ Sα Sc hdeg hα hβ hγ hr hlam Γ hSσ Γ' hSδ hSα hSc hacc τ₀ δ₀ α₀ c c' h₀ h₀' hne
  have hrr : ∀ α βlo γ' i pre, laneDeg (6 + ℓ₁) 2 cs.degree i < #(Tr α βlo γ' i pre) :=
    fun α βlo γ' i pre => lt_of_lt_of_le (by simp only [laneDeg]; omega) (hr α βlo γ' i pre)
  obtain ⟨hcoll, hvalid⟩ := lane_step_tree_extract (cr := negaCoeffRep q 64)
    (ctw := negaCtTwist E 64) (idx := idx) (bE := bE) (rt := negaRingTwist q 64) (pos := pos)
    (lay := lay) (bits := bits) negaNorm_norm_le_iff (b := 2) (by norm_num) le_rfl
    (show 2 ≤ 2 ^ 1 by norm_num) Ch A cs P x inst cm1 pr
    (fun i pre => by have := hα i pre; omega) (fun α i pre => by have := hβ α i pre; omega)
    hγ hrr (fun ρ i pre => by have := hlam ρ i pre; omega) hSσ hSδ hSα hSc hacc h₀ h₀' hne
  refine ⟨hcoll, fun hzero => ?_⟩
  obtain ⟨h1, h2⟩ := hvalid hzero
  have e : γ + Ch.T * (2 - 1) = γ + Ch.T := by omega
  rw [e] at h2
  exact ⟨h1, h2⟩

/-! ## The binding route -/

/-- The binding route's numbers for v1's step on the lane cube (`Protocols.lane_bind_extractor`),
for a CCS of degree `7` on `2^19` positions, `ν = 2` stacked rows with `t = 1` and `λ⃗ ∈ E^3`.
With `S ⊆ E` of size `q²` and `C` of size `5^64`, the counting core's fraction is
`(ν + t)/|C| + (233 + 3)/|S| = 3/5^64 + 236/q²` (`Protocols.lane_bindError_eq`,
`Protocols.laneUnits_v1`), between `2^{−121}` and `2^{−120}`, and at most
`bindStepError 236 = 236/q² + 23/5^64`. Since `236 ≤ 255`, the step is within the budget of
`V1BindArithmetic`: with the cap `M = 121 · 2^{121}`, the threshold
`τ = 236/q² + 23/5^64 + 2^{−121}` is below `3/2^{121}`, and `2 + τM < 365`. -/
def V1LaneBindArithmetic : Prop :=
  let q2 : ℚ := ((2 ^ 64 - 59 : ℕ) : ℚ) ^ 2
  (∀ (E : Type u) (S : Finset E) (C : Finset (NegaQ (2 ^ 64 - 59) 64)),
    #S = (2 ^ 64 - 59) ^ 2 → #C = 5 ^ 64 →
    bindError 1 2 1 ((laneUnits 6 19 2 7 + 3) * #S ^ (2 * (6 + 19) + 6 + 3) * #C)
        #(stackPaths S 6 (6 + 19) 3 ×ˢ C) #C = 3 / 5 ^ 64 + 236 / q2) ∧
    1 / 2 ^ 121 < 3 / 5 ^ 64 + 236 / q2 ∧ 3 / 5 ^ 64 + 236 / q2 < 1 / 2 ^ 120 ∧
    3 / 5 ^ 64 + 236 / q2 ≤ Params.v1.bindStepError 236 ∧
    Params.v1BindThreshold 236 = 236 / q2 + 23 / 5 ^ 64 + 1 / 2 ^ 121 ∧
    Params.v1BindThreshold 236 < 3 / 2 ^ 121 ∧
    2 + Params.v1BindThreshold 236 * Params.v1BindCap < 365

theorem v1LaneBindArithmetic : V1LaneBindArithmetic.{u} := by
  have hτ : Params.v1BindThreshold 236 =
      236 / ((2 ^ 64 - 59 : ℕ) : ℚ) ^ 2 + 23 / 5 ^ 64 + 1 / 2 ^ 121 := by
    rw [v1BindThreshold, v1_bindStepError, v1Modulus_eq]
    push_cast
    ring
  refine ⟨fun E S C hS hC => ?_, by norm_num, by norm_num, ?_, hτ,
    (v1_bindThreshold_le (by norm_num)).2.2.1, (v1_bindThreshold_le (by norm_num)).2.2.2⟩
  · have hS0 : 0 < #S := by rw [hS]; positivity
    have hC0 : 0 < #C := by rw [hC]; positivity
    rw [lane_bindError_eq (t := 1) (by norm_num : 1 ≤ 2) S hS0 hC0, laneUnits_v1.1, hS, hC]
    push_cast
    norm_num
  · rw [v1_bindStepError, v1Modulus_eq]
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
theorem v1LaneBindKnowledge : V1LaneBindKnowledge.{v} :=
  Params.LaneSecurity.v1LaneBindKnowledge

/-- v1's own shape on the lane cube is within the budget: `2^19` elements, a CCS of degree `7`
with `s = 4` matrices, whose `6` readings take `ℓ₂ = 3` coordinates of `λ⃗`, at `236` units.
Degree `8` spends `261` units and is outside it. -/
def V1LaneBindShapes : Prop :=
  Params.v1.ccsMats = 4 ∧ Params.v1.stackLam = 3 ∧ V1LaneBindShape 19 3 7 ∧
    laneUnits 6 19 2 7 + 3 = 236 ∧ ¬ V1LaneBindShape 19 3 8 ∧ laneUnits 6 19 2 8 + 3 = 261

theorem v1LaneBindShapes : V1LaneBindShapes := by
  refine ⟨by decide, by decide, by unfold V1LaneBindShape laneUnits; decide, by decide,
    by unfold V1LaneBindShape laneUnits; decide, by decide⟩

example :
    Params.LaneSecurity.V1LaneBindShape 16 (clog2 (30 + 2)) 9 ∧
    laneUnits 6 16 2 9 + clog2 (30 + 2) = 255 ∧
    ¬ Params.LaneSecurity.V1LaneBindShape 16 (clog2 (31 + 2)) 9 ∧
    laneUnits 6 16 2 9 + clog2 (31 + 2) = 256 ∧
    ¬ Params.LaneSecurity.V1LaneBindShape 20 3 2 := by
  unfold Params.LaneSecurity.V1LaneBindShape
  decide

/-! ## Axiom audit: the targets and every library theorem of the step on the lane cube -/

#audit_axioms ProtogaLattice.Params.LaneSecurity.v1LaneBindKnowledge
#audit_axioms ProtogaLattice.Params.LaneSecurity.v1LaneKnowledgeErrors
#audit_axioms ProtogaLattice.Tests.LaneStep.v1LaneKnowledgeErrors
#audit_axioms ProtogaLattice.Tests.LaneStep.v1LaneStepTreeSS
#audit_axioms ProtogaLattice.Tests.LaneStep.v1LaneBindArithmetic
#audit_axioms ProtogaLattice.Tests.LaneStep.v1LaneBindKnowledge
#audit_axioms ProtogaLattice.Tests.LaneStep.v1LaneBindShapes
#audit_axioms ProtogaLattice.Protocols.laneVal_zero_idx
#audit_axioms ProtogaLattice.Protocols.laneVal_succ
#audit_axioms ProtogaLattice.Protocols.laneVal_add
#audit_axioms ProtogaLattice.Protocols.laneVal_smul
#audit_axioms ProtogaLattice.Protocols.laneVal_zero
#audit_axioms ProtogaLattice.Protocols.laneStackRow_eq_sum
#audit_axioms ProtogaLattice.Protocols.laneStackRow_add
#audit_axioms ProtogaLattice.Protocols.laneStackRow_smul
#audit_axioms ProtogaLattice.Protocols.laneStackRow_zero
#audit_axioms ProtogaLattice.Protocols.laneStackRow_add_smul
#audit_axioms ProtogaLattice.Protocols.laneStackRow_affine
#audit_axioms ProtogaLattice.Protocols.laneStackRows_eq_zero_iff
#audit_axioms ProtogaLattice.Protocols.eval_laneValPoly
#audit_axioms ProtogaLattice.Protocols.totalDegree_laneValPoly_le
#audit_axioms ProtogaLattice.Protocols.eval_laneStackRowPoly
#audit_axioms ProtogaLattice.Protocols.totalDegree_laneStackRowPoly_le
#audit_axioms ProtogaLattice.Protocols.eval_homogenize_laneStackRowPoly
#audit_axioms ProtogaLattice.Protocols.laneAccRel_zero
#audit_axioms ProtogaLattice.Protocols.laneAccEq_iff_lin
#audit_axioms ProtogaLattice.Protocols.cubeSum_laneAccPoly_sub_vAccL
#audit_axioms ProtogaLattice.Protocols.degreeOf_laneAccPoly_le
#audit_axioms ProtogaLattice.Protocols.lane_bindError_eq
#audit_axioms ProtogaLattice.Protocols.lane_identity_at
#audit_axioms ProtogaLattice.Protocols.lane_count_inexact
#audit_axioms ProtogaLattice.Protocols.lane_step_bind_count
#audit_axioms ProtogaLattice.Protocols.lane_bind_extractor
#audit_axioms ProtogaLattice.Protocols.laneStepOut_stackNodeProver
#audit_axioms ProtogaLattice.Protocols.LaneChain.CollOK.mono
#audit_axioms ProtogaLattice.Protocols.LaneChain.stepTreeLeaf_iff
#audit_axioms ProtogaLattice.Protocols.LaneAccRel.mono
#audit_axioms ProtogaLattice.Protocols.LaneChain.extract_fold
#audit_axioms ProtogaLattice.Protocols.LaneChain.extract
#audit_axioms ProtogaLattice.Protocols.laneUnits_v1
#audit_axioms ProtogaLattice.Protocols.lane_countQ
#audit_axioms ProtogaLattice.Protocols.lane_count
#audit_axioms ProtogaLattice.Protocols.sum_laneDeg
#audit_axioms ProtogaLattice.Protocols.sum_kCoeffL_mul
#audit_axioms ProtogaLattice.Protocols.liftECoeff_laneClaim_zero
#audit_axioms ProtogaLattice.Protocols.coeff_liftECoeff_laneClaim_succ
#audit_axioms ProtogaLattice.Protocols.eval_mle_eq_sum
#audit_axioms ProtogaLattice.Protocols.readCf_laneCf_zero
#audit_axioms ProtogaLattice.Protocols.readCf_laneCf_succ
#audit_axioms ProtogaLattice.Protocols.readCf_laneCf_last
#audit_axioms ProtogaLattice.Protocols.ctR_of_laneStackRows
#audit_axioms ProtogaLattice.Protocols.degreeOf_laneQ_le
#audit_axioms ProtogaLattice.Protocols.cubeSum_laneQ
#audit_axioms ProtogaLattice.Protocols.eval_laneQ
#audit_axioms ProtogaLattice.Protocols.cubeSum_laneQ_of_valid
#audit_axioms ProtogaLattice.Protocols.laneValid_of_identities
#audit_axioms ProtogaLattice.Protocols.laneValid_of_rel
#audit_axioms ProtogaLattice.Protocols.lane_complete
#audit_axioms ProtogaLattice.Protocols.lane_sound_tree
#audit_axioms ProtogaLattice.Protocols.lane_sound_tree_fresh
#audit_axioms ProtogaLattice.Protocols.decodeLane_zero
#audit_axioms ProtogaLattice.Protocols.decodeLane_of_ne
#audit_axioms ProtogaLattice.Protocols.SpanLayout.decodeLane_span
#audit_axioms ProtogaLattice.Protocols.SpanLayout.fits_of_le
#audit_axioms ProtogaLattice.Protocols.SpanLayout.exists_encodeLane
#audit_axioms ProtogaLattice.Protocols.exists_ccsFreshLane
#audit_axioms ProtogaLattice.Protocols.laneRowVal_add
#audit_axioms ProtogaLattice.Protocols.laneRowVal_smul
#audit_axioms ProtogaLattice.Protocols.laneRowVal_zero
#audit_axioms ProtogaLattice.Protocols.ct_laneRowVal
#audit_axioms ProtogaLattice.Protocols.LaneChain.honestTree_accepts
#audit_axioms ProtogaLattice.Protocols.LaneChain.run_complete
#audit_axioms ProtogaLattice.Protocols.LaneChain.run_complete_zero
#audit_axioms ProtogaLattice.Protocols.laneAccRel_stackInst_iff
#audit_axioms ProtogaLattice.Protocols.LaneStepAccepts.isAffOpening
#audit_axioms ProtogaLattice.Protocols.laneStepAccepts_out
#audit_axioms ProtogaLattice.Protocols.lane_step_complete
#audit_axioms ProtogaLattice.Protocols.laneCollision_spec
#audit_axioms ProtogaLattice.Protocols.mulVec_laneExtract
#audit_axioms ProtogaLattice.Protocols.lane_bind_compare
#audit_axioms ProtogaLattice.Protocols.lane_step_tree_extract

end ProtogaLattice.Tests.LaneStep
