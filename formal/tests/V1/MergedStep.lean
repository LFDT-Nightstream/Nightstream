import ProtogaLattice.Foundations.Field.Fq2.Field
import ProtogaLattice.Spec.Folding.Stack.Step
import tests.Meta.AxiomAudit

/-!
# v1's step: the fold at degree `1` with `σ`, path independence and completeness

Decision records: `paper/decisions/DR-027-stacked-claims.md`, sections 4 and 5, and
`paper/decisions/DR-015-merged-sumcheck.md`, sections 3 and 6, whose fold at degree `1` v1's step
runs on the stacked rows. Each `def … : Prop` states one claim, and the `theorem` after it proves
it from the library (`Spec/Folding/Merged/`, `Spec/Folding/Stack/`). They build on the front end's targets
(`tests/V1/MergedFrontEnd.lean`). v1's step on trees and its knowledge errors are in
`tests/V1/LaneStep.lean` (`V1LaneStepTreeSS`, `V1LaneKnowledgeErrors`, `V1LaneBindKnowledge`),
for DR-030's step on the lane cube, which builds on these.

v1's step reads a stacked accumulator instance `(cm_0, r, G, Ŷ, β, e, u_0)` (`StackAccInst`) and a
fresh commitment `cm_1` with public values `x`. Its challenges are the front end's path
`π = (α, β_lo, γ, r', λ⃗)`, then `σ`, `δ`, `α_f` and `c`; a tuple is `((π, σ), δ, α_f, c)`. Its
prover (`StackStepProver`) is a `StepProver` whose path is `(π, σ)`: `rp 0` is the front end's
prover, which sends each instance's readings and its one claim `Ŷ'` at `r'_hi`, and `fold` runs
DR-001's fold at `d = 1` on the `ν` stacked rows at `r'_hi` with the input
`(cm_0, Ŷ'_0, σ⃗, 0, u_0)`, `(cm_1, Ŷ'_1)` (`pointFoldInput`). `StackStepAccepts` is the front
end's verifier and then DR-001's (`HFoldAccepts`). The openings extracted at a node from two
values `c ≠ c'` are `bindExtract`, `w̄_1 = (c − c')⁻¹(w*(c) − w*(c'))` and `w̄_0 = w*(c) − c w̄_1`,
and the binding break at a tuple `y` against them is `bindCollision`,
`(c − c')(w*(y) − w̄_0 − c_y w̄_1)` (`Proofs.Folding.Merged.Extractor`).

* `MergedFold` (DR-015 item 4): the fold at `d = 1` on the claim rows at a point with the input
  `(σ⃗, 0)`, the instance of `rowFold` that fixes `pointFoldInput` and `pointInst`, which v1's fold
  and its circuit run on. On exact claims the honest fold is accepted at every `c ∈ C` with output
  `w_0 + c w_1`, in `PointAccRel` at the point; on a tree with `n` values of `σ`, `n` of `δ`,
  `t + 1` of `α_f` and `2` of `c` for the `n ≤ 2^t` rows, the output equations on one line make
  every claim row vanish (`ClaimsExact`, the claims of `MergedProver.Exact`); and a nonzero
  accumulator row is zeroed by at most `n − 1` values of `σ`.
* `StackFold` (DR-027 section 4): `MergedFold` for v1's step, whose fold runs on the `ν` stacked
  rows at a point `r` with the multipliers `G` (`stackRowPoly`) and whose accumulator relation is
  `StackAccRel`.
* `StackStepComplete` (DR-027 section 4): from a fresh witness in `CCSFreshRelCoeff` and an
  accumulator witness in `StackAccRel`, the honest prover is accepted at every tuple, its output in
  `StackAccRel` at `r'_hi` with the multipliers `stackMult`, every stacked row zero and `e* = 0`.
* `V1Conjugate` (v1's instance): conjugation on `F_q(√2)` is a map of `F_q`-algebras with
  `√2 ↦ −√2`, so the closed forms of `ẽ_0` and `ẽ_1` hold over `Fq2 q 2` with its basis.
* `StackPathIndependence` (DR-027 sections 4 and 5): accepted outputs open `cm_0 + c cm_1` on
  every path, so every accepted tuple's break against openings extracted at any
  `((π, σ), δ, α_f)` is `0` or an `MSIS_{6Tγ}` solution, the openings open `(cm_0, cm_1)`, and two
  extractions agree when the breaks are `0`.
-/

namespace ProtogaLattice.Tests.MergedStep

open MvPolynomial Finset Fintype ProtogaLattice.Math ProtogaLattice.Relations ProtogaLattice.RoK
  ProtogaLattice.Protocols ProtogaLattice.Params
open scoped Matrix

universe u v

/-! ## The fold at `d = 1` with `σ` (DR-015 item 4, DR-027 section 4) -/

open Classical in
/-- DR-001's fold at `k = 1` and `d = 1` on the claim rows at a point `r` (DR-015 section 3,
item 4), over any `ℤ_q`-algebra `R`, extension `E` with a basis and CCS with as many rows as
columns, with the input accumulator `(cm_0, Y_0, σ⃗, 0, u_0)`, `σ⃗ = (σ, σ², σ⁴, …)`, and the fresh
input `(cm_1, Y_1)` (`pointFoldInput`):

1. completeness: if the claims at `r` are exact for `w_0` and `w_1` (every row of
   `(1, Y_1, w_1)` and of `(u_0, Y_0, w_0)` vanishes) with `A w_0 = cm_0`, `‖w_0‖ ≤ γ`,
   `A w_1 = cm_1` and `‖w_1‖ ≤ B`, then at every `σ, δ, α` and `c ∈ C` the honest fold is accepted
   with output bound `γ + TB`, its output witness is `w_0 + c w_1`, and the output accumulator with
   the carried point `r` is in `PointAccRel`;
2. soundness on a tree: with `n = (s + 1)ν ≤ 2^t` rows and a tree in a sampling set `C` with at
   least `n` values of `σ`, under each `n` of `δ`, `t + 1` of `α` and `2` of `c`, if `G` passes the
   checks at every node and the output equation holds for `w̄_0 + c w̄_1` at every leaf, then the
   claims at `r` are exact for `(w̄_0, w̄_1)`;
3. counted: if a row of the accumulator at `(u_0, Y_0, w̄_0)` is nonzero, at most `n − 1` values
   `σ ∈ C` give `∑_i pow_i(σ⃗) row_i = 0`. -/
def MergedFold : Prop :=
  ∀ (q : ℕ) [Fact q.Prime] (R : Type u) [CommRing R] [Algebra (ZMod q) R] (E : Type u) [Field E]
    [Algebra (ZMod q) E] (ν : ℕ) (bE : Module.Basis (Fin ν) (ZMod q) E) (ℓ₁ m s κ t : ℕ)
    (pos : (Fin ℓ₁ → Bool) ≃ Fin m) (cs : FieldCCS (ZMod q) ℓ₁ ℓ₁ s) (r : Fin ℓ₁ → E)
    (cm0 cm1 : Fin κ → R) (u0 : R) (Y0 Y1 : Fin ((s + 1) * ν) → R),
    (∀ (N : NormModel R) (Ch : ChallengeSet N) (A : Matrix (Fin κ) (Fin m) R) (w0 w1 : Fin m → R)
      (γ B : ℕ), A *ᵥ w0 = cm0 → N.vecNorm w0 ≤ γ → A *ᵥ w1 = cm1 → N.vecNorm w1 ≤ B →
      ClaimsExact bE pos cs r u0 Y1 Y0 w0 w1 → ∀ σ δ α c : R, c ∈ Ch.C →
        HFoldAccepts N A (pointRowPoly bE pos cs r) 1 (γ + Ch.T * B)
            (pointFoldInput t cm0 cm1 u0 Y0 Y1 σ)
            (hfoldHonest 1 (pointRowPoly bE pos cs r) (pointFoldInput t cm0 cm1 u0 Y0 Y1 σ)
              (Fin.cons w0 fun _ => w1)) δ α (fun _ => c) ∧
          ((hfoldHonest 1 (pointRowPoly bE pos cs r) (pointFoldInput t cm0 cm1 u0 Y0 Y1 σ)
              (Fin.cons w0 fun _ => w1)).out δ α fun _ => c).w = w0 + c • w1 ∧
          PointAccRel bE pos N A cs (γ + Ch.T * B)
            (pointInst (hfoldVerifier (pointFoldInput t cm0 cm1 u0 Y0 Y1 σ) δ α
              ((hfoldHonest 1 (pointRowPoly bE pos cs r) (pointFoldInput t cm0 cm1 u0 Y0 Y1 σ)
                (Fin.cons w0 fun _ => w1)).F δ)
              ((hfoldHonest 1 (pointRowPoly bE pos cs r) (pointFoldInput t cm0 cm1 u0 Y0 Y1 σ)
                (Fin.cons w0 fun _ => w1)).G δ α) fun _ => c) r) (w0 + c • w1)) ∧
    (∀ C : Finset R, (∀ a ∈ C, ∀ b ∈ C, a ≠ b → a - b ∈ nonZeroDivisors R) →
      (s + 1) * ν ≤ 2 ^ t →
      ∀ (Sσ : Finset R) (Sδ : R → Finset R) (Sα : R → R → Finset R) (Sc : R → R → R → Finset R)
        (P : R → HFoldProver R m t 1) (w0 w1 : Fin m → R),
        Sσ ⊆ C → (s + 1) * ν ≤ #Sσ → (∀ σ ∈ Sσ, Sδ σ ⊆ C ∧ (s + 1) * ν ≤ #(Sδ σ)) →
        (∀ σ ∈ Sσ, ∀ δ ∈ Sδ σ, Sα σ δ ⊆ C ∧ t + 1 ≤ #(Sα σ δ)) →
        (∀ σ ∈ Sσ, ∀ δ ∈ Sδ σ, ∀ α ∈ Sα σ δ, Sc σ δ α ⊆ C ∧ 2 ≤ #(Sc σ δ α)) →
        (∀ σ ∈ Sσ, ∀ δ ∈ Sδ σ, ∀ α ∈ Sα σ δ, hfoldChecks 1 ((P σ).G δ α)) →
        (∀ σ ∈ Sσ, ∀ δ ∈ Sδ σ, ∀ α ∈ Sα σ δ, ∀ c ∈ Sc σ δ α,
          HAccEq (pointRowPoly bE pos cs r) 1
            (hfoldVerifier (pointFoldInput t cm0 cm1 u0 Y0 Y1 σ) δ α ((P σ).F δ) ((P σ).G δ α)
              fun _ => c) (w0 + c • w1)) →
        ClaimsExact bE pos cs r u0 Y1 Y0 w0 w1) ∧
    ∀ C : Finset R, (∀ a ∈ C, ∀ b ∈ C, a ≠ b → a - b ∈ nonZeroDivisors R) →
      (s + 1) * ν ≤ 2 ^ t → ∀ (w0 : Fin m → R) (i₀ : Fin ((s + 1) * ν)),
        pointRow bE pos cs r i₀ u0 Y0 w0 ≠ 0 →
        #{σ ∈ C | ∑ i : Fin ((s + 1) * ν), pow (sigmaVec t σ) i *
          pointRow bE pos cs r i u0 Y0 w0 = 0} ≤ (s + 1) * ν - 1

theorem mergedFold : MergedFold.{u} := by
  intro q _ R _ _ E _ _ ν bE ℓ₁ m s κ t pos cs r cm0 cm1 u0 Y0 Y1
  refine ⟨fun N Ch A w0 w1 γ B h0 hn0 h1 hn1 hex σ δ α c hc => ?_,
    fun C hC hn Sσ Sδ Sα Sc P w0 w1 hSσ hσ hSδ hSα hSc hchk hout => ?_,
    fun C hC hn w0 i₀ hi₀ => card_sigma_bad_le hC hn hi₀⟩
  · obtain ⟨hacc, hw⟩ := pointFold_complete bE pos (t := t) Ch cs r h0 hn0 h1 hn1 hex σ δ α hc
    refine ⟨hacc, hw, ?_⟩
    rw [← hw]
    exact pointFold_out bE pos hacc
  · exact pointFold_sound_tree bE pos hC hn cs r cm0 cm1 u0 Y0 Y1 hSσ hσ hSδ
      (fun σ hσ' δ hδ => ⟨(hSα σ hσ' δ hδ).1, by have := (hSα σ hσ' δ hδ).2; omega⟩)
      (fun σ hσ' δ hδ α hα => ⟨(hSc σ hσ' δ hδ α hα).1, by have := (hSc σ hσ' δ hδ α hα).2; omega⟩)
      P hchk hout

open Classical in
/-- DR-001's fold at `k = 1` and `d = 1` on the `ν` stacked claim rows at a point `r` with the
multipliers `G` (`MergedFold`'s counterpart for the stacked step), over any `ℤ_q`-algebra `R` with a
coefficient representation and a ring twist, extension `E` with a basis and CCS with as many rows
as columns, with the input accumulator `(cm_0, Ŷ_0, σ⃗, 0, u_0)`, `σ⃗ = (σ, σ², σ⁴, …)`, and the
fresh input `(cm_1, Ŷ_1)` (`pointFoldInput`):

1. completeness: if the stacked rows are exact for `w_0` and `w_1` (every row of `(1, Ŷ_1, w_1)`
   and of `(u_0, Ŷ_0, w_0)` vanishes) with `A w_0 = cm_0`, `‖w_0‖ ≤ γ`, `A w_1 = cm_1` and
   `‖w_1‖ ≤ B`, then at every `σ, δ, α` and `c ∈ C` the honest fold is accepted with output bound
   `γ + TB`, its output witness is `w_0 + c w_1`, and the output accumulator with the carried point
   `r` and the multipliers `G` (`stackInst`) is in `StackAccRel`;
2. soundness on a tree: with `ν ≤ 2^t` rows and a tree in a sampling set `C` with at least `ν`
   values of `σ`, under each `ν` of `δ`, `t + 1` of `α` and `2` of `c`, if `G` passes the checks at
   every node and the output equation holds for `w̄_0 + c w̄_1` at every leaf, then the stacked rows
   are exact for `(w̄_0, w̄_1)`;
3. counted: if a stacked row of the accumulator at `(u_0, Ŷ_0, w̄_0)` is nonzero, at most `ν − 1`
   values `σ ∈ C` give `∑_a pow_a(σ⃗) row_a = 0`. -/
def StackFold : Prop :=
  ∀ (q : ℕ) [Fact q.Prime] (R : Type u) [CommRing R] [Algebra (ZMod q) R] (D : ℕ)
    (cr : CoeffRep q R D) (rt : RingTwist cr) (E : Type u) [Field E] [Algebra (ZMod q) E] (ν : ℕ)
    (bE : Module.Basis (Fin ν) (ZMod q) E) (ℓ₁ m s κ t : ℕ) (pos : (Fin ℓ₁ → Bool) ≃ Fin m)
    (cs : FieldCCS (ZMod q) ℓ₁ ℓ₁ s) (r : Fin ℓ₁ → E) (G : Fin (s + 1) → Fin D → E)
    (cm0 cm1 : Fin κ → R) (u0 : R) (Y0 Y1 : Fin ν → R),
    (∀ (N : NormModel R) (Ch : ChallengeSet N) (A : Matrix (Fin κ) (Fin m) R) (w0 w1 : Fin m → R)
      (γ B : ℕ), A *ᵥ w0 = cm0 → N.vecNorm w0 ≤ γ → A *ᵥ w1 = cm1 → N.vecNorm w1 ≤ B →
      (∀ a, stackRow bE rt pos cs r G a 1 Y1 w1 = 0 ∧ stackRow bE rt pos cs r G a u0 Y0 w0 = 0) →
      ∀ σ δ α c : R, c ∈ Ch.C →
        HFoldAccepts N A (stackRowPoly bE rt pos cs r G) 1 (γ + Ch.T * B)
            (pointFoldInput t cm0 cm1 u0 Y0 Y1 σ)
            (hfoldHonest 1 (stackRowPoly bE rt pos cs r G) (pointFoldInput t cm0 cm1 u0 Y0 Y1 σ)
              (Fin.cons w0 fun _ => w1)) δ α (fun _ => c) ∧
          ((hfoldHonest 1 (stackRowPoly bE rt pos cs r G) (pointFoldInput t cm0 cm1 u0 Y0 Y1 σ)
              (Fin.cons w0 fun _ => w1)).out δ α fun _ => c).w = w0 + c • w1 ∧
          StackAccRel bE rt pos N A cs (γ + Ch.T * B)
            (stackInst (hfoldVerifier (pointFoldInput t cm0 cm1 u0 Y0 Y1 σ) δ α
              ((hfoldHonest 1 (stackRowPoly bE rt pos cs r G) (pointFoldInput t cm0 cm1 u0 Y0 Y1 σ)
                (Fin.cons w0 fun _ => w1)).F δ)
              ((hfoldHonest 1 (stackRowPoly bE rt pos cs r G) (pointFoldInput t cm0 cm1 u0 Y0 Y1 σ)
                (Fin.cons w0 fun _ => w1)).G δ α) fun _ => c) r G) (w0 + c • w1)) ∧
    (∀ C : Finset R, (∀ a ∈ C, ∀ b ∈ C, a ≠ b → a - b ∈ nonZeroDivisors R) → ν ≤ 2 ^ t →
      ∀ (Sσ : Finset R) (Sδ : R → Finset R) (Sα : R → R → Finset R) (Sc : R → R → R → Finset R)
        (P : R → HFoldProver R m t 1) (w0 w1 : Fin m → R),
        Sσ ⊆ C → ν ≤ #Sσ → (∀ σ ∈ Sσ, Sδ σ ⊆ C ∧ ν ≤ #(Sδ σ)) →
        (∀ σ ∈ Sσ, ∀ δ ∈ Sδ σ, Sα σ δ ⊆ C ∧ t + 1 ≤ #(Sα σ δ)) →
        (∀ σ ∈ Sσ, ∀ δ ∈ Sδ σ, ∀ α ∈ Sα σ δ, Sc σ δ α ⊆ C ∧ 2 ≤ #(Sc σ δ α)) →
        (∀ σ ∈ Sσ, ∀ δ ∈ Sδ σ, ∀ α ∈ Sα σ δ, hfoldChecks 1 ((P σ).G δ α)) →
        (∀ σ ∈ Sσ, ∀ δ ∈ Sδ σ, ∀ α ∈ Sα σ δ, ∀ c ∈ Sc σ δ α,
          HAccEq (stackRowPoly bE rt pos cs r G) 1
            (hfoldVerifier (pointFoldInput t cm0 cm1 u0 Y0 Y1 σ) δ α ((P σ).F δ) ((P σ).G δ α)
              fun _ => c) (w0 + c • w1)) →
        ∀ a, stackRow bE rt pos cs r G a 1 Y1 w1 = 0 ∧ stackRow bE rt pos cs r G a u0 Y0 w0 = 0) ∧
    ∀ C : Finset R, (∀ a ∈ C, ∀ b ∈ C, a ≠ b → a - b ∈ nonZeroDivisors R) → ν ≤ 2 ^ t →
      ∀ (w0 : Fin m → R) (a₀ : Fin ν), stackRow bE rt pos cs r G a₀ u0 Y0 w0 ≠ 0 →
        #{σ ∈ C | ∑ a : Fin ν, pow (sigmaVec t σ) a * stackRow bE rt pos cs r G a u0 Y0 w0 = 0} ≤
          ν - 1

theorem stackFold : StackFold.{u} := by
  intro q _ R _ _ D cr rt E _ _ ν bE ℓ₁ m s κ t pos cs r G cm0 cm1 u0 Y0 Y1
  have hf := totalDegree_stackRowPoly_le bE rt pos cs r G
  refine ⟨fun N Ch A w0 w1 γ B h0 hn0 h1 hn1 hex σ δ α c hc => ?_,
    fun C hC hn Sσ Sδ Sα Sc P w0 w1 hSσ hσ hSδ hSα hSc hchk hout a => ?_,
    fun C hC hn w0 a₀ ha₀ => card_sigma_bad_le hC hn ha₀⟩
  · obtain ⟨hacc, hw⟩ := rowFold_complete (t := t) Ch hf h0 hn0 h1 hn1
      (fun a => by rw [eval_stackRowPoly, eval_homogenize_stackRowPoly]; exact hex a) σ δ α hc
    refine ⟨hacc, hw, ?_⟩
    rw [← hw]
    exact (stackAccRel_stackInst_iff bE rt pos N A cs _ _ r G _).mpr (rowFold_out hacc)
  · have h := rowFold_sound_tree hC hn hf cm0 cm1 u0 Y0 Y1 hSσ hσ hSδ
      (fun σ hσ' δ hδ => ⟨(hSα σ hσ' δ hδ).1, by have := (hSα σ hσ' δ hδ).2; omega⟩)
      (fun σ hσ' δ hδ α hα => ⟨(hSc σ hσ' δ hδ α hα).1, by have := (hSc σ hσ' δ hδ α hα).2; omega⟩)
      P hchk hout a
    rwa [eval_stackRowPoly, eval_homogenize_stackRowPoly] at h

/-! ## Path independence (DR-027 sections 4 and 5) -/

/-- Path independence of v1's step, over any ring, extension and CCS. Every accepted output opens
`cm_0 + c cm_1`, the same commitment on every path of the stacked front end, so the comparison of
accepted outputs (`rewindCollision_one_spec`) applies to the tuples `((π, σ), δ, α_f, c)`. Take two
accepted values `c_1 ≠ c_1'` of `C` at `(τ_1, δ_1, α_1)` and two `c_2 ≠ c_2'` at
`(τ_2, δ_2, α_2)`, the paths `τ_i = (π_i, σ_i)` arbitrary. Then:

1. the break of every accepted tuple with `c ∈ C` against the openings extracted at
   `(τ_1, δ_1, α_1)` is `0` or a solution of `MSIS_{6Tγ}`;
2. those openings open `(cm_0, cm_1)`;
3. if the breaks of the second pair against them are `0`, both extractions are the same pair of
   openings. -/
def StackPathIndependence : Prop :=
  ∀ (q : ℕ) [Fact q.Prime] (R : Type u) [CommRing R] [Algebra (ZMod q) R] (D : ℕ)
    (cr : CoeffRep q R D) (E : Type u) [Field E] [Algebra (ZMod q) E] (ctw : CtTwist E D)
    (ℓ₀ M : ℕ) (idx : (Fin ℓ₀ → Bool) ≃ Fin M) (ν : ℕ) (bE : Module.Basis (Fin ν) (ZMod q) E)
    (rt : RingTwist cr) (ℓ₁ ℓ₂ m s κ t b γ : ℕ) (pos : (Fin ℓ₁ → Bool) ≃ Fin m)
    (bits : Fin (s + 2) ↪ (Fin ℓ₂ → Bool)) (N : NormModel R) (Ch : ChallengeSet N)
    (A : Matrix (Fin κ) (Fin m) R) (cs : FieldCCS (ZMod q) ℓ₁ ℓ₁ s) (P : Finset (Fin ℓ₁ → Bool))
    (x : (Fin ℓ₁ → Bool) → ZMod q) (inst : StackAccInst R E κ ℓ₁ s D ν t) (cm1 : Fin κ → R)
    (pr : StackStepProver R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ (s + 2) ν m t)
    (τ₁ τ₂ : StackPath E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ × R) (δ₁ α₁ c₁ c₁' δ₂ α₂ c₂ c₂' : R),
    let Acc := StackStepAccepts cr ctw idx bE rt pos bits N A b γ cs P x inst cm1 pr
    c₁ ∈ Ch.C → c₁' ∈ Ch.C → c₁ ≠ c₁' → c₂ ∈ Ch.C → c₂' ∈ Ch.C → c₂ ≠ c₂' →
    Acc (τ₁, δ₁, α₁, c₁) → Acc (τ₁, δ₁, α₁, c₁') → Acc (τ₂, δ₂, α₂, c₂) →
    Acc (τ₂, δ₂, α₂, c₂') →
    (∀ y : (StackPath E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ × R) × R × R × R, y.2.2.2 ∈ Ch.C → Acc y →
        bindCollision pr τ₁ δ₁ α₁ c₁ c₁' y = 0 ∨
          IsMSISSolution N A (6 * Ch.T * γ) (bindCollision pr τ₁ δ₁ α₁ c₁ c₁' y)) ∧
      (A *ᵥ bindExtract pr τ₁ δ₁ α₁ c₁ c₁' 0 = inst.cm ∧
        A *ᵥ bindExtract pr τ₁ δ₁ α₁ c₁ c₁' 1 = cm1) ∧
      (bindCollision pr τ₁ δ₁ α₁ c₁ c₁' (τ₂, δ₂, α₂, c₂) = 0 →
        bindCollision pr τ₁ δ₁ α₁ c₁ c₁' (τ₂, δ₂, α₂, c₂') = 0 →
        bindExtract pr τ₂ δ₂ α₂ c₂ c₂' = bindExtract pr τ₁ δ₁ α₁ c₁ c₁')

theorem stackPathIndependence : StackPathIndependence.{u} := by
  intro q _ R _ _ D cr E _ _ ctw ℓ₀ M idx ν bE rt ℓ₁ ℓ₂ m s κ t b γ pos bits N Ch A cs P x inst
    cm1 pr τ₁ τ₂ δ₁ α₁ c₁ c₁' δ₂ α₂ c₂ c₂' Acc hc₁ hc₁' hne₁ hc₂ hc₂' hne₂ h₁ h₁' h₂ h₂'
  exact ⟨fun y hy hyacc => stackCollision_spec Ch hc₁ hc₁' hne₁ h₁ h₁' hy hyacc,
    mulVec_stackExtract (Ch.isUnit_sub _ hc₁ _ hc₁' hne₁) h₁ h₁',
    (stack_bind_compare Ch hc₁ hc₁' hne₁ hc₂ hc₂' hne₂ h₁ h₁' h₂ h₂').2.2⟩

/-! ## Completeness (DR-027 section 4) -/

/-- Completeness of v1's step, over any ring with a
coefficient representation, a ring twist and a norm that is the largest centred coefficient. For a
fresh witness `w_1` of `cm_1` in `CCSFreshRelCoeff` with bound `b − 1` and an accumulator witness
`w_0` in `StackAccRel` at the input's carried point and multipliers with bound `γ`, the honest
prover (`stackStepHonest`) is accepted at every tuple `((π, σ), δ, α_f, c)` with `c ∈ C`, with
output bound `γ + T(b − 1)`; its output witness is `w_0 + c w_1`; the output accumulator
`stackStepOut` carries the point `r'_hi` and the multipliers `stackMult` of `π`, and is in
`StackAccRel` there with that bound; every stacked row of the output vanishes; and its `e*` is
`0`. -/
def StackStepComplete : Prop :=
  ∀ (q : ℕ) [Fact q.Prime] (R : Type u) [CommRing R] [Algebra (ZMod q) R] (D : ℕ)
    (cr : CoeffRep q R D) (N : NormModel R),
    (∀ x B, N.norm x ≤ B ↔ ∀ t : Fin D, cabs ((cr.rep x).coeff t) ≤ B) →
    ∀ (E : Type u) [Field E] [Algebra (ZMod q) E] (ctw : CtTwist E D) (ℓ₀ M : ℕ)
      (idx : (Fin ℓ₀ → Bool) ≃ Fin M) (ν : ℕ) (bE : Module.Basis (Fin ν) (ZMod q) E)
      (rt : RingTwist cr) (ℓ₁ ℓ₂ m s κ t b γ : ℕ) (pos : (Fin ℓ₁ → Bool) ≃ Fin m)
      (bits : Fin (s + 2) ↪ (Fin ℓ₂ → Bool)), 1 ≤ b → D ≤ M →
    ∀ (Ch : ChallengeSet N) (A : Matrix (Fin κ) (Fin m) R) (cs : FieldCCS (ZMod q) ℓ₁ ℓ₁ s)
      (P : Finset (Fin ℓ₁ → Bool)) (x : (Fin ℓ₁ → Bool) → ZMod q)
      (inst : StackAccInst R E κ ℓ₁ s D ν t) (cm1 : Fin κ → R) (w0 w1 : Fin m → R),
      CCSFreshRelCoeff cr pos N A cs P x (b - 1) cm1 w1 →
      StackAccRel bE rt pos N A (cs.priv P) γ inst w0 →
      ∀ y : (StackPath E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ × R) × R × R × R, y.2.2.2 ∈ Ch.C →
        let pr := stackStepHonest cr ctw idx bE rt pos bits b cs P x inst cm1 w0 w1
        let out := stackStepOut cr ctw idx bE rt bits inst cm1 pr y
        StackStepAccepts cr ctw idx bE rt pos bits N A b (γ + Ch.T * (b - 1)) cs P x inst cm1 pr
            y ∧
          stepOut1 pr y = w0 + y.2.2.2 • w1 ∧ out.r = mergedHi y.1.1.1 ∧
          out.G = stackMult cr ctw idx bE bits (inst.toLin bE rt) y.1.1.1.2.1 y.1.1.1.2.2.2
            y.1.1.2 ∧
          StackAccRel bE rt pos N A (cs.priv P) (γ + Ch.T * (b - 1)) out (w0 + y.2.2.2 • w1) ∧
          (∀ a, stackRow bE rt pos (cs.priv P) out.r out.G a out.u out.Y (w0 + y.2.2.2 • w1) = 0) ∧
          out.e = 0

theorem stackStepComplete : StackStepComplete.{u} := by
  intro q _ R _ _ D cr N hN E _ _ ctw ℓ₀ M idx ν bE rt ℓ₁ ℓ₂ m s κ t b γ pos bits hb hDM Ch A cs P
    x inst cm1 w0 w1 hfresh hacc y hy pr out
  obtain ⟨h1, h2, h3, h4, h5⟩ := stack_step_complete cr ctw idx bE rt pos bits hN hb hDM Ch A cs P
    x inst hfresh hacc y hy
  exact ⟨h1, h2, rfl, rfl, h3, h4, h5⟩

/-! ## v1's instance: the conjugation of `F_q(√2)` -/

local instance : Fact (Exec.NonSquare Params.v1Modulus 2) := ⟨Exec.nonSquare_v1⟩

/-- v1's `E = F_q[u]/(u² − 2)` (`Exec.Fq2 q 2` with its basis `1, u`, DR-022) has the conjugation
`a + b u ↦ a − b u` as a map of `F_q`-algebras (`Exec.Fq2.conjAlgHom`): it sends `u` to `−u` and is
an involution, `bE 0 = 1` and `2 ≠ 0`. So DR-015's closed forms hold over `E` for the carried
points of v1's `20` position variables: `ẽ_0(y) = (eq(r, y) + eq(r̄, y))/2` and
`ẽ_1(y) = (eq(r, y) − eq(r̄, y))/(2u)` with `r̄ = σ(r)`, for every `y`. -/
def V1Conjugate : Prop :=
  (Exec.Fq2.basis : Module.Basis (Fin 2) (ZMod Params.v1Modulus)
      (Exec.Fq2 Params.v1Modulus 2)) 0 = 1 ∧
    (Exec.Fq2.conjAlgHom : Exec.Fq2 Params.v1Modulus 2 →ₐ[ZMod Params.v1Modulus]
      Exec.Fq2 Params.v1Modulus 2) (Exec.Fq2.basis 1) = -Exec.Fq2.basis 1 ∧
    (∀ y : Exec.Fq2 Params.v1Modulus 2,
      Exec.Fq2.conjAlgHom (Exec.Fq2.conjAlgHom y) = y) ∧
    (2 : Exec.Fq2 Params.v1Modulus 2) ≠ 0 ∧
    ∀ r y : Fin 20 → Exec.Fq2 Params.v1Modulus 2,
      eval y (mle (E := Exec.Fq2 Params.v1Modulus 2) fun j : Fin 20 → Bool =>
          (Exec.Fq2.basis : Module.Basis (Fin 2) (ZMod Params.v1Modulus)
            (Exec.Fq2 Params.v1Modulus 2)).repr (eqVal (cube j) r) 0) =
        (eqVal r y + eqVal (fun l => Exec.Fq2.conjAlgHom (r l)) y) / 2 ∧
      eval y (mle (E := Exec.Fq2 Params.v1Modulus 2) fun j : Fin 20 → Bool =>
          (Exec.Fq2.basis : Module.Basis (Fin 2) (ZMod Params.v1Modulus)
            (Exec.Fq2 Params.v1Modulus 2)).repr (eqVal (cube j) r) 1) =
        (eqVal r y - eqVal (fun l => Exec.Fq2.conjAlgHom (r l)) y) / (2 * Exec.Fq2.basis 1)

theorem v1Conjugate : V1Conjugate := by
  have h2 : (2 : Exec.Fq2 Params.v1Modulus 2) ≠ 0 := by
    have hz : (2 : ZMod Params.v1Modulus) ≠ 0 := by
      unfold Params.v1Modulus
      decide
    have h := (map_ne_zero_iff _ (algebraMap (ZMod Params.v1Modulus)
      (Exec.Fq2 Params.v1Modulus 2)).injective).mpr hz
    rwa [map_ofNat] at h
  refine ⟨Exec.Fq2.basis_zero, Exec.Fq2.conjAlgHom_basis_one, Exec.Fq2.conjAlgHom_conjAlgHom, h2,
    fun r y => ⟨?_, ?_⟩⟩
  · exact eval_mle_eCoord_zero (q := Params.v1Modulus)
      (E := Exec.Fq2 Params.v1Modulus 2) Exec.Fq2.basis Exec.Fq2.conjAlgHom
      Exec.Fq2.basis_zero Exec.Fq2.conjAlgHom_basis_one h2 r y
  · exact eval_mle_eCoord_one (q := Params.v1Modulus)
      (E := Exec.Fq2 Params.v1Modulus 2) Exec.Fq2.basis Exec.Fq2.conjAlgHom
      Exec.Fq2.basis_zero Exec.Fq2.conjAlgHom_basis_one h2 r y

/-! ## Axiom audit: targets and every library theorem of `Proofs.Folding.Merged.Fold`,
`Spec.Folding.Stack.Step` and `Exec.Fq2`'s conjugation -/

#audit_axioms ProtogaLattice.Tests.MergedStep.mergedFold
#audit_axioms ProtogaLattice.Tests.MergedStep.stackFold
#audit_axioms ProtogaLattice.Tests.MergedStep.stackStepComplete
#audit_axioms ProtogaLattice.Tests.MergedStep.v1Conjugate
#audit_axioms ProtogaLattice.Tests.MergedStep.stackPathIndependence
-- Proofs.Folding.Merged.Fold
#audit_axioms ProtogaLattice.Protocols.card_sigma_bad_le
#audit_axioms ProtogaLattice.Protocols.sum_pow_eq_of_seed
#audit_axioms ProtogaLattice.Protocols.card_seed_acc_le
#audit_axioms ProtogaLattice.Protocols.rowFold_out
#audit_axioms ProtogaLattice.Protocols.rowFold_complete
#audit_axioms ProtogaLattice.Protocols.rowFold_identity_at
#audit_axioms ProtogaLattice.Protocols.rowFold_sound_tree
#audit_axioms ProtogaLattice.Protocols.pointAccRel_pointInst_iff
#audit_axioms ProtogaLattice.Protocols.pointFold_out
#audit_axioms ProtogaLattice.Protocols.pointFold_complete
#audit_axioms ProtogaLattice.Protocols.pointFold_identity_at
#audit_axioms ProtogaLattice.Protocols.pointFold_sound_tree
-- Spec.Folding.Stack.Step
#audit_axioms ProtogaLattice.Protocols.stackAccRel_stackInst_iff
#audit_axioms ProtogaLattice.Protocols.StackStepAccepts.isAffOpening
#audit_axioms ProtogaLattice.Protocols.stackStepAccepts_out
#audit_axioms ProtogaLattice.Protocols.stack_step_complete
#audit_axioms ProtogaLattice.Protocols.stackCollision_spec
#audit_axioms ProtogaLattice.Protocols.mulVec_stackExtract
#audit_axioms ProtogaLattice.Protocols.stack_bind_compare
#audit_axioms ProtogaLattice.Protocols.stack_identity_at
#audit_axioms ProtogaLattice.Protocols.stack_step_tree_extract
-- Foundations.Field.Fq2.Field, the conjugation
#audit_axioms ProtogaLattice.Exec.Fq2.toQA_conj
#audit_axioms ProtogaLattice.Exec.Fq2.conjAlgHom_apply
#audit_axioms ProtogaLattice.Exec.Fq2.conjAlgHom_basis_one
#audit_axioms ProtogaLattice.Exec.Fq2.conjAlgHom_conjAlgHom

end ProtogaLattice.Tests.MergedStep
