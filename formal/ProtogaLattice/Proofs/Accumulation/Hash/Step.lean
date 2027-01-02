import ProtogaLattice.Spec.Accumulation.Hash.Step
import ProtogaLattice.Proofs.Accumulation.Hash.Relation

/-!
# Completeness of the algebra of one accumulation step

Paper: ePrint 2025/753, Constructions 9.4 and 10.4, and Definition 10.1 for what completeness
asks. Decision record: `paper/decisions/DR-041-refresh-certificate.md`, section 2.

The statements hold at every value of every challenge. They are the algebra behind Definition
10.1's completeness and not that definition: there is no transcript, no proof string and no
verifier here, and the two sum-checks are stated by their reduced claims.

A family of `2^λ` claims with words and messages (`cs`, `Ws`), each word the encoding of its
message (`hW`) and each claim holding of its word (`hc`):

* `foldWitness_encode`, `foldClaim_holds`: the folded word encodes the folded message and the new
  claim holds of it. This needs `hW` alone.
* `sum_firstSummand`: the first sum-check's claim is true: its summand sums over the cube to
  `σ⁽¹⁾`. `firstSummand_fold`: at `γ` the summand is `eq(τ, γ) (ν₀ + ω η)` with `ν₀ = f̂(ζ₀)`
  and the new `η`, the value that the verifier's "new target decision" compares.
* `sum_secondSummand`: the second sum-check's claim is true when every answer is the folded word's
  evaluation, `ν_i = f̂(ζ_i)`. `secondSummand_fold`: at `α` the summand is `µ eq⋆(α)` with the
  new `µ`.
* `mleVal_foldWitness_cube`: at a shift query the folded word's evaluation is
  `∑_i eq(γ, i) f_i(x)`, the value that the verifier computes from the opened symbols.
* `evalPoints_zero`, `evalPoints_ood`, `evalPoints_shift`: the points of `evalPoints`.

One step from `ℓ₁` fresh pairs and `ℓ₂` old accumulators:

* `stepOpened_fresh`, `stepOpened_old`: with `ℓ₁ + ℓ₂ ≤ 2^λ`, every input has its place in the
  family.
* `stepOpened_valid`: satisfying fresh pairs and old accumulators in the relation give a family in
  which each word encodes its message and each claim holds. It speaks of the family's points and
  needs no bound: past `2^λ` inputs the family holds the first `2^λ`, and the statement is of
  those.
* `accumulate_complete`: with `ℓ₁ + ℓ₂ ≤ 2^λ`, every input is in the family, the new accumulator
  is in the accumulation relation, and both sum-check claims are true with the reduced claims
  above.
-/

namespace ProtogaLattice.Protocols.HashAccumulation

open Finset ProtogaLattice.RoK ProtogaLattice.Exec

variable {F K Root : Type*} [Field F] [Field K] [Algebra F K] {m κ k ν lam ρ : ℕ}

/-- At a point of the cube the multilinear polynomial through `v` is `v` there. -/
theorem mlFold_cube {V : Type*} [AddCommMonoid V] [Module K V] (i : Fin lam → Bool)
    (v : (Fin lam → Bool) → V) : mlFold (cube i : Fin lam → K) v = v i := by
  simp only [mlFold, eqVal_cube_cube, ite_smul, one_smul, zero_smul, sum_ite_eq, mem_univ,
    ite_true]

theorem encode_mlFold (C : LinearCode K k ν) (γ : Fin lam → K)
    (v : (Fin lam → Bool) → Fin k → K) :
    C.encode (mlFold γ v) = mlFold γ fun i => C.encode (v i) := by
  simp only [mlFold, map_sum, map_smul]

section Family

variable (C : LinearCode K k ν) (S : EquationSystem F m κ k)
  {cs : (Fin lam → Bool) → Claim K m κ ν} {Ws : (Fin lam → Bool) → AccWitness K k ν}

/-- The folded word encodes the folded message. -/
theorem foldWitness_encode (γ : Fin lam → K) (hW : ∀ i, C.encode (Ws i).msg = (Ws i).word) :
    C.encode (foldWitness γ Ws).msg = (foldWitness γ Ws).word := by
  simp only [foldWitness, encode_mlFold, hW]

/-- The new claim holds of the folded word. -/
theorem foldClaim_holds (γ : Fin lam → K) (α : Fin ν → K)
    (cs : (Fin lam → Bool) → Claim K m κ ν) (hW : ∀ i, C.encode (Ws i).msg = (Ws i).word) :
    (foldClaim S γ α cs Ws).Holds C S (foldWitness γ Ws).word := by
  rw [← foldWitness_encode C γ hW]
  refine (Claim.holds_encode_iff C S _ _).mpr ⟨?_, rfl⟩
  rw [foldWitness_encode C γ hW]
  rfl

theorem firstSummand_cube (τ : Fin lam → K) (ω : K)
    (hW : ∀ i, C.encode (Ws i).msg = (Ws i).word) (hc : ∀ i, (cs i).Holds C S (Ws i).word)
    (i : Fin lam → Bool) :
    firstSummand S τ ω cs Ws (cube i) = eqVal τ (cube i) * ((cs i).μ + ω * (cs i).η) := by
  have h := hc i
  rw [← hW i] at h
  obtain ⟨hμ, hη⟩ := (Claim.holds_encode_iff C S _ _).mp h
  rw [hW i] at hμ
  simp only [firstSummand, gVal, mlFold_cube, hμ, hη]

/-- The first sum-check's claim is true: its summand sums over the cube to `σ⁽¹⁾`. -/
theorem sum_firstSummand (τ : Fin lam → K) (ω : K)
    (hW : ∀ i, C.encode (Ws i).msg = (Ws i).word) (hc : ∀ i, (cs i).Holds C S (Ws i).word) :
    ∑ i, firstSummand S τ ω cs Ws (cube i) = firstTarget τ ω cs :=
  sum_congr rfl fun i _ => firstSummand_cube C S τ ω hW hc i

/-- At `γ` the first summand is `eq(τ, γ) (ν₀ + ω η)`, with `ν₀ = f̂(ζ₀)` and the new claim's
`η`. -/
theorem firstSummand_fold (τ : Fin lam → K) (ω : K) (γ : Fin lam → K) (α : Fin ν → K)
    (cs : (Fin lam → Bool) → Claim K m κ ν) (Ws : (Fin lam → Bool) → AccWitness K k ν) :
    firstSummand S τ ω cs Ws γ =
      eqVal τ γ * (mleVal (foldWitness γ Ws).word (foldPoint γ cs) +
        ω * (foldClaim S γ α cs Ws).η) :=
  rfl

/-- At `α` the second summand is `µ eq⋆(α)`, with the new claim's `µ`. -/
theorem secondSummand_fold (ξ : Fin ρ → K) (ζs : (Fin ρ → Bool) → Fin ν → K) (γ : Fin lam → K)
    (α : Fin ν → K) (cs : (Fin lam → Bool) → Claim K m κ ν)
    (Ws : (Fin lam → Bool) → AccWitness K k ν) :
    secondSummand ξ ζs (foldWitness γ Ws).word α = (foldClaim S γ α cs Ws).μ * eqStar ξ ζs α :=
  mul_comm _ _

end Family

/-- The second sum-check's claim is true when every answer is the word's evaluation:
`∑_a eq⋆(a) f(a) = ∑_i eq(i, ξ) f̂(ζ_i)`. -/
theorem sum_secondSummand (ξ : Fin ρ → K) (ζs : (Fin ρ → Bool) → Fin ν → K)
    (f : (Fin ν → Bool) → K) :
    ∑ a, secondSummand ξ ζs f (cube a) = secondTarget ξ fun i => mleVal f (ζs i) := by
  simp only [secondSummand, mleVal_cube, secondTarget]
  simp only [eqStar, mleVal, sum_mul, mul_sum]
  rw [sum_comm]
  refine sum_congr rfl fun i _ => sum_congr rfl fun a _ => ?_
  rw [eqVal_comm (ζs i) (cube a), mul_assoc]

/-- At a shift query `x` the folded word's evaluation is `∑_i eq(γ, i) f_i(x)`. -/
theorem mleVal_foldWitness_cube (γ : Fin lam → K) (Ws : (Fin lam → Bool) → AccWitness K k ν)
    (b : Fin ν → Bool) :
    mleVal (foldWitness γ Ws).word (cube b) = ∑ i, eqVal (cube i) γ * (Ws i).word b := by
  simp only [mleVal_cube, foldWitness, mlFold, Finset.sum_apply, Pi.smul_apply, smul_eq_mul]

section Points

variable {s t : ℕ} (h : 1 + s + t = 2 ^ ρ) (ζ₀ : Fin ν → K) (ood : Fin s → Fin ν → K)
  (shift : Fin t → Fin ν → Bool)

theorem evalPoints_zero :
    evalPoints h ζ₀ ood shift ((binEquiv ρ).symm (Fin.cast h (Fin.castAdd t (Fin.castAdd s 0)))) =
      ζ₀ := by
  simp only [evalPoints, Equiv.apply_symm_apply, Fin.cast_cast, Fin.cast_eq_self, Fin.append_left]

theorem evalPoints_ood (j : Fin s) :
    evalPoints h ζ₀ ood shift ((binEquiv ρ).symm (Fin.cast h (Fin.castAdd t (Fin.natAdd 1 j)))) =
      ood j := by
  simp only [evalPoints, Equiv.apply_symm_apply, Fin.cast_cast, Fin.cast_eq_self, Fin.append_left,
    Fin.append_right]

theorem evalPoints_shift (j : Fin t) :
    evalPoints h ζ₀ ood shift ((binEquiv ρ).symm (Fin.cast h (Fin.natAdd (1 + s) j))) =
      cube (shift j) := by
  simp only [evalPoints, Equiv.apply_symm_apply, Fin.cast_cast, Fin.cast_eq_self,
    Fin.append_right]

end Points

section Step

variable {l₁ l₂ : ℕ} (commit : ((Fin ν → Bool) → K) → Root) (C : LinearCode K k ν)
  (S : EquationSystem F m κ k) (τs : Fin l₁ → Fin m → K) (xs : Fin l₁ → Fin κ → F)
  (ws : Fin l₁ → Fin k → F) (olds : Fin l₂ → AccInstance Root K m κ ν)
  (oldWs : Fin l₂ → AccWitness K k ν)

/-- Fresh pair `j` sits at index `j` of the family. -/
theorem stepOpened_fresh (h : l₁ + l₂ ≤ 2 ^ lam) (j : Fin l₁) :
    stepOpened C S τs xs ws olds oldWs ((binEquiv lam).symm ⟨j.val, by omega⟩) =
      (freshClaim C (τs j) (xs j) (ws j), ⟨freshWord C (ws j), liftMsg (ws j)⟩) :=
  (padCube_symm _ _ h (Fin.castAdd l₂ j)).trans (Fin.append_left _ _ j)

/-- Old accumulator `j` sits at index `ℓ₁ + j` of the family. -/
theorem stepOpened_old (h : l₁ + l₂ ≤ 2 ^ lam) (j : Fin l₂) :
    stepOpened C S τs xs ws olds oldWs ((binEquiv lam).symm ⟨l₁ + j.val, by omega⟩) =
      ((olds j).claim, oldWs j) :=
  (padCube_symm _ _ h (Fin.natAdd l₁ j)).trans (Fin.append_right _ _ j)

/-- Satisfying fresh pairs and old accumulators in the relation give a family in which each word
encodes its message and each claim holds of its word. -/
theorem stepOpened_valid (hsat : S.FamilySat xs ws)
    (hold : ∀ j, AccRelation commit C S (olds j) (oldWs j)) (i : Fin lam → Bool) :
    C.encode (stepWitnesses C S τs xs ws olds oldWs i).msg =
        (stepWitnesses C S τs xs ws olds oldWs i).word ∧
      (stepClaims C S τs xs ws olds oldWs i).Holds C S
        (stepWitnesses C S τs xs ws olds oldWs i).word := by
  unfold stepWitnesses stepClaims stepOpened
  refine padCube_forall (P := fun p : Claim K m κ ν × AccWitness K k ν =>
    C.encode p.2.msg = p.2.word ∧ p.1.Holds C S p.2.word) ?_ (fun j => ?_) i
  · exact ⟨C.encode.map_zero, dummyClaim_holds C S⟩
  · induction j using Fin.addCases with
    | left a =>
      rw [Fin.append_left]
      exact ⟨rfl, freshClaim_holds C S (hsat a) _⟩
    | right b =>
      rw [Fin.append_right]
      exact ⟨(hold b).2.1, (hold b).2.2⟩

/-- Completeness of the algebra of one accumulation step (Construction 10.4 of ePrint 2025/753).
Let the `ℓ₁` fresh pairs and the `ℓ₂` old accumulators fit the family, `ℓ₁ + ℓ₂ ≤ 2^λ`. Then every
input is in the family: fresh pair `j` at index `j` and old accumulator `j` at index `ℓ₁ + j`.
If the fresh pairs satisfy the system over `F` and the old accumulators are in the accumulation
relation, then at every value of the challenges: the new accumulator is in the accumulation
relation; the first sum-check's summand sums to `σ⁽¹⁾` and is `eq(τ, γ) (ν₀ + ω η)` at `γ`; and,
with every answer the new word's evaluation, the second sum-check's summand sums to `σ⁽²⁾` and is
`µ eq⋆(α)` at `α`.

Without the bound `padCube` drops every input from index `2^λ` on, and the other conclusions
would hold of an accumulator of the inputs that remain. -/
theorem accumulate_complete (h : l₁ + l₂ ≤ 2 ^ lam) (hsat : S.FamilySat xs ws)
    (hold : ∀ j, AccRelation commit C S (olds j) (oldWs j)) (τ γ : Fin lam → K) (ω : K)
    (α : Fin ν → K) (ξ : Fin ρ → K) (ζs : (Fin ρ → Bool) → Fin ν → K) :
    let cs := stepClaims (lam := lam) C S τs xs ws olds oldWs
    let Ws := stepWitnesses (lam := lam) C S τs xs ws olds oldWs
    let acc := accumulate commit C S lam τs γ α xs ws olds oldWs
    (∀ j : Fin l₁, (cs ((binEquiv lam).symm ⟨j.val, by omega⟩),
        Ws ((binEquiv lam).symm ⟨j.val, by omega⟩)) =
      (freshClaim C (τs j) (xs j) (ws j), ⟨freshWord C (ws j), liftMsg (ws j)⟩)) ∧
      (∀ j : Fin l₂, (cs ((binEquiv lam).symm ⟨l₁ + j.val, by omega⟩),
        Ws ((binEquiv lam).symm ⟨l₁ + j.val, by omega⟩)) = ((olds j).claim, oldWs j)) ∧
      AccRelation commit C S acc.1 acc.2 ∧
      ∑ i, firstSummand S τ ω cs Ws (cube i) = firstTarget τ ω cs ∧
      firstSummand S τ ω cs Ws γ =
        eqVal τ γ * (mleVal acc.2.word (foldPoint γ cs) + ω * acc.1.claim.η) ∧
      ∑ a, secondSummand ξ ζs acc.2.word (cube a) =
        secondTarget ξ (fun i => mleVal acc.2.word (ζs i)) ∧
      secondSummand ξ ζs acc.2.word α = acc.1.claim.μ * eqStar ξ ζs α := by
  have hv := stepOpened_valid (lam := lam) commit C S τs xs ws olds oldWs hsat hold
  exact ⟨stepOpened_fresh C S τs xs ws olds oldWs h, stepOpened_old C S τs xs ws olds oldWs h,
    ⟨rfl, foldWitness_encode C γ fun i => (hv i).1,
      foldClaim_holds C S γ α _ fun i => (hv i).1⟩,
    sum_firstSummand C S τ ω (fun i => (hv i).1) fun i => (hv i).2, rfl,
    sum_secondSummand ξ ζs _, mul_comm _ _⟩

end Step

end ProtogaLattice.Protocols.HashAccumulation
