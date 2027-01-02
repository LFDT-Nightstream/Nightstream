import ProtogaLattice.Spec.Transcript.Code.AgreementInstance
import ProtogaLattice.Proofs.Transcript.Code.AgreementThird
import ProtogaLattice.Proofs.Transcript.Code.Extension

/-!
# The v1 agreement statement: its generator, its third-distance proof and its code

Facts about the statement `Params.V1ReedSolomonAgreement` (`Spec.Transcript.Code.AgreementInstance`),
which `Params.v1ReedSolomonAgreement` proves.

* `agreementFails_pairGen_iff_lineGen`, `mutualCorrelatedAgreement_pairGen_iff_lineGen`: for a
  linear code the generator `(1 − γ, γ)` of the accumulation step and the generator `(1, α)` of
  the cited theorems have the same failing seeds, on the words `(f₀, f₁)` and `(f₀, f₁ − f₀)`.
  So the hypothesis, stated with `pairGen`, is the cited statement.
* `v1ReedSolomonAgreement_of_three_mul_lt`: the hypothesis's statement holds for `3 e < d`, from
  `mutualCorrelatedAgreement_pairGen_of_three_mul_lt`, since `e + 1 ≤ 2^ν` there.
* `V1ReedSolomonAgreement.extend`: the hypothesis is about the extension code of v1's
  Reed-Solomon code over `F_q`, the code of the two-field accumulation relation.
* `V1ReedSolomonAgreement.uniqueRadius`: it applies at the unique decoding radius.
-/

namespace ProtogaLattice.RoK.Code

open Finset

variable {ι F : Type*} [Fintype ι] [DecidableEq ι] [Field F]

omit [Fintype ι] [DecidableEq ι] in
theorem sum_lineGen (α : F) (g : Fin 2 → ι → F) (j : ι) :
    ∑ i, lineGen α i * g i j = g 0 j + α * g 1 j := by
  simp [Fin.sum_univ_two, lineGen]

/-- For a linear code, the event of Definition 3.15 for `(f₀, f₁)` at `(1 − α, α)` is the event
for `(f₀, f₁ − f₀)` at `(1, α)`. -/
theorem agreementFails_pairGen_iff_lineGen (C : Submodule F (ι → F)) (f : Fin 2 → ι → F) (e : ℕ)
    (α : F) :
    AgreementFails (C : Set (ι → F)) f e (pairGen α) ↔
      AgreementFails (C : Set (ι → F)) ![f 0, f 1 - f 0] e (lineGen α) := by
  unfold AgreementFails
  refine exists_congr fun S => and_congr_right fun _ => and_congr ?_ ?_
  · refine exists_congr fun u => and_congr_right fun _ => forall₂_congr fun j _ => ?_
    have hsum : ∑ i, pairGen α i * f i j =
        ∑ i, lineGen α i * (![f 0, f 1 - f 0] : Fin 2 → ι → F) i j := by
      rw [sum_pairGen, sum_lineGen]
      simp only [Matrix.cons_val_zero, Matrix.cons_val_one, Pi.sub_apply]
      ring
    rw [hsum]
  · rw [← not_iff_not]
    push Not
    simp only [Fin.forall_fin_two, Matrix.cons_val_zero, Matrix.cons_val_one]
    refine and_congr_right fun ⟨v₀, h₀, hv₀⟩ =>
      ⟨fun ⟨v, hv, hvS⟩ => ⟨v - v₀, C.sub_mem hv h₀, fun j hj => by simp [hvS j hj, hv₀ j hj]⟩,
        fun ⟨v, hv, hvS⟩ => ⟨v + v₀, C.add_mem hv h₀, fun j hj => by simp [hvS j hj, hv₀ j hj]⟩⟩

/-- For a linear code, mutual correlated agreement for the generator `(1 − γ, γ)` is mutual
correlated agreement for the generator `(1, α)`, at the same radius and error. -/
theorem mutualCorrelatedAgreement_pairGen_iff_lineGen [Fintype F] (C : Submodule F (ι → F))
    (e : ℕ) (err : ℚ) :
    MutualCorrelatedAgreement (C : Set (ι → F)) (pairGen (F := F)) e err ↔
      MutualCorrelatedAgreement (C : Set (ι → F)) (lineGen (F := F)) e err := by
  classical
  have hcard : ∀ f : Fin 2 → ι → F,
      #{α : F | AgreementFails (C : Set (ι → F)) f e (pairGen α)} =
        #{α : F | AgreementFails (C : Set (ι → F)) ![f 0, f 1 - f 0] e (lineGen α)} := fun f =>
    congrArg card (filter_congr fun α _ => agreementFails_pairGen_iff_lineGen C f e α)
  constructor
  · intro h g
    have hf := h ![g 0, g 0 + g 1]
    have hg : (![(![g 0, g 0 + g 1] : Fin 2 → ι → F) 0,
        (![g 0, g 0 + g 1] : Fin 2 → ι → F) 1 - (![g 0, g 0 + g 1] : Fin 2 → ι → F) 0] :
        Fin 2 → ι → F) = g := by
      funext i
      fin_cases i <;> simp
    rwa [hcard, hg] at hf
  · intro h f
    have hf := h ![f 0, f 1 - f 0]
    rwa [← hcard] at hf

theorem two_mul_uniqueRadius_lt {d : ℕ} (hd : 0 < d) : 2 * uniqueRadius d < d := by
  unfold uniqueRadius
  omega

end ProtogaLattice.RoK.Code

namespace ProtogaLattice.Params

open ProtogaLattice.RoK.Code

variable (K : Type*) [Field K] [Fintype K] [Algebra (ZMod v1Modulus) K] {ν k e : ℕ}

/-- **The proved range of the v1 hypothesis.** For `3 e < d`, with `d = 2^ν − k + 1`, the
statement of `V1ReedSolomonAgreement` holds. -/
theorem v1ReedSolomonAgreement_of_three_mul_lt (hν : ν ≤ 25) (h3 : 3 * e < 2 ^ ν - k + 1) :
    MutualCorrelatedAgreement
      (ReedSolomon.words (liftWord K (ReedSolomon.geomPoints (2 : ZMod v1Modulus) (2 ^ ν))) k :
        Set (Fin (2 ^ ν) → K))
      (pairGen (F := K)) e ((2 : ℚ) ^ ν / Fintype.card K) := by
  classical
  have hx := ReedSolomon.liftWord_points_injective (K := K)
    (v1_geomPoints_injective_of_le (Nat.pow_le_pow_right (by norm_num) hν : 2 ^ ν ≤ 2 ^ 25))
  refine (ReedSolomon.mutualCorrelatedAgreement_words_of_three_mul_lt hx h3).mono le_rfl ?_
  have hle : e + 1 ≤ 2 ^ ν := by
    have := Nat.one_le_two_pow (n := ν)
    omega
  gcongr
  exact_mod_cast hle

variable {K}

/-- The v1 hypothesis is mutual correlated agreement of the extension code over `K` of v1's
Reed-Solomon code over `F_q`. -/
theorem V1ReedSolomonAgreement.extend (h : V1ReedSolomonAgreement K ν k) (hν : ν ≤ 25)
    (hk0 : 0 < k) (hk : k ≤ 2 ^ ν) (he : 2 * e < 2 ^ ν - k + 1) :
    MutualCorrelatedAgreement
      (((ReedSolomon.code (ReedSolomon.geomPoints (2 : ZMod v1Modulus) (2 ^ ν))
        (v1_geomPoints_injective_of_le (Nat.pow_le_pow_right (by norm_num) hν)) hk).extend
          K).words : Set (Fin (2 ^ ν) → K))
      (pairGen (F := K)) e ((2 : ℚ) ^ ν / Fintype.card K) := by
  rw [ReedSolomon.words_extend]
  exact h hν hk0 hk e he

/-- The v1 hypothesis at the unique decoding radius of the code. -/
theorem V1ReedSolomonAgreement.uniqueRadius (h : V1ReedSolomonAgreement K ν k) (hν : ν ≤ 25)
    (hk0 : 0 < k) (hk : k ≤ 2 ^ ν) :
    MutualCorrelatedAgreement
      (ReedSolomon.words (liftWord K (ReedSolomon.geomPoints (2 : ZMod v1Modulus) (2 ^ ν))) k :
        Set (Fin (2 ^ ν) → K))
      (pairGen (F := K)) (uniqueRadius (2 ^ ν - k + 1)) ((2 : ℚ) ^ ν / Fintype.card K) :=
  h hν hk0 hk _ (two_mul_uniqueRadius_lt (Nat.succ_pos _))

end ProtogaLattice.Params
