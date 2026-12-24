import ProtogaLattice.Proofs.Accumulation.Hash.Sound.Bound
import ProtogaLattice.Proofs.Accumulation.Hash.Proximity.V1
import tests.V1.AccumulationStepError
import tests.Meta.AxiomAudit

/-!
# Knowledge soundness of one accumulation step at v1

Paper: ePrint 2025/753, Theorems 9.1 and B.4. Decision record:
`paper/decisions/DR-041-refresh-certificate.md`, section 2. The instance of
`step_restore_sound` at the numbers of `tests.V1.AccumulationStepError`, with no hypothesis on
the code: its distance, its erasure corrector and its mutual correlated agreement are theorems.

The numbers: the base field of `q = 2^64 − 59` elements; a challenge field `K` over it, of
`q^4` elements in the bound; the Reed-Solomon code of dimension `2^19`, the column exponent of
both step circuits, on the `2^23` points `2^j` at rate `1/16`, extended to `K`; the unique
decoding radius `e = 3932160`; `ℓ₁ = 65` fresh instances and `ℓ₂ = 1` old accumulator among
`2^7` claims; `2^25` equations of degree at most `7`; and `t = 132` shift queries with `s = 123`
padding claims among `2^8` evaluation claims.

* `v1StepCode`, `v1StepParams`, `v1StepCorrector`: the code over the base field, the step's
  parameters, and the erasure corrector by interpolation, read on the cube.
* `v1StepParams_hasDist`, `v1StepCorrector_isErasureCorrector`, `v1StepParams_agreement`: the
  three coding hypotheses of `step_restore_sound`.
* `v1StepError_le`: `stepError ≤ 2^-120` at `|K| = q^4`.
* `v1_step_restore_sound`: against a prover with `q` queries the failure of extraction has
  probability at most `q · 2^-120`.
* `V1StepRestoreSound`: the same statement as a target, for every challenge field of `q^4`
  elements and every system of degree at most `7`.
-/

namespace ProtogaLattice.Tests.AccumulationSound

open ProtogaLattice.RoK.Code ProtogaLattice.Protocols.HashAccumulation ProtogaLattice.Params
  ProtogaLattice.Compression ProtogaLattice.Compression.Game
  ProtogaLattice.Tests.AccumulationStepError

local notation "Q" => ProtogaLattice.Params.v1Modulus

/-- The `2^23` points `2^j` are distinct in the v1 field. -/
theorem v1StepPoints_injective :
    Function.Injective (ReedSolomon.geomPoints (2 : ZMod Q) (2 ^ 23)) :=
  v1_geomPoints_injective_of_le (by norm_num)

/-- The v1 code over the base field: Reed-Solomon of dimension `2^19` on the `2^23` points `2^j`,
rate `1/16`. -/
def v1StepCode : ProtogaLattice.RoK.Code.LinearCode (ZMod Q) (2 ^ 19) (2 ^ 23) :=
  ReedSolomon.code (ReedSolomon.geomPoints (2 : ZMod Q) (2 ^ 23)) v1StepPoints_injective
    (Nat.pow_le_pow_right (by norm_num) (by norm_num))

variable (K : Type) [Field K] [Fintype K] [DecidableEq K] [Algebra (ZMod Q) K] {κ : ℕ}

/-- The parameters of the v1 step for a system of `2^25` equations in `2^19` witness variables:
the extension code on the cube `{0,1}^23`, the declared degree `7`, the unique decoding radius,
`65 + 1` claims among `2^7`, and `1 + 123 + 132 = 2^8` evaluation claims. -/
noncomputable def v1StepParams (S : EquationSystem (ZMod Q) 25 κ (2 ^ 19)) :
    StepParams (ZMod Q) K 25 κ (2 ^ 19) 23 7 65 1 123 132 8 where
  code := (v1StepCode.extend K).onCube
  system := S
  degree := 7
  radius := 3932160
  fits := by norm_num
  points := by norm_num

/-- Erasure correction of the v1 code over `K` by interpolation, read on the cube. -/
def v1StepCorrector : ((Fin 23 → Bool) → Option K) → Option ((Fin 23 → Bool) → K) :=
  cubeCorrector
    (ReedSolomon.correct (liftWord K (ReedSolomon.geomPoints (2 : ZMod Q) (2 ^ 23))) (2 ^ 19))

variable (S : EquationSystem (ZMod Q) 25 κ (2 ^ 19))

omit [Fintype K] in
theorem v1StepParams_hasDist :
    HasDist (Set.range (v1StepParams K S).code.encode) (2 ^ 23 - 2 ^ 19 + 1) := by
  change HasDist (Set.range (v1StepCode.extend K).onCube.encode) _
  rw [hasDist_onCube_extend, v1StepCode, ReedSolomon.words_code]
  exact ReedSolomon.hasDist_words v1StepPoints_injective

omit [Fintype K] in
theorem v1StepCorrector_isErasureCorrector :
    IsErasureCorrector (Set.range (v1StepParams K S).code.encode) (2 ^ 23 - 2 ^ 19 + 1)
      (v1StepCorrector K) := by
  change IsErasureCorrector (Set.range (v1StepCode.extend K).onCube.encode) _ _
  rw [ProtogaLattice.RoK.Code.LinearCode.range_onCube_encode, v1StepCode,
    ReedSolomon.words_extend]
  exact cubeCorrector_isErasureCorrector (ReedSolomon.isErasureCorrector_correct
    (ReedSolomon.liftWord_points_injective v1StepPoints_injective)
    (Nat.pow_le_pow_right (by norm_num) (by norm_num)))

omit [DecidableEq K] in
theorem v1StepParams_agreement :
    MutualCorrelatedAgreement (Set.range (v1StepParams K S).code.encode) (pairGen (F := K))
      (v1StepParams K S).radius ((2 : ℚ) ^ 23 / Fintype.card K) :=
  v1_mutualCorrelatedAgreement_onCube K (ν := 23) (k := 2 ^ 19) (e := 3932160) (by norm_num)
    (by norm_num) (Nat.pow_le_pow_right (by norm_num) (by norm_num)) (by norm_num)

omit [DecidableEq K] in
/-- **The step's error at v1 is at most `2^-120`** over a challenge field of `q^4` elements: the
largest term is the shift queries' (`v1ShiftHalf`). -/
theorem v1StepError_le (hK : Fintype.card K = Q ^ 4) :
    stepError (v1StepParams K S) ((2 : ℚ) ^ 23 / Fintype.card K) ≤ 1 / 2 ^ 120 := by
  have hshift : (((2 ^ 23 - 3932160 - 1 : ℕ) : ℝ) / (2 ^ 23 : ℕ)) ^ 132 ≤ 1 / 2 ^ 120 := by
    have h := (Rat.cast_le (K := ℝ)).mpr v1ShiftHalf.1
    simp only [Rat.cast_pow, Rat.cast_div, Rat.cast_natCast, Rat.cast_one, Rat.cast_ofNat] at h
    exact h
  have hround : ((33 : ℕ) : ℝ) / (Q ^ 4 : ℕ) ≤ 1 / 2 ^ 250 := by
    have h := (Rat.cast_le (K := ℝ)).mpr v1SumCheckTerms.2.1
    rw [v1SumCheckTerms.1] at h
    simp only [Rat.cast_pow, Rat.cast_div, Rat.cast_natCast, Rat.cast_one, Rat.cast_ofNat] at h
    exact h
  have hsecond : (2 : ℝ) / (Q ^ 4 : ℕ) ≤ 1 / 2 ^ 254 := by
    have h := (Rat.cast_le (K := ℝ)).mpr v1SumCheckTerms.2.2
    simp only [Rat.cast_pow, Rat.cast_div, Rat.cast_natCast, Rat.cast_one, Rat.cast_ofNat] at h
    exact h
  have hagree : (2 : ℝ) ^ 6 * ((2 : ℝ) ^ 23 / (Q ^ 4 : ℕ)) ≤ 1 / 2 ^ 226 := by
    have h := (Rat.cast_le (K := ℝ)).mpr v1AgreementTerms.2.2.1
    simp only [Rat.cast_pow, Rat.cast_div, Rat.cast_natCast, Rat.cast_one, Rat.cast_ofNat,
      Rat.cast_mul] at h
    exact h
  have hdeg : (v1StepParams K S).roundDegree = 33 := rfl
  unfold stepError
  rw [hdeg, hK]
  refine max_le (max_le ?_ hshift) (hsecond.trans (by norm_num))
  have hsum := add_le_add hround hagree
  simp only [Rat.cast_pow, Rat.cast_div, Rat.cast_natCast, Rat.cast_ofNat]
  exact hsum.trans (by norm_num)

/-- **State-restoration knowledge soundness of the v1 accumulation step.** For a challenge field
of `q^4` elements and a system of `2^25` equations of degree at most `7`: against every prover
that asks for at most `n` challenges and then names a path of the step's game, the probability
that the path ends in an outcome from which the erasure-correcting extractor fails is at most
`n · 2^-120`. The extractor fails on an outcome when some codeword within the unique decoding
radius of the new word satisfies the new claim, and yet the extractor does not return fresh
witnesses over the v1 field that satisfy the system, with codewords within the radius of the
fresh words, and an old accumulator witness whose codeword is within the radius of the old word
and satisfies the old claim (`Extracts`). The extractor decodes in the coordinates `coords` of
`K` over the v1 field, which may be any. -/
theorem v1_step_restore_sound {e : ℕ} (coords : K ≃ₗ[ZMod Q] (Fin e → ZMod Q))
    (hK : Fintype.card K = Q ^ 4) (hS : S.degree ≤ 7)
    (st : Strategy (Option (Option (Outcome (ZMod Q) K 25 κ 23 7 65 1 132 8)))) (n : ℕ) :
    prob st (restore (stepGame (v1StepParams K S)) n [])
        (fun r => ¬ ∀ res, r = some res → ∀ o, res = some o →
          Extracts (v1StepParams K S) v1StepCode coords (v1StepCorrector K) o) ≤
      n * (1 / 2 ^ 120) :=
  (step_restore_sound (v1StepParams K S) v1StepCode coords rfl (v1StepParams_hasDist K S)
    (by norm_num [v1StepParams]) (v1StepCorrector_isErasureCorrector K S) hS (by positivity)
    (v1StepParams_agreement K S) st n).trans
    (mul_le_mul_of_nonneg_left (v1StepError_le K S hK) (Nat.cast_nonneg n))

/-- **State-restoration knowledge soundness of the v1 accumulation step, with every coding
hypothesis discharged.** For every challenge field `K` of `q^4` elements over `q = 2^64 − 59` and
every system of `2^25` equations of degree at most `7` in `2^19` witness variables: against every
prover that asks for at most `n` challenges and then names a path of the step's game, the
probability that the path ends in an outcome without `Extracts` is at most `n · 2^-120`, for the
extractor in any coordinates of `K` over the v1 field. The hypotheses are the field's size and
the system's degree. -/
def V1StepRestoreSound : Prop :=
  ∀ (K : Type) [Field K] [Fintype K] [DecidableEq K] [Algebra (ZMod Q) K] {κ : ℕ}
    (S : EquationSystem (ZMod Q) 25 κ (2 ^ 19)) {e : ℕ} (coords : K ≃ₗ[ZMod Q] (Fin e → ZMod Q)),
    Fintype.card K = Q ^ 4 → S.degree ≤ 7 →
    ∀ (st : Strategy (Option (Option (Outcome (ZMod Q) K 25 κ 23 7 65 1 132 8)))) (n : ℕ),
      prob st (restore (stepGame (v1StepParams K S)) n [])
          (fun r => ¬ ∀ res, r = some res → ∀ o, res = some o →
            Extracts (v1StepParams K S) v1StepCode coords (v1StepCorrector K) o) ≤
        n * (1 / 2 ^ 120)

theorem v1StepRestoreSound : V1StepRestoreSound :=
  fun K _ _ _ _ _ S _ coords hK hS st n => v1_step_restore_sound K S coords hK hS st n

end ProtogaLattice.Tests.AccumulationSound

#audit_axioms ProtogaLattice.Tests.AccumulationSound.v1StepPoints_injective
#audit_axioms ProtogaLattice.Tests.AccumulationSound.v1StepParams_hasDist
#audit_axioms ProtogaLattice.Tests.AccumulationSound.v1StepCorrector_isErasureCorrector
#audit_axioms ProtogaLattice.Tests.AccumulationSound.v1StepParams_agreement
#audit_axioms ProtogaLattice.Tests.AccumulationSound.v1StepError_le
#audit_axioms ProtogaLattice.Tests.AccumulationSound.v1_step_restore_sound
#audit_axioms ProtogaLattice.Tests.AccumulationSound.v1StepRestoreSound
