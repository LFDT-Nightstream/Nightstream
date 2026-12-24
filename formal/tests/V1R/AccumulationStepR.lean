import ProtogaLattice.Proofs.Accumulation.Hash.Sound.Bound
import ProtogaLattice.Proofs.Accumulation.Hash.Proximity.V1
import tests.Meta.AxiomAudit

/-!
# One accumulation step at variant R's sizes

Paper: ePrint 2025/753, Lemmas 5.11, 6.6, 7.3 and 8.4, Theorems 9.1 and B.4. Decision record:
`paper/decisions/DR-041-refresh-certificate.md`. Roadmap of variant R, unit U10. The instance of
`step_restore_sound` that `tests.V1.AccumulationSound` gives at column exponent 19, at the sizes
of the refresh circuit that verifies a certificate in-circuit, with no hypothesis on the code.

The numbers: the base field of `q = 2^64 − 59` elements; a challenge field `K` over it, of `q^4`
elements in the bound; the Reed-Solomon code of dimension `2^21`, the column exponent of both
step circuits, on the `2^25` points `2^j` at rate `1/16`, extended to `K`; distance
`d = 2^25 − 2^21 + 1 = 31457281` and unique decoding radius `e = 15728640`; `ℓ₁ = 65` fresh
instances and `ℓ₂ = 1` old accumulator among `2^7` claims; `2^26` equations of degree at most
`7`; and `t = 132` shift queries with `s = 123` padding claims among `2^8` evaluation claims.

The evaluation points are the powers `1, 2, 4, …, 2^(2^25 − 1)` of `2` in `F_q`
(`ReedSolomon.geomPoints`), distinct by `Params.v1_geomPoints_injective_of_le`. They are not a
subgroup: `q − 1` is `4` times an odd number (`rModulus_twoAdicity`), so `F_q` has no subgroup of
order `2^25`.

* `RStepRadii`, `RShiftHalf`, `RShiftBiased`, `RShiftPadding`: the radius, and `132` as the
  least number of shift queries for a shift term of at most `2^-120`, with and without the bias
  `(1 + 2^25/q)^t` of positions drawn as field elements, and the padding `1 + 123 + 132 = 2^8`.
* `RFirstRoundNumbers`: a round of the first sum-check has degree `34` at `2^26` equations of
  degree at most `7`, one more than at `2^25` equations.
* `RZeroCheckTerms`, `RSumCheckTerms`, `RAgreementTerms`: the terms over `q^4` elements.
* `rStepCode`, `rStepParams`, `rStepCorrector`: the code over the base field, the step's
  parameters, and the erasure corrector by interpolation, read on the cube.
* `rStepParams_hasDist`, `rStepCorrector_isErasureCorrector`, `rStepParams_agreement`: the three
  coding hypotheses of `step_restore_sound`.
* `rStepError_le`: `stepError ≤ 2^-120` at `|K| = q^4`.
* `r_step_restore_sound`: against a prover with `n` queries the failure of extraction has
  probability at most `n · 2^-120`.
-/

namespace ProtogaLattice.Tests.AccumulationStepR

open ProtogaLattice.RoK.Code ProtogaLattice.Protocols.HashAccumulation ProtogaLattice.Params
  ProtogaLattice.Compression ProtogaLattice.Compression.Game

local notation "Q" => ProtogaLattice.Params.v1Modulus

/-! ## The numbers -/

/-- `q − 1` is `4` times an odd number, so no subgroup of `F_q` has order `8`, and none has
order `2^25`. -/
theorem rModulus_twoAdicity : (Q - 1) % 8 = 4 ∧ ¬ 2 ^ 25 ∣ Q - 1 := by
  rw [ProtogaLattice.Params.v1Modulus_eq]
  constructor <;> norm_num

/-- At `n = 2^25` and dimension `2^21` the distance is `31457281`. The unique decoding radius is
`15728640`, the largest `e` with `2 e < d`. -/
def RStepRadii : Prop :=
  2 ^ 25 - 2 ^ 21 + 1 = 31457281 ∧ uniqueRadius 31457281 = 15728640 ∧
    2 * 15728640 < 31457281 ∧ ¬ 2 * (15728640 + 1) < 31457281

theorem rStepRadii : RStepRadii := by
  refine ⟨by norm_num, by decide, by norm_num, by norm_num⟩

/-- The shift term at the unique decoding radius: at most `2^-120` at `t = 132` and above it at
`t = 131`. -/
def RShiftHalf : Prop :=
  (((2 ^ 25 - 15728640 - 1 : ℕ) : ℚ) / (2 ^ 25 : ℕ)) ^ 132 ≤ 1 / 2 ^ 120 ∧
    1 / 2 ^ 120 < (((2 ^ 25 - 15728640 - 1 : ℕ) : ℚ) / (2 ^ 25 : ℕ)) ^ 131

theorem rShiftHalf : RShiftHalf := by
  constructor <;> norm_num

/-- The shift term at the unique decoding radius with the bias `(1 + 2^25/q)^t` of positions
drawn as field elements: at most `2^-120` at `t = 132` and above it at `t = 131`. So `132` is the
least number of shift queries with or without the bias. -/
def RShiftBiased : Prop :=
  (((2 ^ 25 - 15728640 - 1 : ℕ) : ℚ) / (2 ^ 25 : ℕ)) ^ 132 * (1 + (2 : ℚ) ^ 25 / (Q : ℕ)) ^ 132 ≤
      1 / 2 ^ 120 ∧
    1 / 2 ^ 120 <
      (((2 ^ 25 - 15728640 - 1 : ℕ) : ℚ) / (2 ^ 25 : ℕ)) ^ 131 * (1 + (2 : ℚ) ^ 25 / (Q : ℕ)) ^ 131

theorem rShiftBiased : RShiftBiased := by
  unfold RShiftBiased
  rw [ProtogaLattice.Params.v1Modulus_eq]
  constructor <;> norm_num

/-- The evaluation claims of the second sum-check: one for the fold, `123` padding and `132`
shift queries are `2^8`, and `2^7` does not hold the fold's claim and the `132` shift queries. -/
def RShiftPadding : Prop :=
  1 + 123 + 132 = 2 ^ 8 ∧ ¬ 1 + 132 ≤ 2 ^ 7

theorem rShiftPadding : RShiftPadding := by
  constructor <;> norm_num

/-- `1 + max (ν + 1) (m + 7)` at `m = 26` is `34` for every `ν ≤ 31`, so at variant R's
`ν = 25`. At `m = 25` and `ν = 23`, the sizes of `tests.V1.AccumulationStepError`, it is `33`. -/
def RFirstRoundNumbers : Prop :=
  (∀ ν ≤ 31, firstDegree ν 26 7 = 34) ∧ firstDegree 25 26 7 = 34 ∧ firstDegree 23 25 7 = 33

theorem rFirstRoundNumbers : RFirstRoundNumbers := by
  refine ⟨fun ν hν => ?_, rfl, rfl⟩
  unfold firstDegree
  omega

/-- The zero-check terms over a field of `q^4` elements: `26 / |K|` for a fresh instance,
`(7 + 1) / |K|` for the first sum-check, `8 / |K|` for the second, and `1 / |K|` for one
coordinate. -/
def RZeroCheckTerms : Prop :=
  (26 : ℚ) / (Q ^ 4 : ℕ) ≤ 1 / 2 ^ 251 ∧ ((7 + 1 : ℕ) : ℚ) / (Q ^ 4 : ℕ) ≤ 1 / 2 ^ 252 ∧
    (8 : ℚ) / (Q ^ 4 : ℕ) ≤ 1 / 2 ^ 252 ∧ (1 : ℚ) / (Q ^ 4 : ℕ) ≤ 1 / 2 ^ 255

theorem rZeroCheckTerms : RZeroCheckTerms := by
  refine ⟨?_, ?_, ?_, ?_⟩ <;> norm_num [ProtogaLattice.Params.v1Modulus]

/-- The sum-check terms: a round of the first sum-check has a bad set of density at most
`34 / |K|`, and a round of the second `2 / |K|`. -/
def RSumCheckTerms : Prop :=
  ((firstDegree 25 26 7 : ℕ) : ℚ) / (Q ^ 4 : ℕ) ≤ 1 / 2 ^ 250 ∧
    (2 : ℚ) / (Q ^ 4 : ℕ) ≤ 1 / 2 ^ 254

theorem rSumCheckTerms : RSumCheckTerms := by
  have h : firstDegree 25 26 7 = 34 := rfl
  refine ⟨?_, ?_⟩
  · rw [h]
    norm_num [ProtogaLattice.Params.v1Modulus]
  · norm_num [ProtogaLattice.Params.v1Modulus]

/-- The agreement terms at the unique decoding radius with the pair error `2^25 / |K|` of
`Params.v1ReedSolomonAgreement`: `2^6` pairs in the first round, and `2^7 − 1` pairs over the
seven rounds. -/
def RAgreementTerms : Prop :=
  (2 : ℚ) ^ 6 * ((2 : ℚ) ^ 25 / (Q ^ 4 : ℕ)) ≤ 1 / 2 ^ 224 ∧
    ((2 : ℚ) ^ 7 - 1) * ((2 : ℚ) ^ 25 / (Q ^ 4 : ℕ)) ≤ 1 / 2 ^ 224

theorem rAgreementTerms : RAgreementTerms := by
  refine ⟨?_, ?_⟩ <;> norm_num [ProtogaLattice.Params.v1Modulus]

/-! ## The code and the step -/

/-- The `2^25` points `2^j` are distinct in the v1 field. -/
theorem rStepPoints_injective :
    Function.Injective (ReedSolomon.geomPoints (2 : ZMod Q) (2 ^ 25)) :=
  v1_geomPoints_injective_of_le le_rfl

/-- The code of variant R over the base field: Reed-Solomon of dimension `2^21` on the `2^25`
points `2^j`, rate `1/16`. -/
def rStepCode : ProtogaLattice.RoK.Code.LinearCode (ZMod Q) (2 ^ 21) (2 ^ 25) :=
  ReedSolomon.code (ReedSolomon.geomPoints (2 : ZMod Q) (2 ^ 25)) rStepPoints_injective
    (Nat.pow_le_pow_right (by norm_num) (by norm_num))

variable (K : Type) [Field K] [Fintype K] [DecidableEq K] [Algebra (ZMod Q) K] {κ : ℕ}

/-- The parameters of variant R's step for a system of `2^26` equations in `2^21` witness
variables: the extension code on the cube `{0,1}^25`, the declared degree `7`, the unique
decoding radius, `65 + 1` claims among `2^7`, and `1 + 123 + 132 = 2^8` evaluation claims. -/
noncomputable def rStepParams (S : EquationSystem (ZMod Q) 26 κ (2 ^ 21)) :
    StepParams (ZMod Q) K 26 κ (2 ^ 21) 25 7 65 1 123 132 8 where
  code := (rStepCode.extend K).onCube
  system := S
  degree := 7
  radius := 15728640
  fits := by norm_num
  points := by norm_num

/-- Erasure correction of variant R's code over `K` by interpolation, read on the cube. -/
def rStepCorrector : ((Fin 25 → Bool) → Option K) → Option ((Fin 25 → Bool) → K) :=
  cubeCorrector
    (ReedSolomon.correct (liftWord K (ReedSolomon.geomPoints (2 : ZMod Q) (2 ^ 25))) (2 ^ 21))

variable (S : EquationSystem (ZMod Q) 26 κ (2 ^ 21))

omit [Fintype K] in
/-- The code of variant R has distance `2^25 − 2^21 + 1`. -/
theorem rStepParams_hasDist :
    HasDist (Set.range (rStepParams K S).code.encode) (2 ^ 25 - 2 ^ 21 + 1) := by
  change HasDist (Set.range (rStepCode.extend K).onCube.encode) _
  rw [hasDist_onCube_extend, rStepCode, ReedSolomon.words_code]
  exact ReedSolomon.hasDist_words rStepPoints_injective

omit [Fintype K] in
/-- Interpolation corrects the erasures of variant R's code up to its distance. -/
theorem rStepCorrector_isErasureCorrector :
    IsErasureCorrector (Set.range (rStepParams K S).code.encode) (2 ^ 25 - 2 ^ 21 + 1)
      (rStepCorrector K) := by
  change IsErasureCorrector (Set.range (rStepCode.extend K).onCube.encode) _ _
  rw [ProtogaLattice.RoK.Code.LinearCode.range_onCube_encode, rStepCode,
    ReedSolomon.words_extend]
  exact cubeCorrector_isErasureCorrector (ReedSolomon.isErasureCorrector_correct
    (ReedSolomon.liftWord_points_injective rStepPoints_injective)
    (Nat.pow_le_pow_right (by norm_num) (by norm_num)))

omit [DecidableEq K] in
/-- Variant R's code has mutual correlated agreement for the pair generator at the unique
decoding radius, with error `2^25 / |K|`. -/
theorem rStepParams_agreement :
    MutualCorrelatedAgreement (Set.range (rStepParams K S).code.encode) (pairGen (F := K))
      (rStepParams K S).radius ((2 : ℚ) ^ 25 / Fintype.card K) :=
  v1_mutualCorrelatedAgreement_onCube K (ν := 25) (k := 2 ^ 21) (e := 15728640) le_rfl
    (by norm_num) (Nat.pow_le_pow_right (by norm_num) (by norm_num)) (by norm_num)

omit [DecidableEq K] in
/-- **The step's error at variant R's sizes is at most `2^-120`** over a challenge field of `q^4`
elements: the largest term is the shift queries' (`rShiftHalf`). -/
theorem rStepError_le (hK : Fintype.card K = Q ^ 4) :
    stepError (rStepParams K S) ((2 : ℚ) ^ 25 / Fintype.card K) ≤ 1 / 2 ^ 120 := by
  have hshift : (((2 ^ 25 - 15728640 - 1 : ℕ) : ℝ) / (2 ^ 25 : ℕ)) ^ 132 ≤ 1 / 2 ^ 120 := by
    have h := (Rat.cast_le (K := ℝ)).mpr rShiftHalf.1
    simp only [Rat.cast_pow, Rat.cast_div, Rat.cast_natCast, Rat.cast_one, Rat.cast_ofNat] at h
    exact h
  have hround : ((34 : ℕ) : ℝ) / (Q ^ 4 : ℕ) ≤ 1 / 2 ^ 250 := by
    have h := (Rat.cast_le (K := ℝ)).mpr rSumCheckTerms.1
    rw [rFirstRoundNumbers.2.1] at h
    simp only [Rat.cast_pow, Rat.cast_div, Rat.cast_natCast, Rat.cast_one, Rat.cast_ofNat] at h
    exact h
  have hsecond : (2 : ℝ) / (Q ^ 4 : ℕ) ≤ 1 / 2 ^ 254 := by
    have h := (Rat.cast_le (K := ℝ)).mpr rSumCheckTerms.2
    simp only [Rat.cast_pow, Rat.cast_div, Rat.cast_natCast, Rat.cast_one, Rat.cast_ofNat] at h
    exact h
  have hagree : (2 : ℝ) ^ 6 * ((2 : ℝ) ^ 25 / (Q ^ 4 : ℕ)) ≤ 1 / 2 ^ 224 := by
    have h := (Rat.cast_le (K := ℝ)).mpr rAgreementTerms.1
    simp only [Rat.cast_pow, Rat.cast_div, Rat.cast_natCast, Rat.cast_one, Rat.cast_ofNat,
      Rat.cast_mul] at h
    exact h
  have hdeg : (rStepParams K S).roundDegree = 34 := rfl
  unfold stepError
  rw [hdeg, hK]
  refine max_le (max_le ?_ hshift) (hsecond.trans (by norm_num))
  have hsum := add_le_add hround hagree
  simp only [Rat.cast_pow, Rat.cast_div, Rat.cast_natCast, Rat.cast_ofNat]
  exact hsum.trans (by norm_num)

/-- **State-restoration knowledge soundness of the accumulation step at variant R's sizes.** For
a challenge field of `q^4` elements and a system of `2^26` equations of degree at most `7` in
`2^21` witness variables: against every prover that asks for at most `n` challenges and then
names a path of the step's game, the probability that the path ends in an outcome from which the
erasure-correcting extractor fails (`Extracts`) is at most `n · 2^-120`. The extractor decodes in
the coordinates `coords` of `K` over the v1 field, which may be any. The hypotheses are the
field's size and the system's degree. -/
theorem r_step_restore_sound {e : ℕ} (coords : K ≃ₗ[ZMod Q] (Fin e → ZMod Q))
    (hK : Fintype.card K = Q ^ 4) (hS : S.degree ≤ 7)
    (st : Strategy (Option (Option (Outcome (ZMod Q) K 26 κ 25 7 65 1 132 8)))) (n : ℕ) :
    prob st (restore (stepGame (rStepParams K S)) n [])
        (fun r => ¬ ∀ res, r = some res → ∀ o, res = some o →
          Extracts (rStepParams K S) rStepCode coords (rStepCorrector K) o) ≤
      n * (1 / 2 ^ 120) :=
  (step_restore_sound (rStepParams K S) rStepCode coords rfl (rStepParams_hasDist K S)
    (by norm_num [rStepParams]) (rStepCorrector_isErasureCorrector K S) hS (by positivity)
    (rStepParams_agreement K S) st n).trans
    (mul_le_mul_of_nonneg_left (rStepError_le K S hK) (Nat.cast_nonneg n))

end ProtogaLattice.Tests.AccumulationStepR

#audit_axioms ProtogaLattice.Tests.AccumulationStepR.rModulus_twoAdicity
#audit_axioms ProtogaLattice.Tests.AccumulationStepR.rStepRadii
#audit_axioms ProtogaLattice.Tests.AccumulationStepR.rShiftHalf
#audit_axioms ProtogaLattice.Tests.AccumulationStepR.rShiftBiased
#audit_axioms ProtogaLattice.Tests.AccumulationStepR.rShiftPadding
#audit_axioms ProtogaLattice.Tests.AccumulationStepR.rFirstRoundNumbers
#audit_axioms ProtogaLattice.Tests.AccumulationStepR.rZeroCheckTerms
#audit_axioms ProtogaLattice.Tests.AccumulationStepR.rSumCheckTerms
#audit_axioms ProtogaLattice.Tests.AccumulationStepR.rAgreementTerms
#audit_axioms ProtogaLattice.Tests.AccumulationStepR.rStepPoints_injective
#audit_axioms ProtogaLattice.Tests.AccumulationStepR.rStepParams_hasDist
#audit_axioms ProtogaLattice.Tests.AccumulationStepR.rStepCorrector_isErasureCorrector
#audit_axioms ProtogaLattice.Tests.AccumulationStepR.rStepParams_agreement
#audit_axioms ProtogaLattice.Tests.AccumulationStepR.rStepError_le
#audit_axioms ProtogaLattice.Tests.AccumulationStepR.r_step_restore_sound
