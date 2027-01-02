import ProtogaLattice.Spec.Accumulation.Hash.Rounds
import ProtogaLattice.Spec.Transcript.Code.Basic
import ProtogaLattice.Spec.Parameters.Modulus
import Mathlib.Tactic.NormNum
import tests.Meta.AxiomAudit

/-!
# The error terms of one accumulation step at v1

Paper: ePrint 2025/753, Lemmas 5.11, 6.6, 7.3 and 8.4. Decision record:
`paper/decisions/DR-041-refresh-certificate.md`, section 2. Each `def … : Prop` states one claim
about exact rationals, and the `theorem` after it proves it by computation in the kernel.

The numbers: `ℓ₁ = 65` fresh instances and `ℓ₂ = 1` old accumulator in a family of `2^7` claims
(`λ = 7`); a system of `2^25` equations (`m = 25`) of degree `7`, so a round of the first
sum-check has degree `firstDegree 23 25 7 = 33`; words of length `n = 2^23` at rate `1/16`, so
dimension `2^19`, the column exponent of both step circuits, and distance `d = 2^23 − 2^19 + 1`;
a challenge field of `q^4` elements with `q = 2^64 − 59`; and `2^8` evaluation claims in the
second sum-check (`ρ = 8`), the least power of two that holds `1 + t` of them for `t = 132` and
for `t = 222`.

* `V1StepRadii`: the two radii. `e = 3932160` is the unique decoding radius, the largest with
  `2 e < d`, and `e = 2621440` the largest with `3 e < d`, where the library proves mutual
  correlated agreement (`mutualCorrelatedAgreement_pairGen_of_three_mul_lt`).
* `V1ShiftHalf`: at the unique decoding radius the shift term `((n − e − 1) / n)^t` of
  `shift_density` is at most `2^-120` at `t = 132`, and not at `t = 131`.
* `V1ShiftBiased`: the same with the factor `(1 + n/q)^t` of positions drawn as field elements
  (`shift_density_word`, `CompiledStep.midBound`). So `132` is the least number of shift queries
  with or without the factor.
* `V1ShiftPadding`: `1 + 123 + 132 = 2^8`, and `2^7` does not hold `1 + 132` claims.
* `V1ShiftThird`: at the third-distance radius it is at most `2^-120` at `t = 222`, and not at
  `t = 221`. So `222` is the least such `t`.
* `V1ZeroCheckTerms`: the zero-check terms `m / |K|` of `fresh_step`, `(λ + 1) / |K|` of
  `first_zerocheck_density`, `ρ / |K|` of `second_zerocheck_density`, and `1 / |K|` of one
  coordinate.
* `V1SumCheckTerms`: a round of the first sum-check, `33 / |K|`, and of the second, `2 / |K|`
  (`density_agreeSet_le`).
* `V1AgreementTerms`: the agreement term of a round of the first sum-check is the pair error
  times the number of pairs, at most `2^6` in the first round and `2^7 − 1` over all rounds
  (`mutualCorrelatedAgreement_foldGen`). With the proved pair error `(e + 1) / |K|` at the
  third-distance radius, and with the pair error `n / |K|` of `v1ReedSolomonAgreement` at the
  unique decoding radius.
* `V1FirstRoundTerm`: the two bad sets of the first round of the first sum-check together, at the
  third-distance radius.
-/

namespace ProtogaLattice.Tests.AccumulationStepError

open ProtogaLattice.RoK.Code ProtogaLattice.Protocols.HashAccumulation

local notation "Q" => ProtogaLattice.Params.v1Modulus

/-- At `n = 2^23` and dimension `2^19` the distance is `7864321`. The unique decoding radius is
`3932160`, the largest `e` with `2 e < d`, and `2621440` is the largest `e` with `3 e < d`. -/
def V1StepRadii : Prop :=
  2 ^ 23 - 2 ^ 19 + 1 = 7864321 ∧ uniqueRadius 7864321 = 3932160 ∧
    2 * 3932160 < 7864321 ∧ ¬ 2 * (3932160 + 1) < 7864321 ∧
    3 * 2621440 < 7864321 ∧ ¬ 3 * (2621440 + 1) < 7864321

theorem v1StepRadii : V1StepRadii := by
  refine ⟨by norm_num, by decide, by norm_num, by norm_num, by norm_num, by norm_num⟩

/-- The shift term at the unique decoding radius: at most `2^-120` at `t = 132` and above it at
`t = 131`. -/
def V1ShiftHalf : Prop :=
  (((2 ^ 23 - 3932160 - 1 : ℕ) : ℚ) / (2 ^ 23 : ℕ)) ^ 132 ≤ 1 / 2 ^ 120 ∧
    1 / 2 ^ 120 < (((2 ^ 23 - 3932160 - 1 : ℕ) : ℚ) / (2 ^ 23 : ℕ)) ^ 131

theorem v1ShiftHalf : V1ShiftHalf := by
  constructor <;> norm_num

/-- The shift term at the unique decoding radius with the bias `(1 + 2^23/q)^t` of positions
drawn as field elements: at most `2^-120` at `t = 132` and above it at `t = 131`. -/
def V1ShiftBiased : Prop :=
  (((2 ^ 23 - 3932160 - 1 : ℕ) : ℚ) / (2 ^ 23 : ℕ)) ^ 132 * (1 + (2 : ℚ) ^ 23 / (Q : ℕ)) ^ 132 ≤
      1 / 2 ^ 120 ∧
    1 / 2 ^ 120 <
      (((2 ^ 23 - 3932160 - 1 : ℕ) : ℚ) / (2 ^ 23 : ℕ)) ^ 131 * (1 + (2 : ℚ) ^ 23 / (Q : ℕ)) ^ 131

theorem v1ShiftBiased : V1ShiftBiased := by
  unfold V1ShiftBiased
  rw [ProtogaLattice.Params.v1Modulus_eq]
  constructor <;> norm_num

/-- The evaluation claims of the second sum-check: one for the fold, `123` padding and `132`
shift queries are `2^8`, and `2^7` does not hold the fold's claim and the `132` shift queries. -/
def V1ShiftPadding : Prop :=
  1 + 123 + 132 = 2 ^ 8 ∧ ¬ 1 + 132 ≤ 2 ^ 7

theorem v1ShiftPadding : V1ShiftPadding := by
  constructor <;> norm_num

/-- The shift term at the third-distance radius: at most `2^-120` at `t = 222` and above it at
`t = 221`. -/
def V1ShiftThird : Prop :=
  (((2 ^ 23 - 2621440 - 1 : ℕ) : ℚ) / (2 ^ 23 : ℕ)) ^ 222 ≤ 1 / 2 ^ 120 ∧
    1 / 2 ^ 120 < (((2 ^ 23 - 2621440 - 1 : ℕ) : ℚ) / (2 ^ 23 : ℕ)) ^ 221

theorem v1ShiftThird : V1ShiftThird := by
  constructor <;> norm_num

/-- The zero-check terms over a field of `q^4` elements: `25 / |K|` for a fresh instance,
`(7 + 1) / |K|` for the first sum-check, `8 / |K|` for the second, and `1 / |K|` for one
coordinate. -/
def V1ZeroCheckTerms : Prop :=
  (25 : ℚ) / (Q ^ 4 : ℕ) ≤ 1 / 2 ^ 251 ∧ ((7 + 1 : ℕ) : ℚ) / (Q ^ 4 : ℕ) ≤ 1 / 2 ^ 252 ∧
    (8 : ℚ) / (Q ^ 4 : ℕ) ≤ 1 / 2 ^ 252 ∧ (1 : ℚ) / (Q ^ 4 : ℕ) ≤ 1 / 2 ^ 255

theorem v1ZeroCheckTerms : V1ZeroCheckTerms := by
  refine ⟨?_, ?_, ?_, ?_⟩ <;> norm_num [ProtogaLattice.Params.v1Modulus]

/-- The sum-check terms: the first sum-check's round degree is `33`, and a round has a bad set of
density at most `33 / |K|`; a round of the second has `2 / |K|`. -/
def V1SumCheckTerms : Prop :=
  firstDegree 23 25 7 = 33 ∧ ((firstDegree 23 25 7 : ℕ) : ℚ) / (Q ^ 4 : ℕ) ≤ 1 / 2 ^ 250 ∧
    (2 : ℚ) / (Q ^ 4 : ℕ) ≤ 1 / 2 ^ 254

theorem v1SumCheckTerms : V1SumCheckTerms := by
  have h : firstDegree 23 25 7 = 33 := rfl
  refine ⟨h, ?_, ?_⟩
  · rw [h]
    norm_num [ProtogaLattice.Params.v1Modulus]
  · norm_num [ProtogaLattice.Params.v1Modulus]

/-- The agreement terms. At the third-distance radius with the proved pair error `(e + 1) / |K|`:
`2^6` pairs in the first round, and `2^7 − 1` pairs over the seven rounds. At the unique decoding
radius with the pair error `2^23 / |K|` of `v1ReedSolomonAgreement`: the same two counts. -/
def V1AgreementTerms : Prop :=
  (2 : ℚ) ^ 6 * ((2621440 + 1 : ℕ) / (Q ^ 4 : ℕ)) ≤ 1 / 2 ^ 228 ∧
    ((2 : ℚ) ^ 7 - 1) * ((2621440 + 1 : ℕ) / (Q ^ 4 : ℕ)) ≤ 1 / 2 ^ 227 ∧
    (2 : ℚ) ^ 6 * ((2 : ℚ) ^ 23 / (Q ^ 4 : ℕ)) ≤ 1 / 2 ^ 226 ∧
    ((2 : ℚ) ^ 7 - 1) * ((2 : ℚ) ^ 23 / (Q ^ 4 : ℕ)) ≤ 1 / 2 ^ 226

theorem v1AgreementTerms : V1AgreementTerms := by
  refine ⟨?_, ?_, ?_, ?_⟩ <;> norm_num [ProtogaLattice.Params.v1Modulus]

/-- The first round of the first sum-check at the third-distance radius: the round's bad set and
the agreement failures of its `2^6` pairs have density at most `2^-228` together. -/
def V1FirstRoundTerm : Prop :=
  (33 : ℚ) / (Q ^ 4 : ℕ) + (2 : ℚ) ^ 6 * ((2621440 + 1 : ℕ) / (Q ^ 4 : ℕ)) ≤ 1 / 2 ^ 228

theorem v1FirstRoundTerm : V1FirstRoundTerm := by
  unfold V1FirstRoundTerm
  norm_num [ProtogaLattice.Params.v1Modulus]

end ProtogaLattice.Tests.AccumulationStepError

#audit_axioms ProtogaLattice.Tests.AccumulationStepError.v1StepRadii
#audit_axioms ProtogaLattice.Tests.AccumulationStepError.v1ShiftHalf
#audit_axioms ProtogaLattice.Tests.AccumulationStepError.v1ShiftBiased
#audit_axioms ProtogaLattice.Tests.AccumulationStepError.v1ShiftPadding
#audit_axioms ProtogaLattice.Tests.AccumulationStepError.v1ShiftThird
#audit_axioms ProtogaLattice.Tests.AccumulationStepError.v1ZeroCheckTerms
#audit_axioms ProtogaLattice.Tests.AccumulationStepError.v1SumCheckTerms
#audit_axioms ProtogaLattice.Tests.AccumulationStepError.v1AgreementTerms
#audit_axioms ProtogaLattice.Tests.AccumulationStepError.v1FirstRoundTerm
