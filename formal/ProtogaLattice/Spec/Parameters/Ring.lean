import ProtogaLattice.Spec.Parameters.Modulus
import ProtogaLattice.Foundations.Ring.Nega.Challenges

/-!
# v1's ring: `F_q[X]/(X^64 + 1)` over `2^64 − 59`, and Akita's rings `X^d + 1`

Decision records: `paper/decisions/DR-022-field-ring.md` and
`paper/decisions/DR-028-akita-compression.md`. Over `q = 2^64 − 59` (`Spec.Parameters.Modulus`),
`q ≡ 5 (mod 8)`, so `q ≡ 1 (mod 4)` and `q` has order `2^e` modulo `2^{e+2}` for every `e ≥ 1`
(`orderOf_v1Modulus`). Then `X^{2^{e+1}} + 1` is the product of two irreducible factors
`X^{2^e} ∓ r` with `r² = −1` (`Foundations.Ring.Nega.Units`). Every nonzero element of
`F_q[X]/(X^{2^{e+1}} + 1)` with `‖·‖_∞ ≤ B` and `2B² < q` is a unit
(`v1Nega_isUnit_of_infNorm_le`), in particular with `‖·‖_∞ ≤ 4` (`v1Nega_isUnit`). This covers
v1's ring, `d = 64` (`nega64_isUnit`), and Akita's rings, `d = 64` to `2048` (DR-028, unit C1).

`nega64ChallengeSet` is the challenge set `[−2, 2]^64` as a strong sampling set with
`T = 64 · 2 = 128`: differences of challenges have `‖·‖_∞ ≤ 4`. `|C| = 5^64`
(`card_nega64Challenges`).
-/

namespace ProtogaLattice.Params

open Math

/-- `q = 2^64 − 59` has order `2^e` modulo `2^{e+2}` for every `e ≥ 1`, since `q ≡ 5 (mod 8)`. -/
theorem orderOf_v1Modulus {e : ℕ} (he : 1 ≤ e) :
    orderOf (v1Modulus : ZMod (2 ^ (e + 2))) = 2 ^ e :=
  orderOf_two_pow_of_mod_eight v1Modulus_mod_eight he

/-- Every nonzero element of `F_q[X]/(X^{2^{e+1}} + 1)`, `e ≥ 1`, with `‖y‖_∞ ≤ B` and `2B² < q` is
a unit, for `q = 2^64 − 59`. -/
theorem v1Nega_isUnit_of_infNorm_le {e B : ℕ} (he : 1 ≤ e) (hB : 2 * B ^ 2 < v1Modulus)
    {y : NegaQ v1Modulus (2 ^ (e + 1))} (hy0 : y ≠ 0) (hy : negaInfNorm y ≤ B) : IsUnit y :=
  negaIsUnit_of_infNorm_le v1Modulus_mod_four (orderOf_v1Modulus he) hB hy0 hy

/-- Every nonzero element of `F_q[X]/(X^{2^{e+1}} + 1)`, `e ≥ 1`, with `‖y‖_∞ ≤ 4` is a unit. -/
theorem v1Nega_isUnit {e : ℕ} (he : 1 ≤ e) {y : NegaQ v1Modulus (2 ^ (e + 1))} (hy0 : y ≠ 0)
    (hy : negaInfNorm y ≤ 4) : IsUnit y :=
  v1Nega_isUnit_of_infNorm_le he (by norm_num [v1Modulus]) hy0 hy

/-- Every nonzero element of `F_q[X]/(X^64 + 1)` with `‖y‖_∞ ≤ 4` is a unit. -/
theorem nega64_isUnit {y : NegaQ v1Modulus 64} (hy0 : y ≠ 0) (hy : negaInfNorm y ≤ 4) :
    IsUnit y :=
  v1Nega_isUnit (e := 5) (by norm_num) hy0 hy

/-- The challenge set `[−2, 2]^64` over `2^64 − 59`, a strong sampling set with
`T = 64 · 2 = 128`. -/
noncomputable def nega64ChallengeSet : ChallengeSet (negaNorm v1Modulus 64) :=
  negaChallengeSet 2 fun _ hy0 hy => nega64_isUnit hy0 hy

theorem nega64ChallengeSet_T : nega64ChallengeSet.T = 128 := rfl

theorem nega64ChallengeSet_C : nega64ChallengeSet.C = negaChallenges v1Modulus 64 2 := rfl

theorem card_nega64Challenges : (negaChallenges v1Modulus 64 2).card = 5 ^ 64 :=
  card_negaChallenges (by norm_num [v1Modulus])

end ProtogaLattice.Params
