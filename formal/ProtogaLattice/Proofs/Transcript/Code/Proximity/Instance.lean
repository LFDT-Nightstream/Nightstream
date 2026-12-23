import ProtogaLattice.Proofs.Transcript.Code.Proximity.BerlekampWelch
import ProtogaLattice.Proofs.Transcript.Code.AgreementInstance

/-!
# Mutual correlated agreement at v1's radius, proved

* `ReedSolomon.mutualCorrelatedAgreement_words_extend`: the extension over a field `K` of the
  Reed-Solomon code on distinct points of `F` has mutual correlated agreement within unique
  decoding at error `n / |K|`, with the challenge in `K`. The extension code is the Reed-Solomon
  code over `K` on the same points (`ReedSolomon.words_extend`).
* `Params.v1ReedSolomonAgreement`: `Params.V1ReedSolomonAgreement K ν k`
  (`Spec.Transcript.Code.AgreementInstance`) holds for every finite extension field `K` of
  `F_q`.
-/

namespace ProtogaLattice.RoK.Code.ReedSolomon

variable {F : Type*} [Field F] (K : Type*) [Field K] [Fintype K] [Algebra F K] {n k e : ℕ}
  {x : Fin n → F}

/-- **Mutual correlated agreement of the extension code within unique decoding.** For the
Reed-Solomon code on `n` distinct points of `F` with `k ≤ n`, its extension code over `K`, the
generator `γ ↦ (1 − γ, γ)` with `γ` in `K`, and `e` disagreements with `2 e < n − k + 1`: the
error is `n / |K|`. -/
theorem mutualCorrelatedAgreement_words_extend (hx : Function.Injective x) (hk : k ≤ n)
    (h2 : 2 * e < n - k + 1) :
    MutualCorrelatedAgreement (((code x hx hk).extend K).words : Set (Fin n → K))
      (pairGen (F := K)) e ((n : ℕ) / Fintype.card K) := by
  classical
  rw [words_extend]
  exact mutualCorrelatedAgreement_words (liftWord_points_injective hx) hk h2

end ProtogaLattice.RoK.Code.ReedSolomon

namespace ProtogaLattice.Params

open ProtogaLattice.RoK.Code

/-- **Mutual correlated agreement of v1's Reed-Solomon code within unique decoding**: the
statement `V1ReedSolomonAgreement`, for every finite extension field `K` of `F_q`. On the `2^ν`
points `2^j` with `ν ≤ 25`, for every `e` with `2 e < 2^ν − k + 1`, at most `2^ν` challenges of
`K` have the event of ePrint 2025/753, Definition 3.15. -/
theorem v1ReedSolomonAgreement (K : Type*) [Field K] [Fintype K] [Algebra (ZMod v1Modulus) K]
    (ν k : ℕ) : V1ReedSolomonAgreement K ν k := by
  classical
  intro hν _ hk e he
  have hx := ReedSolomon.liftWord_points_injective (K := K)
    (v1_geomPoints_injective_of_le (Nat.pow_le_pow_right (by norm_num) hν : 2 ^ ν ≤ 2 ^ 25))
  have h := ReedSolomon.mutualCorrelatedAgreement_words hx hk he
  rwa [Nat.cast_pow, Nat.cast_ofNat] at h

end ProtogaLattice.Params
