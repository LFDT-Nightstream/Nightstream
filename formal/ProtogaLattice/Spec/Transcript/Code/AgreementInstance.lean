import ProtogaLattice.Spec.Transcript.Code.Agreement
import ProtogaLattice.Spec.Transcript.Code.Extension
import ProtogaLattice.Spec.Transcript.Code.ReedSolomon
import ProtogaLattice.Spec.Parameters.Modulus

/-!
# Mutual correlated agreement at v1's radius

`MutualCorrelatedAgreement` (`Spec.Transcript.Code.Agreement`) has the code, the generator, the
radius and the error as parameters. This file fixes them at the values of
`paper/decisions/DR-041-refresh-certificate.md`: the Reed-Solomon code on v1's points over the
challenge field, the pair generator, the unique decoding radius, and the error of the cited
theorem.

* `lineGen`: the generator `α ↦ (1, α)` of the cited theorems. For a linear code it has the
  property exactly when `pairGen` has (`mutualCorrelatedAgreement_pairGen_iff_lineGen`,
  `Proofs.Transcript.Code.AgreementInstance`).
* `Params.V1ReedSolomonAgreement K ν k`: the statement. `Params.v1ReedSolomonAgreement`
  (`Proofs.Transcript.Code.Proximity.Instance`) proves it.
-/

namespace ProtogaLattice.RoK.Code

variable {F : Type*} [Field F]

/-- The generator `α ↦ (1, α)` of a combination of two words, the line `f₀ + α f₁`: the
generator of Ben-Sasson, Carmon, Ishai, Kopparty and Saraf, ePrint 2020/654, Theorem 4.1, and of
WHIR, ePrint 2024/1586, Theorem 4.8 and Corollary 4.11, at two words. -/
def lineGen (α : F) : Fin 2 → F := ![1, α]

end ProtogaLattice.RoK.Code

namespace ProtogaLattice.Params

open ProtogaLattice.RoK.Code

/-- **Mutual correlated agreement of v1's Reed-Solomon code within unique decoding**, proved as
`Params.v1ReedSolomonAgreement`.

The code is the Reed-Solomon code of dimension `k` on the `2^ν` points `1, 2, …, 2^(2^ν − 1)` of
`F_q`, `q = 2^64 − 59`, over an extension field `K` of `F_q`: the evaluations at those points of
the polynomials over `K` of degree below `k`. Its distance is `d = 2^ν − k + 1`
(`ReedSolomon.hasDist_words`). It is the extension code of the Reed-Solomon code over `F_q`
(`ReedSolomon.words_extend`).

The generator is `pairGen`, `γ ↦ (1 − γ, γ)`, with the seed `γ` uniform in `K`. The statement:
for every `e` with `2 e < d` and every two words over `K`, at most `2^ν` seeds `γ` have the event
of ePrint 2025/753, Definition 3.15 (`AgreementFails`). The error is `2^ν / |K|`.

Sources. Lean proves both statements (`ReedSolomon.lineAgreement_words`,
`mutualCorrelatedAgreement_pairGen_of_lineAgreement`).

* Ben-Sasson, Carmon, Ishai, Kopparty and Saraf, ePrint 2020/654, Theorem 4.1: for a
  Reed-Solomon code `V` of rate `ρ` on any `n` points of a field and `δ ≤ (1 − ρ) / 2`, if more
  than `n` field elements `z` have `u₀ + z u₁` within `δ` of `V`, then codewords `v₀`, `v₁` agree
  with `u₀`, `u₁` off one set of at most `δ n` positions. Applied with the field `K` and the
  points in `F_q ⊆ K`. Its bound `δ ≤ (1 − ρ) / 2` is `2 e ≤ n − k`, which is `2 e < d`.
* WHIR, ePrint 2024/1586, Lemma 4.10: within half the distance of a linear code, that
  implication gives mutual correlated agreement at the same error, here `n / |K|`. As printed,
  the lemma's bound has `min` where its proof and Corollary 4.11 need `max`. Corollary 4.11
  states the result for `δ` below `(1 − ρ) / 2` strictly, one position short of `2 e < d` when
  `n − k` is even. The statement here is the lemma applied to Theorem 4.1, which covers
  `δ = (1 − ρ) / 2`.

Both sources state the generator `(1, α)`, `lineGen`. For a linear code the two generators have
the same failing seeds on the words `(f₀, f₁ − f₀)` and `(f₀, f₁)`
(`agreementFails_pairGen_iff_lineGen`), so the statement is the cited one.

`v1ReedSolomonAgreement_of_three_mul_lt` is a second proof for `3 e < d`, at the smaller error
`(e + 1) / |K|`.

The bounds `ν ≤ 25` and `0 < k ≤ 2^ν` are DR-041's. For `ν ≤ 25` the points are distinct
(`v1_geomPoints_injective_of_le`). -/
def V1ReedSolomonAgreement (K : Type*) [Field K] [Fintype K] [Algebra (ZMod v1Modulus) K]
    (ν k : ℕ) : Prop :=
  ν ≤ 25 → 0 < k → k ≤ 2 ^ ν → ∀ e : ℕ, 2 * e < 2 ^ ν - k + 1 →
    MutualCorrelatedAgreement
      (ReedSolomon.words (liftWord K (ReedSolomon.geomPoints (2 : ZMod v1Modulus) (2 ^ ν))) k :
        Set (Fin (2 ^ ν) → K))
      (pairGen (F := K)) e ((2 : ℚ) ^ ν / Fintype.card K)

end ProtogaLattice.Params
