import ProtogaLattice.Spec.Transcript.Code.Basic
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Data.Fin.VecNotation

/-!
# Mutual correlated agreement

The property of a code that WARP's accumulation scheme needs (ePrint 2025/753, Section 2.9 and
Definition 3.15, from Arnon, Chiesa, Fenzi and Yogev, WHIR, ePrint 2024/1586). It is stated here
with the code, the generator, the radius and the error as parameters.
`Proofs.Transcript.Code.AgreementThird` proves it for every linear code within a third of the
distance, and `Proofs.Transcript.Code.Proximity.BerlekampWelch` for Reed-Solomon codes within
half the distance, the radius of `paper/decisions/DR-041-refresh-certificate.md`.

* `AgreementFails C f e γ`: the event of Definition 3.15 for one combination `γ`.
* `MutualCorrelatedAgreement C gen e err`: the share of seeds on which it happens is at most
  `err`, for every family of words.
* `pairGen`: the generator `γ ↦ (1 − γ, γ)` of two words that the scheme uses
  (ePrint 2025/753, Section 2.6 and Claim 6.8).
-/

namespace ProtogaLattice.RoK.Code

open Finset

variable {ι F : Type*} [Fintype ι] [DecidableEq ι] [Field F] {ℓ : ℕ}

/-- The event of ePrint 2025/753, Definition 3.15, for the words `f` and the combination `γ`:
on some set `S` that misses at most `e` positions, the combination `∑ i, γ i • f i` agrees with a
codeword, and yet some `f i` agrees with no codeword on `S`. -/
def AgreementFails (C : Set (ι → F)) (f : Fin ℓ → ι → F) (e : ℕ) (γ : Fin ℓ → F) : Prop :=
  ∃ S : Finset ι, #Sᶜ ≤ e ∧ (∃ u ∈ C, ∀ j ∈ S, u j = ∑ i, γ i * f i j) ∧
    ∃ i, ∀ v ∈ C, ∃ j ∈ S, v j ≠ f i j

open Classical in
/-- **Mutual correlated agreement** (ePrint 2025/753, Definition 3.15), with the
error as a parameter: `gen`, a generator of combinations of `ℓ` words from a seed, is a strong
proximity generator for `C` at `e` disagreements with error `err`. For every `ℓ` words, on at
most a share `err` of the seeds does the combination agree with a codeword on a set that misses
at most `e` positions while one of the words agrees with no codeword on that set.

The paper's statement with proximity radius `δ_PG` and error `err_PG` is this for every `e`
with `e < δ_PG · n`, at the error `err_PG (C, ℓ, e / n)`, where `n` is the length.

The paper states it for two cases, each from a cited theorem:

* every linear code, for `3 e < d` at error `n / |F|`, with `d` the minimum distance
  (Section 2.9, from Ames, Hazay, Ishai and Venkitasubramaniam, Ligero, and WHIR). Lean proves
  this case for `pairGen` at error `(e + 1) / |F|`, by its own count
  (`mutualCorrelatedAgreement_pairGen_of_three_mul_lt`);
* a Reed-Solomon code, within its unique decoding radius, `2 e < d` with `d = n − k + 1`
  (`ReedSolomon.minDist_words`), at error `n / |F|` (Section 2.9, from Ben-Sasson, Carmon,
  Ishai, Kopparty and Saraf, ePrint 2020/654, and WHIR). Lean proves this case for `pairGen`
  (`ReedSolomon.mutualCorrelatedAgreement_words`), and `Params.v1ReedSolomonAgreement` is it for
  v1's code with its generator and seed space.

DR-041's rows at "unique decoding" use the second. -/
def MutualCorrelatedAgreement (C : Set (ι → F)) {Ω : Type*} [Fintype Ω] (gen : Ω → Fin ℓ → F)
    (e : ℕ) (err : ℚ) : Prop :=
  ∀ f : Fin ℓ → ι → F,
    (#{α : Ω | AgreementFails C f e (gen α)} : ℚ) ≤ err * Fintype.card Ω

/-- The generator of a combination of two words from one field element, `γ ↦ (1 − γ, γ)`. -/
def pairGen (γ : F) : Fin 2 → F := ![1 - γ, γ]

end ProtogaLattice.RoK.Code
