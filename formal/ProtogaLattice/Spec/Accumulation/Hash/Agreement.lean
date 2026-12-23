import ProtogaLattice.Spec.Accumulation.Hash.Step
import ProtogaLattice.Spec.Accumulation.Hash.Code
import ProtogaLattice.Spec.Transcript.Code.Agreement

/-!
# The generator of the accumulation step's fold

Paper: ePrint 2025/753, Construction 9.4 and Definition 3.15. The step folds its `2^λ` words by
`f = ∑_i eq(γ, i) f_i` with `γ ∈ K^λ` (`mlFold`, `Spec.Accumulation.Hash.Step`). That is a
combination of `2^λ` words from a seed of `λ` field elements. It is the pair generator
`γ ↦ (1 − γ, γ)` (`pairGen`) at `λ = 1` only. The paper's Theorems 6.2 and 9.1 assume the pair
generator and reach the fold one coordinate of `γ` at a time.

* `foldGen γ`: the coefficients `eq(γ, i)` of the fold, in the order of `binEquiv`.
* `FoldFails C f e γ`: the event of Definition 3.15 for the words `f` on the cube and the fold at
  `γ`. It is `AgreementFails` at `foldGen` (`agreementFails_foldGen_iff`,
  `Proofs.Accumulation.Hash.Agreement`).
-/

namespace ProtogaLattice.RoK.Code

open Finset ProtogaLattice.Exec ProtogaLattice.Protocols ProtogaLattice.Protocols.HashAccumulation

variable {ι K : Type*} [Fintype ι] [DecidableEq ι] [Field K] {lam : ℕ}

/-- The generator of the accumulation step's fold (ePrint 2025/753, Construction 9.4): the seed
`γ ∈ K^λ` gives the `2^λ` coefficients `eq(γ, i)`, with `i` read as a point of the cube by
`binEquiv`. -/
def foldGen (γ : Fin lam → K) : Fin (2 ^ lam) → K :=
  fun i => eqVal (cube ((binEquiv lam).symm i)) γ

/-- The event of ePrint 2025/753, Definition 3.15, for the words `f` on the cube and the fold at
`γ`: on some set `S` that misses at most `e` positions, `mlFold γ f` agrees with a codeword, and
yet some `f b` agrees with no codeword on `S`. -/
def FoldFails (C : Set (ι → K)) (f : (Fin lam → Bool) → ι → K) (e : ℕ) (γ : Fin lam → K) : Prop :=
  ∃ S : Finset ι, #Sᶜ ≤ e ∧ (∃ u ∈ C, ∀ j ∈ S, u j = mlFold γ f j) ∧
    ∃ b, ∀ v ∈ C, ∃ j ∈ S, v j ≠ f b j

end ProtogaLattice.RoK.Code
