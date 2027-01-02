import ProtogaLattice.Spec.Accumulation.Hash.Step

/-!
# How far a claim is from true

Paper: ePrint 2025/753, proof of Lemma 6.6, the zero-check round. A claim `(α, µ, β, η)` of a word
`u` with message `w` is the two equations `û(α) = µ` and `P̂(β, w) = η`. Construction 6.3 batches
the two with `ω` and the claims with `eq(τ, ·)`. Specification only.

* `claimGap S cs Ws i` is the pair `(û_i(α_i) − µ_i, P̂(β_i, w_i) − η_i)` of claim `i`, zero
  exactly when both equations hold.
-/

namespace ProtogaLattice.Protocols.HashAccumulation

variable {F K : Type*} [Field F] [Field K] [Algebra F K] {m κ k ν lam : ℕ}

/-- The two differences of claim `i` against its word and message:
`(û_i(α_i) − µ_i, P̂(β_i, w_i) − η_i)`. -/
noncomputable def claimGap (S : EquationSystem F m κ k) (cs : (Fin lam → Bool) → Claim K m κ ν)
    (Ws : (Fin lam → Bool) → AccWitness K k ν) (i : Fin lam → Bool) : K × K :=
  (mleVal (Ws i).word (cs i).α - (cs i).μ,
    S.bundle (cs i).τ (cs i).x (Ws i).msg - (cs i).η)

end ProtogaLattice.Protocols.HashAccumulation
